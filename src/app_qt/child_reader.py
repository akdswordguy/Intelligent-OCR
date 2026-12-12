"""Driving the reader child process from the app, and surviving its death.

``src/app_qt/infer_child.py`` says why inference is in another process. This is
the near side: it starts the child, feeds it a page, counts the lines it
reports, and turns anything that goes wrong into an ordinary error the window
can show. The one thing it must never do is let the child take the window with
it - that is the whole point of the split.

Starting the child means re-running the application itself. Frozen,
``sys.executable`` is the app, so the child has the bundled torch and the same
model cache; from source it is Python and the child needs the script path as
well. ``launch_command`` is the single place that knows the difference.

The model takes about 25 seconds to load, so the child is kept alive between
pages and re-used; a child that has died is simply started again on the next
page, which is also the recovery path if it crashed the way the GUI used to.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Sequence

from src.app_qt.diagnostics import LOGGER
from src.app_qt.line_json import line_from_dict

#: Windows only: start the child with no console window of its own, or a
#: windowed app would flash a black box at every page.
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

#: How long a page may take before the child is treated as lost. Scaled by the
#: number of lines rather than fixed: a line is about 6 seconds on CPU, so a
#: flat 180 s would fail a 25-line page that was working perfectly.
START_SECONDS = 180.0
SECONDS_A_LINE = 30.0


class ReaderError(RuntimeError):
    """The child could not read the page. The window stays up and says so."""


def launch_command(extra: Sequence[str]) -> list[str]:
    """How to re-run this application with the given arguments."""
    if getattr(sys, "frozen", False):
        return [sys.executable, *extra]
    script = Path(__file__).resolve().parents[2] / "scripts" / "run_app.py"
    return [sys.executable, str(script), *extra]


def child_environment() -> dict[str, str]:
    """The child's environment: our thread settings, and our log file."""
    from src.app_qt.diagnostics import LOG_PATH_ENV, current_log_path
    from src.app_qt.runtime import THREAD_ENV

    from src.app_qt.runtime import applied_defaults

    environment = dict(os.environ)
    # Hand back any thread cap this process set for itself. The window pins
    # torch to one thread as insurance; the child *is* torch, has no Qt to be
    # insured against, and one thread costs it six times the speed. A value
    # the person set themselves is left exactly as they set it.
    for name in applied_defaults():
        if environment.get(name) == THREAD_ENV.get(name):
            environment.pop(name, None)
    log = current_log_path()
    if log is not None:
        # One file for both processes, in the order things happened.
        environment[LOG_PATH_ENV] = str(log)
    return environment


class ChildReader:
    """A reader child process, started on demand and kept for the session."""

    def __init__(self) -> None:
        self._process: subprocess.Popen | None = None
        self._errors: Path | None = None
        self._folder = Path(tempfile.mkdtemp(prefix="ocr-reader-"))

    # ----------------------------------------------------------- the process

    @property
    def alive(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def start(self, announce: Callable[[str], None] | None = None) -> None:
        if self.alive:
            return
        self._errors = self._folder / "child-stderr.log"
        command = launch_command(["--infer-server"])
        LOGGER.info("starting the reader child: %s", " ".join(command))
        if announce:
            announce("Starting the recogniser")
        self._process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self._errors.open("w", encoding="utf-8"),
            text=True, bufsize=1, creationflags=_NO_WINDOW,
            env=child_environment(),
        )
        LOGGER.info("reader child pid=%s", self._process.pid)
        line = self._await(START_SECONDS, want="ready")
        if line != "ready":
            raise ReaderError(self._explain("the recogniser would not start"))

    def stop(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        try:
            if process.stdin:
                process.stdin.close()
            process.wait(timeout=5)
        except Exception:  # noqa: BLE001 - shutting down must not raise
            process.kill()
        LOGGER.info("reader child stopped")

    # ------------------------------------------------------------ the pages

    def read_crops(self, images, cancelled: Callable[[], bool] | None = None):
        """Read already-cut line crops. Returns a ``LineConfidence`` each.

        Raises ``ReaderError`` for everything that can go wrong - a child that
        died, one that stopped answering, a reply that is missing or empty.
        None of them may reach the window as anything but a message.
        """
        self.start()
        stamp = int(time.time() * 1000)
        paths = []
        for index, image in enumerate(images):
            path = self._folder / f"crop-{stamp}-{index}.png"
            image.save(path)
            paths.append(str(path))
        out = self._folder / f"reply-{stamp}.json"
        try:
            reply = self._exchange({"crops": paths, "out": str(out)},
                                   lines=len(paths), cancelled=cancelled)
        finally:
            for path in paths:
                Path(path).unlink(missing_ok=True)
        if len(reply.get("lines", [])) != len(paths):
            raise ReaderError(self._explain(
                f"the recogniser returned {len(reply.get('lines', []))} of {len(paths)} lines"))
        return [line_from_dict(line) for line in reply["lines"]]

    def _exchange(self, request: dict, *, lines: int,
                  cancelled: Callable[[], bool] | None = None) -> dict:
        """One request, one reply, with the child kept at arm's length."""
        out = Path(request["out"])
        assert self._process is not None and self._process.stdin is not None
        try:
            self._process.stdin.write(json.dumps(request) + "\n")
            self._process.stdin.flush()
        except OSError as error:
            raise ReaderError(self._explain(f"the recogniser stopped listening ({error})"))

        budget = START_SECONDS + SECONDS_A_LINE * max(lines, 1)
        deadline = time.monotonic() + budget
        while True:
            if cancelled is not None and cancelled():
                raise ReaderError("Reading was cancelled.")
            if time.monotonic() > deadline:
                self._kill()
                raise ReaderError(self._explain(
                    f"the recogniser took longer than {int(budget)} seconds and was stopped"))
            line = self._await(min(5.0, max(deadline - time.monotonic(), 0.1)))
            if line is None:
                continue
            if line.startswith("done"):
                break
            if line.startswith("failed"):
                raise ReaderError(self._explain(line[len("failed "):].strip()))

        if not out.exists():
            raise ReaderError(self._explain("the recogniser wrote no result"))
        reply = json.loads(out.read_text(encoding="utf-8"))
        out.unlink(missing_ok=True)
        if not reply.get("ok"):
            raise ReaderError(self._explain(str(reply.get("error", "unknown error"))))
        if not reply.get("lines"):
            raise ReaderError(self._explain("the recogniser returned no lines"))
        return reply


    # ------------------------------------------------------------- plumbing

    def _await(self, seconds: float, want: str | None = None) -> str | None:
        """One line from the child, or None if it had nothing to say in time."""
        process = self._process
        if process is None or process.stdout is None:
            return None
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise ReaderError(self._explain(
                    f"the recogniser exited with {process.returncode}"))
            line = process.stdout.readline()
            if line:
                line = line.strip()
                if want is None or line == want:
                    return line
                continue
            return None
        return None

    def _kill(self) -> None:
        if self._process is not None:
            try:
                self._process.kill()
            except OSError:
                pass
        self._process = None

    def _explain(self, what: str) -> str:
        """The message, with the pid, the exit code and the child's last words."""
        pid = self._process.pid if self._process is not None else "?"
        code = self._process.poll() if self._process is not None else "?"
        tail = ""
        if self._errors is not None and self._errors.exists():
            text = self._errors.read_text(encoding="utf-8", errors="replace").strip()
            tail = text[-600:]
        LOGGER.error("reader child pid=%s exit=%s: %s%s", pid, code, what,
                     f"\n--- the child's stderr ---\n{tail}" if tail else "")
        return f"Reading failed, please try again. ({what})"


class ChildRecognizer:
    """A recognizer that reads in another process, and looks like the local one.

    ``recognize_page``, ``reread_region`` and ``retry_region`` take a thing
    with ``predict_with_confidence`` and ``predict_image``. Giving them this
    instead of ``PresetRecognizer`` moves every call to the child and leaves
    the page logic, the chunked progress and the review assembly exactly as
    they were - which is what makes a change this deep safe to make at the end
    of a release.
    """

    supports_confidence = True

    def __init__(self, reader: "ChildReader | None" = None,
                 cancelled: Callable[[], bool] | None = None) -> None:
        self.reader = reader or ChildReader()
        self.cancelled = cancelled

    def predict_with_confidence(self, images):
        return self.reader.read_crops(list(images), cancelled=self.cancelled)

    def predict_image(self, image) -> str:
        lines = self.reader.read_crops([image], cancelled=self.cancelled)
        return lines[0].text if lines and lines[0] is not None else ""

    def stop(self) -> None:
        self.reader.stop()
