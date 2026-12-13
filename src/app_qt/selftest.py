"""Does this build actually work? One command, one report file.

A packaged windowed app has no console, so a build that is broken says nothing:
it opens a window, or it does not. This runs the whole stack without a window -
find the model, import torch, load the checkpoint, read one line - and writes
what happened to a file, with an exit code. It is the acceptance test for a
release, and it is the only way to tell from outside whether an exe is sound.

    IntelligentOCR.exe --selftest --report check.json [--image line.png]

With ``--image`` and ``--expect`` it also checks *what* was read, so a packaged
app can be shown to read a line exactly as the development checkout does. That
is the check worth running before publishing: the bundle has a different Python,
different DLLs and a different working directory, and any of those could change
a number without changing anything visible.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path


class _Stop(Exception):
    """A check failed badly enough that the ones after it cannot mean anything."""


def run_selftest(
    report: Path | None, image: Path | None, expect: str | None,
    fetch: bool = False, page: Path | None = None,
) -> int:
    """Check the build end to end. Returns 0 if everything passed.

    With ``fetch``, a missing asset is downloaded rather than reported as a
    failure, which makes this the whole first-run experience under test: the
    download, the checksum, the install, and then a line read out of what was
    installed. It is the check to run before publishing a release, and it needs
    no window, so it can run where there is no display.
    """
    from src.app_qt.diagnostics import LOGGER, start_logging

    log_path = start_logging("selftest")
    LOGGER.info("self-test beginning (page flow: %s)", page or "not asked for")

    result: dict[str, object] = {
        "log": str(log_path),
        "frozen": bool(getattr(sys, "frozen", False)),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "executable": sys.executable,
        "checks": [],
        "ok": False,
    }

    def record(name: str, ok: bool, detail: object = "") -> bool:
        result["checks"].append({"check": name, "ok": ok, "detail": detail})
        return ok

    # Stopped however this ends: a leaked child holds 1.5 GB and the next run
    # would be measuring a machine that is still busy with the last one.
    started_children: list = []

    try:
        import os

        from src.app_qt import model_store
        from src.app_qt.runtime import THREAD_ENV, configure_threads
        from src.config import APP_DEFAULT_DECODER, PROJECT_ROOT

        # Frozen, the runtime hook has already done this and there is nothing
        # left to set; the check records the values either way, because a
        # thread setting that failed to apply is exactly what used to crash.
        configure_threads()
        record("thread settings", True,
               {name: os.environ.get(name) for name in THREAD_ENV})

        record("project root", True, str(PROJECT_ROOT))
        base_url, assets = model_store.load_manifest()
        record("manifest", True, {"path": str(model_store.manifest_path()), "base_url": base_url})

        if fetch and model_store.missing(assets):
            outstanding = model_store.missing(assets)
            started = time.perf_counter()
            # Said out loud, into the log. Fetching 1,515 MB takes minutes, and
            # a windowless process that says nothing for minutes is reported as
            # a hang - which is what happened. The log is the only channel here.
            LOGGER.info(
                "fetching %s: %s MB from %s",
                ", ".join(asset.name for asset in outstanding),
                f"{model_store.total_bytes(outstanding) / 1e6:,.0f}",
                base_url or "(no base_url configured)",
            )
            model_store.ensure(
                assets, base_url,
                announce=LOGGER.info,
                progress=model_store.periodic(LOGGER.info),
            )
            record("downloaded what was missing", True, {
                "assets": [asset.name for asset in outstanding],
                "megabytes": round(model_store.total_bytes(outstanding) / 1e6),
                "seconds": round(time.perf_counter() - started, 1),
            })

        places: dict[str, str] = {}
        for asset in assets:
            where = model_store.installed_at(asset)
            if not record(f"asset: {asset.name}", where is not None,
                          str(where) if where else f"absent; expected {model_store.cache_root() / asset.install_as}"):
                # Stop here: loading a checkpoint that is not there, or timing an
                # import for it, would only bury the one thing that went wrong.
                raise _Stop
            places[asset.install_as] = str(where)

        # **Not imported here.** torch belongs to the child process now, and
        # a self-test that loaded it would put torch and Qt back in one
        # process - which is the combination that crashed. The child is
        # started instead, which is also what the app does.
        from src.app_qt.child_reader import ChildReader, ChildRecognizer

        checkpoint, language_model = (model_store.resolve(asset) for asset in assets)
        started = time.perf_counter()
        child = ChildReader()
        started_children.append(child)
        child.start()
        recognizer = ChildRecognizer(child)
        record("reader child started", True,
               {"decoder": APP_DEFAULT_DECODER,
                "pid": child._process.pid if child._process else None,
                "seconds": round(time.perf_counter() - started, 1)})
        record("no torch in this process", "torch" not in sys.modules,
               "torch is absent, as it must be" if "torch" not in sys.modules
               else "torch was imported into the window's process")

        from src.application.passes import build_passes

        passes = build_passes(lm_path=language_model)
        record("correction passes", not passes.note, passes.note or "all on")

        from PIL import Image

        # Named line_image, not page: `page` is this function's parameter for
        # the whole-page flow, and shadowing it put a PIL image where a path
        # belonged. The self-test reported it, which is its job.
        if image is not None:
            line_image = Image.open(image).convert("RGB")
        else:
            line_image = Image.new("RGB", (640, 64), "white")
        started = time.perf_counter()
        text = recognizer.predict_image(line_image)
        seconds = round(time.perf_counter() - started, 2)
        record("read a line", True, {"text": text, "seconds": seconds})

        if expect is not None:
            # difflib, not src.metrics: that imports jiwer, which the bundle
            # excludes because the app never scores anything. Pulling a metrics
            # library into a 712 MB release for one self-test line would be the
            # wrong trade - and this very check is how that was found out.
            from difflib import SequenceMatcher

            similarity = SequenceMatcher(a=expect.strip(), b=text.strip()).ratio()
            record("matches the expected text", text.strip() == expect.strip(),
                   {"read": text, "expected": expect,
                    "similarity": round(similarity, 4),
                    "note": "exact match is the verdict; similarity is difflib, "
                            "not the project's CER"})

        from PySide6 import QtCore

        record("Qt", True, QtCore.__version__)

        if page is not None:
            # This check's own child goes first. The page flow starts one of
            # its own, and two loaded checkpoints is 3 GB for no reason.
            child.stop()

            # The offscreen platform, chosen here rather than left to the
            # environment: the point is that this runs with no display at all.
            os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
            from PySide6.QtWidgets import QApplication

            QApplication.instance() or QApplication([])
            record("Qt application", True, "offscreen")

            # The whole app flow: detection, the worker thread, the export.
            # A one-line read proves the stack; this proves the app.
            import tempfile

            from src.app_qt.page_selftest import run_page_flow

            started = time.perf_counter()
            with tempfile.TemporaryDirectory(prefix="ocr-selftest-") as scratch:
                flow = run_page_flow(page, Path(scratch))
            record("the whole page flow", True, {
                "seconds": round(time.perf_counter() - started, 1),
                "stages": flow["stages"],
                "words": flow.get("words"),
                "issues": flow.get("issues"),
                "text head": (flow.get("text") or "")[:160],
            })
        try:
            from PySide6.QtMultimedia import QMediaDevices

            record("camera support", True, [d.description() for d in QMediaDevices.videoInputs()])
        except ImportError as error:
            record("camera support", False, str(error))
        # A forced failure, last: the window must report it and stay up.
        if page is not None:
            from src.app_qt.page_selftest import survives_a_failed_read

            record("survives a reader that fails", *survives_a_failed_read())
    except _Stop:
        pass
    except Exception as error:  # a failed self-test must say what failed, not vanish
        import traceback

        from src.app_qt.diagnostics import log_exception

        log_exception("self-test", error)
        record("unhandled", False, {
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc().splitlines()[-12:],
        })

    for child in started_children:
        child.stop()
    return _finish(result, report)


def _finish(result: dict, report: Path | None) -> int:
    result["ok"] = all(check["ok"] for check in result["checks"])
    text = json.dumps(result, indent=2) + "\n"
    if report is not None:
        Path(report).parent.mkdir(parents=True, exist_ok=True)
        Path(report).write_text(text, encoding="utf-8")
    # A windowed build has no stdout, so this may go nowhere. That is why the
    # report file exists, and why the exit code carries the verdict.
    try:
        print(text)
    except Exception:
        pass
    return 0 if result["ok"] else 1
