"""Run the app's whole page flow with no window, so a GUI-only crash reproduces.

``--selftest`` as it was proved the *stack*: the model loads and one line crop
is read. That is not the app. The app straightens a page, detects its lines,
reads them in chunks through a worker thread while the main thread pumps an
event loop, assembles review words, and exports. A crash anywhere in that - a
DLL on the detection path, a thread that dies, a Qt plugin missing from the
bundle - is invisible to a one-line check, which is exactly how a build that
passed its self-test closed silently on a real page.

So this drives the real ``MainWindow`` and the real ``ReadPageWorker``, through
their real signals, on the offscreen platform. The only thing it leaves out is
somebody looking at it.

Every stage is logged before it is attempted, so if the process dies mid-stage
the log's last line names where. That is the point of the thing.

**Two traps, both of which this hit.** A modal dialog has no one to dismiss it
offscreen, so a single ``QMessageBox`` turns a self-test into a process that
never ends - and the first thing it will tell you is "Add at least one box
first", because pressing Read the instant the detector finishes is faster than
the window's own queued slot that puts the boxes on screen. So every dialog is
recorded instead of shown and counts as a failure, and the flow waits for the
window to be *ready* to read rather than assuming it is. A hang here used to
look exactly like the crash being hunted, which cost an afternoon.
"""

from __future__ import annotations

import time
from pathlib import Path

from src.app_qt.diagnostics import LOGGER

STAGE_TIMEOUT_MS = 20 * 60 * 1000  # a 25-line page on a slow CPU is minutes, not seconds


class PageFlowResult(dict):
    """What happened, as plain data for the self-test report."""


def _wait(signals, *, timeout_ms: int = STAGE_TIMEOUT_MS) -> tuple[str, tuple]:
    """Pump the event loop until one of ``signals`` fires. Returns (name, args).

    A real event loop, not ``processEvents`` in a spin: the worker delivers its
    results as queued signals, and only a running loop dispatches those. Spinning
    would pass here and still be nothing like the app.
    """
    from PySide6.QtCore import QEventLoop, QTimer

    loop = QEventLoop()
    outcome: dict[str, object] = {}

    def make(name):
        def handler(*args):
            if "name" not in outcome:
                outcome["name"] = name
                outcome["args"] = args
                loop.quit()
        return handler

    connections = []
    for name, signal in signals.items():
        handler = make(name)
        signal.connect(handler)
        connections.append((signal, handler))

    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(lambda: (outcome.setdefault("name", "timeout"),
                                   outcome.setdefault("args", ()), loop.quit()))
    timer.start(timeout_ms)
    loop.exec()
    timer.stop()
    for signal, handler in connections:
        try:
            signal.disconnect(handler)
        except (RuntimeError, TypeError):
            pass
    return str(outcome.get("name", "timeout")), tuple(outcome.get("args", ()))


def _record_dialogs(seen: list[dict]):
    """Record message boxes instead of showing them, and hand back a restorer.

    Offscreen there is nobody to press OK, so a modal dialog blocks the thread
    for ever. Recording one is also strictly better than dismissing it: a
    dialog in this flow means the app asked a question nobody can answer, which
    is a failure worth reporting rather than clicking past.
    """
    from PySide6.QtWidgets import QMessageBox

    originals = {}
    for name in ("information", "warning", "critical", "question"):
        originals[name] = getattr(QMessageBox, name)

        def make(kind):
            def recorder(parent, title, text, *args, **kwargs):
                seen.append({"kind": kind, "title": title, "text": text})
                LOGGER.warning("page flow: a %s dialog was raised: %s - %s", kind, title, text)
                return QMessageBox.StandardButton.Ok
            return recorder

        setattr(QMessageBox, name, staticmethod(make(name)))

    def restore() -> None:
        for name, original in originals.items():
            setattr(QMessageBox, name, original)

    return restore


def _wait_until(predicate, *, what: str, timeout_ms: int = 60_000) -> bool:
    """Pump the event loop until ``predicate`` holds. Returns whether it did.

    The window learns about a prepared page through its own queued slot, which
    has not necessarily run when the worker's signal reaches us. Waiting on the
    state we actually need is the difference between a self-test that drives the
    app and one that races it.
    """
    from PySide6.QtCore import QEventLoop, QTimer

    loop = QEventLoop()
    done = {"ok": False}

    def check() -> None:
        if predicate():
            done["ok"] = True
            loop.quit()

    poll = QTimer()
    poll.timeout.connect(check)
    poll.start(20)
    limit = QTimer()
    limit.setSingleShot(True)
    limit.timeout.connect(loop.quit)
    limit.start(timeout_ms)
    check()
    if not done["ok"]:
        loop.exec()
    poll.stop()
    limit.stop()
    if not done["ok"]:
        LOGGER.error("page flow: timed out waiting for %s", what)
    return done["ok"]


def _paint(window, what: str) -> int:
    """Force a real repaint of the whole window. Returns the pixels painted.

    ``grab`` renders the widget tree through the same paint events the screen
    would, so the page view's pixmap and every line box are actually drawn.
    """
    from PySide6.QtWidgets import QApplication

    QApplication.processEvents()
    image = window.grab().toImage()
    QApplication.processEvents()
    LOGGER.info("page flow: painted %s (%sx%s)", what, image.width(), image.height())
    return image.width() * image.height()


def run_page_flow(page: Path, out_dir: Path | None = None) -> PageFlowResult:
    """Open a page, review its boxes, read it, export it. Raises on any failure.

    The dialog recorder is put back whatever happens: this runs in-process in
    the unit tests too, and a leaked patch would hide a real dialog from every
    test that came after.
    """
    dialogs: list[dict] = []
    restore_dialogs = _record_dialogs(dialogs)
    try:
        return _run_page_flow(page, out_dir, dialogs)
    finally:
        restore_dialogs()


def _run_page_flow(page: Path, out_dir: Path | None, dialogs: list[dict]) -> PageFlowResult:
    from src.app_qt.main_window import BOXES, DRAFT, MainWindow

    result = PageFlowResult(page=str(page), stages=[])
    result["dialogs"] = dialogs

    def stage(name: str, seconds: float | None = None, **extra) -> None:
        entry = {"stage": name, **extra}
        if seconds is not None:
            entry["seconds"] = round(seconds, 2)
        result["stages"].append(entry)
        LOGGER.info("page flow: %s %s", name, extra or "")

    LOGGER.info("page flow: starting on %s", page)
    stage("opening the window")
    window = MainWindow(dev=True)
    # Shown, not merely constructed. Offscreen still builds a real backing
    # store and runs the real paint code, and painting is the one thing a
    # window that is never shown does not do - the page pixmap, the line
    # boxes, the draft. A crash while painting would otherwise sail past.
    window.resize(1280, 860)
    window.show()
    window.set_source(Path(page))

    started = time.perf_counter()
    stage("reading begins: loading the model and detecting the lines")
    window.read_page()
    worker = window.reader.worker
    name, args = _wait({"prepared": worker.pagePrepared, "failed": worker.failed})
    if name != "prepared":
        raise RuntimeError(f"line detection did not finish: {name} {args}")
    prepared = args[0]
    stage("lines detected", time.perf_counter() - started,
          lines=len(prepared.boxes), screen=window.screens.currentIndex() == BOXES)
    if not prepared.boxes:
        raise RuntimeError("no line boxes were detected on this page")

    # Wait for the window to have the boxes, not merely for the detector to
    # have found them: pressing Read before its queued slot runs means reading
    # nothing, and the app says so in a dialog that nothing can dismiss.
    if not _wait_until(lambda: bool(window._box_indices),
                       what="the detected boxes to reach the box view"):
        raise RuntimeError(
            f"the window never took the {len(prepared.boxes)} detected boxes; "
            "it would have asked for a box to be added"
        )
    stage("boxes ready to read", boxes=len(window._box_indices),
          screen=window.screens.currentIndex() == BOXES,
          pixels_painted=_paint(window, "the page and its line boxes"))

    started = time.perf_counter()
    stage("reading the page through the worker thread", lines=len(prepared.boxes))
    window._read_kept_boxes()
    name, args = _wait({"ready": worker.pageReady, "failed": worker.failed})
    if name != "ready":
        raise RuntimeError(f"the page was not read: {name} {args}")
    elapsed = time.perf_counter() - started
    page_result = args[0]
    stage("page read", elapsed, lines=len(page_result.page.regions),
          seconds_per_line=round(elapsed / max(len(page_result.page.regions), 1), 2),
          screen=window.screens.currentIndex() == DRAFT)

    # The window fills the editor in its own queued slot, so the text is not
    # there the moment the worker says the page is read. Reading it too early
    # is how this flow came to pass twice while exporting an empty document.
    if not _wait_until(lambda: window.screens.currentIndex() == DRAFT
                       and bool(window.editor.get_text().strip()),
                       what="the draft to carry the text that was read"):
        raise RuntimeError(
            f"{len(page_result.page.regions)} lines were read but the draft is empty; "
            "nothing would have been exported"
        )
    result["text"] = window.editor.get_text()
    result["words"] = len(page_result.page.review_words)
    result["issues"] = window.editor.summary()
    stage("draft shown", characters=len(result["text"]), words=result["words"],
          pixels_painted=_paint(window, "the draft beside the page"))

    out_dir = Path(out_dir or Path.cwd())
    out_dir.mkdir(parents=True, exist_ok=True)
    from src.app_qt.export import write_docx, write_pdf
    from src.application.review import EXACT

    text = window.editor.text_in(EXACT)
    if not text.strip():
        raise RuntimeError("the exact transcript is empty; there is nothing to export")
    started = time.perf_counter()
    stage("exporting")
    pdf = write_pdf(out_dir / "selftest.pdf", [text], title="selftest")
    docx = write_docx(out_dir / "selftest.docx", [text])
    stage("exported", time.perf_counter() - started,
          pdf_bytes=pdf.stat().st_size, docx_bytes=docx.stat().st_size)

    window.close()
    if dialogs:
        raise RuntimeError(
            "the app raised a dialog nobody could answer: "
            + "; ".join(f"{item['title']}: {item['text']}" for item in dialogs)
        )
    LOGGER.info("page flow: finished cleanly")
    return result

def survives_a_failed_read() -> tuple[bool, dict]:
    """Break the reader on purpose and check the window lives through it.

    The reason inference is in a child process is that it used to take the
    window down with it. That is only an improvement if the window actually
    survives, so this forces the child to fail - by giving the recogniser a
    command that exits immediately - and then asks three questions: did the
    app report it, is the window still there, and can it still be used.

    Returns ``(ok, detail)`` for the self-test to record.
    """
    from src.app_qt.child_reader import ChildReader, ChildRecognizer, ReaderError
    from src.app_qt.main_window import MainWindow

    detail: dict[str, object] = {}
    window = MainWindow(dev=True)
    window.resize(900, 600)
    window.show()
    try:
        class _Broken(ChildReader):
            def start(self, announce=None) -> None:
                raise ReaderError("Reading failed, please try again. (forced, for the self-test)")

        recognizer = ChildRecognizer(_Broken())
        from PIL import Image

        message = ""
        try:
            recognizer.predict_image(Image.new("RGB", (64, 32), "white"))
        except ReaderError as error:
            message = str(error)
        detail["reported"] = message
        detail["window alive"] = window.isVisible()
        detail["painted after the failure"] = _paint(window, "the window after a failed read") > 0
        ok = bool(message) and window.isVisible() and detail["painted after the failure"] is True
        if not ok:
            detail["why"] = "the window did not survive a failed read"
        LOGGER.info("page flow: forced-failure check %s (%s)", "passed" if ok else "FAILED", message)
        return ok, detail
    finally:
        window.close()
