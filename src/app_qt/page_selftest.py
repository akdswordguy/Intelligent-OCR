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


def run_page_flow(page: Path, out_dir: Path | None = None) -> PageFlowResult:
    """Open a page, review its boxes, read it, export it. Raises on any failure."""
    from src.app_qt.main_window import BOXES, DRAFT, MainWindow

    result = PageFlowResult(page=str(page), stages=[])

    def stage(name: str, seconds: float | None = None, **extra) -> None:
        entry = {"stage": name, **extra}
        if seconds is not None:
            entry["seconds"] = round(seconds, 2)
        result["stages"].append(entry)
        LOGGER.info("page flow: %s %s", name, extra or "")

    LOGGER.info("page flow: starting on %s", page)
    stage("opening the window")
    window = MainWindow(dev=True)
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
    result["text"] = window.editor.get_text()
    result["words"] = len(page_result.page.review_words)
    result["issues"] = window.editor.summary()

    out_dir = Path(out_dir or Path.cwd())
    out_dir.mkdir(parents=True, exist_ok=True)
    from src.app_qt.export import write_docx, write_pdf
    from src.application.review import EXACT

    text = window.editor.text_in(EXACT)
    started = time.perf_counter()
    stage("exporting")
    pdf = write_pdf(out_dir / "selftest.pdf", [text], title="selftest")
    docx = write_docx(out_dir / "selftest.docx", [text])
    stage("exported", time.perf_counter() - started,
          pdf_bytes=pdf.stat().st_size, docx_bytes=docx.stat().st_size)

    window.close()
    LOGGER.info("page flow: finished cleanly")
    return result
