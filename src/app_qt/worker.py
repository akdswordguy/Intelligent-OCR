"""Reading a page, off the UI thread.

A page is 20-30 lines and a line is seconds, so recognition cannot run in the
GUI thread - the window would stop painting for minutes and Windows would grey
it out as unresponsive. ``ReadPageWorker`` is a plain ``QObject`` moved onto a
``QThread`` by ``PageReader``; it owns the model and emits progress as it goes.

Progress is reported in the units the user is waiting in - lines read out of
lines found - and never as a spinner, because the wait is long enough that a
spinner reads as a hang. The stages before recognition (loading the model,
straightening, finding the lines) are announced by name for the same reason.

Cancellation is cooperative: ``cancel()`` sets a flag that is checked between
chunks. There is no way to interrupt a single ``generate`` call, so a cancel
takes effect within one chunk of lines, not instantly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QThread, Signal


@dataclass
class PageResult:
    """One finished page, as the window needs it."""

    index: int
    lines: list[tuple[str, bool]] = field(default_factory=list)
    review_words: list[Any] = field(default_factory=list)
    raw_text: str = ""
    clean_text: str = ""


class ReadPageWorker(QObject):
    """Loads the model once, then reads a document page by page."""

    stage = Signal(str)  # a named step, for the progress screen
    lineProgress = Signal(int, int)  # lines read, lines found on this page
    pageProgress = Signal(int, int)  # pages done, pages in the document
    pageReady = Signal(object)  # a PageResult
    finished = Signal()
    failed = Signal(str)

    def __init__(self, source: Path, *, dev: bool = False, user_dictionary=()) -> None:
        super().__init__()
        self.source = Path(source)
        self.dev = dev
        self.user_dictionary = set(user_dictionary)
        self._cancelled = False
        self._document = None

    def cancel(self) -> None:
        """Ask the run to stop. Takes effect between chunks of lines."""
        self._cancelled = True

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    # The model and the three passes are built here, inside the thread, so the
    # window never blocks on a torch import or a checkpoint load.
    def _build(self):
        from src.application.mvp_pipeline import PresetRecognizer
        from src.application.passes import CorrectionPasses, build_passes
        from src.config import APP_CHECKPOINT, APP_DEFAULT_DECODER, DECODERS

        # The import itself is slow (torch), so the stage is announced first.
        self.stage.emit("Starting the recogniser")
        from src.inference.trocr_inference import TrOCRInference

        backend = TrOCRInference(str(APP_CHECKPOINT))
        recognizer = PresetRecognizer(backend, DECODERS[APP_DEFAULT_DECODER])

        self.stage.emit("Loading the dictionary")
        try:
            passes = build_passes(user_dictionary=self.user_dictionary)
        except Exception as error:  # the passes are optional; OCR still works
            passes = CorrectionPasses(
                note=f"Corrections are off ({error})" if self.dev else "Corrections are off."
            )
        if passes.note:
            self.stage.emit(passes.note)
        return recognizer, passes

    def run(self) -> None:
        try:
            self._run()
        except _Cancelled:
            pass  # the user asked to stop; not a failure
        except Exception as error:  # a worker must never take the app down with it
            self.failed.emit(str(error))
        finally:
            self.finished.emit()

    def _run(self) -> None:
        from src.application.mvp_pipeline import (
            apply_detected_lines,
            detect_page_lines,
            load_document,
            recognize_page,
            straighten_page,
        )

        # Checked before _build(), not after: loading the checkpoint is over a
        # gigabyte and tens of seconds, so a Stop pressed on the first frame of
        # the progress screen must not pay for it.
        if self._cancelled:
            return
        recognizer, passes = self._build()
        if self._cancelled:
            return

        self.stage.emit("Opening the file")
        document = load_document(self.source)
        self._document = document
        pages = document.pages
        self.pageProgress.emit(0, len(pages))

        for position, page in enumerate(pages):
            if self._cancelled:
                return
            if len(pages) > 1:
                self.stage.emit(f"Page {position + 1} of {len(pages)}: straightening")
            else:
                self.stage.emit("Straightening the page")
            straighten_page(page)

            self.stage.emit("Finding the lines")
            detection = detect_page_lines(page)
            apply_detected_lines(page, detection)
            found = len(page.regions)
            if not found:
                self.stage.emit("No handwriting found on this page")
                self.pageProgress.emit(position + 1, len(pages))
                continue

            self.stage.emit(f"Reading {found} line{'s' if found != 1 else ''}")
            raw = recognize_page(
                page,
                recognizer,
                autocorrector=passes.autocorrector,
                spellchecker=passes.spellchecker,
                grammarchecker=passes.grammarchecker,
                progress=self._on_lines,
            )
            self.pageReady.emit(PageResult(
                index=position,
                lines=page.editor_lines,
                review_words=list(page.review_words),
                raw_text=raw,
                clean_text=page.clean_text,
            ))
            self.pageProgress.emit(position + 1, len(pages))

    def _on_lines(self, done: int, total: int) -> None:
        self.lineProgress.emit(done, total)
        if self._cancelled:
            # Cooperative: recognize_page has no abort, so the flag is raised
            # here and the loop in _run stops before the next page.
            raise _Cancelled()

    @property
    def document(self):
        """The loaded document, for export. None until a run has opened one."""
        return self._document


class _Cancelled(Exception):
    """Raised inside the progress callback to unwind a cancelled page."""


class PageReader(QObject):
    """Owns the thread the worker runs on, and keeps it alive for export."""

    def __init__(self, source: Path, *, dev: bool = False, user_dictionary=(), parent=None) -> None:
        super().__init__(parent)
        self.thread = QThread()
        self.worker = ReadPageWorker(source, dev=dev, user_dictionary=user_dictionary)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.finished.connect(self.thread.quit)

    def start(self) -> None:
        self.thread.start()

    def cancel(self) -> None:
        self.worker.cancel()

    def stop(self, timeout_ms: int = 30_000) -> None:
        """Ask the thread to finish and wait for it, so Qt never warns on exit."""
        self.worker.cancel()
        self.thread.quit()
        self.thread.wait(timeout_ms)
