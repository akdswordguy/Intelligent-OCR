"""Reading and re-reading pages, off the UI thread.

A page is 20-30 lines and a line is seconds, so recognition cannot run in the
GUI thread - the window would stop painting for minutes and Windows would grey
it out as unresponsive.

The thread is **long-lived**: it loads the model once and then serves three
requests, because the reader comes back to it. ``prepare_page`` straightens a
page and finds its line boxes but reads nothing, so the boxes can be reviewed
before any time is spent on OCR. ``read_page`` reads the boxes that survived.
``reread_line`` reads one line again after its box was moved.

**One model, shared by reference.** The ``DocumentPage`` lives here, and the
window's editor holds the very same ``ReviewWord`` objects, so a decision the
reader makes is immediately true of the page the exporter will read. The window
mutates word decisions; this thread mutates line text and page structure. There
is no lock, and that is the arrangement that keeps one of them from drifting
from the other - but it only holds under three conditions:

* every job here is requested by the window, one at a time, and finishes with a
  signal before another is accepted;
* while a job is in flight the window locks everything that touches page
  structure, the box view included - dragging a box writes into ``region.bbox``,
  which may be the region being cropped right now;
* the draft stays editable during a job, which is safe only because a decision
  mutates one ``ReviewWord`` and this thread never touches a word outside the
  line it was asked about.

A second worker, a background re-read, or any job the window did not initiate
breaks all three, and it breaks them silently. Copy the page at the thread
boundary or lock it before adding concurrency. This is also in the README's
known limits, so it is read before the code is.

Cancellation is cooperative: ``cancel()`` sets a flag checked between chunks.
A single ``generate`` call cannot be interrupted, so a cancel lands within one
chunk of lines, not instantly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QThread, Signal, Slot


@dataclass
class PreparedPage:
    """A straightened page and the boxes the detector found, before any reading."""

    position: int
    total: int
    image: Any = None  # PIL image, for the page view
    boxes: list[tuple[int, int, int, int]] = field(default_factory=list)


@dataclass
class PageResult:
    """A finished page. ``page`` is the live DocumentPage, shared by reference."""

    position: int
    page: Any = None
    lines: list[tuple[str, bool]] = field(default_factory=list)
    review_words: list[Any] = field(default_factory=list)
    raw_text: str = ""


class ReadPageWorker(QObject):
    """Loads the model once, then prepares, reads and re-reads on request."""

    stage = Signal(str)
    lineProgress = Signal(int, int)
    downloadProgress = Signal(int, int)  # bytes done, bytes total, on a first run
    ready = Signal()  # the model is loaded and the document is open
    pagePrepared = Signal(object)  # a PreparedPage
    pageReady = Signal(object)  # a PageResult
    lineReread = Signal(int, int, str)  # position, line index, new text
    failed = Signal(str)
    busy = Signal(bool)

    def __init__(self, source: Path, *, dev: bool = False, user_dictionary=()) -> None:
        super().__init__()
        self.source = Path(source)
        self.dev = dev
        self.user_dictionary = set(user_dictionary)
        self._cancelled = False
        self.document = None
        self.recognizer = None
        self.passes = None

    def cancel(self) -> None:
        self._cancelled = True

    def resume(self) -> None:
        """Clear a cancel, so the thread can be asked to do something else."""
        self._cancelled = False

    def shutdown(self) -> None:
        """Stop the reader child, so closing the window does not leave 1.5 GB behind.

        Called after the thread has finished, from the main thread: by then
        nothing is talking to the child, and killing a process is safe from
        either side.
        """
        recognizer = getattr(self, "recognizer", None)
        stop = getattr(recognizer, "stop", None)
        if callable(stop):
            try:
                stop()
            except Exception as error:  # noqa: BLE001 - closing must not raise
                from src.app_qt.diagnostics import LOGGER

                LOGGER.warning("the reader child did not stop cleanly: %s", error)

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    # ------------------------------------------------------------------ setup

    @Slot()
    def start_up(self) -> None:
        """Load the model and open the document. Emits ``ready`` when usable."""
        try:
            if self._cancelled:
                return
            self._fetch_assets()
            if self._cancelled:
                return
            self._build()
            if self._cancelled:
                return
            from src.application.mvp_pipeline import load_document

            self.stage.emit("Opening the file")
            self.document = load_document(self.source)
            self.ready.emit()
        except Exception as error:
            from src.app_qt.diagnostics import log_exception

            log_exception(f"worker: {type(error).__name__}", error)
            self.failed.emit(str(error))

    def _fetch_assets(self) -> None:
        """On a first run, download the model and the language model.

        Before the checkpoint is loaded and before torch is even imported: a
        1.5 GB download is the longest thing this app ever does, and the person
        watching deserves to know that is what is happening rather than seeing
        "Starting the recogniser" for twenty minutes.
        """
        from src.app_qt import model_store

        base_url, assets = model_store.load_manifest()
        if not model_store.missing(assets):
            return
        self.stage.emit("Getting the model, the first time only")
        model_store.ensure(
            assets, base_url,
            announce=self.stage.emit,
            progress=self.downloadProgress.emit,
            cancelled=lambda: self._cancelled,
        )

    def _build(self) -> None:
        from src.app_qt import model_store
        from src.app_qt.child_reader import ChildRecognizer
        from src.app_qt.diagnostics import LOGGER
        from src.application.passes import CorrectionPasses, build_passes

        _, assets = model_store.load_manifest()
        # Resolved here as well as in the child, because a missing model must
        # be reported by the app rather than by a child that exits.
        checkpoint, language_model = (model_store.resolve(asset) for asset in assets)
        LOGGER.info("the model is at %s", checkpoint)

        # **No torch in this process.** Reading happens in a child process and
        # this object only talks to it; see src/app_qt/infer_child.py for the
        # crash that forced the split. The child is started on the first page
        # rather than here, so the window is usable while it loads.
        self.stage.emit("Starting the recogniser")
        self.recognizer = ChildRecognizer(cancelled=lambda: self._cancelled)

        self.stage.emit("Loading the dictionary")
        try:
            self.passes = build_passes(
                user_dictionary=self.user_dictionary, lm_path=language_model
            )
        except Exception as error:
            self.passes = CorrectionPasses(
                note=f"Corrections are off ({error})" if self.dev else "Corrections are off."
            )
        if self.passes.note:
            self.stage.emit(self.passes.note)

    @property
    def page_count(self) -> int:
        return len(self.document.pages) if self.document is not None else 0

    # --------------------------------------------------------------- requests

    @Slot(int)
    def prepare_page(self, position: int) -> None:
        """Straighten a page and find its lines. Reads nothing."""
        try:
            from src.application.mvp_pipeline import (
                apply_detected_lines,
                detect_page_lines,
                straighten_page,
            )

            self.busy.emit(True)
            page = self.document.pages[position]
            total = self.page_count
            label = f"Page {position + 1} of {total}: " if total > 1 else ""
            self.stage.emit(f"{label}straightening the page")
            straighten_page(page)
            self.stage.emit(f"{label}finding the lines")
            apply_detected_lines(page, detect_page_lines(page))
            self.pagePrepared.emit(PreparedPage(
                position=position, total=total, image=page.image,
                boxes=[region.bbox for region in page.regions],
            ))
        except Exception as error:
            from src.app_qt.diagnostics import log_exception

            log_exception(f"worker: {type(error).__name__}", error)
            self.failed.emit(str(error))
        finally:
            self.busy.emit(False)

    @Slot(int, list)
    def read_page(self, position: int, keep: list) -> None:
        """Read a prepared page, using only the boxes in ``keep`` (by index)."""
        try:
            from src.application.mvp_pipeline import recognize_page

            self.busy.emit(True)
            self.resume()
            page = self.document.pages[position]
            if keep:
                page.regions = [page.regions[index] for index in sorted(keep)]
            if not page.regions:
                self.failed.emit("No lines left to read on this page.")
                return
            found = len(page.regions)
            self.stage.emit(f"Reading {found} line{'s' if found != 1 else ''}")
            raw = recognize_page(
                page,
                self.recognizer,
                user_dictionary=self.user_dictionary,
                autocorrector=self._pass("autocorrector"),
                spellchecker=self._pass("spellchecker"),
                grammarchecker=self._pass("grammarchecker"),
                progress=self._on_lines,
            )
            self.pageReady.emit(PageResult(
                position=position, page=page, lines=page.editor_lines,
                review_words=page.review_words, raw_text=raw,
            ))
        except _Cancelled:
            pass
        except Exception as error:
            from src.app_qt.diagnostics import log_exception

            log_exception(f"worker: {type(error).__name__}", error)
            self.failed.emit(str(error))
        finally:
            self.busy.emit(False)

    @Slot(int, int, object)
    def reread_line(self, position: int, index: int, bbox: object) -> None:
        """Move a line's box to ``bbox`` (if given) and read that line again."""
        try:
            from src.application.mvp_pipeline import reread_region, trim_region_box

            self.busy.emit(True)
            self.resume()
            page = self.document.pages[position]
            if bbox is not None:
                page.regions[index].bbox = trim_region_box(page, tuple(bbox))
            self.stage.emit(f"Reading line {index + 1} again")
            text = reread_region(
                page, index, self.recognizer,
                user_dictionary=self.user_dictionary,
                autocorrector=self._pass("autocorrector"),
                spellchecker=self._pass("spellchecker"),
                grammarchecker=self._pass("grammarchecker"),
            )
            self.lineReread.emit(position, index, text)
        except Exception as error:
            from src.app_qt.diagnostics import log_exception

            log_exception(f"worker: {type(error).__name__}", error)
            self.failed.emit(str(error))
        finally:
            self.busy.emit(False)

    @Slot(int, object)
    def add_line(self, position: int, bbox: object) -> None:
        """Insert a box in reading order and read the line it covers."""
        try:
            from src.application.mvp_pipeline import insert_region

            self.busy.emit(True)
            self.resume()
            page = self.document.pages[position]
            index = insert_region(page, tuple(bbox))
            self.reread_line(position, index, None)
        except Exception as error:
            from src.app_qt.diagnostics import log_exception

            log_exception(f"worker: {type(error).__name__}", error)
            self.failed.emit(str(error))
        finally:
            self.busy.emit(False)

    def _pass(self, name: str):
        return getattr(self.passes, name, None) if self.passes is not None else None

    def _on_lines(self, done: int, total: int) -> None:
        # Logged, not only signalled: when this thread stopped dead in a frozen
        # build the last thing in the log was "reading 13 lines", which does not
        # say whether it managed one. A line number does.
        from src.app_qt.diagnostics import LOGGER

        LOGGER.info("line %s of %s read", done, total)
        self.lineProgress.emit(done, total)
        if self._cancelled:
            raise _Cancelled()


class _Cancelled(Exception):
    """Raised inside the progress callback to unwind a cancelled page."""


class PageReader(QObject):
    """Owns the long-lived thread the worker runs on.

    The requests are signals rather than direct calls, because a direct call
    would run the work in the GUI thread; a signal connected across threads is
    queued and runs where the worker lives.
    """

    requestPrepare = Signal(int)
    requestRead = Signal(int, list)
    requestReread = Signal(int, int, object)
    requestAdd = Signal(int, object)

    def __init__(self, source: Path, *, dev: bool = False, user_dictionary=(), parent=None) -> None:
        super().__init__(parent)
        self.thread = QThread()
        self.worker = ReadPageWorker(source, dev=dev, user_dictionary=user_dictionary)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.start_up)
        self.requestPrepare.connect(self.worker.prepare_page)
        self.requestRead.connect(self.worker.read_page)
        self.requestReread.connect(self.worker.reread_line)
        self.requestAdd.connect(self.worker.add_line)

    def start(self) -> None:
        self.thread.start()

    def cancel(self) -> None:
        self.worker.cancel()

    def stop(self, timeout_ms: int = 30_000) -> None:
        """Finish the thread and wait, so Qt never warns about a running thread."""
        self.worker.cancel()
        self.thread.quit()
        if not self.thread.wait(timeout_ms):  # pragma: no cover - only on a wedged generate
            self.thread.terminate()
            self.thread.wait(2_000)
        self.worker.shutdown()
