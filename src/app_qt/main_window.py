"""The application window: pick a page, check the lines, read it, edit the draft.

Four screens in a QStackedWidget:

* **Start** - take a picture or choose a file, then one button.
* **Reading** - the honest progress screen, naming the stage and counting lines.
* **Lines** - the detected boxes, before any OCR. A diary page with a printed
  calendar header gets boxes round the printed parts too, and deleting a box
  here costs nothing where deleting its text afterwards costs a re-read. This
  screen exists because that is cheaper, not because the detector is bad.
* **Draft** - the page on the left with its boxes, the editable draft on the
  right, pointing at each other. This is the linked image
  INTELLIGENT_REVIEW_SPEC asks for, and the boxes stay editable here: a box
  cropped too tight gives "comparesetace oligonthr" where a wider one gives
  "compare face algoxithm", and that must cost one line of work, not a page.

The developer surface - checkpoint, decoder, confidence figures, review JSON -
appears only with ``--dev``.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QIcon, QKeySequence
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from src.app_qt.branding import APP_NAME, asset_path
from src.app_qt.diagnostics import LOGGER
from src.app_qt.draft_editor import DraftEditor
from src.app_qt.export import write_docx, write_pdf, write_searchable_pdf
from src.app_qt.page_view import PageView
from src.app_qt.palette import BY_NAME, HAIRLINE, LEGEND, stylesheet
from src.application.review import (
    CLEAN,
    EXACT,
    EDITED,
    REPLACED,
    add_to_user_dictionary,
    load_user_dictionary,
)

READABLE = "Pictures and PDFs (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.pdf)"
START, READING, BOXES, DRAFT, CAMERA = 0, 1, 2, 3, 4

# A determinate bar is styled; the busy (indeterminate) one is left native,
# because styling ::chunk breaks the busy animation into disconnected blocks.
BAR_QSS = (
    f"QProgressBar {{ border: none; border-radius: 4px; background: {HAIRLINE}; }}"
    "QProgressBar::chunk { border-radius: 4px; background: #2f5fd0; }"
)


def heading(text: str, role: str = "") -> QLabel:
    """A label that gets the full width of its layout and centres its own text.

    Centring the *widget* instead gives it only its sizeHint, which with word
    wrap on is often narrower than the text - that is what was clipping the
    headings mid-word and letting the subtitle ride up into them.
    """
    label = QLabel(text)
    if role:
        label.setProperty("role", role)
    label.setWordWrap(True)
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
    label.setMinimumWidth(1)  # let it shrink and wrap rather than clip
    return label


def _label(text: str, role: str = "") -> QLabel:
    label = QLabel(text)
    if role:
        label.setProperty("role", role)
    label.setWordWrap(True)
    return label


def legend_bar() -> QWidget:
    bar = QWidget()
    layout = QHBoxLayout(bar)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(12)
    for name in LEGEND:
        highlight = BY_NAME[name]
        chip = QLabel(f" {highlight.label} ")
        chip.setStyleSheet(
            f"background: {highlight.background}; color: {highlight.foreground};"
            " border-radius: 4px; padding: 2px 7px;"
        )
        layout.addWidget(chip)
    layout.addStretch(1)
    return bar


def _rule() -> QFrame:
    rule = QFrame()
    rule.setFrameShape(QFrame.Shape.HLine)
    rule.setStyleSheet(f"color: {HAIRLINE};")
    return rule


class MainWindow(QMainWindow):
    def __init__(self, *, dev: bool = False, dictionary_path: Path | None = None) -> None:
        super().__init__()
        self.dev = dev
        self.dictionary_path = dictionary_path or (Path.home() / ".intelligent-ocr" / "dictionary.txt")
        self.source: Path | None = None
        self.reader = None
        self.page = None  # the live DocumentPage, shared with the worker
        self.position = 0
        self._box_indices: list[int] = []  # page view index -> region index
        self._syncing = False
        self._busy = False

        self.setWindowTitle(APP_NAME + (" [dev]" if dev else ""))
        icon = asset_path("icon.ico")
        if icon.is_file():  # a missing icon is a plain window, not a failure
            self.setWindowIcon(QIcon(str(icon)))
        self.resize(1240, 820)

        self.screens = QStackedWidget()
        self.screens.addWidget(self._start_screen())
        self.screens.addWidget(self._reading_screen())
        self.screens.addWidget(self._boxes_screen())
        self.screens.addWidget(self._draft_screen())
        self.screens.addWidget(self._camera_screen())
        self.setCentralWidget(self.screens)
        self._build_menu()
        self.screens.setCurrentIndex(START)

    # ------------------------------------------------------------ 0: the start

    def _start_screen(self) -> QWidget:
        self.chosen = heading("", "hint")
        self.read_button = QPushButton("Read page")
        self.read_button.setProperty("role", "primary")
        self.read_button.setEnabled(False)
        self.read_button.clicked.connect(self.read_page)

        choose = QPushButton("Choose a picture or PDF...")
        choose.clicked.connect(self.choose_file)
        capture = QPushButton("Take a picture")
        capture.clicked.connect(self.take_picture)

        pickers = QHBoxLayout()
        pickers.addStretch(1)
        pickers.addWidget(capture)
        pickers.addWidget(choose)
        pickers.addStretch(1)

        actions = QHBoxLayout()
        actions.addStretch(1)
        actions.addWidget(self.read_button)
        actions.addStretch(1)

        layout = QVBoxLayout()
        layout.setContentsMargins(80, 40, 80, 40)
        layout.addStretch(2)
        layout.addWidget(heading("Read a page of handwriting", "title"))
        layout.addSpacing(8)
        layout.addWidget(heading("Take a picture of the page, or open one you already have.", "hint"))
        layout.addSpacing(26)
        layout.addLayout(pickers)
        layout.addSpacing(12)
        layout.addWidget(self.chosen)
        layout.addSpacing(22)
        layout.addLayout(actions)
        layout.addStretch(3)

        screen = QWidget()
        screen.setLayout(layout)
        return screen

    # ---------------------------------------------------------- 1: the reading

    def _reading_screen(self) -> QWidget:
        self.stage_label = heading("", "title")
        self.detail_label = heading("", "hint")
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(10)
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self.stop_reading)

        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(self.stop_button)

        layout = QVBoxLayout()
        layout.setContentsMargins(110, 40, 110, 26)
        layout.addStretch(2)
        layout.addWidget(self.stage_label)
        layout.addSpacing(10)
        layout.addWidget(self.detail_label)
        layout.addSpacing(24)
        layout.addWidget(self.bar)
        layout.addStretch(3)
        layout.addLayout(row)

        screen = QWidget()
        screen.setLayout(layout)
        return screen

    def _set_busy_bar(self, busy: bool) -> None:
        """A native busy bar, or a styled determinate one. Never a styled busy one."""
        if busy:
            self.bar.setStyleSheet("")
            self.bar.setRange(0, 0)
        else:
            self.bar.setStyleSheet(BAR_QSS)

    # ------------------------------------------------------------ 2: the lines

    def _boxes_screen(self) -> QWidget:
        self.box_view = PageView()
        self.box_view.boxAdded.connect(self._add_box_before_reading)

        self.box_status = _label("", "hint")
        delete = QPushButton("Delete this line")
        delete.clicked.connect(self._delete_box_before_reading)
        add = QPushButton("Add a box")
        add.clicked.connect(lambda: self.box_view.start_drawing())
        reset = QPushButton("Start over")
        reset.clicked.connect(self._reset_boxes)
        go = QPushButton("Read these lines")
        go.setProperty("role", "primary")
        go.clicked.connect(self._read_kept_boxes)

        top = QHBoxLayout()
        top.addWidget(_label("Check the lines", "title"), 1)

        bottom = QHBoxLayout()
        bottom.addWidget(self.box_status, 1)
        bottom.addWidget(reset)
        bottom.addWidget(add)
        bottom.addWidget(delete)
        bottom.addWidget(go)

        layout = QVBoxLayout()
        layout.setContentsMargins(22, 18, 22, 18)
        layout.setSpacing(10)
        layout.addLayout(top)
        layout.addWidget(_label(
            "Each box is one line that will be read. Delete the ones that are not your "
            "handwriting - printed headings, dates, page numbers - and they cost nothing. "
            "Ctrl+scroll to zoom.", "hint"))
        layout.addWidget(_rule())
        layout.addWidget(self.box_view, 1)
        layout.addLayout(bottom)

        screen = QWidget()
        screen.setLayout(layout)
        return screen

    # ------------------------------------------------------------ 3: the draft

    def _draft_screen(self) -> QWidget:
        self.page_view = PageView()
        self.page_view.boxClicked.connect(self._on_box_clicked)
        self.page_view.boxGeometryChanged.connect(self._on_box_moved)
        self.page_view.boxAdded.connect(self._on_box_added)
        self.page_view.boxDoubleClicked.connect(lambda index: self.reread_line(index))

        self.editor = DraftEditor(dev=self.dev)
        self.editor.dictionary_sink = self._remember_word
        self.editor.decisionMade.connect(lambda _: self._refresh_status())
        self.editor.currentChanged.connect(lambda _: self._refresh_status())
        self.editor.lineChanged.connect(self._on_editor_line)
        self.editor.lineReleased.connect(self._on_release)

        self.status = _label("", "hint")
        self.view_button = QPushButton("Show clean copy")
        self.view_button.clicked.connect(self._toggle_view)
        self.next_button = QPushButton("Next issue (F8)")
        self.next_button.clicked.connect(lambda: self.editor.step_issue(1))

        self.reread_button = QPushButton("Re-read this line")
        self.reread_button.clicked.connect(lambda: self.reread_line(None))
        add_box = QPushButton("Add a line")
        add_box.clicked.connect(lambda: self.page_view.start_drawing())
        drop_box = QPushButton("Delete this line")
        drop_box.clicked.connect(self._delete_current_line)

        pdf = QPushButton("Save as PDF")
        pdf.setProperty("role", "primary")
        pdf.clicked.connect(lambda: self.export("pdf"))
        word = QPushButton("Save as Word")
        word.clicked.connect(lambda: self.export("docx"))
        again = QPushButton("Read another page")
        again.clicked.connect(self._restart)

        # left: the page and the box tools
        box_tools = QHBoxLayout()
        box_tools.addWidget(_label("The page", "title"), 1)
        box_tools.addWidget(add_box)
        box_tools.addWidget(drop_box)
        box_tools.addWidget(self.reread_button)

        left = QVBoxLayout()
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(8)
        left.addLayout(box_tools)
        left.addWidget(_label(
            "Drag a box to move it, pull an edge to resize, then re-read that line. "
            "Double-click a box to re-read it.", "hint"))
        left.addWidget(self.page_view, 1)
        left_pane = QWidget()
        left_pane.setLayout(left)

        # right: the draft
        draft_tools = QHBoxLayout()
        draft_tools.addWidget(_label("Your draft", "title"), 1)
        draft_tools.addWidget(self.view_button)
        draft_tools.addWidget(self.next_button)

        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(8)
        right.addLayout(draft_tools)
        right.addWidget(legend_bar())
        right.addWidget(self.editor, 1)
        right_pane = QWidget()
        right_pane.setLayout(right)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.addWidget(left_pane)
        self.splitter.addWidget(right_pane)
        self.splitter.setStretchFactor(0, 4)
        self.splitter.setStretchFactor(1, 5)
        self.splitter.setChildrenCollapsible(False)

        bottom = QHBoxLayout()
        bottom.addWidget(self.status, 1)
        bottom.addWidget(again)
        bottom.addWidget(word)
        bottom.addWidget(pdf)

        layout = QVBoxLayout()
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(10)
        layout.addWidget(self.splitter, 1)
        layout.addWidget(_rule())
        layout.addLayout(bottom)

        screen = QWidget()
        screen.setLayout(layout)
        return screen

    def _build_menu(self) -> None:
        bar = self.menuBar()
        file_menu = bar.addMenu("&File")
        open_action = QAction("&Open...", self)
        open_action.setShortcut(QKeySequence.StandardKey.Open)
        open_action.triggered.connect(self.choose_file)
        file_menu.addAction(open_action)
        file_menu.addSeparator()
        for text, kind in (
            ("Save as &PDF...", "pdf"),
            ("Save as &Word...", "docx"),
            ("Save a searchable PDF over the page...", "searchable-pdf"),
        ):
            action = QAction(text, self)
            action.triggered.connect(lambda _=False, kind=kind: self.export(kind))
            file_menu.addAction(action)
        file_menu.addSeparator()
        quit_action = QAction("&Quit", self)
        quit_action.setShortcut(QKeySequence.StandardKey.Quit)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        if not self.dev:
            return
        dev_menu = bar.addMenu("&Developer")
        for text, handler in (
            ("Show the checkpoint and decoder", self._show_build),
            ("Export the review JSON", lambda: self.export("json")),
        ):
            action = QAction(text, self)
            action.triggered.connect(handler)
            dev_menu.addAction(action)

    # ------------------------------------------------------------- the input

    def choose_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choose a picture or PDF", "", READABLE)
        if path:
            self.set_source(Path(path))

    def _camera_screen(self) -> QWidget:
        """Built once, lazily wired: importing QtMultimedia is not free.

        If the module is missing - a packaged build without the multimedia
        plugins, say - the screen becomes a plain explanation rather than a
        crash, and choosing a file still works.
        """
        try:
            from src.app_qt.camera import CameraPane
        except ImportError as error:  # no multimedia in this build
            self.camera = None
            self._camera_error = str(error)
            return _label(
                "This build has no camera support. Choose a picture or PDF instead.", "hint"
            )
        self._camera_error = ""
        self.camera = CameraPane()
        self.camera.captured.connect(self._on_captured)
        self.camera.cancelled.connect(lambda: self.screens.setCurrentIndex(START))
        self.camera.failed.connect(self._on_camera_failed)
        return self.camera

    def take_picture(self) -> None:
        if self.camera is None:
            QMessageBox.information(
                self, "Take a picture",
                "This build has no camera support. Choose a picture or PDF instead.",
            )
            return
        from src.app_qt.camera import available_cameras

        self.camera.refresh()
        if not available_cameras():
            QMessageBox.information(
                self, "Take a picture",
                "No camera was found. Choose a picture or PDF instead.",
            )
            return
        self.screens.setCurrentIndex(CAMERA)

    def _on_captured(self, path: Path) -> None:
        """A picture was taken: treat it exactly like a file that was chosen."""
        self.set_source(Path(path))

    def _on_camera_failed(self, message: str) -> None:
        QMessageBox.warning(self, "The camera", message)
        self.screens.setCurrentIndex(START)

    def set_source(self, path: Path) -> None:
        LOGGER.info("opening %s", path)
        self.source = Path(path)
        self.chosen.setText(self.source.name)
        self.read_button.setEnabled(True)
        self.screens.setCurrentIndex(START)

    # ------------------------------------------------------------ the reading

    def read_page(self) -> None:
        if self.source is None:
            return
        from src.app_qt.worker import PageReader

        self.position = 0
        self._set_busy_bar(True)
        self.stage_label.setText("Getting ready")
        self.detail_label.setText("The recogniser loads once, so the first page takes longest.")
        self.stop_button.setEnabled(True)
        self.screens.setCurrentIndex(READING)

        self.reader = PageReader(
            self.source, dev=self.dev, user_dictionary=self._dictionary_words(), parent=self,
        )
        worker = self.reader.worker
        worker.stage.connect(self.stage_label.setText)
        # Logged as well as shown. A GUI run used to leave nothing in the log
        # between "starting the window" and a silent exit, which says only that
        # it died, not where; the stages are what the app was doing.
        worker.stage.connect(lambda text: LOGGER.info("stage: %s", text))
        worker.lineProgress.connect(self._on_lines)
        worker.downloadProgress.connect(self._on_download)
        worker.ready.connect(self._on_ready)
        worker.pagePrepared.connect(self._on_prepared)
        worker.pageReady.connect(self._on_page_ready)
        worker.lineReread.connect(self._on_line_reread)
        worker.failed.connect(self._on_failed)
        worker.busy.connect(self._on_busy)
        self.reader.start()

    def _on_ready(self) -> None:
        self.reader.requestPrepare.emit(self.position)

    def _on_prepared(self, prepared) -> None:
        """Show the detected boxes before any reading happens."""
        LOGGER.info("page %s prepared: %s boxes", prepared.position, len(prepared.boxes))
        self.page = self.reader.worker.document.pages[prepared.position]
        self.position = prepared.position
        self._box_indices = list(range(len(prepared.boxes)))
        self.box_view.set_page(prepared.image, prepared.boxes)
        self._refresh_box_status()
        self.screens.setCurrentIndex(BOXES)

    def _refresh_box_status(self) -> None:
        total = len(self._box_indices)
        self.box_status.setText(
            f"{total} line{'s' if total != 1 else ''} will be read"
            + (" - select a box to delete it" if total else " - add a box to read anything")
        )

    def _delete_box_before_reading(self) -> None:
        index = self.box_view.selected_index()
        if index is None:
            self.box_status.setText("Select a box on the page first, then delete it.")
            return
        boxes = [self.box_view.bbox_of(item.index) for item in self.box_view.boxes]
        del boxes[index]
        del self._box_indices[index]
        self.box_view.set_boxes([bbox for bbox in boxes if bbox is not None])
        self._refresh_box_status()

    def _add_box_before_reading(self, rect) -> None:
        boxes = [self.box_view.bbox_of(item.index) for item in self.box_view.boxes]
        boxes.append((round(rect.left()), round(rect.top()), round(rect.right()), round(rect.bottom())))
        boxes = [bbox for bbox in boxes if bbox is not None]
        boxes.sort(key=lambda bbox: ((bbox[1] + bbox[3]) / 2, bbox[0]))
        # A box added here is not yet a region, so the kept-index map is rebuilt
        # from the page itself once reading starts.
        self._pending_new_boxes = getattr(self, "_pending_new_boxes", [])
        self._pending_new_boxes.append(boxes[-1])
        self.box_view.set_boxes(boxes)
        self._box_indices = list(range(len(boxes)))
        self._refresh_box_status()

    def _reset_boxes(self) -> None:
        if self.page is None:
            return
        boxes = [region.bbox for region in self.page.regions]
        self._box_indices = list(range(len(boxes)))
        self._pending_new_boxes = []
        self.box_view.set_boxes(boxes)
        self._refresh_box_status()

    def _read_kept_boxes(self) -> None:
        LOGGER.info("reading %s boxes", len(self._box_indices))
        if not self._box_indices:
            QMessageBox.information(self, "Nothing to read", "Add at least one box first.")
            return
        # Push any geometry change made on this screen back onto the regions.
        for view_index, region_index in enumerate(self._box_indices):
            bbox = self.box_view.bbox_of(view_index)
            if bbox is not None and region_index < len(self.page.regions):
                self.page.regions[region_index].bbox = bbox
        self._set_busy_bar(True)
        self.stage_label.setText("Reading the page")
        self.detail_label.setText("")
        self.stop_button.setEnabled(True)
        self.screens.setCurrentIndex(READING)
        self.reader.requestRead.emit(self.position, list(self._box_indices))

    def stop_reading(self) -> None:
        if self.reader is not None:
            self.reader.cancel()
        self.stop_button.setEnabled(False)
        self.stage_label.setText("Stopping after this line...")

    def _on_lines(self, done: int, total: int) -> None:
        self._set_busy_bar(False)
        self.bar.setRange(0, max(total, 1))
        self.bar.setValue(done)
        self.detail_label.setText(f"Line {min(done + 1, total)} of {total}")

    def _on_download(self, done: int, total: int) -> None:
        """First-run progress, in megabytes - the one wait measured in hundreds of them."""
        self._set_busy_bar(False)
        self.bar.setRange(0, max(total, 1))
        self.bar.setValue(done)
        self.detail_label.setText(
            f"{done / 1e6:,.0f} MB of {total / 1e6:,.0f} MB"
            + (" - this happens once" if done < total else "")
        )

    def _on_busy(self, busy: bool) -> None:
        """Lock the page while the worker is reading a line of it.

        The page view, not only the button: dragging a box writes straight into
        ``region.bbox``, and the worker may be cropping that very region. The
        draft stays editable - a word decision is per-object and a re-read takes
        seconds, which is too long to freeze someone's typing for.
        """
        self._busy = busy
        self.reread_button.setEnabled(not busy)
        self.page_view.setEnabled(not busy)

    def _on_page_ready(self, result) -> None:
        LOGGER.info("page %s read: %s lines", result.position, len(result.page.regions))
        self.page = result.page
        self.position = result.position
        self._show_draft()
        self.screens.setCurrentIndex(DRAFT)

    def _show_draft(self) -> None:
        """Rebuild both panes from the live page. Decisions survive, being the same objects."""
        self.editor.set_page(self.page.editor_lines, self.page.review_words)
        self.page_view.set_page(self.page.image, [region.bbox for region in self.page.regions])
        self.editor.set_pending_lines(self.page_view.pending_indices())
        self._refresh_status()

    def _on_failed(self, message: str) -> None:
        LOGGER.error("the reader reported: %s", message)
        QMessageBox.warning(self, "Could not read the page", message)
        self.screens.setCurrentIndex(DRAFT if self.page is not None and self.page.recognized else START)

    # ---------------------------------------------------- the two-pane linkage

    def _on_box_clicked(self, index: int) -> None:
        """Clicking a box moves the caret to that line."""
        if self._syncing:
            return
        self._syncing = True
        try:
            self.editor.focus_line(index)
        finally:
            self._syncing = False
        self._refresh_status()

    def _on_editor_line(self, line: int) -> None:
        """Moving the caret highlights that line's box."""
        if self._syncing:
            return
        self._syncing = True
        try:
            self.page_view.reveal(line)
        finally:
            self._syncing = False

    # --------------------------------------------------------- box editing

    def _current_line(self) -> int | None:
        index = self.page_view.selected_index()
        if index is not None:
            return index
        return self.editor.line_at(self.editor.textCursor().position())

    def _line_was_edited(self, line: int) -> bool:
        """True if the reader has typed in this line or settled one of its words."""
        if line in self.editor.released_lines():
            return True
        return any(
            word.line == line and (word.status in (EDITED, REPLACED) or word.history)
            for word in self.page.review_words
        )

    def _on_box_moved(self, index: int) -> None:
        """A box moved, so its text is stale until the line is read again."""
        bbox = self.page_view.bbox_of(index)
        if bbox is not None and index < len(self.page.regions):
            self.page.regions[index].bbox = bbox
        self.page_view.set_pending(index, True)
        self.editor.set_pending_lines(self.page_view.pending_indices())
        self.status.setText(f"Line {index + 1} has moved - re-read it to update the text.")

    def reread_line(self, index: int | None = None) -> None:
        if self._busy or self.reader is None:
            return
        line = index if index is not None else self._current_line()
        if line is None:
            self.status.setText("Select a line on the page first.")
            return
        if self._line_was_edited(line) and not self._confirm(
            "Re-read this line?",
            f"You have edited line {line + 1} by hand. Reading it again replaces "
            "that text with a fresh reading. Your other lines are not touched.",
        ):
            return
        bbox = self.page_view.bbox_of(line)
        self.status.setText(f"Reading line {line + 1} again...")
        self.reader.requestReread.emit(self.position, line, bbox)

    def _on_line_reread(self, position: int, index: int, text: str) -> None:
        self.page_view.set_pending(index, False)
        self._show_draft()
        self.page_view.reveal(index)
        self.editor.focus_line(index)
        self.status.setText(f'Line {index + 1} now reads "{text}"')

    def _on_box_added(self, rect) -> None:
        if self._busy or self.reader is None:
            return
        bbox = (round(rect.left()), round(rect.top()), round(rect.right()), round(rect.bottom()))
        self.status.setText("Reading the new line...")
        self.reader.requestAdd.emit(self.position, bbox)

    def _delete_current_line(self) -> None:
        if self._busy or self.page is None:
            return
        line = self._current_line()
        if line is None:
            self.status.setText("Select a line on the page first.")
            return
        if self._line_was_edited(line) and not self._confirm(
            "Delete this line?",
            f"Line {line + 1} has edits of yours. Deleting the box removes the line "
            "and its text from the draft.",
        ):
            return
        from src.application.mvp_pipeline import delete_region

        delete_region(self.page, line)
        self._show_draft()
        self.status.setText(f"Line {line + 1} deleted.")

    def _confirm(self, title: str, body: str) -> bool:
        answer = QMessageBox.question(
            self, title, body,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        return answer == QMessageBox.StandardButton.Yes

    # -------------------------------------------------------------- the draft

    def _toggle_view(self) -> None:
        view = self.editor.toggle_view()
        self.view_button.setText("Show exact transcript" if view == CLEAN else "Show clean copy")
        self._refresh_status()

    def _on_release(self, line: int) -> None:
        self.status.setText(f"Line {line + 1} is yours now - its highlights are gone.")
        QTimer.singleShot(2500, self._refresh_status)

    def _refresh_status(self) -> None:
        showing = "clean copy" if self.editor.view == CLEAN else "exact transcript"
        stale = len(self.editor.pending_lines())
        extra = f" - {stale} line(s) waiting to be re-read" if stale else ""
        self.status.setText(f"{self.editor.summary()} - showing the {showing}{extra}")

    def _dictionary_words(self) -> set[str]:
        try:
            return load_user_dictionary(self.dictionary_path)
        except Exception:
            return set()

    def _remember_word(self, word: str) -> None:
        try:
            self.dictionary_path.parent.mkdir(parents=True, exist_ok=True)
            add_to_user_dictionary(self.dictionary_path, word)
        except Exception as error:
            if self.dev:
                QMessageBox.warning(self, "Dictionary", str(error))

    def _restart(self) -> None:
        if self.reader is not None:
            self.reader.stop()
            self.reader = None
        self.page = None
        self.read_button.setEnabled(self.source is not None)
        self.screens.setCurrentIndex(START)

    # ------------------------------------------------------------- the export

    def _chosen_view(self) -> str | None:
        """Which transcript to save. None means the reader cancelled.

        The question is only worth asking when the two differ - with no accepted
        correction on the page they are the same file, and a dialog that cannot
        change the outcome is just another click.
        """
        if not self.editor.views_differ():
            return self.editor.view
        box = QMessageBox(self)
        box.setWindowTitle("Which version?")
        box.setText("This page has corrections you accepted.")
        box.setInformativeText(
            "The clean copy applies them. The exact transcript keeps the "
            "writer's own spelling, exactly as it is on the page."
        )
        clean = box.addButton("Clean copy", QMessageBox.ButtonRole.AcceptRole)
        exact = box.addButton("Exact transcript", QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(clean)
        box.exec()
        clicked = box.clickedButton()
        if clicked is clean:
            return CLEAN
        if clicked is exact:
            return EXACT
        return None

    def _save_path(self, suffix: str, label: str, suggest: str) -> Path | None:
        start = str((self.source.parent if self.source else Path.home()) / suggest)
        path, _ = QFileDialog.getSaveFileName(self, "Save as", start, f"{label} (*{suffix})")
        if not path:
            return None
        chosen = Path(path)
        return chosen if chosen.suffix.lower() == suffix else chosen.with_suffix(suffix)

    def export(self, kind: str) -> None:
        """Save the draft. ``kind`` is pdf, docx, searchable-pdf or json."""
        if self.page is None or not self.page.recognized:
            QMessageBox.information(self, "Nothing to save", "Read a page first.")
            return
        stale = self.editor.pending_lines()
        if stale and not self._confirm(
            "Save with lines not re-read?",
            f"{len(stale)} line(s) have a box you moved but have not read again, so "
            "their text is the old reading. Save anyway?",
        ):
            return
        if kind == "json":
            self._export_review_json()
            return

        view = self._chosen_view() if kind != "searchable-pdf" else self.editor.view
        if view is None:
            return
        text = self.editor.text_in(view)
        tag = "" if view == EXACT else ".clean"
        stem = self.source.stem if self.source else "page"
        target: Path | None = None
        try:
            if kind == "pdf":
                target = self._save_path(".pdf", "PDF", f"{stem}{tag}.pdf")
                if target is None:
                    return
                write_pdf(target, [text], title=stem)
            elif kind == "docx":
                target = self._save_path(".docx", "Word document", f"{stem}{tag}.docx")
                if target is None:
                    return
                write_docx(target, [text])
            elif kind == "searchable-pdf":
                target = self._save_path(".pdf", "Searchable PDF", f"{stem}.searchable.pdf")
                if target is None:
                    return
                self._export_searchable(target)
            else:
                raise ValueError(f"Unknown export: {kind}")
        except Exception as error:  # a save that fails must say so, not fail quietly
            QMessageBox.warning(self, "Could not save", f"{target}\n\n{error}")
            return
        if target is None:
            return
        self.status.setText(f"Saved {target.name}")

    def _export_searchable(self, target: Path) -> None:
        """The page image with the approved text laid over it invisibly.

        Reads the worker's document from this thread, which is safe only because
        a save is impossible while a line is being read - see the sharing note
        at the top of ``worker.py``.
        """
        document = self.reader.worker.document if self.reader is not None else None
        if document is None:
            raise RuntimeError("The page is no longer open.")
        texts = self.editor.line_texts(self.editor.view)
        per_page = [texts if page is self.page else None for page in document.pages]
        write_searchable_pdf(target, document, line_texts=per_page)

    def _export_review_json(self) -> None:
        """The developer record: the whole bundle through the pipeline's exporter."""
        from src.application.mvp_pipeline import export_document

        folder = QFileDialog.getExistingDirectory(self, "Choose a folder for the review bundle")
        if not folder:
            return
        document = self.reader.worker.document if self.reader is not None else None
        if document is None:
            QMessageBox.warning(self, "Could not save", "The page is no longer open.")
            return
        # The bundle reads page.corrected_text / clean_text, which the editor
        # does not write back, so they are set from the draft first.
        self.page.corrected_text = self.editor.text_in(EXACT)
        self.page.clean_text = self.editor.text_in(CLEAN)
        try:
            written = export_document(document, folder)
        except Exception as error:
            QMessageBox.warning(self, "Could not save", str(error))
            return
        QMessageBox.information(self, "Saved", f"Review bundle written to\n{written}")

    def _show_build(self) -> None:
        from src.config import APP_CHECKPOINT, APP_DEFAULT_DECODER

        QMessageBox.information(
            self, "Build", f"Checkpoint:\n{APP_CHECKPOINT}\n\nDecoder: {APP_DEFAULT_DECODER}",
        )

    # -------------------------------------------------------------- shutdown

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if self.reader is not None:
            self.reader.stop()
        super().closeEvent(event)


def run(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    # Before anything else, including Qt: a windowed build has no stdout or
    # stderr, so until this is installed any failure is a silent exit.
    from src.app_qt.diagnostics import LOGGER, install_qt_handler, start_logging

    log_path = start_logging("run")

    # Before anything imports torch. In the frozen app a runtime hook has
    # already done this, earlier than any of our code can run; from source
    # this is the earliest point. See src/app_qt/runtime.py.
    from src.app_qt.runtime import configure_threads

    applied = configure_threads()
    LOGGER.info("thread settings: set %s", applied or "nothing (already set)")

    from PySide6.QtWidgets import QApplication

    install_qt_handler()

    parser = argparse.ArgumentParser(description=APP_NAME)
    parser.add_argument("file", nargs="?", type=Path, help="A picture or PDF to open at startup.")
    parser.add_argument("--dev", action="store_true", help="Show the developer menu and confidence figures.")
    parser.add_argument("--selftest", action="store_true",
                        help="Check this build end to end and exit, without opening a window.")
    parser.add_argument("--report", type=Path, help="Where --selftest writes its report.")
    parser.add_argument("--image", type=Path, help="A line crop for --selftest to read.")
    parser.add_argument("--expect", help="The text --selftest should read from --image.")
    parser.add_argument("--fetch", action="store_true",
                        help="With --selftest: download a missing model instead of failing, "
                             "so the first-run experience itself is under test.")
    parser.add_argument("--page", type=Path,
                        help="With --selftest: run the whole app flow on this page "
                             "headless - detect the lines, read them through the worker "
                             "thread, and export - which is where a GUI-only crash shows.")
    args = parser.parse_args(argv)

    if args.selftest:
        # Before QApplication: a self-test must not need a display, so it can
        # run over a remote session or in a build pipeline.
        from src.app_qt.selftest import run_selftest

        return run_selftest(args.report, args.image, args.expect, args.fetch, args.page)

    LOGGER.info("starting the window (dev=%s, file=%s)", args.dev, args.file)
    app = QApplication(sys.argv[:1])
    app.setStyleSheet(stylesheet())
    icon = asset_path("icon.ico")
    if icon.is_file():  # the taskbar reads this one, the window its own
        app.setWindowIcon(QIcon(str(icon)))

    # The splash belongs to a normal launch only: --selftest returned above,
    # and --infer/--infer-server never reach this module at all (the dispatch
    # is at the top of scripts/run_app.py, before Qt is imported).
    from src.app_qt.splash import MINIMUM_MS, show_splash

    splash = show_splash()
    if splash is None:
        window = MainWindow(dev=args.dev)
        if args.file is not None:
            window.set_source(args.file)
        window.show()
    else:
        app.processEvents()  # paint the first frame before the window is built
        window = MainWindow(dev=args.dev)
        if args.file is not None:
            window.set_source(args.file)

        # Two things must happen before the window appears, in either order:
        # the animation finishes, and the splash has been up long enough not to
        # flash past. The handover is driven by whichever lands last.
        state = {"animation": False, "minimum": False, "handed_over": False}

        def hand_over() -> None:
            if not all((state["animation"], state["minimum"])) or state["handed_over"]:
                return
            state["handed_over"] = True
            splash.fade_out(window.show)

        def animation_done() -> None:
            state["animation"] = True
            hand_over()

        def minimum_passed() -> None:
            state["minimum"] = True
            hand_over()

        splash.finished.connect(animation_done)
        QTimer.singleShot(MINIMUM_MS, minimum_passed)

    code = app.exec()
    LOGGER.info("the window closed with code %s (log: %s)", code, log_path)
    return code
