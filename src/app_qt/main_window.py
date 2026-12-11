"""The application window: pick a page, read it, edit the draft, export.

Three screens in a QStackedWidget, because the spec asks for one button and a
draft, not a toolbar of stages (FINAL_APP_SPEC sections 1-3):

* **Start** - take a picture or choose a file, then one "Read page" button.
* **Reading** - the honest progress screen. A page is minutes of work on CPU,
  so it names the stage and counts lines read out of lines found, and offers a
  Stop that actually stops.
* **Draft** - the editable draft, the legend, the exact/clean toggle, and the
  two export buttons.

The developer surface (checkpoint path, decoder, confidence figures, the review
JSON) appears only with ``--dev``.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from src.app_qt.draft_editor import DraftEditor
from src.app_qt.palette import BY_NAME, HAIRLINE, LEGEND, MUTED, stylesheet
from src.application.review import CLEAN, EXACT, add_to_user_dictionary, load_user_dictionary

READABLE = "Pictures and PDFs (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.pdf)"
START, READING, DRAFT = 0, 1, 2


def _label(text: str, role: str = "") -> QLabel:
    label = QLabel(text)
    if role:
        label.setProperty("role", role)
    label.setWordWrap(True)
    return label


def legend_bar() -> QWidget:
    """What the three colours mean. Shown with the draft, not before it."""
    bar = QWidget()
    layout = QHBoxLayout(bar)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(14)
    for name in LEGEND:
        highlight = BY_NAME[name]
        chip = QLabel(f" {highlight.label} ")
        chip.setStyleSheet(
            f"background: {highlight.background}; color: {highlight.foreground};"
            " border-radius: 4px; padding: 3px 8px;"
        )
        layout.addWidget(chip)
    layout.addStretch(1)
    return bar


class MainWindow(QMainWindow):
    def __init__(self, *, dev: bool = False, dictionary_path: Path | None = None) -> None:
        super().__init__()
        self.dev = dev
        self.dictionary_path = dictionary_path or (Path.home() / ".intelligent-ocr" / "dictionary.txt")
        self.source: Path | None = None
        self.reader = None
        self._pages: list[object] = []

        self.setWindowTitle("Intelligent OCR" + (" [dev]" if dev else ""))
        self.resize(1000, 720)

        self.screens = QStackedWidget()
        self.screens.addWidget(self._start_screen())
        self.screens.addWidget(self._reading_screen())
        self.screens.addWidget(self._draft_screen())
        self.setCentralWidget(self.screens)
        self._build_menu()
        self.screens.setCurrentIndex(START)

    # ----------------------------------------------------------- the screens

    def _start_screen(self) -> QWidget:
        self.chosen = _label("", "hint")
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
        layout.addStretch(2)
        layout.addWidget(_label("Read a page of handwriting", "title"), 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addWidget(
            _label("Take a picture of the page, or open one you already have.", "hint"),
            0, Qt.AlignmentFlag.AlignHCenter,
        )
        layout.addSpacing(22)
        layout.addLayout(pickers)
        layout.addSpacing(10)
        layout.addWidget(self.chosen, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addSpacing(18)
        layout.addLayout(actions)
        layout.addStretch(3)

        screen = QWidget()
        screen.setLayout(layout)
        return screen

    def _reading_screen(self) -> QWidget:
        self.stage_label = _label("", "title")
        self.detail_label = _label("", "hint")
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(8)
        self.bar.setStyleSheet(
            f"QProgressBar {{ border: none; border-radius: 4px; background: {HAIRLINE}; }}"
            "QProgressBar::chunk { border-radius: 4px; background: #2f5fd0; }"
        )
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self.stop_reading)

        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(self.stop_button)

        layout = QVBoxLayout()
        layout.addStretch(2)
        layout.addWidget(self.stage_label, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addSpacing(6)
        layout.addWidget(self.detail_label, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addSpacing(18)
        layout.addWidget(self.bar)
        layout.addStretch(3)
        layout.addLayout(row)
        layout.setContentsMargins(120, 40, 120, 28)

        screen = QWidget()
        screen.setLayout(layout)
        return screen

    def _draft_screen(self) -> QWidget:
        self.editor = DraftEditor(dev=self.dev)
        self.editor.dictionary_sink = self._remember_word
        self.editor.decisionMade.connect(lambda _: self._refresh_status())
        self.editor.currentChanged.connect(lambda _: self._refresh_status())
        self.editor.lineReleased.connect(self._on_release)

        self.status = _label("", "hint")
        self.view_button = QPushButton("Show clean copy")
        self.view_button.clicked.connect(self._toggle_view)
        self.next_button = QPushButton("Next issue (F8)")
        self.next_button.clicked.connect(lambda: self.editor.step_issue(1))

        pdf = QPushButton("Save as PDF")
        pdf.setProperty("role", "primary")
        pdf.clicked.connect(lambda: self.export("pdf"))
        word = QPushButton("Save as Word")
        word.clicked.connect(lambda: self.export("docx"))
        again = QPushButton("Read another page")
        again.clicked.connect(self._restart)

        top = QHBoxLayout()
        top.addWidget(_label("Your draft", "title"))
        top.addStretch(1)
        top.addWidget(self.view_button)
        top.addWidget(self.next_button)

        rule = QFrame()
        rule.setFrameShape(QFrame.Shape.HLine)
        rule.setStyleSheet(f"color: {HAIRLINE};")

        bottom = QHBoxLayout()
        bottom.addWidget(self.status, 1)
        bottom.addWidget(again)
        bottom.addWidget(word)
        bottom.addWidget(pdf)

        layout = QVBoxLayout()
        layout.setContentsMargins(26, 22, 26, 20)
        layout.setSpacing(11)
        layout.addLayout(top)
        layout.addWidget(legend_bar())
        layout.addWidget(rule)
        layout.addWidget(self.editor, 1)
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
        quit_action = QAction("&Quit", self)
        quit_action.setShortcut(QKeySequence.StandardKey.Quit)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        if not self.dev:
            return
        # Everything the spec says to keep off the main screen lives here.
        dev_menu = bar.addMenu("&Developer")
        for text, handler in (
            ("Show the checkpoint and decoder", self._show_build),
            ("Fix the line boxes...", self._fix_layout),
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

    def take_picture(self) -> None:
        """Camera capture. Not built yet - the next slice."""
        QMessageBox.information(
            self, "Take a picture",
            "Camera capture is not wired up yet. Choose a picture or PDF for now.",
        )

    def set_source(self, path: Path) -> None:
        self.source = Path(path)
        self.chosen.setText(self.source.name)
        self.read_button.setEnabled(True)
        self.screens.setCurrentIndex(START)

    # ------------------------------------------------------------ the reading

    def read_page(self) -> None:
        if self.source is None:
            return
        from src.app_qt.worker import PageReader

        self._pages = []
        self.bar.setRange(0, 0)  # indeterminate until a line count is known
        self.stage_label.setText("Getting ready")
        self.detail_label.setText("The first page takes longest - the recogniser loads once.")
        self.stop_button.setEnabled(True)
        self.screens.setCurrentIndex(READING)

        self.reader = PageReader(
            self.source, dev=self.dev, user_dictionary=self._dictionary_words(), parent=self,
        )
        worker = self.reader.worker
        worker.stage.connect(self.stage_label.setText)
        worker.lineProgress.connect(self._on_lines)
        worker.pageProgress.connect(self._on_pages)
        worker.pageReady.connect(self._on_page_ready)
        worker.failed.connect(self._on_failed)
        worker.finished.connect(self._on_finished)
        self.reader.start()

    def stop_reading(self) -> None:
        if self.reader is not None:
            self.reader.cancel()
        self.stop_button.setEnabled(False)
        self.stage_label.setText("Stopping after this line...")

    def _on_lines(self, done: int, total: int) -> None:
        self.bar.setRange(0, max(total, 1))
        self.bar.setValue(done)
        self.detail_label.setText(f"Line {min(done + 1, total)} of {total}")

    def _on_pages(self, done: int, total: int) -> None:
        if total > 1:
            self.setWindowTitle(f"Intelligent OCR - page {min(done + 1, total)} of {total}")

    def _on_page_ready(self, result) -> None:
        self._pages.append(result)
        # Show the first page the moment it is done, rather than making the
        # reader wait for a long PDF to finish.
        if len(self._pages) == 1:
            self.editor.set_page(result.lines, result.review_words)
            self.screens.setCurrentIndex(DRAFT)
            self._refresh_status()

    def _on_failed(self, message: str) -> None:
        QMessageBox.warning(self, "Could not read the page", message)
        self.screens.setCurrentIndex(START)

    def _on_finished(self) -> None:
        if not self._pages:
            self.screens.setCurrentIndex(START)
            return
        self.screens.setCurrentIndex(DRAFT)
        self._refresh_status()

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
        self.status.setText(f"{self.editor.summary()} - showing the {showing}")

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
        self.read_button.setEnabled(self.source is not None)
        self.screens.setCurrentIndex(START)

    # ------------------------------------------------------------- the export

    def export(self, kind: str) -> None:
        """Not built yet - the next slice wires it to export_document()."""
        QMessageBox.information(
            self, "Export",
            f"{kind.upper()} export is the next slice. The draft is safe; nothing was written.",
        )

    def _show_build(self) -> None:
        from src.config import APP_CHECKPOINT, APP_DEFAULT_DECODER

        QMessageBox.information(
            self, "Build",
            f"Checkpoint:\n{APP_CHECKPOINT}\n\nDecoder: {APP_DEFAULT_DECODER}",
        )

    def _fix_layout(self) -> None:
        QMessageBox.information(self, "Fix the line boxes", "Manual line editing is a later slice.")

    # -------------------------------------------------------------- shutdown

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt naming
        """Never leave a running thread behind; Qt warns and can crash on exit."""
        if self.reader is not None:
            self.reader.stop()
        super().closeEvent(event)


def run(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    from PySide6.QtWidgets import QApplication

    parser = argparse.ArgumentParser(description="Intelligent OCR")
    parser.add_argument("file", nargs="?", type=Path, help="A picture or PDF to open at startup.")
    parser.add_argument("--dev", action="store_true", help="Show the developer menu and confidence figures.")
    args = parser.parse_args(argv)

    app = QApplication(sys.argv[:1])
    app.setStyleSheet(stylesheet())
    window = MainWindow(dev=args.dev)
    if args.file is not None:
        window.set_source(args.file)
    window.show()
    return app.exec()
