"""Open the v1.0 draft editor on a fabricated page, with no model and no GPU.

This is the first reviewable slice of the PySide6 rebuild: the draft, the three
highlight colours, the click and right-click menus, F8, and the exact/clean
toggle. Nothing here touches OCR - the page is invented so the widget can be
tried on any machine in a second.

    .\\.venv\\Scripts\\python.exe scripts/run_qt_draft_demo.py

What to try:
  * click a coloured word, or right-click any word, for its menu;
  * F8 and Shift+F8 to walk the flagged words;
  * the Exact/Clean toggle - accept a purple or blue suggestion first, then
    switch, and watch the exact transcript stay as written;
  * type anywhere. The line you type in gives up its highlights (that is the
    documented compromise) and the rest of the page keeps them.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.app_qt.draft_editor import DraftEditor  # noqa: E402
from src.app_qt.palette import BY_NAME, HAIRLINE, LEGEND, MUTED, stylesheet  # noqa: E402
from src.application.review import CLEAN, EXACT, ReviewWord, Suggestion  # noqa: E402

# Invented lines. They must not reuse benchmark vocabulary or phrasing
# (CLAUDE.md hard rule 8), so they are ordinary sentences written for this file.
DEMO_LINES: list[tuple[str, bool]] = [
    ("The weather turned cold on Tuesday morning, so", False),
    ("we moved the whole rehearsai indoors and their", False),
    ("was barely enough room for the piano.", False),
    ("Afterwards everyone agreed it had gone recieved well,", True),
    ("even the parts nobody had practised.", False),
]


def _word(line: int, index: int, raw: str, text: str, **kwargs) -> ReviewWord:
    start = text.index(raw)
    return ReviewWord(line=line, index=index, raw=raw, char_span=(start, start + len(raw)), **kwargs)


def demo_words() -> list[ReviewWord]:
    """One word of each kind, so every colour and every menu branch is reachable."""
    return [
        # Yellow: the OCR is unsure what it says, and offers other readings.
        _word(0, 4, "Tuesday", DEMO_LINES[0][0], confidence=0.21, doubtful=True,
              alternatives=("Thursday", "Tuesdays")),
        # Yellow with an underline: unsure, with a B2 replacement pre-filled.
        _word(1, 4, "rehearsai", DEMO_LINES[1][0], confidence=0.24,
              suggestion=Suggestion("rehearsal", "closest dictionary word", "language_model")),
        # Blue: probably the wrong word of a confusable pair.
        _word(1, 7, "their", DEMO_LINES[1][0], confidence=0.95,
              grammar=Suggestion("there", '"there" scores far better here than "their"', "grammar")),
        # Purple: the writer's own spelling, as a tracked change.
        _word(3, 5, "recieved", DEMO_LINES[3][0], confidence=0.93,
              spelling=Suggestion("received", "not in the dictionary", "dictionary")),
        # Untouched, for contrast.
        _word(4, 3, "practised", DEMO_LINES[4][0], confidence=0.97),
    ]


def legend() -> QWidget:
    bar = QWidget()
    layout = QHBoxLayout(bar)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(16)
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


class DemoWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Draft editor - preview")
        self.resize(900, 640)

        self.editor = DraftEditor()
        self.editor.set_page(DEMO_LINES, demo_words())

        self.status = QLabel()
        self.status.setProperty("role", "hint")

        self.toggle = QPushButton("Show clean copy")
        self.toggle.clicked.connect(self._toggle)
        walk = QPushButton("Next issue (F8)")
        walk.clicked.connect(lambda: self.editor.step_issue(1))

        title = QLabel("Your draft")
        title.setProperty("role", "title")
        hint = QLabel("Click a coloured word, or just start typing. F8 walks the flagged words.")
        hint.setProperty("role", "hint")

        rule = QFrame()
        rule.setFrameShape(QFrame.Shape.HLine)
        rule.setStyleSheet(f"color: {HAIRLINE};")

        buttons = QHBoxLayout()
        buttons.addWidget(self.toggle)
        buttons.addWidget(walk)
        buttons.addStretch(1)
        buttons.addWidget(self.status)

        body = QVBoxLayout()
        body.setContentsMargins(28, 24, 28, 24)
        body.setSpacing(12)
        body.addWidget(title)
        body.addWidget(hint)
        body.addWidget(legend())
        body.addWidget(rule)
        body.addWidget(self.editor, 1)
        body.addLayout(buttons)

        container = QWidget()
        container.setLayout(body)
        self.setCentralWidget(container)

        self.editor.decisionMade.connect(lambda _: self._refresh())
        self.editor.lineReleased.connect(self._on_release)
        self.editor.currentChanged.connect(lambda _: self._refresh())
        self._refresh()
        self.editor.setFocus(Qt.FocusReason.OtherFocusReason)

    def _toggle(self) -> None:
        view = self.editor.toggle_view()
        self.toggle.setText("Show exact transcript" if view == CLEAN else "Show clean copy")
        self._refresh()

    def _on_release(self, line: int) -> None:
        self.status.setText(f"Line {line + 1} is yours now - highlights dropped there.")

    def _refresh(self) -> None:
        view = "clean copy" if self.editor.view == CLEAN else "exact transcript"
        released = len(self.editor.released_lines())
        extra = f" - {released} line(s) edited by hand" if released else ""
        self.status.setText(f"{self.editor.summary()} - showing the {view}{extra}")


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyleSheet(stylesheet())
    window = DemoWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
