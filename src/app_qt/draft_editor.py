"""The draft: a normal editable text area that happens to carry highlights.

FINAL_APP_SPEC section 4 puts the order plainly - "editable first, highlights
second". So this is a plain ``QTextEdit`` the user can click into and type in at
any moment, and the highlighting is decoration laid over it, never a mode that
has to be left first.

The structured model is ``src.application.review``: a page is a list of raw line
texts plus the ``ReviewWord`` objects that know their character spans within
them. While the document still matches what that model renders, every word can
be located, highlighted, clicked and decided. The moment the user types freely
in a line, that line's words can no longer be trusted to sit where the model
says, so the line is **released**: its highlights are dropped and its words are
untracked. Only the edited line is released, not the page, and nothing the user
typed is ever rewritten. This is the one real compromise in the port and it is
deliberate - the alternative is a read-only pane, which the spec rules out.
"""

from __future__ import annotations

from typing import Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import (
    QAction,
    QColor,
    QFont,
    QKeySequence,
    QTextCharFormat,
    QTextCursor,
    QTextDocument,
)
from PySide6.QtWidgets import QInputDialog, QMenu, QTextEdit

from src.app_qt.palette import (
    BY_NAME,
    CURRENT_OUTLINE,
    STALE_INK,
    DRAFT_FONT_FAMILIES,
    DRAFT_FONT_POINT_SIZE,
    HAIRLINE,
    INK,
    PAPER,
)
from src.application.review import (
    ACCEPTED,
    CLEAN,
    EXACT,
    PENDING,
    ReviewWord,
    describe,
    explain,
    issue_summary,
    line_segments,
    next_issue,
)
from src.application.review_editor import style_for


def _format(style: str | None) -> QTextCharFormat:
    """The character format for one highlight name, or a plain one for None."""
    fmt = QTextCharFormat()
    if style is None:
        fmt.setBackground(QColor(PAPER))
        fmt.setForeground(QColor(INK))
        fmt.setFontUnderline(False)
        return fmt
    highlight = BY_NAME[style]
    fmt.setBackground(QColor(highlight.background))
    fmt.setForeground(QColor(highlight.foreground))
    fmt.setFontUnderline(highlight.underline)
    if highlight.underline:
        fmt.setUnderlineStyle(QTextCharFormat.UnderlineStyle.DotLine)
    return fmt


class DraftEditor(QTextEdit):
    """An editable draft with word-level highlights and per-word decisions."""

    decisionMade = Signal(object)  # a ReviewWord was decided
    currentChanged = Signal(object)  # the focused word changed (may be None)
    lineReleased = Signal(int)  # a line left the structured model after free typing
    lineChanged = Signal(int)  # the caret moved into a different page line
    viewChanged = Signal(str)

    def __init__(self, parent=None, *, dev: bool = False) -> None:
        super().__init__(parent)
        # Developer surface is opt-in (FINAL_APP_SPEC section 1): with dev off,
        # no confidence figure, decoder name or threshold ever reaches the UI.
        self.dev = dev
        # Set by the main window: where "Never flag this word" remembers a word.
        # Without one the dismissal lasts for this page only.
        self.dictionary_sink: object | None = None
        self._lines: list[tuple[str, bool]] = []
        self._words: list[ReviewWord] = []
        self._spans: list[tuple[int, int, ReviewWord]] = []  # (start, end, word), in document order
        self._released: set[int] = set()
        # What the user actually typed in each released line. Without this a
        # re-render - a view toggle, a re-read, a box edit - would put the
        # model's raw text back and silently throw their typing away.
        self._edited: dict[int, str] = {}
        # Lines whose box moved but which have not been read again. Their text
        # is stale, so it is drawn as stale rather than left to look current.
        self._pending: set[int] = set()
        self._line = -1
        self._view = EXACT
        self._current: ReviewWord | None = None
        self._rendering = False

        font = QFont()
        font.setFamilies(list(DRAFT_FONT_FAMILIES))
        font.setPointSize(DRAFT_FONT_POINT_SIZE)
        self.setFont(font)
        self.setAcceptRichText(False)
        self.setLineWrapMode(QTextEdit.LineWrapMode.WidgetWidth)
        self.setTabChangesFocus(True)
        self.setMouseTracking(True)
        self.setStyleSheet(
            f"QTextEdit {{ background: {PAPER}; color: {INK};"
            f" border: 1px solid {HAIRLINE}; border-radius: 10px; padding: 18px 22px;"
            f" selection-background-color: #cfe0ff; selection-color: {INK}; }}"
        )
        self.document().setDocumentMargin(0)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.DefaultContextMenu)
        self.document().contentsChange.connect(self._on_contents_change)
        self.cursorPositionChanged.connect(self._on_cursor_moved)

    # ---------------------------------------------------------------- content

    def set_page(self, lines: Sequence[tuple[str, bool]], words: Sequence[ReviewWord]) -> None:
        """Replace the draft with one page. Clears every release and decision focus."""
        self._lines = list(lines)
        self._words = list(words)
        self._released.clear()
        self._edited.clear()
        self._current = None
        self._render()
        self.currentChanged.emit(None)

    @property
    def view(self) -> str:
        return self._view

    def set_view(self, view: str) -> None:
        """Switch between the exact transcript and the clean copy."""
        if view not in (EXACT, CLEAN) or view == self._view:
            return
        self._view = view
        self._render()
        self.viewChanged.emit(view)

    def toggle_view(self) -> str:
        self.set_view(CLEAN if self._view == EXACT else EXACT)
        return self._view

    def get_text(self) -> str:
        """Exactly what is on screen, user typing included."""
        return self.toPlainText()

    def view_text(self, view: str = EXACT) -> str:
        """The draft in ``view``, built from the document so free edits survive.

        Every still-tracked word contributes its reading in ``view``; everything
        else - gaps, punctuation, and whole lines the user has taken over - is
        the document's own text. So the exact transcript never silently gains a
        correction, and the clean copy never silently loses the user's typing.
        """
        text = self.toPlainText()
        if not self._spans:
            return text
        parts: list[str] = []
        cursor = 0
        for start, end, word in self._spans:
            if start < cursor:
                continue
            parts.append(text[cursor:start])
            parts.append(word.reading(view))
            cursor = end
        parts.append(text[cursor:])
        return "".join(parts)

    def released_lines(self) -> frozenset[int]:
        """Lines the user has typed in freely, which no longer carry highlights."""
        return frozenset(self._released)

    def text_in(self, view: str) -> str:
        """The draft as text in ``view``, without touching the document.

        This, not ``toPlainText()``, is what an export reads: the document holds
        one view at a time, and a reader who edited in the exact transcript must
        still be able to save the clean copy, and the other way round. Released
        lines contribute the user's own typing verbatim in either view - a line
        they rewrote has no tracked words left to differ over.
        """
        out: list[str] = []
        for index, text in enumerate(self.line_texts(view)):
            if self._lines[index][1] and index:
                out.append("")
            out.append(text)
        return "\n".join(out)

    def line_texts(self, view: str) -> list[str]:
        """One string per line region, in page order, with no paragraph blanks.

        This is the per-box view of the draft, which a searchable PDF needs: its
        invisible layer is positioned box by box, so it cannot use the blank
        lines that paragraph breaks add to the readable text.
        """
        by_line: dict[int, list[ReviewWord]] = {}
        for word in self._words:
            by_line.setdefault(word.line, []).append(word)
        texts: list[str] = []
        for index, (raw, _) in enumerate(self._lines):
            if index in self._pending:
                texts.append(raw)
            elif index in self._released:
                texts.append(self._edited.get(index, raw))
            else:
                texts.append("".join(
                    segment for segment, _ in line_segments(raw, by_line.get(index, []), view)
                ))
        return texts

    def views_differ(self) -> bool:
        """True when the clean copy is not the exact transcript, so the choice matters."""
        return self.text_in(EXACT) != self.text_in(CLEAN)

    # ----------------------------------------------------------------- render

    def _render(self) -> None:
        """Rebuild the document from the model, preserving the caret offset."""
        caret = self.textCursor().position()
        scroll = self.verticalScrollBar().value()
        self._rendering = True
        try:
            by_line: dict[int, list[ReviewWord]] = {}
            for word in self._words:
                by_line.setdefault(word.line, []).append(word)

            document = self.document()
            document.clear()
            cursor = QTextCursor(document)
            spans: list[tuple[int, int, ReviewWord]] = []
            plain = _format(None)
            first = True
            for index, (raw, paragraph_before) in enumerate(self._lines):
                if paragraph_before and index:
                    cursor.insertText("\n", plain)
                if not first:
                    cursor.insertText("\n", plain)
                first = False
                if index in self._pending:
                    stale = _format(None)
                    stale.setForeground(QColor(STALE_INK))
                    stale.setFontItalic(True)
                    cursor.insertText(raw or "(not read yet)", stale)
                    continue
                if index in self._released:
                    # A released line is inserted as the user's own text with no
                    # spans: the model no longer claims to know where its words
                    # are, and their typing is what the line now says.
                    cursor.insertText(self._edited.get(index, raw), plain)
                    continue
                for segment, word in line_segments(raw, by_line.get(index, []), self._view):
                    start = cursor.position()
                    cursor.insertText(segment, _format(style_for(word)) if word else plain)
                    if word is not None:
                        spans.append((start, cursor.position(), word))
            self._spans = spans

            # The caret restore stays inside the guard: re-rendering is not a
            # cursor movement, and if it escaped here it would make whichever
            # word sits under the caret the current one, so F8 would start from
            # the top of the page instead of from where the reader is.
            restored = QTextCursor(self.document())
            restored.setPosition(min(caret, self.document().characterCount() - 1))
            self.setTextCursor(restored)
            self.verticalScrollBar().setValue(scroll)
        finally:
            self._rendering = False

        if self._current is not None:
            self._outline(self._current)

    def _outline(self, word: ReviewWord) -> None:
        """Ring the focused word, so it reads on top of any highlight colour."""
        span = self._span_of(word)
        if span is None:
            return
        start, end = span
        cursor = QTextCursor(self.document())
        cursor.setPosition(start)
        cursor.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
        fmt = _format(style_for(word))
        fmt.setUnderlineStyle(QTextCharFormat.UnderlineStyle.SingleUnderline)
        fmt.setUnderlineColor(QColor(CURRENT_OUTLINE))
        fmt.setFontUnderline(True)
        self._rendering = True
        try:
            cursor.setCharFormat(fmt)
        finally:
            self._rendering = False

    # ------------------------------------------------------------------ words

    def _span_of(self, word: ReviewWord) -> tuple[int, int] | None:
        for start, end, candidate in self._spans:
            if candidate is word or candidate.key == word.key:
                return start, end
        return None

    def word_at(self, position: int) -> ReviewWord | None:
        """The tracked word covering a document position, if any."""
        for start, end, word in self._spans:
            if start <= position < end:
                return word
        return None

    def line_at(self, position: int) -> int | None:
        """The page line index a document position falls in."""
        for start, end, word in self._spans:
            if start <= position < end:
                return word.line
        block = self.document().findBlock(position).blockNumber()
        index = 0
        for line, (_, paragraph_before) in enumerate(self._lines):
            if paragraph_before and line:
                index += 1
            if index == block:
                return line
            index += 1
        return None

    @property
    def current(self) -> ReviewWord | None:
        return self._current

    def select(self, word: ReviewWord | None) -> None:
        """Focus a word: scroll to it, ring it, and announce it."""
        previous = self._current
        self._current = word
        if previous is not None and previous is not word:
            self._render()
        if word is None:
            self.currentChanged.emit(None)
            return
        span = self._span_of(word)
        if span is not None:
            cursor = QTextCursor(self.document())
            cursor.setPosition(span[0])
            self.setTextCursor(cursor)
            self.ensureCursorVisible()
            self._outline(word)
        self.currentChanged.emit(word)

    def focus_line(self, line: int) -> None:
        """Put the caret at the start of a page line, for the image-to-text link."""
        for start, _end, word in self._spans:
            if word.line == line:
                cursor = QTextCursor(self.document())
                cursor.setPosition(start)
                self.setTextCursor(cursor)
                self.ensureCursorVisible()
                return
        # A pending or released line has no spans, so fall back to its block.
        block = self._block_of(line)
        if block is not None:
            cursor = QTextCursor(self.document().findBlockByNumber(block))
            self.setTextCursor(cursor)
            self.ensureCursorVisible()

    def _block_of(self, line: int) -> int | None:
        """Which document block a page line was rendered into."""
        block = 0
        for index, (_, paragraph_before) in enumerate(self._lines):
            if paragraph_before and index:
                block += 1
            if index == line:
                return block
            block += 1
        return None

    def set_pending_lines(self, lines) -> None:
        """Mark these lines as awaiting a re-read; their text is shown as stale."""
        fresh = set(lines)
        if fresh != self._pending:
            self._pending = fresh
            self._render()

    def pending_lines(self) -> frozenset[int]:
        return frozenset(self._pending)

    def step_issue(self, step: int = 1) -> ReviewWord | None:
        """Move to the next (or previous) unresolved issue, wrapping around."""
        target = next_issue(self._words, self._current, step)
        self.select(target)
        return target

    def summary(self) -> str:
        return issue_summary(self._words)

    # -------------------------------------------------------------- decisions

    def _decide(self, word: ReviewWord, method: str, *args: str) -> None:
        getattr(word, method)(*args)
        self._render()
        self.decisionMade.emit(word)

    def accept_all_suggestions(self) -> int:
        from src.application.review import accept_all

        changed = accept_all(self._words)
        self._render()
        for word in changed:
            self.decisionMade.emit(word)
        return len(changed)

    def reject_all_suggestions(self) -> int:
        from src.application.review import reject_all

        changed = reject_all(self._words)
        self._render()
        for word in changed:
            self.decisionMade.emit(word)
        return len(changed)

    # ------------------------------------------------------------------- menu

    def build_menu(self, word: ReviewWord) -> QMenu:
        """The actions offered for one word.

        Three decisions, worded for what they do to the page rather than for
        which pass raised them:

        * **Use this correction** - take what is offered.
        * **Keep it as written** - the page is right; stop asking.
        * **Never flag this word** - the page is right and this word is always
          right, so remember it.

        At most one pass can propose on a word (``build_line_words`` makes B2,
        spelling and grammar mutually exclusive), so one pair of labels covers
        all three and the user never has to learn which machine spoke.
        """
        menu = QMenu(self)
        header = menu.addAction(describe(word, dev=self.dev))
        header.setEnabled(False)
        reason = explain(word)
        if reason:
            note = menu.addAction(reason)
            note.setEnabled(False)
        menu.addSeparator()

        proposal = word.suggestion or word.spelling or word.grammar
        if proposal is not None:
            accept, reject = self._decisions_for(word)
            use = QAction("Use this correction", menu)
            use.triggered.connect(lambda: self._decide(word, accept))
            use.setEnabled(self._proposal_status(word) != ACCEPTED)
            menu.addAction(use)
            keep = QAction("Keep it as written", menu)
            keep.triggered.connect(lambda: self._decide(word, reject))
            menu.addAction(keep)
        elif word.status == PENDING:
            keep = QAction("Keep it as written", menu)
            keep.triggered.connect(lambda: self._decide(word, "keep_original"))
            menu.addAction(keep)

        # The raw reading is never offered here: "Keep it as written" already is
        # that choice, and listing it twice under two different names is the
        # confusion this menu was reworded to remove.
        covered = {word.final, word.raw}
        if proposal is not None:
            covered.add(proposal.proposed)
        alternatives = [reading for reading in word.choices if reading not in covered]
        if alternatives:
            menu.addSeparator()
            for reading in alternatives:
                action = QAction(f'Use "{reading}"', menu)
                action.triggered.connect(lambda _=False, r=reading: self._decide(word, "choose", r))
                menu.addAction(action)

        if not menu.actions()[-1].isSeparator():
            menu.addSeparator()
        edit = QAction("Type a different reading...", menu)
        edit.triggered.connect(lambda: self._prompt_edit(word))
        menu.addAction(edit)
        if word.is_issue:
            never = QAction("Never flag this word", menu)
            never.triggered.connect(lambda: self._never_flag(word))
            menu.addAction(never)
        return menu

    @staticmethod
    def _decisions_for(word: ReviewWord) -> tuple[str, str]:
        """The (accept, reject) method names for whichever pass proposed."""
        if word.suggestion is not None:
            return "accept", "reject"
        if word.spelling is not None:
            return "accept_spelling", "reject_spelling"
        return "accept_grammar", "reject_grammar"

    @staticmethod
    def _proposal_status(word: ReviewWord) -> str:
        if word.suggestion is not None:
            return word.status
        if word.spelling is not None:
            return word.spelling_status
        return word.grammar_status

    def _never_flag(self, word: ReviewWord) -> None:
        """Dismiss the flag and, if the app gave us somewhere, remember the word.

        Without a sink this is a dismissal for this page only, which is why the
        main window supplies one - otherwise the label would promise more than
        it does.
        """
        if self.dictionary_sink is not None:
            self.dictionary_sink(word.reading(EXACT))
        self._decide(word, "ignore")

    def _prompt_edit(self, word: ReviewWord) -> None:
        text, ok = QInputDialog.getText(self, "Correct this word", "Reading:", text=word.final)
        if ok and text.strip():
            self._decide(word, "edit", text.strip())

    def contextMenuEvent(self, event) -> None:  # noqa: N802 - Qt naming
        position = self.cursorForPosition(event.pos()).position()
        word = self.word_at(position)
        if word is None:
            super().contextMenuEvent(event)
            return
        self.select(word)
        self.build_menu(word).exec(event.globalPos())

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt naming
        super().mouseReleaseEvent(event)
        if event.button() != Qt.MouseButton.LeftButton:
            return
        word = self.word_at(self.textCursor().position())
        if word is not None and word.is_issue:
            self.select(word)
            self.build_menu(word).exec(event.globalPosition().toPoint())

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt naming
        super().mouseMoveEvent(event)
        word = self.word_at(self.cursorForPosition(event.pos()).position())
        self.setToolTip(describe(word) if word is not None else "")

    # --------------------------------------------------------------- keyboard

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if event.key() == Qt.Key.Key_F8:
            self.step_issue(-1 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1)
            return
        if event.matches(QKeySequence.StandardKey.Find):
            self.step_issue(1)
            return
        super().keyPressEvent(event)

    # ------------------------------------------------------------- user edits

    def _on_cursor_moved(self) -> None:
        if self._rendering:
            return
        position = self.textCursor().position()
        line = self.line_at(position)
        if line is not None and line != self._line:
            self._line = line
            self.lineChanged.emit(line)
        word = self.word_at(self.textCursor().position())
        if word is not self._current and word is not None:
            self._current = word
            self.currentChanged.emit(word)

    def _on_contents_change(self, position: int, removed: int, added: int) -> None:
        """Release any line the user has typed in, and only that line."""
        if self._rendering or not self._lines:
            return
        touched: set[int] = set()
        for offset in (position, max(position + max(added, removed) - 1, position)):
            line = self.line_at(offset)
            if line is not None:
                touched.add(line)
        fresh = {line for line in touched if line not in self._released}
        self._released |= touched
        # Every touched line's text is captured, fresh or not: the second
        # keystroke in an already-released line has to be kept as surely as the
        # first one, or the export would save a half-finished edit.
        self._remember_typing(touched)
        if not fresh:
            return
        self._spans = [span for span in self._spans if span[2].line not in fresh]
        if self._current is not None and self._current.line in fresh:
            self._current = None
            self.currentChanged.emit(None)
        for line in sorted(fresh):
            self.lineReleased.emit(line)

    def _remember_typing(self, lines: set[int]) -> None:
        """Copy each named line's current text out of the document into the model."""
        for line in lines:
            number = self._block_of(line)
            if number is not None:
                self._edited[line] = self.document().findBlockByNumber(number).text()
