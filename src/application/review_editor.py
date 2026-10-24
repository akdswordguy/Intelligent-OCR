"""Word-style review editor (spec B3): a Tk Text with highlighted, clickable words.

The decision logic lives in ``src.application.review``; this widget only shows
it. Each word occupies a range tagged with its key (``w<line>_<index>``) and
its line (``line<index>``), so Tk keeps the positions correct while the user
types anywhere. Typed changes inside a word are recorded as user edits.

Highlights:
- yellow background: low-confidence word, unchanged (pending);
- green underline: suggested correction, shown applied (pending; B2);
- grey background: word the user changed (picked an alternative or typed);
- blue outline: the issue currently selected with Next / Previous.
"""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable, Sequence
from pathlib import Path
from tkinter import simpledialog, ttk

from src.application.review import (
    EDITED,
    PENDING,
    REPLACED,
    ReviewWord,
    accept_all,
    add_to_user_dictionary,
    describe,
    issue_summary,
    line_segments,
    next_issue,
    reject_all,
)

STYLE_TAGS = ("doubtful", "suggested", "edited")


def style_for(word: ReviewWord) -> str | None:
    if word.status == PENDING:
        return "suggested" if word.suggestion is not None else "doubtful"
    if word.status in (EDITED, REPLACED):
        return "edited"
    return None


class ReviewEditor(ttk.Frame):
    """Editable final text for one page, with its review words."""

    def __init__(
        self,
        parent: tk.Misc,
        lines: Sequence[tuple[str, bool]],
        words: list[ReviewWord],
        *,
        user_dictionary_path: Path,
        on_line_selected: Callable[[int | None], None] = lambda _line: None,
        on_change: Callable[[], None] = lambda: None,
        on_hint: Callable[[str], None] = lambda _text: None,
    ) -> None:
        """``lines``: (raw text, paragraph_before) per line region, in page order."""
        super().__init__(parent)
        self.words = words
        self.user_dictionary_path = user_dictionary_path
        self.on_line_selected = on_line_selected
        self.on_change = on_change
        self.on_hint = on_hint
        self.current: ReviewWord | None = None
        self._by_key = {word.key: word for word in words}

        self.text = tk.Text(self, wrap=tk.WORD, undo=True, font=("Segoe UI", 12), spacing1=2, spacing3=2)
        scroll = ttk.Scrollbar(self, orient=tk.VERTICAL, command=self.text.yview)
        self.text.configure(yscrollcommand=scroll.set)
        self.text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.text.tag_configure("doubtful", background="#fff2a8")
        self.text.tag_configure("suggested", underline=True, foreground="#0b6e2e")
        self.text.tag_configure("edited", background="#e3e3e3", foreground="#444444")
        self.text.tag_configure("current", borderwidth=1, relief=tk.SOLID, background="#cfe3ff")
        self.text.tag_configure("line_focus", background="#f4f8ff")
        self.text.tag_raise("current")
        self.text.tag_lower("line_focus")

        self._fill(lines)
        self.text.edit_reset()
        self.text.edit_modified(False)
        self.text.bind("<<Modified>>", self._on_modified)
        self.text.bind("<ButtonRelease-1>", self._on_click)
        self.text.bind("<Button-3>", self._on_right_click)
        self.text.bind("<KeyRelease>", lambda _event: self._sync_line())
        self.text.bind("<Motion>", self._on_motion)

    # ----- content -----
    def _fill(self, lines: Sequence[tuple[str, bool]]) -> None:
        by_line: dict[int, list[ReviewWord]] = {}
        for word in self.words:
            by_line.setdefault(word.line, []).append(word)
        for index, (raw, paragraph_before) in enumerate(lines):
            if index:
                self.text.insert(tk.END, "\n")
            if paragraph_before:
                self.text.insert(tk.END, "\n")
            line_tag = f"line{index}"
            for segment, word in line_segments(raw, by_line.get(index, [])):
                tags: tuple[str, ...] = (line_tag,)
                if word is not None:
                    style = style_for(word)
                    tags = (line_tag, word.key) + ((style,) if style else ())
                self.text.insert(tk.END, segment, tags)
            if not raw:
                # Empty OCR still needs a tagged anchor so the line can be found and linked.
                self.text.insert(tk.END, " ", (line_tag,))

    def get_text(self) -> str:
        return self.text.get("1.0", "end-1c")

    def _range(self, word: ReviewWord) -> tuple[str, str] | None:
        ranges = self.text.tag_ranges(word.key)
        return (str(ranges[0]), str(ranges[-1])) if ranges else None

    def apply(self, word: ReviewWord) -> None:
        """Write the word's final reading into the text and restyle it."""
        span = self._range(word)
        if span is None:
            return  # the user deleted the whole word; nothing to anchor to
        start, end = span
        if self.text.get(start, end) != word.final and word.final:
            line_tag = next(tag for tag in self.text.tag_names(start) if tag.startswith("line"))
            self.text.delete(start, end)
            self.text.insert(start, word.final, (line_tag, word.key))
            span = self._range(word)
            if span is None:
                return
            start, end = span
        for tag in STYLE_TAGS:
            self.text.tag_remove(tag, start, end)
        style = style_for(word)
        if style:
            self.text.tag_add(style, start, end)
        self.on_change()

    def _on_modified(self, _event: tk.Event) -> None:
        if not self.text.edit_modified():
            return
        changed = False
        for word in self.words:
            span = self._range(word)
            current = self.text.get(*span) if span else ""
            if current != word.final:
                word.edit(current)
                if span:
                    for tag in STYLE_TAGS:
                        self.text.tag_remove(tag, *span)
                    self.text.tag_add("edited", *span)
                changed = True
        self.text.edit_modified(False)
        if changed:
            self.on_change()

    # ----- selection and linking -----
    def word_at(self, index: str) -> ReviewWord | None:
        for tag in self.text.tag_names(index):
            if tag in self._by_key:
                return self._by_key[tag]
        return None

    def line_at(self, index: str) -> int | None:
        for tag in self.text.tag_names(index):
            if tag.startswith("line") and tag[4:].isdigit():
                return int(tag[4:])
        return None

    def _sync_line(self) -> None:
        self.on_line_selected(self.line_at("insert"))

    def focus_line(self, line: int) -> None:
        """Scroll to a line (e.g. after a click on its box) and tint it."""
        ranges = self.text.tag_ranges(f"line{line}")
        self.text.tag_remove("line_focus", "1.0", tk.END)
        if ranges:
            self.text.tag_add("line_focus", ranges[0], ranges[-1])
            self.text.see(ranges[0])
            self.text.mark_set("insert", ranges[0])

    def select(self, word: ReviewWord | None) -> None:
        self.current = word
        self.text.tag_remove("current", "1.0", tk.END)
        if word is None:
            return
        span = self._range(word)
        if span:
            self.text.tag_add("current", *span)
            self.text.see(span[0])
            self.text.mark_set("insert", span[0])
        self.on_line_selected(word.line)
        self.on_hint(f"'{word.final}': {describe(word)}")

    def step_issue(self, step: int) -> ReviewWord | None:
        word = next_issue(self.words, self.current, step)
        self.select(word)
        if word is None:
            self.on_hint("No issues left on this page.")
        return word

    def accept_all(self) -> int:
        changed = accept_all(self.words)
        for word in changed:
            self.apply(word)
        self.select(None)
        return len(changed)

    def reject_all(self) -> int:
        changed = reject_all(self.words)
        for word in changed:
            self.apply(word)
        self.select(None)
        return len(changed)

    def summary(self) -> str:
        return issue_summary(self.words)

    # ----- mouse -----
    def _on_motion(self, event: tk.Event) -> None:
        word = self.word_at(f"@{event.x},{event.y}")
        if word is not None and style_for(word):
            self.on_hint(f"'{word.final}': {describe(word)}  (click for options)")

    def _on_click(self, event: tk.Event) -> None:
        self._sync_line()
        if self.text.tag_ranges(tk.SEL):
            return  # the user is selecting text, not asking for options
        word = self.word_at(f"@{event.x},{event.y}")
        if word is not None and style_for(word):
            self.select(word)
            self.show_menu(word, event.x_root, event.y_root)

    def _on_right_click(self, event: tk.Event) -> str:
        word = self.word_at(f"@{event.x},{event.y}")
        if word is not None:
            self.select(word)
            self.show_menu(word, event.x_root, event.y_root)
        return "break"

    def build_menu(self, word: ReviewWord) -> tk.Menu:
        menu = tk.Menu(self, tearoff=False)
        menu.add_command(label=describe(word), state=tk.DISABLED)
        menu.add_separator()
        for choice in word.choices:
            label = f"{choice}   (original OCR)" if choice == word.raw else choice
            menu.add_command(label=label, command=lambda value=choice: self._decide(word, word.choose, value))
        if word.choices:
            menu.add_separator()
        if word.suggestion is not None and word.status == PENDING:
            menu.add_command(label=f"Accept '{word.suggestion.proposed}'", command=lambda: self._decide(word, word.accept))
        menu.add_command(label=f"Keep original '{word.raw}'", command=lambda: self._decide(word, word.keep_original))
        menu.add_command(label="Edit…", command=lambda: self._edit(word))
        menu.add_command(label="Add to dictionary", command=lambda: self._add_to_dictionary(word))
        menu.add_command(label="Ignore", command=lambda: self._decide(word, word.ignore))
        return menu

    def show_menu(self, word: ReviewWord, x: int, y: int) -> None:
        menu = self.build_menu(word)
        try:
            menu.tk_popup(x, y)
        finally:
            menu.grab_release()

    def _decide(self, word: ReviewWord, action: Callable[..., str], *args: str) -> None:
        action(*args)
        self.apply(word)
        self.select(word)

    def _edit(self, word: ReviewWord) -> None:
        value = simpledialog.askstring("Edit word", f"OCR read '{word.raw}'. Correct reading:", initialvalue=word.final, parent=self)
        if value and value.strip():
            self._decide(word, word.edit, value.strip())

    def _add_to_dictionary(self, word: ReviewWord) -> None:
        add_to_user_dictionary(self.user_dictionary_path, word.final)
        # The same word elsewhere on the page is no longer doubtful either.
        for other in self.words:
            if other.is_issue and other.suggestion is None and other.final == word.final:
                other.keep_original()
                self.apply(other)
        if word.is_issue:
            self._decide(word, word.keep_original)
        self.on_hint(f"Added '{word.final}' to the user dictionary; it will not be flagged again.")
