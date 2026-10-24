"""Tk-level checks for the B3 review editor: highlights, decisions, typed edits, linking."""

import tempfile
import tkinter as tk
import unittest
from pathlib import Path

from src.application.review import EDITED, KEPT, PENDING, REPLACED, ReviewWord, Suggestion
from src.application.review_editor import ReviewEditor

LINES = [("Dear Sarah, the weather", False), ("is fine today", True)]


def _words():
    return [
        ReviewWord(0, 1, "Sarah,", 0.2, ("Sara,",), True, None, (5, 11)),
        ReviewWord(0, 3, "weather", 0.95, (), False, None, (16, 23)),
        ReviewWord(1, 1, "fine", 0.3, ("fire",), True, Suggestion("fire", "test", "beam"), (3, 7)),
    ]


class ReviewEditorTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as error:  # no display
            self.skipTest(f"Tk unavailable: {error}")
        self.root.withdraw()
        self.temporary = tempfile.TemporaryDirectory()
        self.lines_selected = []
        self.words = _words()
        self.editor = ReviewEditor(
            self.root, LINES, self.words,
            user_dictionary_path=Path(self.temporary.name) / "dict.txt",
            on_line_selected=self.lines_selected.append,
        )

    def tearDown(self):
        self.root.destroy()
        self.temporary.cleanup()

    def _flush(self):
        self.root.update()

    def _tags(self, word):
        return set(self.editor.text.tag_names(f"{word.key}.first"))

    def test_text_shows_suggestion_applied_and_paragraph_break(self):
        self.assertEqual(self.editor.get_text(), "Dear Sarah, the weather\n\nis fire today")
        sarah, weather, fine = self.words
        self.assertIn("doubtful", self._tags(sarah))
        self.assertIn("suggested", self._tags(fine))
        self.assertFalse({"doubtful", "suggested", "edited"} & self._tags(weather))

    def test_choose_alternative_updates_text_and_style(self):
        sarah = self.words[0]
        self.editor._decide(sarah, sarah.choose, "Sara,")
        self._flush()
        self.assertTrue(self.editor.get_text().startswith("Dear Sara, the"))
        self.assertEqual(sarah.status, REPLACED)
        self.assertIn("edited", self._tags(sarah))
        self.assertEqual(sarah.raw, "Sarah,")

    def test_typing_inside_a_word_is_tracked_as_edit(self):
        weather = self.words[1]
        self.editor.text.insert(f"{weather.key}.first + 2c", "X")
        self._flush()
        self.assertEqual((weather.final, weather.status), ("weXather", EDITED))
        self.assertIn("edited", self._tags(weather))

    def test_programmatic_changes_are_not_counted_as_typing(self):
        fine = self.words[2]
        self.editor._decide(fine, fine.reject)
        self._flush()
        self.assertEqual(fine.history, ["rejected"])
        self.assertTrue(self.editor.get_text().endswith("is fine today"))

    def test_navigation_accept_and_reject_all(self):
        sarah, _, fine = self.words
        self.assertIs(self.editor.step_issue(1), sarah)
        self.assertEqual(self.lines_selected[-1], 0)
        self.assertIs(self.editor.step_issue(1), fine)
        self.assertEqual(self.editor.reject_all(), 1)
        self.assertEqual(self.editor.summary(), "0 suggestions, 1 doubtful word")
        self.assertEqual(self.editor.accept_all(), 1)
        self._flush()
        self.assertEqual(sarah.status, KEPT)
        self.assertEqual(self.editor.summary(), "0 suggestions, 0 doubtful words")
        self.assertEqual(self.editor.get_text(), "Dear Sarah, the weather\n\nis fine today")
        self.assertFalse(self.editor.text.tag_ranges("doubtful"))

    def test_menu_offers_alternatives_and_actions(self):
        menu = self.editor.build_menu(self.words[0])
        labels = [menu.entrycget(i, "label") for i in range(menu.index("end") + 1) if menu.type(i) == "command"]
        self.assertIn("Sara,", labels)
        self.assertIn("Edit…", labels)
        self.assertIn("Add to dictionary", labels)
        self.assertIn("Ignore", labels)

    def test_add_to_dictionary_clears_flag_and_saves(self):
        sarah = self.words[0]
        self.editor._add_to_dictionary(sarah)
        self.assertEqual(sarah.status, KEPT)
        self.assertEqual((Path(self.temporary.name) / "dict.txt").read_text(encoding="utf-8"), "Sarah,\n")
        self.assertEqual(self.words[2].status, PENDING)  # other words untouched

    def test_focus_line_reports_line_under_cursor(self):
        self.editor.focus_line(1)
        self.assertEqual(self.editor.line_at("insert"), 1)


if __name__ == "__main__":
    unittest.main()
