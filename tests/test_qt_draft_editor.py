"""The Qt draft editor: highlights, decisions, the two views, and free typing.

Runs on Qt's offscreen platform, so it needs no display and is safe in CI.
Skipped entirely when PySide6 is absent, since the training venv is allowed to
not have it.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtWidgets import QApplication
except ImportError:  # pragma: no cover - PySide6 is optional in the training venv
    QApplication = None

from src.application.review import CLEAN, EXACT, PENDING, ReviewWord, Suggestion  # noqa: E402


def _word(index: int, raw: str, start: int, **kwargs) -> ReviewWord:
    return ReviewWord(line=0, index=index, raw=raw, confidence=0.9,
                      char_span=(start, start + len(raw)), **kwargs)


@unittest.skipIf(QApplication is None, "PySide6 is not installed in this environment")
class DraftEditorTests(unittest.TestCase):
    app = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        from src.app_qt.draft_editor import DraftEditor

        self.editor = DraftEditor()
        # "their are two cats" - one doubtful word, one grammar proposal.
        self.text = "their are two cats"
        self.words = [
            _word(0, "their", 0, grammar=Suggestion("there", "confused pair", "grammar")),
            _word(1, "are", 6),
            _word(2, "two", 10, doubtful=True),
            _word(3, "cats", 14, spelling=Suggestion("cats", "dictionary", "dictionary")),
        ]
        self.editor.set_page([(self.text, False)], self.words)

    def tearDown(self) -> None:
        self.editor.deleteLater()

    # ------------------------------------------------------------- rendering

    def test_the_document_is_the_exact_transcript(self) -> None:
        self.assertEqual(self.editor.get_text(), self.text)
        self.assertEqual(self.editor.view, EXACT)

    def test_every_word_is_locatable(self) -> None:
        for word in self.words:
            self.assertIsNotNone(self.editor._span_of(word), word.raw)

    def test_word_at_finds_the_word_under_a_position(self) -> None:
        self.assertEqual(self.editor.word_at(0).raw, "their")
        self.assertEqual(self.editor.word_at(11).raw, "two")
        self.assertIsNone(self.editor.word_at(5), "the gap between words is not a word")

    def test_a_blank_page_renders_without_error(self) -> None:
        from src.app_qt.draft_editor import DraftEditor

        editor = DraftEditor()
        editor.set_page([], [])
        self.assertEqual(editor.get_text(), "")
        editor.deleteLater()

    def test_a_paragraph_break_inserts_a_blank_line(self) -> None:
        from src.app_qt.draft_editor import DraftEditor

        editor = DraftEditor()
        editor.set_page([("one", False), ("two", True)], [])
        self.assertEqual(editor.get_text(), "one\n\ntwo")
        editor.deleteLater()

    def test_the_document_matches_rendered_text(self) -> None:
        from src.application.review import rendered_text

        for view in (EXACT, CLEAN):
            self.editor.set_view(view)
            self.assertEqual(
                self.editor.get_text(),
                rendered_text([(self.text, False)], self.words, view),
                view,
            )

    # ---------------------------------------------------------------- colours

    def test_the_three_passes_get_three_different_colours(self) -> None:
        from src.app_qt.palette import BY_NAME

        colours = {name: BY_NAME[name].background for name in ("doubtful", "spelling", "grammar")}
        self.assertEqual(len(set(colours.values())), 3, colours)

    def test_a_doubtful_word_is_painted_with_the_doubtful_colour(self) -> None:
        from PySide6.QtGui import QColor, QTextCursor

        from src.app_qt.palette import BY_NAME

        start, _ = self.editor._span_of(self.words[2])
        cursor = QTextCursor(self.editor.document())
        cursor.setPosition(start + 1)
        painted = cursor.charFormat().background().color()
        self.assertEqual(painted, QColor(BY_NAME["doubtful"].background))

    def test_a_grammar_word_is_painted_with_the_grammar_colour(self) -> None:
        from PySide6.QtGui import QColor, QTextCursor

        from src.app_qt.palette import BY_NAME

        start, _ = self.editor._span_of(self.words[0])
        cursor = QTextCursor(self.editor.document())
        cursor.setPosition(start + 1)
        painted = cursor.charFormat().background().color()
        self.assertEqual(painted, QColor(BY_NAME["grammar"].background))

    # ------------------------------------------------------------- the views

    def test_the_clean_copy_shows_an_accepted_grammar_change(self) -> None:
        self.editor.set_view(CLEAN)
        self.assertIn("there", self.editor.get_text())
        self.assertNotIn("their", self.editor.get_text())

    def test_the_exact_transcript_never_shows_it(self) -> None:
        self.editor.set_view(CLEAN)
        self.editor.set_view(EXACT)
        self.assertIn("their", self.editor.get_text())

    def test_toggle_view_goes_there_and_back(self) -> None:
        self.assertEqual(self.editor.toggle_view(), CLEAN)
        self.assertEqual(self.editor.toggle_view(), EXACT)

    def test_view_text_reports_both_views_whatever_is_displayed(self) -> None:
        self.assertEqual(self.editor.view_text(EXACT), self.text)
        self.assertEqual(self.editor.view_text(CLEAN), "there are two cats")

    # ----------------------------------------------------------- the decisions

    def test_rejecting_grammar_removes_it_from_the_clean_copy(self) -> None:
        self.editor._decide(self.words[0], "reject_grammar")
        self.assertEqual(self.editor.view_text(CLEAN), self.text)

    def test_a_decision_is_announced(self) -> None:
        seen = []
        self.editor.decisionMade.connect(seen.append)
        self.editor._decide(self.words[2], "keep_original")
        self.assertEqual(seen, [self.words[2]])

    def test_f8_walks_the_issues_in_reading_order(self) -> None:
        first = self.editor.step_issue(1)
        self.assertEqual(first.raw, "their")
        second = self.editor.step_issue(1)
        self.assertEqual(second.raw, "two")
        third = self.editor.step_issue(1)
        self.assertEqual(third.raw, "cats")
        self.assertEqual(self.editor.step_issue(1).raw, "their", "F8 wraps around")

    def test_shift_f8_walks_backwards(self) -> None:
        self.editor.select(self.words[2])
        self.assertEqual(self.editor.step_issue(-1).raw, "their")

    def test_a_resolved_word_leaves_the_issue_walk(self) -> None:
        self.editor._decide(self.words[2], "keep_original")
        visited = {self.editor.step_issue(1).raw for _ in range(3)}
        self.assertNotIn("two", visited)

    def _labels(self, word) -> list[str]:
        return [a.text() for a in self.editor.build_menu(word).actions() if not a.isSeparator()]

    def test_one_pair_of_labels_covers_every_pass(self) -> None:
        """The user should never have to learn which machine raised a flag."""
        for word in (self.words[0], self.words[3]):  # grammar, then spelling
            labels = self._labels(word)
            self.assertIn("Use this correction", labels, word.raw)
            self.assertIn("Keep it as written", labels, word.raw)

    def test_the_three_old_near_duplicates_are_gone(self) -> None:
        retired = ("Reject the suggestion", "Keep this reading", "Dismiss this flag")
        for word in self.words:
            labels = self._labels(word)
            for label in retired:
                self.assertNotIn(label, labels, f"{label!r} still offered on {word.raw!r}")

    def test_a_flagged_word_can_be_remembered(self) -> None:
        self.assertIn("Never flag this word", self._labels(self.words[2]))

    def test_never_flag_reaches_the_dictionary_and_settles_the_word(self) -> None:
        remembered: list[str] = []
        self.editor.dictionary_sink = remembered.append
        self.editor._never_flag(self.words[2])
        self.assertEqual(remembered, ["two"])
        self.assertFalse(self.words[2].is_issue)

    def test_never_flag_works_without_a_dictionary(self) -> None:
        self.editor.dictionary_sink = None
        self.editor._never_flag(self.words[2])  # must not raise
        self.assertFalse(self.words[2].is_issue)

    def test_the_header_names_both_words_in_reading_order(self) -> None:
        header = self.editor.build_menu(self.words[0]).actions()[0].text()
        self.assertIn('Read as "their"', header)
        self.assertIn('suggesting "there"', header)
        self.assertLess(header.index("their"), header.index("there"), header)

    def test_the_explanation_is_kept_as_its_own_line(self) -> None:
        labels = self._labels(self.words[0])
        self.assertIn("confused pair", labels)

    def test_no_confidence_figure_without_dev(self) -> None:
        for word in self.words:
            for label in self._labels(word):
                self.assertNotIn("%", label, f"{label!r} leaks a number")
                self.assertNotIn("confidence", label.lower(), f"{label!r} leaks jargon")

    def test_dev_mode_shows_the_figure(self) -> None:
        from src.app_qt.draft_editor import DraftEditor

        editor = DraftEditor(dev=True)
        editor.set_page([(self.text, False)], self.words)
        header = editor.build_menu(self.words[2]).actions()[0].text()
        self.assertIn("confidence 90%", header)
        editor.deleteLater()

    def test_the_raw_reading_is_not_also_offered_as_an_alternative(self) -> None:
        """It would be "Keep it as written" under a second name."""
        word = ReviewWord(line=0, index=0, raw="rehearsai", confidence=0.24, char_span=(0, 9),
                          suggestion=Suggestion("rehearsal", "closest word", "language_model"))
        from src.app_qt.draft_editor import DraftEditor

        editor = DraftEditor()
        editor.set_page([("rehearsai", False)], [word])
        self.assertNotIn('Use "rehearsai"', [a.text() for a in editor.build_menu(word).actions()])
        editor.deleteLater()

    def test_a_settled_word_has_no_empty_separators(self) -> None:
        from src.app_qt.draft_editor import DraftEditor

        plain = ReviewWord(line=0, index=0, raw="piano", confidence=0.99, char_span=(0, 5))
        editor = DraftEditor()
        editor.set_page([("piano", False)], [plain])
        actions = editor.build_menu(plain).actions()
        for first, second in zip(actions, actions[1:]):
            self.assertFalse(first.isSeparator() and second.isSeparator(), "two separators in a row")
        self.assertFalse(actions[-1].isSeparator(), "menu ends on a separator")
        editor.deleteLater()

    # --------------------------------------------------------- free typing

    def test_typing_in_a_line_releases_only_that_line(self) -> None:
        from PySide6.QtGui import QTextCursor

        from src.app_qt.draft_editor import DraftEditor

        editor = DraftEditor()
        words = [
            ReviewWord(line=0, index=0, raw="alpha", confidence=0.5, char_span=(0, 5), doubtful=True),
            ReviewWord(line=1, index=0, raw="beta", confidence=0.5, char_span=(0, 4), doubtful=True),
        ]
        editor.set_page([("alpha", False), ("beta", False)], words)
        cursor = QTextCursor(editor.document())
        cursor.setPosition(2)
        editor.setTextCursor(cursor)
        editor.insertPlainText("X")
        self.assertIn(0, editor.released_lines())
        self.assertNotIn(1, editor.released_lines(), "the untouched line keeps its highlights")
        self.assertIsNotNone(editor._span_of(words[1]))
        editor.deleteLater()

    def test_what_the_user_typed_is_never_rewritten(self) -> None:
        from PySide6.QtGui import QTextCursor

        cursor = QTextCursor(self.editor.document())
        cursor.setPosition(0)
        self.editor.setTextCursor(cursor)
        self.editor.insertPlainText("ZZ")
        typed = self.editor.get_text()
        self.assertTrue(typed.startswith("ZZ"), typed)
        self.assertEqual(self.editor.view_text(EXACT), typed)
        self.assertEqual(self.editor.view_text(CLEAN), typed)

    def test_a_release_is_announced(self) -> None:
        from PySide6.QtGui import QTextCursor

        seen = []
        self.editor.lineReleased.connect(seen.append)
        cursor = QTextCursor(self.editor.document())
        cursor.setPosition(1)
        self.editor.setTextCursor(cursor)
        self.editor.insertPlainText("q")
        self.assertEqual(seen, [0])

    def test_the_summary_counts_every_kind_of_issue(self) -> None:
        summary = self.editor.summary()
        self.assertIn("0 suggestions", summary)  # the fixture has no B2 proposal
        self.assertIn("1 doubtful word", summary)
        self.assertIn("1 spelling fix", summary)
        self.assertIn("1 word choice", summary, "the grammar pass must be counted too")

    def test_a_settled_grammar_word_leaves_the_summary(self) -> None:
        self.editor._decide(self.words[0], "reject_grammar")
        self.assertNotIn("word choice", self.editor.summary())


class ImportTests(unittest.TestCase):
    """The Qt app must not drag a Tkinter GUI in behind it."""

    def test_the_draft_editor_does_not_import_tkinter(self) -> None:
        """style_for used to live in the Tk review editor; importing it cost all of Tk.

        It matters for packaging: the PyInstaller spec excludes tkinter, and an
        exclude that is not true of the code is a build that fails or a bundle
        tens of megabytes larger than it needs to be.
        """
        import subprocess
        import sys

        code = (
            "import sys; import src.app_qt.draft_editor, src.app_qt.main_window;"
            " sys.exit(1 if 'tkinter' in sys.modules else 0)"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], cwd=str(PROJECT_ROOT),
            env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
        )
        self.assertEqual(result.returncode, 0, "the Qt app imported tkinter")


if __name__ == "__main__":
    unittest.main()
