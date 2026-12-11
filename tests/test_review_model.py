"""Unit coverage for the B3 review model (issues, decisions, accept/reject all)."""

import tempfile
import unittest
from pathlib import Path

from src.application.review import (
    ACCEPTED, EDITED, IGNORED, KEPT, NO_ISSUE, PENDING, REJECTED, REPLACED,
    ReviewWord, Suggestion, accept_all, add_to_user_dictionary, build_line_words, issue_counts,
    issue_summary, line_segments, load_user_dictionary, next_issue, reject_all,
)
from src.inference.word_confidence import build_line_confidence

TEXT = "Dear Sarah, the weather is fine"


def _line(confidences, beams=()):
    words = TEXT.split()
    tokens = [("" if i == 0 else "Ġ") + word for i, word in enumerate(words)]
    import math
    return build_line_confidence(
        tokens=tokens,
        log_probs=[math.log(c) for c in confidences],
        tokens_to_string=lambda parts: "".join(parts).replace("Ġ", " "),
        text=TEXT,
        beam_texts=(TEXT, *beams),
        sequence_score=-0.1,
    )


class BuildTests(unittest.TestCase):
    def test_low_confidence_words_become_pending_issues(self):
        # Relative to the configured threshold, not to literal confidences: these
        # are retuned per checkpoint (src/config.py) and the behaviour under test
        # is "below the threshold becomes an issue", not any particular value.
        from src.config import DOUBTFUL_WORD_THRESHOLD as other
        low = other - 0.01
        words = build_line_words(0, _line([0.9, low, 0.9, low, 0.9, 0.9], beams=("Dear Sarah, the weather is fire",)))
        self.assertEqual([w.raw for w in words if w.is_issue], ["Sarah,", "weather"])
        self.assertEqual(words[0].status, NO_ISSUE)
        self.assertEqual(words[5].alternatives, ("fire",))
        self.assertEqual(words[1].key, "w0_1")

    def test_first_word_uses_its_own_threshold(self):
        from src.config import DOUBTFUL_FIRST_WORD_THRESHOLD as first
        above, below = first + 0.01, first - 0.01
        self.assertFalse(build_line_words(0, _line([above, 0.9, 0.9, 0.9, 0.9, 0.9]))[0].doubtful)
        self.assertTrue(build_line_words(0, _line([below, 0.9, 0.9, 0.9, 0.9, 0.9]))[0].doubtful)

    def test_user_dictionary_words_are_never_flagged(self):
        words = build_line_words(0, _line([0.9, 0.1, 0.9, 0.9, 0.9, 0.9]), user_dictionary={"Sarah"})
        self.assertFalse(words[1].doubtful)

    def test_lines_without_confidence_have_no_review_words(self):
        self.assertEqual(build_line_words(0, None), [])

    def test_segments_rebuild_the_line_with_final_readings(self):
        words = build_line_words(0, _line([0.9] * 6))
        words[5].choose("fire")
        self.assertEqual("".join(text for text, _ in line_segments(TEXT, words)), "Dear Sarah, the weather is fire")


class DecisionTests(unittest.TestCase):
    def _suggested(self):
        return ReviewWord(0, 0, "Scarbrough", 0.3, ("Scarborough",), True, Suggestion("Scarborough", "dictionary word", "dictionary"), (0, 10))

    def test_suggestion_is_shown_applied_until_rejected(self):
        word = self._suggested()
        self.assertEqual((word.final, word.status), ("Scarborough", PENDING))
        self.assertEqual(word.reject(), "Scarbrough")
        self.assertEqual(word.status, REJECTED)

    def test_keep_original_on_a_suggestion_is_a_rejection(self):
        word = self._suggested()
        word.keep_original()
        self.assertEqual((word.final, word.status), ("Scarbrough", REJECTED))

    def test_doubtful_word_decisions(self):
        word = ReviewWord(0, 1, "fine", 0.2, ("fire",), True, None, (5, 9))
        self.assertEqual(word.choices, ["fire"])
        word.choose("fire")
        self.assertEqual((word.final, word.status), ("fire", REPLACED))
        self.assertEqual(word.choices, ["fine"])  # raw reading offered back
        word.choose("fine")
        self.assertEqual((word.final, word.status), ("fine", KEPT))
        word.edit("fine")  # unchanged typing is not an edit
        self.assertEqual(word.status, KEPT)
        word.edit("finer")
        self.assertEqual(word.status, EDITED)
        self.assertEqual(word.history, [REPLACED, KEPT, EDITED])
        self.assertEqual(word.raw, "fine")  # raw OCR never changes

    def test_ignore_keeps_reading(self):
        word = ReviewWord(0, 1, "fine", 0.2, (), True, None, (5, 9))
        self.assertEqual(word.ignore(), "fine")
        self.assertEqual(word.status, IGNORED)
        self.assertFalse(word.is_issue)


class NavigationTests(unittest.TestCase):
    def setUp(self):
        self.words = [
            ReviewWord(0, 0, "a", 0.2, (), True, None, (0, 1)),
            ReviewWord(0, 1, "b", 0.9, (), False, None, (2, 3)),
            ReviewWord(1, 0, "c", 0.2, (), True, Suggestion("C", "r", "beam"), (0, 1)),
            ReviewWord(2, 0, "d", 0.2, (), True, None, (0, 1)),
        ]

    def test_next_and_previous_wrap_around(self):
        a, _, c, d = self.words
        self.assertIs(next_issue(self.words, None), a)
        self.assertIs(next_issue(self.words, a), c)
        self.assertIs(next_issue(self.words, d), a)
        self.assertIs(next_issue(self.words, a, -1), d)
        self.assertIs(next_issue(self.words, None, -1), d)
        c.accept()
        self.assertIs(next_issue(self.words, a), d)

    def test_counts_and_bulk_actions(self):
        self.assertEqual(issue_counts(self.words), (1, 2, 0, 0))
        self.assertEqual(issue_summary(self.words), "1 suggestion, 2 doubtful words")
        changed = reject_all(self.words)
        self.assertEqual([w.raw for w in changed], ["c"])
        self.assertEqual(self.words[2].final, "c")
        self.assertEqual(issue_counts(self.words), (0, 2, 0, 0))  # doubtful words stay flagged
        self.assertEqual(len(accept_all(self.words)), 2)
        self.assertEqual(issue_counts(self.words), (0, 0, 0, 0))
        self.assertEqual(self.words[0].status, KEPT)

    def test_accept_all_applies_suggestions(self):
        accept_all(self.words)
        self.assertEqual((self.words[2].final, self.words[2].status), ("C", ACCEPTED))


class DictionaryTests(unittest.TestCase):
    def test_add_and_load(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "sub" / "user_dictionary.txt"
            self.assertEqual(load_user_dictionary(path), set())
            add_to_user_dictionary(path, "Sarah")
            add_to_user_dictionary(path, "Sarah")
            self.assertEqual(path.read_text(encoding="utf-8"), "Sarah\n")


if __name__ == "__main__":
    unittest.main()
