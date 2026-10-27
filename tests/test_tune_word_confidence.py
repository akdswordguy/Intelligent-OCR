"""Unit coverage for word-confidence labelling, flag rules and calibrated flags."""

from __future__ import annotations

import unittest

import numpy as np

from scripts.tune_word_confidence import label_words, rule_flags, score
from src.inference.word_confidence import LineConfidence, WordConfidence, low_confidence_flags


def _word(text: str, confidence: float) -> WordConfidence:
    return WordConfidence(text, confidence, confidence, (0, 0), (), False)


class LabelTests(unittest.TestCase):
    def test_labels_are_case_insensitive_and_alignment_based(self) -> None:
        self.assertEqual(label_words("The Peers have", ["the", "Tears", "have"]), [True, False, True])
        self.assertEqual(label_words("a b", ["a", "x", "b"]), [True, False, True])


class RuleTests(unittest.TestCase):
    rows = [
        {"confidence": 0.2, "is_first": True, "doubtful": False, "correct": True},
        {"confidence": 0.3, "is_first": False, "doubtful": True, "correct": False},
        {"confidence": 0.9, "is_first": False, "doubtful": True, "correct": True},
        {"confidence": 0.5, "is_first": False, "doubtful": True, "correct": False},
    ]

    def test_first_word_threshold_is_separate(self) -> None:
        flags = rule_flags(self.rows, "first_word", first=0.1, other=0.4)
        self.assertEqual(flags.tolist(), [False, True, False, False])

    def test_doubtful_rule_adds_doubtful_words_below_its_own_threshold(self) -> None:
        flags = rule_flags(self.rows, "doubtful", first=0.1, other=0.1, doubt=0.6)
        self.assertEqual(flags.tolist(), [False, True, False, True])

    def test_score(self) -> None:
        result = score(self.rows, np.array([False, True, False, True]))
        self.assertEqual((result["correct_flagged"], result["wrong_caught"], result["flag_precision"]), (0.0, 1.0, 1.0))


class CalibratedFlagTests(unittest.TestCase):
    def test_calibrated_flags_use_the_first_word_threshold(self) -> None:
        from src.config import DOUBTFUL_FIRST_WORD_THRESHOLD as first, DOUBTFUL_WORD_THRESHOLD as other
        words = (_word("Since", first + 0.01), _word("the", 0.95), _word("Tears", other - 0.01))
        self.assertEqual(low_confidence_flags(LineConfidence("Since the Tears", -0.3, words, ())), [False, False, True])


if __name__ == "__main__":
    unittest.main()
