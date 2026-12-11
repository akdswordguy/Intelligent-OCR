"""Unit coverage for word-confidence labelling, flag rules and calibrated flags."""

from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.tune_word_confidence import label_words, rule_flags, score, source_provenance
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


class ProvenanceTests(unittest.TestCase):
    """A --words-csv re-analysis must be labelled with the checkpoint that produced
    the words, not with whatever APP_CHECKPOINT currently is (hard rule 7)."""

    def _args(self, words_csv: Path | None) -> argparse.Namespace:
        return argparse.Namespace(words_csv=words_csv, checkpoint=Path("checkpoints/current"),
                                  decoder="beam4_suppress", preprocessing="autocontrast_grayscale")

    def test_decoding_run_records_its_own_arguments(self) -> None:
        provenance = source_provenance(self._args(None))
        self.assertEqual(provenance["checkpoint"], str(Path("checkpoints/current")))
        self.assertNotIn("reanalysis_of", provenance)

    def test_reanalysis_inherits_the_source_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            source = Path(raw).resolve()   # Windows hands back an 8.3 short path
            (source / "summary.json").write_text(json.dumps({
                "checkpoint": "checkpoints/stage1_v5/best_model",
                "decoder": "beam5_penalty_norepeat3_suppress",
                "preprocessing": "autocontrast_grayscale"}), encoding="utf-8")
            words = source / "words.csv"
            words.write_text("line_id\n", encoding="utf-8")
            provenance = source_provenance(self._args(words))
        self.assertEqual(provenance["checkpoint"], "checkpoints/stage1_v5/best_model")
        self.assertEqual(provenance["decoder"], "beam5_penalty_norepeat3_suppress")
        self.assertEqual(provenance["reanalysis_of"], str(source / "summary.json"))

    def test_reanalysis_refuses_a_words_csv_with_no_summary_beside_it(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            words = Path(raw) / "words.csv"
            words.write_text("line_id\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                source_provenance(self._args(words))


class CalibratedFlagTests(unittest.TestCase):
    def test_calibrated_flags_use_the_first_word_threshold(self) -> None:
        from src.config import DOUBTFUL_FIRST_WORD_THRESHOLD as first, DOUBTFUL_WORD_THRESHOLD as other
        words = (_word("Since", first + 0.01), _word("the", 0.95), _word("Tears", other - 0.01))
        self.assertEqual(low_confidence_flags(LineConfidence("Since the Tears", -0.3, words, ())), [False, False, True])


if __name__ == "__main__":
    unittest.main()
