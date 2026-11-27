"""The shared n-best pick (src/lm/rescore.py) used by every rescoring caller.

The IAM rescorer, the school_notebooks rescorer, the real-page evaluator and
B2 autocorrect must all read a tuned (lambda, beta) the same way, or a weight
tuned on one benchmark means something else on the next.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.lm.ngram import NGramLM, build  # noqa: E402
from src.lm.rescore import (  # noqa: E402
    RescoreWeights, dedupe, load_lms, pick_index, pick_text, rescore_lines, total_score,
)


def hypothesis(text: str, log_prob: float) -> dict:
    return {"text": text, "log_prob": log_prob, "score": log_prob / 4, "num_tokens": 4}


class WeightsTests(unittest.TestCase):
    def test_zero_weights_do_not_rescore(self):
        self.assertFalse(RescoreWeights().rescores)
        self.assertTrue(RescoreWeights(lam=0.1).rescores)
        self.assertTrue(RescoreWeights(beta=1.0).rescores)

    def test_round_trip_through_a_summary_dict(self):
        weights = RescoreWeights(lam=0.15, beta=1.1, mix=0.4)
        self.assertEqual(RescoreWeights.from_summary(weights.as_dict()), weights)

    def test_summary_without_a_mixture_defaults_to_one(self):
        self.assertEqual(RescoreWeights.from_summary({"lambda": 0.1, "beta": 0.5}).mix, 1.0)


class DedupeTests(unittest.TestCase):
    def test_repeated_text_keeps_its_best_log_prob(self):
        kept = dedupe([hypothesis("a b", -2.0), hypothesis("c d", -1.5), hypothesis("a b", -1.0)])
        self.assertEqual([item["text"] for item in kept], ["a b", "c d"])
        self.assertEqual(kept[0]["log_prob"], -1.0)

    def test_the_input_is_not_modified(self):
        original = [hypothesis("a b", -2.0)]
        dedupe(original)[0]["text"] = "changed"
        self.assertEqual(original[0]["text"], "a b")


class PickTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        build(["the cat sat on the mat ."] * 5 + ["the cat sat on the hat ."] * 2,
              cls.root / "lm", min_word_count=1, min_trigram_count=1, buckets=2)
        cls.lm = NGramLM(cls.root / "lm")

    @classmethod
    def tearDownClass(cls) -> None:
        del cls.lm
        cls.tmp.cleanup()

    def test_no_weights_returns_the_beam_top_one(self):
        hypotheses = [hypothesis("the cot sat", -1.0), hypothesis("the cat sat", -1.1)]
        self.assertEqual(pick_text(hypotheses, self.lm, RescoreWeights()), "the cot sat")

    def test_the_language_model_can_overturn_the_top_one(self):
        hypotheses = [hypothesis("the cot sat", -1.0), hypothesis("the cat sat", -1.1)]
        self.assertEqual(pick_text(hypotheses, self.lm, RescoreWeights(lam=1.0)), "the cat sat")

    def test_beta_alone_prefers_the_longer_line(self):
        hypotheses = [hypothesis("the cat", -1.0), hypothesis("the cat sat", -1.5)]
        self.assertEqual(pick_text(hypotheses, self.lm, RescoreWeights(beta=2.0)), "the cat sat")

    def test_a_tie_keeps_the_earlier_beam(self):
        hypotheses = [hypothesis("the cat sat", -1.0), hypothesis("the cat sat", -1.0)]
        self.assertEqual(pick_index(hypotheses, self.lm, RescoreWeights(lam=0.5, beta=1.0)), 0)

    def test_the_score_is_ocr_plus_lambda_lm_plus_beta_tokens(self):
        one = hypothesis("the cat sat", -3.0)
        weights = RescoreWeights(lam=0.5, beta=2.0)
        expected = -3.0 + 0.5 * self.lm.log_prob("the cat sat") + 2.0 * 3
        self.assertAlmostEqual(total_score(one, self.lm, weights), expected, places=9)

    def test_an_empty_list_is_an_error(self):
        with self.assertRaises(ValueError):
            pick_index([], self.lm, RescoreWeights(lam=0.1))

    def test_rescore_lines_keeps_the_line_order(self):
        lines = [[hypothesis("the cot sat", -1.0), hypothesis("the cat sat", -1.1)],
                 [hypothesis("on the mat", -1.0)]]
        self.assertEqual(rescore_lines(lines, self.lm, RescoreWeights(lam=1.0)),
                         ["the cat sat", "on the mat"])

    def test_load_lms_interpolates_two_directories(self):
        build(["a cat sat ."] * 5, self.root / "lm2", min_word_count=1, min_trigram_count=1, buckets=2)
        mixture = load_lms([self.root / "lm", self.root / "lm2"], 0.5)
        self.assertEqual(len(mixture.models), 2)
        self.assertAlmostEqual(float(mixture.weights.sum()), 1.0)

    def test_load_lms_refuses_three(self):
        with self.assertRaises(ValueError):
            load_lms([self.root / "lm", self.root / "lm", self.root / "lm"], 0.5)


if __name__ == "__main__":
    unittest.main()
