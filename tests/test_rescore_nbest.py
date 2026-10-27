"""N-best rescoring (scripts/rescore_nbest.py): de-duplication, LM features and tuning."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.rescore_nbest import Matrices, choose, load_nbest, rates, tune  # noqa: E402
from src.lm.ngram import NGramLM, build  # noqa: E402


def _hypothesis(text: str, log_prob: float) -> dict:
    return {"text": text, "log_prob": log_prob, "score": log_prob / 4, "num_tokens": 4}


class RescoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        build(["the cat sat on the mat .", "the cat sat on the hat .", "a cat sat down ."] * 3, root / "lm",
              min_word_count=1, min_trigram_count=1, buckets=2)
        cls.lm = NGramLM(root / "lm")
        rows = [
            {"line_id": "l1", "reference": "the cat sat", "nbest": [_hypothesis("the cot sat", -1.0), _hypothesis("the cat sat", -1.5), _hypothesis("the cot sat", -2.0), _hypothesis("the cut sat", -2.5)]},
            {"line_id": "l2", "reference": "on the mat", "nbest": [_hypothesis("on the mat", -1.0), _hypothesis("on the mut", -1.2)]},
        ]
        cls.path = root / "nbest.jsonl"
        cls.path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    @classmethod
    def tearDownClass(cls) -> None:
        del cls.lm
        cls.tmp.cleanup()

    def test_duplicates_keep_their_best_log_prob(self) -> None:
        lines = load_nbest(self.path)
        self.assertEqual([h["text"] for h in lines[0]["hypotheses"]], ["the cot sat", "the cat sat", "the cut sat"])
        self.assertEqual(lines[0]["hypotheses"][0]["log_prob"], -1.0)

    def test_lm_weight_fixes_the_misreading(self) -> None:
        lines = load_nbest(self.path)
        m = Matrices(lines, [self.lm])
        self.assertTrue(np.isinf(m.ocr[1, 2]))  # padding never wins
        self.assertEqual(m.word_errors[0].tolist()[:2], [1.0, 0.0])
        rows = np.arange(2)
        lm = m.lm_scores([1.0])
        self.assertEqual(choose(m, lm, 0.0, 0.0, rows).tolist(), [0, 0])
        params = tune(m, {1.0: lm}, np.array([0.0, 1.0]), np.array([0.0]), rows)
        self.assertEqual(params["lambda"], 1.0)
        self.assertEqual(rates(m, rows, choose(m, lm, 1.0, 0.0, rows)), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
