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

from scripts.rescore_nbest import Matrices, choose, load_nbest, main, rates, tune  # noqa: E402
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


class AnyDatasetTests(unittest.TestCase):
    """The rescorer must also run on a non-IAM benchmark: its own group column, and no IAM-overlap report."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        build(["the cat sat on the mat .", "the cat sat on the hat ."] * 3, self.root / "lm",
              min_word_count=1, min_trigram_count=1, buckets=2)
        rows = [
            {"line_id": "page1-0001", "reference": "the cat sat", "nbest": [_hypothesis("the cot sat", -1.0), _hypothesis("the cat sat", -1.5)]},
            {"line_id": "page2-0001", "reference": "on the mat", "nbest": [_hypothesis("on the mut", -1.0), _hypothesis("on the mat", -1.5)]},
        ]
        self.nbest = self.root / "nbest.jsonl"
        self.nbest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        self.dataset = self.root / "val.csv"
        self.dataset.write_text(
            "line_id,text,writer_id,form_id\n"
            "page1-0001,the cat sat,1,page1\n"
            "page2-0001,on the mat,1,page2\n", encoding="utf-8")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _run(self, *extra: str) -> dict:
        output = self.root / f"out{len(list(self.root.iterdir()))}"
        main(["--nbest", str(self.nbest), "--lm", str(self.root / "lm"),
              "--dataset-csv", str(self.dataset), "--group-column", "form_id",
              "--overlap-csv", "none", "--split-name", "school_notebooks/val",
              "--output-dir", str(output), *extra])
        return json.loads((output / "summary.json").read_text(encoding="utf-8"))

    def test_folds_split_by_page_and_no_overlap_report(self) -> None:
        summary = self._run()
        self.assertEqual(summary["split"], "school_notebooks/val")
        self.assertEqual(summary["group_column"], "form_id")
        self.assertIsNone(summary["overlap_csv"])
        self.assertIsNone(summary["train_overlap_free_lines"])
        self.assertEqual({fold["writers"] for fold in summary["folds"].values()}, {1})
        self.assertNotIn("train_overlap_free", summary["references"]["beam8_top1 (before)"])

    def test_weights_tuned_on_all_lines_are_reported_for_reuse(self) -> None:
        summary = self._run()
        tuned = summary["variants"]["lm"]["tuned_on_all"]
        self.assertEqual(set(tuned["params"]), {"mix", "lambda", "beta"})
        self.assertLessEqual(tuned["rates"]["wer"], summary["references"]["beam8_top1 (before)"]["all"]["wer"])

    def test_a_line_missing_from_the_dataset_csv_is_an_error(self) -> None:
        self.dataset.write_text("line_id,text,writer_id,form_id\npage1-0001,the cat sat,1,page1\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            self._run()

    def test_an_unknown_group_column_is_an_error(self) -> None:
        output = self.root / "out_bad_column"
        with self.assertRaises(ValueError):
            main(["--nbest", str(self.nbest), "--lm", str(self.root / "lm"),
                  "--dataset-csv", str(self.dataset), "--group-column", "nope",
                  "--overlap-csv", "none", "--output-dir", str(output)])


if __name__ == "__main__":
    unittest.main()
