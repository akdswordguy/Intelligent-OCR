"""The spelling evaluator (scripts/evaluate_spellcheck.py).

Its job is to keep the two questions apart: whether a proposal repaired an
*OCR misreading*, which the reference settles on its own, and whether it fixed
the *writer's* spelling, which only a reader can say. The first must be filled
in automatically, the second must be left for the hand-checked sample.
"""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_spellcheck import (  # noqa: E402
    PROPOSALS_NAME, aligned_reference, edit_start, main, rule_search,
)

LINES = [
    # (written, reference): the writer misspelled "goverment"; the OCR also misread "labits".
    ("the goverment said so", "the goverment said so"),
    ("labits such as smoking", "habits such as smoking"),
    ("the student kept a notebook", "the student kept a notebook"),
]


class AlignmentTests(unittest.TestCase):
    def test_each_written_word_gets_the_reference_word_it_lines_up_with(self):
        self.assertEqual(
            aligned_reference("the labits of a student".split(), "the habits of a student".split()),
            ["the", "habits", "of", "a", "student"],
        )

    def test_an_inserted_word_has_no_reference_word(self):
        self.assertEqual(aligned_reference("the big dog".split(), "the dog".split()), ["the", "", "dog"])


class RuleSearchTests(unittest.TestCase):
    """Before a suppression rule is added, it has to beat the adjudicated file."""

    ROWS = [
        {"written": "goverment", "proposal": "government", "verdict": "fixed",
         "reason": "'goverment' is not in the dictionary; 'government' fits the sentence (+11.9 nats)"},
        {"written": "controling", "proposal": "controlling", "verdict": "fixed",
         "reason": "'controling' is not in the dictionary; 'controlling' fits the sentence (+3.8 nats)"},
        {"written": "legaly", "proposal": "legal", "verdict": "misleading",
         "reason": "'legaly' is not in the dictionary; 'legal' fits the sentence (+4.5 nats)"},
    ]

    def test_edit_start_finds_where_the_words_diverge(self):
        self.assertEqual(edit_start("goverment", "government"), 5)
        self.assertEqual(edit_start("coods", "goods"), 0)

    def test_each_rule_reports_what_it_removes_and_what_it_costs(self):
        found = rule_search(self.ROWS)
        self.assertEqual((found["misleading_and_wrong"], found["fixes"]), (1, 2))
        by_rule = {result["rule"]: result for result in found["rules"]}
        # "gain < 5" catches the misleading one, but takes a real fix with it.
        self.assertEqual(by_rule["gain < 5"], {"rule": "gain < 5", "misleading_removed": 1, "fixes_lost": 1})
        self.assertEqual(by_rule["gain < 15"]["fixes_lost"], 2)


class EvaluatorTests(unittest.TestCase):
    """End to end over a tiny CSV, with the real lexicon only if a model is there."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.dataset = self.root / "lines.csv"
        with self.dataset.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=("line_id", "text"))
            writer.writeheader()
            for index, (_, reference) in enumerate(LINES):
                writer.writerow({"line_id": f"l{index}", "text": reference})
        self.lm = PROJECT_ROOT / "outputs" / "lm" / "wikitext103_3gram_20261027"
        if not (self.lm / "meta.json").is_file():
            self.skipTest(f"No language model at {self.lm}")

    def tearDown(self):
        self.temporary.cleanup()

    def test_propose_then_score_reports_the_hand_checked_counts(self):
        output = self.root / "run"
        main(["--propose", "--source", "reference", "--dataset-csv", str(self.dataset),
              "--output-dir", str(output), "--lm", str(self.lm)])
        rows = list(csv.DictReader((output / PROPOSALS_NAME).open(encoding="utf-8")))
        self.assertEqual([(row["written"], row["proposal"]) for row in rows], [("goverment", "government")])
        # Without OCR in the loop, no verdict can be filled in from the reference.
        self.assertEqual(rows[0]["verdict"], "check")

        rows[0]["verdict"] = "fixed"
        with (output / PROPOSALS_NAME).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

        main(["--score", "--source", "reference", "--dataset-csv", str(self.dataset),
              "--output-dir", str(output), "--lm", str(self.lm)])
        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["counts"]["fixed"], 1)
        self.assertEqual(summary["counts"]["wrong"], 0)
        self.assertEqual(summary["precision_on_writer_spelling"], 1.0)
        # Fixing the writer's spelling moves the text away from the reference.
        self.assertGreater(summary["against_the_reference"]["wer_after"],
                           summary["against_the_reference"]["wer_before"])

    def test_an_unknown_verdict_is_refused(self):
        output = self.root / "run"
        main(["--propose", "--source", "reference", "--dataset-csv", str(self.dataset),
              "--output-dir", str(output), "--lm", str(self.lm)])
        path = output / PROPOSALS_NAME
        path.write_text(path.read_text(encoding="utf-8").replace(",check,", ",probably,"), encoding="utf-8")
        with self.assertRaises(SystemExit):
            main(["--score", "--source", "reference", "--dataset-csv", str(self.dataset),
                  "--output-dir", str(output), "--lm", str(self.lm)])


if __name__ == "__main__":
    unittest.main()
