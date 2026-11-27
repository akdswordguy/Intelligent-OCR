"""The IAM test split may be read once, on request (CLAUDE.md hard rule 1).

scripts/evaluate_ocr_checkpoints.py can now read it, which is what makes these
tests necessary: the guard is the only thing between a validation run and
spending the split. It must refuse unless the caller says who asked and why,
and that reason must land in the run manifest so a result can be traced to the
request behind it.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_ocr_checkpoints import _check_sealed_split, parse_args  # noqa: E402


class SealedSplitTests(unittest.TestCase):
    def test_validation_is_the_default_and_needs_no_reason(self):
        args = parse_args([])
        self.assertEqual(args.split, "validation")
        _check_sealed_split(args)  # must not raise

    def test_the_test_split_without_a_reason_is_refused(self):
        with self.assertRaises(SystemExit) as caught:
            _check_sealed_split(parse_args(["--split", "test"]))
        self.assertIn("--final-test-run", str(caught.exception))

    def test_the_test_split_with_a_reason_is_allowed(self):
        _check_sealed_split(parse_args(["--split", "test", "--final-test-run", "the user asked on 2026-11-27"]))

    def test_a_limited_test_run_is_refused(self):
        """A capped reading would spend the one reading on a partial result."""
        with self.assertRaises(SystemExit):
            _check_sealed_split(parse_args(["--split", "test", "--final-test-run", "why", "--limit", "32"]))

    def test_the_test_split_and_a_dataset_csv_together_are_refused(self):
        with self.assertRaises(SystemExit):
            _check_sealed_split(parse_args(
                ["--split", "test", "--final-test-run", "why", "--dataset-csv", "some/other.csv"]))

    def test_a_reason_that_is_only_whitespace_does_not_count(self):
        with self.assertRaises(SystemExit):
            _check_sealed_split(parse_args(["--split", "test", "--final-test-run", "   "]))

    def test_validation_never_carries_a_test_reason_into_its_manifest(self):
        self.assertIsNone(parse_args([]).final_test_run)


if __name__ == "__main__":
    unittest.main()
