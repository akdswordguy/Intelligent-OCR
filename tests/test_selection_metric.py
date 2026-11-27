"""Epoch selection under the IAM validation CER constraint (scripts/train.py).

v4 chose an epoch whose IAM validation CER was 4.36% because its mixture score
was good, which cost 1.3 CER points and put IAM WER back above 10%. v5 passes
``--val-cer-limit 0.034``: an epoch above the limit is not a candidate at all.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train import check_args, parse_args, selection_decision  # noqa: E402

MIN_DELTA = 0.001


class WithoutALimitTests(unittest.TestCase):
    """Every epoch meets a limit that was never set, so the old rule must be unchanged."""

    def test_a_lower_selection_cer_wins(self):
        self.assertEqual(selection_decision(0.05, True, 0.06, True, MIN_DELTA), (True, True))

    def test_a_higher_selection_cer_loses(self):
        self.assertEqual(selection_decision(0.07, True, 0.06, True, MIN_DELTA), (False, False))

    def test_a_gain_smaller_than_min_delta_is_saved_but_does_not_reset_patience(self):
        accepted, improved = selection_decision(0.0595, True, 0.06, True, MIN_DELTA)
        self.assertTrue(accepted)
        self.assertFalse(improved)


class WithALimitTests(unittest.TestCase):
    def test_an_epoch_above_the_limit_cannot_win_from_one_below_it(self):
        # Better mixture score, but it breaks IAM: not a candidate.
        self.assertEqual(selection_decision(0.04, False, 0.06, True, MIN_DELTA), (False, False))

    def test_the_first_epoch_under_the_limit_always_wins(self):
        # Worse mixture score than the incumbent, which broke IAM: it still wins.
        self.assertEqual(selection_decision(0.09, True, 0.05, False, MIN_DELTA), (True, True))

    def test_two_epochs_above_the_limit_are_still_compared(self):
        # Before any epoch meets the limit there must still be a best_model.
        self.assertEqual(selection_decision(0.05, False, 0.06, False, MIN_DELTA), (True, True))

    def test_two_epochs_under_the_limit_are_compared_normally(self):
        self.assertEqual(selection_decision(0.05, True, 0.06, True, MIN_DELTA), (True, True))
        self.assertEqual(selection_decision(0.07, True, 0.06, True, MIN_DELTA), (False, False))


class ArgumentTests(unittest.TestCase):
    def test_the_limit_is_off_by_default(self):
        self.assertIsNone(parse_args([]).val_cer_limit)

    def test_the_limit_is_a_rate(self):
        args = parse_args(["--val-cer-limit", "0.034"])
        check_args(args)
        self.assertAlmostEqual(args.val_cer_limit, 0.034)

    def test_a_percentage_is_rejected(self):
        with self.assertRaises(ValueError):
            check_args(parse_args(["--val-cer-limit", "3.4"]))

    def test_zero_is_rejected(self):
        with self.assertRaises(ValueError):
            check_args(parse_args(["--val-cer-limit", "0"]))


if __name__ == "__main__":
    unittest.main()
