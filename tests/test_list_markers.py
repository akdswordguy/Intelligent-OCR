"""Leading list markers are page furniture, not text (src/metrics.py).

A real page carries bullets and item numbers that its transcript does not:
`bio2` has a hand-drawn triangle in front of six of its thirteen lines, and
v4 reads them. Scoring them makes a faithful reading look like an error, so
page-level scoring drops one leading marker from both sides. It drops the
credit as well as the penalty, which is the point: the marker stops counting.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.metrics import compute_cer_wer, normalize_text, strip_list_marker  # noqa: E402


class StripTests(unittest.TestCase):
    def test_bullet_glyphs(self):
        for marker in ("\u25b7", "\u2022", "\u25ba", "\u2023", "\u00b7", ">", "*", "-", "\u2192"):
            self.assertEqual(strip_list_marker(f"{marker} Plant Bisexual"), "Plant Bisexual", marker)

    def test_numbered_and_lettered_items(self):
        self.assertEqual(strip_list_marker("3. It is functionally"), "It is functionally")
        self.assertEqual(strip_list_marker("1.1 Plant Bisexual"), "Plant Bisexual")
        self.assertEqual(strip_list_marker("(3) third"), "third")
        self.assertEqual(strip_list_marker("a) first"), "first")
        self.assertEqual(strip_list_marker("2 Maximum variation."), "Maximum variation.")

    def test_leading_whitespace_is_allowed(self):
        self.assertEqual(strip_list_marker("   - Stigma of a plant"), "Stigma of a plant")

    def test_only_one_marker_is_removed(self):
        self.assertEqual(strip_list_marker("- - item"), "- item")

    def test_a_line_that_is_only_a_marker_is_kept(self):
        """Nothing follows it, so it is the line's content, not its furniture."""
        self.assertEqual(strip_list_marker("-"), "-")
        self.assertEqual(strip_list_marker("\u2022"), "\u2022")

    def test_a_trailing_marker_is_kept(self):
        self.assertEqual(strip_list_marker("Condition for Geitonogamy -"), "Condition for Geitonogamy -")
        self.assertEqual(strip_list_marker("Xenogamy :-"), "Xenogamy :-")

    def test_an_ordinary_line_is_untouched(self):
        self.assertEqual(strip_list_marker("Transfer of pollen grains"), "Transfer of pollen grains")
        self.assertEqual(strip_list_marker("gamy."), "gamy.")

    def test_a_number_that_is_the_sentence_is_kept_whole(self):
        """'1950 was the year' must not lose its year."""
        self.assertEqual(strip_list_marker("1950 was the year"), "1950 was the year")

    def test_a_single_word_line_is_not_read_as_a_lettered_item(self):
        self.assertEqual(strip_list_marker("autogamy."), "autogamy.")


class ScoringTests(unittest.TestCase):
    def test_the_option_is_off_by_default(self):
        self.assertEqual(normalize_text("> Species same"), "> species same")
        self.assertEqual(normalize_text("> Species same", ignore_list_markers=True), "species same")

    def test_a_bullet_the_transcript_omits_stops_costing_errors(self):
        reference = ["Species same but different plant."]
        prediction = ["> Species same but different plant."]
        _, plain_wer = compute_cer_wer(reference, prediction)
        _, clean_wer = compute_cer_wer(reference, prediction, ignore_list_markers=True)
        self.assertGreater(plain_wer, 0.0)
        self.assertEqual(clean_wer, 0.0)

    def test_a_bullet_both_sides_record_stops_earning_credit(self):
        """Symmetric: the marker leaves the reference too, so the rate can rise."""
        reference = ["- one two"]
        prediction = ["- one three"]
        _, plain_wer = compute_cer_wer(reference, prediction)
        _, clean_wer = compute_cer_wer(reference, prediction, ignore_list_markers=True)
        self.assertAlmostEqual(plain_wer, 1 / 3)
        self.assertAlmostEqual(clean_wer, 1 / 2)

    def test_the_rest_of_the_line_still_counts(self):
        _, wer = compute_cer_wer(["Species same"], ["> Species different"], ignore_list_markers=True)
        self.assertAlmostEqual(wer, 0.5)


if __name__ == "__main__":
    unittest.main()
