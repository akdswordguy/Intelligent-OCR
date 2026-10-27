"""Punctuation-blind metrics and the word-error breakdown in scripts/analyze_ocr_errors.py."""

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_ocr_errors import classify_word_error, word_error_breakdown  # noqa: E402
from src.metrics import compute_cer_wer, normalize_text  # noqa: E402


class PunctuationMetricTests(unittest.TestCase):
    def test_ignore_punctuation_normalization(self) -> None:
        self.assertEqual(normalize_text("Mr. Smith , don't &quot;go&quot;", ignore_punctuation=True), "mr smith dont go")
        self.assertEqual(normalize_text("well-known", ignore_punctuation=True), "well known")
        self.assertEqual(normalize_text("Mr. Smith ,"), "mr. smith ,")

    def test_punctuation_only_errors_vanish(self) -> None:
        references, predictions = ["Roy Welensky, the Premier."], ["Roy Welensky the Premier"]
        self.assertGreater(compute_cer_wer(references, predictions)[1], 0)
        self.assertEqual(compute_cer_wer(references, predictions, ignore_punctuation=True), (0.0, 0.0))


class WordErrorBreakdownTests(unittest.TestCase):
    def test_classify(self) -> None:
        self.assertEqual(classify_word_error(["The"], ["the"]), "case_only")
        self.assertEqual(classify_word_error(["word", ","], ["word."]), "punctuation_spacing_only")
        self.assertEqual(classify_word_error(["today"], ["to", "day"]), "punctuation_spacing_only")
        self.assertEqual(classify_word_error([","], []), "punctuation_spacing_only")
        self.assertEqual(classify_word_error(["cat"], ["cut"]), "word")

    def test_counts_match_wer(self) -> None:
        references = ["The cat sat today .", "a b c"]
        predictions = ["the cut sat to day", "a b c"]
        result = word_error_breakdown(references, predictions)
        self.assertAlmostEqual(result["wer"], compute_cer_wer(references, predictions, strict=True)[1])
        categories = {name: values["errors"] for name, values in result["categories"].items()}
        # The -> the (1), cat -> cut (1), "today ." -> "to day" (2: substitution + substitution).
        self.assertEqual(categories, {"case_only": 1, "punctuation_spacing_only": 2, "word": 1})
        self.assertEqual(result["word_errors"], 4)
        lowercase = word_error_breakdown(references, predictions, strict=False)
        self.assertEqual(lowercase["categories"]["case_only"]["errors"], 0)


if __name__ == "__main__":
    unittest.main()
