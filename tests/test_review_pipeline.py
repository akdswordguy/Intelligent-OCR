"""Page OCR with B1 confidence feeds the review words, and export records every decision."""

import json
import math
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.application.mvp_pipeline import DocumentPage, LineRegion, OCRDocument, PresetRecognizer, export_document, recognize_page
from src.application.review import KEPT
from src.inference.word_confidence import build_line_confidence


def _line(text, confidences):
    words = text.split()
    return build_line_confidence(
        tokens=[("" if i == 0 else "Ġ") + w for i, w in enumerate(words)],
        log_probs=[math.log(c) for c in confidences],
        tokens_to_string=lambda parts: "".join(parts).replace("Ġ", " "),
        text=text, beam_texts=(text, text.replace("fine", "fire")), sequence_score=-0.2,
    )


class ConfidenceBackend:
    def __init__(self):
        self.options = None

    def predict_image(self, image, **options):
        raise AssertionError("the confidence path should be used")

    def predict_with_confidence(self, images, **options):
        self.options = options
        return [_line("the weather is fine", [0.9, 0.9, 0.9, 0.2]), _line("Dear Sarah", [0.9, 0.1])][: len(images)]


class ReviewPipelineTests(unittest.TestCase):
    def _page(self):
        page = DocumentPage(1, Image.new("RGB", (800, 600), "white"), (600.0, 450.0))
        page.regions = [LineRegion((10, 10, 700, 60)), LineRegion((10, 80, 700, 130))]
        return page

    def test_confidence_path_builds_review_words(self):
        backend = ConfidenceBackend()
        page = self._page()
        recognize_page(page, PresetRecognizer(backend, {"num_beams": 5}), user_dictionary=["Sarah"])
        self.assertEqual(backend.options, {"num_beams": 5})
        self.assertEqual(page.raw_text, "the weather is fine\nDear Sarah")
        self.assertEqual([w.raw for w in page.review_words if w.is_issue], ["fine"])  # Sarah protected
        self.assertEqual(page.review_words[3].alternatives, ("fire",))
        self.assertIsNotNone(page.regions[0].confidence)

    def test_export_records_word_decisions(self):
        page = self._page()
        recognize_page(page, PresetRecognizer(ConfidenceBackend(), {}))
        page.review_words[3].keep_original()
        with tempfile.TemporaryDirectory() as name:
            output = export_document(OCRDocument(Path(name) / "note.png", [page], False), name)
            review = json.loads((output / "note.review.json").read_text(encoding="utf-8"))
        words = review["pages"][0]["word_review"]
        self.assertEqual(words[3]["raw"], "fine")
        self.assertEqual(words[3]["decision"], KEPT)
        self.assertEqual(words[3]["alternatives"], ["fire"])
        self.assertEqual(review["pages"][0]["line_regions"][0]["beam_texts"][1], "the weather is fire")


if __name__ == "__main__":
    unittest.main()
