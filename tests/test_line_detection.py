"""Unit coverage for lightweight line detection; run manually when authorized."""

from __future__ import annotations

import unittest

from PIL import Image, ImageDraw

from src.application.mvp_pipeline import (
    DocumentPage,
    apply_detected_lines,
    detect_page_lines,
    recognize_page,
)


def _handwritten_like_page() -> Image.Image:
    image = Image.new("RGB", (500, 260), "white")
    draw = ImageDraw.Draw(image)
    for y, label in ((24, "First handwritten line"), (68, "Second handwritten line"), (158, "New paragraph")):
        draw.text((40, y), label, fill="black")
    return image


class LineDetectionTests(unittest.TestCase):
    def test_detects_lines_in_reading_order_and_marks_paragraph_gap(self) -> None:
        page = DocumentPage(1, _handwritten_like_page(), (375, 195))

        result = detect_page_lines(page)

        self.assertGreaterEqual(result.confidence, 0.8)
        self.assertEqual(len(result.boxes), 3)
        self.assertEqual(list(result.boxes), sorted(result.boxes, key=lambda box: box[1]))
        self.assertEqual(result.paragraph_breaks, {2})

    def test_blank_page_returns_actionable_manual_fallback(self) -> None:
        page = DocumentPage(1, Image.new("RGB", (300, 200), "white"), (225, 150))

        result = detect_page_lines(page)

        self.assertEqual(result.boxes, [])
        self.assertEqual(result.confidence, 0.0)
        self.assertIn("manually", result.message)

    def test_detected_regions_each_get_a_separate_ocr_call_and_keep_paragraph_break(self) -> None:
        page = DocumentPage(1, _handwritten_like_page(), (375, 195))
        detection = detect_page_lines(page)
        apply_detected_lines(page, detection)

        class InferenceStub:
            def __init__(self) -> None:
                self.crop_sizes: list[tuple[int, int]] = []

            def predict_image(self, image: Image.Image) -> str:
                self.crop_sizes.append(image.size)
                return f"line {len(self.crop_sizes)}"

        inference = InferenceStub()
        recognize_page(page, inference)

        self.assertEqual(len(inference.crop_sizes), 3)
        self.assertEqual(page.raw_text, "line 1\nline 2\n\nline 3")
        self.assertTrue(page.regions[2].paragraph_before)


if __name__ == "__main__":
    unittest.main()
