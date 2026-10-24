"""Unit coverage for detector v2 building blocks and tightly spaced pages."""

from __future__ import annotations

import unittest

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.inference.line_detection import (
    detect_text_lines,
    detect_text_lines_v1,
    ink_coverage,
    pad_to_line_aspect,
    remove_long_runs,
    sauvola_ink,
    smear_rows,
    split_band,
)

SENTENCES = (
    "The quick brown fox jumps over the lazy dog",
    "Pack my box with five dozen liquor jugs today",
    "Sphinx of black quartz judge my vow quickly",
    "How vexingly quick daft zebras jump in the yard",
    "Bright vixens jump dozy fowl quack along here",
    "Jackdaws love my big sphinx of quartz again",
)


def _page(line_spacing: int, *, shadow: bool = False, ruled: bool = False) -> Image.Image:
    """Six text lines; a spacing at or below the glyph height leaves no white row between lines."""
    font = ImageFont.load_default(size=28)
    image = Image.new("L", (900, 60 + line_spacing * len(SENTENCES) + 40), 255)
    if shadow:
        gradient = np.linspace(255, 150, image.width, dtype=np.float64)
        image = Image.fromarray(np.tile(gradient, (image.height, 1)).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    for index, sentence in enumerate(SENTENCES):
        y = 50 + index * line_spacing
        if ruled:
            draw.line((0, y + 30, image.width, y + 30), fill=60, width=2)
        draw.text((40, y), sentence, fill=0, font=font)
    return image.convert("RGB")


class BuildingBlockTests(unittest.TestCase):
    def test_sauvola_finds_ink_under_a_shadow_that_a_fixed_threshold_misreads(self) -> None:
        gray = np.asarray(_page(60, shadow=True).convert("L"))
        ink = sauvola_ink(gray, 31)
        self.assertLess(ink[:, 700:].mean(), 0.2)
        self.assertGreater((gray[:, 700:] < 190).mean(), 0.9)

    def test_long_runs_are_removed_but_short_strokes_kept(self) -> None:
        ink = np.zeros((20, 100), dtype=bool)
        ink[5, :] = True
        ink[10, 10:20] = True
        cleaned = remove_long_runs(ink, 30, axis=1)
        self.assertFalse(cleaned[5].any())
        self.assertEqual(cleaned[10].sum(), 10)

    def test_smearing_is_horizontal_only(self) -> None:
        ink = np.zeros((5, 20), dtype=bool)
        ink[2, 2] = ink[2, 6] = True
        ink[0, 10] = ink[4, 10] = True
        smeared = smear_rows(ink, 4)
        self.assertTrue(smeared[2, 2:7].all())
        self.assertFalse(smeared[1:4, 10].any())

    def test_split_band_cuts_at_valleys(self) -> None:
        profile = np.tile(np.r_[np.full(15, 10.0), np.full(5, 1.0)], 3)[:55]
        pieces = split_band(profile, 0, 55, 20.0)
        self.assertEqual(len(pieces), 3)
        for _top, bottom in pieces[:-1]:
            self.assertGreaterEqual(bottom, 15)
            self.assertEqual(profile[bottom], 1.0)

    def test_short_crop_is_padded_with_its_background(self) -> None:
        crop = Image.new("RGB", (30, 20), (200, 190, 180))
        padded = pad_to_line_aspect(crop)
        self.assertEqual(padded.size, (80, 20))
        self.assertEqual(padded.getpixel((70, 10)), (200, 190, 180))
        line = Image.new("RGB", (200, 20), "white")
        self.assertIs(pad_to_line_aspect(line), line)


class TightPageTests(unittest.TestCase):
    def test_touching_lines_are_split_not_dropped(self) -> None:
        page = _page(30)
        self.assertEqual(detect_text_lines_v1(page).boxes, [])
        result = detect_text_lines(page)
        self.assertEqual(len(result.boxes), len(SENTENCES))
        centers = [(box[1] + box[3]) / 2 for box in result.boxes]
        for index, center in enumerate(centers):
            self.assertAlmostEqual(center, 50 + index * 30 + 15, delta=10)
        self.assertGreaterEqual(result.confidence, 0.9)

    def test_ruled_paper_and_shadow_do_not_add_or_merge_lines(self) -> None:
        result = detect_text_lines(_page(60, shadow=True, ruled=True))
        self.assertEqual(len(result.boxes), len(SENTENCES))

    def test_ink_coverage_counts_ink_outside_boxes(self) -> None:
        ink = np.zeros((40, 100), dtype=bool)
        ink[5:10, 10:90] = True
        ink[25:30, 10:90] = True
        self.assertEqual(ink_coverage(ink, [(0, 0, 100, 15), (0, 20, 100, 35)]), 1.0)
        self.assertAlmostEqual(ink_coverage(ink, [(0, 0, 100, 15)]), 0.5)
        self.assertEqual(ink_coverage(np.zeros((5, 5), dtype=bool), []), 0.0)

if __name__ == "__main__":
    unittest.main()
