"""Unit coverage for phone-photo geometry and ruled-page line detection (detector v3)."""

from __future__ import annotations

import unittest

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.application.mvp_pipeline import DocumentPage, LineRegion, straighten_page
from src.inference.line_detection import detect_text_lines, drop_faint_ink, ruled_line_bands
from src.inference.page_geometry import (
    colour_rule_cleanup,
    estimate_dewarp,
    horizontal_rule_mask,
    rectify_page,
    rule_grid,
    rule_spacing,
)

WORDS = ("Glaucoma drainage devices and surgery", "Primary angle closure glaucoma today",
         "Mechanism of angle closure in adults", "Relative pupillary block of the iris",
         "Aqueous cannot flow from PC to AC", "Iris bombe means a convex iris shape")


def _ruled_page(angle: float = 0.0) -> Image.Image:
    """Lined notebook page: pale blue rules every 50 px, dark writing on every second rule space."""
    font = ImageFont.load_default(size=30)
    page = Image.new("RGB", (1000, 760), (235, 232, 225))
    draw = ImageDraw.Draw(page)
    for y in range(60, 740, 50):
        draw.line((0, y, 1000, y), fill=(150, 170, 215), width=2)
    for index, text in enumerate(WORDS):
        draw.text((60, 60 + 100 * index + 12), text, fill=(40, 20, 90), font=font)
    return page.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=(235, 232, 225)) if angle else page


class RuleGridTests(unittest.TestCase):
    def test_spacing_survives_every_second_rule_missing_and_duplicates(self) -> None:
        rows = [100, 150, 250, 253, 350, 375, 400, 425]
        self.assertAlmostEqual(rule_spacing(np.diff(rows)), 25, delta=1)

    def test_grid_drops_off_grid_rows_and_fills_hidden_rules(self) -> None:
        rows = [12, 197, 300, 344, 388, 476, 520, 564, 608, 1700]
        grid, spacing = rule_grid(rows, (300, 700), 2000)
        self.assertAlmostEqual(spacing, 44, delta=1)
        self.assertNotIn(12, grid)
        self.assertNotIn(197, grid)
        self.assertTrue(any(abs(row - 432) <= 2 for row in grid))  # hidden under writing
        self.assertLessEqual(grid[-1], 700 + spacing)

    def test_unruled_rows_give_no_grid(self) -> None:
        self.assertIsNone(rule_grid([10, 90, 300], (0, 400), 400))

    def test_one_window_per_inked_rule_space(self) -> None:
        profile = np.zeros(300)
        profile[60:90] = 50   # text between rules 50 and 100
        profile[160:190] = 50  # text between rules 150 and 200
        profile[120:122] = 1   # a stray dot between 100 and 150
        windows = ruled_line_bands(profile, [50, 100, 150, 200, 250], 50.0)
        self.assertEqual(len(windows), 2)
        self.assertTrue(windows[0][0] < 60 and windows[0][1] > 90)
        self.assertTrue(windows[1][0] < 160 and windows[1][1] > 190)


class MaskCleanupTests(unittest.TestCase):
    def test_drifting_rule_is_one_structure(self) -> None:
        ink = np.zeros((40, 400), dtype=bool)
        for x in range(400):
            ink[20 + x // 200, x] = True  # steps down one row halfway
        self.assertEqual(horizontal_rule_mask(ink, 300).sum(), 400)

    def test_colour_cleanup_removes_rule_coloured_ink_only(self) -> None:
        rgb = np.full((20, 300, 3), 230, dtype=np.uint8)
        ink = np.zeros((20, 300), dtype=bool)
        rule = np.zeros_like(ink)
        rgb[5, :] = (150, 170, 215)
        ink[5, :] = rule[5, :] = True
        rgb[10:14, 10:290] = (40, 20, 90)
        ink[10:14, 10:290] = True
        rgb[15, 20:80] = (155, 172, 210)  # rule-coloured residue the run test missed
        ink[15, 20:80] = True
        cleaned = colour_rule_cleanup(rgb, ink, rule)
        self.assertFalse(cleaned[15].any())
        self.assertTrue(cleaned[10:14, 10:290].all())
        grey = np.full_like(rgb, 230)
        grey[5, :] = 120
        grey[10:14, 10:290] = 110
        grey[15, 20:80] = 118
        self.assertTrue((colour_rule_cleanup(grey, ink, rule) == ink).all())

    def test_faint_show_through_is_dropped(self) -> None:
        rgb = np.full((10, 100, 3), 220, dtype=np.uint8)
        ink = np.zeros((10, 100), dtype=bool)
        rgb[2:4, :60] = 60
        ink[2:4, :60] = True
        rgb[6:8, :60] = 185
        ink[6:8, :60] = True
        kept = drop_faint_ink(rgb, ink)
        self.assertTrue(kept[2:4, :60].all())
        self.assertFalse(kept[6:8].any())


class DewarpTests(unittest.TestCase):
    def test_sheared_lines_become_flat(self) -> None:
        ink = np.zeros((400, 600), dtype=bool)
        for base in range(40, 360, 40):
            for x in range(600):
                y = base + int(x * 0.04)  # 24 px drop across the page
                ink[y:y + 6, x] = True
        flat = estimate_dewarp(ink).apply(ink)
        before = np.square(ink.sum(axis=1).astype(float)).sum()
        after = np.square(flat.sum(axis=1).astype(float)).sum()
        self.assertGreater(after, before * 2)


class RuledPageTests(unittest.TestCase):
    def test_tilted_ruled_photo_gives_one_box_per_written_line(self) -> None:
        straight, rectification = rectify_page(_ruled_page(angle=2.0))
        self.assertAlmostEqual(rectification.angle, -2.0, delta=0.5)
        result = detect_text_lines(straight)
        self.assertEqual(len(result.boxes), len(WORDS))
        self.assertGreaterEqual(result.confidence, 0.8)

    def test_straighten_page_only_before_boxes(self) -> None:
        page = DocumentPage(1, _ruled_page(angle=2.0), (750.0, 570.0))
        old_size = page.image.size
        straighten_page(page)
        scale_x = page.page_size_points[0] / page.image.width
        self.assertAlmostEqual(scale_x, 750.0 / old_size[0])
        page.regions = [LineRegion((10, 10, 500, 40))]
        with self.assertRaises(ValueError):
            straighten_page(page)


if __name__ == "__main__":
    unittest.main()
