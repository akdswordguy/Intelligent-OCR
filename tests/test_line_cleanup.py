"""Unit coverage for box deduplication, border debris and detection warnings."""

from __future__ import annotations

import unittest

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.inference.line_detection import (
    LineDetection,
    deduplicate_boxes,
    detect_text_lines,
    drop_border_debris,
    needs_straightening,
)


def _two_lines() -> np.ndarray:
    ink = np.zeros((200, 400), dtype=bool)
    ink[40:60, 20:380] = True   # line A, centre 50
    ink[90:110, 20:380] = True  # line B, centre 100
    return ink


class DeduplicationTests(unittest.TestCase):
    def test_tall_box_does_not_swallow_its_neighbour(self) -> None:
        ink = _two_lines()
        boxes = [(10, 35, 390, 65), (10, 35, 390, 115)]  # A, and a tall box reaching over A to B
        self.assertEqual(deduplicate_boxes(boxes, ink), boxes)

    def test_box_shifted_off_its_line_is_dropped(self) -> None:
        ink = _two_lines()
        ink[150:152, 20:380] = True  # a thin ghost below B
        boxes = [(10, 35, 390, 65), (10, 85, 390, 115), (10, 100, 390, 160)]
        self.assertEqual(deduplicate_boxes(boxes, ink), boxes[:2])

    def test_near_duplicate_keeps_the_one_with_more_ink(self) -> None:
        ink = _two_lines()
        boxes = [(10, 35, 390, 65), (10, 38, 200, 64)]
        self.assertEqual(deduplicate_boxes(boxes, ink), [boxes[0]])


class BorderDebrisTests(unittest.TestCase):
    def test_low_ink_or_edge_band_boxes_at_border_are_dropped(self) -> None:
        ink = np.zeros((1000, 600), dtype=bool)
        lines = [(50, y, 550, y + 30) for y in range(200, 800, 100)]
        for x0, y0, x1, y1 in lines:
            ink[y0 + 5:y1 - 5, x0:x1] = True
        ink[5:30, 300:600] = True   # desk edge: much ink, but inside the top 4% band
        ink[600:605, 0:40] = True   # speck at the left border
        boxes = sorted(lines + [(300, 0, 600, 35), (0, 595, 45, 610)], key=lambda box: box[1])
        self.assertEqual(drop_border_debris(boxes, ink), lines)

    def test_real_lines_touching_the_border_are_kept(self) -> None:
        ink = np.zeros((300, 400), dtype=bool)
        lines = [(0, 50, 400, 80), (0, 150, 400, 180)]
        for x0, y0, x1, y1 in lines:
            ink[y0:y1, x0:x1] = True
        self.assertEqual(drop_border_debris(lines, ink), lines)


class WarningTests(unittest.TestCase):
    def _page(self, size: int, angle: float = 0.0) -> Image.Image:
        font = ImageFont.load_default(size=size)
        image = Image.new("RGB", (int(size * 30), int(size * 12)), "white")
        draw = ImageDraw.Draw(image)
        for index in range(5):
            draw.text((size, size + index * size * 2), "Handwriting sample line number", fill="black", font=font)
        return image.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor="white") if angle else image

    def test_small_text_gets_a_low_resolution_warning(self) -> None:
        small = detect_text_lines(self._page(14))
        large = detect_text_lines(self._page(44))
        resolution_warnings = [warning for warning in small.warnings if "Small text" in warning]
        self.assertEqual(len(resolution_warnings), 1)
        # The warning is about recognition quality, not a detection failure.
        self.assertIn("OCR accuracy", resolution_warnings[0])
        self.assertIn("not line detection", resolution_warnings[0])
        self.assertFalse(any("Small text" in warning for warning in large.warnings))

    def test_tilt_above_one_degree_suggests_straightening(self) -> None:
        tilted = detect_text_lines(self._page(40, angle=3.0))
        straight = detect_text_lines(self._page(40))
        self.assertTrue(needs_straightening(tilted))
        self.assertFalse(needs_straightening(straight))

    def test_threshold_rule(self) -> None:
        base = dict(boxes=[], paragraph_breaks=set(), confidence=1.0, message="")
        self.assertFalse(needs_straightening(LineDetection(**base, skew_degrees=0.75)))
        self.assertTrue(needs_straightening(LineDetection(**base, skew_degrees=-1.25)))
        self.assertTrue(needs_straightening(LineDetection(**base, curvature_lines=0.8)))


if __name__ == "__main__":
    unittest.main()
