"""Unit coverage for box deduplication, border debris and detection warnings."""

from __future__ import annotations

import unittest

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.inference.line_detection import (
    INK_MARGIN_FRACTION,
    LineDetection,
    deduplicate_boxes,
    detect_text_lines,
    drop_border_debris,
    needs_straightening,
    trim_box_to_ink,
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


class BoxTrimTests(unittest.TestCase):
    """A hand-drawn box is trimmed back to the writing plus a standard margin."""

    TEXT_ORIGIN = (60, 170)

    def _ruled_page(self) -> tuple[Image.Image, tuple[int, int, int, int]]:
        """A ruled page with one written line, and that line's dark-ink bounding box."""
        image = Image.new("RGB", (700, 400), (252, 250, 245))
        draw = ImageDraw.Draw(image)
        for y in range(80, 400, 60):
            draw.line((20, y, 680, y), fill=(170, 190, 215), width=2)  # ruled paper
        draw.line((40, 0, 40, 400), fill=(215, 170, 180), width=2)     # margin rule
        draw.text(self.TEXT_ORIGIN, "An apple a day keeps doctor", fill=(25, 25, 45), font=ImageFont.load_default(size=34))
        dark = np.asarray(image.convert("L")) < 128
        rows, columns = np.flatnonzero(dark.any(axis=1)), np.flatnonzero(dark.any(axis=0))
        return image, (int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1)

    def test_loose_box_is_trimmed_to_the_writing(self) -> None:
        image, ink = self._ruled_page()
        loose = (30, 90, 690, 390)  # five rule spaces of blank paper around one line
        trimmed = trim_box_to_ink(image, loose)

        ink_height = ink[3] - ink[1]
        margin = max(2, round(ink_height * INK_MARGIN_FRACTION))
        # Every dark pixel of the line is still inside the box.
        self.assertLessEqual(trimmed[0], ink[0])
        self.assertLessEqual(trimmed[1], ink[1])
        self.assertGreaterEqual(trimmed[2], ink[2])
        self.assertGreaterEqual(trimmed[3], ink[3])
        # And no more than the standard margin (plus a pixel of antialiasing) around it.
        for side, (edge, inked) in enumerate(zip(trimmed, ink)):
            slack = abs(edge - inked)
            self.assertLessEqual(slack, margin + 2, f"side {side}: {slack} px of slack")
        self.assertLess(trimmed[3] - trimmed[1], (loose[3] - loose[1]) * 0.35)

    def test_trimming_is_stable_on_an_already_tight_box(self) -> None:
        image, _ = self._ruled_page()
        once = trim_box_to_ink(image, (30, 90, 690, 390))
        twice = trim_box_to_ink(image, once)
        for first, second in zip(once, twice):
            self.assertLessEqual(abs(first - second), 3)

    def test_blank_and_tiny_boxes_are_returned_unchanged(self) -> None:
        image, _ = self._ruled_page()
        blank = (300, 260, 600, 340)  # ruled paper, no writing
        self.assertEqual(trim_box_to_ink(image, blank), blank)
        tiny = (100, 180, 112, 192)
        self.assertEqual(trim_box_to_ink(image, tiny), tiny)

    def test_margin_may_reach_outside_a_box_drawn_too_tight(self) -> None:
        image, ink = self._ruled_page()
        tight = (ink[0] + 2, ink[1] + 2, ink[2] - 2, ink[3] - 2)
        trimmed = trim_box_to_ink(image, tight)
        self.assertLess(trimmed[1], tight[1])
        self.assertGreater(trimmed[3], tight[3])


if __name__ == "__main__":
    unittest.main()
