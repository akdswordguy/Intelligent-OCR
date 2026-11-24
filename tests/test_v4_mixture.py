"""Unit coverage for the v4 training mix: synthetic lines, photo augmentation, GNHK and mixing."""

from __future__ import annotations

import math
import unittest

import numpy as np
from PIL import Image

from src.data.gnhk import MIN_LINE_HEIGHT, GNHKWord, build_lines, cluster_rows, rotate_points, usable
from src.data.line_crops import (
    ink_column_coverage, ink_mask, ink_outside_fraction, mask_outside_polygons, matches_its_words, polygon_mask,
)
from src.data.mixture import MixedLineDataset, build_plan, parse_mix
from src.data.photo_augmentation import (
    BASELINE_BAND, MIN_SMALL_HEIGHT, PhotoAugmenter, _low_resolution, _ruled_lines, is_legible,
)
from src.data.synthetic import (
    SENTENCE_FRAMES, HandwritingRenderer, available_fonts, generate_line, has_repeated_word, random_text,
)


def _line_image(width: int = 420, height: int = 70) -> Image.Image:
    image = Image.new("RGB", (width, height), (245, 244, 238))
    from PIL import ImageDraw, ImageFont

    draw = ImageDraw.Draw(image)
    draw.text((12, height // 5), "a handwritten line", fill=(30, 30, 60),
              font=ImageFont.load_default(size=max(12, height // 3)))
    return image


def _word(text: str, x0: float, y0: float, x1: float, y1: float, line_index: int = 0, kind: str = "H") -> GNHKWord:
    return GNHKWord(text=text, corners=((x0, y0), (x1, y0), (x1, y1), (x0, y1)), line_index=line_index, kind=kind)


class SyntheticTextTests(unittest.TestCase):
    def test_text_is_filled_in_and_varied(self) -> None:
        import random

        rng = random.Random(5)
        texts = [random_text(rng) for _ in range(200)]
        self.assertFalse(any("{" in text or "}" in text for text in texts), "an unfilled placeholder leaked into the text")
        self.assertTrue(all(text.strip() for text in texts))
        self.assertGreater(len(set(texts)), 150)
        joined = " ".join(texts).lower()
        # Frames, not names: the names themselves must stay out of the
        # benchmarks' vocabulary (tests/test_blocklist.py).
        for expected in ("i am", "my name is", "dear", "is my username"):
            self.assertIn(expected, joined)

    def test_no_long_word_repeats_inside_a_line(self) -> None:
        import random

        rng = random.Random(19)
        texts = [random_text(rng) for _ in range(400)]
        offenders = [text for text in texts if has_repeated_word(text)]
        self.assertEqual(offenders, [])
        self.assertTrue(has_repeated_word("process cell retinopathy process"))
        self.assertFalse(has_repeated_word("the leaf of the plant"))  # short words may repeat

    def test_most_lines_are_sentence_frames_not_word_runs(self) -> None:
        import random

        rng = random.Random(23)
        texts = [random_text(rng) for _ in range(400)]
        starts = tuple(frame.split("{")[0] for frame in SENTENCE_FRAMES if not frame.startswith("{"))
        framed = sum(text.startswith(starts) for text in texts)
        self.assertGreater(framed / len(texts), 0.4)

    def test_no_frame_repeats_the_same_filler_twice(self) -> None:
        import random

        rng = random.Random(11)
        for _ in range(300):
            text = random_text(rng)
            if " and " in text and "not the same thing" in text:
                first, second = text.split(" and ")[0], text.split(" and ")[1].split(" are")[0]
                self.assertNotEqual(first, second)


@unittest.skipUnless(available_fonts(), "handwriting fonts are not installed in data/external/fonts")
class SyntheticRenderTests(unittest.TestCase):
    def test_render_is_deterministic_and_line_shaped(self) -> None:
        renderer = HandwritingRenderer()
        first = generate_line(3, renderer, seed=7)
        second = generate_line(3, renderer, seed=7)
        self.assertEqual(first.text, second.text)
        self.assertEqual(first.image.tobytes(), second.image.tobytes())
        self.assertNotEqual(generate_line(4, renderer, seed=7).text, first.text)
        self.assertGreater(first.image.width, first.image.height)
        # Ink on paper: dark pixels exist, but the crop is mostly background.
        dark = (np.asarray(first.image.convert("L")) < 128).mean()
        self.assertGreater(dark, 0.005)
        self.assertLess(dark, 0.5)


class LineCropMaskingTests(unittest.TestCase):
    """Masking outside the word polygons, and the quality measure that drops bad crops."""

    @staticmethod
    def _crop_with_neighbour() -> tuple[Image.Image, list[tuple[tuple[float, float], ...]]]:
        """A crop holding one annotated word and a slice of the line below it."""
        from PIL import ImageDraw

        image = Image.new("RGB", (300, 90), (250, 249, 244))
        draw = ImageDraw.Draw(image)
        draw.rectangle((20, 20, 160, 50), fill=(30, 30, 50))    # the annotated word
        draw.rectangle((20, 78, 280, 88), fill=(30, 30, 50))    # the line below, unannotated
        polygon = ((16.0, 16.0), (164.0, 16.0), (164.0, 54.0), (16.0, 54.0))
        return image, [polygon]

    def test_mask_removes_the_neighbour_and_keeps_the_word(self) -> None:
        image, polygons = self._crop_with_neighbour()
        masked = mask_outside_polygons(image, polygons)

        pixels = np.asarray(masked.convert("L"))
        self.assertLess(pixels[20:50, 20:160].mean(), 100)   # the word is still there
        self.assertGreater(pixels[78:88, 20:280].mean(), 200)  # the neighbour is paper now
        self.assertEqual(masked.size, image.size)

    def test_outside_fraction_ignores_the_line_below_but_not_an_unannotated_word(self) -> None:
        from PIL import ImageDraw

        image, polygons = self._crop_with_neighbour()
        # The line below sits outside the words' own rows: masking removes it,
        # so it must not count towards dropping this line.
        self.assertEqual(ink_outside_fraction(image, polygons), 0.0)
        self.assertGreater(ink_outside_fraction(image, polygons, band_only=False), 0.2)

        # A word on the same rows that nobody annotated does count: the
        # transcript would be missing it.
        ImageDraw.Draw(image).rectangle((200, 22, 280, 48), fill=(30, 30, 50))
        self.assertGreater(ink_outside_fraction(image, polygons), 0.2)

    def test_masking_leaves_nothing_outside(self) -> None:
        image, polygons = self._crop_with_neighbour()
        masked = mask_outside_polygons(image, polygons)
        self.assertLess(ink_outside_fraction(masked, polygons, band_only=False), 0.05)

    def test_margin_keeps_ascenders_just_outside_the_polygon(self) -> None:
        image, polygons = self._crop_with_neighbour()
        mask = np.asarray(polygon_mask(image.size, polygons, margin=10))
        self.assertTrue(mask[16 - 8, 90] > 0, "the margin should reach above the polygon")
        self.assertTrue(mask[54 + 8, 90] > 0, "the margin should reach below the polygon")
        self.assertEqual(mask[85, 250], 0, "the neighbouring line stays outside")

    def test_a_crop_whose_ink_does_not_span_it_is_refused(self) -> None:
        from PIL import ImageDraw

        # A real line crop is cut to its words, so ink runs across it.
        line = Image.new("RGB", (400, 60), (250, 249, 245))
        draw = ImageDraw.Draw(line)
        for start in range(10, 380, 70):
            draw.rectangle((start, 18, start + 55, 44), fill=(35, 35, 55))
        self.assertGreater(ink_column_coverage(line), 0.5)
        self.assertTrue(matches_its_words(line))

        # A crop holding only a ruled line, the way a misplaced polygon leaves it.
        stray = Image.new("RGB", (400, 60), (250, 249, 245))
        ImageDraw.Draw(stray).line((40, 0, 46, 60), fill=(60, 70, 140), width=5)
        self.assertLess(ink_column_coverage(stray), 0.2)
        self.assertFalse(matches_its_words(stray))

    def test_blank_crop_has_no_ink_and_no_outside_fraction(self) -> None:
        blank = Image.new("RGB", (120, 40), (250, 250, 245))
        self.assertFalse(ink_mask(blank).any())
        self.assertEqual(ink_outside_fraction(blank, [((5.0, 5.0), (50.0, 5.0), (50.0, 30.0), (5.0, 30.0))]), 0.0)


class PhotoAugmentationTests(unittest.TestCase):
    def test_zero_probability_is_identity(self) -> None:
        image = _line_image()
        self.assertIs(PhotoAugmenter(0.0)(image), image)

    def test_seeded_and_shape_preserving(self) -> None:
        image = _line_image()
        first = PhotoAugmenter(1.0, seed=3)(image)
        second = PhotoAugmenter(1.0, seed=3)(image)
        self.assertEqual(first.tobytes(), second.tobytes())
        self.assertEqual(first.mode, "RGB")
        self.assertEqual(first.size, image.size)  # no transform changes the crop's size
        self.assertNotEqual(first.tobytes(), image.convert("RGB").tobytes())

    def test_survives_a_tiny_crop(self) -> None:
        tiny = Image.new("RGB", (24, 12), "white")
        self.assertEqual(PhotoAugmenter(1.0, seed=1)(tiny).size, (24, 12))

    def test_augmentation_never_leaves_the_line_illegible(self) -> None:
        for height in (30, 60, 120):
            image = _line_image(height=height)
            for seed in range(12):
                self.assertTrue(is_legible(PhotoAugmenter(1.0, seed=seed)(image)),
                                f"height {height}, seed {seed} came out unreadable")

    def test_legibility_check_rejects_a_washed_out_crop(self) -> None:
        from PIL import ImageFilter

        self.assertTrue(is_legible(_line_image()))
        washed = Image.new("RGB", (200, 40), (240, 240, 238))
        self.assertFalse(is_legible(washed))
        faint = Image.blend(_line_image(), Image.new("RGB", _line_image().size, (245, 245, 243)), 0.92)
        self.assertFalse(is_legible(faint.filter(ImageFilter.GaussianBlur(3))))

    def test_downscaling_stops_at_a_readable_height(self) -> None:
        import random

        rng = random.Random(2)
        tall = _line_image(height=120)
        self.assertGreaterEqual(_low_resolution(tall, rng).height, MIN_SMALL_HEIGHT)
        short = _line_image(height=MIN_SMALL_HEIGHT - 4)
        self.assertIs(_low_resolution(short, rng), short)  # already at the limit: left alone

    def test_rules_are_drawn_below_the_writing_and_lighter_than_ink(self) -> None:
        import random

        image = _line_image(height=100)
        ruled = _ruled_lines(image, random.Random(7))
        changed = np.asarray(ruled.convert("L"), dtype=int) != np.asarray(image.convert("L"), dtype=int)
        rows = np.flatnonzero(changed.any(axis=1))
        self.assertTrue(rows.size, "no rule was drawn")
        self.assertGreaterEqual(rows.min(), image.height * (BASELINE_BAND[0] - 0.08),
                                "a rule crossed the middle of the letters")
        # The rule is lighter than the writing it shares the crop with.
        grey = np.asarray(ruled.convert("L"), dtype=float)
        self.assertGreater(grey[changed].mean(), float(np.percentile(grey, 2)) + 40)

    def test_writing_stays_the_darkest_part_of_the_crop(self) -> None:
        image = _line_image()
        augmented = np.asarray(PhotoAugmenter(1.0, seed=9)(image).convert("L"), dtype=np.float32)
        self.assertLess(float(np.percentile(augmented, 2)), float(np.percentile(augmented, 60)) - 20)


class GNHKLineTests(unittest.TestCase):
    def test_unreadably_short_crops_are_refused(self) -> None:
        # The app warns under 30 px of line height; the dataset must not feed
        # the model crops no one could read.
        self.assertGreaterEqual(MIN_LINE_HEIGHT, 24)


    def test_marker_and_printed_words_disqualify_a_line(self) -> None:
        self.assertTrue(usable([_word("Hello", 0, 0, 50, 20), _word("there", 60, 0, 110, 20)]))
        self.assertFalse(usable([_word("Hello", 0, 0, 50, 20), _word("%math%", 60, 0, 110, 20)]))
        self.assertFalse(usable([_word("Hello", 0, 0, 50, 20), _word("Printed", 60, 0, 110, 20, kind="P")]))
        self.assertFalse(usable([]))

    def test_one_line_index_holding_two_blocks_becomes_two_rows(self) -> None:
        words = [
            _word("left", 10, 100, 90, 140),
            _word("column", 100, 100, 200, 140),
            _word("far", 900, 600, 980, 640),   # a second block, same line_idx
            _word("below", 990, 600, 1080, 640),
        ]
        rows = cluster_rows(words)
        self.assertEqual([len(row) for row in rows], [2, 2])
        self.assertEqual([word.text for word in rows[0]], ["left", "column"])

    def test_build_lines_keeps_reading_order_and_text(self) -> None:
        words = [
            _word("world", 120, 50, 220, 90),
            _word("Hello", 10, 50, 110, 90),
            _word("second", 10, 200, 120, 240, line_index=1),
        ]
        lines = build_lines("page", words)
        self.assertEqual([line.text for line in lines], ["Hello world", "second"])
        self.assertEqual(lines[0].box, (10, 50, 220, 90))
        self.assertAlmostEqual(lines[0].angle, 0.0, places=5)
        self.assertAlmostEqual(lines[0].word_height, 40.0)

    def test_a_tilted_line_reports_its_angle(self) -> None:
        words = [_word("downhill", 0, 0, 100, 40), _word("to the right", 110, 20, 210, 60)]
        line = build_lines("page", words)[0]
        self.assertGreater(line.angle, 5.0)

    def test_rotate_points_matches_pil(self) -> None:
        image = Image.new("L", (400, 120), 255)
        image.putpixel((320, 30), 0)
        rotated = image.rotate(12.0, resample=Image.Resampling.NEAREST, expand=True, fillcolor=255)
        ys, xs = np.nonzero(np.asarray(rotated) < 128)
        moved = rotate_points(((320, 30),), image.size, rotated.size, 12.0)[0]
        self.assertAlmostEqual(moved[0], float(xs.mean()), delta=1.5)
        self.assertAlmostEqual(moved[1], float(ys.mean()), delta=1.5)


class _FakeDataset:
    def __init__(self, name: str, size: int) -> None:
        self.name, self.size = name, size

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> str:
        return f"{self.name}:{index}"


class MixtureTests(unittest.TestCase):
    def test_parse_mix(self) -> None:
        self.assertEqual(parse_mix("iam=0.4, synthetic=0.6"), {"iam": 0.4, "synthetic": 0.6})
        with self.assertRaises(ValueError):
            parse_mix("nonsense=1")
        with self.assertRaises(ValueError):
            parse_mix("iam=lots")
        with self.assertRaises(ValueError):
            parse_mix("")

    def test_plan_follows_the_weights_and_is_seeded(self) -> None:
        sizes = {"iam": 1000, "school": 100, "synthetic": 10_000}
        weights = {"iam": 0.4, "school": 0.1, "synthetic": 0.5}
        plan = build_plan(sizes, weights, 1000, seed=1)
        self.assertEqual(len(plan.picks), 1000)
        self.assertEqual(plan.counts, {"iam": 400, "school": 100, "synthetic": 500})
        self.assertEqual(plan.picks, build_plan(sizes, weights, 1000, seed=1).picks)
        self.assertNotEqual(plan.picks, build_plan(sizes, weights, 1000, seed=2).picks)
        # A component smaller than its quota repeats; a larger one does not.
        self.assertAlmostEqual(plan.repeats["school"], 1.0)
        self.assertAlmostEqual(plan.repeats["iam"], 0.4)
        iam_indices = [index for name, index in plan.picks if name == "iam"]
        self.assertEqual(len(set(iam_indices)), len(iam_indices))

    def test_small_component_is_sampled_with_replacement(self) -> None:
        plan = build_plan({"school": 50}, {"school": 1.0}, 200, seed=3)
        self.assertEqual(len(plan.picks), 200)
        self.assertAlmostEqual(plan.repeats["school"], 4.0)
        self.assertLessEqual(len({index for _, index in plan.picks}), 50)

    def test_mixed_dataset_routes_to_its_components(self) -> None:
        components = {"iam": _FakeDataset("iam", 100), "synthetic": _FakeDataset("synthetic", 100)}
        mixed = MixedLineDataset(components, {"iam": 0.5, "synthetic": 0.5}, 40, seed=4)
        self.assertEqual(len(mixed), 40)
        values = [mixed[index] for index in range(len(mixed))]
        self.assertEqual(sum(value.startswith("iam:") for value in values), 20)
        for index, value in enumerate(values):
            name, inner = mixed.source(index)
            self.assertEqual(value, f"{name}:{inner}")
        self.assertIn("iam 20 (50%", mixed.describe())

    def test_unknown_component_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            MixedLineDataset({"iam": _FakeDataset("iam", 10)}, {"gnhk": 1.0}, 10)


if __name__ == "__main__":
    unittest.main()
