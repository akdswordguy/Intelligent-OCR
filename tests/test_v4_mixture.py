"""Unit coverage for the v4 training mix: synthetic lines, photo augmentation, GNHK and mixing."""

from __future__ import annotations

import math
import unittest

import numpy as np
from PIL import Image

from src.data.gnhk import GNHKWord, build_lines, cluster_rows, rotate_points, usable
from src.data.mixture import MixedLineDataset, build_plan, parse_mix
from src.data.photo_augmentation import PhotoAugmenter
from src.data.synthetic import HandwritingRenderer, available_fonts, generate_line, random_text


def _line_image(width: int = 420, height: int = 70) -> Image.Image:
    image = Image.new("RGB", (width, height), (245, 244, 238))
    from PIL import ImageDraw

    ImageDraw.Draw(image).text((12, 18), "a handwritten line", fill=(30, 30, 60))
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
        for expected in ("aditya", "i am", "my name is", "dear"):
            self.assertIn(expected, joined)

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

    def test_writing_stays_the_darkest_part_of_the_crop(self) -> None:
        image = _line_image()
        augmented = np.asarray(PhotoAugmenter(1.0, seed=9)(image).convert("L"), dtype=np.float32)
        self.assertLess(float(np.percentile(augmented, 2)), float(np.percentile(augmented, 60)) - 20)


class GNHKLineTests(unittest.TestCase):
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
