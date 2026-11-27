"""Gold line crops for the user's real pages (scripts/make_gold_line_crops.py).

These crops are what separates segmentation error from recognition error on
real photos, and they are only worth that if each one holds exactly the line
its transcript names. The build refuses to write a page whose box count
differs from its transcript, which is how the two pages the detector gets
wrong were caught.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.make_gold_line_crops import SPEC_NAME, boxes_of, main  # noqa: E402

CROPS_DIR = PROJECT_ROOT / "data" / "derived" / "user_pages_gt_crops"


class BoxesOfTests(unittest.TestCase):
    def setUp(self) -> None:
        self.image = Image.new("RGB", (100, 80), "white")

    def test_boxes_pass_through_without_padding(self):
        spec = {"boxes": [[10, 20, 90, 40]]}
        self.assertEqual(boxes_of(spec, self.image, 0), [(10, 20, 90, 40)])

    def test_padding_grows_the_box(self):
        spec = {"boxes": [[10, 20, 90, 40]]}
        self.assertEqual(boxes_of(spec, self.image, 5), [(5, 15, 95, 45)])

    def test_padding_never_leaves_the_page(self):
        spec = {"boxes": [[2, 2, 98, 78]]}
        self.assertEqual(boxes_of(spec, self.image, 20), [(0, 0, 100, 80)])


class BuildRefusalTests(unittest.TestCase):
    def test_a_page_with_the_wrong_box_count_is_refused(self):
        """A spec that cannot be paired with the transcript must not silently write crops."""
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            # bio2 has 13 transcript lines; offer two boxes.
            (out / SPEC_NAME).write_text(json.dumps({"bio2": {"boxes": [[0, 0, 10, 10], [0, 10, 10, 20]]}}),
                                         encoding="utf-8")
            with self.assertRaises(SystemExit) as caught:
                main(["--build", "--out", str(out), "--pages", "bio2"])
            self.assertIn("could not be paired", str(caught.exception))

    def test_a_missing_page_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / SPEC_NAME).write_text(json.dumps({}), encoding="utf-8")
            with self.assertRaises(SystemExit):
                main(["--build", "--out", str(out), "--pages", "bio2"])

    def test_propose_and_build_are_exclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit):
                main(["--out", tmp])


@unittest.skipUnless((CROPS_DIR / SPEC_NAME).is_file(), "gold crops have not been built in this checkout")
class BuiltCropsTests(unittest.TestCase):
    """The crops that are actually checked in must still pair with the transcripts."""

    def setUp(self) -> None:
        self.spec = json.loads((CROPS_DIR / SPEC_NAME).read_text(encoding="utf-8"))

    def test_every_page_has_one_crop_per_transcript_line(self):
        from scripts.evaluate_realworld import load_gt_lines
        from scripts.evaluate_release import user_pages

        for name, _, gt_path in user_pages():
            with self.subTest(page=name):
                expected = len(load_gt_lines(gt_path))
                self.assertEqual(len(self.spec[name]["boxes"]), expected)
                self.assertEqual(len(sorted((CROPS_DIR / name).glob("*.png"))), expected)

    def test_the_fifty_benchmark_lines_are_all_there(self):
        self.assertEqual(sum(len(page["boxes"]) for page in self.spec.values()), 50)

    def test_boxes_are_in_reading_order(self):
        for name, page in self.spec.items():
            with self.subTest(page=name):
                tops = [box[1] for box in page["boxes"]]
                self.assertEqual(tops, sorted(tops))

    def test_no_box_is_empty(self):
        for name, page in self.spec.items():
            for index, (x0, y0, x1, y1) in enumerate(page["boxes"], 1):
                with self.subTest(page=name, line=index):
                    self.assertGreater(x1, x0)
                    self.assertGreater(y1, y0)


if __name__ == "__main__":
    unittest.main()
