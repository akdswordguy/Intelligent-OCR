"""Tests for the school_notebooks_EN COCO loader and its page-level split."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.prepare_school_notebooks import (  # noqa: E402
    writer_audit,
    writer_independent_split,
    writer_of,
)
from src.data.school_notebooks import (  # noqa: E402
    PUPIL_TEXT,
    TEACHER_COMMENT,
    TEXT_LINE,
    PageLines,
    pad_box,
    parse_coco,
    polygon_box,
)


def word(image_id, group_id, text, x0, y0, x1, y1, category=PUPIL_TEXT):
    """A COCO word annotation whose polygon is the given rectangle."""
    return {
        "category_id": category,
        "image_id": image_id,
        "group_id": group_id,
        "segmentation": [[x0, y0, x1, y0, x1, y1, x0, y1]],
        "attributes": {"occluded": False, "translation": text},
    }


def image(image_id, file_name, width=1000, height=800):
    return {"id": image_id, "file_name": file_name, "width": width, "height": height}


class PolygonBoxTests(unittest.TestCase):
    def test_box_spans_every_polygon_point(self):
        segmentation = [[10.4, 20.9, 30.0, 18.2, 28.5, 44.1]]
        self.assertEqual(polygon_box(segmentation), (10, 18, 30, 44))

    def test_box_covers_multiple_polygons(self):
        segmentation = [[0, 0, 5, 5], [90, 80, 100, 95]]
        self.assertEqual(polygon_box(segmentation), (0, 0, 100, 95))

    def test_empty_segmentation_is_rejected(self):
        with self.assertRaises(ValueError):
            polygon_box([])


class ParseCocoTests(unittest.TestCase):
    def test_words_are_grouped_into_lines_by_group_id(self):
        data = {
            "images": [image(0, "en_hw2022_01_1.jpg")],
            "annotations": [
                word(0, 7, "world", 300, 100, 400, 140),
                word(0, 7, "Hello", 100, 100, 200, 140),
                word(0, 8, "again", 100, 300, 200, 340),
            ],
        }
        (page,) = parse_coco(data)
        self.assertEqual([line.text for line in page.lines], ["Hello world", "again"])
        self.assertEqual([line.word_count for line in page.lines], [2, 1])

    def test_words_are_ordered_left_to_right_not_by_annotation_order(self):
        data = {
            "images": [image(0, "en_hw2022_01_1.jpg")],
            "annotations": [
                word(0, 1, "third", 500, 100, 600, 140),
                word(0, 1, "first", 100, 100, 200, 140),
                word(0, 1, "second", 300, 100, 400, 140),
            ],
        }
        (page,) = parse_coco(data)
        self.assertEqual(page.lines[0].text, "first second third")

    def test_lines_are_ordered_down_the_page_regardless_of_group_id(self):
        # Real pages number groups in reverse reading order, so sorting by
        # group_id would invert the transcript.
        data = {
            "images": [image(0, "en_hw2022_01_1.jpg")],
            "annotations": [
                word(0, 28, "top", 100, 20, 200, 60),
                word(0, 27, "middle", 100, 200, 200, 240),
                word(0, 26, "bottom", 100, 400, 200, 440),
            ],
        }
        (page,) = parse_coco(data)
        self.assertEqual([line.text for line in page.lines], ["top", "middle", "bottom"])

    def test_side_note_on_the_same_row_follows_the_line_it_sits_beside(self):
        data = {
            "images": [image(0, "en_hw2022_01_1.jpg")],
            "annotations": [
                word(0, 2, "note", 800, 100, 900, 140),
                word(0, 1, "main", 100, 100, 200, 140),
            ],
        }
        (page,) = parse_coco(data)
        self.assertEqual([line.text for line in page.lines], ["main", "note"])

    def test_line_box_is_the_union_of_its_word_boxes(self):
        data = {
            "images": [image(0, "en_hw2022_01_1.jpg")],
            "annotations": [
                word(0, 1, "a", 100, 110, 200, 150),
                word(0, 1, "b", 300, 100, 420, 140),
            ],
        }
        (page,) = parse_coco(data)
        self.assertEqual(page.lines[0].box, (100, 100, 420, 150))

    def test_text_line_polygons_are_ignored(self):
        # text_line annotations carry no text and no group_id; including them
        # would invent an empty line.
        data = {
            "images": [image(0, "en_hw2022_01_1.jpg")],
            "annotations": [
                word(0, 1, "real", 100, 100, 200, 140),
                {
                    "category_id": TEXT_LINE,
                    "image_id": 0,
                    "segmentation": [[90, 95, 500, 95, 500, 150, 90, 150]],
                    "attributes": {"occluded": False},
                },
            ],
        }
        (page,) = parse_coco(data)
        self.assertEqual([line.text for line in page.lines], ["real"])

    def test_words_without_a_group_id_are_dropped_and_counted(self):
        data = {
            "images": [image(0, "en_hw2022_01_1.jpg")],
            "annotations": [
                word(0, 1, "kept", 100, 100, 200, 140),
                word(0, None, "margin", 700, 200, 800, 240),
                word(0, None, "scribble", 700, 600, 800, 640),
            ],
        }
        (page,) = parse_coco(data)
        self.assertEqual([line.text for line in page.lines], ["kept"])
        self.assertEqual(page.dropped_words, 2)

    def test_blank_translations_do_not_create_empty_lines(self):
        data = {
            "images": [image(0, "en_hw2022_01_1.jpg")],
            "annotations": [word(0, 1, "   ", 100, 100, 200, 140)],
        }
        (page,) = parse_coco(data)
        self.assertEqual(page.lines, ())

    def test_teacher_comments_can_be_excluded_by_category(self):
        data = {
            "images": [image(0, "en_hw2022_01_1.jpg")],
            "annotations": [
                word(0, 1, "pupil", 100, 100, 200, 140),
                word(0, 2, "teacher", 100, 300, 200, 340, category=TEACHER_COMMENT),
            ],
        }
        (page,) = parse_coco(data, categories=frozenset({PUPIL_TEXT}))
        self.assertEqual([line.text for line in page.lines], ["pupil"])

    def test_pages_with_no_annotations_are_still_returned(self):
        data = {"images": [image(5, "en_hw2022_09_7.jpg")], "annotations": []}
        (page,) = parse_coco(data)
        self.assertEqual(page.lines, ())
        self.assertEqual(page.page_name, "en_hw2022_09_7")

    def test_page_text_joins_lines_with_newlines(self):
        data = {
            "images": [image(0, "en_hw2022_01_1.jpg")],
            "annotations": [
                word(0, 1, "one", 100, 100, 200, 140),
                word(0, 2, "two", 100, 300, 200, 340),
            ],
        }
        (page,) = parse_coco(data)
        self.assertEqual(page.text(), "one\ntwo")

    def test_annotations_are_kept_with_their_own_image(self):
        data = {
            "images": [image(0, "en_hw2022_01_1.jpg"), image(1, "en_hw2022_02_2.jpg")],
            "annotations": [
                word(0, 1, "first page", 100, 100, 200, 140),
                word(1, 1, "second page", 100, 100, 200, 140),
            ],
        }
        first, second = parse_coco(data)
        self.assertEqual(first.lines[0].text, "first page")
        self.assertEqual(second.lines[0].text, "second page")


class PadBoxTests(unittest.TestCase):
    def test_padding_grows_the_box_by_a_fraction_of_its_height(self):
        self.assertEqual(pad_box((100, 100, 300, 200), 1000, 800, 0.1), (90, 90, 310, 210))

    def test_padding_is_clipped_to_the_page(self):
        self.assertEqual(pad_box((5, 5, 995, 795), 1000, 800, 0.5), (0, 0, 1000, 800))

    def test_zero_fraction_still_pads_by_one_pixel(self):
        # A box tight to the ink crops glyph edges, so never pad by nothing.
        self.assertEqual(pad_box((100, 100, 300, 200), 1000, 800, 0.0), (99, 99, 301, 201))


class WriterIdTests(unittest.TestCase):
    def test_writer_is_the_field_after_the_year(self):
        self.assertEqual(writer_of("en_hw2022_01_12"), "01")
        self.assertEqual(writer_of("en_hw2022_14_IMG_20211001_134505"), "14")

    def test_unexpected_page_name_is_rejected(self):
        with self.assertRaises(ValueError):
            writer_of("some_other_dataset_page")


def make_pages(spec: dict[str, int]) -> list[PageLines]:
    """One PageLines per page name, with `spec` giving pages per writer."""
    pages = []
    for writer, count in spec.items():
        for index in range(count):
            pages.append(PageLines(
                file_name=f"en_hw2022_{writer}_{index}.jpg",
                image_id=len(pages),
                width=1000,
                height=800,
                lines=(),
                dropped_words=0,
            ))
    return pages


class WriterIndependentSplitTests(unittest.TestCase):
    def setUp(self):
        self.pages = make_pages({f"{i:02d}": 5 for i in range(1, 13)})  # 12 writers, 60 pages

    def test_no_writer_appears_in_two_splits(self):
        assignment = writer_independent_split(self.pages, 0.2, 0.1, seed=42)
        audit = writer_audit(assignment)
        self.assertTrue(audit["writer_independent"])
        self.assertEqual(audit["train_test_shared_writers"], [])
        self.assertEqual(audit["train_val_shared_writers"], [])

    def test_every_page_is_assigned_exactly_once(self):
        assignment = writer_independent_split(self.pages, 0.2, 0.1, seed=42)
        assigned = [page.page_name for pages in assignment.values() for page in pages]
        self.assertEqual(sorted(assigned), sorted(page.page_name for page in self.pages))
        self.assertEqual(len(assigned), len(set(assigned)))

    def test_split_is_deterministic_for_a_seed(self):
        first = writer_independent_split(self.pages, 0.2, 0.1, seed=7)
        second = writer_independent_split(self.pages, 0.2, 0.1, seed=7)
        self.assertEqual(
            {k: [p.page_name for p in v] for k, v in first.items()},
            {k: [p.page_name for p in v] for k, v in second.items()},
        )

    def test_different_seeds_can_choose_different_writers(self):
        held_out = set()
        for seed in range(6):
            assignment = writer_independent_split(self.pages, 0.2, 0.1, seed=seed)
            held_out.add(tuple(sorted({writer_of(p.page_name) for p in assignment["test"]})))
        self.assertGreater(len(held_out), 1)

    def test_test_split_reaches_the_requested_share_of_pages(self):
        assignment = writer_independent_split(self.pages, 0.2, 0.1, seed=42)
        self.assertGreaterEqual(len(assignment["test"]), 0.2 * len(self.pages))

    def test_all_pages_of_a_held_out_writer_go_to_the_same_split(self):
        assignment = writer_independent_split(self.pages, 0.2, 0.1, seed=42)
        location = {}
        for split, pages in assignment.items():
            for page in pages:
                location.setdefault(writer_of(page.page_name), set()).add(split)
        for writer, splits in location.items():
            self.assertEqual(len(splits), 1, f"writer {writer} spans {splits}")

    def test_uneven_writers_still_split_cleanly(self):
        pages = make_pages({"01": 20, "02": 1, "03": 1, "04": 1})
        assignment = writer_independent_split(pages, 0.2, 0.1, seed=3)
        self.assertTrue(writer_audit(assignment)["writer_independent"])
        self.assertEqual(
            sum(len(v) for v in assignment.values()), len(pages)
        )


class WriterAuditTests(unittest.TestCase):
    def test_shared_writers_are_reported(self):
        assignment = {
            "train": make_pages({"01": 2, "02": 1}),
            "val": make_pages({"01": 1}),
            "test": make_pages({"02": 1, "09": 1}),
        }
        audit = writer_audit(assignment)
        self.assertFalse(audit["writer_independent"])
        self.assertEqual(audit["train_val_shared_writers"], ["01"])
        self.assertEqual(audit["train_test_shared_writers"], ["02"])

    def test_published_split_leakage_is_detected(self):
        # Mirrors the real dataset: its test writers mostly appear in train.
        assignment = {
            "train": make_pages({f"{i:02d}": 1 for i in range(1, 12)}),
            "val": make_pages({"01": 1, "14": 1}),
            "test": make_pages({"01": 1, "02": 1, "14": 1}),
        }
        audit = writer_audit(assignment)
        self.assertFalse(audit["writer_independent"])
        self.assertEqual(audit["train_test_shared_writers"], ["01", "02"])


if __name__ == "__main__":
    unittest.main()
