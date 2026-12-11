"""Editing a page's line boxes after it has been read.

The risk these tests exist for is silent misattribution: insert or delete a
line and every review word after it shifts, so a wrong shift attaches one
line's decisions to another line's text and nothing visibly fails.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image  # noqa: E402

from src.application.mvp_pipeline import (  # noqa: E402
    DocumentPage,
    LineRegion,
    delete_region,
    insert_region,
    recognize_page,
    reread_region,
)
from src.inference.word_confidence import LineConfidence, WordConfidence  # noqa: E402


def _confidence(text: str) -> LineConfidence:
    words = []
    cursor = 0
    for token in text.split():
        start = text.index(token, cursor)
        cursor = start + len(token)
        words.append(WordConfidence(word=token, confidence=0.9, mean_confidence=0.9,
                                    char_span=(start, cursor), alternatives=(), doubtful=False))
    return LineConfidence(text=text, sequence_score=-0.1, words=tuple(words), beam_texts=(text,))


class Recognizer:
    """Returns a scripted line per call, so a re-read can differ from the first read."""

    supports_confidence = True

    def __init__(self, texts: list[str]) -> None:
        self.texts = list(texts)
        self.calls = 0

    def predict_with_confidence(self, images):
        out = []
        for _ in images:
            text = self.texts[min(self.calls, len(self.texts) - 1)]
            self.calls += 1
            out.append(_confidence(text))
        return out

    def predict_image(self, image):  # pragma: no cover
        raise AssertionError("the confidence path should be used")


def _page(count: int) -> DocumentPage:
    page = DocumentPage(1, Image.new("RGB", (900, 140 * count + 80), "white"), (675.0, 100.0 * count))
    page.regions = [LineRegion(bbox=(20, 20 + 130 * i, 820, 110 + 130 * i)) for i in range(count)]
    return page


class InsertTests(unittest.TestCase):
    def test_a_box_lands_in_reading_order(self) -> None:
        page = _page(3)
        # between the first and the second line
        position = insert_region(page, (20, 120, 820, 160))
        self.assertEqual(position, 1)
        tops = [region.bbox[1] for region in page.regions]
        self.assertEqual(tops, sorted(tops), "regions must stay top to bottom")

    def test_a_box_above_everything_becomes_the_first_line(self) -> None:
        page = _page(3)
        self.assertEqual(insert_region(page, (20, 0, 820, 15)), 0)

    def test_a_box_below_everything_becomes_the_last_line(self) -> None:
        page = _page(3)
        self.assertEqual(insert_region(page, (20, 2000, 820, 2040)), 3)

    def test_the_new_line_starts_empty(self) -> None:
        page = _page(2)
        position = insert_region(page, (20, 120, 820, 160))
        self.assertEqual(page.regions[position].raw_text, "")

    def test_inserting_shifts_the_later_lines_decisions(self) -> None:
        page = _page(3)
        recognize_page(page, Recognizer(["first line", "second line", "third line"]))
        before = {word.line: word.raw for word in page.review_words if word.index == 0}
        self.assertEqual(before, {0: "first", 1: "second", 2: "third"})

        insert_region(page, (20, 120, 820, 160))  # becomes line 1
        after = {word.line: word.raw for word in page.review_words if word.index == 0}
        self.assertEqual(after, {0: "first", 2: "second", 3: "third"},
                         "the words after the insert must move with their line")

    def test_the_editor_lines_and_the_words_still_agree(self) -> None:
        page = _page(3)
        recognize_page(page, Recognizer(["alpha one", "beta two", "gamma three"]))
        insert_region(page, (20, 120, 820, 160))
        for word in page.review_words:
            raw = page.editor_lines[word.line][0]
            self.assertEqual(raw[word.char_span[0]:word.char_span[1]], word.raw)


class DeleteTests(unittest.TestCase):
    def test_deleting_removes_the_line_and_its_words(self) -> None:
        page = _page(3)
        recognize_page(page, Recognizer(["first line", "second line", "third line"]))
        delete_region(page, 1)
        self.assertEqual(len(page.regions), 2)
        self.assertEqual({word.line for word in page.review_words}, {0, 1})

    def test_deleting_shifts_the_later_lines_down(self) -> None:
        page = _page(3)
        recognize_page(page, Recognizer(["first line", "second line", "third line"]))
        delete_region(page, 0)
        survivors = {word.line: word.raw for word in page.review_words if word.index == 0}
        self.assertEqual(survivors, {0: "second", 1: "third"})

    def test_the_spans_still_match_after_a_delete(self) -> None:
        page = _page(4)
        recognize_page(page, Recognizer(["aa bb", "cc dd", "ee ff", "gg hh"]))
        delete_region(page, 2)
        for word in page.review_words:
            raw = page.editor_lines[word.line][0]
            self.assertEqual(raw[word.char_span[0]:word.char_span[1]], word.raw)

    def test_an_impossible_index_is_refused(self) -> None:
        page = _page(2)
        with self.assertRaises(IndexError):
            delete_region(page, 5)


class RereadTests(unittest.TestCase):
    def test_only_the_named_line_changes(self) -> None:
        page = _page(3)
        recognize_page(page, Recognizer(["comparesetace oligonthr", "second line", "third line"]))
        self.assertEqual(page.regions[0].raw_text, "comparesetace oligonthr")

        reread_region(page, 0, Recognizer(["compare face algoxithm"]))
        self.assertEqual(page.regions[0].raw_text, "compare face algoxithm")
        self.assertEqual(page.regions[1].raw_text, "second line")
        self.assertEqual(page.regions[2].raw_text, "third line")

    def test_another_lines_decisions_survive_a_reread(self) -> None:
        page = _page(2)
        recognize_page(page, Recognizer(["bad text", "keep me"]))
        kept = [word for word in page.review_words if word.line == 1]
        kept[0].edit("KEPT")

        reread_region(page, 0, Recognizer(["good text"]))
        after = [word for word in page.review_words if word.line == 1]
        self.assertEqual(after[0].final, "KEPT", "a re-read must not touch another line's edits")

    def test_the_re_read_line_gets_fresh_words(self) -> None:
        page = _page(2)
        recognize_page(page, Recognizer(["aa bb", "cc dd"]))
        reread_region(page, 0, Recognizer(["xx yy zz"]))
        fresh = [word.raw for word in page.review_words if word.line == 0]
        self.assertEqual(fresh, ["xx", "yy", "zz"])

    def test_the_words_stay_in_reading_order(self) -> None:
        page = _page(3)
        recognize_page(page, Recognizer(["aa bb", "cc dd", "ee ff"]))
        reread_region(page, 1, Recognizer(["mm nn"]))
        order = [(word.line, word.char_span[0]) for word in page.review_words]
        self.assertEqual(order, sorted(order))

    def test_a_reread_works_on_an_already_recognized_page(self) -> None:
        """recognize_page refuses one; that is exactly why reread_region exists."""
        page = _page(2)
        recognize_page(page, Recognizer(["aa bb", "cc dd"]))
        self.assertTrue(page.recognized)
        reread_region(page, 0, Recognizer(["zz"]))  # must not raise

    def test_an_impossible_index_is_refused(self) -> None:
        page = _page(2)
        with self.assertRaises(IndexError):
            reread_region(page, 9, Recognizer(["x"]))

    def test_a_newly_inserted_line_can_be_read(self) -> None:
        page = _page(2)
        recognize_page(page, Recognizer(["aa bb", "cc dd"]))
        position = insert_region(page, (20, 120, 820, 160))
        text = reread_region(page, position, Recognizer(["brand new line"]))
        self.assertEqual(text, "brand new line")
        self.assertEqual(page.regions[position].raw_text, "brand new line")
        for word in page.review_words:
            raw = page.editor_lines[word.line][0]
            self.assertEqual(raw[word.char_span[0]:word.char_span[1]], word.raw)


if __name__ == "__main__":
    unittest.main()
