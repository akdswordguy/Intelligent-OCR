"""Saving the draft: PDF, Word, searchable PDF.

The point of these tests is that what is saved is *the draft as the reader left
it* - their typing included and the chosen transcript applied - not the first
reading. Every test writes a real file into a temporary folder and reads it
back; none of them loads a model.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from src.app_qt.export import write_docx, write_pdf, write_searchable_pdf  # noqa: E402
from src.application.mvp_pipeline import DocumentPage, LineRegion, OCRDocument, recognize_page  # noqa: E402
from src.application.review import CLEAN, EXACT  # noqa: E402


def docx_lines(path: Path) -> list[str]:
    """Every paragraph's text, in order, straight out of the package."""
    import xml.etree.ElementTree as ET

    namespace = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with zipfile.ZipFile(path) as archive:
        tree = ET.fromstring(archive.read("word/document.xml"))
    out: list[str] = []
    for paragraph in tree.iter(f"{namespace}p"):
        out.append("".join(node.text or "" for node in paragraph.iter(f"{namespace}t")))
    return out


def text_renders() -> bool:
    """Whether Qt has a font it can draw with, so a PDF comes out as text.

    The offscreen platform plugin starts with an empty font database, and Qt
    draws every missing glyph as a filled box - a real PDF with no extractable
    text. One of the project's own OFL fonts is registered to get round that, so
    these tests check the real thing rather than skipping. If even that is
    unavailable the text assertions are skipped; the structural ones still run.
    """
    from PySide6.QtGui import QFontDatabase

    if QFontDatabase.families():
        return True
    for font in sorted((PROJECT_ROOT / "data" / "external" / "fonts").glob("*.ttf")):
        if QFontDatabase.addApplicationFont(str(font)) != -1:
            return True
    return False


def pdf_text(path: Path) -> str:
    import pymupdf

    with pymupdf.open(path) as document:
        return "\n".join(page.get_text() for page in document)


class WriterTests(unittest.TestCase):
    """The three writers, on their own."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory(prefix="ocr_export_test_")
        self.folder = Path(self._dir.name)

    def tearDown(self) -> None:
        self._dir.cleanup()

    def test_a_pdf_holds_the_text_as_text(self) -> None:
        if not text_renders():
            self.skipTest("no font available to draw with")
        target = write_pdf(self.folder / "out.pdf", ["hello there\nsecond line"], title="out")
        self.assertTrue(target.exists())
        extracted = pdf_text(target)
        self.assertIn("hello there", extracted)
        self.assertIn("second line", extracted)

    def test_a_pdf_is_far_smaller_than_a_page_image(self) -> None:
        """The readable PDF is text, not a picture - that is why it is the default."""
        target = write_pdf(self.folder / "small.pdf", ["a short page of text"])
        self.assertLess(target.stat().st_size, 60_000)

    def test_each_page_becomes_its_own_pdf_page(self) -> None:
        """A page break per page, which a form feed in plain text would not give."""
        import pymupdf

        target = write_pdf(self.folder / "two.pdf", ["page one", "page two"])
        with pymupdf.open(target) as document:
            self.assertEqual(document.page_count, 2)
            if not text_renders():
                return
            self.assertIn("page one", document[0].get_text())
            self.assertIn("page two", document[1].get_text())

    def test_a_missing_suffix_is_not_invented_for_the_caller(self) -> None:
        """write_pdf writes where it is told; the suffix is the window's business."""
        target = write_pdf(self.folder / "plain", ["text"])
        self.assertEqual(target.name, "plain")

    def test_word_keeps_one_paragraph_per_line(self) -> None:
        target = write_docx(self.folder / "out.docx", ["first line\nsecond line"])
        self.assertEqual(docx_lines(target)[:2], ["first line", "second line"])

    def test_word_files_open_as_valid_packages(self) -> None:
        target = write_docx(self.folder / "valid.docx", ["anything"])
        with zipfile.ZipFile(target) as archive:
            self.assertIsNone(archive.testzip())
            self.assertIn("word/document.xml", archive.namelist())
            self.assertIn("[Content_Types].xml", archive.namelist())

    def _document(self, texts=("first line", "second line")) -> OCRDocument:
        from tests.test_page_editing import Recognizer

        page = DocumentPage(1, Image.new("RGB", (900, 400), "white"), (675.0, 300.0))
        page.regions = [LineRegion(bbox=(20, 20 + 130 * i, 820, 110 + 130 * i))
                        for i in range(len(texts))]
        recognize_page(page, Recognizer(list(texts)))
        return OCRDocument(source_path=Path("page.png"), pages=[page], is_pdf=False)

    def test_a_searchable_pdf_carries_the_page_image_and_finds_its_text(self) -> None:
        import pymupdf

        document = self._document()
        target = write_searchable_pdf(self.folder / "s.pdf", document)
        with pymupdf.open(target) as opened:
            self.assertTrue(opened[0].get_images(), "the scan itself must still be there")
            if text_renders():
                self.assertTrue(opened[0].search_for("first"), "its text must be findable")

    def test_a_searchable_pdf_can_carry_the_corrected_text_instead(self) -> None:
        """The invisible layer is the reader's text when one is supplied."""
        if not text_renders():
            self.skipTest("no font available to draw with")
        document = self._document(("ther are two", "second line"))
        target = write_searchable_pdf(
            self.folder / "fixed.pdf", document, line_texts=[["there are two", "second line"]],
        )
        extracted = pdf_text(target)
        self.assertIn("there are two", extracted)
        self.assertNotIn("ther are two", extracted)


class ChoiceTests(unittest.TestCase):
    """Exact against clean, and the reader's own typing, as the editor reports them."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        from src.app_qt.draft_editor import DraftEditor

        self.editor = DraftEditor()

    def tearDown(self) -> None:
        self.editor.deleteLater()

    def _spelling_page(self):
        """A page carrying one tracked spelling change, so the two views differ."""
        from src.application.review import ReviewWord, Suggestion

        lines = [("the sentance is here", False)]
        word = ReviewWord(
            line=0, index=1, raw="sentance", confidence=0.9, char_span=(4, 12), final="sentance",
            spelling=Suggestion(proposed="sentence", reason="not a word we know", source="spelling"),
        )
        return lines, [word]

    def test_the_two_views_differ_only_where_a_change_is_tracked(self) -> None:
        lines, words = self._spelling_page()
        self.editor.set_page(lines, words)
        self.assertTrue(self.editor.views_differ())
        self.assertIn("sentance", self.editor.text_in(EXACT))
        self.assertIn("sentence", self.editor.text_in(CLEAN))

    def test_a_page_with_no_corrections_needs_no_question(self) -> None:
        self.editor.set_page([("plain text here", False)], [])
        self.assertFalse(self.editor.views_differ())

    def test_typing_survives_a_view_toggle(self) -> None:
        """The bug this guards: a re-render used to put the raw text back."""
        from PySide6.QtGui import QTextCursor

        lines, words = self._spelling_page()
        self.editor.set_page(lines, words)
        cursor = self.editor.textCursor()
        cursor.setPosition(0)
        cursor.select(QTextCursor.SelectionType.LineUnderCursor)
        cursor.insertText("my own words entirely")
        self.editor.set_view(CLEAN)
        self.assertIn("my own words entirely", self.editor.get_text())
        self.editor.set_view(EXACT)
        self.assertIn("my own words entirely", self.editor.get_text())

    def test_typing_is_what_both_exports_carry(self) -> None:
        from PySide6.QtGui import QTextCursor

        lines, words = self._spelling_page()
        self.editor.set_page(lines, words)
        cursor = self.editor.textCursor()
        cursor.setPosition(0)
        cursor.select(QTextCursor.SelectionType.LineUnderCursor)
        cursor.insertText("my own words entirely")
        self.assertEqual(self.editor.text_in(EXACT), "my own words entirely")
        self.assertEqual(self.editor.text_in(CLEAN), "my own words entirely")

    def test_later_keystrokes_are_kept_too(self) -> None:
        """A released line is captured on every change, not only the first."""
        from PySide6.QtGui import QTextCursor

        self.editor.set_page([("one two", False)], [])
        cursor = self.editor.textCursor()
        cursor.setPosition(0)
        cursor.insertText("A")
        cursor.insertText("B")
        self.editor.set_view(CLEAN)
        self.assertEqual(self.editor.text_in(EXACT), "ABone two")

    def test_line_texts_leaves_out_the_paragraph_blanks(self) -> None:
        """A searchable PDF needs one string per box, with no blank lines."""
        self.editor.set_page([("first", False), ("second", True)], [])
        self.assertEqual(self.editor.line_texts(EXACT), ["first", "second"])
        self.assertEqual(self.editor.text_in(EXACT), "first\n\nsecond")


if __name__ == "__main__":
    unittest.main()
