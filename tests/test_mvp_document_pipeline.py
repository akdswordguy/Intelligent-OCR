"""Focused export and review-audit tests for the OCR MVP; run manually when authorized."""

from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont

from src.application.mvp_pipeline import (
    DocumentPage,
    LineRegion,
    OCRDocument,
    RetryResult,
    _proposed_changes,
    _crop_region,
    detect_page_lines,
    export_document,
    recognize_page,
    retry_region,
    suspicion_flags,
    trim_region_box,
)


class ManualBoxTrimTests(unittest.TestCase):
    """A loose hand-drawn box is cut back to the writing before it reaches the recogniser."""

    def _ruled_page(self) -> DocumentPage:
        image = Image.new("RGB", (700, 400), (252, 250, 245))
        draw = ImageDraw.Draw(image)
        for y in range(80, 400, 60):
            draw.line((20, y, 680, y), fill=(170, 190, 215), width=2)
        draw.text((60, 170), "An apple a day keeps doctor", fill=(25, 25, 45), font=ImageFont.load_default(size=34))
        return DocumentPage(page_number=1, image=image, page_size_points=(525, 300))

    @staticmethod
    def _ink_fraction(image: Image.Image) -> float:
        pixels = np.asarray(image.convert("L"))
        return float((pixels < 128).mean())

    def test_trimmed_box_gives_the_recogniser_a_line_shaped_crop(self) -> None:
        page = self._ruled_page()
        loose = (30, 90, 690, 390)
        trimmed = trim_region_box(page, loose)

        self.assertLess(trimmed[3] - trimmed[1], (loose[3] - loose[1]) * 0.35)
        # The same writing now fills far more of the crop that is recognized.
        loose_crop = _crop_region(page, LineRegion(loose))
        trimmed_crop = _crop_region(page, LineRegion(trimmed))
        self.assertGreater(self._ink_fraction(trimmed_crop), self._ink_fraction(loose_crop) * 2.5)

    def test_detector_boxes_are_left_alone(self) -> None:
        page = self._ruled_page()
        detected = detect_page_lines(page).boxes
        self.assertTrue(detected)
        for box in detected:
            trimmed = trim_region_box(page, box)
            for edge, trimmed_edge in zip(box, trimmed):
                self.assertLessEqual(abs(edge - trimmed_edge), 6)


class OCRExportTests(unittest.TestCase):
    def _make_document(self, source_path: Path) -> OCRDocument:
        page = DocumentPage(
            page_number=1,
            image=Image.new("RGB", (240, 120), "white"),
            page_size_points=(180, 90),
            regions=[LineRegion((15, 25, 220, 55), "A raw transcrption.")],
            recognized=True,
            corrected_text="A raw transcription.\n[[?uncertain?]]",
        )
        return OCRDocument(source_path=source_path, pages=[page], is_pdf=False)

    def test_review_records_manual_changes_and_uncertainty(self) -> None:
        changes = _proposed_changes("the raw line", "the corrected line")

        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0]["resolution"], "manually_entered")
        self.assertEqual(changes[0]["operation"], "replace")

    def test_export_writes_separate_raw_corrected_docx_pdf_and_review_json(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_name:
            temporary = Path(temporary_name)
            document = self._make_document(temporary / "sample.png")
            document.ocr_instructions = "Keep names and numbers unchanged unless I approve an edit."
            document.pages[0].regions[0].retries.append(
                RetryResult(
                    preprocessing="threshold_170",
                    text="A retried transcription.",
                    suspicion_flags=[],
                )
            )

            output_dir = export_document(document, temporary)

            self.assertEqual(
                {path.suffix for path in output_dir.iterdir()},
                {".txt", ".docx", ".pdf", ".json"},
            )
            self.assertEqual((output_dir / "sample.raw.txt").read_text(encoding="utf-8"), "A raw transcrption.")
            self.assertEqual(
                (output_dir / "sample.corrected.txt").read_text(encoding="utf-8"),
                "A raw transcription.\n[[?uncertain?]]",
            )
            with zipfile.ZipFile(output_dir / "sample.docx") as docx:
                self.assertIn("word/document.xml", docx.namelist())
                self.assertIn(b"A raw transcription.", docx.read("word/document.xml"))

            with pymupdf.open(output_dir / "sample.searchable.pdf") as searchable_pdf:
                self.assertEqual(searchable_pdf.page_count, 1)
                self.assertIn("A raw transcrption.", searchable_pdf[0].get_text())

            review = json.loads((output_dir / "sample.review.json").read_text(encoding="utf-8"))
            self.assertEqual(review["pages"][0]["uncertain_spans"], ["uncertain"])
            self.assertTrue(review["pages"][0]["proposed_changes"])
            self.assertEqual(
                review["ocr_instructions_note"],
                "Stored as user preferences only; not passed to TrOCR and does not alter preprocessing or recognition.",
            )
            self.assertEqual(review["ocr_instructions"], document.ocr_instructions)
            line_review = review["pages"][0]["line_regions"][0]
            self.assertEqual(line_review["raw_text"], "A raw transcrption.")
            self.assertEqual(line_review["retry_results"][0]["preprocessing"], "threshold_170")
            self.assertEqual(line_review["retry_results"][0]["text"], "A retried transcription.")

    def test_export_refuses_unrecognized_pages(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_name:
            temporary = Path(temporary_name)
            document = self._make_document(temporary / "sample.png")
            document.pages[0].recognized = False

            with self.assertRaisesRegex(ValueError, "Run OCR on every page"):
                export_document(document, temporary)

    def test_export_refuses_to_overwrite_an_existing_output_folder(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_name:
            temporary = Path(temporary_name)
            document = self._make_document(temporary / "sample.png")
            (temporary / "sample_ocr").mkdir()

            with self.assertRaises(FileExistsError):
                export_document(document, temporary)

    def test_page_sized_region_is_rejected_before_ocr(self) -> None:
        class InferenceStub:
            called = False

            def predict_image(self, _image: Image.Image) -> str:
                self.called = True
                return "must not run"

        page = DocumentPage(
            page_number=1,
            image=Image.new("RGB", (240, 120), "white"),
            page_size_points=(180, 90),
            regions=[LineRegion((0, 0, 240, 120))],
        )
        inference = InferenceStub()

        with self.assertRaisesRegex(ValueError, "Split it into individual lines"):
            recognize_page(page, inference)
        self.assertFalse(inference.called)
        self.assertFalse(page.recognized)

    def test_retry_preserves_original_and_corrected_text(self) -> None:
        class InferenceStub:
            def __init__(self) -> None:
                self.results = iter(["#riginal text", "original text"])

            def predict_image(self, _image: Image.Image) -> str:
                return next(self.results)

        page = DocumentPage(
            page_number=1,
            image=Image.new("RGB", (240, 120), "white"),
            page_size_points=(180, 90),
            regions=[LineRegion((15, 25, 220, 55))],
        )
        inference = InferenceStub()
        recognize_page(page, inference)
        raw_before_retry = page.regions[0].raw_text
        page.corrected_text = "manually reviewed text"

        retry = retry_region(page, 0, inference, "sharpened_grayscale")

        self.assertEqual(raw_before_retry, "#riginal text")
        self.assertEqual(page.regions[0].raw_text, raw_before_retry)
        self.assertEqual(page.corrected_text, "manually reviewed text")
        self.assertEqual(retry.text, "original text")
        self.assertEqual(retry.preprocessing, "sharpened_grayscale")
        self.assertEqual(len(page.regions[0].retries), 1)

    def test_suspicious_output_is_flagged_without_rewriting_it(self) -> None:
        output = "########"

        flags = suspicion_flags(output)

        self.assertEqual(output, "########")
        self.assertEqual(len(flags), 2)
        self.assertTrue(any("nonalphabetic" in flag for flag in flags))
        self.assertTrue(any("Repeated" in flag for flag in flags))

    def test_initial_crop_preserves_source_rgb_and_uses_modest_padding(self) -> None:
        source_color = (210, 160, 110)
        page = DocumentPage(
            page_number=1,
            image=Image.new("RGB", (100, 80), source_color),
            page_size_points=(75, 60),
            regions=[LineRegion((20, 20, 80, 30))],
        )

        crop = _crop_region(page, page.regions[0])

        self.assertEqual(crop.mode, "RGB")
        self.assertEqual(crop.size, (64, 14))
        self.assertEqual(crop.getpixel((5, 5)), source_color)

    def test_recognition_normalizes_line_to_autocontrast_grayscale_rgb(self) -> None:
        page = DocumentPage(
            page_number=1,
            image=Image.new("RGB", (100, 60), (80, 120, 200)),
            page_size_points=(75, 45),
            regions=[LineRegion((10, 20, 80, 35))],
        )

        class InferenceStub:
            def __init__(self) -> None:
                self.image = None

            def predict_image(self, image: Image.Image) -> str:
                self.image = image
                return "normalized"

        inference = InferenceStub()
        recognize_page(page, inference)

        self.assertEqual(inference.image.mode, "RGB")
        self.assertEqual(len(set(inference.image.getdata())), 1)
        self.assertEqual(page.raw_text, "normalized")

    def test_empty_and_repeated_word_outputs_are_flagged_for_review(self) -> None:
        self.assertTrue(any("Empty OCR" in flag for flag in suspicion_flags("  ")))
        self.assertTrue(any("Repeated word" in flag for flag in suspicion_flags("Name Name Name")))

    def test_page_ocr_cannot_overwrite_existing_raw_transcription(self) -> None:
        page = DocumentPage(
            page_number=1,
            image=Image.new("RGB", (240, 120), "white"),
            page_size_points=(180, 90),
            regions=[LineRegion((15, 25, 220, 55), "Original raw text")],
            recognized=True,
            corrected_text="Manually corrected text",
        )

        class InferenceStub:
            def predict_image(self, _image: Image.Image) -> str:
                raise AssertionError("Inference must not run for an already recognized page.")

        with self.assertRaisesRegex(ValueError, "immutable raw OCR"):
            recognize_page(page, InferenceStub())
        self.assertEqual(page.regions[0].raw_text, "Original raw text")
        self.assertEqual(page.corrected_text, "Manually corrected text")


if __name__ == "__main__":
    unittest.main()


class AutocorrectWiringTests(unittest.TestCase):
    """recognize_page must pass B2 proposals through without applying them silently."""

    class FakeRecognizer:
        supports_confidence = True

        def predict_image(self, image):
            return "the plont is here"

        def predict_with_confidence(self, images):
            from src.inference.word_confidence import LineConfidence, WordConfidence
            words = ("the", "plont", "is", "here")
            text = " ".join(words)
            cursor = 0
            entries = []
            for word in words:
                start = text.index(word, cursor)
                entries.append(WordConfidence(word=word, confidence=0.05, mean_confidence=0.05,
                                              char_span=(start, start + len(word)),
                                              alternatives=(), doubtful=True))
                cursor = start + len(word)
            return [LineConfidence(text=text, sequence_score=-1.0, words=tuple(entries), beam_texts=(text,))
                    for _ in images]

    class FakeCorrector:
        def suggest_line(self, line):
            from src.application.review import Suggestion
            return {1: Suggestion(proposed="plant", reason="test", source="dictionary")}

    def page(self):
        from src.application.mvp_pipeline import DocumentPage, LineRegion
        image = Image.new("RGB", (400, 400), "white")
        page = DocumentPage(page_number=1, image=image, page_size_points=(400.0, 400.0))
        page.regions = [LineRegion(bbox=(10, 10, 390, 60))]
        return page

    def test_without_an_autocorrector_no_word_carries_a_suggestion(self):
        from src.application.mvp_pipeline import recognize_page
        page = self.page()
        recognize_page(page, self.FakeRecognizer())
        self.assertTrue(all(word.suggestion is None for word in page.review_words))

    def test_a_suggestion_pre_fills_the_word_but_keeps_the_raw_reading(self):
        from src.application.mvp_pipeline import recognize_page
        page = self.page()
        recognize_page(page, self.FakeRecognizer(), autocorrector=self.FakeCorrector())
        corrected = page.review_words[1]
        self.assertEqual(corrected.raw, "plont")
        self.assertEqual(corrected.final, "plant")
        self.assertTrue(corrected.is_issue)         # the reader still has to accept it
        self.assertEqual(page.raw_text, "the plont is here")  # raw OCR is untouched

    def test_rejecting_a_suggestion_restores_the_raw_reading(self):
        from src.application.mvp_pipeline import recognize_page
        page = self.page()
        recognize_page(page, self.FakeRecognizer(), autocorrector=self.FakeCorrector())
        self.assertEqual(page.review_words[1].reject(), "plont")


class SpellcheckWiringTests(unittest.TestCase):
    """recognize_page must keep the writer's spelling in the transcript and the fix in the clean copy."""

    FakeRecognizer = AutocorrectWiringTests.FakeRecognizer
    page = AutocorrectWiringTests.page

    class FakeSpeller:
        """The page, not the line, is what the speller is asked about."""

        def suggest_page(self, lines):
            from src.application.review import Suggestion
            return {index: {1: Suggestion(proposed="plant", reason="not in the dictionary", source="spelling")}
                    for index, line in enumerate(lines) if line is not None}

    def test_without_a_spellchecker_the_two_texts_are_the_same(self):
        from src.application.mvp_pipeline import recognize_page
        page = self.page()
        recognize_page(page, self.FakeRecognizer())
        self.assertTrue(all(word.spelling is None for word in page.review_words))
        self.assertEqual(page.clean_text, page.corrected_text)

    def test_a_spelling_fix_changes_the_clean_copy_only(self):
        from src.application.mvp_pipeline import recognize_page
        page = self.page()
        recognize_page(page, self.FakeRecognizer(), spellchecker=self.FakeSpeller())
        flagged = page.review_words[1]
        self.assertEqual((flagged.exact, flagged.clean), ("plont", "plant"))
        self.assertEqual(page.raw_text, "the plont is here")
        self.assertEqual(page.corrected_text, "the plont is here")
        self.assertEqual(page.clean_text, "the plant is here")

    def test_the_export_carries_both_transcripts(self):
        import tempfile
        from pathlib import Path

        from src.application.mvp_pipeline import OCRDocument, export_document, recognize_page
        page = self.page()
        recognize_page(page, self.FakeRecognizer(), spellchecker=self.FakeSpeller())
        document = OCRDocument(source_path=Path("sample.png"), pages=[page], is_pdf=False)
        with tempfile.TemporaryDirectory() as temporary_name:
            output_dir = export_document(document, temporary_name)
            self.assertEqual((output_dir / "sample.corrected.txt").read_text(encoding="utf-8"), "the plont is here")
            self.assertEqual((output_dir / "sample.clean.txt").read_text(encoding="utf-8"), "the plant is here")
            review = json.loads((output_dir / "sample.review.json").read_text(encoding="utf-8"))
            change = review["pages"][0]["spelling_changes"][0]
            self.assertEqual((change["exact"], change["clean"], change["applied"]), ("plont", "plant", True))
