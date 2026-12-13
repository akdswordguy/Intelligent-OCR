"""Document loading, review metadata, and export helpers for the local OCR MVP."""

from __future__ import annotations

import difflib
import io
import json
import re
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from collections.abc import Iterable
from typing import Callable, Any, Literal, Protocol, Sequence
import xml.etree.ElementTree as ET

import pymupdf
from PIL import Image, ImageFilter, ImageOps
from src.config import TRAINING_PREPROCESSING
from src.data.preprocessing import prepare_line_image
from src.application.review import CLEAN, ReviewWord, build_line_words, rendered_text, spelling_changes
from src.inference.word_confidence import LineConfidence
from src.inference.line_detection import LineDetection, detect_text_lines, needs_straightening, pad_to_line_aspect, trim_box_to_ink
from src.inference.page_geometry import Rectification, rectify_page


SUPPORTED_INPUTS = {".jpg", ".jpeg", ".png", ".pdf"}
PDF_RENDER_DPI = 150
UNCERTAINTY_PATTERN = re.compile(r"\[\[\?(.*?)\?\]\]", re.DOTALL)
REPEATED_SYMBOL_PATTERN = re.compile(r"([^\w\s])\1{3,}", re.UNICODE)
REPEATED_WORD_PATTERN = re.compile(r"\b([\w']+)(?:\s+\1){2,}\b", re.IGNORECASE | re.UNICODE)
RetryPreprocessing = Literal["sharpened_grayscale", "threshold_170"]


class ImageRecognizer(Protocol):
    """Small interface shared by TrOCR and lightweight test doubles."""

    def predict_image(self, image: Image.Image) -> str: ...


class PresetRecognizer:
    """Apply one named decoder preset to every call of an inference backend.

    ``backend.predict_image(image, **options)`` must accept the keyword options
    from ``src.config.DECODERS`` (as ``TrOCRInference`` does).
    """

    def __init__(self, backend: Any, options: dict[str, object]) -> None:
        self.backend = backend
        self.options = dict(options)

    def predict_image(self, image: Image.Image) -> str:
        return self.backend.predict_image(image, **self.options)

    @property
    def supports_confidence(self) -> bool:
        return hasattr(self.backend, "predict_with_confidence")

    def predict_with_confidence(self, images: list[Image.Image]) -> list[LineConfidence]:
        """Per-word confidence and beam alternatives (spec B1) with the same preset."""
        return self.backend.predict_with_confidence(images, **self.options)


@dataclass
class LineRegion:
    """A text-line rectangle and its immutable OCR result."""

    bbox: tuple[int, int, int, int]
    raw_text: str = ""
    retries: list[RetryResult] = field(default_factory=list)
    paragraph_before: bool = False
    confidence: LineConfidence | None = None  # B1 word confidences for raw_text, if available


@dataclass
class RetryResult:
    """An explicitly labeled alternative OCR result that never replaces the original."""

    preprocessing: RetryPreprocessing
    text: str
    suspicion_flags: list[str]


@dataclass
class DocumentPage:
    """A page image with OCR coordinates and its original PDF page dimensions."""

    page_number: int
    image: Image.Image
    page_size_points: tuple[float, float]
    regions: list[LineRegion] = field(default_factory=list)
    recognized: bool = False
    corrected_text: str = ""  # the exact transcript: raw OCR plus the user's own decisions
    clean_text: str = ""  # the same text with the accepted spelling corrections
    review_words: list[ReviewWord] = field(default_factory=list)  # B3 word-level decisions

    @property
    def raw_text(self) -> str:
        return "\n".join(
            ("\n" if region.paragraph_before else "") + region.raw_text
            for region in self.regions
        )

    @property
    def editor_lines(self) -> list[tuple[str, bool]]:
        """(raw text, paragraph_before) per line region: what the review editor is built from."""
        return [(region.raw_text, region.paragraph_before) for region in self.regions]


@dataclass
class OCRDocument:
    """An input document and its rasterized pages."""

    source_path: Path
    pages: list[DocumentPage]
    is_pdf: bool
    ocr_instructions: str = ""


def preprocess_page(image: Image.Image) -> Image.Image:
    """Normalize contrast for recognition without changing the export background.

    Same function as training (``TRAINING_PREPROCESSING``), so line crops match what the model saw.
    """
    return prepare_line_image(image, TRAINING_PREPROCESSING)


def preprocess_retry_line(image: Image.Image, method: RetryPreprocessing) -> Image.Image:
    """Apply a named, deterministic alternate preprocessing to a single line crop."""
    grayscale = ImageOps.grayscale(image)
    if method == "sharpened_grayscale":
        enhanced = ImageOps.autocontrast(grayscale)
        return enhanced.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3)).convert("RGB")
    if method == "threshold_170":
        contrasted = ImageOps.autocontrast(grayscale)
        thresholded = contrasted.point(lambda value: 255 if value >= 170 else 0)
        return thresholded.convert("RGB")
    raise ValueError(f"Unsupported retry preprocessing method: {method}")


def _crop_region(page: DocumentPage, region: LineRegion) -> Image.Image:
    """Crop RGB page pixels with modest scale-aware padding, matching IAM crop preparation.

    Short crops are padded with white to at least a 4:1 aspect ratio.
    """
    x0, y0, x1, y1 = region.bbox
    if x1 <= x0 or y1 <= y0:
        raise ValueError("A line box has invalid coordinates. Correct the box before OCR.")
    width, height = x1 - x0, y1 - y0
    pad_x = max(2, round(width * 0.01))
    pad_y = max(2, round(height * 0.05))
    crop_box = (
        max(0, x0 - pad_x),
        max(0, y0 - pad_y),
        min(page.image.width, x1 + pad_x),
        min(page.image.height, y1 + pad_y),
    )
    return pad_to_line_aspect(page.image.convert("RGB").crop(crop_box))


def suspicion_flags(text: str) -> list[str]:
    """Flag obvious OCR artifacts for review without changing the transcription."""
    flags: list[str] = []
    if not text.strip():
        return ["Empty OCR output; verify the crop and recognize this line again."]
    visible = [character for character in text if not character.isspace()]
    if len(visible) >= 5 and sum(character.isalpha() for character in visible) / len(visible) < 0.2:
        flags.append("Mostly nonalphabetic output; verify this line against the image.")
    if REPEATED_SYMBOL_PATTERN.search(text):
        flags.append("Repeated punctuation or symbol run; verify this line against the image.")
    if REPEATED_WORD_PATTERN.search(text):
        flags.append("Repeated word sequence; verify this line against the image.")
    return flags


def is_page_sized_region(page: DocumentPage, region: LineRegion) -> bool:
    """Identify boxes too large to plausibly be a single handwritten text line."""
    x0, y0, x1, y1 = region.bbox
    width = max(0, min(page.image.width, x1) - max(0, x0))
    height = max(0, min(page.image.height, y1) - max(0, y0))
    page_area = page.image.width * page.image.height
    region_area = width * height
    return (
        height >= page.image.height * 0.35
        or region_area >= page_area * 0.55
    )


def trim_region_box(page: DocumentPage, bbox: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """A hand-drawn box shrunk to the writing inside it plus the standard margin.

    Detector boxes are already cut to the ink; this is for boxes the user draws,
    which are looser than any crop the recogniser was trained on.
    """
    return trim_box_to_ink(page.image, bbox)


def detect_page_lines(page: DocumentPage) -> LineDetection:
    """Return estimated line regions without changing page state."""
    return detect_text_lines(page.image)


def straighten_page(page: DocumentPage) -> Rectification:
    """Replace a photo page with its deskewed, dewarped version before any boxes exist.

    Line boxes are axis-aligned rectangles, which only fit the writing once the
    page is straight. Refused after boxes are drawn or OCR has run, so stored
    coordinates and raw OCR always refer to the image that is shown and exported.
    """
    if page.recognized or page.regions:
        raise ValueError("Straighten the photo before drawing line boxes or running OCR. Clear the page boxes first.")
    old_width, old_height = page.image.size
    straightened, rectification = rectify_page(page.image)
    page.image = straightened
    # Keep the exported page's points-per-pixel unchanged when rotation enlarges the canvas.
    page.page_size_points = (
        page.page_size_points[0] * straightened.width / old_width,
        page.page_size_points[1] * straightened.height / old_height,
    )
    return rectification


def apply_detected_lines(page: DocumentPage, detection: LineDetection) -> None:
    """Install detector boxes in reading order without changing OCR data."""
    if page.recognized:
        raise ValueError("This page already has immutable raw OCR. Clear the page before changing line boxes.")
    page.regions = [
        LineRegion(box, paragraph_before=index in detection.paragraph_breaks)
        for index, box in enumerate(detection.boxes)
    ]


def load_document(source_path: str | Path, dpi: int = PDF_RENDER_DPI) -> OCRDocument:
    """Load one JPG/PNG or rasterize every page of a PDF for review and OCR."""
    if dpi <= 0:
        raise ValueError("PDF render resolution must be greater than zero.")
    source = Path(source_path).expanduser().resolve()
    suffix = source.suffix.lower()
    if suffix not in SUPPORTED_INPUTS:
        raise ValueError(f"Unsupported input type: {suffix or '(no extension)'}. Choose JPG, PNG, or PDF.")
    if not source.is_file():
        raise FileNotFoundError(f"Input document does not exist: {source}")

    pages: list[DocumentPage] = []
    if suffix == ".pdf":
        scale = dpi / 72.0
        with pymupdf.open(source) as pdf:
            if pdf.is_encrypted:
                raise ValueError("Password-protected PDFs are not supported in this MVP.")
            if not pdf.page_count:
                raise ValueError("The selected PDF contains no pages.")
            for index, pdf_page in enumerate(pdf):
                pixmap = pdf_page.get_pixmap(
                    matrix=pymupdf.Matrix(scale, scale),
                    colorspace=pymupdf.csRGB,
                    alpha=False,
                )
                image = Image.frombytes(
                    "RGB",
                    (pixmap.width, pixmap.height),
                    pixmap.samples,
                    "raw",
                    "RGB",
                    pixmap.stride,
                    1,
                )
                pages.append(
                    DocumentPage(
                        page_number=index + 1,
                        image=image,
                        page_size_points=(pdf_page.rect.width, pdf_page.rect.height),
                    )
                )
    else:
        with Image.open(source) as opened_image:
            image = opened_image.convert("RGB")
        pages.append(
            DocumentPage(
                page_number=1,
                image=image,
                page_size_points=(image.width * 0.75, image.height * 0.75),
            )
        )

    return OCRDocument(source_path=source, pages=pages, is_pdf=suffix == ".pdf")


def recognize_page(
    page: DocumentPage,
    inference: ImageRecognizer,
    user_dictionary: Iterable[str] = (),
    autocorrector: Any | None = None,
    spellchecker: Any | None = None,
    grammarchecker: Any | None = None,
    progress: Callable[[int, int], None] | None = None,
    chunk_size: int = 4,
) -> str:
    """Recognize only user-selected line crops; never guess page segmentation.

    ``autocorrector`` is an optional B2 ``Autocorrector``; with one, each line
    also gets word-level correction proposals (never applied silently: each
    becomes a pending review word the user accepts or rejects).

    ``spellchecker`` is an optional ``SpellChecker`` (writer spelling). It runs
    over every word, whatever the OCR confidence, and its proposals are tracked
    changes: the page's exact transcript keeps the writer's spelling and only
    ``clean_text`` shows the corrections.

    ``grammarchecker`` is an optional ``GrammarChecker`` (confusion sets). It
    is the same kind of tracked change as spelling, scored with the
    neighbouring lines as context, and it never judges a word the OCR itself
    doubts (``GRAMMAR_SKIP_DOUBTFUL``).

    ``progress(done, total)`` is called after each chunk of ``chunk_size``
    lines. A page is minutes of work on CPU, so the caller needs something
    truthful to show; recognition still happens in batches, the chunk is just
    where the count is reported from.

    With a recognizer that has ``predict_with_confidence`` (``PresetRecognizer``
    over ``TrOCRInference``), each line also gets B1 word confidences and the
    page gets review words for the editor; the raw text is the best beam.
    """
    if not page.regions:
        raise ValueError("Select at least one text-line region on this page before running OCR.")
    if page.recognized:
        raise ValueError("This page already has immutable raw OCR. Use a selected-line retry instead.")
    if any(is_page_sized_region(page, region) for region in page.regions):
        raise ValueError("A line box covers too much of the page to be one text line. Split it into individual lines.")

    # Match the selected validation baseline before recognition.
    crops = [preprocess_page(_crop_region(page, region)) for region in page.regions]
    total = len(crops)
    step = max(int(chunk_size), 1)

    def report(done: int) -> None:
        if progress is not None:
            progress(done, total)

    report(0)
    lines: list[LineConfidence | None] = []
    predictions: list[str] = []
    if getattr(inference, "supports_confidence", False):
        for start in range(0, total, step):
            chunk = list(inference.predict_with_confidence(crops[start : start + step]))
            lines.extend(chunk)
            predictions.extend(line.text for line in chunk)
            report(len(predictions))
    else:
        for index, crop in enumerate(crops, start=1):
            lines.append(None)
            predictions.append(inference.predict_image(crop))
            report(index)

    dictionary = list(user_dictionary)
    # The speller reads the page as running text, not as unrelated lines.
    page_spellings = spellchecker.suggest_page(lines) if spellchecker is not None else {}
    # Grammar reads the page the same way, for the same reason: agreement is
    # routinely split across a line break.
    page_grammar = grammarchecker.suggest_page(lines) if grammarchecker is not None else {}
    page.review_words = []
    for index, (region, prediction, line) in enumerate(zip(page.regions, predictions, lines)):
        region.raw_text = prediction
        region.confidence = line
        # B2 proposes, the reader decides: a suggestion only pre-fills the word
        # and is shown as a pending issue in the editor.
        suggestions = autocorrector.suggest_line(line) if (autocorrector is not None and line is not None) else None
        spellings = page_spellings.get(index)
        grammars = page_grammar.get(index)
        page.review_words.extend(
            build_line_words(index, line, dictionary, suggestions, spellings, grammars)
        )
    page.recognized = True
    page.corrected_text = page.raw_text
    page.clean_text = rendered_text(page.editor_lines, page.review_words, CLEAN)
    return page.raw_text


def retry_region(
    page: DocumentPage,
    region_index: int,
    inference: ImageRecognizer,
    method: RetryPreprocessing,
) -> RetryResult:
    """Retry one recognized line and append a separate result without changing raw/corrected text."""
    if not page.recognized:
        raise ValueError("Run the original OCR for this page before retrying a line.")
    if not 0 <= region_index < len(page.regions):
        raise IndexError(f"Line index {region_index} is outside the page's selected line regions.")
    region = page.regions[region_index]
    if is_page_sized_region(page, region):
        raise ValueError("This region is too large to be a text line. Split it into individual lines first.")

    line_image = preprocess_retry_line(_crop_region(page, region), method)
    result = RetryResult(
        preprocessing=method,
        text=inference.predict_image(line_image),
        suspicion_flags=[],
    )
    result.suspicion_flags = suspicion_flags(result.text)
    region.retries.append(result)
    return result


def _page_text(document: OCRDocument, corrected: bool) -> list[str]:
    return [
        page.corrected_text if corrected else page.raw_text
        for page in document.pages
    ]


def _clean_page_text(document: OCRDocument) -> list[str]:
    """The clean copy of each page, falling back to the exact transcript when nothing was corrected."""
    return [page.clean_text or page.corrected_text for page in document.pages]


def _proposed_changes(raw_text: str, corrected_text: str) -> list[dict[str, object]]:
    raw_lines = raw_text.splitlines()
    corrected_lines = corrected_text.splitlines()
    changes: list[dict[str, object]] = []
    matcher = difflib.SequenceMatcher(a=raw_lines, b=corrected_lines, autojunk=False)
    for operation, raw_start, raw_end, corrected_start, corrected_end in matcher.get_opcodes():
        if operation == "equal":
            continue
        changes.append(
            {
                "operation": operation,
                "raw_lines": raw_lines[raw_start:raw_end],
                "corrected_lines": corrected_lines[corrected_start:corrected_end],
                "resolution": "manually_entered",
            }
        )
    return changes


def _write_docx(path: Path, pages: list[str]) -> None:
    """The draft as a Word package: one paragraph per line, laid out like the PDF.

    The measurements come from ``src/application/layout.py``, the same ones the
    PDF writer uses, so the two exports of one draft are the same shape. Without
    the section and paragraph properties below the file carries no formatting at
    all and Word supplies its own - a different typeface, a different size and
    one-inch margins - which is why a draft used to look like two unrelated
    documents depending on which button saved it.

    Word measures a page in twips (a twentieth of a point) and a typeface in
    half-points, so every number here is scaled on its way out.
    """
    from src.application.layout import (
        BLANK_LINE_POINTS,
        BODY_COLOUR,
        BODY_POINT_SIZE,
        LINE_HEIGHT_POINTS,
        MARGIN_SIDE_MM,
        MARGIN_TOP_MM,
        PAGE_HEIGHT_POINTS,
        PAGE_WIDTH_POINTS,
        PARAGRAPH_SPACE_POINTS,
        mm_to_twips,
    )

    def twips(points: float) -> str:
        return str(round(points * 20))

    word_namespace = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    content_types_namespace = "http://schemas.openxmlformats.org/package/2006/content-types"
    package_relationship_namespace = "http://schemas.openxmlformats.org/package/2006/relationships"
    xml_namespace = "http://www.w3.org/XML/1998/namespace"
    ET.register_namespace("w", word_namespace)
    ET.register_namespace("", content_types_namespace)

    def tag(name: str) -> str:
        return f"{{{word_namespace}}}{name}"

    def add_paragraph(parent, line: str, *, space_after: float, page_break: bool):
        """One draft line as one Word paragraph, carrying its own formatting.

        ``line`` may be empty, which is how a page break gets a paragraph to
        live on; the run is only added when there is something to say.
        """
        paragraph = ET.SubElement(parent, tag("p"))
        properties = ET.SubElement(paragraph, tag("pPr"))
        # "exact" rather than "auto": the PDF sets a fixed 17 pt line, and a
        # multiple of Word's own idea of single spacing would not match it.
        # 17 pt is comfortably more than 11.5 pt type needs, so nothing clips.
        ET.SubElement(
            properties,
            tag("spacing"),
            {
                tag("line"): twips(LINE_HEIGHT_POINTS),
                tag("lineRule"): "exact",
                tag("after"): twips(space_after),
            },
        )
        ET.SubElement(properties, tag("jc"), {tag("val"): "left"})
        run_properties = ET.SubElement(properties, tag("rPr"))
        ET.SubElement(run_properties, tag("sz"), {tag("val"): str(round(BODY_POINT_SIZE * 2))})
        ET.SubElement(run_properties, tag("color"), {tag("val"): BODY_COLOUR.lstrip("#").upper()})
        if page_break or line:
            run = ET.SubElement(paragraph, tag("r"))
            properties_of_run = ET.SubElement(run, tag("rPr"))
            ET.SubElement(properties_of_run, tag("sz"), {tag("val"): str(round(BODY_POINT_SIZE * 2))})
            ET.SubElement(
                properties_of_run, tag("color"), {tag("val"): BODY_COLOUR.lstrip("#").upper()}
            )
            if page_break:
                ET.SubElement(run, tag("br"), {tag("type"): "page"})
            if line:
                text_element = ET.SubElement(run, tag("t"), {f"{{{xml_namespace}}}space": "preserve"})
                text_element.text = line
        return paragraph

    document = ET.Element(tag("document"))
    body = ET.SubElement(document, tag("body"))
    for page_index, text in enumerate(pages):
        owed_break = page_index > 0
        gap = 0.0
        previous = None
        for line in text.split("\n"):
            if not line.strip():
                # Never dropped: a blank line widens the space below the line
                # above it, the same gap the PDF opens.
                gap += BLANK_LINE_POINTS
                if previous is not None:
                    previous.find(tag("pPr")).find(tag("spacing")).set(
                        tag("after"), twips(PARAGRAPH_SPACE_POINTS + gap)
                    )
                continue
            previous = add_paragraph(
                body,
                line,
                space_after=PARAGRAPH_SPACE_POINTS,
                page_break=owed_break,
            )
            owed_break = False
            gap = 0.0
        if owed_break:
            add_paragraph(body, "", space_after=PARAGRAPH_SPACE_POINTS, page_break=True)

    section = ET.SubElement(body, tag("sectPr"))
    ET.SubElement(
        section,
        tag("pgSz"),
        {tag("w"): twips(PAGE_WIDTH_POINTS), tag("h"): twips(PAGE_HEIGHT_POINTS)},
    )
    ET.SubElement(
        section,
        tag("pgMar"),
        {
            tag("top"): str(mm_to_twips(MARGIN_TOP_MM)),
            tag("bottom"): str(mm_to_twips(MARGIN_TOP_MM)),
            tag("left"): str(mm_to_twips(MARGIN_SIDE_MM)),
            tag("right"): str(mm_to_twips(MARGIN_SIDE_MM)),
            tag("header"): "0",
            tag("footer"): "0",
            tag("gutter"): "0",
        },
    )

    content_types = ET.Element(f"{{{content_types_namespace}}}Types")
    ET.SubElement(
        content_types,
        f"{{{content_types_namespace}}}Default",
        {"Extension": "rels", "ContentType": "application/vnd.openxmlformats-package.relationships+xml"},
    )
    ET.SubElement(
        content_types,
        f"{{{content_types_namespace}}}Default",
        {"Extension": "xml", "ContentType": "application/xml"},
    )
    ET.SubElement(
        content_types,
        f"{{{content_types_namespace}}}Override",
        {
            "PartName": "/word/document.xml",
            "ContentType": "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml",
        },
    )

    package_relationships = ET.Element(f"{{{package_relationship_namespace}}}Relationships")
    ET.SubElement(
        package_relationships,
        f"{{{package_relationship_namespace}}}Relationship",
        {
            "Id": "rId1",
            "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument",
            "Target": "word/document.xml",
        },
    )

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", ET.tostring(content_types, encoding="utf-8", xml_declaration=True))
        archive.writestr("_rels/.rels", ET.tostring(package_relationships, encoding="utf-8", xml_declaration=True))
        archive.writestr("word/document.xml", ET.tostring(document, encoding="utf-8", xml_declaration=True))


def _add_searchable_text(
    pdf_page: pymupdf.Page, page: DocumentPage, texts: Sequence[str] | None = None
) -> None:
    """Lay one invisible string over each line box.

    ``texts`` overrides the raw OCR line by line, so a searchable PDF can carry
    the text the reader approved rather than the first reading. It must be in
    region order; a short list falls back to the raw text for the rest.
    """
    scale_x = pdf_page.rect.width / page.image.width
    scale_y = pdf_page.rect.height / page.image.height
    for index, region in enumerate(page.regions):
        text = region.raw_text
        if texts is not None and index < len(texts):
            text = texts[index]
        if not text:
            continue
        x0, y0, x1, y1 = region.bbox
        font_size = max(1.0, min(12.0, (y1 - y0) * scale_y * 0.7))
        font_width = pymupdf.get_text_length(text, fontname="helv", fontsize=1)
        if font_width > 0:
            font_size = min(font_size, max(1.0, ((x1 - x0) * scale_x) / font_width))
        baseline = max(font_size, y1 * scale_y - 1)
        pdf_page.insert_text(
            pymupdf.Point(x0 * scale_x, baseline),
            text,
            fontsize=font_size,
            fontname="helv",
            render_mode=3,
            overlay=True,
        )


def _write_searchable_pdf(
    path: Path, document: OCRDocument, line_texts: Sequence[Sequence[str]] | None = None
) -> None:
    output_pdf = pymupdf.open()
    source_pdf: pymupdf.Document | None = None
    try:
        if document.is_pdf:
            source_pdf = pymupdf.open(document.source_path)
            output_pdf.insert_pdf(source_pdf)
        else:
            for page in document.pages:
                width, height = page.page_size_points
                pdf_page = output_pdf.new_page(width=width, height=height)
                image_buffer = io.BytesIO()
                page.image.save(image_buffer, format="PNG")
                pdf_page.insert_image(pdf_page.rect, stream=image_buffer.getvalue())

        for index, page in enumerate(document.pages):
            texts = line_texts[index] if line_texts is not None and index < len(line_texts) else None
            _add_searchable_text(output_pdf[index], page, texts)
        output_pdf.set_metadata(
            {
                "title": f"{document.source_path.stem} - searchable OCR",
                "subject": "Invisible searchable layer contains raw OCR text; see corrected text export for manual edits.",
            }
        )
        output_pdf.save(path, garbage=4, deflate=True)
    finally:
        output_pdf.close()
        if source_pdf is not None:
            source_pdf.close()


def export_document(document: OCRDocument, output_parent: str | Path) -> Path:
    """Atomically export raw/corrected text, DOCX, searchable PDF, and review JSON."""
    pending_pages = [
        page.page_number for page in document.pages
        if not page.recognized or not page.regions
    ]
    if pending_pages:
        page_list = ", ".join(str(number) for number in pending_pages)
        raise ValueError(f"Run OCR on every page with selected line regions before exporting. Pending pages: {page_list}.")

    parent = Path(output_parent).expanduser().resolve()
    if not parent.is_dir():
        raise NotADirectoryError(f"Choose an existing output folder: {parent}")
    final_dir = parent / f"{document.source_path.stem}_ocr"
    if final_dir.exists():
        raise FileExistsError(f"Output folder already exists; choose a different folder to avoid overwriting: {final_dir}")

    raw_pages = _page_text(document, corrected=False)
    corrected_pages = _page_text(document, corrected=True)
    clean_pages = _clean_page_text(document)
    review = {
        "source": document.source_path.name,
        "correction_policy": "No automatic corrections are applied to the transcript. Raw OCR is preserved; the corrected (exact) text contains only user edits and review decisions. Suspected writer misspellings are tracked changes: they appear in the clean copy alone, and only where the user did not reject them.",
        "outputs": {
            "raw.txt": "raw OCR, unchanged",
            "corrected.txt": "exact transcript: raw OCR plus the user's own decisions, the writer's spelling kept",
            "clean.txt": "clean copy: the exact transcript with the accepted spelling corrections applied",
        },
        "ocr_instructions": document.ocr_instructions,
        "ocr_instructions_note": "Stored as user preferences only; not passed to TrOCR and does not alter preprocessing or recognition.",
        "uncertainty_notation": "[[?text?]]",
        "pages": [
            {
                "page_number": page.page_number,
                "raw_text": raw_text,
                "corrected_text": corrected_text,
                "clean_text": clean_text,
                "spelling_changes": spelling_changes(page.review_words),
                "proposed_changes": _proposed_changes(raw_text, corrected_text),
                "uncertain_spans": UNCERTAINTY_PATTERN.findall(corrected_text),
                "word_review": [word.to_record() for word in page.review_words],
                "line_regions": [
                    {
                        "bbox": list(region.bbox),
                        "paragraph_before": region.paragraph_before,
                        "raw_text": region.raw_text,
                        "raw_suspicion_flags": suspicion_flags(region.raw_text),
                        "beam_texts": list(region.confidence.beam_texts) if region.confidence else [],
                        "retry_results": [
                            {
                                "preprocessing": retry.preprocessing,
                                "text": retry.text,
                                "suspicion_flags": retry.suspicion_flags,
                            }
                            for retry in region.retries
                        ],
                    }
                    for region in page.regions
                ],
            }
            for page, raw_text, corrected_text, clean_text in zip(document.pages, raw_pages, corrected_pages, clean_pages)
        ],
    }

    with tempfile.TemporaryDirectory(prefix=f".{document.source_path.stem}_ocr-", dir=parent) as staging_name:
        staging_dir = Path(staging_name)
        (staging_dir / f"{document.source_path.stem}.raw.txt").write_text(
            "\n\n".join(raw_pages), encoding="utf-8"
        )
        (staging_dir / f"{document.source_path.stem}.corrected.txt").write_text(
            "\n\n".join(corrected_pages), encoding="utf-8"
        )
        # Two readable transcripts: the exact one and the clean copy. They are
        # identical unless the user accepted a spelling correction.
        (staging_dir / f"{document.source_path.stem}.clean.txt").write_text(
            "\n\n".join(clean_pages), encoding="utf-8"
        )
        _write_docx(staging_dir / f"{document.source_path.stem}.docx", corrected_pages)
        _write_docx(staging_dir / f"{document.source_path.stem}.clean.docx", clean_pages)
        _write_searchable_pdf(staging_dir / f"{document.source_path.stem}.searchable.pdf", document)
        (staging_dir / f"{document.source_path.stem}.review.json").write_text(
            json.dumps(review, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        Path(staging_name).rename(final_dir)
    return final_dir


# --------------------------------------------------------------------------
# Editing a page after it has been read (FINAL_APP_SPEC / the two-pane review)
#
# A box is where a line's text came from, so changing one invalidates exactly
# that line and nothing else. These three functions are the only sanctioned way
# to do it, because ``review_words`` carry their line index and every insert or
# delete shifts the indices after it - getting that wrong silently attaches one
# line's decisions to another line's text.
# --------------------------------------------------------------------------


def _reading_order_position(page: DocumentPage, bbox: tuple[int, int, int, int]) -> int:
    """Where a new box belongs among the existing ones, top to bottom.

    Ties on the vertical midpoint are broken by the left edge, so two boxes on
    the same line of a page read left to right.
    """
    left, top, _right, bottom = bbox
    middle = (top + bottom) / 2
    for position, region in enumerate(page.regions):
        other_left, other_top, _, other_bottom = region.bbox
        other_middle = (other_top + other_bottom) / 2
        if (middle, left) < (other_middle, other_left):
            return position
    return len(page.regions)


def _shift_line_indices(page: DocumentPage, pivot: int, delta: int) -> None:
    """Move every review word at or after ``pivot`` by ``delta`` lines."""
    for word in page.review_words:
        if word.line >= pivot:
            word.line += delta


def insert_region(page: DocumentPage, bbox: tuple[int, int, int, int]) -> int:
    """Add an empty line region in reading order and return its index.

    The line starts with no text and no review words: it is pending until it is
    read, which is what keeps an empty row from looking like a failed read.
    """
    bbox = trim_region_box(page, bbox)
    position = _reading_order_position(page, bbox)
    _shift_line_indices(page, position, 1)
    page.regions.insert(position, LineRegion(bbox=bbox))
    return position


def delete_region(page: DocumentPage, index: int) -> None:
    """Remove a line region, its text and its review words."""
    if not 0 <= index < len(page.regions):
        raise IndexError(f"No line region at {index}.")
    page.regions.pop(index)
    page.review_words = [word for word in page.review_words if word.line != index]
    _shift_line_indices(page, index + 1, -1)


def reread_region(
    page: DocumentPage,
    index: int,
    inference: ImageRecognizer,
    user_dictionary: Iterable[str] = (),
    autocorrector: Any | None = None,
    spellchecker: Any | None = None,
    grammarchecker: Any | None = None,
) -> str:
    """Read one line again after its box moved, leaving every other line alone.

    This is the fix for a box that was cropped too tightly: widening it and
    reading that line costs one line of work, where ``recognize_page`` would
    refuse (the page is already recognized) and re-reading the whole page would
    throw away the reader's own edits everywhere else.

    The three correction passes see only this line, so they lose the
    neighbouring-line context they get on a full page. That is a real and
    accepted loss: a page is read once with context, and a re-read is a repair.
    """
    if not 0 <= index < len(page.regions):
        raise IndexError(f"No line region at {index}.")
    region = page.regions[index]
    crop = preprocess_page(_crop_region(page, region))

    if getattr(inference, "supports_confidence", False):
        line = list(inference.predict_with_confidence([crop]))[0]
        text = line.text
    else:
        line = None
        text = inference.predict_image(crop)

    region.raw_text = text
    region.confidence = line
    region.retries = []

    suggestions = autocorrector.suggest_line(line) if (autocorrector is not None and line is not None) else None
    spellings = (spellchecker.suggest_page([line]) or {}).get(0) if spellchecker is not None else None
    grammars = (grammarchecker.suggest_page([line]) or {}).get(0) if grammarchecker is not None else None

    page.review_words = [word for word in page.review_words if word.line != index]
    fresh = build_line_words(index, line, list(user_dictionary), suggestions, spellings, grammars)
    page.review_words.extend(fresh)
    page.review_words.sort(key=lambda word: (word.line, word.char_span[0]))

    page.corrected_text = page.raw_text
    page.clean_text = rendered_text(page.editor_lines, page.review_words, CLEAN)
    return text
