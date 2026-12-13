"""Saving the draft: a readable PDF, a Word file, a searchable PDF, review JSON.

Three kinds of file, and they are not variations on one thing:

* **PDF** and **Word** carry *the draft* - the text as the reader left it, typed
  edits and accepted corrections included. These are what the app is for.
* **Searchable PDF** carries *the page* - the original image with the text laid
  over it invisibly, so the scan stays the document and the text only makes it
  findable. It is a secondary option because what you get back is a picture.
* **Review JSON** is the developer record, behind ``--dev``.

Each export asks which transcript to write - the exact one, which keeps the
writer's own spelling, or the clean copy, which applies the corrections the
reader accepted. The two are often identical; the caller should only ask when
they differ (``DraftEditor.views_differ``).

Nothing here touches the recogniser, and nothing here writes over an existing
file without the file dialog having asked first.

**The layout is in device units, and that is the whole trick.** ``QPdfWriter``
paints at 300 dpi, but a ``QTextDocument`` with no paint device sizes its fonts
against a notional 96 dpi screen. Setting the document's page size in the
writer's device pixels while leaving the layout on the screen's scale is what
produced the bug this module was rewritten for: 11.5 pt text drawn about three
times too small, pinned into the top-left corner of a sheet it never filled, and
sixty lines declared to fit on one page because the "page" was four thousand
units tall. ``documentLayout().setPaintDevice(writer)`` puts both on the same
scale; every measurement below is then converted from points into those same
device units through ``_units``. Change one and you must change the other.

Nothing here builds HTML, so there is nothing to escape: text reaches the page
through ``QTextCursor.insertText``, which takes it literally. A draft line of
``a < b & c`` arrives as those nine characters, and ``<b>`` is three characters
of text, not a tag. ``insertHtml`` would need every one of them escaped, which
is a reason not to use it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from PySide6.QtGui import (
    QColor,
    QFont,
    QPageLayout,
    QPageSize,
    QPdfWriter,
    QTextBlockFormat,
    QTextCharFormat,
    QTextCursor,
    QTextDocument,
)
from PySide6.QtCore import QMarginsF, QSizeF, Qt

from src.application.layout import (
    BLANK_LINE_POINTS,
    BODY_COLOUR,
    BODY_POINT_SIZE,
    LINE_HEIGHT_POINTS,
    MARGIN_SIDE_MM,
    MARGIN_TOP_MM,
    PARAGRAPH_SPACE_POINTS,
)

A4 = QPageSize(QPageSize.PageSizeId.A4)
PDF_RESOLUTION = 300  # dots per inch; QPdfWriter lays the document out in these units

POINTS_PER_INCH = 72.0

#: Qt sizes a block's margins and its fixed line height in notional screen
#: pixels and then scales them by (paint device dpi / this), whatever the
#: writer's resolution is - so these measurements convert through 96, while a
#: font's point size converts through the device's own dpi. Getting the two
#: confused is what made the first fix lay the text out at 81 pt leading.
#: ``test_qt_export`` measures the leading out of a real PDF, so if a future Qt
#: changes this the suite says so instead of the pages quietly going wrong.
LAYOUT_DPI = 96.0


def _units(points: float) -> float:
    """Points into the units Qt lays a block out in."""
    return points * LAYOUT_DPI / POINTS_PER_INCH


def _draft_document(pages: Sequence[str], *, title: str = "", device=None) -> QTextDocument:
    """The draft as one flowing document: a paragraph per line, pages kept apart.

    The document is given ``device`` to lay itself out against, so that a font's
    point size means the same thing here as it will on the paper. The block
    measurements do not go through the device - see ``LAYOUT_DPI``.

    A blank draft line is not a paragraph of its own: it becomes space above the
    next one. An empty paragraph would be a full line plus its own space after
    it - a hole in the page - and dropping the line outright would lose the
    writer's own paragraphing, which is often the only structure a page has.
    """
    document = QTextDocument()
    if title:
        document.setMetaInformation(QTextDocument.MetaInformation.DocumentTitle, title)

    if device is not None:
        document.documentLayout().setPaintDevice(device)

    font = QFont()
    font.setPointSizeF(BODY_POINT_SIZE)
    document.setDefaultFont(font)

    body = QTextCharFormat()
    body.setFont(font)
    body.setForeground(QColor(BODY_COLOUR))

    def paragraph(gap_points: float, *, break_page: bool) -> QTextBlockFormat:
        block = QTextBlockFormat()
        block.setAlignment(Qt.AlignmentFlag.AlignLeft)
        block.setLineHeight(
            _units(LINE_HEIGHT_POINTS), QTextBlockFormat.LineHeightTypes.FixedHeight.value
        )
        block.setBottomMargin(_units(PARAGRAPH_SPACE_POINTS))
        # Qt collapses the space below one block into the space above the next
        # and keeps the larger of the two, so a bare 6 pt gap would disappear
        # behind the 9 pt that is already there. The gap is added to that 9 pt
        # rather than competing with it.
        block.setTopMargin(_units(PARAGRAPH_SPACE_POINTS + gap_points) if gap_points else 0.0)
        if break_page:
            # An explicit break, not a form feed: QTextDocument treats "\f" in
            # plain text as an ordinary character and would run the pages together.
            block.setPageBreakPolicy(QTextBlockFormat.PageBreakFlag.PageBreak_AlwaysBefore)
        return block

    cursor = QTextCursor(document)
    started = False
    for index, text in enumerate(pages):
        owed_break = index > 0
        gap = 0.0
        for line in text.split("\n"):
            if not line.strip():
                gap += BLANK_LINE_POINTS
                continue
            if started:
                cursor.insertBlock()
            cursor.setBlockFormat(paragraph(gap, break_page=owed_break))
            cursor.setCharFormat(body)
            cursor.insertText(line)
            started = True
            owed_break = False
            gap = 0.0
        if owed_break:
            # A page with nothing readable on it still gets its own sheet, or the
            # page after it would silently become the page before it.
            if started:
                cursor.insertBlock()
            cursor.setBlockFormat(paragraph(gap, break_page=True))
            cursor.setCharFormat(body)
            started = True
    return document


def write_pdf(path: Path, pages: Sequence[str], *, title: str = "") -> Path:
    """Typeset the draft into a plain A4 PDF, one page break between pages.

    A real PDF of the text, not a picture of the page: it reflows, the text can
    be selected and searched, and it is a fraction of the size of the scan. No
    heading, no rule, no page furniture - the text starts at the top margin,
    because what is being saved is somebody's page, not a report about it.

    The page size has to be handed to the document as well as to the writer.
    QPdfWriter does not tell it, and a document with no page size set lays
    itself out as one endless page, which comes out as a single clipped sheet.
    """
    path = Path(path)
    writer = QPdfWriter(str(path))
    writer.setPageSize(A4)
    writer.setPageMargins(
        QMarginsF(MARGIN_SIDE_MM, MARGIN_TOP_MM, MARGIN_SIDE_MM, MARGIN_TOP_MM),
        QPageLayout.Unit.Millimeter,
    )
    writer.setResolution(PDF_RESOLUTION)
    if title:
        writer.setTitle(title)

    document = _draft_document(pages, title=title, device=writer)
    document.setPageSize(QSizeF(writer.pageLayout().paintRectPixels(writer.resolution()).size()))
    document.print_(writer)
    # QPdfWriter finishes the file when it is destroyed, so the caller must not
    # be handed back a path to a half-written PDF.
    del writer
    return path


def write_docx(path: Path, pages: Sequence[str]) -> Path:
    """The draft as a Word file, through the pipeline's own minimal writer.

    ``_write_docx`` is reused rather than reimplemented: it already produces a
    valid package with one paragraph per line and a page break between pages,
    and two writers for one format would drift apart. Both read their margins
    and their type sizes from ``src/application/layout.py``, so the Word file
    and the PDF come out the same shape.
    """
    from src.application.mvp_pipeline import _write_docx

    path = Path(path)
    _write_docx(path, list(pages))
    return path


def write_searchable_pdf(path: Path, document, *, line_texts=None) -> Path:
    """The original page image with an invisible text layer over each line."""
    from src.application.mvp_pipeline import _write_searchable_pdf

    path = Path(path)
    _write_searchable_pdf(path, document, line_texts=line_texts)
    return path
