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
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from PySide6.QtGui import (
    QFont,
    QPageLayout,
    QPageSize,
    QPdfWriter,
    QTextBlockFormat,
    QTextCursor,
    QTextDocument,
)
from PySide6.QtCore import QMarginsF, QSizeF

A4 = QPageSize(QPageSize.PageSizeId.A4)
MARGIN_MM = 18.0
BODY_POINT_SIZE = 11.5
PDF_RESOLUTION = 300  # dots per inch; QPdfWriter lays the document out in these units


def _draft_document(pages: Sequence[str], *, title: str = "") -> QTextDocument:
    """One QTextDocument holding the draft, with a hard page break between pages."""
    document = QTextDocument()
    if title:
        document.setMetaInformation(QTextDocument.MetaInformation.DocumentTitle, title)
    font = QFont()
    font.setPointSizeF(BODY_POINT_SIZE)
    document.setDefaultFont(font)

    cursor = QTextCursor(document)
    for index, text in enumerate(pages):
        if index:
            # An explicit break, not a form feed: QTextDocument treats "\f" in
            # plain text as an ordinary character and would run the pages together.
            cursor.insertBlock()
            fmt = QTextBlockFormat()
            fmt.setPageBreakPolicy(QTextBlockFormat.PageBreakFlag.PageBreak_AlwaysBefore)
            cursor.setBlockFormat(fmt)
            cursor.insertText(text)
        else:
            cursor.insertText(text)
    return document


def write_pdf(path: Path, pages: Sequence[str], *, title: str = "") -> Path:
    """Typeset the draft into a plain A4 PDF, one page break between pages.

    A real PDF of the text, not a picture of the page: it reflows, the text can
    be selected and searched, and it is a fraction of the size of the scan.

    The page size has to be handed to the document as well as to the writer.
    QPdfWriter does not tell it, and a document with no page size set lays
    itself out as one endless page, which comes out as a single clipped sheet.
    """
    path = Path(path)
    writer = QPdfWriter(str(path))
    writer.setPageSize(A4)
    writer.setPageMargins(
        QMarginsF(MARGIN_MM, MARGIN_MM, MARGIN_MM, MARGIN_MM), QPageLayout.Unit.Millimeter
    )
    writer.setResolution(PDF_RESOLUTION)
    if title:
        writer.setTitle(title)

    document = _draft_document(pages, title=title)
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
    and two writers for one format would drift apart.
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
