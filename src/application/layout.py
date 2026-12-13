"""Page geometry and typography for the exported draft.

One set of numbers, used by both writers: the PDF (Qt, ``src/app_qt/export.py``)
and the Word file (raw OOXML, ``mvp_pipeline._write_docx``). They lived apart
and drifted apart - the PDF had 18 mm margins and the Word file had whatever
Word defaults to - so they are here instead, with no Qt and no OOXML in sight,
and each writer converts them into its own units.

Why these numbers: the exported draft is a page of plain prose with no heading
and no furniture, so it lives or dies on the measure. 2.5 cm side margins on A4
leave a 16 cm column, which at 11.5 pt is a little over 70 characters a line -
inside the 60-80 that is comfortable to read. The 17 pt leading (about 1.45) is
looser than a book's because the text is a transcript people proof-read against
the original, and they need to be able to find their place again.
"""

from __future__ import annotations

# A4 portrait, in points (1 pt = 1/72 inch). 210 x 297 mm.
PAGE_WIDTH_POINTS = 595.28
PAGE_HEIGHT_POINTS = 841.89

MARGIN_SIDE_MM = 25.0
MARGIN_TOP_MM = 22.0

BODY_POINT_SIZE = 11.5
LINE_HEIGHT_POINTS = 17.0  # about 1.45 of the body size
PARAGRAPH_SPACE_POINTS = 9.0
BLANK_LINE_POINTS = 6.0  # a blank draft line opens a gap; it is never dropped
BODY_COLOUR = "#1f2937"  # near-black with a little blue in it; easier than pure black

MM_PER_INCH = 25.4


def mm_to_points(mm: float) -> float:
    return mm * 72.0 / MM_PER_INCH


def mm_to_twips(mm: float) -> int:
    """Twentieths of a point, which is how OOXML measures a page."""
    return round(mm_to_points(mm) * 20)


MARGIN_SIDE_POINTS = mm_to_points(MARGIN_SIDE_MM)
MARGIN_TOP_POINTS = mm_to_points(MARGIN_TOP_MM)
