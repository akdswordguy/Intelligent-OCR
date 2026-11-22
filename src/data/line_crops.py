"""Cut a line crop down to its own writing, using the annotation's polygons.

Both real-photo datasets annotate **words** as polygons. A line's bounding box
is therefore a rectangle around the word polygons, and on a dense page that
rectangle also catches the line above and the line below, which then appear in
the training crop with a transcript that does not mention them.

Masking everything outside the word polygons (plus a margin for the ascenders
and descenders the polygons clip) leaves one line on clean paper. Lines whose
ink is mostly outside their own polygons are annotation mistakes and are
dropped instead.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

Polygon = tuple[tuple[float, float], ...]

# Margin kept around each word polygon, as a fraction of the line's height:
# the polygons hug the word, so without it ascenders and descenders are cut.
POLYGON_MARGIN = 0.14
# A line is dropped when more of its ink than this lies outside its own word
# polygons: at that point the rectangle is mostly other lines and masking
# cannot leave a crop that matches the transcript.
#
# Measured 2026-11-22, because the right value is not obvious: the median GNHK
# line has 10% of its ink outside its polygons and the median
# school_notebooks line 43%, since both annotate dense pages where the lines
# above and below always reach into the rectangle. Masking removes exactly
# that ink, so a 10% rule would drop about half of GNHK and 94% of
# school_notebooks (1,528 -> 85 lines) for a fault that has already been
# fixed. 0.60 keeps 95-96% of both and still drops the crops that are mostly
# somebody else's writing. The preparation scripts report the survival at
# several thresholds so this can be revisited.
MAX_INK_OUTSIDE = 0.60
REPORT_THRESHOLDS = (0.10, 0.20, 0.40, 0.60)
# A line crop's ink should run across the crop, because the crop is cut to the
# words' own polygons. When it does not, the polygons and the writing disagree:
# the crop holds a ruled line or a stray mark while its transcript names words
# that are not in the picture. Measured on GNHK, real lines cover 0.69-0.92 of
# their columns and the broken ones 0.17-0.23.
MIN_INK_COLUMN_COVERAGE = 0.45
# The mask edge is softened by this fraction of the margin, so the paper fill
# fades into the photo's own shading instead of leaving a rectangle per word.
FEATHER = 0.5


def ink_mask(image: Image.Image) -> np.ndarray:
    """Dark pixels of a line crop, against its own paper level."""
    grey = np.asarray(image.convert("L"), dtype=np.float32)
    paper = float(np.percentile(grey, 80))
    writing = float(np.percentile(grey, 2))
    if paper - writing < 25:  # a blank or washed-out crop has no ink to speak of
        return np.zeros(grey.shape, dtype=bool)
    return grey < (paper + writing) / 2


def ink_column_coverage(image: Image.Image) -> float:
    """Share of the crop's columns that hold any ink."""
    ink = ink_mask(image)
    if not ink.size:
        return 0.0
    return float(ink.any(axis=0).mean())


def matches_its_words(image: Image.Image, minimum: float = MIN_INK_COLUMN_COVERAGE) -> bool:
    """True when the crop's ink spans it, so the picture plausibly shows the words."""
    return ink_column_coverage(image) >= minimum


def polygon_mask(size: tuple[int, int], polygons: list[Polygon], margin: int) -> Image.Image:
    """White inside the word polygons (widened by ``margin`` pixels), black outside."""
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    for polygon in polygons:
        points = [(float(x), float(y)) for x, y in polygon]
        if len(points) < 3:
            continue
        draw.polygon(points, fill=255)
        if margin > 0:
            # A thick outline along the closed boundary widens the shape without
            # the cost of a morphological dilation.
            draw.line([*points, points[0]], fill=255, width=2 * margin, joint="curve")
    return mask


def margin_pixels(polygons: list[Polygon], fraction: float = POLYGON_MARGIN) -> int:
    """The margin in pixels for this line: a fraction of its median word height."""
    heights = sorted(max(y for _, y in polygon) - min(y for _, y in polygon) for polygon in polygons if polygon)
    if not heights:
        return 2
    return max(2, int(round(heights[len(heights) // 2] * fraction)))


def ink_outside_fraction(
    image: Image.Image,
    polygons: list[Polygon],
    margin: int | None = None,
    band_only: bool = True,
) -> float:
    """Share of the crop's ink that lies outside its own word polygons.

    ``band_only`` (the default) looks only at the rows the words themselves
    occupy. Ink above or below that band is the neighbouring line showing in
    the rectangle, which masking removes anyway; ink *beside* the words inside
    their own band is the thing worth dropping a line over, because it means a
    word is missing from the annotation (and so from the transcript) or a side
    note shares the row.
    """
    ink = ink_mask(image)
    if margin is None:
        margin = margin_pixels(polygons)
    if band_only and polygons:
        ys = [y for polygon in polygons for _, y in polygon]
        top = max(0, int(min(ys)) - margin)
        bottom = min(image.height, int(max(ys)) + margin + 1)
        band = np.zeros(ink.shape, dtype=bool)
        band[top:bottom] = True
        ink = ink & band
    total = int(ink.sum())
    if total == 0:
        return 0.0
    inside = np.asarray(polygon_mask(image.size, polygons, margin)) > 0
    return float((ink & ~inside).sum()) / total


def mask_outside_polygons(
    image: Image.Image,
    polygons: list[Polygon],
    margin: int | None = None,
) -> Image.Image:
    """Replace everything outside the word polygons with the crop's own paper colour."""
    if not polygons:
        return image
    margin = margin_pixels(polygons) if margin is None else margin
    mask = polygon_mask(image.size, polygons, margin)
    pixels = np.asarray(image.convert("RGB"), dtype=np.float32)
    outside = pixels[np.asarray(mask) == 0]
    if outside.size:
        # The paper around the line, not its mean (which the neighbouring ink darkens).
        paper = np.percentile(outside.reshape(-1, 3), 75, axis=0)
    else:
        paper = np.array((250.0, 249.0, 245.0))
    feather = max(1.0, margin * FEATHER)
    alpha = np.asarray(mask.filter(ImageFilter.GaussianBlur(feather)), dtype=np.float32)[..., None] / 255.0
    blended = pixels * alpha + paper * (1.0 - alpha)
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))
