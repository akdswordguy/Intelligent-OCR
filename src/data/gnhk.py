"""GNHK (GoodNotes Handwriting) line crops.

GNHK is 687 phone-camera photos of English handwriting from Africa, Asia,
Europe and North America (ICDAR 2021, CC-BY-4.0). Its annotation is one JSON
file per image holding **words**: ``text``, a four-corner ``polygon``, a
``line_idx`` (the word's line within the image) and a ``type`` (``H``
handwritten, ``P`` printed). Lines are rebuilt by grouping words on
``line_idx`` and ordering them left to right.

The authors' marker words are dropped with their whole line: ``%math%``
(a formula), ``%SC%`` (an illegible scribble) and ``%NA%`` (unreadable).
Printed words are dropped the same way, so a line is kept only when every word
on it is handwritten and readable.

**GNHK carries no writer identifiers**, so a writer-independent split is not
possible: ``scripts/prepare_gnhk.py`` splits by image (stratified by region)
and says so in its manifest. That is why GNHK is used for training only, never
as a benchmark; the benchmarks are IAM validation, school_notebooks and the
user's own pages.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from src.data.line_crops import MAX_INK_OUTSIDE, ink_outside_fraction, mask_outside_polygons, matches_its_words

MARKER = re.compile(r"%[A-Za-z]+%")
HANDWRITTEN = "H"
# Below this the crop is too small to be a usable training line: the app warns
# under 30 px of line height, and a 16 px crop of a phone photo (GNHK's
# "Positive Bias") is unreadable to a person, so its transcript is a wrong label.
MIN_LINE_HEIGHT = 28
MIN_LINE_ASPECT = 1.2
# Context kept around the word polygons before deskewing (room for the rotation).
CROP_MARGIN = 0.25
# Margin left around the word polygons in the final crop, as a fraction of the
# line height: GNHK's quadrilaterals hug the ink, so without it ascenders and
# descenders are clipped. Matches the IAM crops (bounding box +-10 px).
INK_MARGIN = 0.08
# Lines tilted more than this (degrees) are rotated upright before cropping.
DESKEW_DEGREES = 2.0
# A crop taller than this many word heights holds more than one row; its text
# would describe only part of the picture, so it is dropped instead.
MAX_LINE_HEIGHT_FACTOR = 2.6


@dataclass(frozen=True)
class GNHKWord:
    text: str
    corners: tuple[tuple[float, float], ...]  # (x0,y0) .. (x3,y3), the annotation's order
    line_index: int
    kind: str

    @property
    def centre_x(self) -> float:
        return sum(x for x, _ in self.corners) / len(self.corners)


@dataclass(frozen=True)
class GNHKLine:
    image_stem: str
    line_index: int
    text: str
    box: tuple[int, int, int, int]
    angle: float  # degrees, positive when the line runs downhill to the right
    polygons: tuple[tuple[tuple[float, float], ...], ...]  # one quadrilateral per word, in page coordinates
    word_height: float  # median word polygon height, the scale of this line


def read_words(json_path: str | Path) -> list[GNHKWord]:
    records = json.loads(Path(json_path).read_text(encoding="utf-8"))
    words = []
    for record in records:
        polygon = record.get("polygon", {})
        try:
            corners = tuple((float(polygon[f"x{i}"]), float(polygon[f"y{i}"])) for i in range(4))
        except (KeyError, TypeError, ValueError):
            continue
        words.append(GNHKWord(
            text=str(record.get("text", "")),
            corners=corners,
            line_index=int(record.get("line_idx", -1)),
            kind=str(record.get("type", "")),
        ))
    return words


def usable(words: list[GNHKWord]) -> bool:
    """True when every word on the line is handwritten, readable and not a marker."""
    return bool(words) and all(
        word.kind == HANDWRITTEN and word.text.strip() and not MARKER.search(word.text)
        for word in words
    )


def _vertical_span(word: GNHKWord) -> tuple[float, float]:
    ys = [y for _, y in word.corners]
    return min(ys), max(ys)


def cluster_rows(words: list[GNHKWord], min_overlap: float = 0.4) -> list[list[GNHKWord]]:
    """Split words sharing a ``line_idx`` into actual rows.

    ``line_idx`` is the word's line *within its block*, so on a page with two
    columns or a side note the same index belongs to two lines far apart. Words
    join a row only when their vertical extents overlap, which also tolerates a
    row that drifts downhill as it goes.
    """
    rows: list[dict[str, object]] = []
    for word in sorted(words, key=lambda item: item.centre_x):
        top, bottom = _vertical_span(word)
        for row in rows:
            row_top, row_bottom = float(row["top"]), float(row["bottom"])  # type: ignore[arg-type]
            overlap = min(bottom, row_bottom) - max(top, row_top)
            if overlap > min_overlap * min(bottom - top, row_bottom - row_top):
                row["words"].append(word)  # type: ignore[union-attr]
                row["top"], row["bottom"] = min(top, row_top), max(bottom, row_bottom)
                break
        else:
            rows.append({"words": [word], "top": top, "bottom": bottom})
    return [row["words"] for row in rows]  # type: ignore[misc]


def build_lines(stem: str, words: list[GNHKWord]) -> list[GNHKLine]:
    """Group words into lines in reading order, dropping lines with printed or marker words."""
    groups: dict[int, list[GNHKWord]] = {}
    for word in words:
        groups.setdefault(word.line_index, []).append(word)

    lines: list[GNHKLine] = []
    for line_index, group in groups.items():
        if line_index < 0:
            continue
        for ordered in cluster_rows(group):
            if not usable(ordered):
                continue
            # One sloppy polygon (occasionally three lines tall) would otherwise
            # set the whole crop's height, so outliers shape neither box nor crop.
            heights = sorted(bottom - top for top, bottom in map(_vertical_span, ordered))
            median_height = heights[len(heights) // 2]
            shapely = [word for word in ordered if (lambda span: span[1] - span[0])(_vertical_span(word)) <= median_height * 2.2]
            if not shapely:
                continue
            xs = [x for word in shapely for x, _ in word.corners]
            ys = [y for word in shapely for _, y in word.corners]
            box = (int(min(xs)), int(min(ys)), int(math.ceil(max(xs))), int(math.ceil(max(ys))))
            if box[2] - box[0] < 2 or box[3] - box[1] < 2:
                continue
            # The line's own tilt: the top edge from the first word to the last.
            (x0, y0), (x1, y1) = shapely[0].corners[0], shapely[-1].corners[1]
            angle = math.degrees(math.atan2(y1 - y0, x1 - x0)) if x1 != x0 else 0.0
            lines.append(GNHKLine(
                image_stem=stem,
                line_index=line_index,
                text=" ".join(word.text.strip() for word in ordered),
                box=box,
                angle=angle if abs(angle) < 45 else 0.0,
                polygons=tuple(word.corners for word in shapely),
                word_height=float(median_height),
            ))
    return sorted(lines, key=lambda line: (line.box[1], line.box[0]))


def rotate_points(
    points: tuple[tuple[float, float], ...],
    source_size: tuple[int, int],
    rotated_size: tuple[int, int],
    degrees: float,
) -> list[tuple[float, float]]:
    """Where ``points`` land after ``Image.rotate(degrees, expand=True)``."""
    theta = math.radians(degrees)
    cos, sin = math.cos(theta), math.sin(theta)
    source_x, source_y = source_size[0] / 2, source_size[1] / 2
    rotated_x, rotated_y = rotated_size[0] / 2, rotated_size[1] / 2
    moved = []
    for x, y in points:
        dx, dy = x - source_x, y - source_y
        moved.append((cos * dx + sin * dy + rotated_x, -sin * dx + cos * dy + rotated_y))
    return moved


def crop_line(
    page: Image.Image,
    line: GNHKLine,
    *,
    mask_polygons: bool = True,
    max_ink_outside: float = MAX_INK_OUTSIDE,
) -> Image.Image | None:
    """The line crop alone; see ``crop_line_measured`` for the quality number too."""
    return crop_line_measured(page, line, mask_polygons=mask_polygons, max_ink_outside=max_ink_outside)[0]


def crop_line_measured(
    page: Image.Image,
    line: GNHKLine,
    *,
    mask_polygons: bool = True,
    max_ink_outside: float = MAX_INK_OUTSIDE,
) -> tuple[Image.Image | None, float | None]:
    """Deskew and cut one line crop from its word polygons.

    The crop follows the annotation, not the ink: the word corners are carried
    through the deskew rotation and the crop is their bounding box plus a
    margin. Finding the ink instead would pull in the neighbouring lines, which
    on a dense page sit inside any generous crop.

    With ``mask_polygons`` the paper colour then replaces everything outside
    those polygons, so a neighbouring line that reaches into the rectangle does
    not appear in the crop at all. A line with more than ``max_ink_outside`` of
    its ink outside its own polygons is dropped (``None``).

    Returns the crop and the share of ink that lay outside the polygons before
    masking (``None`` when the line was dropped before that could be measured).
    """
    x0, y0, x1, y1 = line.box
    margin = max(4, round((y1 - y0) * CROP_MARGIN))
    # Some polygons reach outside the photo, so clamp before cropping.
    left, top = max(0, min(page.width, x0 - margin)), max(0, min(page.height, y0 - margin))
    right, bottom = max(0, min(page.width, x1 + margin)), max(0, min(page.height, y1 + margin))
    if right - left < 4 or bottom - top < 4:
        return None, None
    region = page.crop((left, top, right, bottom))
    polygons = [tuple((x - left, y - top) for x, y in polygon) for polygon in line.polygons]
    if abs(line.angle) > DESKEW_DEGREES:
        source_size = region.size
        region = region.rotate(line.angle, resample=Image.Resampling.BICUBIC, expand=True,
                               fillcolor=_edge_colour(region))
        polygons = [tuple(rotate_points(polygon, source_size, region.size, line.angle)) for polygon in polygons]

    xs = [x for polygon in polygons for x, _ in polygon]
    ys = [y for polygon in polygons for _, y in polygon]
    pad = max(3, round((max(ys) - min(ys)) * INK_MARGIN))
    crop_box = (
        max(0, round(min(xs)) - pad), max(0, round(min(ys)) - pad),
        min(region.width, round(max(xs)) + pad), min(region.height, round(max(ys)) + pad),
    )
    if crop_box[2] - crop_box[0] < 4 or crop_box[3] - crop_box[1] < 4:
        return None, None
    trimmed = region.crop(crop_box)
    if trimmed.height < MIN_LINE_HEIGHT or trimmed.width < trimmed.height * MIN_LINE_ASPECT:
        return None, None
    if line.word_height and trimmed.height > line.word_height * MAX_LINE_HEIGHT_FACTOR:
        # Several rows ended up in one group: the crop would not match its text.
        return None, None

    local = [tuple((x - crop_box[0], y - crop_box[1]) for x, y in polygon) for polygon in polygons]
    outside = ink_outside_fraction(trimmed, local) if local else 0.0
    if outside > max_ink_outside:
        return None, outside
    result = mask_outside_polygons(trimmed, local) if mask_polygons else trimmed
    if not matches_its_words(result):
        # The polygons and the writing disagree: the crop shows a ruled line or
        # a stray mark, not the words the transcript names.
        return None, outside
    return result, outside


def _edge_colour(image: Image.Image) -> tuple[int, int, int]:
    pixels = image.convert("RGB").load()
    width, height = image.size
    samples = [pixels[x, 0] for x in range(0, width, max(1, width // 32))]
    samples += [pixels[x, height - 1] for x in range(0, width, max(1, width // 32))]
    return tuple(sum(channel) // len(samples) for channel in zip(*samples))  # type: ignore[return-value]
