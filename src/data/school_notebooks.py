"""Read the ai-forever/school_notebooks_EN COCO annotations as pages of text lines.

The annotations are **word-level**, not line-level. Each text annotation carries
one word in ``attributes.translation`` and a ``group_id``; the ``group_id`` is
the line index, exactly like GNHK's. The separate ``text_line`` polygons carry
no text and no ``group_id``, so they cannot be joined to the words by id, and
joining them geometrically loses about half the words (their tight x-height
bands exclude many word-box centres). Grouping words by ``group_id`` instead
reproduces the published line count exactly on all three splits
(train 1930, validation 297, test 257), which is why it is the rule used here.

Text annotations with no ``group_id`` (174 across the three splits, mostly
margin comments) belong to no line and are dropped; ``PageLines.dropped_words``
counts them so a caller can report the loss.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

# Category ids from the dataset's own "categories" list.
PUPIL_TEXT = 0
PUPIL_COMMENT = 1
TEACHER_COMMENT = 2
PAPER = 3
TEXT_LINE = 4
TEXT_CATEGORIES = frozenset({PUPIL_TEXT, PUPIL_COMMENT, TEACHER_COMMENT})

SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Line:
    """One written line: its text, the union of its word boxes and those words' polygons."""

    group_id: int
    text: str
    box: tuple[int, int, int, int]
    word_count: int
    polygons: tuple[tuple[tuple[float, float], ...], ...] = ()


@dataclass(frozen=True)
class PageLines:
    """One annotated page and its lines in reading order."""

    file_name: str
    image_id: int
    width: int
    height: int
    lines: tuple[Line, ...]
    dropped_words: int

    @property
    def page_name(self) -> str:
        """Stem of the image file, used as the page name everywhere downstream."""
        return Path(self.file_name).stem

    def text(self) -> str:
        return "\n".join(line.text for line in self.lines)


def polygon_points(segmentation: list[list[float]]) -> tuple[tuple[float, float], ...]:
    """A COCO segmentation's points, flattened into one ring of (x, y) pairs."""
    points: list[tuple[float, float]] = []
    for polygon in segmentation:
        points.extend(zip(polygon[0::2], polygon[1::2]))
    return tuple(points)


def polygon_box(segmentation: list[list[float]]) -> tuple[int, int, int, int]:
    """Axis-aligned integer bounding box of a COCO polygon list."""
    xs: list[float] = []
    ys: list[float] = []
    for polygon in segmentation:
        xs.extend(polygon[0::2])
        ys.extend(polygon[1::2])
    if not xs or not ys:
        raise ValueError("Empty segmentation polygon.")
    return (int(min(xs)), int(min(ys)), int(round(max(xs))), int(round(max(ys))))


def _union(boxes: list[tuple[int, int, int, int]]) -> tuple[int, int, int, int]:
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def parse_coco(
    data: dict,
    categories: frozenset[int] = TEXT_CATEGORIES,
) -> list[PageLines]:
    """Group word annotations into lines by ``group_id``, one PageLines per image.

    Words inside a line are ordered left to right; lines are ordered by vertical
    centre, then left edge, so a side note on the same row follows the line it
    sits beside.
    """
    words_by_image: dict[int, dict[int, list[dict]]] = {}
    dropped_by_image: dict[int, int] = {}
    for annotation in data["annotations"]:
        if annotation.get("category_id") not in categories:
            continue
        image_id = annotation["image_id"]
        group_id = annotation.get("group_id")
        if group_id is None:
            dropped_by_image[image_id] = dropped_by_image.get(image_id, 0) + 1
            continue
        words_by_image.setdefault(image_id, {}).setdefault(group_id, []).append(annotation)

    pages: list[PageLines] = []
    for image in data["images"]:
        image_id = image["id"]
        groups = words_by_image.get(image_id, {})
        lines: list[tuple[float, float, Line]] = []
        for group_id, words in groups.items():
            boxed = [(polygon_box(w["segmentation"]), w) for w in words]
            boxed.sort(key=lambda item: item[0][0])
            texts = [str(w["attributes"]["translation"]).strip() for _, w in boxed]
            texts = [t for t in texts if t]
            if not texts:
                continue
            box = _union([b for b, _ in boxed])
            polygons = tuple(polygon_points(w["segmentation"]) for _, w in boxed if str(w["attributes"]["translation"]).strip())
            lines.append((
                (box[1] + box[3]) / 2,
                box[0],
                Line(group_id=group_id, text=" ".join(texts), box=box, word_count=len(texts), polygons=polygons),
            ))
        lines.sort(key=lambda item: (item[0], item[1]))
        pages.append(PageLines(
            file_name=image["file_name"],
            image_id=image_id,
            width=image["width"],
            height=image["height"],
            lines=tuple(line for _, _, line in lines),
            dropped_words=dropped_by_image.get(image_id, 0),
        ))
    return pages


def load_split(annotations_dir: Path, split: str) -> list[PageLines]:
    """Parse ``annotations_<split>.json`` from a downloaded dataset directory."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {', '.join(SPLITS)}.")
    path = Path(annotations_dir) / f"annotations_{split}.json"
    return parse_coco(json.loads(path.read_text(encoding="utf-8")))


def pad_box(
    box: tuple[int, int, int, int],
    width: int,
    height: int,
    pad_fraction: float,
) -> tuple[int, int, int, int]:
    """Grow a line box by a fraction of its height, clipped to the page."""
    x0, y0, x1, y1 = box
    pad = int(round(max(1.0, (y1 - y0) * pad_fraction)))
    return (
        max(0, x0 - pad),
        max(0, y0 - pad),
        min(width, x1 + pad),
        min(height, y1 + pad),
    )
