"""Lightweight projection-based handwritten line detection.

This deliberately avoids loading a page-layout model: the available Heron model
detects page objects, not individual handwriting lines. Results are estimates
that should be reviewed before OCR.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter, ImageOps


@dataclass(frozen=True)
class LineDetection:
    boxes: list[tuple[int, int, int, int]]
    paragraph_breaks: set[int]
    confidence: float
    message: str


def _estimate_skew_angle(gray: Image.Image) -> float:
    """Estimate one small page skew by maximizing horizontal ink projection."""
    sample = gray.copy()
    sample.thumbnail((360, 540), Image.Resampling.LANCZOS)
    pixels = np.asarray(sample, dtype=np.uint8)
    height, width = pixels.shape
    ink = pixels < 190
    row_counts = ink.sum(axis=1)
    useful = (row_counts >= max(2, round(width * 0.002))) & (row_counts <= width * 0.72)
    if useful.sum() < 8:
        return 0.0

    def projection_score(angle: float) -> float:
        rotated = sample.rotate(angle, resample=Image.Resampling.BILINEAR, expand=True, fillcolor=255)
        rotated_ink = np.asarray(rotated, dtype=np.uint8) < 190
        counts = rotated_ink.sum(axis=1).astype(np.float64)
        counts[(counts < max(2, round(rotated.width * 0.002))) | (counts > rotated.width * 0.72)] = 0
        return float(np.square(counts).sum())

    baseline = projection_score(0.0)
    candidates = [float(step) for step in range(-6, 7) if step]
    scores = [(projection_score(angle), angle) for angle in candidates]
    best_score, best_angle = max(scores)
    return best_angle if best_score > baseline * 1.01 else 0.0


def _unrotate_box(box: tuple[int, int, int, int], angle: float, source_size: tuple[int, int], rotated_size: tuple[int, int]) -> tuple[int, int, int, int]:
    """Map an expanded-rotation box back to the original image coordinates."""
    if angle == 0:
        return box
    source_width, source_height = source_size
    rotated_width, rotated_height = rotated_size
    source_cx, source_cy = (source_width - 1) / 2, (source_height - 1) / 2
    rotated_cx, rotated_cy = (rotated_width - 1) / 2, (rotated_height - 1) / 2
    radians = np.deg2rad(angle)
    cosine, sine = float(np.cos(radians)), float(np.sin(radians))
    points: list[tuple[float, float]] = []
    for x, y in ((box[0], box[1]), (box[2], box[1]), (box[0], box[3]), (box[2], box[3])):
        dx, dy = x - rotated_cx, y - rotated_cy
        points.append((cosine * dx - sine * dy + source_cx, sine * dx + cosine * dy + source_cy))
    return (
        max(0, int(np.floor(min(point[0] for point in points)))),
        max(0, int(np.floor(min(point[1] for point in points)))),
        min(source_width, int(np.ceil(max(point[0] for point in points)))),
        min(source_height, int(np.ceil(max(point[1] for point in points)))),
    )


def detect_text_lines(image: Image.Image) -> LineDetection:
    """Estimate line boxes in top-to-bottom reading order using ink projections."""
    gray = ImageOps.autocontrast(ImageOps.grayscale(image))
    # A small blur suppresses isolated scan noise without erasing normal pen strokes.
    gray = gray.filter(ImageFilter.GaussianBlur(radius=0.6))
    source_size = gray.size
    skew_angle = _estimate_skew_angle(gray)
    if skew_angle:
        gray = gray.rotate(skew_angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=255)
    pixels = np.asarray(gray, dtype=np.uint8)
    height, width = pixels.shape
    if min(width, height) < 20:
        return LineDetection([], set(), 0.0, "The page image is too small to detect text lines.")

    ink = pixels < 190
    row_counts = ink.sum(axis=1)
    # Ignore nearly full-width horizontal rules while retaining handwritten rows.
    active = (row_counts >= max(3, round(width * 0.003))) & (row_counts <= width * 0.72)
    rows = np.flatnonzero(active)
    if not rows.size:
        return LineDetection([], set(), 0.0, "No text-like ink was found. Check the scan or draw the line boxes manually.")

    # Group short projection gaps (e.g. the space between ascenders and descenders).
    preliminary: list[tuple[int, int]] = []
    start = previous = int(rows[0])
    gap_limit = max(3, min(18, round(height * 0.004)))
    for row in rows[1:]:
        current = int(row)
        if current - previous > gap_limit:
            preliminary.append((start, previous + 1))
            start = current
        previous = current
    preliminary.append((start, previous + 1))

    typical_height = float(np.median([bottom - top for top, bottom in preliminary]))
    groups: list[tuple[int, int]] = []
    for top, bottom in preliminary:
        if groups and top - groups[-1][1] < max(8, typical_height * 0.65):
            groups[-1] = (groups[-1][0], bottom)
        else:
            groups.append((top, bottom))

    boxes: list[tuple[int, int, int, int]] = []
    for top, bottom in groups:
        line_height = bottom - top
        if line_height < max(5, round(height * 0.003)) or line_height > height * 0.18:
            continue
        segment = ink[top:bottom]
        col_counts = segment.sum(axis=0)
        active_cols = np.flatnonzero(col_counts >= max(1, round(line_height * 0.04)))
        if not active_cols.size:
            continue
        x0, x1 = int(active_cols[0]), int(active_cols[-1]) + 1
        if x1 - x0 < max(12, round(width * 0.025)):
            continue
        padx = max(3, round((x1 - x0) * 0.008))
        pady = max(3, round(line_height * 0.18))
        boxes.append((max(0, x0 - padx), max(0, top - pady), min(width, x1 + padx), min(height, bottom + pady)))

    if not boxes:
        return LineDetection([], set(), 0.0, "Ink was found, but no plausible line shapes were detected. Draw the line boxes manually.")

    heights = [y1 - y0 for _, y0, _, y1 in boxes]
    median_height = float(np.median(heights))
    if median_height <= 0:
        return LineDetection([], set(), 0.0, "The detected regions do not have usable line height. Draw the line boxes manually.")
    gaps = [max(0, boxes[i + 1][1] - boxes[i][3]) for i in range(len(boxes) - 1)]
    paragraph_breaks = {
        i + 1 for i, gap in enumerate(gaps) if gap >= max(24, median_height * 2.5)
    }

    suspicious = [
        box for box in boxes
        if (box[3] - box[1]) > median_height * 2.4
        or (box[2] - box[0]) > width * 0.97
        or (box[2] - box[0]) / max(1, box[3] - box[1]) < 1.3
    ]
    original_boxes = [
        _unrotate_box(box, skew_angle, source_size, gray.size)
        for box in boxes
    ]
    confidence = max(0.0, min(1.0, 0.92 - 0.22 * len(suspicious) / len(boxes)))
    if suspicious:
        message = "Some detected regions have unusual line shapes. Review the boxes carefully; manual selection may be more reliable."
    else:
        message = f"Detected {len(boxes)} line(s) in top-to-bottom order. Review the boxes before OCR."
    return LineDetection(original_boxes, paragraph_breaks, confidence, message)
