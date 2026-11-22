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
    warnings: tuple[str, ...] = ()
    skew_degrees: float = 0.0  # page tilt found (and corrected internally) by detector v3
    curvature_lines: float = 0.0  # largest dewarp shift, in line spacings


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


def detect_text_lines_v1(image: Image.Image) -> LineDetection:
    """Original fixed-threshold detector, kept only for before/after measurement."""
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


# --- Detector v2 -------------------------------------------------------------
# Adaptive binarization, ruled-line removal, horizontal-only smearing and
# valley splitting of merged bands. Pure numpy; no model is loaded.

WORK_LONG_SIDE = 1800
SAUVOLA_K = 0.2
SAUVOLA_R = 128.0
FIXED_THRESHOLD = 190
SPLIT_FACTOR = 1.6
LOW_COVERAGE = 0.9
# Rows with less smeared ink than this fraction of the band peak are trimmed;
# low enough to keep thin descenders and ascenders inside the box.
ROW_TRIM_FRACTION = 0.03


def _odd(value: float, minimum: int = 3) -> int:
    rounded = max(minimum, int(round(value)))
    return rounded if rounded % 2 else rounded + 1


def sauvola_ink(gray: np.ndarray, window: int, k: float = SAUVOLA_K, r: float = SAUVOLA_R) -> np.ndarray:
    """Return an ink mask using Sauvola's local threshold, via integral images."""
    values = gray.astype(np.float64)
    pad = window // 2
    padded = np.pad(values, pad, mode="edge")
    integral = np.pad(padded.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    integral_sq = np.pad(np.square(padded).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    height, width = values.shape

    def window_sum(table: np.ndarray) -> np.ndarray:
        return (
            table[window:window + height, window:window + width]
            - table[:height, window:window + width]
            - table[window:window + height, :width]
            + table[:height, :width]
        )

    count = window * window
    mean = window_sum(integral) / count
    std = np.sqrt(np.maximum(window_sum(integral_sq) / count - np.square(mean), 0.0))
    return values < mean * (1 + k * (std / r - 1))


def remove_long_runs(ink: np.ndarray, max_run: int, axis: int) -> np.ndarray:
    """Erase straight ink runs longer than ``max_run`` (ruled lines, page borders)."""
    mask = ink if axis == 1 else ink.T
    padded = np.pad(mask, ((0, 0), (1, 1))).astype(np.int8)
    edges = np.diff(padded, axis=1)
    start_rows, start_cols = np.nonzero(edges == 1)
    _end_rows, end_cols = np.nonzero(edges == -1)
    cleaned = mask.copy()
    for row, start, end in zip(start_rows, start_cols, end_cols):
        if end - start > max_run:
            cleaned[row, start:end] = False
    return cleaned if axis == 1 else cleaned.T


def smear_rows(ink: np.ndarray, gap: int) -> np.ndarray:
    """Horizontal run-length smoothing: fill white runs of at most ``gap`` pixels between ink."""
    width = ink.shape[1]
    columns = np.arange(width)
    previous = np.maximum.accumulate(np.where(ink, columns, -width - gap - 1), axis=1)
    following = np.minimum.accumulate(np.where(ink, columns, 2 * width + gap + 1)[:, ::-1], axis=1)[:, ::-1]
    return ink | ((following - previous) <= gap + 1)


def _smooth(profile: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return profile.astype(np.float64)
    kernel = np.ones(window) / window
    return np.convolve(profile.astype(np.float64), kernel, mode="same")


def _runs(active: np.ndarray) -> list[tuple[int, int]]:
    padded = np.pad(active.astype(np.int8), 1)
    edges = np.diff(padded)
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))


def _estimate_skew_from_ink(ink: np.ndarray) -> float:
    """Small page skew (whole degrees, within 6) that maximizes the horizontal ink projection."""
    mask = Image.fromarray(ink.astype(np.uint8) * 255)
    mask.thumbnail((540, 540), Image.Resampling.BOX)
    sample = np.asarray(mask) > 40
    if sample.sum() < 50:
        return 0.0

    def projection_score(angle: float) -> float:
        rotated = Image.fromarray(sample.astype(np.uint8) * 255).rotate(
            angle, resample=Image.Resampling.NEAREST, expand=True, fillcolor=0
        )
        counts = (np.asarray(rotated) > 127).sum(axis=1).astype(np.float64)
        return float(np.square(counts).sum())

    baseline = projection_score(0.0)
    best_score, best_angle = max((projection_score(float(angle)), float(angle)) for angle in range(-6, 7) if angle)
    return best_angle if best_score > baseline * 1.01 else 0.0


def estimate_line_pitch(profile: np.ndarray, fallback: float) -> float:
    """Line spacing from the first autocorrelation peak after its first negative lag."""
    centered = profile.astype(np.float64) - profile.mean()
    if not np.any(centered):
        return fallback
    correlation = np.correlate(centered, centered, mode="full")[len(centered) - 1:]
    max_lag = max(8, int(len(profile) * 0.25))
    negative = np.flatnonzero(correlation[1:max_lag] < 0)
    if not negative.size:
        return fallback
    first = int(negative[0]) + 1
    window = correlation[first:max_lag]
    if window.size < 3:
        return fallback
    peak = first + int(np.argmax(window))
    if correlation[peak] <= 0.05 * correlation[0] or peak >= max_lag - 1:
        return fallback
    return float(peak)


def split_band(profile: np.ndarray, top: int, bottom: int, pitch: float) -> list[tuple[int, int]]:
    """Cut a band taller than ``SPLIT_FACTOR`` pitches at profile valleys near the expected line spacing."""
    height = bottom - top
    if height <= pitch * SPLIT_FACTOR:
        return [(top, bottom)]
    count = max(2, int(round(height / pitch)))
    reach = max(1, int(pitch * 0.4))
    cuts: list[int] = []
    for index in range(1, count):
        expected = top + int(round(index * height / count))
        low = max(top + 1, expected - reach, (cuts[-1] + 1) if cuts else top + 1)
        high = min(bottom - 1, expected + reach)
        if high <= low:
            continue
        cuts.append(low + int(np.argmin(profile[low:high])))
    edges = [top, *cuts, bottom]
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1) if edges[i + 1] > edges[i]]


def _line_box(smeared: np.ndarray, profile: np.ndarray, top: int, bottom: int, pitch: float, trim: float = ROW_TRIM_FRACTION) -> tuple[int, int, int, int] | None:
    band_profile = profile[top:bottom]
    peak = float(band_profile.max()) if band_profile.size else 0.0
    if peak <= 0:
        return None
    rows = np.flatnonzero(band_profile >= peak * trim)
    y0, y1 = top + int(rows[0]), top + int(rows[-1]) + 1
    segment = smeared[y0:y1]
    columns = segment.sum(axis=0)
    total = float(columns.sum())
    keep = [
        (start, end) for start, end in _runs(columns > 0)
        if columns[start:end].sum() >= total * 0.01 or end - start >= pitch * 0.5
    ]
    if not keep:
        return None
    x0, x1 = keep[0][0], keep[-1][1]
    pad_y = max(2, int(round(pitch * 0.12)))
    pad_x = max(3, int(round((x1 - x0) * 0.008)))
    height, width = smeared.shape
    return (max(0, x0 - pad_x), max(0, y0 - pad_y), min(width, x1 + pad_x), min(height, y1 + pad_y))


def ink_coverage(ink: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> float:
    """Fraction of ink pixels inside at least one box; the basis of detector confidence."""
    total = int(ink.sum())
    if not total:
        return 0.0
    covered = np.zeros_like(ink)
    for x0, y0, x1, y1 in boxes:
        covered[y0:y1, x0:x1] = True
    return float((ink & covered).sum()) / total


def detect_text_lines_v2(image: Image.Image, binarization: str = "sauvola") -> LineDetection:
    """Estimate line boxes in top-to-bottom reading order (detector v2).

    ``binarization`` is ``"sauvola"`` (adaptive, for photos and grey paper) or
    ``"fixed"`` (a global threshold for clean scans).
    """
    if binarization not in ("sauvola", "fixed"):
        raise ValueError(f"Unknown binarization: {binarization}")
    gray = ImageOps.autocontrast(ImageOps.grayscale(image))
    original_size = gray.size
    scale = min(1.0, WORK_LONG_SIDE / max(original_size))
    if scale < 1.0:
        gray = gray.resize((max(1, round(gray.width * scale)), max(1, round(gray.height * scale))), Image.Resampling.LANCZOS)
    work_size = gray.size
    pixels = np.asarray(gray, dtype=np.uint8)
    if min(pixels.shape) < 20:
        return LineDetection([], set(), 0.0, "The page image is too small to detect text lines.")

    if binarization == "sauvola":
        ink = sauvola_ink(pixels, _odd(max(15, max(pixels.shape) * 0.02)))
    else:
        ink = pixels < FIXED_THRESHOLD
    # Deskew the ink mask itself: rotating the grey page with a white fill would
    # create artificial edges that adaptive binarization reads as ink.
    skew_angle = _estimate_skew_from_ink(ink)
    if skew_angle:
        mask = Image.fromarray(ink.astype(np.uint8) * 255)
        ink = np.asarray(mask.rotate(skew_angle, resample=Image.Resampling.NEAREST, expand=True, fillcolor=0)) > 127
    rotated_size = (ink.shape[1], ink.shape[0])
    height, width = ink.shape
    ink = remove_long_runs(ink, int(width * 0.3), axis=1)
    ink = remove_long_runs(ink, int(height * 0.3), axis=0)
    total_ink = int(ink.sum())
    if total_ink < max(20, width * height * 0.0002):
        return LineDetection([], set(), 0.0, "No text-like ink was found. Check the scan or draw the line boxes manually.")

    smeared = smear_rows(ink, max(3, int(width * 0.02)))
    raw_profile = smeared.sum(axis=1)
    reference = float(np.percentile(raw_profile[raw_profile > 0], 95)) if np.any(raw_profile > 0) else 0.0
    raw_bands = [(a, b) for a, b in _runs(raw_profile > reference * 0.02) if b - a >= 3]
    if not raw_bands:
        return LineDetection([], set(), 0.0, "Ink was found, but no plausible line shapes were detected. Draw the line boxes manually.")
    fallback_pitch = 2.0 * float(np.median([b - a for a, b in raw_bands]))
    pitch = estimate_line_pitch(raw_profile, fallback_pitch)
    profile = _smooth(raw_profile, _odd(pitch * 0.25, 1))
    bands = [(a, b) for a, b in _runs(profile > reference * 0.05) if b - a >= 3]

    line_bands: list[tuple[int, int]] = []
    for top, bottom in bands:
        line_bands.extend(split_band(profile, top, bottom, pitch))
    band_ink = [int(ink[top:bottom].sum()) for top, bottom in line_bands]
    median_ink = float(np.median(band_ink)) if band_ink else 0.0
    boxes: list[tuple[int, int, int, int]] = []
    for (top, bottom), amount in zip(line_bands, band_ink):
        if amount < median_ink * 0.03:
            continue
        box = _line_box(smeared, raw_profile, top, bottom, pitch)
        if box is not None and box[2] - box[0] >= max(8, pitch * 0.3):
            boxes.append(box)
    if not boxes:
        return LineDetection([], set(), 0.0, "Ink was found, but no plausible line shapes were detected. Draw the line boxes manually.")

    coverage = ink_coverage(ink, boxes)

    heights = [y1 - y0 for _, y0, _, y1 in boxes]
    median_height = float(np.median(heights))
    gaps = [max(0, boxes[i + 1][1] - boxes[i][3]) for i in range(len(boxes) - 1)]
    paragraph_breaks = {i + 1 for i, gap in enumerate(gaps) if gap >= max(24 * scale, median_height * 2.5)}
    suspicious = [
        box for box in boxes
        if (box[3] - box[1]) > median_height * 2.4
        or (box[2] - box[0]) / max(1, box[3] - box[1]) < 1.3
    ]
    confidence = max(0.0, min(1.0, coverage * (1 - 0.3 * len(suspicious) / len(boxes))))

    inverse = 1.0 / scale
    original_boxes = []
    for box in boxes:
        x0, y0, x1, y1 = _unrotate_box(box, skew_angle, work_size, rotated_size)
        original_boxes.append((
            max(0, int(x0 * inverse)), max(0, int(y0 * inverse)),
            min(original_size[0], int(np.ceil(x1 * inverse))), min(original_size[1], int(np.ceil(y1 * inverse))),
        ))

    if coverage < LOW_COVERAGE:
        message = (
            f"About {100 * (1 - coverage):.0f}% of the ink is outside the detected lines. "
            "Check the page and draw any missing line boxes manually."
        )
    elif suspicious:
        message = "Some detected regions have unusual line shapes. Review the boxes carefully; manual selection may be more reliable."
    else:
        message = f"Detected {len(boxes)} line(s) in top-to-bottom order ({coverage:.0%} of the ink covered). Review the boxes before OCR."
    return LineDetection(original_boxes, paragraph_breaks, confidence, message)



MIN_LINE_ASPECT = 4.0


def pad_to_line_aspect(image: Image.Image, min_aspect: float = MIN_LINE_ASPECT) -> Image.Image:
    """Pad a short crop (e.g. one word) on the right to a line-like aspect ratio.

    TrOCR resizes every crop to a square, so a narrow word is stretched far more
    than an IAM line and tends to be read twice ("John John"). The padding uses
    the crop's own background (median of its edge pixels), not pure white, so no
    artificial edge appears on grey or coloured paper.
    """
    target_width = int(np.ceil(image.height * min_aspect))
    if image.width >= target_width:
        return image
    pixels = np.asarray(image)
    edges = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])
    fill = np.median(edges, axis=0).round().astype(np.uint8)
    padded = Image.new(image.mode, (target_width, image.height), int(fill) if fill.ndim == 0 else tuple(int(v) for v in fill))
    padded.paste(image, (0, 0))
    return padded


DETECTORS = {"v1": detect_text_lines_v1, "v2": detect_text_lines_v2}


# --- Detector v3 -------------------------------------------------------------
# v2 plus phone-photo handling: fine deskew and strip dewarp on the ink mask,
# drift-tolerant ruled-line detection, colour-based rule removal, and ruled
# lines used as line guides when the page is ruled.

RULE_MIN_LENGTH_FRACTION = 0.10
LINE_BAND_FRACTION = 0.25
# A band with less dark ink than this fraction of the median band is show-through or a ghost.
GHOST_DARK_FRACTION = 0.15
# Paper darker than this (raw grey level) means a photo rather than a flatbed scan.
PHOTO_PAPER_LEVEL = 235
# Median line height (original pixels) below which OCR quality is at risk.
LOW_RESOLUTION_LINE_HEIGHT = 30
# Suggest "Straighten photo" above this tilt or line curvature.
STRAIGHTEN_SKEW_DEGREES = 1.0
STRAIGHTEN_CURVATURE_LINES = 0.5
# Ruled windows already bound each line, so trim stray rows more firmly.
RULED_ROW_TRIM_FRACTION = 0.10
MAX_BOX_INK_DENSITY = 0.4


def ruled_line_bands(profile: np.ndarray, rules: list[int], spacing: float) -> list[tuple[int, int]]:
    """Line windows from ruled-paper guides: one line per inked space between rules.

    Spaces with little ink are skipped. A window reaches 0.35 of a rule
    spacing into an empty neighbour and 0.15 into an inked one, so ascenders
    and descenders stay inside it without swallowing the next line.
    """
    height = len(profile)
    edges = [max(0, rules[0] - int(spacing))] + rules + [min(height, rules[-1] + int(spacing))]
    bands = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1) if edges[i + 1] - edges[i] >= 3]
    amounts = np.array([float(profile[a:b].sum()) for a, b in bands])
    if not amounts.size or amounts.max() <= 0:
        return []
    inked = amounts >= np.percentile(amounts, 90) * LINE_BAND_FRACTION
    windows = []
    for index, (top, bottom) in enumerate(bands):
        if not inked[index]:
            continue
        above = index > 0 and inked[index - 1]
        below = index < len(bands) - 1 and inked[index + 1]
        windows.append((
            max(0, top - int(spacing * (0.15 if above else 0.35))),
            min(height, bottom + int(spacing * (0.15 if below else 0.35))),
        ))
    return windows


def drop_faint_ink(rgb: np.ndarray, ink: np.ndarray) -> np.ndarray:
    """Keep ink darker than halfway between the paper and typical writing.

    Text showing through from the back of the page, pencil ghosts and rule
    remnants are much lighter than the writing itself.
    """
    if ink.sum() < 200 or (~ink).sum() < 200:
        return ink
    gray = rgb.astype(np.float64).mean(axis=2)
    paper = float(np.median(gray[~ink]))
    writing = float(np.percentile(gray[ink], 30))
    if paper - writing < 30:
        return ink
    return ink & (gray < (paper + writing) / 2)


def _has_two_rows(profile: np.ndarray, top: int, bottom: int, line_height: float) -> bool:
    """True when a box's profile has an inner near-empty gap, i.e. two rows of writing."""
    segment = profile[top:bottom]
    if segment.size < 3 or segment.max() <= 0:
        return False
    low = segment < segment.max() * 0.05
    inner = low[int(len(low) * 0.2):int(len(low) * 0.8)]
    longest = max((end - start for start, end in _runs(inner)), default=0)
    return longest >= max(3, line_height * 0.25)


def _box_ink(ink: np.ndarray, box: tuple[int, int, int, int]) -> int:
    x0, y0, x1, y1 = box
    return int(ink[y0:y1, x0:x1].sum())


def _near_duplicates(a: tuple[int, int, int, int], b: tuple[int, int, int, int], min_containment: float) -> bool:
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    if not smaller or width * height < smaller * min_containment:
        return False
    centre_gap = abs((a[1] + a[3]) - (b[1] + b[3])) / 2
    return centre_gap < min(a[3] - a[1], b[3] - b[1]) / 2


def deduplicate_boxes(
    boxes: list[tuple[int, int, int, int]], ink: np.ndarray, min_own: float = 0.35, min_containment: float = 0.7,
) -> list[tuple[int, int, int, int]]:
    """Drop boxes that repeat a neighbour's writing.

    Each ink row inside overlapping boxes belongs to the box whose vertical
    centre is nearest, so a box keeps the line it is centred on even when it
    is tall enough to reach a neighbour. A box owning less than ``min_own`` of
    its ink (e.g. a box shifted onto show-through below a real line) is
    dropped. Of two near-duplicates (the smaller box at least ``min_containment``
    inside the other, centres less than half a box height apart) the one with
    less ink is dropped. Reading order is kept.
    """
    centres = [(box[1] + box[3]) / 2 for box in boxes]
    keep = []
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        rows = np.arange(y0, y1)
        owned = np.ones(len(rows), dtype=bool)
        for j, other in enumerate(boxes):
            if j == i or other[2] <= x0 or other[0] >= x1 or other[3] <= y0 or other[1] >= y1:
                continue
            inside = (rows >= other[1]) & (rows < other[3])
            owned &= ~(inside & (np.abs(rows - centres[j]) < np.abs(rows - centres[i])))
        row_ink = ink[y0:y1, x0:x1].sum(axis=1)
        total = int(row_ink.sum())
        keep.append(total > 0 and row_ink[owned].sum() >= total * min_own)
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if keep[i] and keep[j] and _near_duplicates(boxes[i], boxes[j], min_containment):
                weaker = i if _box_ink(ink, boxes[i]) < _box_ink(ink, boxes[j]) else j
                keep[weaker] = False
    return [box for box, kept in zip(boxes, keep) if kept]


def drop_border_debris(
    boxes: list[tuple[int, int, int, int]], ink: np.ndarray, margin_fraction: float = 0.01,
    low: float = 0.3, edge_band: float = 0.04,
) -> list[tuple[int, int, int, int]]:
    """Drop boxes at the image border that hold little ink or sit entirely in the
    outer ``edge_band`` of the page height (desk, page edge, shadow)."""
    if not boxes:
        return boxes
    height, width = ink.shape
    margin = max(2, int(max(height, width) * margin_fraction))
    median = float(np.median([_box_ink(ink, box) for box in boxes]))

    def debris(box: tuple[int, int, int, int]) -> bool:
        at_border = box[0] <= margin or box[1] <= margin or box[2] >= width - margin or box[3] >= height - margin
        in_edge_band = box[3] <= height * edge_band or box[1] >= height * (1 - edge_band)
        return at_border and (_box_ink(ink, box) < median * low or in_edge_band)

    return [box for box in boxes if not debris(box)]


def detect_text_lines_v3(
    image: Image.Image,
    binarization: str = "sauvola",
    *,
    use_dewarp: bool = True,
    use_colour: bool = True,
    use_rules: bool = True,
) -> LineDetection:
    """Estimate line boxes in reading order (detector v3, for scans and phone photos)."""
    from src.inference.page_geometry import (
        Dewarp,
        colour_rule_cleanup,
        estimate_dewarp,
        estimate_skew,
        horizontal_rule_mask,
        rotate_mask,
        rotate_rgb,
        rule_grid,
        rule_rows,
    )

    if binarization not in ("sauvola", "fixed"):
        raise ValueError(f"Unknown binarization: {binarization}")
    rgb_image = image.convert("RGB")
    original_size = rgb_image.size
    scale = min(1.0, WORK_LONG_SIDE / max(original_size))
    if scale < 1.0:
        rgb_image = rgb_image.resize((max(1, round(rgb_image.width * scale)), max(1, round(rgb_image.height * scale))), Image.Resampling.LANCZOS)
    work_size = rgb_image.size
    gray = np.asarray(ImageOps.autocontrast(ImageOps.grayscale(rgb_image)), dtype=np.uint8)
    if min(gray.shape) < 20:
        return LineDetection([], set(), 0.0, "The page image is too small to detect text lines.")
    ink = sauvola_ink(gray, _odd(max(15, max(gray.shape) * 0.02))) if binarization == "sauvola" else gray < FIXED_THRESHOLD
    rgb = np.asarray(rgb_image)

    skew_angle = estimate_skew(ink)
    if skew_angle:
        background = tuple(int(v) for v in np.median(rgb.reshape(-1, 3), axis=0))
        ink = rotate_mask(ink, skew_angle)
        rgb = rotate_rgb(rgb, skew_angle, background)
    rotated_size = (ink.shape[1], ink.shape[0])
    height, width = ink.shape
    ink = remove_long_runs(ink, int(height * 0.3), axis=0)

    dewarp = estimate_dewarp(ink) if use_dewarp else Dewarp(np.zeros(ink.shape))
    ink = dewarp.apply(ink)
    rgb = dewarp.apply(rgb)

    rules = horizontal_rule_mask(ink, max(20, int(width * RULE_MIN_LENGTH_FRACTION)))
    if use_colour:
        ink = colour_rule_cleanup(rgb, ink, rules)
    text_ink = remove_long_runs(ink & ~rules, int(width * 0.3), axis=1)
    dark_ink = drop_faint_ink(rgb, text_ink)
    if float(np.median(rgb.astype(np.float64).mean(axis=2)[~text_ink])) < PHOTO_PAPER_LEVEL:
        # Photos (grey or tinted paper): show-through and shadows would shape
        # the bands, so segment on dark ink only.
        text_ink = dark_ink
    # On white-paper scans faint strokes are real writing: they shape the
    # bands, and dark ink only decides which boxes are ghosts.
    total_ink = int(text_ink.sum())
    if total_ink < max(20, width * height * 0.0002):
        return LineDetection([], set(), 0.0, "No text-like ink was found. Check the scan or draw the line boxes manually.")

    smeared = smear_rows(text_ink, max(3, int(width * 0.02)))
    raw_profile = smeared.sum(axis=1)
    reference = float(np.percentile(raw_profile[raw_profile > 0], 95)) if np.any(raw_profile > 0) else 0.0
    raw_bands = [(a, b) for a, b in _runs(raw_profile > reference * 0.02) if b - a >= 3]
    if not raw_bands:
        return LineDetection([], set(), 0.0, "Ink was found, but no plausible line shapes were detected. Draw the line boxes manually.")

    text_rows = np.flatnonzero(raw_profile > reference * 0.05)
    ruled = rule_grid(rule_rows(rules, 0.12), (int(text_rows[0]), int(text_rows[-1])), height) if use_rules and text_rows.size else None
    if ruled is not None:
        rows, pitch = ruled
        line_bands = ruled_line_bands(raw_profile, rows, pitch)
        mode = "ruled"
        trim = RULED_ROW_TRIM_FRACTION
    else:
        band_heights = [b - a for a, b in raw_bands]
        pitch = estimate_line_pitch(raw_profile, 2.0 * float(np.median(band_heights)))
        if len(raw_bands) >= 3 and float(np.median(band_heights)) < pitch * 0.6:
            centres = [(a + b) / 2 for a, b in raw_bands]
            pitch = min(pitch, float(np.median(np.diff(centres))))
        profile = _smooth(raw_profile, _odd(pitch * 0.25, 1))
        line_bands = []
        for top, bottom in [(a, b) for a, b in _runs(profile > reference * 0.05) if b - a >= 3]:
            line_bands.extend(split_band(profile, top, bottom, pitch))
        mode = "unruled"
        trim = ROW_TRIM_FRACTION

    band_ink = [int(text_ink[top:bottom].sum()) for top, bottom in line_bands]
    band_dark = [int(dark_ink[top:bottom].sum()) for top, bottom in line_bands]
    median_ink = float(np.median(band_ink)) if band_ink else 0.0
    median_dark = float(np.median(band_dark)) if band_dark else 0.0
    boxes: list[tuple[int, int, int, int]] = []
    for (top, bottom), amount, dark in zip(line_bands, band_ink, band_dark):
        if amount < median_ink * 0.03 or dark < median_dark * GHOST_DARK_FRACTION:
            continue
        box = _line_box(smeared, raw_profile, top, bottom, pitch, trim)
        if box is None or box[2] - box[0] < max(8, pitch * 0.3):
            continue
        area = max(1, (box[2] - box[0]) * (box[3] - box[1]))
        if text_ink[box[1]:box[3], box[0]:box[2]].sum() / area > MAX_BOX_INK_DENSITY:
            continue  # solid dark blob: desk, page edge or shadow, not writing
        boxes.append(box)
    boxes = drop_border_debris(deduplicate_boxes(boxes, dark_ink), dark_ink)
    if not boxes:
        return LineDetection([], set(), 0.0, "Ink was found, but no plausible line shapes were detected. Draw the line boxes manually.")

    coverage = ink_coverage(dark_ink, boxes)
    heights = [y1 - y0 for _, y0, _, y1 in boxes]
    median_height = float(np.median(heights))
    gaps = [max(0, boxes[i + 1][1] - boxes[i][3]) for i in range(len(boxes) - 1)]
    paragraph_breaks = {i + 1 for i, gap in enumerate(gaps) if gap >= max(24 * scale, median_height * 2.5)}
    line_height = min(median_height, pitch)
    suspicious = [
        box for box in boxes
        if (box[3] - box[1]) > max(median_height, pitch) * 1.8
        or (box[2] - box[0]) / max(1, box[3] - box[1]) < 1.3
        or _has_two_rows(raw_profile, box[1], box[3], line_height)
    ]
    confidence = max(0.0, min(1.0, coverage * (1 - 0.6 * len(suspicious) / len(boxes))))

    inverse = 1.0 / scale
    original_boxes = []
    for x0, y0, x1, y1 in boxes:
        top, bottom = dewarp.source_rows((x0, y0, x1, y1))
        ux0, uy0, ux1, uy1 = _unrotate_box((x0, max(0, top), x1, min(height, bottom)), skew_angle, work_size, rotated_size)
        original_boxes.append((
            max(0, int(ux0 * inverse)), max(0, int(uy0 * inverse)),
            min(original_size[0], int(np.ceil(ux1 * inverse))), min(original_size[1], int(np.ceil(uy1 * inverse))),
        ))

    if coverage < LOW_COVERAGE:
        message = (
            f"About {100 * (1 - coverage):.0f}% of the ink is outside the detected lines. "
            "Check the page and draw any missing line boxes manually."
        )
    elif suspicious:
        message = (
            f"{len(suspicious)} of {len(boxes)} boxes look like more than one line or an odd shape. "
            "Review them; split or redraw where needed."
        )
    else:
        guide = "ruled-line guides" if mode == "ruled" else "ink projections"
        message = f"Detected {len(boxes)} line(s) using {guide} ({coverage:.0%} of the ink covered). Review the boxes before OCR."

    warnings: list[str] = []
    line_height_px = line_height / scale
    if line_height_px < LOW_RESOLUTION_LINE_HEIGHT:
        warnings.append(
            f"Small text: lines are only about {line_height_px:.0f} px tall, so OCR accuracy may be lower "
            f"(more misread words; it is most accurate at {LOW_RESOLUTION_LINE_HEIGHT}+ px). This is about recognition, not "
            "line detection. For better recognition, use a closer photo or a higher-resolution scan."
        )
    curvature_lines = float(np.abs(dewarp.offsets).max()) / max(pitch, 1.0)
    if abs(skew_angle) > STRAIGHTEN_SKEW_DEGREES or curvature_lines > STRAIGHTEN_CURVATURE_LINES:
        warnings.append(
            f"The page is tilted {skew_angle:+.1f} degrees and its lines bend by up to {curvature_lines:.1f} line spacings. "
            "Straighten the photo first so line boxes fit the writing."
        )
    return LineDetection(
        original_boxes, paragraph_breaks, confidence, message,
        warnings=tuple(warnings), skew_degrees=float(skew_angle), curvature_lines=curvature_lines,
    )



def needs_straightening(detection: LineDetection) -> bool:
    """True when the page is tilted or curved enough that "Straighten photo" should be suggested."""
    return abs(detection.skew_degrees) > STRAIGHTEN_SKEW_DEGREES or detection.curvature_lines > STRAIGHTEN_CURVATURE_LINES


DETECTORS["v3"] = detect_text_lines_v3

# The detector used by the app, page OCR and evaluation defaults.
detect_text_lines = detect_text_lines_v3

# --- Hand-drawn box trimming -------------------------------------------------
# A box drawn by hand in the review app is much looser than a detector box, and
# the recogniser is sensitive to how much blank paper surrounds the writing
# (a loose box around "An apple a day keeps doctor away." read as
# "An angle a day ..."). Trimming a drawn box back to its writing gives the
# model the kind of crop it was trained on. The row profile is read exactly as
# the detector reads one of its bands, so a drawn box and a detected box end up
# cut the same way.

# Margin kept on every side, as a fraction of the trimmed ink height. IAM line
# crops were cut at the writing's bounding box +-10 px, about 10% of a typical
# IAM line height, so this reproduces what the recogniser saw in training.
INK_MARGIN_FRACTION = 0.10
# The band ends where the row ink falls under ROW_TRIM_FRACTION, which clips
# the tips of ascenders and descenders; reach this much further (as a fraction
# of the band height) for any ink beyond it. The limit is what keeps a photo's
# ink baseline, present in every row, from undoing the trim.
BOX_TIP_REACH = 0.25
# Below this size there is nothing to measure; the box is used as drawn.
MIN_TRIM_BOX_SIDE = 20


def _ink_band(profile: np.ndarray, peak: float, centre: float) -> tuple[int, int]:
    """The rows of the one line the box is drawn around.

    Bands are cut where the row ink falls under ``ROW_TRIM_FRACTION`` of the
    busiest row, as the detector cuts one of its own bands. The band the box is
    centred on wins: the user aims a box at a line, and a neighbouring line
    caught at the edge of the box may well carry more ink than a short line. If
    the centre falls in a gap, the nearest band wins, weighted by its ink, so
    that an off-centre box lands on the writing rather than on a descender tail
    or a speck.
    """
    bands = _runs(profile >= max(1.0, peak * ROW_TRIM_FRACTION))
    if not bands:
        return 0, len(profile)
    centred = [band for band in bands if band[0] <= centre < band[1]]
    top, bottom = centred[0] if centred else max(
        bands,
        key=lambda band: float(profile[band[0]:band[1]].sum()) / (1 + min(abs(band[0] - centre), abs(band[1] - centre))),
    )
    reach = max(1, int(round((bottom - top) * BOX_TIP_REACH)))
    limit = max(0, top - reach)
    while top > limit and profile[top - 1] > 0:
        top -= 1
    limit = min(len(profile), bottom + reach)
    while bottom < limit and profile[bottom] > 0:
        bottom += 1
    return int(top), int(bottom)


def trim_box_to_ink(
    image: Image.Image,
    box: tuple[int, int, int, int],
    margin: float = INK_MARGIN_FRACTION,
) -> tuple[int, int, int, int]:
    """Shrink a hand-drawn line box to the writing inside it plus a standard margin.

    Ruled lines and show-through inside the box are ignored, so blank ruled
    paper above and below the writing is trimmed away. The margin may reach a
    little outside the drawn box (never outside the page). The box is returned
    unchanged when it is tiny or when no ink is found in it.
    """
    width, height = image.size
    x0, y0, x1, y1 = (max(0, min(width, box[0])), max(0, min(height, box[1])),
                      max(0, min(width, box[2])), max(0, min(height, box[3])))
    if x1 - x0 < MIN_TRIM_BOX_SIDE or y1 - y0 < MIN_TRIM_BOX_SIDE:
        return box
    region = image.convert("RGB").crop((x0, y0, x1, y1))
    rgb = np.asarray(region)
    gray = np.asarray(ImageOps.autocontrast(ImageOps.grayscale(region)), dtype=np.uint8)
    box_height, box_width = gray.shape
    ink = sauvola_ink(gray, _odd(max(15, max(gray.shape) * 0.02)))
    # Ruled lines run across the whole box and would own the row profile;
    # writing never does. Vertical rules are left alone: a letter stem is as
    # tall as a tight box, so there is no safe length rule for them, and the
    # band threshold below ignores the little ink they add to each row.
    ink = remove_long_runs(ink, int(box_width * 0.5), axis=1)
    ink = drop_faint_ink(rgb, ink)
    if int(ink.sum()) < max(10, int(box_width * box_height * 0.0002)):
        return box

    smeared = smear_rows(ink, max(3, int(box_width * 0.02)))
    profile = smeared.sum(axis=1)
    peak = float(profile.max())
    if peak <= 0:
        return box
    top, bottom = _ink_band(profile, peak, (y1 - y0) / 2)
    ink_height = bottom - top
    columns = smeared[top:bottom].sum(axis=0)
    total = float(columns.sum())
    keep = [
        (start, end) for start, end in _runs(columns > 0)
        if columns[start:end].sum() >= total * 0.01 or end - start >= ink_height * 0.5
    ]
    if not keep:
        return box
    left, right = keep[0][0], keep[-1][1]

    pad = max(2, int(round(ink_height * margin)))
    return (
        max(0, x0 + left - pad), max(0, y0 + top - pad),
        min(width, x0 + right + pad), min(height, y0 + bottom + pad),
    )
