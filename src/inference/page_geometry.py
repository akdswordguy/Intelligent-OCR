"""Page geometry for phone photos: fine deskew, strip dewarp and ruled-line detection.

Everything works on boolean ink masks (True = ink) in pure numpy, so no
model or OpenCV is needed. Coordinates follow numpy: ``mask[y, x]``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image


def rotate_mask(mask: np.ndarray, angle: float) -> np.ndarray:
    """Rotate a boolean mask counter-clockwise by ``angle`` degrees, expanding the canvas with no ink."""
    if not angle:
        return mask
    image = Image.fromarray(mask.astype(np.uint8) * 255)
    return np.asarray(image.rotate(angle, resample=Image.Resampling.NEAREST, expand=True, fillcolor=0)) > 127


def rotate_rgb(rgb: np.ndarray, angle: float, fill: tuple[int, int, int]) -> np.ndarray:
    if not angle:
        return rgb
    image = Image.fromarray(rgb.astype(np.uint8))
    return np.asarray(image.rotate(angle, resample=Image.Resampling.BILINEAR, expand=True, fillcolor=fill))


def estimate_skew(ink: np.ndarray, max_angle: float = 8.0) -> float:
    """Skew in degrees that maximizes the horizontal projection: whole degrees, then 0.25 degree refinement."""
    image = Image.fromarray(ink.astype(np.uint8) * 255)
    image.thumbnail((600, 600), Image.Resampling.BOX)
    sample = np.asarray(image) > 40
    if sample.sum() < 50:
        return 0.0

    def score(angle: float) -> float:
        counts = rotate_mask(sample, angle).sum(axis=1).astype(np.float64)
        return float(np.square(counts).sum())

    baseline = score(0.0)
    coarse = max((score(float(a)), float(a)) for a in np.arange(-max_angle, max_angle + 1))
    best_score, best_angle = coarse
    for angle in np.arange(best_angle - 0.75, best_angle + 0.76, 0.25):
        candidate = score(float(angle))
        if candidate > best_score:
            best_score, best_angle = candidate, float(angle)
    return round(best_angle, 2) if best_score > baseline * 1.01 else 0.0


def _shift_between(reference: np.ndarray, profile: np.ndarray, max_shift: int) -> float:
    """Vertical shift (rows) that best aligns ``profile`` to ``reference``; 0 when the match is weak."""
    a = reference - reference.mean()
    b = profile - profile.mean()
    if not a.any() or not b.any():
        return 0.0
    scores = [float(np.dot(a[max(0, -s):len(a) - max(0, s)], b[max(0, s):len(b) - max(0, -s)])) for s in range(-max_shift, max_shift + 1)]
    best = int(np.argmax(scores))
    zero = scores[max_shift]
    if scores[best] <= 0 or (zero > 0 and scores[best] < zero * 1.02):
        return 0.0
    return float(best - max_shift)


@dataclass(frozen=True)
class Dewarp:
    """Row offset field: ``dewarped[y, x] = source[y + offsets[y, x], x]``."""

    offsets: np.ndarray

    def apply(self, mask: np.ndarray) -> np.ndarray:
        height, width = mask.shape[:2]
        rows = np.clip(np.rint(np.arange(height)[:, None] + self.offsets), 0, height - 1).astype(np.int64)
        columns = np.broadcast_to(np.arange(width), (height, width))
        return mask[rows, columns]

    def source_rows(self, box: tuple[int, int, int, int]) -> tuple[int, int]:
        """Top and bottom source rows covered by a dewarped box (offsets taken over its columns)."""
        x0, y0, x1, y1 = box
        height = self.offsets.shape[0]
        top = y0 + float(self.offsets[min(y0, height - 1), x0:x1].min())
        bottom = y1 + float(self.offsets[min(max(y1 - 1, 0), height - 1), x0:x1].max())
        return int(np.floor(top)), int(np.ceil(bottom))


def estimate_dewarp(ink: np.ndarray, strips: int = 12, tiles: int = 3, max_shift_fraction: float = 0.03) -> Dewarp:
    """Estimate a smooth vertical offset field from neighbouring-strip profile alignment.

    Corrects residual tilt, page curl and mild perspective: each vertical strip
    is aligned to its neighbour within each horizontal tile, chained outward
    from the centre strip, then interpolated over the page.
    """
    height, width = ink.shape
    if width < strips * 8 or height < tiles * 40:
        return Dewarp(np.zeros((height, width)))
    max_shift = max(2, int(height * max_shift_fraction / tiles * 2))
    x_edges = np.linspace(0, width, strips + 1).astype(int)
    y_edges = np.linspace(0, height, tiles + 1).astype(int)
    grid = np.zeros((tiles, strips))
    centre = strips // 2
    for t in range(tiles):
        rows = slice(y_edges[t], y_edges[t + 1])
        profiles = [ink[rows, x_edges[i]:x_edges[i + 1]].sum(axis=1).astype(np.float64) for i in range(strips)]
        for i in range(centre + 1, strips):
            grid[t, i] = grid[t, i - 1] + _shift_between(profiles[i - 1], profiles[i], max_shift)
        for i in range(centre - 1, -1, -1):
            grid[t, i] = grid[t, i + 1] + _shift_between(profiles[i + 1], profiles[i], max_shift)
    # Smooth along x so one weak strip match cannot create a kink.
    padded = np.pad(grid, ((0, 0), (1, 1)), mode="edge")
    grid = (padded[:, :-2] + padded[:, 1:-1] + padded[:, 2:]) / 3
    x_centres = (x_edges[:-1] + x_edges[1:]) / 2
    y_centres = (y_edges[:-1] + y_edges[1:]) / 2
    per_tile = np.stack([np.interp(np.arange(width), x_centres, grid[t]) for t in range(tiles)])
    offsets = np.stack([np.interp(np.arange(height), y_centres, per_tile[:, x]) for x in range(width)], axis=1)
    return Dewarp(offsets)


def horizontal_rule_mask(ink: np.ndarray, min_length: int, drift: int = 1) -> np.ndarray:
    """Ink pixels on long, thin, near-horizontal strokes (ruled lines, underlines).

    The mask is dilated vertically by ``drift`` rows before measuring runs, so a
    rule that wanders by a pixel or two along its length still counts as one run.
    """
    dilated = ink.copy()
    for step in range(1, drift + 1):
        dilated[step:] |= ink[:-step]
        dilated[:-step] |= ink[step:]
    padded = np.pad(dilated, ((0, 0), (1, 1))).astype(np.int8)
    edges = np.diff(padded, axis=1)
    long_runs = np.zeros_like(ink)
    start_rows, start_cols = np.nonzero(edges == 1)
    _end_rows, end_cols = np.nonzero(edges == -1)
    for row, start, end in zip(start_rows, start_cols, end_cols):
        if end - start >= min_length:
            long_runs[row, start:end] = True
    # Keep only thin structures: a rule row has little ink directly above and below its band.
    return long_runs & ink


def rule_rows(rule_mask: np.ndarray, min_fraction: float = 0.2) -> list[int]:
    """Centre rows of detected horizontal rules (rows whose rule ink spans enough of the width)."""
    counts = rule_mask.sum(axis=1)
    active = counts >= rule_mask.shape[1] * min_fraction
    padded = np.pad(active.astype(np.int8), 1)
    edges = np.diff(padded)
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return [int((s + e - 1) // 2) for s, e in zip(starts, ends)]


def colour_rule_cleanup(rgb: np.ndarray, ink: np.ndarray, rule_mask: np.ndarray, min_separation: float = 40.0) -> np.ndarray:
    """Remove ink pixels whose colour matches the ruled lines, when rules and text differ in colour.

    Returns the cleaned ink mask; unchanged when there are too few rule pixels
    or the rule and text colours are not clearly separable (e.g. grey scans).
    """
    text = ink & ~rule_mask
    if rule_mask.sum() < 200 or text.sum() < 200:
        return ink
    values = rgb.astype(np.float64)
    rule_colour = np.median(values[rule_mask], axis=0)
    text_colour = np.median(values[text], axis=0)
    separation = float(np.linalg.norm(rule_colour - text_colour))
    if separation < min_separation:
        return ink
    to_rule = np.linalg.norm(values - rule_colour, axis=2)
    to_text = np.linalg.norm(values - text_colour, axis=2)
    return ink & ~((to_rule < to_text) & (to_rule < separation * 0.6))


def rule_spacing(gaps: np.ndarray, tolerance: float = 0.25, min_fit: float = 0.8) -> float | None:
    """Largest spacing that explains most rule gaps as small whole multiples of it.

    Faint ruling is often detected only every second or third rule, so the
    median gap can be a multiple of the true spacing.
    """
    gaps = gaps[(gaps > 0)].astype(np.float64)
    if gaps.size < 2:
        return None
    median = np.median(gaps)
    # Ignore double detections of one rule and jumps over unruled regions (headers).
    gaps = gaps[(gaps >= median * 0.5) & (gaps <= median * 6)]
    if gaps.size < 2:
        return None
    candidates = sorted({g / k for g in gaps for k in (1, 2, 3, 4) if g / k >= 6}, reverse=True)
    for candidate in candidates:
        multiples = np.round(gaps / candidate)
        fits = (multiples >= 1) & (multiples <= 4) & (np.abs(gaps - multiples * candidate) <= candidate * tolerance * 0.6)
        if fits.mean() >= min_fit:
            matched = fits & (multiples == 1)
            return float(np.median(gaps[matched])) if matched.any() else candidate
    return None


def rule_grid(rows: list[int], text_extent: tuple[int, int] | None = None, height: int | None = None,
              min_rules: int = 4, tolerance: float = 0.25, min_observed: float = 0.25) -> tuple[list[int], float] | None:
    """Fit an evenly spaced ruling to detected rule rows.

    The core is the longest run of detected rules one spacing apart. The grid
    then extends outward one spacing at a time, snapping to a detected rule
    when one is close and interpolating rules hidden under writing otherwise,
    over the text extent. Off-grid rows (box edges, page borders) never enter.
    Returns ``(grid_rows, spacing)`` or None when the page is not ruled.
    """
    if len(rows) < min_rules:
        return None
    spacing = rule_spacing(np.diff(sorted(rows)), tolerance)
    if spacing is None or spacing < 6:
        return None
    deduped: list[int] = []
    for row in sorted(rows):
        if deduped and row - deduped[-1] < spacing * 0.3:
            continue
        deduped.append(row)

    best: tuple[int, int] = (0, 0)
    start = 0
    for index in range(1, len(deduped) + 1):
        if index == len(deduped) or abs(deduped[index] - deduped[index - 1] - spacing) > spacing * tolerance:
            if index - start > best[1] - best[0]:
                best = (start, index)
            start = index
    core = deduped[best[0]:best[1]]
    if len(core) < min_rules:
        return None
    local = float(np.median(np.diff(core)))
    observed = np.array(deduped)
    top_limit, bottom_limit = (core[0], core[-1]) if text_extent is None else text_extent
    floor = 0 if height is None else 0
    ceiling = height if height is not None else bottom_limit + local

    def snap(position: float) -> int:
        nearest = observed[np.argmin(np.abs(observed - position))]
        return int(nearest) if abs(nearest - position) <= local * 0.2 else int(round(position))

    grid = list(core)
    while grid[-1] + local <= min(ceiling, bottom_limit + local):
        grid.append(snap(grid[-1] + local))
    while grid[0] - local >= max(floor, top_limit - local):
        grid.insert(0, snap(grid[0] - local))
    hits = sum(bool(np.any(np.abs(observed - row) <= local * 0.2)) for row in grid)
    if hits < len(grid) * min_observed:
        return None
    return grid, local


@dataclass(frozen=True)
class Rectification:
    angle: float
    dewarp_offsets: np.ndarray  # at working scale
    scale: float


def rectify_page(image: Image.Image, work_long_side: int = 1800) -> tuple[Image.Image, Rectification]:
    """Straighten a phone photo: deskew and strip-dewarp at full resolution.

    Line boxes found on the returned image are axis-aligned with the writing,
    which a rectangle around a tilted or curved line in the original photo
    cannot be. The output is the same kind of image the app shows and crops.
    """
    from src.inference.line_detection import _odd, remove_long_runs, sauvola_ink
    from PIL import ImageOps

    rgb = image.convert("RGB")
    scale = min(1.0, work_long_side / max(rgb.size))
    small = rgb.resize((max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale))), Image.Resampling.LANCZOS) if scale < 1 else rgb
    gray = np.asarray(ImageOps.autocontrast(ImageOps.grayscale(small)), dtype=np.uint8)
    ink = sauvola_ink(gray, _odd(max(15, max(gray.shape) * 0.02)))
    angle = estimate_skew(ink)
    ink = rotate_mask(ink, angle)
    ink = remove_long_runs(ink, int(ink.shape[0] * 0.3), axis=0)
    dewarp = estimate_dewarp(ink)

    full = np.asarray(rgb)
    background = tuple(int(v) for v in np.median(full.reshape(-1, 3)[:: max(1, full.size // 3 // 200000)], axis=0))
    full = rotate_rgb(full, angle, background)
    height, width = full.shape[:2]
    small_offsets = dewarp.offsets
    if np.abs(small_offsets).max() >= 0.5:
        # Resize the offset field to full resolution and scale its values.
        field = Image.fromarray(small_offsets.astype(np.float32), mode="F").resize((width, height), Image.Resampling.BILINEAR)
        full = Dewarp(np.asarray(field) / scale).apply(full)
    return Image.fromarray(full), Rectification(angle, small_offsets, scale)
