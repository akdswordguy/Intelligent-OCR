"""Audit visual feature distributions for one IAM page without running OCR or Heron."""

from __future__ import annotations

import csv
import math
import sys
import xml.etree.ElementTree as ET
from collections import deque
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image, ImageDraw


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PAGE_PATH = PROJECT_ROOT / "data" / "raw" / "iam" / "archive" / "data" / "001" / "a01-000x.png"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "debug"
CSV_PATH = OUTPUT_DIR / "modality_feature_audit.csv"
IMAGE_PATH = OUTPUT_DIR / "modality_feature_audit.png"

# These are the six Heron detections already observed for this page. Heron is
# deliberately not loaded or called by this diagnostic.
HERON_REGIONS = [
    ("text", 0.9455, (335.84, 388.32, 2120.28, 582.26)),
    ("page_header", 0.8938, (338.17, 226.54, 892.41, 277.89)),
    ("page_header", 0.8746, (1867.44, 231.73, 2112.20, 280.49)),
    ("page_footer", 0.7814, (341.28, 2819.95, 477.90, 2857.95)),
    ("text", 0.7781, (363.56, 741.41, 2050.29, 1785.91)),
    ("picture", 0.7179, (363.56, 741.41, 2050.29, 1785.91)),
]

OVERLAP_HANDWRITTEN_THRESHOLD = 0.50
OVERLAP_NON_HANDWRITTEN_THRESHOLD = 0.05


def _load_page_metadata(page_path: Path) -> tuple[Image.Image, ET.Element]:
    with Image.open(page_path) as source:
        image = source.convert("RGB")
        description = source.info.get("Description")
    if not description:
        raise ValueError(f"IAM Description metadata is missing: {page_path}")
    return image, ET.fromstring(description)


def _reconstruct_line_regions(root: ET.Element, image_size: tuple[int, int]) -> list[tuple[str, tuple[int, int, int, int]]]:
    page_width, page_height = image_size
    regions: list[tuple[str, tuple[int, int, int, int]]] = []
    for line in root.findall("./handwritten-part/line"):
        components = line.findall(".//cmp")
        if not components:
            continue

        # Match scripts/prepare_iam.py exactly: component union plus 10 pixels.
        x0 = max(0, min(int(component.attrib["x"]) for component in components) - 10)
        y0 = max(0, min(int(component.attrib["y"]) for component in components) - 10)
        x1 = min(page_width, max(int(component.attrib["x"]) + int(component.attrib["width"]) for component in components) + 10)
        y1 = min(page_height, max(int(component.attrib["y"]) + int(component.attrib["height"]) for component in components) + 10)
        regions.append((line.attrib["id"], (x0, y0, x1, y1)))
    return regions


def _area(bbox: tuple[float, float, float, float]) -> float:
    x0, y0, x1, y1 = bbox
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def _intersection(first: tuple[float, float, float, float], second: tuple[float, float, float, float]) -> tuple[float, float, float, float] | None:
    x0 = max(first[0], second[0])
    y0 = max(first[1], second[1])
    x1 = min(first[2], second[2])
    y1 = min(first[3], second[3])
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def _union_area(regions: list[tuple[int, int, int, int]]) -> float:
    if not regions:
        return 0.0
    x0 = min(region[0] for region in regions)
    y0 = min(region[1] for region in regions)
    x1 = max(region[2] for region in regions)
    y1 = max(region[3] for region in regions)
    scale = 4
    mask = np.zeros((max(1, (y1 - y0) * scale), max(1, (x1 - x0) * scale)), dtype=bool)
    for rx0, ry0, rx1, ry1 in regions:
        mask[(ry0 - y0) * scale:(ry1 - y0) * scale, (rx0 - x0) * scale:(rx1 - x0) * scale] = True
    return float(mask.sum()) / (scale * scale)


def _overlap_ratio(bbox: tuple[float, float, float, float], line_regions: list[tuple[int, int, int, int]]) -> float:
    if not line_regions or _area(bbox) == 0:
        return 0.0
    intersections = [_intersection(bbox, tuple(float(value) for value in region)) for region in line_regions]
    clipped = [tuple(int(round(value)) for value in region) for region in intersections if region is not None]
    return min(1.0, _union_area(clipped) / _area(bbox)) if clipped else 0.0


def _overlap_classification(overlap_ratio: float) -> str:
    if overlap_ratio >= OVERLAP_HANDWRITTEN_THRESHOLD:
        return "handwritten-overlap"
    if overlap_ratio <= OVERLAP_NON_HANDWRITTEN_THRESHOLD:
        return "non-handwritten"
    return "ambiguous"


def _connected_components(binary: np.ndarray) -> list[int]:
    visited = np.zeros(binary.shape, dtype=bool)
    sizes: list[int] = []
    height, width = binary.shape
    for y in range(height):
        for x in range(width):
            if not binary[y, x] or visited[y, x]:
                continue
            queue = deque([(y, x)])
            visited[y, x] = True
            size = 0
            while queue:
                current_y, current_x = queue.popleft()
                size += 1
                for offset_y in (-1, 0, 1):
                    for offset_x in (-1, 0, 1):
                        if offset_y == 0 and offset_x == 0:
                            continue
                        next_y = current_y + offset_y
                        next_x = current_x + offset_x
                        if 0 <= next_y < height and 0 <= next_x < width and binary[next_y, next_x] and not visited[next_y, next_x]:
                            visited[next_y, next_x] = True
                            queue.append((next_y, next_x))
            sizes.append(size)
    return sizes


def _safe_mean(values: np.ndarray) -> float:
    return float(values.mean()) if values.size else 0.0


def _safe_std(values: np.ndarray) -> float:
    return float(values.std()) if values.size else 0.0


def _spacing_stats(values: np.ndarray) -> tuple[float, float]:
    active = np.flatnonzero(values > 0)
    gaps = np.diff(active) if active.size > 1 else np.array([], dtype=np.int32)
    return _safe_mean(gaps), _safe_std(gaps)


def _features(image: Image.Image) -> dict[str, float]:
    grayscale = np.asarray(image.convert("L"), dtype=np.uint8)
    foreground = grayscale < 200
    height, width = grayscale.shape
    horizontal = foreground.sum(axis=1).astype(np.float64)
    vertical = foreground.sum(axis=0).astype(np.float64)
    components = _connected_components(foreground)
    component_array = np.asarray(components, dtype=np.float64)
    edge_x = np.abs(np.diff(grayscale.astype(np.int16), axis=1)) > 20
    edge_y = np.abs(np.diff(grayscale.astype(np.int16), axis=0)) > 20
    horizontal_gap_mean, horizontal_gap_std = _spacing_stats(horizontal)
    vertical_gap_mean, vertical_gap_std = _spacing_stats(vertical)

    return {
        "width": float(width),
        "height": float(height),
        "ink_density": float(foreground.mean()),
        "horizontal_projection_mean": _safe_mean(horizontal),
        "horizontal_projection_std": _safe_std(horizontal),
        "horizontal_projection_max": float(horizontal.max()) if horizontal.size else 0.0,
        "vertical_projection_mean": _safe_mean(vertical),
        "vertical_projection_std": _safe_std(vertical),
        "vertical_projection_max": float(vertical.max()) if vertical.size else 0.0,
        "connected_component_count": float(len(components)),
        "component_size_mean": _safe_mean(component_array),
        "component_size_median": float(median(components)) if components else 0.0,
        "component_size_std": _safe_std(component_array),
        "largest_component": float(component_array.max()) if component_array.size else 0.0,
        "edge_density": float((edge_x.sum() + edge_y.sum()) / max(1, edge_x.size + edge_y.size)),
        "horizontal_gap_mean": horizontal_gap_mean,
        "horizontal_gap_std": horizontal_gap_std,
        "vertical_gap_mean": vertical_gap_mean,
        "vertical_gap_std": vertical_gap_std,
    }


def _row(source_type: str, region_id: str, image: Image.Image, bbox: tuple[float, float, float, float], category: str = "", confidence: float | None = None, overlap_ratio: float | None = None, overlap_classification: str = "") -> dict[str, object]:
    row: dict[str, object] = {
        "source_type": source_type,
        "region_id": region_id,
        "heron_category": category,
        "heron_confidence": "" if confidence is None else confidence,
        "bbox": tuple(round(value, 2) for value in bbox),
        "handwritten_overlap_ratio": "" if overlap_ratio is None else round(overlap_ratio, 6),
        "overlap_classification": overlap_classification,
    }
    row.update(_features(image))
    return row


def _write_csv(rows: list[dict[str, object]]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_visualization(image: Image.Image, line_regions: list[tuple[str, tuple[int, int, int, int]]]) -> None:
    output = image.copy()
    draw = ImageDraw.Draw(output)
    for index, (line_id, bbox) in enumerate(line_regions, start=1):
        draw.rectangle(bbox, outline=(30, 220, 70), width=4)
        draw.text((bbox[0] + 4, max(0, bbox[1] - 18)), f"IAM {index}: {line_id}", fill=(30, 220, 70))
    for index, (category, confidence, bbox) in enumerate(HERON_REGIONS, start=1):
        integer_bbox = tuple(int(round(value)) for value in bbox)
        draw.rectangle(integer_bbox, outline=(255, 45, 45), width=5)
        draw.text((integer_bbox[0] + 5, integer_bbox[1] + 5), f"H{index}: {category} {confidence:.4f}", fill=(255, 45, 45))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output.save(IMAGE_PATH)


def main() -> None:
    page, root = _load_page_metadata(PAGE_PATH)
    line_regions = _reconstruct_line_regions(root, page.size)
    rows: list[dict[str, object]] = []

    for index, (category, confidence, bbox) in enumerate(HERON_REGIONS, start=1):
        crop_box = tuple(int(round(value)) for value in bbox)
        crop = page.crop(crop_box)
        overlap_ratio = _overlap_ratio(bbox, [region for _, region in line_regions])
        rows.append(_row("heron_region", f"heron-{index}", crop, bbox, category, confidence, overlap_ratio, _overlap_classification(overlap_ratio)))

    for line_id, bbox in line_regions:
        rows.append(_row("iam_handwritten_line", line_id, page.crop(bbox), tuple(float(value) for value in bbox), overlap_ratio=1.0, overlap_classification="handwritten-ground-truth"))

    _write_csv(rows)
    _write_visualization(page, line_regions)
    print("Modality feature audit complete")
    print(f"Page: {PAGE_PATH}")
    print(f"Heron regions analyzed: {len(HERON_REGIONS)}")
    print(f"IAM handwritten lines analyzed: {len(line_regions)}")
    print(f"CSV: {CSV_PATH}")
    print(f"Visualization: {IMAGE_PATH}")


if __name__ == "__main__":
    main()