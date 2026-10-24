"""Compare normalized visual features for IAM handwriting and printed windows."""

from __future__ import annotations

import csv
import math
import xml.etree.ElementTree as ET
from collections import deque
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PAGE_PATH = PROJECT_ROOT / "data" / "raw" / "iam" / "archive" / "data" / "001" / "a01-000x.png"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "debug"
CSV_PATH = OUTPUT_DIR / "normalized_modality_features.csv"
PLOT_PATH = OUTPUT_DIR / "normalized_modality_features.png"

# These are the already-observed Heron boxes. This script intentionally does
# not import or run Heron again.
PRINTED_ARTICLE_BBOX = (335.84, 388.32, 2120.28, 582.26)
PRINTED_HEADER_BBOXES = [
    (338.17, 226.54, 892.41, 277.89),
    (1867.44, 231.73, 2112.20, 280.49),
]
PRINTED_FOOTER_BBOX = (341.28, 2819.95, 477.90, 2857.95)

FOREGROUND_THRESHOLD = 200
EDGE_THRESHOLD = 20
NEIGHBORHOOD_RADIUS = 1


def _load_page_and_xml() -> tuple[Image.Image, ET.Element]:
    with Image.open(PAGE_PATH) as source:
        image = source.convert("RGB")
        description = source.info.get("Description")
    if not description:
        raise ValueError(f"IAM Description metadata is missing: {PAGE_PATH}")
    return image, ET.fromstring(description)


def _line_regions(root: ET.Element, image_size: tuple[int, int]) -> list[tuple[str, tuple[int, int, int, int]]]:
    page_width, page_height = image_size
    regions: list[tuple[str, tuple[int, int, int, int]]] = []
    for line in root.findall("./handwritten-part/line"):
        components = line.findall(".//cmp")
        if not components:
            continue

        # Keep the exact component-union plus 10-pixel convention from
        # scripts/prepare_iam.py and the first audit.
        x0 = max(0, min(int(component.attrib["x"]) for component in components) - 10)
        y0 = max(0, min(int(component.attrib["y"]) for component in components) - 10)
        x1 = min(page_width, max(int(component.attrib["x"]) + int(component.attrib["width"]) for component in components) + 10)
        y1 = min(page_height, max(int(component.attrib["y"]) + int(component.attrib["height"]) for component in components) + 10)
        regions.append((line.attrib["id"], (x0, y0, x1, y1)))
    return regions


def _rounded_box(box: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    return tuple(int(round(value)) for value in box)


def _article_windows(article_box: tuple[float, float, float, float], target_height: int) -> list[tuple[str, tuple[int, int, int, int]]]:
    x0, y0, x1, y1 = _rounded_box(article_box)
    height = y1 - y0
    window_height = min(target_height, height)
    if window_height <= 0:
        return []
    if height <= window_height:
        return [("printed-article-01", (x0, y0, x1, y1))]

    # Use a half-window stride. This gives multiple comparable samples while
    # retaining the full article width and recording the actual dimensions.
    stride = max(1, window_height // 2)
    starts = list(range(y0, y1 - window_height + 1, stride))
    final_start = y1 - window_height
    if final_start not in starts:
        starts.append(final_start)
    return [(f"printed-article-{index:02d}", (x0, start, x1, start + window_height)) for index, start in enumerate(starts, start=1)]


def _connected_component_sizes(binary: np.ndarray) -> list[int]:
    visited = np.zeros(binary.shape, dtype=bool)
    height, width = binary.shape
    sizes: list[int] = []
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


def _normalized_gap_stats(projection: np.ndarray, dimension: int) -> tuple[float, float, float]:
    active_positions = np.flatnonzero(projection > 0)
    if active_positions.size < 2 or dimension <= 0:
        return 0.0, 0.0, 0.0
    gaps = np.diff(active_positions).astype(np.float64)
    normalized = gaps / dimension
    return float(normalized.mean()), float(np.median(normalized)), float(normalized.std())


def _features(image: Image.Image) -> dict[str, float]:
    grayscale = np.asarray(image.convert("L"), dtype=np.uint8)
    foreground = grayscale < FOREGROUND_THRESHOLD
    height, width = grayscale.shape
    area = max(1, height * width)

    horizontal_counts = foreground.sum(axis=1).astype(np.float64)
    vertical_counts = foreground.sum(axis=0).astype(np.float64)
    horizontal_profile = horizontal_counts / max(1, width)
    vertical_profile = vertical_counts / max(1, height)

    component_sizes = np.asarray(_connected_component_sizes(foreground), dtype=np.float64)
    normalized_component_sizes = component_sizes / area if component_sizes.size else component_sizes
    edge_x = np.abs(np.diff(grayscale.astype(np.int16), axis=1)) > EDGE_THRESHOLD
    edge_y = np.abs(np.diff(grayscale.astype(np.int16), axis=0)) > EDGE_THRESHOLD
    horizontal_gap_mean, horizontal_gap_median, horizontal_gap_std = _normalized_gap_stats(horizontal_counts, height)
    vertical_gap_mean, vertical_gap_median, vertical_gap_std = _normalized_gap_stats(vertical_counts, width)

    return {
        "ink_density": float(foreground.mean()),
        "horizontal_projection_mean_normalized": _safe_mean(horizontal_profile),
        "horizontal_projection_std_normalized": _safe_std(horizontal_profile),
        "horizontal_projection_max_normalized": float(horizontal_profile.max()) if horizontal_profile.size else 0.0,
        "vertical_projection_mean_normalized": _safe_mean(vertical_profile),
        "vertical_projection_std_normalized": _safe_std(vertical_profile),
        "vertical_projection_max_normalized": float(vertical_profile.max()) if vertical_profile.size else 0.0,
        "connected_component_count": float(component_sizes.size),
        "connected_component_density_per_1000px": float(component_sizes.size / area * 1000),
        "component_size_mean_fraction": _safe_mean(normalized_component_sizes),
        "component_size_median_fraction": float(np.median(normalized_component_sizes)) if normalized_component_sizes.size else 0.0,
        "component_size_std_fraction": _safe_std(normalized_component_sizes),
        "largest_component_fraction": float(normalized_component_sizes.max()) if normalized_component_sizes.size else 0.0,
        "edge_density": float((edge_x.sum() + edge_y.sum()) / max(1, edge_x.size + edge_y.size)),
        "horizontal_gap_mean_normalized": horizontal_gap_mean,
        "horizontal_gap_median_normalized": horizontal_gap_median,
        "horizontal_gap_std_normalized": horizontal_gap_std,
        "vertical_gap_mean_normalized": vertical_gap_mean,
        "vertical_gap_median_normalized": vertical_gap_median,
        "vertical_gap_std_normalized": vertical_gap_std,
    }


def _make_row(source_type: str, sample_id: str, bbox: tuple[int, int, int, int], image: Image.Image) -> dict[str, object]:
    x0, y0, x1, y1 = bbox
    row: dict[str, object] = {
        "sample_id": sample_id,
        "source_type": source_type,
        "bbox": f"({x0}, {y0}, {x1}, {y1})",
        "width": x1 - x0,
        "height": y1 - y0,
    }
    row.update(_features(image))
    return row


def _write_csv(rows: list[dict[str, object]]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _numeric_feature_names(rows: list[dict[str, object]]) -> list[str]:
    excluded = {"sample_id", "source_type", "bbox", "width", "height"}
    return [key for key in rows[0] if key not in excluded]


def _print_summary(rows: list[dict[str, object]]) -> None:
    categories = ["handwritten_line", "printed_article_window", "printed_header_window", "printed_footer_window"]
    features = _numeric_feature_names(rows)
    print("Normalized modality feature summary")
    print(f"Handwritten samples: {sum(row['source_type'] == 'handwritten_line' for row in rows)}")
    print(f"Printed article samples: {sum(row['source_type'] == 'printed_article_window' for row in rows)}")
    print(f"Header samples: {sum(row['source_type'] == 'printed_header_window' for row in rows)}")
    print(f"Footer samples: {sum(row['source_type'] == 'printed_footer_window' for row in rows)}")
    print()

    for category in categories:
        category_rows = [row for row in rows if row["source_type"] == category]
        if not category_rows:
            continue
        widths = [float(row["width"]) for row in category_rows]
        heights = [float(row["height"]) for row in category_rows]
        print(f"{category} median crop width/height: {median(widths):.1f} x {median(heights):.1f}")
        for feature in features:
            values = np.asarray([float(row[feature]) for row in category_rows], dtype=np.float64)
            print(f"  {feature}: mean={values.mean():.6f}, median={np.median(values):.6f}")
        print()


def _write_plot(rows: list[dict[str, object]]) -> None:
    plot_features = [
        "ink_density",
        "edge_density",
        "connected_component_density_per_1000px",
        "horizontal_projection_std_normalized",
        "vertical_projection_std_normalized",
        "vertical_gap_std_normalized",
    ]
    categories = ["handwritten_line", "printed_article_window", "printed_header_window", "printed_footer_window"]
    colors = {
        "handwritten_line": "#2a9d8f",
        "printed_article_window": "#e76f51",
        "printed_header_window": "#457b9d",
        "printed_footer_window": "#f4a261",
    }

    figure, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    for axis, feature in zip(axes.flat, plot_features):
        values = []
        labels = []
        box_colors = []
        for category in categories:
            category_values = [float(row[feature]) for row in rows if row["source_type"] == category]
            if not category_values:
                continue
            values.append(category_values)
            labels.append(category.replace("_", "\n"))
            box_colors.append(colors[category])
        boxes = axis.boxplot(values, patch_artist=True, tick_labels=labels, showmeans=True)
        for box, color in zip(boxes["boxes"], box_colors):
            box.set_facecolor(color)
            box.set_alpha(0.65)
        axis.set_title(feature.replace("_", " "))
        axis.tick_params(axis="x", labelrotation=20, labelsize=8)
        axis.grid(axis="y", alpha=0.25)

    figure.suptitle("Normalized modality feature comparison on one IAM page")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(PLOT_PATH, dpi=160)
    plt.close(figure)


def main() -> None:
    page, root = _load_page_and_xml()
    handwritten_regions = _line_regions(root, page.size)
    if not handwritten_regions:
        raise ValueError("No IAM handwritten line annotations were found")

    median_line_height = int(round(median(y1 - y0 for _, (x0, y0, x1, y1) in handwritten_regions)))
    rows: list[dict[str, object]] = []

    for line_id, bbox in handwritten_regions:
        rows.append(_make_row("handwritten_line", line_id, bbox, page.crop(bbox)))

    for sample_id, bbox in _article_windows(PRINTED_ARTICLE_BBOX, median_line_height):
        rows.append(_make_row("printed_article_window", sample_id, bbox, page.crop(bbox)))

    for index, region in enumerate(PRINTED_HEADER_BBOXES, start=1):
        rows.append(_make_row("printed_header_window", f"printed-header-{index:02d}", _rounded_box(region), page.crop(_rounded_box(region))))

    footer_box = _rounded_box(PRINTED_FOOTER_BBOX)
    rows.append(_make_row("printed_footer_window", "printed-footer-01", footer_box, page.crop(footer_box)))

    _write_csv(rows)
    _write_plot(rows)
    _print_summary(rows)
    print(f"Article window target height from IAM median: {median_line_height}")
    print(f"CSV: {CSV_PATH}")
    print(f"Visualization: {PLOT_PATH}")


if __name__ == "__main__":
    main()