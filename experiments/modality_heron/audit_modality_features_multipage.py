"""Small multi-page modality feature audit using IAM annotations and Heron."""

from __future__ import annotations

import csv
import sys
import time
import xml.etree.ElementTree as ET
from collections import deque
from pathlib import Path
from statistics import median


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LAYOUT_ENV = PROJECT_ROOT / ".layout-venv"
LAYOUT_PYTHON = LAYOUT_ENV / "Scripts" / "python.exe"
if not LAYOUT_PYTHON.is_file():
    raise SystemExit(f"Missing isolated Heron environment: {LAYOUT_PYTHON}")
if LAYOUT_ENV.resolve() not in Path(sys.executable).resolve().parents:
    raise SystemExit(
        "This audit must run with .layout-venv. "
        f"Use: {LAYOUT_PYTHON.relative_to(PROJECT_ROOT)} scripts/audit_modality_features_multipage.py"
    )

import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import RTDetrImageProcessor, RTDetrV2ForObjectDetection


PAGE_PATHS = [
    PROJECT_ROOT / "data" / "raw" / "iam" / "archive" / "data" / "000" / "a01-049x.png",
    PROJECT_ROOT / "data" / "raw" / "iam" / "archive" / "data" / "001" / "a01-000x.png",
    PROJECT_ROOT / "data" / "raw" / "iam" / "archive" / "data" / "003" / "a01-003x.png",
    PROJECT_ROOT / "data" / "raw" / "iam" / "archive" / "data" / "006" / "a01-011x.png",
    PROJECT_ROOT / "data" / "raw" / "iam" / "archive" / "data" / "008" / "a01-014x.png",
    PROJECT_ROOT / "data" / "raw" / "iam" / "archive" / "data" / "010" / "a01-020x.png",
    PROJECT_ROOT / "data" / "raw" / "iam" / "archive" / "data" / "010" / "a01-030x.png",
    PROJECT_ROOT / "data" / "raw" / "iam" / "archive" / "data" / "011" / "a01-038x.png",
    PROJECT_ROOT / "data" / "raw" / "iam" / "archive" / "data" / "014" / "a01-053x.png",
    PROJECT_ROOT / "data" / "raw" / "iam" / "archive" / "data" / "015" / "a01-063x.png",
]

MODEL_NAME = "docling-project/docling-layout-heron"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "debug"
CSV_PATH = OUTPUT_DIR / "multipage_modality_features.csv"
SUMMARY_PATH = OUTPUT_DIR / "multipage_modality_summary.csv"
PLOT_PATH = OUTPUT_DIR / "multipage_modality_features.png"

CONFIDENCE_THRESHOLD = 0.6
FOREGROUND_THRESHOLD = 200
EDGE_THRESHOLD = 20
HANDWRITING_OVERLAP_THRESHOLD = 0.50
NON_HANDWRITING_OVERLAP_THRESHOLD = 0.05

FEATURE_NAMES = [
    "ink_density",
    "horizontal_projection_mean_normalized",
    "horizontal_projection_std_normalized",
    "horizontal_projection_max_normalized",
    "vertical_projection_mean_normalized",
    "vertical_projection_std_normalized",
    "vertical_projection_max_normalized",
    "connected_component_count",
    "connected_component_density_per_1000px",
    "component_size_mean_fraction",
    "component_size_median_fraction",
    "component_size_std_fraction",
    "largest_component_fraction",
    "edge_density",
    "horizontal_gap_mean_normalized",
    "horizontal_gap_median_normalized",
    "horizontal_gap_std_normalized",
    "vertical_gap_mean_normalized",
    "vertical_gap_median_normalized",
    "vertical_gap_std_normalized",
]

TEXT_LIKE_CATEGORIES = {
    "caption",
    "code",
    "document_index",
    "footnote",
    "form",
    "key_value_region",
    "list_item",
    "page_footer",
    "page_header",
    "section_header",
    "text",
    "title",
}


def _validate_page_selection() -> None:
    if len(PAGE_PATHS) != 10:
        raise RuntimeError(f"Expected exactly 10 selected pages, found {len(PAGE_PATHS)}")
    missing = [str(path) for path in PAGE_PATHS if not path.is_file()]
    if missing:
        raise FileNotFoundError("Selected IAM page(s) are missing:\n- " + "\n- ".join(missing))


def _load_page_and_xml(page_path: Path) -> tuple[Image.Image, ET.Element]:
    with Image.open(page_path) as source:
        image = source.convert("RGB")
        description = source.info.get("Description")
    if not description:
        raise ValueError(f"IAM Description metadata is missing: {page_path}")
    return image, ET.fromstring(description)


def _line_regions(root: ET.Element, image_size: tuple[int, int]) -> list[tuple[str, tuple[int, int, int, int]]]:
    page_width, page_height = image_size
    regions: list[tuple[str, tuple[int, int, int, int]]] = []
    for line in root.findall("./handwritten-part/line"):
        components = line.findall(".//cmp")
        if not components:
            continue

        # Exact convention from scripts/prepare_iam.py: component union plus 10 pixels.
        x0 = max(0, min(int(component.attrib["x"]) for component in components) - 10)
        y0 = max(0, min(int(component.attrib["y"]) for component in components) - 10)
        x1 = min(page_width, max(int(component.attrib["x"]) + int(component.attrib["width"]) for component in components) + 10)
        y1 = min(page_height, max(int(component.attrib["y"]) + int(component.attrib["height"]) for component in components) + 10)
        regions.append((line.attrib["id"], (x0, y0, x1, y1)))
    return regions


def _area(bbox: tuple[float, float, float, float]) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def _intersection(first: tuple[float, float, float, float], second: tuple[float, float, float, float]) -> tuple[float, float, float, float] | None:
    intersection = (max(first[0], second[0]), max(first[1], second[1]), min(first[2], second[2]), min(first[3], second[3]))
    return intersection if intersection[2] > intersection[0] and intersection[3] > intersection[1] else None


def _union_area(regions: list[tuple[float, float, float, float]]) -> float:
    if not regions:
        return 0.0
    x_values = sorted({coordinate for region in regions for coordinate in (region[0], region[2])})
    y_values = sorted({coordinate for region in regions for coordinate in (region[1], region[3])})
    area = 0.0
    for x0, x1 in zip(x_values, x_values[1:]):
        for y0, y1 in zip(y_values, y_values[1:]):
            midpoint = ((x0 + x1) / 2, (y0 + y1) / 2)
            if any(region[0] <= midpoint[0] < region[2] and region[1] <= midpoint[1] < region[3] for region in regions):
                area += (x1 - x0) * (y1 - y0)
    return area


def _handwriting_overlap(bbox: tuple[float, float, float, float], line_regions: list[tuple[str, tuple[int, int, int, int]]]) -> float:
    bbox_area = _area(bbox)
    if bbox_area == 0:
        return 0.0
    intersections = []
    for _, line_bbox in line_regions:
        clipped = _intersection(bbox, tuple(float(value) for value in line_bbox))
        if clipped is not None:
            intersections.append(clipped)
    return min(1.0, _union_area(intersections) / bbox_area) if intersections else 0.0


def _overlap_classification(overlap: float) -> str:
    if overlap >= HANDWRITING_OVERLAP_THRESHOLD:
        return "handwritten-overlap"
    if overlap <= NON_HANDWRITING_OVERLAP_THRESHOLD:
        return "non-handwritten"
    return "ambiguous"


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
    normalized_gaps = np.diff(active_positions).astype(np.float64) / dimension
    return float(normalized_gaps.mean()), float(np.median(normalized_gaps)), float(normalized_gaps.std())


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


def _window_boxes(bbox: tuple[int, int, int, int], target_height: int) -> list[tuple[int, int, int, int]]:
    x0, y0, x1, y1 = bbox
    height = y1 - y0
    window_height = min(max(1, target_height), height)
    if height <= int(window_height * 1.5):
        return [bbox]
    stride = max(1, window_height // 2)
    starts = list(range(y0, y1 - window_height + 1, stride))
    final_start = y1 - window_height
    if final_start not in starts:
        starts.append(final_start)
    return [(x0, start, x1, start + window_height) for start in starts]


def _row(
    page_id: str,
    writer_id: str,
    sample_id: str,
    source_type: str,
    bbox: tuple[int, int, int, int],
    image: Image.Image,
    heron_category: str = "",
    heron_confidence: float | str = "",
    overlap: float | str = "",
    overlap_classification: str = "",
) -> dict[str, object]:
    x0, y0, x1, y1 = bbox
    row: dict[str, object] = {
        "page_id": page_id,
        "writer_id": writer_id,
        "sample_id": sample_id,
        "source_type": source_type,
        "heron_category": heron_category,
        "heron_confidence": heron_confidence,
        "bbox": f"({x0}, {y0}, {x1}, {y1})",
        "width": x1 - x0,
        "height": y1 - y0,
        "handwriting_overlap": overlap,
        "overlap_classification": overlap_classification,
    }
    row.update(_features(image))
    return row


def _detect_regions(image: Image.Image, processor: RTDetrImageProcessor, model: RTDetrV2ForObjectDetection, device: torch.device) -> list[tuple[str, float, tuple[float, float, float, float]]]:
    inputs = processor(images=image, return_tensors="pt")
    inputs = {key: value.to(device) if torch.is_tensor(value) else value for key, value in inputs.items()}
    with torch.inference_mode():
        outputs = model(**inputs)
    target_sizes = torch.tensor([image.size[::-1]])
    result = processor.post_process_object_detection(outputs, target_sizes=target_sizes, threshold=CONFIDENCE_THRESHOLD)[0]
    regions = []
    for score, label_id, box in zip(result["scores"], result["labels"], result["boxes"]):
        category = model.config.id2label[int(label_id.item())]
        regions.append((category, float(score.item()), tuple(float(value) for value in box.tolist())))
    return regions


def _write_csv(rows: list[dict[str, object]]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_summary(rows: list[dict[str, object]]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fields = ["source_type", "feature", "sample_count", "mean", "median", "std"]
    with SUMMARY_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for source_type in sorted({str(row["source_type"]) for row in rows}):
            source_rows = [row for row in rows if row["source_type"] == source_type]
            for feature in FEATURE_NAMES:
                values = np.asarray([float(row[feature]) for row in source_rows], dtype=np.float64)
                writer.writerow({
                    "source_type": source_type,
                    "feature": feature,
                    "sample_count": len(values),
                    "mean": float(values.mean()) if values.size else 0.0,
                    "median": float(np.median(values)) if values.size else 0.0,
                    "std": float(values.std()) if values.size else 0.0,
                })


def _draw_boxplot(draw: ImageDraw.ImageDraw, values: list[float], x: int, top: int, bottom: int, color: tuple[int, int, int], minimum: float, maximum: float) -> None:
    if not values or maximum <= minimum:
        return
    sorted_values = sorted(values)
    q1, q2, q3 = np.percentile(sorted_values, [25, 50, 75])

    def scale(value: float) -> int:
        return bottom - int((value - minimum) / (maximum - minimum) * (bottom - top))

    y_min, y_q1, y_q2, y_q3, y_max = (scale(value) for value in (sorted_values[0], q1, q2, q3, sorted_values[-1]))
    draw.line((x, y_min, x, y_max), fill=(40, 40, 40), width=2)
    draw.rectangle((x - 18, y_q3, x + 18, y_q1), outline=color, fill=(245, 245, 245), width=3)
    draw.line((x - 18, y_q2, x + 18, y_q2), fill=(40, 40, 40), width=3)
    draw.line((x - 8, y_min, x + 8, y_min), fill=(40, 40, 40), width=2)
    draw.line((x - 8, y_max, x + 8, y_max), fill=(40, 40, 40), width=2)


def _write_plot(rows: list[dict[str, object]]) -> None:
    plot_features = [
        "ink_density",
        "edge_density",
        "connected_component_density_per_1000px",
        "horizontal_projection_std_normalized",
        "vertical_projection_std_normalized",
        "vertical_gap_std_normalized",
    ]
    source_types = sorted({str(row["source_type"]) for row in rows})
    colors = [(42, 157, 143), (231, 111, 81), (69, 123, 157), (244, 162, 97), (128, 96, 160)]
    panel_width, panel_height = 520, 330
    image = Image.new("RGB", (panel_width * 3, panel_height * 2), "white")
    draw = ImageDraw.Draw(image)
    for panel_index, feature in enumerate(plot_features):
        left = (panel_index % 3) * panel_width
        top = (panel_index // 3) * panel_height
        chart_left, chart_top = left + 55, top + 42
        chart_right, chart_bottom = left + panel_width - 20, top + panel_height - 58
        values_by_type = [[float(row[feature]) for row in rows if row["source_type"] == source_type] for source_type in source_types]
        all_values = [value for values in values_by_type for value in values]
        minimum = min(all_values) if all_values else 0.0
        maximum = max(all_values) if all_values else 1.0
        if maximum <= minimum:
            maximum = minimum + 1.0
        draw.text((left + 12, top + 12), feature.replace("_", " "), fill=(20, 20, 20))
        draw.line((chart_left, chart_top, chart_left, chart_bottom), fill=(70, 70, 70), width=2)
        draw.line((chart_left, chart_bottom, chart_right, chart_bottom), fill=(70, 70, 70), width=2)
        for category_index, values in enumerate(values_by_type):
            x = chart_left + int((category_index + 1) * (chart_right - chart_left) / (len(source_types) + 1))
            _draw_boxplot(draw, values, x, chart_top, chart_bottom, colors[category_index % len(colors)], minimum, maximum)
            label = source_types[category_index].replace("_", "\n")
            draw.multiline_text((x - 42, chart_bottom + 8), label, fill=(30, 30, 30), align="center")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    image.save(PLOT_PATH)


def _print_runtime_summary(rows: list[dict[str, object]], page_metadata: list[tuple[str, str]], heron_regions: int, categories: set[str], elapsed: float, peak_memory: float | None) -> None:
    source_counts: dict[str, int] = {}
    for row in rows:
        source_type = str(row["source_type"])
        source_counts[source_type] = source_counts.get(source_type, 0) + 1
    print("=" * 50)
    print("Multi-page modality feature audit")
    print("=" * 50)
    print(f"Pages processed: {len(page_metadata)}")
    print(f"Forms represented: {len({page_id for page_id, _ in page_metadata})}")
    print(f"Writers represented: {len({writer_id for _, writer_id in page_metadata})}")
    print(f"Handwritten samples: {source_counts.get('handwritten_line', 0)}")
    print(f"Printed/non-handwritten samples: {sum(value for key, value in source_counts.items() if 'non_handwritten' in key)}")
    print(f"Ambiguous samples: {source_counts.get('heron_ambiguous_window', 0)}")
    print(f"Heron regions: {heron_regions}")
    print(f"Heron categories encountered: {', '.join(sorted(categories))}")
    print(f"Processing time: {elapsed:.2f} seconds")
    print(f"Peak GPU memory: {peak_memory:.3f} GB" if peak_memory is not None else "Peak GPU memory: unavailable")
    print(f"Feature CSV: {CSV_PATH}")
    print(f"Summary CSV: {SUMMARY_PATH}")
    print(f"Visualization: {PLOT_PATH}")


def main() -> None:
    _validate_page_selection()
    start_time = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    processor = RTDetrImageProcessor.from_pretrained(MODEL_NAME)
    model = RTDetrV2ForObjectDetection.from_pretrained(MODEL_NAME).to(device)
    model.eval()

    rows: list[dict[str, object]] = []
    page_metadata: list[tuple[str, str]] = []
    heron_category_set: set[str] = set()
    heron_region_count = 0

    for page_path in PAGE_PATHS:
        page, root = _load_page_and_xml(page_path)
        page_id = root.attrib.get("id", page_path.stem)
        writer_id = root.attrib.get("writer-id", "")
        page_metadata.append((page_id, writer_id))
        line_regions = _line_regions(root, page.size)
        if not line_regions:
            raise ValueError(f"No handwritten IAM lines found in {page_path}")
        line_height = int(round(median(y1 - y0 for _, (x0, y0, x1, y1) in line_regions)))

        for line_id, bbox in line_regions:
            rows.append(_row(page_id, writer_id, line_id, "handwritten_line", bbox, page.crop(bbox), overlap=1.0, overlap_classification="handwritten-ground-truth"))

        regions = _detect_regions(page, processor, model, device)
        heron_region_count += len(regions)
        for region_index, (category, confidence, raw_bbox) in enumerate(regions, start=1):
            heron_category_set.add(category)
            bbox = tuple(max(0, coordinate) for coordinate in raw_bbox)
            bbox = (min(page.width, int(round(bbox[0]))), min(page.height, int(round(bbox[1]))), min(page.width, int(round(bbox[2]))), min(page.height, int(round(bbox[3]))))
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                continue
            overlap = _handwriting_overlap(tuple(float(value) for value in bbox), line_regions)
            classification = _overlap_classification(overlap)
            if classification == "handwritten-overlap":
                source_type = "heron_handwritten_overlap_window"
            elif classification == "non-handwritten" and category in TEXT_LIKE_CATEGORIES:
                source_type = "heron_non_handwritten_window"
            elif classification == "ambiguous":
                source_type = "heron_ambiguous_window"
            else:
                source_type = "heron_other_window"

            for window_index, window_bbox in enumerate(_window_boxes(bbox, line_height), start=1):
                sample_id = f"{page_id}-heron-{region_index:02d}-window-{window_index:02d}"
                rows.append(_row(page_id, writer_id, sample_id, source_type, window_bbox, page.crop(window_bbox), category, confidence, overlap, classification))

    _write_csv(rows)
    _write_summary(rows)
    _write_plot(rows)
    peak_memory = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else None
    _print_runtime_summary(rows, page_metadata, heron_region_count, heron_category_set, time.perf_counter() - start_time, peak_memory)


if __name__ == "__main__":
    main()