"""Single-page segmentation comparison against embedded IAM line metadata."""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.page_inference import PageInference


PAGE_PATH = PROJECT_ROOT / "data" / "raw" / "iam" / "archive" / "data" / "001" / "a01-000x.png"
DEBUG_PATH = PROJECT_ROOT / "outputs" / "debug" / "page_segmentation_comparison.png"
IOU_THRESHOLD = 0.5


def _ground_truth_regions(page_path: Path) -> list[tuple[str, tuple[int, int, int, int]]]:
    """Recover IAM line boxes from the page PNG Description XML."""
    with Image.open(page_path) as image:
        description = image.info.get("Description")
        page_width, page_height = image.size

    if not description:
        raise AssertionError("Selected IAM page has no embedded Description metadata")

    root = ET.fromstring(description)
    regions: list[tuple[str, tuple[int, int, int, int]]] = []
    for line in root.findall("./handwritten-part/line"):
        components = line.findall(".//cmp")
        if not components:
            continue

        x0 = max(0, min(int(component.attrib["x"]) for component in components) - 10)
        y0 = max(0, min(int(component.attrib["y"]) for component in components) - 10)
        x1 = min(page_width, max(int(component.attrib["x"]) + int(component.attrib["width"]) for component in components) + 10)
        y1 = min(page_height, max(int(component.attrib["y"]) + int(component.attrib["height"]) for component in components) + 10)
        regions.append((line.attrib["id"], (x0, y0, x1, y1)))

    return regions


def _iou(first: tuple[int, int, int, int], second: tuple[int, int, int, int]) -> float:
    first_x0, first_y0, first_x1, first_y1 = first
    second_x0, second_y0, second_x1, second_y1 = second
    intersection_x0 = max(first_x0, second_x0)
    intersection_y0 = max(first_y0, second_y0)
    intersection_x1 = min(first_x1, second_x1)
    intersection_y1 = min(first_y1, second_y1)
    intersection_width = max(0, intersection_x1 - intersection_x0)
    intersection_height = max(0, intersection_y1 - intersection_y0)
    intersection = intersection_width * intersection_height
    if intersection == 0:
        return 0.0

    first_area = max(0, first_x1 - first_x0) * max(0, first_y1 - first_y0)
    second_area = max(0, second_x1 - second_x0) * max(0, second_y1 - second_y0)
    return intersection / (first_area + second_area - intersection)


def _match_regions(
    detected: list[tuple[int, int, int, int]],
    ground_truth: list[tuple[str, tuple[int, int, int, int]]],
) -> tuple[list[tuple[int, str, float]], list[str], list[int]]:
    candidates = sorted(
        (
            _iou(detected_index_region, ground_truth_index_region),
            detected_index,
            ground_truth_id,
        )
        for detected_index, detected_index_region in enumerate(detected)
        for ground_truth_id, ground_truth_index_region in ground_truth
        if _iou(detected_index_region, ground_truth_index_region) >= IOU_THRESHOLD
    )

    matched_detected: set[int] = set()
    matched_ground_truth: set[str] = set()
    matches: list[tuple[int, str, float]] = []
    for score, detected_index, ground_truth_id in reversed(candidates):
        if detected_index in matched_detected or ground_truth_id in matched_ground_truth:
            continue
        matched_detected.add(detected_index)
        matched_ground_truth.add(ground_truth_id)
        matches.append((detected_index, ground_truth_id, score))

    missed = [ground_truth_id for ground_truth_id, _ in ground_truth if ground_truth_id not in matched_ground_truth]
    false_detections = [index for index in range(len(detected)) if index not in matched_detected]
    return matches, missed, false_detections


def _write_debug_image(
    page_path: Path,
    detected: list[tuple[int, int, int, int]],
    ground_truth: list[tuple[str, tuple[int, int, int, int]]],
) -> None:
    with Image.open(page_path) as image:
        debug_image = image.convert("RGB")

    draw = ImageDraw.Draw(debug_image)
    for index, (x0, y0, x1, y1) in enumerate(detected, start=1):
        draw.rectangle((x0, y0, x1, y1), outline=(255, 40, 40), width=5)
        draw.text((x0 + 5, y0 + 5), f"D{index}", fill=(255, 40, 40))

    for index, (line_id, (x0, y0, x1, y1)) in enumerate(ground_truth, start=1):
        draw.rectangle((x0, y0, x1, y1), outline=(30, 220, 70), width=3)
        draw.text((x0 + 5, max(0, y0 - 22)), f"GT{index} {line_id}", fill=(30, 220, 70))

    DEBUG_PATH.parent.mkdir(parents=True, exist_ok=True)
    debug_image.save(DEBUG_PATH)


def test_page_segmentation_against_iam_annotations() -> None:
    """Report segmentation overlap for one page without loading or running TrOCR."""
    ground_truth = _ground_truth_regions(PAGE_PATH)
    detected = PageInference._segment_page(PageInference._load_page(PAGE_PATH))
    matches, missed, false_detections = _match_regions(detected, ground_truth)
    _write_debug_image(PAGE_PATH, detected, ground_truth)

    print(f"Ground-truth lines: {len(ground_truth)}")
    print(f"Detected lines: {len(detected)}")
    print(f"Matched lines (IoU >= {IOU_THRESHOLD}): {len(matches)}")
    print(f"Missed ground-truth lines: {len(missed)} ({', '.join(missed) or 'none'})")
    print(f"False detections: {len(false_detections)} ({', '.join(f'D{index + 1}' for index in false_detections) or 'none'})")
    print(f"Debug image: {DEBUG_PATH}")

    assert ground_truth, "The selected IAM page must provide line annotations"
    assert DEBUG_PATH.exists()