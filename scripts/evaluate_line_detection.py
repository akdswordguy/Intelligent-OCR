"""Measure page-level line detection against IAM page XML annotations.

Uses only forms that contain lines assigned to the writer-independent test
split. It reports box precision/recall and diagnostic missed/merged/split counts.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.line_detection import detect_text_lines  # noqa: E402
from src.data.split_validation import validate_writer_independent_splits  # noqa: E402


BBox = tuple[int, int, int, int]
IOU_THRESHOLD = 0.5
OVERLAP_FRACTION = 0.2


def _iou(first: BBox, second: BBox) -> float:
    x0, y0 = max(first[0], second[0]), max(first[1], second[1])
    x1, y1 = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0, x1 - x0) * max(0, y1 - y0)
    first_area = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    second_area = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


def _intersection_over_ground_truth(detected: BBox, truth: BBox) -> float:
    x0, y0 = max(detected[0], truth[0]), max(detected[1], truth[1])
    x1, y1 = min(detected[2], truth[2]), min(detected[3], truth[3])
    intersection = max(0, x1 - x0) * max(0, y1 - y0)
    area = max(0, truth[2] - truth[0]) * max(0, truth[3] - truth[1])
    return intersection / area if area else 0.0


def _ground_truth(page_path: Path, selected_line_ids: set[str]) -> list[tuple[str, BBox]]:
    with Image.open(page_path) as source:
        description = source.info.get("Description")
        width, height = source.size
    if not description:
        return []
    root = ET.fromstring(description)
    output: list[tuple[str, BBox]] = []
    for line in root.findall("./handwritten-part/line"):
        line_id = line.attrib.get("id", "")
        if line_id not in selected_line_ids:
            continue
        components = line.findall(".//cmp")
        if not components:
            continue
        x0 = max(0, min(int(item.attrib["x"]) for item in components) - 10)
        y0 = max(0, min(int(item.attrib["y"]) for item in components) - 10)
        x1 = min(width, max(int(item.attrib["x"]) + int(item.attrib["width"]) for item in components) + 10)
        y1 = min(height, max(int(item.attrib["y"]) + int(item.attrib["height"]) for item in components) + 10)
        output.append((line_id, (x0, y0, x1, y1)))
    return output


def _match(
    detected: list[BBox], truth: list[tuple[str, BBox]], iou_threshold: float
) -> tuple[int, list[str], list[int]]:
    adjacency = [
        sorted(
            (
                (_iou(box, truth_box), truth_index)
                for truth_index, (_line_id, truth_box) in enumerate(truth)
                if _iou(box, truth_box) >= iou_threshold
            ),
            reverse=True,
        )
        for box in detected
    ]
    truth_to_detection: dict[int, int] = {}

    def assign(detection_index: int, seen_truth: set[int]) -> bool:
        for _score, truth_index in adjacency[detection_index]:
            if truth_index in seen_truth:
                continue
            seen_truth.add(truth_index)
            previous_detection = truth_to_detection.get(truth_index)
            if previous_detection is None or assign(previous_detection, seen_truth):
                truth_to_detection[truth_index] = detection_index
                return True
        return False

    for detection_index in range(len(detected)):
        assign(detection_index, set())
    used_detections = set(truth_to_detection.values())
    used_truth = set(truth_to_detection)
    missed = [line_id for index, (line_id, _box) in enumerate(truth) if index not in used_truth]
    false_detections = [index for index in range(len(detected)) if index not in used_detections]
    return len(used_detections), missed, false_detections


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs" / "evaluation" / "line_detection_test.json")
    parser.add_argument("--iou-threshold", type=float, default=IOU_THRESHOLD)
    parser.add_argument("--max-pages", type=int, default=None, help="Exploratory cap only; capped figures are not final metrics.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 < args.iou_threshold <= 1:
        raise ValueError("IoU threshold must be in (0, 1].")
    if args.max_pages is not None and args.max_pages < 1:
        raise ValueError("--max-pages must be positive.")
    output_path = args.output.resolve()
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation results: {output_path}")

    test_csv = PROJECT_ROOT / "data" / "processed" / "test.csv"
    split_writer_counts = validate_writer_independent_splits(test_csv.parent)
    with test_csv.open(newline="", encoding="utf-8") as handle:
        test_rows = list(csv.DictReader(handle))
    test_line_ids = {row["line_id"] for row in test_rows}
    test_form_ids = {row["form_id"] for row in test_rows}
    raw_root = PROJECT_ROOT / "data" / "raw" / "iam" / "archive" / "data"
    pages = sorted(path for path in raw_root.rglob("*.png") if path.stem in test_form_ids)
    if args.max_pages is not None:
        pages = pages[: args.max_pages]

    page_records: list[dict[str, object]] = []
    total_truth = total_detected = total_matched = total_merged = total_split = 0
    for path in pages:
        truth = _ground_truth(path, test_line_ids)
        if not truth:
            continue
        with Image.open(path) as source:
            detection = detect_text_lines(source.convert("RGB"))
        detected = detection.boxes
        matched, missed, false_detections = _match(detected, truth, args.iou_threshold)

        merged = sum(
            sum(_intersection_over_ground_truth(box, truth_box) >= OVERLAP_FRACTION for _line_id, truth_box in truth) >= 2
            for box in detected
        )
        split = sum(
            sum(_intersection_over_ground_truth(box, truth_box) >= OVERLAP_FRACTION for box in detected) >= 2
            for _line_id, truth_box in truth
        )
        total_truth += len(truth)
        total_detected += len(detected)
        total_matched += matched
        total_merged += merged
        total_split += split
        page_records.append(
            {
                "page": path.name,
                "ground_truth_lines": len(truth),
                "detected_lines": len(detected),
                "matched_lines": matched,
                "missed_line_ids": missed,
                "false_detection_indices": false_detections,
                "merged_detection_count": merged,
                "split_ground_truth_count": split,
                "detector_confidence_estimate": detection.confidence,
            }
        )

    if not page_records:
        raise ValueError("No IAM pages matched the test split. Check form IDs and the raw IAM archive path.")
    precision = total_matched / total_detected if total_detected else 0.0
    recall = total_matched / total_truth if total_truth else 0.0
    summary = {
        "split": "test",
        "writer_counts": split_writer_counts,
        "is_full_split": args.max_pages is None,
        "page_count": len(page_records),
        "iou_threshold": args.iou_threshold,
        "ground_truth_lines": total_truth,
        "detected_lines": total_detected,
        "matched_lines": total_matched,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "missed_lines": total_truth - total_matched,
        "false_detections": total_detected - total_matched,
        "merged_detection_count": total_merged,
        "split_ground_truth_count": total_split,
        "merge_split_overlap_fraction": OVERLAP_FRACTION,
        "pages": page_records,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "pages"}, indent=2))


if __name__ == "__main__":
    main()
