"""Create a deterministic error report from an existing evaluator CSV."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.metrics import normalize_text


def _edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, start=1):
        current = [i]
        for j, right_char in enumerate(right, start=1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (left_char != right_char),
            ))
        previous = current
    return previous[-1]


def _line_error(reference: str, prediction: str) -> float:
    reference = normalize_text(reference)
    prediction = normalize_text(prediction)
    return _edit_distance(reference, prediction) / max(1, len(reference))


def _category(reference: str, prediction: str) -> str:
    if not prediction.strip():
        return "empty"
    if len(prediction.strip()) < max(1, len(reference.strip()) * 0.35):
        return "short_prediction"
    if re.search(r"\b([\w']+)(?:\s+\1){2,}\b", prediction, re.IGNORECASE):
        return "repeated_phrase"
    return "other"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top", type=int, default=50)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.top < 1:
        raise ValueError("--top must be positive")
    with args.csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    records = []
    for row in rows:
        reference = row.get("reference", "")
        prediction = row.get("prediction", "")
        records.append({
            "line_id": row.get("line_id", ""),
            "reference": reference,
            "prediction": prediction,
            "normalized_reference": normalize_text(reference),
            "normalized_prediction": normalize_text(prediction),
            "character_error_ratio": _line_error(reference, prediction),
            "category": _category(reference, prediction),
            "image_path": row.get("image_path", ""),
        })
    category_counts: dict[str, int] = {}
    for record in records:
        category = str(record["category"])
        category_counts[category] = category_counts.get(category, 0) + 1
    report = {
        "source_csv": str(args.csv_path.resolve()),
        "sample_count": len(records),
        "category_counts": category_counts,
        "top_errors": sorted(records, key=lambda item: float(item["character_error_ratio"]), reverse=True)[:args.top],
        "empty_predictions": [item for item in records if item["category"] == "empty"],
        "short_predictions": [item for item in records if item["category"] == "short_prediction"][:args.top],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"sample_count": len(records), "category_counts": category_counts, "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
