"""Resumable terminal reviewer for modality candidates."""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "outputs" / "debug" / "modality_review.csv"
ALLOWED_LABELS = {"printed", "handwritten", "mixed", "other", "uncertain"}


def _load_rows() -> tuple[list[dict[str, str]], list[str]]:
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Review manifest not found: {MANIFEST_PATH}")
    with MANIFEST_PATH.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fields = reader.fieldnames or []
    required = {"candidate_id", "crop_path", "human_label", "human_confidence", "review_notes"}
    missing = required - set(fields)
    if missing:
        raise ValueError(f"Review manifest is missing columns: {sorted(missing)}")
    return rows, fields


def _save_rows(rows: list[dict[str, str]], fields: list[str]) -> None:
    temporary_path = MANIFEST_PATH.with_suffix(".tmp")
    with temporary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary_path.replace(MANIFEST_PATH)


def _display(row: dict[str, str], index: int, total: int) -> None:
    image_path = PROJECT_ROOT / row["crop_path"].replace("\\", "/")
    print("\n" + "=" * 72)
    print(f"Candidate {index + 1}/{total}: {row['candidate_id']}")
    print(f"Image: {image_path}")
    print(f"Page/form: {row['page_id']} / {row['form_id']} | writer: {row['writer_id']}")
    print(f"Heron: {row['heron_category']} confidence={row['heron_confidence']}")
    print(f"BBox: {row['bbox']}")
    print(f"Current human label: {row['human_label'] or '(unreviewed)'}")
    print(f"Notes: {row['review_notes'] or '(none)'}")
    if not image_path.is_file():
        print("WARNING: crop image does not exist")
        return
    with Image.open(image_path) as image:
        print(f"Crop dimensions: {image.width}x{image.height}")
    print("Open the image path above, then choose: printed / handwritten / mixed / other / uncertain")


def main() -> None:
    rows, fields = _load_rows()
    print("Modality candidate review")
    print("Commands: label, skip, back, save, quit")
    index = 0
    while index < len(rows):
        _display(rows[index], index, len(rows))
        command = input("review> ").strip().lower()
        if command in ALLOWED_LABELS:
            rows[index]["human_label"] = command
            confidence = input("human confidence (high/medium/low, optional)> ").strip().lower()
            rows[index]["human_confidence"] = confidence if confidence in {"high", "medium", "low"} else ""
            rows[index]["review_notes"] = input("notes (optional)> ").strip()
            _save_rows(rows, fields)
            index += 1
        elif command == "skip":
            index += 1
        elif command == "back":
            index = max(0, index - 1)
        elif command == "save":
            _save_rows(rows, fields)
            print(f"Saved: {MANIFEST_PATH}")
        elif command in {"quit", "q", "exit"}:
            _save_rows(rows, fields)
            print(f"Saved and exiting: {MANIFEST_PATH}")
            return
        else:
            print("Enter printed, handwritten, mixed, other, uncertain, skip, back, save, or quit.")
    _save_rows(rows, fields)
    print(f"Review complete and saved: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()