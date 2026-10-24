"""Writer-level integrity checks for the immutable IAM split manifests."""

from __future__ import annotations

import csv
from pathlib import Path


def validate_writer_independent_splits(processed_dir: str | Path) -> dict[str, int]:
    """Fail if writer IDs overlap across existing train/validation/test CSVs."""
    root = Path(processed_dir)
    writer_sets: dict[str, set[str]] = {}
    for split_name in ("train", "validation", "test"):
        split_path = root / f"{split_name}.csv"
        with split_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or "writer_id" not in reader.fieldnames:
                raise ValueError(f"{split_path} must contain a writer_id column.")
            writer_sets[split_name] = {row["writer_id"] for row in reader if row.get("writer_id")}
        if not writer_sets[split_name]:
            raise ValueError(f"{split_path} contains no writer IDs.")

    names = tuple(writer_sets)
    for first_index, first_name in enumerate(names):
        for second_name in names[first_index + 1 :]:
            overlap = writer_sets[first_name] & writer_sets[second_name]
            if overlap:
                sample = ", ".join(sorted(overlap)[:5])
                raise ValueError(
                    f"Writer leakage between {first_name} and {second_name}: "
                    f"{len(overlap)} shared writer(s), including {sample}."
                )
    return {name: len(values) for name, values in writer_sets.items()}
