"""Build GNHK line crops and split CSVs for the v4 training mix.

Reads only ``data/external/gnhk/extracted`` (the downloaded archive) and writes
only under ``data/derived/gnhk``. The raw IAM data and the split CSVs under
``data/processed`` are never touched.

    .\\.venv\\Scripts\\python.exe scripts\\prepare_gnhk.py

Output (same shape as data/derived/school_notebooks_en, so the same loader works):

    gt_crops/<split>/<image>/<line>.png   line crops, deskewed and trimmed to the ink
    lines/<split>.csv                     IAM columns: image_path,text,writer_id,form_id,line_id
    split_manifest.json                   provenance, licence and the exact split

GNHK has no writer identifiers, so the split is **image-independent, not
writer-independent**: the same person may appear in two splits. GNHK is
therefore training data only, never a benchmark. The published test images are
kept as the test split and are not used for training.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.gnhk import build_lines, crop_line_measured, read_words  # noqa: E402
from src.data.line_crops import MAX_INK_OUTSIDE, REPORT_THRESHOLDS, ink_outside_fraction  # noqa: E402

LICENCE = "CC-BY-4.0 (GoodNotes/GNHK-dataset; Lee, Chung and Lee, ICDAR 2021)"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=PROJECT_ROOT / "data" / "external" / "gnhk" / "extracted")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data" / "derived" / "gnhk")
    parser.add_argument("--val-fraction", type=float, default=0.1, help="Share of the published train images held out for validation.")
    parser.add_argument("--seed", type=int, default=49, help="Same seed convention as the school_notebooks split.")
    parser.add_argument("--limit-images", type=int, default=None, help="Smoke test: only this many images per split.")
    parser.add_argument("--no-mask-polygons", dest="mask_polygons", action="store_false",
                        help="Keep the plain rectangle instead of masking outside the word polygons.")
    parser.add_argument("--max-ink-outside", type=float, default=MAX_INK_OUTSIDE,
                        help="Drop a line when more than this share of its ink lies outside its own polygons.")
    parser.add_argument("--overwrite", action="store_true", help="Allow writing into an existing output directory.")
    return parser.parse_args(argv)


def find_images(source: Path) -> dict[str, list[Path]]:
    """The published train and test images, by split name."""
    splits: dict[str, list[Path]] = {}
    for published, pattern in (("train", "train_data/train"), ("test", "test_data/test")):
        directory = source / pattern
        if not directory.is_dir():
            raise FileNotFoundError(f"GNHK images not found: {directory}")
        splits[published] = sorted(path for path in directory.glob("*.jpg"))
    return splits


def region(stem: str) -> str:
    """The region code in an image name such as ``eng_AF_001`` (AF, AS, EU, NA)."""
    parts = stem.split("_")
    return parts[1] if len(parts) > 2 else "??"


def assign_validation(images: list[Path], fraction: float, seed: int) -> set[Path]:
    """Hold out whole images for validation, keeping each region's share."""
    by_region: dict[str, list[Path]] = defaultdict(list)
    for path in images:
        by_region[region(path.stem)].append(path)
    rng = random.Random(seed)
    held: set[Path] = set()
    for code in sorted(by_region):
        group = sorted(by_region[code])
        rng.shuffle(group)
        held.update(group[: max(1, round(len(group) * fraction))])
    return held


def write_split(
    images: list[Path],
    split: str,
    output: Path,
    mask_polygons: bool = True,
    max_ink_outside: float = MAX_INK_OUTSIDE,
) -> tuple[list[dict[str, str]], dict[str, int], int]:
    """Write one split's crops; return its rows, the survival counts and how many lines were measured."""
    rows: list[dict[str, str]] = []
    fractions: list[float] = []
    for position, image_path in enumerate(images, start=1):
        annotation = image_path.with_suffix(".json")
        if not annotation.is_file():
            continue
        with Image.open(image_path) as source:
            page = source.convert("RGB")
        lines = build_lines(image_path.stem, read_words(annotation))
        for order, line in enumerate(lines):
            crop, outside = crop_line_measured(
                page, line, mask_polygons=mask_polygons, max_ink_outside=max_ink_outside)
            if outside is not None:
                fractions.append(outside)
            if crop is None:
                continue
            relative = Path("gt_crops") / split / image_path.stem / f"{order:04d}.png"
            destination = output / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            crop.save(destination)
            rows.append({
                "image_path": str(relative),
                "text": line.text,
                # No writer ids in GNHK: the image is the finest grouping there is.
                "writer_id": image_path.stem,
                "form_id": image_path.stem,
                "line_id": f"{image_path.stem}-{order:04d}",
            })
        if position % 50 == 0:
            print(f"  {split}: {position}/{len(images)} images, {len(rows)} lines", flush=True)
    survival = {f"{t:.2f}": sum(f <= t for f in fractions) for t in REPORT_THRESHOLDS}
    return rows, survival, len(fractions)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    published = find_images(args.source)
    if args.limit_images is not None:
        published = {name: paths[: args.limit_images] for name, paths in published.items()}

    held_out = assign_validation(published["train"], args.val_fraction, args.seed)
    splits = {
        "train": [path for path in published["train"] if path not in held_out],
        "val": [path for path in published["train"] if path in held_out],
        "test": published["test"],
    }
    print(f"images: " + ", ".join(f"{name} {len(paths)}" for name, paths in splits.items()))

    manifest: dict[str, object] = {
        "dataset": "GNHK (GoodNotes Handwriting)",
        "licence": LICENCE,
        "obtained": "Mirror huggingface.co/datasets/staghado/GNHK-Dataset (GNHK-dataset.zip, 1010143400 bytes); "
                    "the authors' own link goodnotes.com/gnhk no longer serves the data (checked 2026-11-22).",
        "source": str(args.source),
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "split_mode": "image_independent",
        "writer_independent": False,
        "note": "GNHK has no writer identifiers, so images, not writers, are kept apart. Training data only; "
                "never report a benchmark on it. The published test images are never used for training.",
        "seed": args.seed,
        "val_fraction": args.val_fraction,
        "splits": {},
    }
    for split, images in splits.items():
        rows, survival, measured = write_split(
            images, split, args.output, args.mask_polygons, args.max_ink_outside)
        csv_path = args.output / "lines" / f"{split}.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_path", "text", "writer_id", "form_id", "line_id"])
            writer.writeheader()
            writer.writerows(rows)
        manifest["splits"][split] = {  # type: ignore[index]
            "images": len(images),
            "lines": len(rows),
            "measured_lines": measured,
            "lines_surviving_by_threshold": survival,
            "masked_outside_polygons": args.mask_polygons,
            "max_ink_outside": args.max_ink_outside,
            "regions": sorted({region(path.stem) for path in images}),
        }
        print(f"{split}: {len(images)} images, {len(rows)} line crops -> {csv_path}")
        if measured:
            print("  would survive: " + ", ".join(f"<={k} {v}" for k, v in survival.items()) + f" (of {measured} lines)")

    (args.output / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"manifest -> {args.output / 'split_manifest.json'}")


if __name__ == "__main__":
    main()
