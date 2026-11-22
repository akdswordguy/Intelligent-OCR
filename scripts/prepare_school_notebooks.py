"""Convert the downloaded school_notebooks_EN COCO annotations into page ground
truth, line crops and a fixed page-level split.

The dataset's own train/val/test split keeps pages apart but **not writers**:
9 of its 10 test pages come from writers that also appear in its train split
(only writer 14 is unseen). Training on that split and reporting its test
metric would be writer-dependent, which is the bias this project avoids for
IAM. So ``--split-mode writer_independent`` (the default) pools all 90 pages
and re-splits them by writer, holding every page of a held-out writer out of
training. ``--split-mode published`` reproduces the dataset's own split for
comparability with published numbers; the manifest records the leakage either
way.

Reads only ``data/external/school_notebooks_en`` and writes only under
``--output``; it never touches ``data/raw`` or ``data/processed``.

Usage (Windows PowerShell):
    .venv/Scripts/python.exe scripts/prepare_school_notebooks.py
        --source data/external/school_notebooks_en
        --output data/derived/school_notebooks_en

Outputs, with the splits named train / val / test:
    split_manifest.json              the split, writer audit and line counts
    pages/<split>/<page>.txt         page ground truth, one written line per line
    gt_crops/<split>/<page>/0001.png ground-truth line crops, reading order
    lines/<split>.csv                training CSV (IAM columns)

The crops serve both jobs: pass ``gt_crops/test`` to
``scripts/evaluate_realworld.py --gt-crops-dir`` for a recognition-only score,
and ``lines/train.csv`` to training.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.line_crops import (  # noqa: E402
    MAX_INK_OUTSIDE, REPORT_THRESHOLDS, ink_outside_fraction, mask_outside_polygons, matches_its_words,
)
from src.data.school_notebooks import PageLines, SPLITS, load_split, pad_box  # noqa: E402

# Line crops shorter than this are dropped (the app warns below 30 px).
MIN_CROP_HEIGHT = 24

# Page names look like en_hw2022_<writer>_<rest>; the writer field groups a
# notebook's pages, so it is what a writer-independent split must separate.
PAGE_NAME = re.compile(r"^en_hw(?P<year>\d{4})_(?P<writer>\d+)_(?P<rest>.+)$")

OUTPUT_SPLITS = ("train", "val", "test")


def writer_of(page_name: str) -> str:
    match = PAGE_NAME.match(page_name)
    if match is None:
        raise ValueError(f"Cannot read a writer id from page name {page_name!r}.")
    return match.group("writer")


def writer_independent_split(
    pages: list[PageLines],
    test_fraction: float,
    val_fraction: float,
    seed: int,
) -> dict[str, list[PageLines]]:
    """Assign whole writers to test, then val, then the rest to train."""
    by_writer: dict[str, list[PageLines]] = defaultdict(list)
    for page in pages:
        by_writer[writer_of(page.page_name)].append(page)

    writers = sorted(by_writer)
    random.Random(seed).shuffle(writers)
    total = len(pages)
    wanted = {"test": test_fraction * total, "val": val_fraction * total}

    assignment: dict[str, list[PageLines]] = {name: [] for name in OUTPUT_SPLITS}
    for target in ("test", "val"):
        # Always leave a writer for train: one writer can hold most of the pages,
        # and taking them all would starve training.
        while len(writers) > 1 and len(assignment[target]) < wanted[target]:
            assignment[target].extend(by_writer[writers.pop()])
    for writer in writers:
        assignment["train"].extend(by_writer[writer])
    if not assignment["train"]:
        raise SystemExit("The split left no training pages: no writers were found.")
    for name in OUTPUT_SPLITS:
        assignment[name].sort(key=lambda page: page.page_name)
    return assignment


def writer_audit(assignment: dict[str, list[PageLines]]) -> dict[str, object]:
    """Which writers each split holds, and which writers leak across splits."""
    writers = {
        name: sorted({writer_of(page.page_name) for page in pages})
        for name, pages in assignment.items()
    }
    train = set(writers["train"])
    return {
        "writers_per_split": writers,
        "train_val_shared_writers": sorted(train & set(writers["val"])),
        "train_test_shared_writers": sorted(train & set(writers["test"])),
        "writer_independent": not (train & set(writers["val"])) and not (train & set(writers["test"])),
    }


def write_page_outputs(
    page: PageLines,
    split: str,
    images_dir: Path,
    output_dir: Path,
    pad_fraction: float,
    mask_polygons: bool = False,
    max_ink_outside: float = 1.0,
) -> tuple[list[dict[str, str]], list[float]]:
    """Write one page's line crops; return its CSV rows and each line's ink-outside share.

    With ``mask_polygons`` everything outside the line's own word polygons is
    replaced by the paper colour, so the neighbouring lines a bounding box
    catches on a dense page do not appear in the crop. A line whose ink lies
    more than ``max_ink_outside`` outside those polygons is dropped: its
    transcript does not describe its picture.
    """
    name = page.page_name
    gt_path = output_dir / "pages" / split / f"{name}.txt"
    gt_path.parent.mkdir(parents=True, exist_ok=True)
    gt_path.write_text("\n".join(line.text for line in page.lines) + "\n", encoding="utf-8")

    crops_dir = output_dir / "gt_crops" / split / name
    crops_dir.mkdir(parents=True, exist_ok=True)
    source = images_dir / page.file_name
    if not source.is_file():
        raise SystemExit(f"Image missing for page {name!r}: {source}")

    rows: list[dict[str, str]] = []
    outside_fractions: list[float] = []
    with Image.open(source) as handle:
        image = handle.convert("RGB")
        for index, line in enumerate(page.lines, start=1):
            box = pad_box(line.box, page.width, page.height, pad_fraction)
            if box[2] - box[0] < 2 or box[3] - box[1] < MIN_CROP_HEIGHT:
                continue  # too small to read, so its transcript would be a wrong label
            crop = image.crop(box)
            polygons = [tuple((x - box[0], y - box[1]) for x, y in polygon) for polygon in line.polygons]
            if polygons:
                outside = ink_outside_fraction(crop, polygons)
                outside_fractions.append(outside)
                if outside > max_ink_outside:
                    continue
                if mask_polygons:
                    crop = mask_outside_polygons(crop, polygons)
                if not matches_its_words(crop):
                    continue  # the polygons and the writing disagree
            crop_path = crops_dir / f"{index:04d}.png"
            crop.save(crop_path)
            rows.append({
                "image_path": str(crop_path.relative_to(output_dir)),
                "text": line.text,
                "writer_id": writer_of(name),
                "form_id": name,
                "line_id": f"{name}-{index:04d}",
            })
    return rows, outside_fractions


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--source", type=Path, default=PROJECT_ROOT / "data" / "external" / "school_notebooks_en")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data" / "derived" / "school_notebooks_en")
    parser.add_argument("--split-mode", choices=("writer_independent", "published"), default="writer_independent")
    parser.add_argument("--test-fraction", type=float, default=0.2, help="writer_independent mode only.")
    parser.add_argument("--val-fraction", type=float, default=0.1, help="writer_independent mode only.")
    parser.add_argument("--seed", type=int, default=42, help="Chooses which writers are held out.")
    parser.add_argument("--pad-fraction", type=float, default=0.08, help="Crop padding, as a fraction of line height.")
    parser.add_argument("--note", default="", help="Recorded in the manifest, e.g. why this seed was frozen.")
    parser.add_argument("--limit-pages", type=int, default=None, help="Smoke-test cap on pages per split.")
    parser.add_argument("--splits", nargs="+", choices=OUTPUT_SPLITS, default=list(OUTPUT_SPLITS),
                        help="Which splits to write. The frozen val/test crops are left alone when only train is named.")
    parser.add_argument("--no-mask-polygons", dest="mask_polygons", action="store_false",
                        help="Keep the plain bounding-box crop instead of masking outside the word polygons.")
    parser.add_argument("--max-ink-outside", type=float, default=MAX_INK_OUTSIDE,
                        help="Drop a line when more than this share of its ink lies outside its own polygons (1.0 keeps every line).")
    parser.add_argument("--overwrite", action="store_true",
                        help="Allow writing into an existing output directory (needed to rebuild one split).")
    args = parser.parse_args(argv)

    if not 0 < args.test_fraction < 1 or not 0 <= args.val_fraction < 1:
        raise SystemExit("--test-fraction must be in (0, 1) and --val-fraction in [0, 1).")
    if args.pad_fraction < 0:
        raise SystemExit("--pad-fraction cannot be negative.")

    images_dir = args.source / "images" / "images"
    if not images_dir.is_dir():
        raise SystemExit(f"Extracted images not found: {images_dir}")
    if args.output.exists() and any(args.output.iterdir()) and not args.overwrite:
        raise SystemExit(f"Refusing to overwrite a non-empty output directory: {args.output} (pass --overwrite).")

    published = {split: load_split(args.source, split) for split in SPLITS}
    for split, pages in published.items():
        print(f"published {split}: {len(pages)} pages, {sum(len(p.lines) for p in pages)} lines, "
              f"{sum(p.dropped_words for p in pages)} ungrouped word(s) dropped")

    if args.split_mode == "published":
        assignment = {"train": published["train"], "val": published["val"], "test": published["test"]}
    else:
        every_page = [page for split in SPLITS for page in published[split]]
        assignment = writer_independent_split(
            every_page, args.test_fraction, args.val_fraction, args.seed
        )
    if args.limit_pages is not None:
        assignment = {name: pages[: args.limit_pages] for name, pages in assignment.items()}

    audit = writer_audit(assignment)
    print(f"\nsplit mode: {args.split_mode}  writer-independent: {audit['writer_independent']}")

    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "split_manifest.json"
    split_records = {}
    if manifest_path.is_file():  # keep the records of splits this run does not touch
        split_records = json.loads(manifest_path.read_text(encoding="utf-8")).get("splits", {})
    for split in OUTPUT_SPLITS:
        if split not in args.splits:
            print(f"{split}: left unchanged")
            continue
        pages = assignment[split]
        rows: list[dict[str, str]] = []
        fractions: list[float] = []
        for page in pages:
            page_rows, page_fractions = write_page_outputs(
                page, split, images_dir, args.output, args.pad_fraction,
                mask_polygons=args.mask_polygons, max_ink_outside=args.max_ink_outside)
            rows.extend(page_rows)
            fractions.extend(page_fractions)
        survival = {f"{t:.2f}": sum(f <= t for f in fractions) for t in REPORT_THRESHOLDS}
        dropped_lines = len(fractions) - len(rows)
        csv_path = args.output / "lines" / f"{split}.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_path", "text", "writer_id", "form_id", "line_id"])
            writer.writeheader()
            writer.writerows(rows)
        split_records[split] = {
            "pages": [page.page_name for page in pages],
            "page_count": len(pages),
            "line_count": len(rows),
            "dropped_lines": dropped_lines,
            "lines_surviving_by_threshold": survival,
            "masked_outside_polygons": args.mask_polygons,
            "max_ink_outside": args.max_ink_outside,
            "writers": audit["writers_per_split"][split],
        }
        print(f"{split}: {len(pages)} pages, {len(rows)} line crops "
              f"({dropped_lines} dropped for ink outside their polygons) -> {csv_path}")
        if fractions:
            print("  would survive: " + ", ".join(f"<={k} {v}" for k, v in survival.items())
                  + f" (of {len(fractions)} lines)")

    manifest = {
        "dataset": "ai-forever/school_notebooks_EN",
        "licence": "MIT",
        "source": str(args.source),
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "split_mode": args.split_mode,
        "seed": args.seed,
        "note": args.note,
        "pad_fraction": args.pad_fraction,
        "line_grouping": "words grouped by COCO group_id (the dataset's line index)",
        "splits": split_records,
        "writer_audit": audit,
    }
    manifest_path = args.output / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nManifest: {manifest_path}")
    if not audit["writer_independent"]:
        print("WARNING: writers are shared between train and val/test; test metrics are writer-dependent.")


if __name__ == "__main__":
    main()
