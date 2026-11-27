"""Build ground-truth line crops for the user's real pages, to separate segmentation error from recognition error.

``scripts/evaluate_realworld.py --gt-crops-dir`` scores a checkpoint on crops
whose boxes are known to be right, so the gap between that and the end-to-end
number is what line detection costs. school_notebooks and GNHK ship such crops;
the user's own pages never had any, so this makes them.

Two steps, because a proposal has to be looked at before it is trusted:

1. ``--propose`` runs the app's own line detector over the page and writes its
   boxes as a spec, plus an overlay image. The detector is the proposal only:
   where it is wrong is exactly what these crops exist to measure, so a page
   whose box count differs from its transcript says so loudly.
2. ``--build`` cuts the crops a spec describes and writes a fresh overlay.

Between the two, **look at the overlay and fix the spec by hand**: the spec is
plain JSON, ``{"<page>": {"boxes": [[x0, y0, x1, y1], ...]}}``, one box per
transcript line in reading order. The crops are only as good as that check, so
a run records the spec it used next to them.

Every proposed box is tightened to the writing inside it with the app's own
``trim_box_to_ink``, because a loose box is itself a recognition error
(``docs/REAL_WORLD_PLAN.md`` section 5) and these crops exist to take that out
of the measurement. ``--retrim`` tightens boxes added by hand the same way.

    .venv/Scripts/python.exe scripts/make_gold_line_crops.py --propose --out data/derived/user_pages_gt_crops
    .venv/Scripts/python.exe scripts/make_gold_line_crops.py --build   --out data/derived/user_pages_gt_crops
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_release import user_pages  # noqa: E402
from scripts.evaluate_realworld import load_gt_lines  # noqa: E402
from src.inference.line_detection import detect_text_lines, trim_box_to_ink  # noqa: E402

SPEC_NAME = "line_boxes.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="Directory for the spec, the crops and the overlays.")
    parser.add_argument("--propose", action="store_true", help="Write a spec from the row ink profile (step 1).")
    parser.add_argument("--build", action="store_true", help="Cut the crops the spec describes (step 2).")
    parser.add_argument("--pages", nargs="*", default=None, help="Limit to these page names.")
    parser.add_argument("--pad", type=int, default=0, help="Extra pixels of paper kept around each box.")
    parser.add_argument("--retrim", action="store_true",
                        help="With --build, tighten every spec box to its ink again (run after editing boxes by hand).")
    return parser.parse_args(argv)


def detector_boxes(image: Image.Image) -> list[tuple[int, int, int, int]]:
    """The app's detected line boxes, tightened to their ink, in reading order.

    Show-through from the back of a sheet defeats a plain ink profile (``akd``
    is one written line over a page of ghost writing), and the detector already
    handles it.
    """
    boxes = sorted(detect_text_lines(image).boxes, key=lambda box: box[1])
    return [tuple(int(v) for v in trim_box_to_ink(image, box)) for box in boxes]


def ink_profile(image: Image.Image) -> np.ndarray:
    """Per-row ink weight, with the page's ruled lines and its darkest column suppressed.

    A ruled line is a row that is dark almost all the way across; writing is
    dark in bursts. Subtracting the row's median darkness removes the rule and
    any show-through that runs the full width.
    """
    grey = np.asarray(image.convert("L"), dtype=np.float32)
    paper = float(np.percentile(grey, 85))
    darkness = np.clip(paper - grey, 0, None)
    # A ruled line is uniform across the row: its median is close to its mean.
    row_median = np.median(darkness, axis=1, keepdims=True)
    writing = np.clip(darkness - row_median, 0, None)
    return writing.sum(axis=1)


def smooth(profile: np.ndarray, window: int) -> np.ndarray:
    if window < 2:
        return profile
    kernel = np.ones(window, dtype=np.float32) / window
    return np.convolve(profile, kernel, mode="same")


def propose_bands(image: Image.Image, count: int) -> tuple[list[tuple[int, int]], tuple[int, int]]:
    """``count`` text bands, lowest-ink rows first as the cuts, plus the writing's x range."""
    profile = smooth(ink_profile(image), max(3, image.height // 200))
    threshold = profile.max() * 0.08
    # Every maximal run above the threshold is a candidate line.
    above = profile > threshold
    runs: list[list[int]] = []
    for y, flag in enumerate(above):
        if flag and (not runs or runs[-1][1] != y - 1):
            runs.append([y, y])
        elif flag:
            runs[-1][1] = y
    runs = [run for run in runs if run[1] - run[0] >= 3]
    # Too many runs: merge the closest neighbours. Too few: split the tallest.
    while len(runs) > count and len(runs) > 1:
        gaps = [runs[i + 1][0] - runs[i][1] for i in range(len(runs) - 1)]
        i = int(np.argmin(gaps))
        runs[i] = [runs[i][0], runs[i + 1][1]]
        del runs[i + 1]
    while len(runs) < count and runs:
        i = int(np.argmax([run[1] - run[0] for run in runs]))
        top, bottom = runs[i]
        middle = (top + bottom) // 2
        runs[i : i + 1] = [[top, middle], [middle + 1, bottom]]
    columns = np.asarray(image.convert("L"), dtype=np.float32)
    paper = float(np.percentile(columns, 85))
    column_ink = np.clip(paper - columns, 0, None).sum(axis=0)
    strong = np.flatnonzero(column_ink > column_ink.max() * 0.05)
    x_range = (int(strong[0]), int(strong[-1]) + 1) if strong.size else (0, image.width)
    return [(int(top), int(bottom)) for top, bottom in runs], x_range


def overlay(image: Image.Image, boxes: list[tuple[int, int, int, int]], path: Path) -> None:
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    for index, (x0, y0, x1, y1) in enumerate(boxes, 1):
        draw.rectangle((x0, y0, x1, y1), outline=(220, 20, 60), width=3)
        draw.text((max(0, x0 - 18), max(0, y0)), str(index), fill=(220, 20, 60))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def boxes_of(spec: dict, image: Image.Image, pad: int) -> list[tuple[int, int, int, int]]:
    """The spec's boxes, padded and clipped to the page."""
    return [(max(0, int(x0) - pad), max(0, int(y0) - pad),
             min(image.width, int(x1) + pad), min(image.height, int(y1) + pad))
            for x0, y0, x1, y1 in spec["boxes"]]


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.propose == args.build:
        raise SystemExit("Choose exactly one of --propose and --build.")
    args.out.mkdir(parents=True, exist_ok=True)
    spec_path = args.out / SPEC_NAME
    pages = [page for page in user_pages() if args.pages is None or page[0] in args.pages]

    if args.propose:
        spec = json.loads(spec_path.read_text(encoding="utf-8")) if spec_path.is_file() else {}
        for name, image_path, gt_path in pages:
            with Image.open(image_path) as source:
                image = source.convert("RGB")
            expected = len(load_gt_lines(gt_path))
            boxes = detector_boxes(image)
            spec[name] = {"boxes": [list(box) for box in boxes]}
            overlay(image, boxes_of(spec[name], image, args.pad), args.out / "overlays" / f"{name}.png")
            print(f"{name}: {len(boxes)} box(es) for {expected} transcript line(s)"
                  f"{'' if len(boxes) == expected else '   <-- FIX THIS BY HAND'}")
        spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        print(f"\nSpec: {spec_path}\nOverlays: {args.out / 'overlays'}\nCheck them, edit the spec, then --build.")
        return

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    total = 0
    for name, image_path, gt_path in pages:
        if name not in spec:
            raise SystemExit(f"No boxes for page {name!r} in {spec_path}.")
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        expected = len(load_gt_lines(gt_path))
        boxes = boxes_of(spec[name], image, args.pad)
        if args.retrim:
            boxes = [tuple(int(v) for v in trim_box_to_ink(image, box)) for box in boxes]
            spec[name]["boxes"] = [list(box) for box in boxes]
        if len(boxes) != expected:
            raise SystemExit(f"Page {name!r}: {len(boxes)} box(es) but {expected} transcript line(s); "
                             f"they could not be paired.")
        page_dir = args.out / name
        page_dir.mkdir(parents=True, exist_ok=True)
        for old in page_dir.glob("*.png"):
            old.unlink()
        for index, box in enumerate(boxes, 1):
            image.crop(box).save(page_dir / f"{index:04d}.png")
        overlay(image, boxes, args.out / "overlays" / f"{name}.png")
        total += len(boxes)
        print(f"{name}: {len(boxes)} crop(s) -> {page_dir}")
    if args.retrim:
        spec_path.write_text(json.dumps(spec, indent=2) + chr(10), encoding="utf-8")
    print(f"\n{total} crop(s) in {args.out}. Boxes: {spec_path}")


if __name__ == "__main__":
    main()
