"""Page-level end-to-end OCR evaluator for real-world images (R0 benchmark).

Usage (Windows PowerShell):
    .venv/Scripts/python.exe scripts/evaluate_realworld.py
        --page bio1  data/user_samples/heldout/bio1.png  data/user_samples/ground_truth/bio1.txt
        --page bio2  data/user_samples/heldout/bio2.png  data/user_samples/ground_truth/bio2.txt
        --page image1  data/user_samples/image1.png  data/user_samples/ground_truth/image1.txt
        --checkpoint outputs/checkpoints/stage1_v2_20261025/best_model
        --decoder beam4_suppress
        --output-dir outputs/evaluation/realworld_r0_20261115

Three metrics per page and in aggregate:
  det         lines detected vs expected (counts only; no per-line box GT for
              user pages, so detection quality is judged by count alone)
  recog       CER/WER on order-aligned (detected, GT) line pairs; a proxy for
              recognition quality using detected crops — conflates partial
              detection errors with recognition errors
  e2e         CER/WER comparing the full concatenated predicted text with the
              full GT text; a missed line counts as all its characters deleted

With ``--gt-crops-dir`` a fourth metric is added for datasets that ship
per-line crop ground truth (school_notebooks, GNHK):
  recog_gt    CER/WER on ground-truth line crops, so the boxes are known to be
              correct. This isolates recognition from detection: compare it
              with ``recog`` to see how much of the error detection causes.

The crops directory holds one subdirectory per page, named exactly like the
page, with one image per written line sorted by filename, in the same reading
order as the page ground-truth text::

    <gt-crops-dir>/<page name>/0001.png, 0002.png, ...

A page whose crop count differs from its ground-truth line count is an error,
because the two could not then be paired. ``scripts/prepare_school_notebooks.py``
writes this layout.

Outputs:
  summary.json              aggregate + per-page results
  per_page.csv              per-page CER/WER table
  pages/<name>_det.png      detection overlay images
  pages/<name>_align.json   detailed line-level alignment
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import APP_CHECKPOINT, APP_DEFAULT_DECODER, DECODERS  # noqa: E402
from src.application.mvp_pipeline import preprocess_page  # noqa: E402
from src.inference.line_detection import detect_text_lines, pad_to_line_aspect  # noqa: E402
from src.inference.trocr_inference import TrOCRInference  # noqa: E402
from src.metrics import compute_cer_wer, normalize_text  # noqa: E402


# ---------------------------------------------------------------------------
# Ground truth
# ---------------------------------------------------------------------------

def load_gt_lines(gt_path: Path) -> list[str]:
    """Read page ground truth text: one written line per file line.

    Blank lines and lines starting with '#' (comments) are skipped.
    """
    lines = []
    for raw in gt_path.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if stripped and not stripped.startswith("#"):
            lines.append(stripped)
    return lines


CROP_SUFFIXES = (".png", ".jpg", ".jpeg")


def gt_crop_paths(crops_dir: Path, name: str, expected_lines: int) -> list[Path]:
    """Ground-truth line crops for one page, in reading order (sorted by filename)."""
    page_dir = crops_dir / name
    if not page_dir.is_dir():
        raise SystemExit(f"No ground-truth crops for page {name!r}: {page_dir} is missing.")
    paths = sorted(p for p in page_dir.iterdir() if p.suffix.lower() in CROP_SUFFIXES)
    if len(paths) != expected_lines:
        raise SystemExit(
            f"Page {name!r}: {len(paths)} ground-truth crop(s) in {page_dir} but "
            f"{expected_lines} ground-truth text line(s); they cannot be paired."
        )
    return paths


# ---------------------------------------------------------------------------
# Character-level edit distance
# ---------------------------------------------------------------------------

def _char_edit_distance(a: str, b: str) -> int:
    """Levenshtein edit distance between two strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for ca in a:
        curr = [prev[0] + 1]
        for j, cb in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


# ---------------------------------------------------------------------------
# Order-preserving line alignment (DP)
# ---------------------------------------------------------------------------

def align_lines(
    gt_lines: list[str],
    det_lines: list[str],
) -> list[tuple[str, str, str]]:
    """Align detected lines to GT lines in reading order using DP.

    Returns a list of (action, gt_text, det_text) tuples where action is:
      "match" — GT line aligned to a detected line
      "miss"  — GT line with no corresponding detected line (pure deletions)
      "extra" — detected line with no corresponding GT line (pure insertions)

    DP cost: miss = len(norm(gt)), extra = len(norm(det)),
             match = edit_dist(norm(gt), norm(det)).
    Uses normalized text for alignment costs; returns original text in tuples.
    """
    ngt = [normalize_text(t) for t in gt_lines]
    ndet = [normalize_text(t) for t in det_lines]
    M, N = len(ngt), len(ndet)

    cost_matrix = [[_char_edit_distance(ngt[i], ndet[j]) for j in range(N)] for i in range(M)]

    INF = float("inf")
    dp = [[INF] * (N + 1) for _ in range(M + 1)]
    dp[0][0] = 0.0
    for i in range(1, M + 1):
        dp[i][0] = dp[i - 1][0] + len(ngt[i - 1])
    for j in range(1, N + 1):
        dp[0][j] = dp[0][j - 1] + len(ndet[j - 1])
    for i in range(1, M + 1):
        for j in range(1, N + 1):
            dp[i][j] = min(
                dp[i - 1][j] + len(ngt[i - 1]),           # miss GT line
                dp[i][j - 1] + len(ndet[j - 1]),           # extra det line
                dp[i - 1][j - 1] + cost_matrix[i - 1][j - 1],  # match
            )

    # Traceback.
    alignment: list[tuple[str, str, str]] = []
    i, j = M, N
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + cost_matrix[i - 1][j - 1]:
            alignment.append(("match", gt_lines[i - 1], det_lines[j - 1]))
            i -= 1
            j -= 1
        elif j > 0 and dp[i][j] == dp[i][j - 1] + len(ndet[j - 1]):
            alignment.append(("extra", "", det_lines[j - 1]))
            j -= 1
        else:
            alignment.append(("miss", gt_lines[i - 1], ""))
            i -= 1
    alignment.reverse()
    return alignment


# ---------------------------------------------------------------------------
# Detection overlay
# ---------------------------------------------------------------------------

def draw_detection_overlay(
    image: Image.Image,
    boxes: list[tuple[int, int, int, int]],
    output_path: Path,
) -> None:
    """Draw numbered green bounding boxes on the image and save it."""
    overlay = image.convert("RGB").copy()
    draw = ImageDraw.Draw(overlay)
    for idx, (x0, y0, x1, y1) in enumerate(boxes, 1):
        draw.rectangle((x0, y0, x1, y1), outline=(0, 220, 60), width=2)
        draw.text((x0 + 4, max(0, y0 - 16)), str(idx), fill=(0, 220, 60))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    overlay.save(output_path)


# ---------------------------------------------------------------------------
# Single-page evaluation
# ---------------------------------------------------------------------------

def evaluate_page(
    name: str,
    image_path: Path,
    gt_path: Path,
    inference: TrOCRInference,
    decoder_opts: dict,
    output_dir: Path,
    batch_size: int = 4,
    gt_crops_dir: Path | None = None,
) -> dict:
    """Run detection + recognition on one page and return a results dict."""
    with Image.open(image_path) as src:
        page_image = src.convert("RGB")

    gt_lines = load_gt_lines(gt_path)

    # --- Detection ---
    detection = detect_text_lines(page_image)
    boxes = detection.boxes

    # Save detection overlay.
    overlay_path = output_dir / "pages" / f"{name}_det.png"
    draw_detection_overlay(page_image, boxes, overlay_path)

    # --- Recognition on detected crops (batch) ---
    crops: list[Image.Image] = []
    for x0, y0, x1, y1 in boxes:
        crop = page_image.crop((x0, y0, x1, y1))
        crop = pad_to_line_aspect(crop)
        crops.append(preprocess_page(crop))

    if crops:
        det_texts = inference.predict_images(crops, batch_size=batch_size, **decoder_opts)
    else:
        det_texts = []

    # --- Recognition on ground-truth crops (boxes known correct) ---
    gt_crop_texts: list[str] = []
    if gt_crops_dir is not None:
        gt_crops = []
        for crop_path in gt_crop_paths(gt_crops_dir, name, len(gt_lines)):
            with Image.open(crop_path) as src:
                gt_crops.append(preprocess_page(pad_to_line_aspect(src.convert("RGB"))))
        if gt_crops:
            gt_crop_texts = inference.predict_images(gt_crops, batch_size=batch_size, **decoder_opts)

    # --- Order-preserving alignment ---
    alignment = align_lines(gt_lines, det_texts)

    matched_gt = [g for a, g, _ in alignment if a == "match"]
    matched_det = [d for a, _, d in alignment if a == "match"]
    n_missed = sum(1 for a, _, _ in alignment if a == "miss")
    n_extra = sum(1 for a, _, _ in alignment if a == "extra")

    # Recognition proxy: CER/WER only on matched pairs.
    recog_cer, recog_wer = 0.0, 0.0
    if matched_gt:
        recog_cer, recog_wer = compute_cer_wer(matched_gt, matched_det)

    # Recognition on ground-truth crops: paired one-to-one, so no alignment needed.
    recog_gt_cer, recog_gt_wer = (
        compute_cer_wer(gt_lines, gt_crop_texts) if gt_crop_texts else (0.0, 0.0)
    )

    # End-to-end: full page text comparison (missed lines count as deletions).
    e2e_cer, e2e_wer = compute_cer_wer(
        [" ".join(gt_lines)],
        [" ".join(det_texts)],
    )

    # --- Save alignment detail ---
    align_path = output_dir / "pages" / f"{name}_align.json"
    with align_path.open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "name": name,
                "gt_lines": gt_lines,
                "det_lines": det_texts,
                "gt_crop_lines": gt_crop_texts,
                "detection_message": detection.message,
                "alignment": [{"action": a, "gt": g, "det": d} for a, g, d in alignment],
            },
            fh,
            ensure_ascii=False,
            indent=2,
        )

    return {
        "name": name,
        "image_path": str(image_path),
        "gt_path": str(gt_path),
        "gt_line_count": len(gt_lines),
        "det_line_count": len(boxes),
        "detection_confidence": round(detection.confidence, 3),
        "detection_message": detection.message,
        "matched_lines": len(matched_gt),
        "missed_lines": n_missed,
        "extra_lines": n_extra,
        "recog_cer": round(recog_cer, 4),
        "recog_wer": round(recog_wer, 4),
        "recog_gt_cer": round(recog_gt_cer, 4),
        "recog_gt_wer": round(recog_gt_wer, 4),
        "gt_crop_count": len(gt_crop_texts),
        "e2e_cer": round(e2e_cer, 4),
        "e2e_wer": round(e2e_wer, 4),
        "overlay_path": str(overlay_path),
        "alignment_path": str(align_path),
    }


# ---------------------------------------------------------------------------
# Aggregate helpers
# ---------------------------------------------------------------------------

def _aggregate_metrics(
    results: list[dict],
    output_dir: Path,
    page_specs: list[tuple[str, Path, Path]],
) -> dict:
    """Recompute aggregate CER/WER from saved alignments and per-page GT."""
    all_gt_joined: list[str] = []
    all_det_joined: list[str] = []
    matched_gt_all: list[str] = []
    matched_det_all: list[str] = []
    gt_crop_refs: list[str] = []
    gt_crop_preds: list[str] = []

    for name, _, gt_path in page_specs:
        gt_lines = load_gt_lines(gt_path)
        align_path = output_dir / "pages" / f"{name}_align.json"
        with align_path.open(encoding="utf-8") as fh:
            align_data = json.load(fh)
        all_gt_joined.append(" ".join(gt_lines))
        all_det_joined.append(" ".join(align_data["det_lines"]))
        crop_lines = align_data.get("gt_crop_lines") or []
        if crop_lines:
            gt_crop_refs.extend(gt_lines)
            gt_crop_preds.extend(crop_lines)
        for entry in align_data["alignment"]:
            if entry["action"] == "match":
                matched_gt_all.append(entry["gt"])
                matched_det_all.append(entry["det"])

    agg_e2e_cer, agg_e2e_wer = compute_cer_wer(all_gt_joined, all_det_joined)
    agg_recog_cer, agg_recog_wer = (
        compute_cer_wer(matched_gt_all, matched_det_all) if matched_gt_all else (0.0, 0.0)
    )
    agg_recog_gt_cer, agg_recog_gt_wer = (
        compute_cer_wer(gt_crop_refs, gt_crop_preds) if gt_crop_preds else (0.0, 0.0)
    )
    return {
        "gt_lines": sum(r["gt_line_count"] for r in results),
        "det_lines": sum(r["det_line_count"] for r in results),
        "matched_lines": sum(r["matched_lines"] for r in results),
        "missed_lines": sum(r["missed_lines"] for r in results),
        "extra_lines": sum(r["extra_lines"] for r in results),
        "recog_cer": round(agg_recog_cer, 4),
        "recog_wer": round(agg_recog_wer, 4),
        "recog_gt_cer": round(agg_recog_gt_cer, 4),
        "recog_gt_wer": round(agg_recog_gt_wer, 4),
        "gt_crop_lines": len(gt_crop_preds),
        "e2e_cer": round(agg_e2e_cer, 4),
        "e2e_wer": round(agg_e2e_wer, 4),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--page", nargs=3, metavar=("NAME", "IMAGE", "GT"),
        action="append", dest="pages",
        help="Page triple: name image_path gt_path. Repeat for each page.",
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=APP_CHECKPOINT,
        help="TrOCR checkpoint directory (default: APP_CHECKPOINT from config.py).",
    )
    parser.add_argument(
        "--decoder", choices=tuple(DECODERS), default=APP_DEFAULT_DECODER,
    )
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default=None,
    )
    parser.add_argument(
        "--batch-size", type=int, default=4,
        help="OCR inference batch size (keep 4 for 8 GB VRAM).",
    )
    parser.add_argument(
        "--gt-crops-dir", type=Path, default=None,
        help="Directory of ground-truth line crops (<dir>/<page>/0001.png, ...) for an "
             "exact recognition-only CER/WER that detection cannot affect.",
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True,
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if not args.pages:
        raise SystemExit("Provide at least one --page name image gt triple.")
    if args.output_dir.exists():
        raise SystemExit(f"Output directory already exists: {args.output_dir}")
    if args.gt_crops_dir is not None and not args.gt_crops_dir.is_dir():
        raise SystemExit(f"Ground-truth crops directory not found: {args.gt_crops_dir}")
    args.output_dir.mkdir(parents=True)

    page_specs: list[tuple[str, Path, Path]] = []
    for name, image_str, gt_str in args.pages:
        image_p, gt_p = Path(image_str), Path(gt_str)
        if not image_p.exists():
            raise SystemExit(f"Image not found: {image_p}")
        if not gt_p.exists():
            raise SystemExit(f"GT file not found: {gt_p}")
        page_specs.append((name, image_p, gt_p))

    print(f"Loading checkpoint: {args.checkpoint}")
    inference = TrOCRInference(checkpoint_path=str(args.checkpoint), device=args.device)
    decoder_opts = dict(DECODERS[args.decoder])
    print(f"Decoder: {args.decoder}  |  Pages: {[n for n, _, _ in page_specs]}\n")

    results: list[dict] = []
    for name, image_path, gt_path in page_specs:
        print(f"  {name} ...", end=" ", flush=True)
        result = evaluate_page(
            name, image_path, gt_path, inference, decoder_opts,
            args.output_dir, batch_size=args.batch_size,
            gt_crops_dir=args.gt_crops_dir,
        )
        results.append(result)
        gt_crop_part = (
            f"| recog_gt CER {result['recog_gt_cer']:.1%} WER {result['recog_gt_wer']:.1%} "
            if result["gt_crop_count"] else ""
        )
        print(
            f"det {result['det_line_count']}/{result['gt_line_count']} "
            f"matched {result['matched_lines']} missed {result['missed_lines']} extra {result['extra_lines']} "
            f"| recog CER {result['recog_cer']:.1%} WER {result['recog_wer']:.1%} "
            f"{gt_crop_part}"
            f"| e2e CER {result['e2e_cer']:.1%} WER {result['e2e_wer']:.1%}"
        )

    agg = _aggregate_metrics(results, args.output_dir, page_specs)

    summary = {
        "checkpoint": str(args.checkpoint),
        "decoder": args.decoder,
        "date": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "pages": len(page_specs),
        "aggregate": agg,
        "per_page": results,
    }
    summary_path = args.output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    csv_path = args.output_dir / "per_page.csv"
    fieldnames = [
        "name", "gt_lines", "det_lines", "matched", "missed", "extra",
        "recog_cer", "recog_wer", "recog_gt_cer", "recog_gt_wer", "e2e_cer", "e2e_wer",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({
                "name": r["name"], "gt_lines": r["gt_line_count"],
                "det_lines": r["det_line_count"], "matched": r["matched_lines"],
                "missed": r["missed_lines"], "extra": r["extra_lines"],
                "recog_cer": r["recog_cer"], "recog_wer": r["recog_wer"],
                "recog_gt_cer": r["recog_gt_cer"], "recog_gt_wer": r["recog_gt_wer"],
                "e2e_cer": r["e2e_cer"], "e2e_wer": r["e2e_wer"],
            })

    agg_gt_crop_part = (
        f"| recog_gt CER {agg['recog_gt_cer']:.1%} WER {agg['recog_gt_wer']:.1%} "
        if agg["gt_crop_lines"] else ""
    )
    print(
        f"\nAggregate ({len(page_specs)} pages): "
        f"det {agg['det_lines']}/{agg['gt_lines']} "
        f"| recog CER {agg['recog_cer']:.1%} WER {agg['recog_wer']:.1%} "
        f"{agg_gt_crop_part}"
        f"| e2e CER {agg['e2e_cer']:.1%} WER {agg['e2e_wer']:.1%}"
    )
    print(f"Summary : {summary_path}")
    print(f"Overlays: {args.output_dir / 'pages' / ''}")


if __name__ == "__main__":
    main()
