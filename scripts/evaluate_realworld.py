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

With ``--nbest N`` the N best beams per detected line are saved
(``pages/<name>_nbest.jsonl``). Adding ``--rescore-lm`` picks one of them with
a word language model instead of the beam's own top-1
(``src/lm/rescore.py``: ocr_log_prob + lambda * lm_log_prob + beta * tokens)
and every metric is reported twice, raw and rescored. Tune the weights on a
line benchmark first (``scripts/rescore_nbest.py``) and pass the tuned values
here: there are far too few real-page lines to tune on.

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
from src.lm.rescore import RescoreWeights, load_lms, rescore_lines  # noqa: E402
from src.metrics import compute_cer_wer, normalize_text, strip_list_marker  # noqa: E402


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

def line_metrics(gt_lines: list[str], det_texts: list[str]) -> dict:
    """Alignment plus the recognition and end-to-end metrics for one set of detected lines.

    Every rate is given twice. The ``*_nomarker`` fields drop one leading list
    marker from both the transcript and the reading, because a real page
    carries bullets its transcript does not: `bio2` writes a hand-drawn
    triangle in front of six lines, so scoring them makes a faithful reading
    look like an error. The plain fields keep the old meaning so earlier runs
    stay comparable.
    """
    alignment = align_lines(gt_lines, det_texts)
    matched_gt = [g for a, g, _ in alignment if a == "match"]
    matched_det = [d for a, _, d in alignment if a == "match"]
    result = {
        "alignment": alignment,
        "matched_lines": len(matched_gt),
        "missed_lines": sum(1 for a, _, _ in alignment if a == "miss"),
        "extra_lines": sum(1 for a, _, _ in alignment if a == "extra"),
    }
    for suffix, markers in (("", False), ("_nomarker", True)):
        recog = compute_cer_wer(matched_gt, matched_det, ignore_list_markers=markers) if matched_gt else (0.0, 0.0)
        # End to end the page is one string, so each line is stripped first.
        join = (lambda lines: " ".join(strip_list_marker(line) for line in lines)) if markers else " ".join
        e2e = compute_cer_wer([join(gt_lines)], [join(det_texts)])
        result[f"recog_cer{suffix}"], result[f"recog_wer{suffix}"] = round(recog[0], 4), round(recog[1], 4)
        result[f"e2e_cer{suffix}"], result[f"e2e_wer{suffix}"] = round(e2e[0], 4), round(e2e[1], 4)
    return result


def _word_errors(reference: str, hypothesis: str) -> int:
    """Word errors between two lines under the shared metric normalization."""
    return _char_edit_distance(normalize_text(reference).split(), normalize_text(hypothesis).split())


def rescoring_changes(alignment: list[tuple[str, str, str]], raw: list[str], rescored: list[str]) -> dict:
    """How the rescored lines compare with the raw ones, pairing each detected line with the GT line the raw run matched it to.

    Only matched lines can be scored; a changed line that the raw run left
    unmatched is counted as changed but neither better nor worse.
    """
    gt_of_det: dict[int, str] = {}
    index = 0
    for action, gt, _ in alignment:
        if action == "miss":
            continue
        if action == "match":
            gt_of_det[index] = gt
        index += 1
    changed = better_wer = worse_wer = better_cer = worse_cer = 0
    for position, (before, after) in enumerate(zip(raw, rescored)):
        if before == after:
            continue
        changed += 1
        gt = gt_of_det.get(position)
        if gt is None:
            continue
        delta_w = _word_errors(gt, after) - _word_errors(gt, before)
        delta_c = (_char_edit_distance(normalize_text(gt), normalize_text(after))
                   - _char_edit_distance(normalize_text(gt), normalize_text(before)))
        better_wer += delta_w < 0
        worse_wer += delta_w > 0
        better_cer += delta_c < 0
        worse_cer += delta_c > 0
    return {"changed_lines": changed, "better_wer": int(better_wer), "worse_wer": int(worse_wer),
            "better_cer": int(better_cer), "worse_cer": int(worse_cer)}


def evaluate_page(
    name: str,
    image_path: Path,
    gt_path: Path,
    inference: TrOCRInference,
    decoder_opts: dict,
    output_dir: Path,
    batch_size: int = 4,
    gt_crops_dir: Path | None = None,
    nbest: int | None = None,
    lm: object | None = None,
    weights: RescoreWeights | None = None,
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

    nbest_lists: list[list[dict]] = []
    if not crops:
        det_texts = []
    elif nbest is None:
        det_texts = inference.predict_images(crops, batch_size=batch_size, **decoder_opts)
    else:
        nbest_lists = inference.predict_nbest(crops, num_hypotheses=nbest, batch_size=batch_size, **decoder_opts)
        det_texts = [str(hypotheses[0]["text"]) for hypotheses in nbest_lists]

    # --- Recognition on ground-truth crops (boxes known correct) ---
    gt_crop_texts: list[str] = []
    if gt_crops_dir is not None:
        gt_crops = []
        for crop_path in gt_crop_paths(gt_crops_dir, name, len(gt_lines)):
            with Image.open(crop_path) as src:
                gt_crops.append(preprocess_page(pad_to_line_aspect(src.convert("RGB"))))
        if gt_crops:
            gt_crop_texts = inference.predict_images(gt_crops, batch_size=batch_size, **decoder_opts)

    # --- Order-preserving alignment and metrics (raw beam top-1) ---
    raw = line_metrics(gt_lines, det_texts)
    alignment = raw["alignment"]

    # Recognition on ground-truth crops: paired one-to-one, so no alignment needed.
    recog_gt_cer, recog_gt_wer = (
        compute_cer_wer(gt_lines, gt_crop_texts) if gt_crop_texts else (0.0, 0.0)
    )
    recog_gt_cer_nomarker, recog_gt_wer_nomarker = (
        compute_cer_wer(gt_lines, gt_crop_texts, ignore_list_markers=True) if gt_crop_texts else (0.0, 0.0)
    )

    # --- The same page with the LM-rescored pick of each n-best list ---
    rescored: dict | None = None
    if lm is not None and weights is not None and nbest_lists:
        rescored_texts = rescore_lines(nbest_lists, lm, weights)
        rescored = line_metrics(gt_lines, rescored_texts)
        rescored["det_lines"] = rescored_texts
        rescored["changes_vs_raw"] = rescoring_changes(alignment, det_texts, rescored_texts)
        rescored["weights"] = weights.as_dict()

    if nbest_lists:
        nbest_path = output_dir / "pages" / f"{name}_nbest.jsonl"
        nbest_path.parent.mkdir(parents=True, exist_ok=True)
        with nbest_path.open("w", encoding="utf-8") as fh:
            for position, hypotheses in enumerate(nbest_lists):
                fh.write(json.dumps({"line_id": f"{name}-{position + 1:04d}", "nbest": hypotheses},
                                    ensure_ascii=False) + "\n")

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
                **({"rescored": {
                    "det_lines": rescored["det_lines"],
                    "alignment": [{"action": a, "gt": g, "det": d} for a, g, d in rescored["alignment"]],
                    "changes_vs_raw": rescored["changes_vs_raw"],
                    "weights": rescored["weights"],
                }} if rescored is not None else {}),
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
        "matched_lines": raw["matched_lines"],
        "missed_lines": raw["missed_lines"],
        "extra_lines": raw["extra_lines"],
        **{key: raw[key] for key in
           ("recog_cer", "recog_wer", "recog_cer_nomarker", "recog_wer_nomarker",
            "e2e_cer", "e2e_wer", "e2e_cer_nomarker", "e2e_wer_nomarker")},
        "recog_gt_cer": round(recog_gt_cer, 4),
        "recog_gt_wer": round(recog_gt_wer, 4),
        "recog_gt_cer_nomarker": round(recog_gt_cer_nomarker, 4),
        "recog_gt_wer_nomarker": round(recog_gt_wer_nomarker, 4),
        "gt_crop_count": len(gt_crop_texts),
        "overlay_path": str(overlay_path),
        "alignment_path": str(align_path),
        **({"rescored": {key: rescored[key] for key in
                         ("matched_lines", "missed_lines", "extra_lines", "recog_cer", "recog_wer",
                          "recog_cer_nomarker", "recog_wer_nomarker", "e2e_cer", "e2e_wer",
                          "e2e_cer_nomarker", "e2e_wer_nomarker", "changes_vs_raw", "weights")}}
           if rescored is not None else {}),
    }


# ---------------------------------------------------------------------------
# Aggregate helpers
# ---------------------------------------------------------------------------

def _aggregate_metrics(
    results: list[dict],
    output_dir: Path,
    page_specs: list[tuple[str, Path, Path]],
    variant: str | None = None,
) -> dict:
    """Recompute aggregate CER/WER from saved alignments and per-page GT.

    ``variant="rescored"`` reads the rescored lines saved beside the raw ones.
    """
    # Kept as line lists, not joined strings: a page's markers sit at the start
    # of each line, so they have to be stripped before the page is joined.
    all_gt_lines: list[list[str]] = []
    all_det_lines: list[list[str]] = []
    matched_gt_all: list[str] = []
    matched_det_all: list[str] = []
    gt_crop_refs: list[str] = []
    gt_crop_preds: list[str] = []

    for name, _, gt_path in page_specs:
        gt_lines = load_gt_lines(gt_path)
        align_path = output_dir / "pages" / f"{name}_align.json"
        with align_path.open(encoding="utf-8") as fh:
            align_data = json.load(fh)
        crop_lines_source = align_data
        if variant is not None:
            align_data = align_data[variant]
        all_gt_lines.append(gt_lines)
        all_det_lines.append(list(align_data["det_lines"]))
        crop_lines = crop_lines_source.get("gt_crop_lines") or []
        if crop_lines:
            gt_crop_refs.extend(gt_lines)
            gt_crop_preds.extend(crop_lines)
        for entry in align_data["alignment"]:
            if entry["action"] == "match":
                matched_gt_all.append(entry["gt"])
                matched_det_all.append(entry["det"])

    rates: dict[str, float] = {}
    for suffix, markers in (("", False), ("_nomarker", True)):
        def join(pages: list[list[str]], markers: bool = markers) -> list[str]:
            return [" ".join(strip_list_marker(line) if markers else line for line in page) for page in pages]

        e2e = compute_cer_wer(join(all_gt_lines), join(all_det_lines))
        recog = (compute_cer_wer(matched_gt_all, matched_det_all, ignore_list_markers=markers)
                 if matched_gt_all else (0.0, 0.0))
        crops = (compute_cer_wer(gt_crop_refs, gt_crop_preds, ignore_list_markers=markers)
                 if gt_crop_preds else (0.0, 0.0))
        for name, (cer, wer) in (("e2e", e2e), ("recog", recog), ("recog_gt", crops)):
            rates[f"{name}_cer{suffix}"], rates[f"{name}_wer{suffix}"] = round(cer, 4), round(wer, 4)
    def total(key: str) -> int:
        return sum((r["rescored"] if variant == "rescored" else r)[key] for r in results)

    return {
        "gt_lines": sum(r["gt_line_count"] for r in results),
        "det_lines": sum(r["det_line_count"] for r in results),
        "matched_lines": total("matched_lines"),
        "missed_lines": total("missed_lines"),
        "extra_lines": total("extra_lines"),
        **rates,
        "gt_crop_lines": len(gt_crop_preds),
        **({"changes_vs_raw": {
            key: sum(r["rescored"]["changes_vs_raw"][key] for r in results)
            for key in ("changed_lines", "better_wer", "worse_wer", "better_cer", "worse_cer")}}
           if variant == "rescored" else {}),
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
        "--nbest", type=int, default=None,
        help="Save the N best beams per detected line (pages/<page>_nbest.jsonl); "
             "the decoder must have at least N beams. Required for --rescore-lm.",
    )
    parser.add_argument(
        "--rescore-lm", type=Path, nargs="+", default=None,
        help="One or two LM directories; the n-best pick is rescored with them "
             "instead of taking the beam top-1. Both raw and rescored metrics are reported.",
    )
    parser.add_argument("--rescore-lambda", type=float, default=None, help="LM weight, tuned elsewhere (required with --rescore-lm).")
    parser.add_argument("--rescore-beta", type=float, default=None, help="Per-token weight, tuned elsewhere (required with --rescore-lm).")
    parser.add_argument("--rescore-mix", type=float, default=1.0, help="Weight of the first LM when two are given.")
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
    if args.nbest is not None and args.nbest > int(DECODERS[args.decoder]["num_beams"]):
        raise SystemExit(f"--nbest {args.nbest} needs a decoder with at least {args.nbest} beams; "
                         f"{args.decoder} has {DECODERS[args.decoder]['num_beams']}.")
    lm, weights = None, None
    if args.rescore_lm is not None:
        if args.nbest is None or args.rescore_lambda is None or args.rescore_beta is None:
            raise SystemExit("--rescore-lm needs --nbest, --rescore-lambda and --rescore-beta "
                             "(tune the weights with scripts/rescore_nbest.py, never on these pages).")
        weights = RescoreWeights(lam=args.rescore_lambda, beta=args.rescore_beta, mix=args.rescore_mix)
        print(f"Rescoring with {[str(path) for path in args.rescore_lm]} and {weights.as_dict()}")
        lm = load_lms(args.rescore_lm, args.rescore_mix)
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
            nbest=args.nbest, lm=lm, weights=weights,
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
            f"| e2e CER {result['e2e_cer']:.1%} WER {result['e2e_wer']:.1%} "
            f"(no markers {result['e2e_cer_nomarker']:.1%}/{result['e2e_wer_nomarker']:.1%})"
        )

    agg = _aggregate_metrics(results, args.output_dir, page_specs)
    agg_rescored = (_aggregate_metrics(results, args.output_dir, page_specs, variant="rescored")
                    if lm is not None else None)

    summary = {
        "checkpoint": str(args.checkpoint),
        "decoder": args.decoder,
        "date": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "pages": len(page_specs),
        "nbest": args.nbest,
        "rescoring": ({"lms": [str(path) for path in args.rescore_lm], **weights.as_dict()}
                      if lm is not None else None),
        "aggregate": agg,
        "aggregate_rescored": agg_rescored,
        "per_page": results,
    }
    summary_path = args.output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    csv_path = args.output_dir / "per_page.csv"
    fieldnames = [
        "name", "gt_lines", "det_lines", "matched", "missed", "extra",
        "recog_cer", "recog_wer", "recog_gt_cer", "recog_gt_wer", "e2e_cer", "e2e_wer",
        "recog_cer_nomarker", "recog_wer_nomarker", "recog_gt_cer_nomarker", "recog_gt_wer_nomarker",
        "e2e_cer_nomarker", "e2e_wer_nomarker",
    ]
    if lm is not None:
        fieldnames += ["rescored_recog_cer", "rescored_recog_wer", "rescored_e2e_cer",
                       "rescored_e2e_wer", "rescored_changed_lines", "rescored_better_wer", "rescored_worse_wer"]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({
                "name": r["name"], "gt_lines": r["gt_line_count"],
                "det_lines": r["det_line_count"], "matched": r["matched_lines"],
                "missed": r["missed_lines"], "extra": r["extra_lines"],
                **{key: r[key] for key in (
                    "recog_cer", "recog_wer", "recog_gt_cer", "recog_gt_wer", "e2e_cer", "e2e_wer",
                    "recog_cer_nomarker", "recog_wer_nomarker", "recog_gt_cer_nomarker",
                    "recog_gt_wer_nomarker", "e2e_cer_nomarker", "e2e_wer_nomarker")},
                **({
                    "rescored_recog_cer": r["rescored"]["recog_cer"],
                    "rescored_recog_wer": r["rescored"]["recog_wer"],
                    "rescored_e2e_cer": r["rescored"]["e2e_cer"],
                    "rescored_e2e_wer": r["rescored"]["e2e_wer"],
                    "rescored_changed_lines": r["rescored"]["changes_vs_raw"]["changed_lines"],
                    "rescored_better_wer": r["rescored"]["changes_vs_raw"]["better_wer"],
                    "rescored_worse_wer": r["rescored"]["changes_vs_raw"]["worse_wer"],
                } if lm is not None else {}),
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
        f"| e2e CER {agg['e2e_cer']:.1%} WER {agg['e2e_wer']:.1%} "
        f"(no markers {agg['e2e_cer_nomarker']:.1%}/{agg['e2e_wer_nomarker']:.1%})"
    )
    if agg_rescored is not None:
        print(
            f"Rescored ({len(page_specs)} pages): "
            f"recog CER {agg_rescored['recog_cer']:.1%} WER {agg_rescored['recog_wer']:.1%} "
            f"| e2e CER {agg_rescored['e2e_cer']:.1%} WER {agg_rescored['e2e_wer']:.1%} "
            f"| {agg_rescored['changes_vs_raw']}"
        )
    print(f"Summary : {summary_path}")
    print(f"Overlays: {args.output_dir / 'pages' / ''}")


if __name__ == "__main__":
    main()
