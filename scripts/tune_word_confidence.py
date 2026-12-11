"""Tune the doubtful-word threshold on validation lines.

Decodes a seeded random sample of validation lines with per-word confidence,
labels each predicted word correct or wrong (case-insensitive alignment with
the reference), then picks thresholds on one half of the lines and reports on
the other half. The goal is a flag rule that marks at most ``--max-correct-flagged``
of correct words while catching as many wrong words as possible.

    .\\.venv\\Scripts\\python.exe scripts\\tune_word_confidence.py --lines 500 --output-dir outputs\\evaluation\\word_confidence_val500_20261024
    .\\.venv\\Scripts\\python.exe scripts\\tune_word_confidence.py --words-csv <dir>\\words.csv --output-dir <new dir>   # re-analyse only
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_ocr_checkpoints import _image_path, _prepare  # noqa: E402
from src.config import APP_CHECKPOINT, APP_DEFAULT_DECODER, DECODERS  # noqa: E402
from src.metrics import normalize_text  # noqa: E402

THRESHOLDS = np.round(np.arange(0.01, 1.0, 0.01), 2)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lines", type=int, default=500)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--checkpoint", type=Path, default=APP_CHECKPOINT)
    parser.add_argument("--decoder", choices=tuple(DECODERS), default=APP_DEFAULT_DECODER)
    parser.add_argument("--preprocessing", default="autocontrast_grayscale")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-correct-flagged", type=float, default=0.10)
    parser.add_argument("--words-csv", type=Path, default=None, help="Skip decoding; analyse an existing words.csv.")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def label_words(reference: str, predicted: list[str]) -> list[bool]:
    """True for each predicted word that aligns exactly (case-insensitive) with a reference word."""
    ref = normalize_text(reference).split()
    hyp = [normalize_text(word) for word in predicted]
    correct = [False] * len(hyp)
    for tag, i1, i2, _j1, _j2 in SequenceMatcher(a=hyp, b=ref, autojunk=False).get_opcodes():
        if tag == "equal":
            for index in range(i1, i2):
                correct[index] = True
    return correct


def rule_flags(rows: list[dict], rule: str, first: float, other: float, doubt: float = 0.0) -> np.ndarray:
    """Apply a flag rule: confidence below ``first`` (first word) / ``other`` (later words),
    or, for the ``doubtful`` rule, doubtful and below ``doubt``."""
    confidence = np.array([row["confidence"] for row in rows])
    is_first = np.array([row["is_first"] for row in rows])
    doubtful = np.array([row["doubtful"] for row in rows])
    flags = confidence < np.where(is_first, first, other)
    if rule == "doubtful":
        flags |= doubtful & (confidence < doubt)
    return flags


def score(rows: list[dict], flags: np.ndarray) -> dict[str, float]:
    correct = np.array([row["correct"] for row in rows])
    flagged_correct = float(flags[correct].mean()) if correct.any() else 0.0
    caught_wrong = float(flags[~correct].mean()) if (~correct).any() else 0.0
    precision = float((~correct)[flags].mean()) if flags.any() else 0.0
    return {"correct_flagged": flagged_correct, "wrong_caught": caught_wrong, "flag_precision": precision,
            "correct_words": int(correct.sum()), "wrong_words": int((~correct).sum())}


def fit(rows: list[dict], rule: str, budget: float) -> dict[str, float]:
    """Thresholds with the best wrong-word catch rate whose correct-word flag rate stays within budget."""
    best: tuple[float, dict[str, float]] | None = None
    firsts = THRESHOLDS if rule == "first_word" else [None]
    doubts = THRESHOLDS[::5] if rule == "doubtful" else [0.0]
    for other in THRESHOLDS:
        for first in firsts:
            for doubt in doubts:
                if rule == "doubtful" and doubt <= other:
                    continue
                params = {"first": other if first is None else float(first), "other": float(other), "doubt": float(doubt)}
                result = score(rows, rule_flags(rows, rule, params["first"], params["other"], params["doubt"]))
                if result["correct_flagged"] <= budget and (best is None or result["wrong_caught"] > best[0]):
                    best = (result["wrong_caught"], params)
    return best[1] if best else {"first": 0.0, "other": 0.0, "doubt": 0.0}


def decode(args: argparse.Namespace) -> list[dict]:
    split_path = PROJECT_ROOT / "data" / "processed" / "validation.csv"
    with split_path.open(newline="", encoding="utf-8") as handle:
        lines = list(csv.DictReader(handle))
    lines = random.Random(args.seed).sample(lines, min(args.lines, len(lines)))
    from src.inference.trocr_inference import TrOCRInference

    inference = TrOCRInference(args.checkpoint, local_files_only=True)
    rows: list[dict] = []
    for start in range(0, len(lines), args.batch_size):
        batch = lines[start:start + args.batch_size]
        images = []
        for line in batch:
            with Image.open(_image_path(split_path, line["image_path"])) as source:
                images.append(_prepare(source, args.preprocessing))
        for line, result in zip(batch, inference.predict_with_confidence(images, batch_size=args.batch_size, **DECODERS[args.decoder])):
            labels = label_words(line["text"], [word.word for word in result.words])
            for index, (word, correct) in enumerate(zip(result.words, labels)):
                rows.append({
                    "line_id": line["line_id"], "writer_id": line["writer_id"], "word_index": index,
                    "word": word.word, "confidence": word.confidence, "mean_confidence": word.mean_confidence,
                    "doubtful": word.doubtful, "is_first": index == 0, "correct": correct,
                    "alternatives": " | ".join(word.alternatives), "reference": line["text"],
                })
        if (start // args.batch_size) % 25 == 0:
            print(f"decoded {min(start + args.batch_size, len(lines))}/{len(lines)} lines", flush=True)
    return rows


def source_provenance(args: argparse.Namespace) -> dict[str, object]:
    """Which checkpoint and decoder the words being analysed actually came from.

    In ``--words-csv`` mode nothing is decoded, so ``--checkpoint`` and
    ``--decoder`` are whatever their defaults happen to be (APP_CHECKPOINT) and
    describe the *current config*, not the words. Inherit them from the
    summary.json written beside the words.csv instead, so a re-analysis can
    never be labelled with the wrong checkpoint (hard rule 7).
    """
    if args.words_csv is None:
        return {"checkpoint": str(args.checkpoint), "decoder": args.decoder,
                "preprocessing": args.preprocessing}
    source = args.words_csv.resolve().parent / "summary.json"
    if not source.is_file():
        raise SystemExit(
            f"--words-csv needs the summary.json written beside it to know which checkpoint "
            f"produced the words; not found: {source}")
    origin = json.loads(source.read_text(encoding="utf-8"))
    missing = [key for key in ("checkpoint", "decoder", "preprocessing") if key not in origin]
    if missing:
        raise SystemExit(f"{source} does not record {', '.join(missing)}; cannot label the re-analysis.")
    return {"checkpoint": origin["checkpoint"], "decoder": origin["decoder"],
            "preprocessing": origin["preprocessing"],
            "words_csv": str(args.words_csv.resolve()),
            "reanalysis_of": str(source)}


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite: {output_dir}")
    if args.words_csv is not None:
        with args.words_csv.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        for row in rows:
            row["confidence"] = float(row["confidence"])
            for key in ("doubtful", "is_first", "correct"):
                row[key] = row[key] == "True"
    else:
        rows = decode(args)
    output_dir.mkdir(parents=True)
    if args.words_csv is None:
        with (output_dir / "words.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    line_ids = sorted({row["line_id"] for row in rows})
    random.Random(args.seed).shuffle(line_ids)
    tune_ids = set(line_ids[: len(line_ids) // 2])
    tune = [row for row in rows if row["line_id"] in tune_ids]
    report = [row for row in rows if row["line_id"] not in tune_ids]
    provenance = source_provenance(args)
    summary: dict[str, object] = {
        "split": "validation", "lines": len(line_ids), "words": len(rows), "seed": args.seed,
        **provenance,
        "budget_correct_flagged": args.max_correct_flagged,
        "tune_lines": len(tune_ids), "report_lines": len(line_ids) - len(tune_ids),
        "rules": {},
    }
    for rule in ("single", "first_word", "doubtful"):
        params = fit(tune, rule, args.max_correct_flagged)
        summary["rules"][rule] = {
            "thresholds": params,
            "tune": score(tune, rule_flags(tune, rule, params["first"], params["other"], params["doubt"])),
            "report": score(report, rule_flags(report, rule, params["first"], params["other"], params["doubt"])),
        }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
