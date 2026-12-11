"""Compare the PyTorch checkpoint with its ONNX exports on accuracy and CPU speed.

The packaged app ships ONNX Runtime instead of PyTorch (docs/FINAL_APP_SPEC.md):
roughly 15 MB of runtime against 800 MB for CPU torch or 2.5 GB for CUDA torch.
That only holds if the export reads the same as the checkpoint, so this script
measures all three on the same lines, with the same preprocessing and the same
generation settings, and reports CER/WER and seconds per line for each.

Everything runs on **CPU**, including PyTorch: the question is what the shipped
app will do on a user's machine, not what the GPU can do.

    .venv/Scripts/python.exe scripts/benchmark_onnx.py --limit 50

Validation only. The sealed splits are not readable from here: there is no
--split flag and --dataset-csv refuses a file named test.csv (CLAUDE.md hard
rule 1).
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import platform
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image  # noqa: E402

from src.config import APP_CHECKPOINT, DECODERS, TRAINING_PREPROCESSING  # noqa: E402
from src.data.preprocessing import prepare_line_image  # noqa: E402
from src.metrics import compute_cer_wer  # noqa: E402

VALIDATION_CSV = PROJECT_ROOT / "data" / "processed" / "validation.csv"
DEFAULT_FP32 = PROJECT_ROOT / "outputs" / "onnx" / "stage1_v5_fp32_ship"
DEFAULT_INT8 = PROJECT_ROOT / "outputs" / "onnx" / "stage1_v5_int8"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-csv", type=Path, default=VALIDATION_CSV)
    parser.add_argument("--limit", type=int, default=50, help="Lines to decode; the default keeps the run short.")
    parser.add_argument("--checkpoint", type=Path, default=APP_CHECKPOINT)
    parser.add_argument("--onnx-fp32", type=Path, default=DEFAULT_FP32)
    parser.add_argument("--onnx-int8", type=Path, default=DEFAULT_INT8)
    parser.add_argument("--decoder", default="beam4_suppress", choices=sorted(DECODERS))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--skip", nargs="*", default=[], choices=("pytorch", "fp32", "int8"))
    return parser.parse_args(argv)


def check_not_sealed(path: Path) -> None:
    """Refuse a sealed test split, the same rule evaluate_ocr_checkpoints.py enforces."""
    if path.stem.lower() == "test":
        raise SystemExit(
            f"{path} names a sealed test split. This script is for validation only; "
            "the test splits were read once, on 2026-12-11 (CLAUDE.md hard rule 1)."
        )


def resolve_image(value: str, csv_path: Path) -> Path:
    """The same search order as src/data/trocr_dataset.py, so both read one dataset."""
    raw = Path(str(value).replace("\\", "/"))
    if raw.is_absolute():
        return raw
    for candidate in (csv_path.parent / raw, PROJECT_ROOT / raw, PROJECT_ROOT / "data" / "processed" / raw):
        if candidate.is_file():
            return candidate
    raise SystemExit(f"image referenced by {csv_path.name} not found: {value}")


def load_lines(csv_path: Path, limit: int) -> list[tuple[Path, str]]:
    rows: list[tuple[Path, str]] = []
    with csv_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            # html.unescape, like the training dataset: IAM transcripts carry
            # &quot; and friends. Skipping it would inflate CER against a
            # prediction that is actually right.
            rows.append((resolve_image(row["image_path"], csv_path), html.unescape(row["text"] or "")))
            if len(rows) >= limit:
                break
    if not rows:
        raise SystemExit(f"no rows read from {csv_path}")
    return rows


def directory_bytes(path: Path, *, weights_only: bool = False) -> int:
    if not path.exists():
        return 0
    files = [f for f in path.rglob("*") if f.is_file()]
    if weights_only:
        files = [f for f in files if f.suffix in {".onnx", ".safetensors", ".bin"} or f.name.endswith(".onnx_data")]
    return sum(f.stat().st_size for f in files)


@dataclass
class Result:
    label: str
    predictions: list[str] = field(default_factory=list)
    seconds: float = 0.0
    weights_mb: float = 0.0
    total_mb: float = 0.0
    note: str = ""


def score(result: Result, references: list[str]) -> dict[str, object]:
    cer, wer = compute_cer_wer(references, result.predictions)
    scer, swer = compute_cer_wer(references, result.predictions, strict=True)
    return {
        "label": result.label,
        "lines": len(result.predictions),
        "cer": cer,
        "wer": wer,
        "strict_cer": scer,
        "strict_wer": swer,
        "seconds_total": round(result.seconds, 2),
        "seconds_per_line": round(result.seconds / max(len(result.predictions), 1), 3),
        "weights_mb": round(result.weights_mb, 1),
        "total_mb": round(result.total_mb, 1),
        "note": result.note,
    }


def run_pytorch(checkpoint: Path, images: list[Image.Image], options: dict) -> Result:
    import torch
    from src.inference.trocr_inference import TrOCRInference

    engine = TrOCRInference(str(checkpoint), device="cpu")
    # The engine reads its preprocessing from the checkpoint's ocr_recipe.json.
    # The ONNX path is told TRAINING_PREPROCESSING explicitly, so if the two ever
    # disagree the comparison is meaningless - fail instead of reporting it.
    if engine.preprocessing != TRAINING_PREPROCESSING:
        raise SystemExit(
            f"checkpoint preprocessing is {engine.preprocessing!r} but the ONNX path uses "
            f"{TRAINING_PREPROCESSING!r}; the engines would not be comparable."
        )
    started = time.perf_counter()
    predictions = [engine.predict_image(image, **options) for image in images]
    elapsed = time.perf_counter() - started
    return Result(
        label="pytorch-cpu",
        predictions=[str(p) for p in predictions],
        seconds=elapsed,
        weights_mb=directory_bytes(checkpoint, weights_only=True) / 1048576,
        total_mb=directory_bytes(checkpoint) / 1048576,
        note=f"torch {torch.__version__}, threads {torch.get_num_threads()}",
    )


def run_onnx(label: str, model_dir: Path, images: list[Image.Image], options: dict) -> Result:
    """Decode with ONNX Runtime, matching the PyTorch path's preprocessing and generation."""
    from optimum.onnxruntime import ORTModelForVision2Seq
    from transformers import TrOCRProcessor

    processor = TrOCRProcessor.from_pretrained(str(model_dir))
    model = ORTModelForVision2Seq.from_pretrained(str(model_dir), use_io_binding=False)
    tokenizer = processor.tokenizer

    extra: dict[str, object] = {}
    if options.get("suppress_special"):
        extra["suppress_tokens"] = [tokenizer.bos_token_id, tokenizer.pad_token_id]

    predictions: list[str] = []
    started = time.perf_counter()
    for image in images:
        prepared = prepare_line_image(image, TRAINING_PREPROCESSING)
        pixel_values = processor(images=[prepared], return_tensors="pt")["pixel_values"]
        generated = model.generate(
            pixel_values=pixel_values,
            num_beams=options["num_beams"],
            max_new_tokens=options["max_new_tokens"],
            repetition_penalty=options["repetition_penalty"],
            no_repeat_ngram_size=options["no_repeat_ngram_size"],
            length_penalty=options["length_penalty"],
            early_stopping=options["num_beams"] > 1,
            **extra,
        )
        predictions.append(processor.batch_decode(generated, skip_special_tokens=True)[0])
    elapsed = time.perf_counter() - started
    return Result(
        label=label,
        predictions=predictions,
        seconds=elapsed,
        weights_mb=directory_bytes(model_dir, weights_only=True) / 1048576,
        total_mb=directory_bytes(model_dir) / 1048576,
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    check_not_sealed(args.dataset_csv)

    rows = load_lines(args.dataset_csv, args.limit)
    references = [text for _, text in rows]
    images = [Image.open(path).convert("RGB") for path, _ in rows]
    options = dict(DECODERS[args.decoder])
    options.pop("bos_prefix", None)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results: list[Result] = []

    if "pytorch" not in args.skip:
        print(f"pytorch-cpu: decoding {len(images)} lines ...", flush=True)
        results.append(run_pytorch(args.checkpoint, images, options))
    for label, path, flag in (("onnx-fp32", args.onnx_fp32, "fp32"), ("onnx-int8", args.onnx_int8, "int8")):
        if flag in args.skip:
            continue
        if not path.is_dir():
            print(f"{label}: {path} not found, skipped", flush=True)
            continue
        print(f"{label}: decoding {len(images)} lines ...", flush=True)
        results.append(run_onnx(label, path, images, options))

    scored = [score(result, references) for result in results]
    baseline = next((s for s in scored if s["label"] == "pytorch-cpu"), None)

    summary = {
        "dataset_csv": str(args.dataset_csv),
        "lines": len(rows),
        "decoder": args.decoder,
        "decoder_options": options,
        "preprocessing": TRAINING_PREPROCESSING,
        "checkpoint": str(args.checkpoint),
        "machine": {"platform": platform.platform(), "processor": platform.processor()},
        "results": scored,
    }
    if baseline:
        for entry in scored:
            entry["cer_vs_pytorch"] = round(entry["cer"] - baseline["cer"], 6)
            entry["wer_vs_pytorch"] = round(entry["wer"] - baseline["wer"], 6)
            entry["speedup_vs_pytorch"] = (
                round(baseline["seconds_per_line"] / entry["seconds_per_line"], 2)
                if entry["seconds_per_line"] else None
            )
            entry["exact_match_vs_pytorch"] = sum(
                1 for a, b in zip(baseline_predictions(results), engine_predictions(results, entry["label"]))
                if a == b
            ) if entry["label"] != "pytorch-cpu" else entry["lines"]

    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    with (args.output_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "reference", *[r.label for r in results]])
        for index, (path, text) in enumerate(rows):
            writer.writerow([str(path), text, *[r.predictions[index] for r in results]])

    print()
    header = f"{'engine':<14}{'CER':>9}{'WER':>9}{'s/line':>9}{'weights':>10}{'vs torch':>10}"
    print(header)
    print("-" * len(header))
    for entry in scored:
        delta = "" if entry["label"] == "pytorch-cpu" else f"{entry.get('cer_vs_pytorch', 0) * 100:+.2f} CER"
        print(f"{entry['label']:<14}{entry['cer'] * 100:8.2f}%{entry['wer'] * 100:8.2f}%"
              f"{entry['seconds_per_line']:9.2f}{entry['weights_mb']:9.0f}M{delta:>10}")
    print(f"\nWrote {args.output_dir / 'summary.json'}")
    return 0


def baseline_predictions(results: list[Result]) -> list[str]:
    for result in results:
        if result.label == "pytorch-cpu":
            return result.predictions
    return []


def engine_predictions(results: list[Result], label: str) -> list[str]:
    for result in results:
        if result.label == label:
            return result.predictions
    return []


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
