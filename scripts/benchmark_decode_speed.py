"""Time one line of handwriting through every engine, decoder, device and batch size.

Accuracy on a small sample is only a sanity check that a configuration decodes
the same text; the headline CER/WER belongs to the full-split runs under
``outputs/evaluation/``. What this script is for is the number the progress UI
has to be designed around: seconds per line.

Every configuration decodes the same lines with the same preprocessing and the
same generation settings, so only the engine, device, beam count and batch size
differ. A warm-up pass is timed separately and discarded, because the first
decode pays for CUDA kernel compilation or ONNX Runtime session setup.

The sealed splits are refused outright (CLAUDE.md hard rule 1).

Example:
    .\\.venv\\Scripts\\python.exe scripts/benchmark_decode_speed.py \\
        --limit 24 --configs pytorch-cuda pytorch-cpu onnx-fp32-cpu \\
        --output-dir outputs/evaluation/decode_speed_20261211
"""

from __future__ import annotations

import argparse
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

from scripts.benchmark_onnx import (  # noqa: E402
    DEFAULT_FP32,
    DEFAULT_INT8,
    VALIDATION_CSV,
    check_not_sealed,
    directory_bytes,
    load_lines,
)
from src.config import APP_CHECKPOINT, DECODERS, TRAINING_PREPROCESSING  # noqa: E402
from src.data.preprocessing import prepare_line_image  # noqa: E402
from src.metrics import compute_cer_wer  # noqa: E402

# engine -> what it can run on. ONNX Runtime here is the CPU provider only:
# the packaged app ships onnxruntime, not onnxruntime-gpu.
ENGINES = {
    "pytorch": ("cpu", "cuda"),
    "onnx-fp32": ("cpu",),
    "onnx-int8": ("cpu",),
}


def config_names() -> list[str]:
    return [f"{engine}-{device}" for engine, devices in ENGINES.items() for device in devices]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-csv", type=Path, default=VALIDATION_CSV)
    parser.add_argument("--limit", type=int, default=24, help="Lines to decode per configuration.")
    parser.add_argument("--checkpoint", type=Path, default=APP_CHECKPOINT)
    parser.add_argument("--onnx-fp32", type=Path, default=DEFAULT_FP32)
    parser.add_argument("--onnx-int8", type=Path, default=DEFAULT_INT8)
    parser.add_argument(
        "--decoders",
        nargs="+",
        default=["beam4_suppress", "greedy_suppress"],
        choices=sorted(DECODERS),
    )
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 4, 8])
    parser.add_argument("--configs", nargs="+", default=config_names(), choices=config_names())
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


@dataclass
class Row:
    engine: str
    device: str
    decoder: str
    batch_size: int
    predictions: list[str] = field(default_factory=list)
    seconds: float = 0.0
    warmup_seconds: float = 0.0
    weights_mb: float = 0.0
    note: str = ""

    def record(self, references: list[str]) -> dict[str, object]:
        cer, wer = compute_cer_wer(references, self.predictions)
        lines = max(len(self.predictions), 1)
        return {
            "engine": self.engine,
            "device": self.device,
            "decoder": self.decoder,
            "num_beams": DECODERS[self.decoder]["num_beams"],
            "batch_size": self.batch_size,
            "lines": len(self.predictions),
            "seconds_per_line": round(self.seconds / lines, 3),
            "seconds_total": round(self.seconds, 2),
            "warmup_seconds": round(self.warmup_seconds, 2),
            "sample_cer": cer,
            "sample_wer": wer,
            "weights_mb": round(self.weights_mb, 1),
            "note": self.note,
        }


def _torch_rows(
    checkpoint: Path,
    device: str,
    images: list[Image.Image],
    decoders: list[str],
    batch_sizes: list[int],
) -> list[Row]:
    import torch

    from src.inference.trocr_inference import TrOCRInference

    engine = TrOCRInference(str(checkpoint), device=device)
    if engine.preprocessing != TRAINING_PREPROCESSING:
        raise SystemExit(
            f"checkpoint preprocessing is {engine.preprocessing!r} but the ONNX path uses "
            f"{TRAINING_PREPROCESSING!r}; the engines would not be comparable."
        )
    weights_mb = directory_bytes(checkpoint, weights_only=True) / 1048576
    note = f"torch {torch.__version__}, threads {torch.get_num_threads()}"
    if device == "cuda":
        note += f", {torch.cuda.get_device_name(0)}"

    def sync() -> None:
        if device == "cuda":
            torch.cuda.synchronize()

    rows: list[Row] = []
    for decoder in decoders:
        options = {k: v for k, v in DECODERS[decoder].items() if k != "bos_prefix"}
        for batch_size in batch_sizes:
            warm_started = time.perf_counter()
            engine.predict_images(images[: min(batch_size, len(images))], batch_size=batch_size, **options)
            sync()
            warmup = time.perf_counter() - warm_started

            started = time.perf_counter()
            predictions = engine.predict_images(images, batch_size=batch_size, **options)
            sync()
            elapsed = time.perf_counter() - started
            rows.append(
                Row(
                    engine="pytorch",
                    device=device,
                    decoder=decoder,
                    batch_size=batch_size,
                    predictions=[str(p) for p in predictions],
                    seconds=elapsed,
                    warmup_seconds=warmup,
                    weights_mb=weights_mb,
                    note=note,
                )
            )
            print(f"  {decoder} batch {batch_size}: {elapsed / max(len(images), 1):.2f} s/line", flush=True)
    del engine
    if device == "cuda":
        torch.cuda.empty_cache()
    return rows


def _onnx_rows(
    label: str,
    model_dir: Path,
    images: list[Image.Image],
    decoders: list[str],
    batch_sizes: list[int],
) -> list[Row]:
    from optimum.onnxruntime import ORTModelForVision2Seq
    from transformers import TrOCRProcessor

    processor = TrOCRProcessor.from_pretrained(str(model_dir))
    model = ORTModelForVision2Seq.from_pretrained(str(model_dir), use_io_binding=False)
    tokenizer = processor.tokenizer
    weights_mb = directory_bytes(model_dir, weights_only=True) / 1048576
    prepared = [prepare_line_image(image, TRAINING_PREPROCESSING) for image in images]

    def decode(chunk: list[Image.Image], options: dict, extra: dict) -> list[str]:
        pixel_values = processor(images=chunk, return_tensors="pt")["pixel_values"]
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
        return processor.batch_decode(generated, skip_special_tokens=True)

    rows: list[Row] = []
    for decoder in decoders:
        options = DECODERS[decoder]
        extra: dict[str, object] = {}
        if options.get("suppress_special"):
            extra["suppress_tokens"] = [tokenizer.bos_token_id, tokenizer.pad_token_id]
        for batch_size in batch_sizes:
            warm_started = time.perf_counter()
            decode(prepared[: min(batch_size, len(prepared))], options, extra)
            warmup = time.perf_counter() - warm_started

            started = time.perf_counter()
            predictions: list[str] = []
            for start in range(0, len(prepared), batch_size):
                predictions.extend(decode(prepared[start : start + batch_size], options, extra))
            elapsed = time.perf_counter() - started
            rows.append(
                Row(
                    engine=label,
                    device="cpu",
                    decoder=decoder,
                    batch_size=batch_size,
                    predictions=[text.strip() for text in predictions],
                    seconds=elapsed,
                    warmup_seconds=warmup,
                    weights_mb=weights_mb,
                    note="onnxruntime CPUExecutionProvider",
                )
            )
            print(f"  {decoder} batch {batch_size}: {elapsed / max(len(prepared), 1):.2f} s/line", flush=True)
    return rows


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    check_not_sealed(args.dataset_csv)

    pairs = load_lines(args.dataset_csv, args.limit)
    images = [Image.open(path).convert("RGB") for path, _ in pairs]
    references = [text for _, text in pairs]
    print(f"{len(images)} lines from {args.dataset_csv}", flush=True)

    rows: list[Row] = []
    for config in args.configs:
        engine, device = config.rsplit("-", 1)
        print(f"[{config}]", flush=True)
        if engine == "pytorch":
            rows.extend(_torch_rows(args.checkpoint, device, images, args.decoders, args.batch_sizes))
        else:
            model_dir = args.onnx_fp32 if engine == "onnx-fp32" else args.onnx_int8
            if not model_dir.exists():
                print(f"  skipped: {model_dir} is missing", flush=True)
                continue
            rows.extend(_onnx_rows(engine, model_dir, images, args.decoders, args.batch_sizes))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "dataset_csv": str(args.dataset_csv),
        "lines": len(images),
        "checkpoint": str(args.checkpoint),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "accuracy_caveat": (
            "sample_cer/sample_wer are from these few lines only and are a sanity "
            "check, not a result; quote the full-split runs instead."
        ),
        "rows": [row.record(references) for row in rows],
    }
    path = args.output_dir / "summary.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
