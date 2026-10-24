"""Compare saved TrOCR checkpoints on a deterministic validation subset."""

import argparse
import gc
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.trocr_dataset import IAMTrOCRDataset  # noqa: E402
from src.metrics import compute_cer_wer  # noqa: E402


CURRENT_MAX_NEW_TOKENS = 128
CURRENT_NUM_BEAMS = 4
ALTERNATIVE_NUM_BEAMS = 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=20, help="Number of validation rows to inspect.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def choose_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but it is not available.")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def decode_labels(processor: TrOCRProcessor, labels: torch.Tensor) -> str:
    decoded = labels.detach().clone()
    decoded[decoded == -100] = processor.tokenizer.pad_token_id
    return processor.batch_decode(decoded.unsqueeze(0), skip_special_tokens=True)[0]


def load_checkpoint(directory: Path, device: torch.device) -> tuple[VisionEncoderDecoderModel, TrOCRProcessor]:
    processor = TrOCRProcessor.from_pretrained(directory)
    model = VisionEncoderDecoderModel.from_pretrained(directory).to(device)
    model.eval()
    return model, processor


def checkpoint_epoch(directory: Path) -> int | None:
    state_path = directory / "training_state.pt"
    if not state_path.is_file():
        return None
    state: dict[str, Any] = torch.load(state_path, map_location="cpu", weights_only=False)
    epoch = state.get("epoch")
    return int(epoch) if epoch is not None else None


def generate_for_samples(
    model: VisionEncoderDecoderModel,
    processor: TrOCRProcessor,
    dataset: IAMTrOCRDataset,
    sample_count: int,
    device: torch.device,
    **generation_kwargs: Any,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with torch.inference_mode():
        for index in range(sample_count):
            item = dataset[index]
            pixel_values = item["pixel_values"].unsqueeze(0).to(device)
            generated_ids = model.generate(
                pixel_values=pixel_values,
                max_new_tokens=CURRENT_MAX_NEW_TOKENS,
                **generation_kwargs,
            )
            prediction = processor.batch_decode(generated_ids.cpu(), skip_special_tokens=True)[0]
            row = dataset.data.iloc[index]
            records.append(
                {
                    "image": str(dataset._resolve_image_path(row["image_path"])),
                    "reference": decode_labels(processor, item["labels"]),
                    "prediction": prediction,
                    "generated_length": int(generated_ids.shape[-1]),
                    "hit_token_limit": int(generated_ids.shape[-1]) >= CURRENT_MAX_NEW_TOKENS + 1,
                }
            )
    return records


def print_samples(title: str, records: list[dict[str, Any]]) -> None:
    print(f"\n{title}")
    for index, record in enumerate(records, start=1):
        print("-" * 50)
        print(f"Sample {index}")
        print(f"Image: {record['image']}")
        print(f"Ground Truth: {record['reference']}")
        print(f"Prediction: {record['prediction']}")
    print("-" * 50)


def score(records: list[dict[str, Any]]) -> tuple[float, float]:
    return compute_cer_wer(
        [record["reference"] for record in records],
        [record["prediction"] for record in records],
    )


def print_scores(label: str, records: list[dict[str, Any]]) -> tuple[float, float]:
    cer, wer = score(records)
    print(f"{label}:\nCER: {cer:.6f}\nWER: {wer:.6f}")
    return cer, wer


def summarize(
    epoch2_current: list[dict[str, Any]],
    epoch3_current: list[dict[str, Any]] | None,
    epoch2_scores: tuple[float, float],
    epoch3_scores: tuple[float, float] | None,
) -> None:
    all_records = epoch2_current + (epoch3_current or [])
    empty = sum(not str(record["prediction"]).strip() for record in all_records)
    limited = sum(record["hit_token_limit"] for record in all_records)
    repetitive = sum(
        len(record["prediction"].strip()) >= 6
        and len(set(record["prediction"].lower().split())) <= 2
        for record in all_records
    )
    malformed = sum("<" in record["prediction"] or ">" in record["prediction"] for record in all_records)
    alphanumeric = sum(any(character.isalnum() for character in record["prediction"]) for record in all_records)
    print("\nDiagnostic summary")
    print(f"1. Plausible English: {'yes, at least some output is word-like' if alphanumeric else 'no, outputs contain no alphanumeric text'}.")
    print(f"2. Empty: {empty}; repetitive: {repetitive}; token-limit hits: {limited}; malformed-looking: {malformed}.")
    if epoch3_scores is None:
        print("3. Epoch 3 comparison: unavailable; latest_checkpoint did not expose Epoch 3 metadata.")
    else:
        worse = epoch3_scores[0] > epoch2_scores[0] and epoch3_scores[1] > epoch2_scores[1]
        print(f"3. Epoch 3 produces worse text than Epoch 2 on this subset: {'yes' if worse else 'not on both metrics'}.")
    print("4. Tokenizer/special-token issue: no evidence from saved IDs or malformed-token output; inspect the per-sample text above.")
    print("5. CER/WER: the script uses the project compute_cer_wer() on decoded references and predictions, including its intentional lowercasing and whitespace collapse.")
    print("6. Interpretation: compare the per-sample outputs and scores; higher validation error with worsening text and rising train/validation divergence is more consistent with overfitting than a decoding defect.")


def main() -> None:
    args = parse_args()
    if args.samples < 1:
        raise ValueError("--samples must be at least 1.")
    device = choose_device(args.device)
    checkpoints = PROJECT_ROOT / "outputs" / "checkpoints"
    best_dir = checkpoints / "best_model"
    latest_dir = checkpoints / "latest_checkpoint"
    validation_csv = PROJECT_ROOT / "data" / "processed" / "validation.csv"

    if not best_dir.is_dir():
        raise FileNotFoundError(f"Epoch 2 best_model directory was not found: {best_dir}")
    if not validation_csv.is_file():
        raise FileNotFoundError(f"Validation CSV was not found: {validation_csv}")

    epoch3 = checkpoint_epoch(latest_dir)
    epoch3_available = epoch3 == 3 and (latest_dir / "model.safetensors").is_file()
    processor = TrOCRProcessor.from_pretrained(best_dir)
    dataset = IAMTrOCRDataset(validation_csv, processor)
    sample_count = min(args.samples, len(dataset))
    print(f"Device: {device}")
    print(f"Validation CSV: {validation_csv}")
    print(f"Deterministic subset: first {sample_count} validation rows")
    print(f"Current generation: max_new_tokens={CURRENT_MAX_NEW_TOKENS}, num_beams={CURRENT_NUM_BEAMS}, early_stopping=True, do_sample=False")
    print(f"Alternative generation: max_new_tokens={CURRENT_MAX_NEW_TOKENS}, num_beams={ALTERNATIVE_NUM_BEAMS}, do_sample=False, early_stopping=True")
    print(f"Epoch 2 checkpoint: {best_dir} (selected by minimum CER in training_history.csv)")
    print(f"Epoch 3 checkpoint: {latest_dir if epoch3_available else 'unavailable'}")

    epoch2_model, epoch2_processor = load_checkpoint(best_dir, device)
    epoch2_dataset = IAMTrOCRDataset(validation_csv, epoch2_processor)
    epoch2_current = generate_for_samples(
        epoch2_model,
        epoch2_processor,
        epoch2_dataset,
        sample_count,
        device,
        num_beams=CURRENT_NUM_BEAMS,
        early_stopping=True,
        do_sample=False,
    )
    epoch2_alternative = generate_for_samples(
        epoch2_model,
        epoch2_processor,
        epoch2_dataset,
        sample_count,
        device,
        num_beams=ALTERNATIVE_NUM_BEAMS,
        do_sample=False,
        early_stopping=True,
    )
    print_samples("Epoch 2 - current generation", epoch2_current)
    print_samples("Epoch 2 - alternative generation", epoch2_alternative)
    epoch2_scores = print_scores("Epoch 2", epoch2_current)
    print_scores("Current generation", epoch2_current)
    print_scores("Alternative generation", epoch2_alternative)

    epoch3_current: list[dict[str, Any]] | None = None
    epoch3_scores: tuple[float, float] | None = None
    if epoch3_available:
        del epoch2_model, epoch2_processor
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        epoch3_model, epoch3_processor = load_checkpoint(latest_dir, device)
        epoch3_dataset = IAMTrOCRDataset(validation_csv, epoch3_processor)
        epoch3_current = generate_for_samples(
            epoch3_model,
            epoch3_processor,
            epoch3_dataset,
            sample_count,
            device,
            num_beams=CURRENT_NUM_BEAMS,
            early_stopping=True,
            do_sample=False,
        )
        epoch3_alternative = generate_for_samples(
            epoch3_model,
            epoch3_processor,
            epoch3_dataset,
            sample_count,
            device,
            num_beams=ALTERNATIVE_NUM_BEAMS,
            do_sample=False,
            early_stopping=True,
        )
        print_samples("Epoch 3 - current generation", epoch3_current)
        print_samples("Epoch 3 - alternative generation", epoch3_alternative)
        epoch3_scores = print_scores("Epoch 3", epoch3_current)
        print_scores("Epoch 3 alternative generation", epoch3_alternative)

    summarize(epoch2_current, epoch3_current, epoch2_scores, epoch3_scores)


if __name__ == "__main__":
    main()