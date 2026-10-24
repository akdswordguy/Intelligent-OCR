"""Evaluate saved TrOCR checkpoints on the complete validation split."""

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.trocr_dataset import IAMTrOCRDataset  # noqa: E402
from src.metrics import compute_cer_wer  # noqa: E402

BATCH_SIZE = 2
MAX_NEW_TOKENS = 128
NUM_BEAMS = 4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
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


def evaluate_checkpoint(checkpoint_dir: Path, validation_csv: Path, device: torch.device) -> tuple[float, float, float, int]:
    processor = TrOCRProcessor.from_pretrained(checkpoint_dir)
    dataset = IAMTrOCRDataset(validation_csv, processor)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    model = VisionEncoderDecoderModel.from_pretrained(checkpoint_dir).to(device)
    model.eval()
    amp_enabled = device.type == "cuda"
    total_loss = 0.0
    references: list[str] = []
    predictions: list[str] = []

    with torch.no_grad():
        for batch in tqdm(loader, desc=checkpoint_dir.name):
            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                outputs = model(pixel_values=pixel_values, labels=labels)
                generated_ids = model.generate(
                    pixel_values=pixel_values,
                    num_beams=NUM_BEAMS,
                    max_new_tokens=MAX_NEW_TOKENS,
                    early_stopping=True,
                )
            total_loss += outputs.loss.item()

            decoded_labels = labels.detach().clone().cpu()
            decoded_labels[decoded_labels == -100] = processor.tokenizer.pad_token_id
            references.extend(processor.batch_decode(decoded_labels, skip_special_tokens=True))
            predictions.extend(processor.batch_decode(generated_ids.detach().cpu(), skip_special_tokens=True))

    validation_loss = total_loss / len(loader)
    cer, wer = compute_cer_wer(references, predictions)
    return validation_loss, cer, wer, len(dataset)


def main() -> None:
    args = parse_args()
    device = choose_device(args.device)
    validation_csv = PROJECT_ROOT / "data" / "processed" / "validation.csv"
    checkpoints = PROJECT_ROOT / "outputs" / "checkpoints"
    checkpoint_paths = {
        "Epoch 2 (best_model)": checkpoints / "best_model",
        "Epoch 3 (latest_checkpoint)": checkpoints / "latest_checkpoint",
    }
    for checkpoint_dir in checkpoint_paths.values():
        if not checkpoint_dir.is_dir():
            raise FileNotFoundError(f"Checkpoint directory was not found: {checkpoint_dir}")
    if not validation_csv.is_file():
        raise FileNotFoundError(f"Validation CSV was not found: {validation_csv}")

    print(f"Device: {device}")
    print(f"Validation CSV: {validation_csv}")
    print("Evaluation is read-only; no checkpoints, datasets, or logs are written.")
    print("Generation:")
    print(f"  num_beams: {NUM_BEAMS}")
    print(f"  max_new_tokens: {MAX_NEW_TOKENS}")
    print("  early_stopping: True")

    results: dict[str, tuple[float, float, float, int]] = {}
    for label, checkpoint_dir in checkpoint_paths.items():
        print(f"\nEvaluating {label}: {checkpoint_dir}")
        results[label] = evaluate_checkpoint(checkpoint_dir, validation_csv, device)
        validation_loss, cer, wer, sample_count = results[label]
        print(f"Validation loss: {validation_loss:.6f}")
        print(f"Validation CER: {cer:.6f}")
        print(f"Validation WER: {wer:.6f}")
        print(f"Validation samples: {sample_count}")

    best_label = min(results, key=lambda label: results[label][1])
    print(f"\nLower full-validation CER: {best_label}")


if __name__ == "__main__":
    main()
