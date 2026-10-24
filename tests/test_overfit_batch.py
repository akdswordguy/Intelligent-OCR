"""Overfit one fixed IAM batch and check that decoding reproduces it with no empty lines.

This is the Phase 2 gate for the label/start-token fix (docs/IMPROVEMENT_PLAN.md).
It decodes with the plain ``greedy`` and ``beam4`` presets (no <s> suppression,
no n-gram blocking), so a model that learned the <s> <s> <s> loop fails here.

Run from the project root (GPU, about a minute):
    .\\.venv\\Scripts\\python.exe tests\\test_overfit_batch.py [--label-format eos_start]
"""

import argparse
import sys
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset
from transformers import TrOCRProcessor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DECODERS, DEFAULT_LABEL_FORMAT, LABEL_FORMATS, TRAINING_PREPROCESSING  # noqa: E402
from src.data.trocr_dataset import IAMTrOCRDataset  # noqa: E402
from src.inference.trocr_inference import TrOCRInference  # noqa: E402
from src.metrics import compute_cer_wer  # noqa: E402
from src.model import MODEL_NAME, get_model  # noqa: E402
from src.training.recipe import collate_batch, smoothed_loss  # noqa: E402


BATCH_SIZE = 4
STEPS = 60
LEARNING_RATE = 5e-5
REPORT_EVERY = 10
MAX_CER = 0.05


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label-format", choices=tuple(LABEL_FORMATS), default=DEFAULT_LABEL_FORMAT)
    args = parser.parse_args()
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}; label format: {args.label_format}")

    processor = TrOCRProcessor.from_pretrained(MODEL_NAME, local_files_only=True)
    dataset = IAMTrOCRDataset(PROJECT_ROOT / "data" / "processed" / "train.csv", processor, label_format=args.label_format)
    batch = next(iter(DataLoader(Subset(dataset, range(BATCH_SIZE)), batch_size=BATCH_SIZE, collate_fn=collate_batch)))
    pixel_values = batch["pixel_values"].to(device)
    labels = batch["labels"].to(device)
    model = get_model(processor, label_format=args.label_format, local_files_only=True).to(device)
    print(f"First label ids: {batch['labels'][0, :6].tolist()}; decoder start: {model.config.decoder_start_token_id}")
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    model.train()

    def compute_loss() -> torch.Tensor:
        return smoothed_loss(model(pixel_values=pixel_values, labels=labels).logits, labels, 0.0)

    with torch.no_grad():
        initial_loss = compute_loss().item()
    print(f"Initial loss: {initial_loss:.4f}")
    for step in range(1, STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = compute_loss()
        loss.backward()
        optimizer.step()
        if step == 1 or step % REPORT_EVERY == 0:
            print(f"Step {step:>2}/{STEPS}: loss={loss.item():.4f}")
    model.eval()
    with torch.no_grad():
        final_loss = compute_loss().item()
    print(f"Final loss: {final_loss:.4f}")

    inference = TrOCRInference.from_model(model, processor, preprocessing=TRAINING_PREPROCESSING, device=device)
    images = [dataset.load_image(index) for index in range(BATCH_SIZE)]
    references = [dataset.text(index) for index in range(BATCH_SIZE)]
    failures = []
    for decoder in ("greedy", "beam4"):
        predictions = inference.predict_images(images, batch_size=BATCH_SIZE, **DECODERS[decoder])
        cer, _ = compute_cer_wer(references, predictions, strict=True)
        empty = sum(not text.strip() for text in predictions)
        print(f"\n{decoder}: strict CER {cer:.4f}, empty {empty}/{BATCH_SIZE}")
        for reference, prediction in zip(references, predictions):
            print(f"  ref:  {reference}\n  pred: {prediction}")
        if empty or cer > MAX_CER:
            failures.append(f"{decoder}: CER {cer:.4f}, {empty} empty")

    if final_loss >= initial_loss:
        failures.append("loss did not decrease")
    if failures:
        print("\nFAILURE: " + "; ".join(failures))
        raise SystemExit(1)
    print(f"\nSUCCESS: loss {initial_loss:.3f} -> {final_loss:.3f}; greedy and beam4 reproduce the batch (CER <= {MAX_CER}) with no empty lines.")


if __name__ == "__main__":
    main()
