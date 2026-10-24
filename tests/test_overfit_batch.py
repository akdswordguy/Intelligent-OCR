"""Overfit one fixed IAM batch to verify TrOCR gradients and optimization.

Run from the project root with: python tests/test_overfit_batch.py
"""

import sys
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import TrOCRProcessor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.trocr_dataset import IAMTrOCRDataset  # noqa: E402
from src.model import MODEL_NAME, get_model  # noqa: E402


BATCH_SIZE = 2
STEPS = 25
LEARNING_RATE = 1e-4
REPORT_EVERY = 5


def compute_loss(model: torch.nn.Module, pixel_values: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Return the label-supervised TrOCR loss for the unchanged batch."""
    return model(pixel_values=pixel_values, labels=labels).loss


def main() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    processor = TrOCRProcessor.from_pretrained(MODEL_NAME)
    dataset = IAMTrOCRDataset(PROJECT_ROOT / "data" / "processed" / "train.csv", processor)
    batch = next(iter(DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)))
    pixel_values = batch["pixel_values"].to(device)
    labels = batch["labels"].to(device)
    print(f"Fixed batch pixel_values: {pixel_values.shape}, {pixel_values.dtype}")
    print(f"Fixed batch labels: {labels.shape}, {labels.dtype}")

    model = get_model(processor).to(device)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    model.train()

    with torch.no_grad():
        initial_loss = compute_loss(model, pixel_values, labels).item()
    print(f"Initial loss: {initial_loss:.6f}")

    for step in range(1, STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = compute_loss(model, pixel_values, labels)
        loss.backward()
        optimizer.step()

        if step == 1 or step % REPORT_EVERY == 0 or step == STEPS:
            print(f"Step {step:>2}/{STEPS}: loss={loss.item():.6f}")

    with torch.no_grad():
        final_loss = compute_loss(model, pixel_values, labels).item()
    print(f"Final loss: {final_loss:.6f}")

    if final_loss < initial_loss:
        print("SUCCESS: Loss decreased while overfitting the fixed batch.")
    else:
        print("FAILURE: Final loss did not decrease; inspect the optimizer and gradients.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
