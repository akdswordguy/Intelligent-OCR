"""Run exactly one IAM batch through the selected TrOCR Stage1 model.

Run from the project root with: python tests/test_one_batch.py
"""

import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import TrOCRProcessor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.trocr_dataset import IAMTrOCRDataset  # noqa: E402
from src.model import MODEL_NAME, get_model  # noqa: E402


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    processor = TrOCRProcessor.from_pretrained(MODEL_NAME)
    dataset = IAMTrOCRDataset(PROJECT_ROOT / "data" / "processed" / "train.csv", processor)
    loader = DataLoader(dataset, batch_size=2, shuffle=False)
    batch = next(iter(loader))

    pixel_values = batch["pixel_values"].to(device)
    labels = batch["labels"].to(device)
    print(f"pixel_values: shape={pixel_values.shape}, dtype={pixel_values.dtype}")
    print(f"labels: shape={labels.shape}, dtype={labels.dtype}")

    model = get_model(processor).to(device)
    model.eval()
    with torch.no_grad():
        outputs = model(pixel_values=pixel_values, labels=labels)

    print(f"Loss: {outputs.loss.item():.6f}")
    print(f"Logits shape: {outputs.logits.shape}")
    print("SUCCESS: One batch completed a TrOCR forward pass.")


if __name__ == "__main__":
    main()
