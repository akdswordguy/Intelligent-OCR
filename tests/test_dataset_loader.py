"""Smoke test for the IAM TrOCR dataset loader. Run: python tests/test_dataset_loader.py"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from transformers import TrOCRProcessor
from src.data.trocr_dataset import IAMTrOCRDataset


def main() -> None:
    processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-stage1")
    dataset = IAMTrOCRDataset(PROJECT_ROOT / "data" / "processed" / "train.csv", processor)
    original_text = str(dataset.data.iloc[0]["text"])
    sample = dataset[0]
    decoded_ids = sample["labels"].clone()
    decoded_ids[decoded_ids == -100] = processor.tokenizer.pad_token_id
    decoded_text = processor.tokenizer.decode(decoded_ids, skip_special_tokens=True).strip()
    print(f"Training samples: {len(dataset)}")
    print(f"pixel_values: shape={sample['pixel_values'].shape}, dtype={sample['pixel_values'].dtype}")
    print(f"labels: shape={sample['labels'].shape}, dtype={sample['labels'].dtype}")
    print(f"Original text: {original_text}")
    print(f"Decoded text:  {decoded_text}")
    success = len(dataset) == 9350 and original_text == decoded_text
    print("SUCCESS" if success else "FAILURE")
    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
