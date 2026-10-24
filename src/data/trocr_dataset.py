"""PyTorch dataset for IAM line images and TrOCR."""

from pathlib import Path
from typing import Any

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import TrOCRProcessor

REQUIRED_COLUMNS = {"image_path", "text", "writer_id", "form_id", "line_id"}


class IAMTrOCRDataset(Dataset[dict[str, torch.Tensor]]):
    """Load one IAM split CSV and prepare samples for a TrOCR model."""

    def __init__(self, csv_path: str | Path, processor: TrOCRProcessor, max_target_length: int = 128, project_root: str | Path | None = None) -> None:
        self.csv_path = Path(csv_path).resolve()
        if not self.csv_path.is_file():
            raise FileNotFoundError(f"Dataset CSV was not found: {self.csv_path}")
        self.project_root = Path(project_root).resolve() if project_root is not None else Path(__file__).resolve().parents[2]
        self.processor = processor
        self.max_target_length = max_target_length
        self.data = pd.read_csv(self.csv_path)
        missing_columns = REQUIRED_COLUMNS - set(self.data.columns)
        if missing_columns:
            raise ValueError(f"{self.csv_path.name} is missing required column(s): {', '.join(sorted(missing_columns))}")

    def __len__(self) -> int:
        return len(self.data)

    def _resolve_image_path(self, value: Any) -> Path:
        raw_path = Path(str(value).replace("\\", "/"))
        candidates = (raw_path,) if raw_path.is_absolute() else (self.csv_path.parent / raw_path, self.project_root / raw_path, self.project_root / "data" / "processed" / raw_path)
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(f"Image referenced by {self.csv_path.name} was not found: {value}. Checked: {', '.join(str(path) for path in candidates)}")

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.data.iloc[index]
        with Image.open(self._resolve_image_path(row["image_path"])) as source:
            image = source.convert("RGB")
        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.squeeze(0)
        labels = self.processor.tokenizer("" if pd.isna(row["text"]) else str(row["text"]), padding="max_length", max_length=self.max_target_length, truncation=True, return_tensors="pt").input_ids.squeeze(0)
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        return {"pixel_values": pixel_values, "labels": labels}
