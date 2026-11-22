"""PyTorch dataset for IAM line images and TrOCR."""

import html
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import TrOCRProcessor

from src.config import DEFAULT_LABEL_FORMAT, TRAINING_PREPROCESSING
from src.data.preprocessing import prepare_line_image
from src.training.recipe import encode_label

REQUIRED_COLUMNS = {"image_path", "text", "writer_id", "form_id", "line_id"}


def build_sample(
    image: Image.Image,
    text: str,
    processor: TrOCRProcessor,
    *,
    max_target_length: int,
    label_format: str,
    preprocessing: str,
    augment: Callable[[Image.Image], Image.Image] | None = None,
    photo_augment: Callable[[Image.Image], Image.Image] | None = None,
) -> dict[str, torch.Tensor]:
    """One training sample from a raw line image and its transcript.

    The order is the order reality uses: ``photo_augment`` works on the RGB
    photo (ink colour, ruled paper, shadow, camera), then the shared
    ``preprocessing`` greyscales and autocontrasts it exactly as the app does,
    then ``augment`` applies the mild training-only transforms. Shared by every
    dataset in the mix so a line is prepared the same way wherever it came from.
    """
    if photo_augment is not None:
        image = photo_augment(image)
    image = prepare_line_image(image, preprocessing)
    if augment is not None:
        image = augment(image)
    return {
        "pixel_values": processor(images=image, return_tensors="pt").pixel_values.squeeze(0),
        "labels": encode_label(processor.tokenizer, text, label_format, max_target_length),
    }


class IAMTrOCRDataset(Dataset[dict[str, torch.Tensor]]):
    """Load one split CSV (IAM, GNHK or school_notebooks) and prepare samples for TrOCR.

    Images get the optional ``photo_augment``, the shared ``preprocessing`` and
    then, for training only, the optional ``augment`` callable. Labels are
    unpadded token ids in ``label_format`` (see ``src.config.LABEL_FORMATS``);
    batch them with ``src.training.recipe.collate_batch``.

    ``project_root`` is the directory relative paths in the CSV resolve against,
    so a derived dataset (``data/derived/<name>/lines/<split>.csv`` with crops
    under ``data/derived/<name>/gt_crops``) is loaded by pointing it there.
    """

    def __init__(
        self,
        csv_path: str | Path,
        processor: TrOCRProcessor,
        max_target_length: int = 128,
        project_root: str | Path | None = None,
        *,
        label_format: str = DEFAULT_LABEL_FORMAT,
        preprocessing: str = TRAINING_PREPROCESSING,
        augment: Callable[[Image.Image], Image.Image] | None = None,
        photo_augment: Callable[[Image.Image], Image.Image] | None = None,
    ) -> None:
        self.csv_path = Path(csv_path).resolve()
        if not self.csv_path.is_file():
            raise FileNotFoundError(f"Dataset CSV was not found: {self.csv_path}")
        self.project_root = Path(project_root).resolve() if project_root is not None else Path(__file__).resolve().parents[2]
        self.processor = processor
        self.max_target_length = max_target_length
        self.label_format = label_format
        self.preprocessing = preprocessing
        self.augment = augment
        self.photo_augment = photo_augment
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

    def text(self, index: int) -> str:
        """The transcript with IAM's XML entities decoded (``&quot;`` -> ``"``); the CSV is not changed."""
        value = self.data.iloc[index]["text"]
        return "" if pd.isna(value) else html.unescape(str(value))

    def load_image(self, index: int) -> Image.Image:
        """The raw RGB line image, before preprocessing and augmentation."""
        with Image.open(self._resolve_image_path(self.data.iloc[index]["image_path"])) as source:
            return source.convert("RGB")

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return build_sample(
            self.load_image(index), self.text(index), self.processor,
            max_target_length=self.max_target_length, label_format=self.label_format,
            preprocessing=self.preprocessing, augment=self.augment, photo_augment=self.photo_augment,
        )
