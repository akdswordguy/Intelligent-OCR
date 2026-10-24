"""Phase 2 training helpers: labels, batching, loss, schedule and recipe files.

Kept free of data paths and models so they can be unit tested on their own.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR

from src.config import LABEL_FORMATS, RECIPE_FILENAME

IGNORE_INDEX = -100


def _label_format(name: str) -> dict[str, object]:
    if name not in LABEL_FORMATS:
        raise ValueError(f"Unknown label format {name!r}; choose from {', '.join(LABEL_FORMATS)}.")
    return LABEL_FORMATS[name]


def decoder_start_token_id(tokenizer, label_format: str) -> int:
    """Token id that starts decoding for ``label_format``."""
    start = _label_format(label_format)["decoder_start"]
    return int(tokenizer.eos_token_id if start == "eos" else tokenizer.bos_token_id)


def encode_label(tokenizer, text: str, label_format: str, max_length: int = 128) -> torch.Tensor:
    """Token ids the decoder must predict: ``[<s>]? tokens </s>``, unpadded.

    Truncation keeps the final ``</s>`` so a long line still teaches the model to stop.
    """
    ids = list(tokenizer(text, add_special_tokens=True).input_ids)
    if not _label_format(label_format)["leading_bos"] and ids and ids[0] == tokenizer.bos_token_id:
        ids = ids[1:]
    if len(ids) > max_length:
        ids = ids[: max_length - 1] + [tokenizer.eos_token_id]
    return torch.tensor(ids, dtype=torch.long)


def collate_batch(samples: Sequence[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Stack images and pad labels to the longest label in the batch with ``IGNORE_INDEX``."""
    longest = max(len(sample["labels"]) for sample in samples)
    labels = torch.full((len(samples), longest), IGNORE_INDEX, dtype=torch.long)
    for row, sample in enumerate(samples):
        labels[row, : len(sample["labels"])] = sample["labels"]
    return {"pixel_values": torch.stack([sample["pixel_values"] for sample in samples]), "labels": labels}


def smoothed_loss(logits: torch.Tensor, labels: torch.Tensor, smoothing: float) -> torch.Tensor:
    """Token cross-entropy with label smoothing, ignoring padded positions. Computed in fp32."""
    return F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]),
        labels.reshape(-1),
        ignore_index=IGNORE_INDEX,
        label_smoothing=smoothing,
    )


def build_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_ratio: float, kind: str = "linear") -> LambdaLR:
    """Linear warmup from 0 to the base LR, then linear or cosine decay to 0 at ``total_steps``."""
    if total_steps < 1 or not 0 <= warmup_ratio < 1:
        raise ValueError("total_steps must be positive and warmup_ratio in [0, 1).")
    if kind not in ("linear", "cosine"):
        raise ValueError("Schedule must be 'linear' or 'cosine'.")
    warmup_steps = max(1, round(total_steps * warmup_ratio)) if warmup_ratio > 0 else 0

    def factor(step: int) -> float:
        if step < warmup_steps:
            return step / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return 1.0 - progress if kind == "linear" else 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, factor)


def validation_subset_indices(total: int, size: int | None, seed: int) -> list[int]:
    """A fixed, sorted random subset of validation rows (all rows if ``size`` is None or too large)."""
    if size is None or size >= total:
        return list(range(total))
    if size < 1:
        raise ValueError("Validation subset size must be positive.")
    return sorted(random.Random(seed).sample(range(total), size))


def write_recipe(directory: Path, recipe: dict[str, object]) -> None:
    (Path(directory) / RECIPE_FILENAME).write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")


def read_recipe(directory: str | Path) -> dict[str, object]:
    """The recipe saved with a checkpoint, or ``{}`` for checkpoints made before Phase 2."""
    path = Path(directory) / RECIPE_FILENAME
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
