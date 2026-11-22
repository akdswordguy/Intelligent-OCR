"""The v4 training mix: IAM, real photos and synthetic lines in fixed proportions.

Phase 2 and 3 trained on IAM alone, which is clean 1960s scans. v4 keeps IAM at
about 40% of every epoch (so IAM accuracy does not collapse) and fills the rest
with real phone photos (GNHK, school_notebooks) and synthetic lines carrying the
vocabulary IAM has none of: names, usernames, technical words.

The plan (which component each training index comes from) is drawn once from a
seed, so a run is reproducible and resumable, and every component is prepared
through the same ``build_sample``.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import TrOCRProcessor

from src.config import DEFAULT_LABEL_FORMAT, TRAINING_PREPROCESSING
from src.data.synthetic import HandwritingRenderer, generate_line
from src.data.trocr_dataset import IAMTrOCRDataset, build_sample

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Where each real component lives, as (csv, root for its relative image paths).
COMPONENT_SOURCES: dict[str, tuple[Path, Path]] = {
    "iam": (PROJECT_ROOT / "data" / "processed" / "train.csv", PROJECT_ROOT),
    "gnhk": (PROJECT_ROOT / "data" / "derived" / "gnhk" / "lines" / "train.csv",
             PROJECT_ROOT / "data" / "derived" / "gnhk"),
    "school": (PROJECT_ROOT / "data" / "derived" / "school_notebooks_en" / "lines" / "train.csv",
               PROJECT_ROOT / "data" / "derived" / "school_notebooks_en"),
}
SYNTHETIC = "synthetic"
# How many distinct synthetic lines exist; an index past this wraps, so the same
# seed always yields the same picture for the same index.
SYNTHETIC_POOL = 200_000


class SyntheticLineDataset(Dataset[dict[str, torch.Tensor]]):
    """Handwriting rendered from the OFL fonts, with its own transcript."""

    def __init__(
        self,
        processor: TrOCRProcessor,
        *,
        length: int = SYNTHETIC_POOL,
        seed: int = 0,
        max_target_length: int = 128,
        label_format: str = DEFAULT_LABEL_FORMAT,
        preprocessing: str = TRAINING_PREPROCESSING,
        augment: Callable[[Image.Image], Image.Image] | None = None,
        photo_augment: Callable[[Image.Image], Image.Image] | None = None,
        renderer: HandwritingRenderer | None = None,
    ) -> None:
        self.processor = processor
        self.length = length
        self.seed = seed
        self.max_target_length = max_target_length
        self.label_format = label_format
        self.preprocessing = preprocessing
        self.augment = augment
        self.photo_augment = photo_augment
        self.renderer = renderer or HandwritingRenderer()

    def __len__(self) -> int:
        return self.length

    def line(self, index: int):
        """The raw synthetic line (image and text) at ``index``, before any augmentation."""
        return generate_line(index % SYNTHETIC_POOL, self.renderer, self.seed)

    def text(self, index: int) -> str:
        return self.line(index).text

    def load_image(self, index: int) -> Image.Image:
        return self.line(index).image

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        line = self.line(index)
        return build_sample(
            line.image, line.text, self.processor,
            max_target_length=self.max_target_length, label_format=self.label_format,
            preprocessing=self.preprocessing, augment=self.augment, photo_augment=self.photo_augment,
        )


@dataclass(frozen=True)
class MixturePlan:
    """Which component each training index comes from, and how many each contributed."""

    picks: tuple[tuple[str, int], ...]
    counts: dict[str, int]
    repeats: dict[str, float]  # times each component's lines are seen per epoch


def build_plan(sizes: dict[str, int], weights: dict[str, float], length: int, seed: int) -> MixturePlan:
    """Draw ``length`` (component, index) picks in the requested proportions.

    A component smaller than its share is sampled with replacement (its lines
    repeat within the epoch); a larger one is sampled without replacement, so a
    different slice of it is used each run.
    """
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("Mixture weights must add up to more than zero.")
    rng = random.Random(seed)
    picks: list[tuple[str, int]] = []
    counts: dict[str, int] = {}
    repeats: dict[str, float] = {}
    for name in sorted(weights):
        quota = round(length * weights[name] / total)
        size = sizes.get(name, 0)
        if quota <= 0 or size <= 0:
            counts[name], repeats[name] = 0, 0.0
            continue
        if quota <= size:
            indices = rng.sample(range(size), quota)
        else:
            indices = [rng.randrange(size) for _ in range(quota)]
        picks.extend((name, index) for index in indices)
        counts[name] = quota
        repeats[name] = quota / size
    rng.shuffle(picks)
    return MixturePlan(picks=tuple(picks), counts=counts, repeats=repeats)


class MixedLineDataset(Dataset[dict[str, torch.Tensor]]):
    """One training epoch drawn from several datasets in fixed proportions."""

    def __init__(self, components: dict[str, Dataset], weights: dict[str, float], length: int, seed: int = 42) -> None:
        unknown = set(weights) - set(components)
        if unknown:
            raise ValueError(f"No dataset for mixture component(s): {', '.join(sorted(unknown))}")
        self.components = components
        self.plan = build_plan({name: len(dataset) for name, dataset in components.items()}, weights, length, seed)  # type: ignore[arg-type]

    def __len__(self) -> int:
        return len(self.plan.picks)

    def source(self, index: int) -> tuple[str, int]:
        return self.plan.picks[index]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        name, inner = self.plan.picks[index]
        return self.components[name][inner]

    def describe(self) -> str:
        parts = [
            f"{name} {self.plan.counts[name]} ({self.plan.counts[name] / max(1, len(self)):.0%}, x{self.plan.repeats[name]:.2f})"
            for name in sorted(self.plan.counts) if self.plan.counts[name]
        ]
        return f"{len(self)} lines/epoch: " + ", ".join(parts)


def parse_mix(text: str) -> dict[str, float]:
    """``"iam=0.4,gnhk=0.34,school=0.06,synthetic=0.2"`` -> weights."""
    weights: dict[str, float] = {}
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        name, _, value = part.partition("=")
        name = name.strip()
        if name not in (*COMPONENT_SOURCES, SYNTHETIC):
            raise ValueError(f"Unknown mixture component '{name}'. Known: {', '.join([*COMPONENT_SOURCES, SYNTHETIC])}.")
        try:
            weights[name] = float(value)
        except ValueError as error:
            raise ValueError(f"Mixture weight for '{name}' is not a number: {value!r}") from error
        if weights[name] < 0:
            raise ValueError(f"Mixture weight for '{name}' must not be negative.")
    if not weights:
        raise ValueError("The mixture is empty.")
    return weights


def build_components(
    names: Sequence[str],
    processor: TrOCRProcessor,
    *,
    max_target_length: int = 128,
    label_format: str = DEFAULT_LABEL_FORMAT,
    preprocessing: str = TRAINING_PREPROCESSING,
    augment: Callable[[Image.Image], Image.Image] | None = None,
    photo_augment: Callable[[Image.Image], Image.Image] | None = None,
    synthetic_seed: int = 0,
) -> dict[str, Dataset]:
    """Load every named component, raising a clear error when its data is missing."""
    shared = dict(
        max_target_length=max_target_length, label_format=label_format,
        preprocessing=preprocessing, augment=augment, photo_augment=photo_augment,
    )
    components: dict[str, Dataset] = {}
    for name in names:
        if name == SYNTHETIC:
            components[name] = SyntheticLineDataset(processor, seed=synthetic_seed, **shared)
            continue
        csv_path, root = COMPONENT_SOURCES[name]
        if not csv_path.is_file():
            raise FileNotFoundError(
                f"Mixture component '{name}' needs {csv_path}, which does not exist. "
                "Run its preparation script first (scripts/prepare_gnhk.py, scripts/prepare_school_notebooks.py)."
            )
        components[name] = IAMTrOCRDataset(csv_path, processor, project_root=root, **shared)
    return components
