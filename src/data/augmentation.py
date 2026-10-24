"""Mild training-only augmentation for handwritten line crops.

Each transform fires independently with probability ``probability`` (plan:
0.5): rotation, elastic distortion, blur, stroke thickening/thinning,
brightness/contrast jitter and horizontal shear. Applied after the shared
preprocessing, so the contrast jitter is not undone by autocontrast.
"""

from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter

PAPER = 255


def _rotate(image: Image.Image, rng: random.Random) -> Image.Image:
    return image.rotate(rng.uniform(-3.0, 3.0), resample=Image.Resampling.BICUBIC, expand=True, fillcolor=PAPER)


def _shear(image: Image.Image, rng: random.Random) -> Image.Image:
    """Horizontal shear of up to about 8 degrees (a change in slant)."""
    shear = rng.uniform(-0.14, 0.14)
    width, height = image.size
    extra = int(abs(shear) * height + 0.5)
    offset = -shear * height if shear > 0 else 0.0
    # The affine maps each output pixel (x, y) to the input pixel (x + shear*y + offset, y).
    return image.transform(
        (width + extra, height), Image.Transform.AFFINE, (1, shear, offset, 0, 1, 0),
        resample=Image.Resampling.BICUBIC, fillcolor=PAPER,
    )


def _elastic(image: Image.Image, rng: random.Random) -> Image.Image:
    """Smooth random warp: displacements on a coarse grid (about half a line height apart),
    upsampled bilinearly, at most ~2% of the line height."""
    width, height = image.size
    grid_h = 3
    grid_w = max(3, round(2 * width / max(height, 1)))
    generator = torch.Generator().manual_seed(rng.randrange(2**31))
    amplitude = 0.02 * height
    coarse = (torch.rand(1, 2, grid_h, grid_w, generator=generator) * 2 - 1) * amplitude
    displacement = F.interpolate(coarse, size=(height, width), mode="bicubic", align_corners=True)[0]
    ys, xs = torch.meshgrid(torch.arange(height, dtype=torch.float32), torch.arange(width, dtype=torch.float32), indexing="ij")
    grid = torch.stack(
        ((xs + displacement[0]) / max(width - 1, 1) * 2 - 1, (ys + displacement[1]) / max(height - 1, 1) * 2 - 1),
        dim=-1,
    )[None]
    pixels = torch.from_numpy(np.asarray(image, dtype=np.float32))[None, None]
    warped = F.grid_sample(pixels - PAPER, grid, mode="bilinear", padding_mode="zeros", align_corners=True) + PAPER
    return Image.fromarray(warped[0, 0].clamp(0, 255).round().to(torch.uint8).numpy(), mode="L")


def _blur(image: Image.Image, rng: random.Random) -> Image.Image:
    return image.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))


def _stroke(image: Image.Image, rng: random.Random) -> Image.Image:
    """3x3 erosion or dilation of the dark ink (MinFilter thickens strokes, MaxFilter thins them)."""
    return image.filter(ImageFilter.MinFilter(3) if rng.random() < 0.5 else ImageFilter.MaxFilter(3))


def _jitter(image: Image.Image, rng: random.Random) -> Image.Image:
    image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.85, 1.15))
    return ImageEnhance.Contrast(image).enhance(rng.uniform(0.75, 1.25))


TRANSFORMS = (("rotate", _rotate), ("elastic", _elastic), ("blur", _blur), ("stroke", _stroke), ("jitter", _jitter), ("shear", _shear))


class LineAugmenter:
    """Callable PIL -> PIL (RGB) augmentation. ``probability=0`` returns the image unchanged."""

    def __init__(self, probability: float = 0.5, seed: int | None = None) -> None:
        if not 0 <= probability <= 1:
            raise ValueError("Augmentation probability must be in [0, 1].")
        self.probability = probability
        self.rng = random.Random(seed)

    def __call__(self, image: Image.Image) -> Image.Image:
        if self.probability == 0:
            return image
        gray = image.convert("L")
        for _, transform in TRANSFORMS:
            if self.rng.random() < self.probability:
                gray = transform(gray, self.rng)
        return gray.convert("RGB")
