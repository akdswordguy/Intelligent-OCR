"""Mild training-only augmentation for handwritten line crops.

Each transform fires independently with probability ``probability`` (plan:
0.5): rotation, elastic distortion, blur, stroke thickening/thinning,
brightness/contrast jitter and horizontal shear. Applied after the shared
preprocessing, so the contrast jitter is not undone by autocontrast.

``margin`` (v4) is the exception with its own ``margin_probability``: it pads
the crop, so it makes the model tolerant of how tightly a line is boxed rather
than changing the writing.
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


# Random crop-margin augmentation (v4). IAM crops are cut at the writing's
# bounding box +-10 px, so the model only ever saw tight lines and read a
# loosely boxed "An apple a day keeps doctor away." as "An angle a day ...".
# Extra padding is drawn per side as a fraction of the crop height: generous
# above and below (where a hand-drawn box is loosest), less at the sides.
MARGIN_VERTICAL_RANGE = (0.0, 0.6)
MARGIN_HORIZONTAL_RANGE = (0.0, 0.3)


def _background(image: Image.Image) -> int:
    """The crop's own paper level: the median of its border pixels, not pure white."""
    pixels = np.asarray(image)
    return int(np.median(np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])))


def _margin(image: Image.Image, rng: random.Random) -> Image.Image:
    """Pad the crop with its own background, as a box drawn loosely around the line would."""
    width, height = image.size
    top, bottom = (round(rng.uniform(*MARGIN_VERTICAL_RANGE) * height) for _ in range(2))
    left, right = (round(rng.uniform(*MARGIN_HORIZONTAL_RANGE) * height) for _ in range(2))
    if not (top or bottom or left or right):
        return image
    padded = Image.new(image.mode, (width + left + right, height + top + bottom), _background(image))
    padded.paste(image, (left, top))
    return padded


# ``margin`` is last: the other transforms model the writing on the page, which
# happens before anyone draws a box around it.
TRANSFORMS = (("rotate", _rotate), ("elastic", _elastic), ("blur", _blur), ("stroke", _stroke), ("jitter", _jitter), ("shear", _shear), ("margin", _margin))


class LineAugmenter:
    """Callable PIL -> PIL (RGB) augmentation.

    ``margin_probability`` defaults to ``probability``; set it on its own to
    ablate the crop-margin augmentation. Both at 0 returns the image unchanged.
    """

    def __init__(self, probability: float = 0.5, seed: int | None = None, *, margin_probability: float | None = None) -> None:
        if margin_probability is None:
            margin_probability = probability
        if not 0 <= probability <= 1 or not 0 <= margin_probability <= 1:
            raise ValueError("Augmentation probabilities must be in [0, 1].")
        self.probability = probability
        self.margin_probability = margin_probability
        self.rng = random.Random(seed)

    def probability_of(self, name: str) -> float:
        return self.margin_probability if name == "margin" else self.probability

    def reseed(self, seed: int) -> None:
        """Give this augmenter its own stream (dataloader workers each get one)."""
        self.rng.seed(seed)

    def __call__(self, image: Image.Image) -> Image.Image:
        if self.probability == 0 and self.margin_probability == 0:
            return image
        gray = image.convert("L")
        for name, transform in TRANSFORMS:
            if self.rng.random() < self.probability_of(name):
                gray = transform(gray, self.rng)
        return gray.convert("RGB")
