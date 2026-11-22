"""Photo-realistic augmentation for line crops (REAL_WORLD_PLAN step R2.2).

IAM is clean flatbed scans: black ink, white paper, no rules, no shadows, no
compression. Real input is a phone photo of ruled notebook paper with coloured
ink, a margin rule, show-through from the back of the page, a shadow across the
page, camera blur, JPEG artefacts and low resolution.

Unlike ``LineAugmenter`` these transforms run on the **RGB crop before**
``prepare_line_image``, because that is the order reality uses: the paper, the
ink colour and the camera come first, the app's greyscale and autocontrast
after. Each transform fires independently with ``probability``.
"""

from __future__ import annotations

import io
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

RULE_COLOURS = ((168, 190, 214), (150, 175, 205), (190, 200, 190), (176, 188, 200))
MARGIN_RULE_COLOURS = ((214, 150, 160), (206, 120, 130), (190, 160, 180))
INK_COLOURS = ((26, 34, 90), (18, 44, 130), (40, 40, 48), (96, 30, 120), (16, 86, 48))
PAPER_TINTS = ((252, 250, 243), (246, 243, 232), (238, 238, 240), (250, 244, 228), (235, 240, 238))


def _ink_mask(pixels: np.ndarray) -> np.ndarray:
    """Dark pixels, as a soft 0..1 weight: 1 on the stroke, 0 on the paper."""
    grey = pixels.mean(axis=2)
    paper = float(np.percentile(grey, 85))
    writing = float(np.percentile(grey, 5))
    if paper - writing < 20:
        return np.zeros(grey.shape, dtype=np.float32)
    return np.clip((paper - grey) / (paper - writing), 0.0, 1.0).astype(np.float32)


def _ink_colour(image: Image.Image, rng: random.Random) -> Image.Image:
    """Recolour the writing: a scan's black ink becomes blue, purple or green pen."""
    pixels = np.asarray(image, dtype=np.float32)
    weight = _ink_mask(pixels)[..., None]
    ink = np.array(INK_COLOURS[rng.randrange(len(INK_COLOURS))], dtype=np.float32)
    ink = np.clip(ink + rng.uniform(-18, 18), 0, 255)
    return Image.fromarray(np.clip(pixels * (1 - weight) + ink * weight, 0, 255).astype(np.uint8))


def _paper_tint(image: Image.Image, rng: random.Random) -> Image.Image:
    """Tint the paper without touching the writing (grey, cream or greenish pages)."""
    pixels = np.asarray(image, dtype=np.float32)
    weight = _ink_mask(pixels)[..., None]
    tint = np.array(PAPER_TINTS[rng.randrange(len(PAPER_TINTS))], dtype=np.float32) / 255.0
    tinted = np.clip(pixels * tint * rng.uniform(0.88, 1.02), 0, 255)
    return Image.fromarray(np.clip(tinted * (1 - weight) + pixels * weight, 0, 255).astype(np.uint8))


def _ruled_lines(image: Image.Image, rng: random.Random) -> Image.Image:
    """Draw the ruled paper the line was written on, through the crop."""
    result = image.copy()
    draw = ImageDraw.Draw(result)
    width, height = result.size
    thickness = max(1, round(height * rng.uniform(0.012, 0.03)))
    colour = RULE_COLOURS[rng.randrange(len(RULE_COLOURS))]
    pitch = height * rng.uniform(0.75, 1.5)
    start = rng.uniform(height * 0.55, height * 0.95)
    y = start
    while y < height + pitch:
        drift = rng.uniform(-0.01, 0.01) * width  # the page is never perfectly square to the camera
        draw.line((0, y, width, y + drift), fill=colour, width=thickness)
        y += pitch
    y = start - pitch
    while y > -pitch:
        draw.line((0, y, width, y + rng.uniform(-0.01, 0.01) * width), fill=colour, width=thickness)
        y -= pitch
    return result


def _margin_rule(image: Image.Image, rng: random.Random) -> Image.Image:
    """The red margin rule of a notebook, caught at one side of the crop."""
    result = image.copy()
    draw = ImageDraw.Draw(result)
    width, height = result.size
    thickness = max(1, round(height * rng.uniform(0.012, 0.028)))
    x = rng.uniform(0, width * 0.08) if rng.random() < 0.7 else rng.uniform(width * 0.92, width)
    draw.line((x, 0, x + rng.uniform(-0.01, 0.01) * height, height),
              fill=MARGIN_RULE_COLOURS[rng.randrange(len(MARGIN_RULE_COLOURS))], width=thickness)
    return result


def _show_through(image: Image.Image, rng: random.Random) -> Image.Image:
    """Writing from the back of the page: the crop's own ink, mirrored, faint and blurred."""
    ghost = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT).filter(ImageFilter.GaussianBlur(rng.uniform(0.6, 1.8)))
    ghost = ghost.rotate(rng.uniform(-2, 2), resample=Image.Resampling.BILINEAR, fillcolor=(255, 255, 255))
    shift = round(image.height * rng.uniform(-0.35, 0.35))
    shifted = Image.new("RGB", image.size, (255, 255, 255))
    shifted.paste(ghost, (round(image.width * rng.uniform(-0.1, 0.1)), shift))
    return Image.blend(image, Image.fromarray(np.minimum(np.asarray(image), np.asarray(shifted))), rng.uniform(0.08, 0.22))


def _shadow(image: Image.Image, rng: random.Random) -> Image.Image:
    """A soft brightness gradient across the crop (the photographer's own shadow)."""
    width, height = image.size
    xs = np.linspace(0, 1, width, dtype=np.float32)[None, :]
    ys = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    direction = rng.random()
    ramp = xs if direction < 0.4 else (ys if direction < 0.6 else (xs + ys) / 2)
    if rng.random() < 0.5:
        ramp = 1 - ramp
    depth = rng.uniform(0.12, 0.42)
    gain = (1 - depth * ramp)[..., None]
    return Image.fromarray(np.clip(np.asarray(image, dtype=np.float32) * gain, 0, 255).astype(np.uint8))


def _perspective(image: Image.Image, rng: random.Random) -> Image.Image:
    """Small keystone warp: the page was not parallel to the camera."""
    width, height = image.size
    shift = lambda scale: rng.uniform(-scale, scale)  # noqa: E731
    source = [(0, 0), (width, 0), (width, height), (0, height)]
    target = [
        (shift(width * 0.012), shift(height * 0.06)),
        (width + shift(width * 0.012), shift(height * 0.06)),
        (width + shift(width * 0.012), height + shift(height * 0.06)),
        (shift(width * 0.012), height + shift(height * 0.06)),
    ]
    matrix = []
    for (sx, sy), (tx, ty) in zip(source, target):
        matrix.append([tx, ty, 1, 0, 0, 0, -sx * tx, -sx * ty])
        matrix.append([0, 0, 0, tx, ty, 1, -sy * tx, -sy * ty])
    try:
        coefficients = np.linalg.solve(np.array(matrix, dtype=np.float64), np.array(source, dtype=np.float64).reshape(8))
    except np.linalg.LinAlgError:
        return image
    edge = tuple(int(value) for value in np.asarray(image).reshape(-1, 3)[::97].mean(axis=0))
    return image.transform((width, height), Image.Transform.PERSPECTIVE, coefficients,
                           resample=Image.Resampling.BICUBIC, fillcolor=edge)


def _camera_blur(image: Image.Image, rng: random.Random) -> Image.Image:
    """Defocus, or motion blur along the writing."""
    if rng.random() < 0.5:
        return image.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.6)))
    kernel = [0.0] * 25
    for column in range(5):
        kernel[2 * 5 + column] = 1.0
    return image.filter(ImageFilter.Kernel((5, 5), kernel, scale=5))


def _low_resolution(image: Image.Image, rng: random.Random) -> Image.Image:
    """Downscale to a phone-photo line height and back, losing stroke detail."""
    target = rng.uniform(0.3, 0.75)
    small = image.resize((max(8, round(image.width * target)), max(8, round(image.height * target))),
                         Image.Resampling.BILINEAR)
    return small.resize(image.size, Image.Resampling.BILINEAR)


def _jpeg(image: Image.Image, rng: random.Random) -> Image.Image:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=rng.randint(22, 62))
    buffer.seek(0)
    with Image.open(buffer) as compressed:
        return compressed.convert("RGB")


# Order matters: paper and ink first, then what the page gained (rules,
# show-through), then the camera (perspective, shadow, blur, resolution, JPEG).
TRANSFORMS = (
    ("ink_colour", _ink_colour),
    ("paper_tint", _paper_tint),
    ("ruled_lines", _ruled_lines),
    ("margin_rule", _margin_rule),
    ("show_through", _show_through),
    ("perspective", _perspective),
    ("shadow", _shadow),
    ("camera_blur", _camera_blur),
    ("low_resolution", _low_resolution),
    ("jpeg", _jpeg),
)
# A margin rule reaches a line crop far less often than ruled lines do.
PROBABILITY_SCALE = {"margin_rule": 0.3, "show_through": 0.6, "perspective": 0.6, "low_resolution": 0.5}


# The processor squeezes every crop into 384x384, so working on a line wider
# than this wastes time on detail that is thrown away: capping the long side
# makes the whole mixture about twice as fast to load.
MAX_WORKING_SIDE = 1000


class PhotoAugmenter:
    """Callable RGB -> RGB. ``probability=0`` returns the image unchanged."""

    def __init__(self, probability: float = 0.5, seed: int | None = None, *, max_side: int = MAX_WORKING_SIDE) -> None:
        if not 0 <= probability <= 1:
            raise ValueError("Photo augmentation probability must be in [0, 1].")
        self.probability = probability
        self.max_side = max_side
        self.rng = random.Random(seed)

    def reseed(self, seed: int) -> None:
        """Give this augmenter its own stream (dataloader workers each get one)."""
        self.rng.seed(seed)

    def probability_of(self, name: str) -> float:
        return self.probability * PROBABILITY_SCALE.get(name, 1.0)

    def __call__(self, image: Image.Image) -> Image.Image:
        if self.probability == 0:
            return image
        result = image.convert("RGB")
        longest = max(result.size)
        if self.max_side and longest > self.max_side:
            scale = self.max_side / longest
            result = result.resize((max(1, round(result.width * scale)), max(1, round(result.height * scale))),
                                   Image.Resampling.LANCZOS)
        for name, transform in TRANSFORMS:
            if self.rng.random() < self.probability_of(name):
                result = transform(result, self.rng)
        return result
