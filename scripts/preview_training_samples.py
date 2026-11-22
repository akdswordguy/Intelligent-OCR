"""Draw a grid of the lines a training run would actually see.

Every component of the mixture is shown after the exact pipeline the model gets
(``photo_augment`` on the RGB photo, then the shared preprocessing, then the
mild augmentation), with its transcript underneath, so the data can be checked
before an overnight run.

    .\\.venv\\Scripts\\python.exe scripts\\preview_training_samples.py ^
        --mix "iam=0.4,gnhk=0.34,school=0.06,synthetic=0.2" --photo-aug-prob 0.5 ^
        --out outputs\\debug\\v4_samples_20261122
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import TRAINING_PREPROCESSING  # noqa: E402
from src.data.augmentation import LineAugmenter  # noqa: E402
from src.data.mixture import SYNTHETIC, build_components, parse_mix  # noqa: E402
from src.data.photo_augmentation import PhotoAugmenter  # noqa: E402
from src.data.preprocessing import prepare_line_image  # noqa: E402

ROW_HEIGHT = 78
TEXT_HEIGHT = 20
WIDTH = 1500


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mix", default="iam=0.4,gnhk=0.34,school=0.06,synthetic=0.2")
    parser.add_argument("--augment-prob", type=float, default=0.5)
    parser.add_argument("--margin-prob", type=float, default=None)
    parser.add_argument("--photo-aug-prob", type=float, default=0.5)
    parser.add_argument("--per-component", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True, help="New directory for the grid (never overwritten).")
    return parser.parse_args(argv)


def pipeline_image(dataset, index: int, photo: PhotoAugmenter | None, augment: LineAugmenter | None) -> Image.Image:
    """The line as the model sees it, short of the processor's resize and normalisation."""
    image = dataset.load_image(index)
    if photo is not None:
        image = photo(image)
    image = prepare_line_image(image, TRAINING_PREPROCESSING)
    return augment(image) if augment is not None else image


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.out.exists():
        raise FileExistsError(f"Refusing to overwrite: {args.out}")
    weights = parse_mix(args.mix)
    margin_prob = args.augment_prob if args.margin_prob is None else args.margin_prob
    augment = LineAugmenter(args.augment_prob, seed=args.seed, margin_probability=margin_prob)
    photo = PhotoAugmenter(args.photo_aug_prob, seed=args.seed) if args.photo_aug_prob > 0 else None
    components = build_components(sorted(weights), processor=None)  # type: ignore[arg-type]

    font = ImageFont.load_default(size=13)
    header = ImageFont.load_default(size=17)
    panels: list[tuple[str, list[tuple[Image.Image, str]]]] = []
    for name in sorted(components):
        dataset = components[name]
        step = max(1, len(dataset) // max(1, args.per_component))
        rows = []
        for position in range(args.per_component):
            index = (position * step + args.seed) % len(dataset)
            rows.append((pipeline_image(dataset, index, photo, augment), dataset.text(index)))
            if name == SYNTHETIC:  # also show one untouched, to judge the renderer itself
                rows.append((dataset.load_image(index), f"[no augmentation] {dataset.text(index)}"))
        panels.append((name, rows))

    height = sum(40 + len(rows) * (ROW_HEIGHT + TEXT_HEIGHT) for _, rows in panels) + 20
    grid = Image.new("RGB", (WIDTH, height), "white")
    draw = ImageDraw.Draw(grid)
    y = 10
    for name, rows in panels:
        draw.rectangle((0, y, WIDTH, y + 28), fill="#1f2937")
        draw.text((10, y + 6), f"{name}  ({len(rows)} samples)", fill="white", font=header)
        y += 40
        for image, text in rows:
            scale = min((WIDTH - 20) / image.width, ROW_HEIGHT / image.height)
            shown = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                                 Image.Resampling.LANCZOS)
            grid.paste(shown.convert("RGB"), (10, y))
            draw.text((10, y + ROW_HEIGHT + 2), text[:170], fill="#334155", font=font)
            y += ROW_HEIGHT + TEXT_HEIGHT
    args.out.mkdir(parents=True)
    path = args.out / "training_samples.png"
    grid.save(path)
    print(f"{sum(len(rows) for _, rows in panels)} samples from {len(panels)} component(s) -> {path}")


if __name__ == "__main__":
    main()
