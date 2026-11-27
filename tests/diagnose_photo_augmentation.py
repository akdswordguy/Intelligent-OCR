"""How much does photo augmentation move a crop away from its own transcript?

Diagnostic, not a test. Photo augmentation fires each of its ten transforms
independently at ``--photo-aug-prob``, so at p=0.5 a crop collects about four
of them at once. If the result is a line the recogniser can no longer read,
the transcript is no longer supported by the picture and the sample teaches
noise.

It is measured with a checkpoint trained on clean scans only
(``stage1_v3_20261121``), so the whole difference comes from the image. Run::

    .venv/Scripts/python.exe tests/diagnose_photo_augmentation.py --limit 300 --probabilities 0 0.35 0.5
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DECODERS  # noqa: E402
from src.data.photo_augmentation import PhotoAugmenter  # noqa: E402
from src.data.preprocessing import prepare_line_image  # noqa: E402
from src.inference.trocr_inference import TrOCRInference  # noqa: E402
from src.metrics import compute_cer_wer  # noqa: E402

VALIDATION = PROJECT_ROOT / "data" / "processed" / "validation.csv"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "outputs" / "checkpoints" / "stage1_v3_20261121" / "best_model")
    parser.add_argument("--dataset-csv", type=Path, default=VALIDATION)
    parser.add_argument("--limit", type=int, default=300, help="Lines sampled from the split (seeded).")
    parser.add_argument("--probabilities", type=float, nargs="+", default=(0.0, 0.35, 0.5))
    parser.add_argument("--decoder", default="beam4_suppress", choices=tuple(DECODERS))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON summary path.")
    return parser.parse_args(argv)


def resolve(csv_path: Path, value: str) -> Path:
    raw = Path(value.replace("\\", "/"))
    for candidate in (raw, csv_path.parent / raw, csv_path.parent.parent / raw,
                      PROJECT_ROOT / raw, PROJECT_ROOT / "data" / "processed" / raw):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(value)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    with args.dataset_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows = random.Random(args.seed).sample(rows, min(args.limit, len(rows)))
    originals = [Image.open(resolve(args.dataset_csv, row["image_path"])).convert("RGB") for row in rows]
    references = [row["text"] for row in rows]

    inference = TrOCRInference(checkpoint_path=str(args.checkpoint))
    options = dict(DECODERS[args.decoder])
    results = {}
    for probability in args.probabilities:
        augmenter = PhotoAugmenter(probability, seed=args.seed)
        crops = [prepare_line_image(augmenter(image), "autocontrast_grayscale") for image in originals]
        predictions = inference.predict_images(crops, batch_size=args.batch_size, **options)
        cer, wer = compute_cer_wer(references, predictions)
        # How many transforms a crop collects on average at this probability.
        expected = sum(augmenter.probability_of(name) for name, _ in __import__("src.data.photo_augmentation",
                                                                                fromlist=["TRANSFORMS"]).TRANSFORMS)
        results[f"{probability}"] = {"cer": cer, "wer": wer, "expected_transforms": round(expected, 2)}
        print(f"photo-aug p={probability}: CER {cer:.4f} WER {wer:.4f} "
              f"({expected:.1f} transforms per crop on average)", flush=True)

    summary = {"checkpoint": str(args.checkpoint), "dataset_csv": str(args.dataset_csv),
               "lines": len(rows), "decoder": args.decoder, "seed": args.seed, "results": results}
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
