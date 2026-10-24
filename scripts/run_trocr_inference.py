"""Minimal CLI for running TrOCR inference on a single image."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.trocr_inference import TrOCRInference


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TrOCR inference on a single image.")
    parser.add_argument("--image", required=True, help="Path to the input image file.")
    parser.add_argument("--checkpoint", required=True, help="Path to a TrOCR checkpoint directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    inference = TrOCRInference(args.checkpoint)
    text = inference.predict_image(args.image)

    print("==================================================")
    print("TrOCR Inference")
    print("==================================================")
    print(f"Model: {args.checkpoint}")
    print(f"Device: {inference.device}")
    print("Beam size: 4")
    print("Max new tokens: 128")
    print()
    print("Input:")
    print(args.image)
    print()
    print("Recognized text:")
    print(text)


if __name__ == "__main__":
    main()
