"""Run a single-page handwritten OCR proof-of-concept."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.page_inference import PageInference


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run page-level OCR over a single handwritten page.")
    parser.add_argument("--image", required=True, help="Path to the full-page image.")
    parser.add_argument("--checkpoint", required=True, help="Path to the TrOCR checkpoint directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    page = PageInference(checkpoint_path=args.checkpoint)
    lines, debug_path = page.run(args.image)

    print("==================================================")
    print("Intelligent OCR - Page Test")
    print("==================================================")
    print(f"Image: {args.image}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Device: {page.inference.device}")
    print(f"Detected lines: {len(lines)}")
    print()

    for line in lines:
        print(f"Line {line.line_index + 1}:")
        print(f"  Bounding box: {line.bbox}")
        print(f"  Text: {line.text}")
        print()

    final_text = "\n".join(line.text for line in lines)
    print("Final recognized text:")
    print("----------------------")
    print(final_text)
    print("----------------------")
    print(f"Debug image: {debug_path}")


if __name__ == "__main__":
    main()
