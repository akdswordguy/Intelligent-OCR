"""Start the local handwritten-document OCR review application."""

from __future__ import annotations

import argparse
import sys
import tkinter as tk
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.application.tk_app import OCRReviewApp
from src.application.tk_app import CHECKPOINT_PATH
from src.config import APP_DEFAULT_DECODER, DECODERS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", help="Optionally open one JPG or PNG when the app starts.")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH, help="Local TrOCR checkpoint directory; defaults to outputs/checkpoints/best_model.")
    parser.add_argument("--decoder", choices=sorted(DECODERS), default=APP_DEFAULT_DECODER, help=f"Decoder preset from src/config.py; default {APP_DEFAULT_DECODER}.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = tk.Tk()
    OCRReviewApp(root, initial_image=args.image, checkpoint_path=args.checkpoint, decoder_name=args.decoder)
    root.mainloop()


if __name__ == "__main__":
    main()
