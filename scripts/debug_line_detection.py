"""Draw detected line boxes on a page image or PDF and save a debug PNG per page.

Loads no OCR model. Example:
    .\\.venv\\Scripts\\python.exe scripts\\debug_line_detection.py --image data\\user_samples\\letter.jpg
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from PIL import ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.application.mvp_pipeline import load_document  # noqa: E402
from src.inference.line_detection import DETECTORS  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", type=Path, required=True, help="JPG, PNG or PDF.")
    parser.add_argument("--detector", choices=tuple(DETECTORS), default="v2")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "debug")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    document = load_document(args.image)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for page in document.pages:
        detection = DETECTORS[args.detector](page.image)
        overlay = page.image.convert("RGB")
        draw = ImageDraw.Draw(overlay)
        line_width = max(2, overlay.width // 500)
        for index, box in enumerate(detection.boxes, start=1):
            color = (0, 90, 220) if index - 1 in detection.paragraph_breaks else (220, 0, 0)
            draw.rectangle(box, outline=color, width=line_width)
            draw.text((box[0] + 4, box[1] + 2), str(index), fill=color)
        output = args.output_dir / f"line_detection_{args.image.stem}_p{page.page_number}_{args.detector}_{stamp}.png"
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite: {output}")
        overlay.save(output)
        print(
            f"Page {page.page_number}: {len(detection.boxes)} line(s), confidence {detection.confidence:.2f}, "
            f"paragraph breaks before {sorted(detection.paragraph_breaks)}\n  {detection.message}\n  Saved {output}"
        )


if __name__ == "__main__":
    main()
