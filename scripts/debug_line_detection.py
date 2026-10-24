"""Draw detected line boxes on a page image or PDF and save a debug PNG per page.

Phone photos are straightened first (deskew + dewarp, see
src/inference/page_geometry.rectify_page) unless --no-rectify is given; the
overlay is drawn on the straightened page. Loads no OCR model. Example:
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
from src.inference.page_geometry import rectify_page  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", type=Path, required=True, help="JPG, PNG or PDF.")
    parser.add_argument("--detector", choices=tuple(DETECTORS), default="v3")
    parser.add_argument("--no-rectify", action="store_true", help="Detect on the photo as loaded.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "debug")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    document = load_document(args.image)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for page in document.pages:
        image = page.image
        note = ""
        if not args.no_rectify:
            image, rectification = rectify_page(image)
            shift = float(abs(rectification.dewarp_offsets).max()) / rectification.scale
            note = f" (straightened: rotated {rectification.angle:.2f} deg, dewarp up to {shift:.0f} px)"
        detection = DETECTORS[args.detector](image)
        overlay = image.convert("RGB")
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
            f"Page {page.page_number}{note}: {len(detection.boxes)} line(s), confidence {detection.confidence:.2f}, "
            f"paragraph breaks before {sorted(detection.paragraph_breaks)}\n  {detection.message}\n"
            + "".join(f"  WARNING: {warning}\n" for warning in detection.warnings)
            + f"  Saved {output}"
        )


if __name__ == "__main__":
    main()
