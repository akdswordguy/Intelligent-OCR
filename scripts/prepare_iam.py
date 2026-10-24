"""Extract IAM line crops and labels from the raw archive.

This rebuilds data/processed; do not run it unless regeneration is intended.
"""

import csv
from pathlib import Path
import xml.etree.ElementTree as ET

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = PROJECT_ROOT / "data" / "raw" / "iam" / "archive" / "data"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"


def main() -> None:
    image_dir = OUTPUT_DIR / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    forms = sorted(INPUT_DIR.rglob("*.png"))
    print(f"Found {len(forms)} IAM form images.")
    with (OUTPUT_DIR / "labels.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_path", "text", "writer_id", "form_id", "line_id"])
        line_count = 0
        for form_path in forms:
            with Image.open(form_path) as source:
                image = source.copy()
                description = image.info.get("Description")
            if not description:
                continue
            root = ET.fromstring(description)
            handwritten = root.find("handwritten-part")
            if handwritten is None:
                continue
            for line in handwritten.findall("line"):
                components = line.findall(".//cmp")
                if not components:
                    continue
                min_x = max(0, min(int(item.attrib["x"]) for item in components) - 10)
                min_y = max(0, min(int(item.attrib["y"]) for item in components) - 10)
                max_x = min(image.width, max(int(item.attrib["x"]) + int(item.attrib["width"]) for item in components) + 10)
                max_y = min(image.height, max(int(item.attrib["y"]) + int(item.attrib["height"]) for item in components) + 10)
                line_id = line.attrib["id"]
                image.crop((min_x, min_y, max_x, max_y)).save(image_dir / f"{line_id}.png")
                writer.writerow([Path("images") / f"{line_id}.png", line.attrib.get("text", ""), root.attrib.get("writer-id"), root.attrib.get("id"), line_id])
                line_count += 1
    print(f"Extracted {line_count} line images to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
