"""Create enlarged contact sheets for manual modality review."""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "outputs" / "debug" / "modality_review.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "debug" / "modality_review_sheets"
PER_SHEET = 12
COLUMNS = 3
CELL_WIDTH = 720
CELL_HEIGHT = 330
IMAGE_BOX = (20, 48, CELL_WIDTH - 20, CELL_HEIGHT - 50)


def _fit_image(image: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    left, top, right, bottom = box
    width = right - left
    height = bottom - top
    scale = min(width / image.width, height / image.height)
    resized = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, height), "white")
    canvas.paste(resized, ((width - resized.width) // 2, (height - resized.height) // 2))
    return canvas


def main() -> None:
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Review manifest not found: {MANIFEST_PATH}")
    with MANIFEST_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("Review manifest is empty")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for sheet_index in range(0, len(rows), PER_SHEET):
        page_rows = rows[sheet_index:sheet_index + PER_SHEET]
        sheet_rows = (len(page_rows) + COLUMNS - 1) // COLUMNS
        sheet = Image.new("RGB", (COLUMNS * CELL_WIDTH, sheet_rows * CELL_HEIGHT), "#e8e8e8")
        draw = ImageDraw.Draw(sheet)
        for index, row in enumerate(page_rows):
            x = (index % COLUMNS) * CELL_WIDTH
            y = (index // COLUMNS) * CELL_HEIGHT
            crop_path = PROJECT_ROOT / row["crop_path"].replace("\\", "/")
            with Image.open(crop_path) as source:
                preview = _fit_image(source.convert("RGB"), IMAGE_BOX)
            sheet.paste(preview, (x + IMAGE_BOX[0], y + IMAGE_BOX[1]))
            draw.rectangle((x, y, x + CELL_WIDTH - 1, y + CELL_HEIGHT - 1), outline="#333333", width=2)
            draw.text((x + 18, y + 12), f"{row['candidate_id']} | current: {row['current_candidate_label']}", fill="#111111")
            draw.text((x + 18, y + CELL_HEIGHT - 32), f"{row['page_id']} | Heron: {row['heron_category']} {float(row['heron_confidence']):.3f}", fill="#333333")
        output_path = OUTPUT_DIR / f"review_{sheet_index // PER_SHEET + 1:02d}.png"
        sheet.save(output_path)
        print(f"Created: {output_path}")
    print(f"Candidates: {len(rows)}")
    print(f"Sheets: {(len(rows) + PER_SHEET - 1) // PER_SHEET}")


if __name__ == "__main__":
    main()