"""Prototype page OCR pipeline: page segmentation + TrOCR line recognition."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw

from src.inference.line_detection import detect_text_lines, pad_to_line_aspect
from src.inference.trocr_inference import TrOCRInference
from src.application.mvp_pipeline import preprocess_page


@dataclass
class DetectedLine:
    line_index: int
    bbox: tuple[int, int, int, int]
    image: Image.Image
    text: str = ""


class PageInference:
    """Simple page-level OCR proof-of-concept using horizontal line segmentation."""

    def __init__(self, checkpoint_path: str | Path, device: str | None = None):
        self.checkpoint_path = str(checkpoint_path)
        self.inference = TrOCRInference(checkpoint_path=self.checkpoint_path, device=device)

    @staticmethod
    def _load_page(image_path: str | Path) -> Image.Image:
        with Image.open(image_path) as source:
            return source.convert("RGB")

    @staticmethod
    def _segment_page(image: Image.Image) -> list[tuple[int, int, int, int]]:
        return detect_text_lines(image).boxes

    @staticmethod
    def _crop_line(page_image: Image.Image, bbox: tuple[int, int, int, int], padding: int = 0) -> Image.Image:
        x1, y1, x2, y2 = bbox
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(page_image.width, x2 + padding)
        y2 = min(page_image.height, y2 + padding)
        return pad_to_line_aspect(page_image.crop((x1, y1, x2, y2)))

    @staticmethod
    def _draw_debug_image(page_image: Image.Image, regions: Sequence[tuple[int, int, int, int]], texts: Sequence[str]) -> str:
        output_dir = Path("outputs/debug")
        output_dir.mkdir(parents=True, exist_ok=True)
        debug_image = page_image.copy()
        draw = ImageDraw.Draw(debug_image)

        for idx, (x1, y1, x2, y2) in enumerate(regions, start=1):
            draw.rectangle((x1, y1, x2, y2), outline=(0, 255, 0), width=2)
            draw.text((x1 + 4, max(0, y1 - 18)), f"{idx}", fill=(0, 255, 0))

        output_path = output_dir / "page_ocr_debug.png"
        debug_image.save(output_path)
        return str(output_path)

    def run(self, page_image: str | Path) -> tuple[list[DetectedLine], str]:
        page = self._load_page(page_image)
        regions = self._segment_page(page)

        lines: list[DetectedLine] = []
        for line_index, bbox in enumerate(regions):
            cropped = self._crop_line(page, bbox)
            text = self.inference.predict_image(preprocess_page(cropped))
            lines.append(
                DetectedLine(
                    line_index=line_index,
                    bbox=bbox,
                    image=cropped,
                    text=text,
                )
            )

        debug_image_path = self._draw_debug_image(page, [line.bbox for line in lines], [line.text for line in lines])
        return lines, debug_image_path


def run_page_ocr(page_image: str | Path, checkpoint_path: str | Path, device: str | None = None) -> tuple[list[DetectedLine], str]:
    pipeline = PageInference(checkpoint_path=checkpoint_path, device=device)
    return pipeline.run(page_image)
