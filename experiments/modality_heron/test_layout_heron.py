"""Run Docling Layout Heron on one IAM page when invoked manually."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from transformers import RTDetrImageProcessor, RTDetrV2ForObjectDetection


PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGE_PATH = PROJECT_ROOT / "data" / "raw" / "iam" / "archive" / "data" / "001" / "a01-000x.png"
MODEL_NAME = "docling-project/docling-layout-heron"
DEBUG_PATH = PROJECT_ROOT / "outputs" / "debug" / "layout_heron_test.png"
CONFIDENCE_THRESHOLD = 0.6


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    with Image.open(IMAGE_PATH) as source_image:
        image = source_image.convert("RGB")

    processor = RTDetrImageProcessor.from_pretrained(MODEL_NAME)
    model = RTDetrV2ForObjectDetection.from_pretrained(MODEL_NAME).to(device)
    model.eval()

    inputs = processor(images=image, return_tensors="pt")
    inputs = {key: value.to(device) if torch.is_tensor(value) else value for key, value in inputs.items()}

    with torch.inference_mode():
        outputs = model(**inputs)

    target_sizes = torch.tensor([image.size[::-1]])
    results = processor.post_process_object_detection(
        outputs,
        target_sizes=target_sizes,
        threshold=CONFIDENCE_THRESHOLD,
    )[0]

    regions: list[tuple[str, float, tuple[float, float, float, float]]] = []
    for score, label_id, box in zip(results["scores"], results["labels"], results["boxes"]):
        category = model.config.id2label[int(label_id.item())]
        confidence = float(score.item())
        bbox = tuple(float(coordinate) for coordinate in box.tolist())
        regions.append((category, confidence, bbox))

    DEBUG_PATH.parent.mkdir(parents=True, exist_ok=True)
    debug_image = image.copy()
    draw = ImageDraw.Draw(debug_image)
    for index, (category, confidence, bbox) in enumerate(regions, start=1):
        draw.rectangle(bbox, outline=(255, 40, 40), width=5)
        label = f"{index}: {category} {confidence:.2f}"
        x0, y0, _, _ = bbox
        draw.text((x0 + 5, max(0, y0 - 20)), label, fill=(255, 40, 40))
    debug_image.save(DEBUG_PATH)

    print("=" * 50)
    print("Layout Heron Test")
    print("=" * 50)
    print(f"Model: {MODEL_NAME}")
    print(f"Device: {device}")
    print(f"Image: {IMAGE_PATH}")
    print(f"Image dimensions: {image.width}x{image.height}")
    print(f"Confidence threshold: {CONFIDENCE_THRESHOLD}")
    print(f"Number of detected regions: {len(regions)}")
    print()

    for index, (category, confidence, bbox) in enumerate(regions, start=1):
        print(f"Region {index}:")
        print(f"  category: {category}")
        print(f"  confidence: {confidence:.4f}")
        print(f"  bbox: {tuple(round(value, 2) for value in bbox)}")
        print()

    if device.type == "cuda":
        peak_memory_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        print(f"Peak GPU memory: {peak_memory_gb:.3f} GB")
    else:
        print("Peak GPU memory: unavailable (CUDA not used)")
    print(f"Debug image: {DEBUG_PATH}")


if __name__ == "__main__":
    main()