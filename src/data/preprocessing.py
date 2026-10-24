"""Line-image preprocessing shared by training, evaluation and inference.

Training (``IAMTrOCRDataset``), the evaluator and ``TrOCRInference`` all call
``prepare_line_image`` so a checkpoint always sees the same kind of image it
was trained on.
"""

from __future__ import annotations

from PIL import Image, ImageOps

PREPROCESSORS = ("native", "autocontrast_grayscale")


def prepare_line_image(image: Image.Image, name: str) -> Image.Image:
    """Return an RGB copy of ``image`` after the named preprocessing.

    ``autocontrast_grayscale`` is idempotent, so applying it twice (e.g. by the
    evaluator and again inside ``TrOCRInference``) gives the same image.
    """
    rgb = image.convert("RGB")
    if name == "native":
        return rgb
    if name == "autocontrast_grayscale":
        return ImageOps.autocontrast(ImageOps.grayscale(rgb)).convert("RGB")
    raise ValueError(f"Unknown preprocessing option: {name}")
