"""OCR evaluation metrics with shared, minimal text normalization."""

import re
from collections.abc import Sequence

import jiwer


def normalize_text(text: str) -> str:
    """Normalize case and whitespace while retaining punctuation and words."""
    return re.sub(r"\s+", " ", str(text).lower().strip())


def compute_cer_wer(references: Sequence[str], predictions: Sequence[str]) -> tuple[float, float]:
    """Return character and word error rates for aligned OCR strings."""
    normalized_references = [normalize_text(text) for text in references]
    normalized_predictions = [normalize_text(text) for text in predictions]
    return jiwer.cer(normalized_references, normalized_predictions), jiwer.wer(normalized_references, normalized_predictions)
