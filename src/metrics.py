"""OCR evaluation metrics with shared, minimal text normalization."""

import re
from collections.abc import Sequence

import jiwer


def normalize_text(text: str, *, lowercase: bool = True) -> str:
    """Collapse whitespace and, by default, case while retaining punctuation and words."""
    collapsed = re.sub(r"\s+", " ", str(text).strip())
    return collapsed.lower() if lowercase else collapsed


def compute_cer_wer(references: Sequence[str], predictions: Sequence[str], *, strict: bool = False) -> tuple[float, float]:
    """Return character and word error rates for aligned OCR strings.

    The default is case-insensitive; ``strict=True`` keeps case and only collapses whitespace.
    """
    normalized_references = [normalize_text(text, lowercase=not strict) for text in references]
    normalized_predictions = [normalize_text(text, lowercase=not strict) for text in predictions]
    return jiwer.cer(normalized_references, normalized_predictions), jiwer.wer(normalized_references, normalized_predictions)
