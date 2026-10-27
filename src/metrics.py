"""OCR evaluation metrics with shared, minimal text normalization."""

import html
import re
from collections.abc import Sequence

import jiwer

APOSTROPHES = re.compile(r"['’]")
PUNCTUATION = re.compile(r"[^\w\s]|_", re.UNICODE)


def normalize_text(text: str, *, lowercase: bool = True, ignore_punctuation: bool = False) -> str:
    """Collapse whitespace and, by default, case while retaining punctuation and words.

    HTML entities are decoded first: IAM transcripts store a quote as ``&quot;``
    (from its XML), so a correctly read ``"`` must not count as 5 extra errors.
    ``ignore_punctuation=True`` (secondary metric only) deletes apostrophes
    (``don't`` -> ``dont``) and turns every other punctuation mark into a space,
    so punctuation-only reference tokens disappear and ``well-known`` matches
    ``well known``.
    """
    text = html.unescape(str(text))
    if ignore_punctuation:
        text = PUNCTUATION.sub(" ", APOSTROPHES.sub("", text))
    collapsed = re.sub(r"\s+", " ", text.strip())
    return collapsed.lower() if lowercase else collapsed


def compute_cer_wer(
    references: Sequence[str],
    predictions: Sequence[str],
    *,
    strict: bool = False,
    ignore_punctuation: bool = False,
) -> tuple[float, float]:
    """Return character and word error rates for aligned OCR strings.

    The default is case-insensitive; ``strict=True`` keeps case and only collapses whitespace.
    ``ignore_punctuation=True`` gives the secondary punctuation-blind numbers.
    """
    options = {"lowercase": not strict, "ignore_punctuation": ignore_punctuation}
    normalized_references = [normalize_text(text, **options) for text in references]
    normalized_predictions = [normalize_text(text, **options) for text in predictions]
    return jiwer.cer(normalized_references, normalized_predictions), jiwer.wer(normalized_references, normalized_predictions)
