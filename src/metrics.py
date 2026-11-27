"""OCR evaluation metrics with shared, minimal text normalization."""

import html
import re
from collections.abc import Sequence

import jiwer

APOSTROPHES = re.compile(r"['’]")
PUNCTUATION = re.compile(r"[^\w\s]|_", re.UNICODE)

# A list marker a writer puts in the margin: a bullet glyph, a dash or a
# numbered or lettered item, followed by space. Page furniture, not words: a
# real page carries them and a transcript usually does not, so scoring them
# punishes a recogniser for reading the page correctly (see bio2 in
# docs/IMPROVEMENT_PLAN.md). Only at the very start of a line, and only when
# something follows, so a line that *is* a dash is left alone.
LIST_MARKER = re.compile(
    r"^[\s]*"
    r"(?:[-‐-―*•▸▹►▻▷▶·‣⁃>»→]+"
    r"|\(?\d{1,2}(?:\.\d{1,2})*[.)\]]?"
    r"|\(?[a-zA-Z][.)\]])"
    r"[\s.]+(?=\S)"
)


def strip_list_marker(text: str) -> str:
    """Remove one leading list marker: ``"3. Species same"`` -> ``"Species same"``.

    One marker only, so ``"- - -"`` does not disappear word by word.
    """
    return LIST_MARKER.sub("", text, count=1)


def normalize_text(
    text: str,
    *,
    lowercase: bool = True,
    ignore_punctuation: bool = False,
    ignore_list_markers: bool = False,
) -> str:
    """Collapse whitespace and, by default, case while retaining punctuation and words.

    HTML entities are decoded first: IAM transcripts store a quote as ``&quot;``
    (from its XML), so a correctly read ``"`` must not count as 5 extra errors.
    ``ignore_punctuation=True`` (secondary metric only) deletes apostrophes
    (``don't`` -> ``dont``) and turns every other punctuation mark into a space,
    so punctuation-only reference tokens disappear and ``well-known`` matches
    ``well known``.
    ``ignore_list_markers=True`` drops one leading bullet or item number from
    the line, on both sides, so a page's margin bullets are not scored as text.
    """
    text = html.unescape(str(text))
    if ignore_list_markers:
        text = strip_list_marker(text)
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
    ignore_list_markers: bool = False,
) -> tuple[float, float]:
    """Return character and word error rates for aligned OCR strings.

    The default is case-insensitive; ``strict=True`` keeps case and only collapses whitespace.
    ``ignore_punctuation=True`` gives the secondary punctuation-blind numbers.
    ``ignore_list_markers=True`` drops a leading bullet or item number from
    both sides; it is off everywhere except page-level scoring, where the
    transcripts do not record the writer's margin bullets.
    """
    options = {"lowercase": not strict, "ignore_punctuation": ignore_punctuation,
               "ignore_list_markers": ignore_list_markers}
    normalized_references = [normalize_text(text, **options) for text in references]
    normalized_predictions = [normalize_text(text, **options) for text in predictions]
    return jiwer.cer(normalized_references, normalized_predictions), jiwer.wer(normalized_references, normalized_predictions)
