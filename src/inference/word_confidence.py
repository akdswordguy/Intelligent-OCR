"""Per-word confidence and beam alternatives for one recognized line.

Pure helpers: they take token strings, log-probabilities and beam texts, so they
can be tested without a model. ``TrOCRInference.predict_with_confidence`` feeds
them from ``generate(..., output_scores=True)``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher

# Byte-level BPE (RoBERTa) marks a token that starts after a space with this character.
WORD_START = "Ġ"


@dataclass(frozen=True)
class WordConfidence:
    word: str
    confidence: float  # lowest token probability in the word
    mean_confidence: float
    char_span: tuple[int, int]  # [start, end) in LineConfidence.text
    alternatives: tuple[str, ...]  # other beams' readings at this position, best beam first
    doubtful: bool  # some beam reads this position differently


@dataclass(frozen=True)
class LineConfidence:
    text: str
    sequence_score: float  # length-normalized log-probability of the best beam
    words: tuple[WordConfidence, ...]
    beam_texts: tuple[str, ...]  # all returned beams, best first


def group_word_tokens(tokens: Sequence[str]) -> list[list[int]]:
    """Group token indices into whitespace-separated words.

    A new word starts at the first token and at every token beginning with the
    BPE space marker, so punctuation attached to a word ("Mr.") stays in it,
    matching ``text.split()``.
    """
    groups: list[list[int]] = []
    for index, token in enumerate(tokens):
        if not groups or token.startswith(WORD_START):
            groups.append([index])
        else:
            groups[-1].append(index)
    return groups


def char_spans(text: str, words: Sequence[str]) -> list[tuple[int, int]]:
    """Locate each word in ``text`` in order; a word that cannot be found gets an empty span at the cursor."""
    spans: list[tuple[int, int]] = []
    cursor = 0
    for word in words:
        start = text.find(word, cursor)
        if start < 0:
            spans.append((cursor, cursor))
            continue
        spans.append((start, start + len(word)))
        cursor = start + len(word)
    return spans


def align_alternatives(best: Sequence[str], others: Sequence[Sequence[str]]) -> tuple[list[tuple[str, ...]], list[bool]]:
    """For each word of the best beam, collect differing readings from the other beams.

    Words are aligned with ``difflib.SequenceMatcher``. A replaced span of equal
    length maps word by word; an unequal span gives each best word the whole
    replacement phrase. A position is doubtful if any beam replaces or drops it.
    """
    alternatives: list[list[str]] = [[] for _ in best]
    doubtful = [False] * len(best)
    for other in others:
        matcher = SequenceMatcher(a=list(best), b=list(other), autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                continue
            for offset, index in enumerate(range(i1, i2)):
                doubtful[index] = True
                if tag != "replace":
                    continue
                reading = other[j1 + offset] if i2 - i1 == j2 - j1 else " ".join(other[j1:j2])
                if reading != best[index] and reading not in alternatives[index]:
                    alternatives[index].append(reading)
    return [tuple(items) for items in alternatives], doubtful


def build_line_confidence(
    *,
    tokens: Sequence[str],
    log_probs: Sequence[float],
    tokens_to_string: Callable[[list[str]], str],
    text: str,
    beam_texts: Sequence[str],
    sequence_score: float,
) -> LineConfidence:
    """Combine generated (non-special) tokens of the best beam into word confidences.

    ``tokens`` and ``log_probs`` must already exclude special and prefix tokens.
    Words whose tokens decode to whitespace only (e.g. a lone space token) are dropped.
    """
    if len(tokens) != len(log_probs):
        raise ValueError("tokens and log_probs must have the same length.")
    words: list[str] = []
    probabilities: list[list[float]] = []
    for group in group_word_tokens(tokens):
        word = tokens_to_string([tokens[index] for index in group]).strip()
        if not word:
            continue
        words.append(word)
        probabilities.append([math.exp(log_probs[index]) for index in group])

    other_beams = [beam.split() for beam in beam_texts[1:]]
    alternatives, doubtful = align_alternatives(words, other_beams)
    spans = char_spans(text, words)
    return LineConfidence(
        text=text,
        sequence_score=sequence_score,
        words=tuple(
            WordConfidence(
                word=word,
                confidence=min(probs),
                mean_confidence=sum(probs) / len(probs),
                char_span=span,
                alternatives=alts,
                doubtful=flag,
            )
            for word, probs, span, alts, flag in zip(words, probabilities, spans, alternatives, doubtful)
        ),
        beam_texts=tuple(beam_texts),
    )


def low_confidence_flags(
    line: LineConfidence,
    first_threshold: float | None = None,
    threshold: float | None = None,
    beam_threshold: float | None = None,
) -> list[bool]:
    """Per-word review flags using the calibrated thresholds from ``src.config``.

    This is the ``doubtful`` rule of ``scripts/tune_word_confidence.py``: a word
    is flagged when its confidence falls below the plain threshold for its
    position, **or** when another beam reads that position differently and its
    confidence falls below ``beam_threshold``. Beam disagreement is evidence in
    its own right, so that cut sits higher than the other two.

    Pass ``beam_threshold=0.0`` to get the older two-threshold ``first_word``
    rule back, which is what the tuning script does when it compares them.
    """
    from src.config import (
        DOUBTFUL_BEAM_THRESHOLD,
        DOUBTFUL_FIRST_WORD_THRESHOLD,
        DOUBTFUL_WORD_THRESHOLD,
    )

    first = DOUBTFUL_FIRST_WORD_THRESHOLD if first_threshold is None else first_threshold
    other = DOUBTFUL_WORD_THRESHOLD if threshold is None else threshold
    beam = DOUBTFUL_BEAM_THRESHOLD if beam_threshold is None else beam_threshold
    return [
        word.confidence < (first if index == 0 else other)
        or (word.doubtful and word.confidence < beam)
        for index, word in enumerate(line.words)
    ]
