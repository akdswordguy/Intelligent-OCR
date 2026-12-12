"""Turning a read line into JSON and back, for the reader child process.

Inference runs in a child process with no Qt in it, so everything it produces
has to survive a pipe. ``LineConfidence`` and ``WordConfidence`` are frozen
dataclasses of primitives and tuples, which JSON can carry exactly - the only
care needed is that tuples come back as tuples, because the review code
compares and slices them.

This is the whole contract between the two processes. Keep it in one place:
a field added on one side and forgotten on the other is a bug that only shows
in a packaged build, which is the thing this split exists to avoid.
"""

from __future__ import annotations

from typing import Any

from src.inference.word_confidence import LineConfidence, WordConfidence


def word_to_dict(word: WordConfidence) -> dict[str, Any]:
    return {
        "word": word.word,
        "confidence": word.confidence,
        "mean_confidence": word.mean_confidence,
        "char_span": list(word.char_span),
        "alternatives": list(word.alternatives),
        "doubtful": word.doubtful,
    }


def word_from_dict(data: dict[str, Any]) -> WordConfidence:
    start, end = data["char_span"]
    return WordConfidence(
        word=data["word"],
        confidence=data["confidence"],
        mean_confidence=data["mean_confidence"],
        char_span=(start, end),
        alternatives=tuple(data["alternatives"]),
        doubtful=data["doubtful"],
    )


def line_to_dict(line: LineConfidence | None) -> dict[str, Any] | None:
    if line is None:
        return None
    return {
        "text": line.text,
        "sequence_score": line.sequence_score,
        "words": [word_to_dict(word) for word in line.words],
        "beam_texts": list(line.beam_texts),
    }


def line_from_dict(data: dict[str, Any] | None) -> LineConfidence | None:
    if data is None:
        return None
    return LineConfidence(
        text=data["text"],
        sequence_score=data["sequence_score"],
        words=tuple(word_from_dict(word) for word in data["words"]),
        beam_texts=tuple(data["beam_texts"]),
    )
