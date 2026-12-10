"""The word list both correction passes share.

``src/application/autocorrect.py`` (B2, OCR uncertainty) and
``src/application/spellcheck.py`` (writer spelling) need the same two things:
the language model's most frequent real words, and the words within a small
edit distance of a given string. Building that list walks the whole LM
vocabulary, so it is built once and shared.

Frequency order matters: the list is the *dictionary*. A word inside it is
treated as correctly spelled and is never a correction target; a word outside
it is a candidate for correction. The LM's full vocabulary cannot play that
role, because a corpus the size of WikiText-103 contains common misspellings
too (``teh``, ``wich``, ``untill`` are all in it, all far outside the top
50,000).
"""

from __future__ import annotations

import re

from src.lm.ngram import UNK

_HAS_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)
_HAS_DIGIT = re.compile(r"\d")


def bounded_edit_distance(a: str, b: str, limit: int) -> int:
    """Levenshtein distance, giving up (returning ``limit + 1``) once it exceeds ``limit``."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        if min(current) > limit:
            return limit + 1
        previous = current
    return previous[-1]


def bounded_osa_distance(a: str, b: str, limit: int) -> int:
    """Levenshtein with transpositions (optimal string alignment), bounded by ``limit``.

    A swapped pair is one mistake, not two: ``recieve`` is one edit from
    ``receive``, ``thier`` one from ``their``. Plain Levenshtein puts both at
    two, which is why the spelling pass uses this distance and B2 - whose
    thresholds were measured with plain Levenshtein - does not.
    """
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    before, previous = None, list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            cost = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb))
            if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                cost = min(cost, before[j - 2] + 1)
            current.append(cost)
        if min(current) > limit:
            return limit + 1
        before, previous = previous, current
    return previous[-1]


class Lexicon:
    """The ``size`` most frequent letter-only words of a language model."""

    def __init__(self, lm, size: int):
        self.size = size
        self.words = self._rank(lm)[:size]
        self._set = set(self.words)
        self.by_length: dict[int, list[str]] = {}
        for word in self.words:
            self.by_length.setdefault(len(word), []).append(word)

    @staticmethod
    def _rank(lm) -> list[str]:
        models = getattr(lm, "models", [lm])
        scored: dict[str, float] = {}
        for model in models:
            words = [word for word in model.words
                     if word != UNK and _HAS_LETTER.search(word) and not _HAS_DIGIT.search(word)]
            # One vectorised call: scoring 300,000 words one at a time took seconds.
            for word, score in zip(words, model.unigram_log_probs(words)):
                if word not in scored or score > scored[word]:
                    scored[word] = float(score)
        return sorted(scored, key=lambda word: -scored[word])

    def __contains__(self, word: object) -> bool:
        return isinstance(word, str) and word.lower() in self._set

    def __len__(self) -> int:
        return len(self.words)

    def near(self, core: str, limit: int, skip: set[str] = frozenset(), transpositions: bool = False) -> list[str]:
        """Lexicon words within ``limit`` edits of ``core`` (shortest candidates first).

        With ``transpositions``, a swapped pair of letters counts as one edit.
        """
        distance = bounded_osa_distance if transpositions else bounded_edit_distance
        lowered = core.lower()
        found: list[str] = []
        for length in range(len(lowered) - limit, len(lowered) + limit + 1):
            for word in self.by_length.get(length, ()):
                if word not in skip and word != lowered and distance(lowered, word, limit) <= limit:
                    found.append(word)
        return found
