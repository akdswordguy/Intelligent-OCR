"""B2 auto-correct: propose a word only when the evidence is strong.

The review app never forces a change (spec B2 in
``docs/INTELLIGENT_REVIEW_SPEC.md``); this module turns one recognized line
into ``{word index: Suggestion}`` for ``build_line_words``, and the same
function is what the evaluator measures.

A word is only a candidate for correction when **all** of these hold:

1. it is not in the language model's vocabulary (a real word is left alone,
   even a wrong one: correcting those is what raises CER);
2. the recogniser is not confident about it (``confidence_ceiling``);
3. it is not protected - a number, an acronym, a mid-line capitalised word
   (a name), or a word in the user dictionary.

Candidates are the other beams' readings at that position plus lexicon words
within ``max_edit_distance`` of it, and one is proposed only if it beats the
original by ``min_gain`` nats of context log-probability, scored in the line's
own context with ``lm.window_log_prob``.

**Name protection is the point of step 3.** The benchmark pages are full of
words no lexicon has - `aditya`, `swordguy`, `CSE`, `Geitonogamy`,
`Papaya` - and an unprotected speller turns every one of them into a common
word. Those are exactly the words a reader needs to see unchanged.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from src.application.review import Suggestion
from src.config import (
    AUTOCORRECT_CONFIDENCE_CEILING, AUTOCORRECT_LEXICON_SIZE, AUTOCORRECT_MAX_EDIT_DISTANCE,
    AUTOCORRECT_MIN_GAIN, AUTOCORRECT_MIN_LENGTH,
)
from src.inference.word_confidence import LineConfidence
from src.lm.ngram import tokenize

# Punctuation that may sit around a word without being part of it.
_EDGE = r"\"'`([{.,;:!?)\]}\u2018\u2019\u201c\u201d-"
_SPLIT = re.compile(rf"^([{_EDGE}]*)(.*?)([{_EDGE}]*)$", re.DOTALL)
_HAS_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)
_HAS_DIGIT = re.compile(r"\d")


@dataclass(frozen=True)
class AutocorrectSettings:
    """Every threshold the engine has. Tune them on a validation split, never on test."""

    confidence_ceiling: float = AUTOCORRECT_CONFIDENCE_CEILING
    """Words the recogniser is at least this sure of are never touched."""

    max_edit_distance: int = AUTOCORRECT_MAX_EDIT_DISTANCE
    """Largest character edit distance from the raw word to a lexicon candidate."""

    min_gain: float = AUTOCORRECT_MIN_GAIN
    """Context log-probability the candidate must beat the original by, in nats."""

    lexicon_size: int = AUTOCORRECT_LEXICON_SIZE
    """Only the most frequent words are correction targets; rare words are noise."""

    min_length: int = AUTOCORRECT_MIN_LENGTH
    """Short words carry too little evidence to correct."""

    protect_capitalised: bool = True
    """Leave a mid-line capitalised word alone: it is usually a name."""

    protect_all_caps: bool = True
    """Leave CSE, IELTS and other acronyms alone."""


def split_affixes(word: str) -> tuple[str, str, str]:
    """``'(xeno-'`` -> ``('(', 'xeno', '-')``; the core is what gets corrected."""
    match = _SPLIT.match(word)
    assert match is not None  # the pattern matches every string
    return match.group(1), match.group(2), match.group(3)


def match_case(original: str, replacement: str) -> str:
    """Give the replacement the original's capitalisation."""
    if original.isupper() and len(original) > 1:
        return replacement.upper()
    if original[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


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


class Autocorrector:
    """Proposes corrections for one line at a time. Build it once: the lexicon is sorted up front."""

    def __init__(self, lm, settings: AutocorrectSettings | None = None, user_dictionary=()):
        self.lm = lm
        self.settings = settings or AutocorrectSettings()
        self.user_dictionary = {word.lower() for word in user_dictionary}
        self.lexicon = self._build_lexicon()
        self.by_length: dict[int, list[str]] = {}
        for word in self.lexicon:
            self.by_length.setdefault(len(word), []).append(word)

    def _build_lexicon(self) -> list[str]:
        """The most frequent real words of the LM, in frequency order."""
        models = getattr(self.lm, "models", [self.lm])
        scored: dict[str, float] = {}
        for model in models:
            for word in model.words:
                if _HAS_LETTER.search(word) and not _HAS_DIGIT.search(word):
                    score = model.unigram_log_prob(word)
                    if word not in scored or score > scored[word]:
                        scored[word] = score
        ranked = sorted(scored, key=lambda word: -scored[word])
        return ranked[: self.settings.lexicon_size]

    # --- protection --------------------------------------------------------
    def protection(self, word: str, index: int, confidence: float | None) -> str | None:
        """Why this word must be left alone, or None if it may be corrected."""
        settings = self.settings
        _, core, _ = split_affixes(word)
        if not core or not _HAS_LETTER.search(core):
            return "punctuation or symbol"
        if _HAS_DIGIT.search(core):
            return "contains a digit"
        # What the word *is* comes before how much evidence there is about it,
        # so a protected word reports why it is protected, not that it is short.
        if core.lower() in self.user_dictionary:
            return "in the user dictionary"
        if settings.protect_all_caps and core.isupper() and len(core) > 1:
            return "acronym"
        if settings.protect_capitalised and index > 0 and core[:1].isupper():
            return "capitalised mid-line: probably a name"
        if len(core) < settings.min_length:
            return "too short to judge"
        if confidence is not None and confidence >= settings.confidence_ceiling:
            return "the recogniser is confident"
        if self.is_known(core):
            return "a known word"
        return None

    def is_known(self, core: str) -> bool:
        """Known if every LM token of the word is in the vocabulary.

        The LM splits clitics the way its corpus does, so ``didn't`` is
        ``did`` + ``n't`` and ``world's`` is ``world`` + ``'s``. Looking the
        whole string up instead makes every contraction and possessive an
        unknown word, and the speller then proposes ``didn`` for ``didn't``:
        24 of the first measurement's 57 edits were that mistake.
        """
        tokens = tokenize(core)
        return bool(tokens) and all(self.lm.in_vocab(token) for token in tokens)

    # --- candidates --------------------------------------------------------
    def candidates(self, core: str, alternatives=()) -> list[str]:
        """Beam readings first (they are evidence from the image), then near lexicon words."""
        found: list[str] = []
        seen: set[str] = set()
        for alternative in alternatives:
            _, alternative_core, _ = split_affixes(alternative)
            lowered = alternative_core.lower()
            if lowered and lowered != core.lower() and lowered not in seen and self.is_known(lowered):
                found.append(lowered)
                seen.add(lowered)
        lowered = core.lower()
        limit = self.settings.max_edit_distance
        for length in range(len(lowered) - limit, len(lowered) + limit + 1):
            for word in self.by_length.get(length, ()):
                if word in seen:
                    continue
                if bounded_edit_distance(lowered, word, limit) <= limit:
                    found.append(word)
                    seen.add(word)
        return found

    # --- one line ----------------------------------------------------------
    def suggest_line(self, line: LineConfidence) -> dict[int, Suggestion]:
        """Suggestions by word index for one recognized line."""
        words = [word.word for word in line.words]
        suggestions: dict[int, Suggestion] = {}
        for index, word in enumerate(line.words):
            if self.protection(word.word, index, word.confidence) is not None:
                continue
            prefix, core, suffix = split_affixes(word.word)
            options = self.candidates(core, word.alternatives)
            if not options:
                continue
            left = tokenize(" ".join(words[:index]))[-2:]
            right = tokenize(" ".join(words[index + 1:]))[:2]
            baseline = self.lm.window_log_prob(left, tokenize(core), right)
            best, best_score = None, baseline + self.settings.min_gain
            for option in options:
                score = self.lm.window_log_prob(left, tokenize(option), right)
                if score > best_score:
                    best, best_score = option, score
            if best is None:
                continue
            proposed = prefix + match_case(core, best) + suffix
            if proposed == word.word:
                continue
            source = "beam" if best in {split_affixes(a)[1].lower() for a in word.alternatives} else "dictionary"
            suggestions[index] = Suggestion(
                proposed=proposed,
                reason=f"{word.word!r} is not a known word; {proposed!r} fits the sentence better "
                       f"(+{best_score - baseline:.1f} nats)",
                source=source,
            )
        return suggestions

    def correct_words(self, line: LineConfidence) -> list[str]:
        """The line's words with every suggestion applied: what the evaluator scores."""
        words = [word.word for word in line.words]
        for index, suggestion in self.suggest_line(line).items():
            words[index] = suggestion.proposed
        return words

    def correct_text(self, line: LineConfidence) -> str:
        return " ".join(self.correct_words(line))

    def with_settings(self, **changes) -> "Autocorrector":
        """A copy with different thresholds, reusing the lexicon (tuning calls this a lot)."""
        clone = object.__new__(Autocorrector)
        clone.lm = self.lm
        clone.settings = replace(self.settings, **changes)
        clone.user_dictionary = self.user_dictionary
        clone.lexicon = self.lexicon
        clone.by_length = self.by_length
        if clone.settings.lexicon_size != self.settings.lexicon_size:
            raise ValueError("Changing lexicon_size needs a new Autocorrector.")
        return clone
