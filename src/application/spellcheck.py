"""Writer-spelling correction: a second pass, independent of OCR confidence.

B2 auto-correct (``src/application/autocorrect.py``) only looks at words the
recogniser is unsure of, because its job is to repair *misreadings*. A word
the model read confidently and correctly - ``recieve``, exactly as the writer
spelled it - never reaches it. This pass is the other half: it reads the final
text as text, with no reference to the image at all, and flags words that are
not in the dictionary.

The two passes are deliberately kept apart:

=================  ==========================  ==============================
                   B2 auto-correct             spelling pass (this module)
=================  ==========================  ==============================
asks               "did the model misread?"    "did the writer misspell?"
gate               OCR confidence < ceiling    none: every word is read
dictionary         the LM's whole vocabulary   the top-N frequency lexicon
candidates         other beams, then lexicon   lexicon only (no image evidence)
shown as           the word, pre-corrected     a tracked change, exact text kept
=================  ==========================  ==============================

The dictionary differs on purpose. B2 may not touch a word the LM has ever
seen, since correcting real words is what raises CER. A speller must: the LM's
vocabulary contains ``teh``, ``wich`` and ``untill``, so "in the vocabulary"
would wave every common misspelling through. The frequency lexicon does not
contain them.

**Name protection still governs everything.** The pages this is built for are
full of words no lexicon holds - ``aditya``, ``swordguy``, ``CSE``,
``Geitonogamy``, ``xenogamy``, ``Papaya``. Correcting them would be worse than
leaving a misspelling alone, so a word is left untouched when it is
capitalised mid-line, an acronym, carries a digit, is in the user dictionary,
or is short. What remains must still beat its own reading by ``min_gain`` nats
of context log-probability before it is even proposed - and a proposal is a
tracked change the reader accepts or rejects, never an edit.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from src.application.autocorrect import _HAS_DIGIT, _HAS_LETTER, match_case, split_affixes
from src.application.lexicon import Lexicon
from src.application.review import Suggestion
from src.config import (
    SPELLCHECK_LEXICON_SIZE, SPELLCHECK_MAX_EDIT_DISTANCE, SPELLCHECK_MIN_GAIN, SPELLCHECK_MIN_LENGTH,
)
from src.inference.word_confidence import LineConfidence
from src.lm.ngram import tokenize

SPELLING_SOURCE = "spelling"


@dataclass(frozen=True)
class SpellSettings:
    """Thresholds of the spelling pass. Tune them on a hand-checked sample, never on test."""

    max_edit_distance: int = SPELLCHECK_MAX_EDIT_DISTANCE
    """Largest edit distance from the written word to a dictionary word, swaps counting as one edit."""

    min_gain: float = SPELLCHECK_MIN_GAIN
    """Context log-probability the candidate must beat the written word by, in nats."""

    lexicon_size: int = SPELLCHECK_LEXICON_SIZE
    """Size of the dictionary: a word inside it is spelled correctly by definition."""

    min_length: int = SPELLCHECK_MIN_LENGTH
    """Short words carry too little evidence; ``teh`` is also ``tea`` and ``ten``."""

    protect_capitalised: bool = True
    """Leave a mid-line capitalised word alone: it is usually a name."""

    protect_all_caps: bool = True
    """Leave CSE, IELTS and other acronyms alone."""


class SpellChecker:
    """Proposes spelling corrections for a line of final text, whatever the OCR confidence."""

    def __init__(self, lm, settings: SpellSettings | None = None, user_dictionary=(), lexicon: Lexicon | None = None):
        self.lm = lm
        self.settings = settings or SpellSettings()
        self.user_dictionary = {word.lower() for word in user_dictionary}
        if lexicon is not None and lexicon.size != self.settings.lexicon_size:
            raise ValueError("The shared lexicon was built for a different lexicon_size.")
        self.lex = lexicon or Lexicon(lm, self.settings.lexicon_size)

    @property
    def lexicon(self) -> list[str]:
        return self.lex.words

    # --- protection --------------------------------------------------------
    def protection(self, word: str, index: int) -> str | None:
        """Why this word must be left alone, or None if its spelling may be questioned.

        ``index`` is the word's position in the line: the first word of a line
        is capitalised by convention, so its capital says nothing about it
        being a name.
        """
        settings = self.settings
        _, core, _ = split_affixes(word)
        if not core or not _HAS_LETTER.search(core):
            return "punctuation or symbol"
        if _HAS_DIGIT.search(core):
            return "contains a digit"
        if core.lower() in self.user_dictionary:
            return "in the user dictionary"
        if settings.protect_all_caps and core.isupper() and len(core) > 1:
            return "acronym"
        if settings.protect_capitalised and index > 0 and core[:1].isupper():
            return "capitalised mid-line: probably a name"
        if len(core) < settings.min_length:
            return "too short to judge"
        if self.is_spelled(core):
            return "a dictionary word"
        return None

    def is_spelled(self, core: str) -> bool:
        """True if every part of the word is in the dictionary.

        The LM splits clitics (``didn't`` -> ``did`` + ``n't``), so the parts
        are looked up, not the whole string: otherwise every contraction and
        possessive looks misspelled.
        """
        tokens = [token for token in tokenize(core) if _HAS_LETTER.search(token)]
        if not tokens:
            return True
        return all(token in self.lex or token in self.user_dictionary or token.startswith("'") or token == "n't"
                   for token in tokens)

    # --- one line ----------------------------------------------------------
    def suggest_words(self, words: Sequence[str]) -> dict[int, Suggestion]:
        """Spelling proposals by word index for one line of text."""
        suggestions: dict[int, Suggestion] = {}
        for index, word in enumerate(words):
            if self.protection(word, index) is not None:
                continue
            prefix, core, suffix = split_affixes(word)
            # Transpositions count as one edit: "recieve" is one slip, not two.
            options = self.lex.near(core, self.settings.max_edit_distance, transpositions=True)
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
            if proposed == word:
                continue
            suggestions[index] = Suggestion(
                proposed=proposed,
                reason=f"{core!r} is not in the dictionary; {best!r} fits the sentence "
                       f"(+{best_score - baseline:.1f} nats)",
                source=SPELLING_SOURCE,
            )
        return suggestions

    def suggest_line(self, line: LineConfidence) -> dict[int, Suggestion]:
        """The same proposals for a recognised line (the OCR confidences are ignored)."""
        return self.suggest_words([word.word for word in line.words])

    def suggest_text(self, text: str) -> dict[int, Suggestion]:
        return self.suggest_words(text.split())

    def corrected_text(self, text: str) -> str:
        """Every proposal applied: the clean copy of one line."""
        words = text.split()
        for index, suggestion in self.suggest_text(text).items():
            words[index] = suggestion.proposed
        return " ".join(words)

    def with_settings(self, **changes) -> "SpellChecker":
        """A copy with different thresholds, reusing the lexicon (tuning calls this a lot)."""
        settings = replace(self.settings, **changes)
        if settings.lexicon_size != self.settings.lexicon_size:
            raise ValueError("Changing lexicon_size needs a new SpellChecker.")
        clone = object.__new__(SpellChecker)
        clone.lm, clone.settings = self.lm, settings
        clone.user_dictionary, clone.lex = self.user_dictionary, self.lex
        return clone
