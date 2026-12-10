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
                                               (and never a word the LM has
                                               seen at all: see require_unseen)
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
    SPELLCHECK_REQUIRE_UNSEEN,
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

    require_unseen: bool = SPELLCHECK_REQUIRE_UNSEEN
    """Only question a word the language model has never seen anywhere.

    The dictionary (the frequency lexicon) is what makes a word *suspicious*;
    this is what stops the pass acting on a rare but real one. On the 451
    reference lines of school_notebooks val it removed every one of the three
    correct words the pass would otherwise have changed - the British
    ``summarise``, the plural ``pluses`` and ``educations`` - at the cost of
    one real fix (``alway`` -> ``always``). What it gives up is the handful of
    misspellings so common that a 100M-word corpus contains them (``teh``,
    ``wich``); those are left to the reader.
    """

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
        _, core, suffix = split_affixes(word)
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
        # A word broken over two lines ("transpor- tation") is half a word, and
        # the half is never in the dictionary. Three of the first measurement's
        # four bad proposals were line-break fragments.
        if "-" in suffix:
            return "hyphenated at a line break: half a word"
        if len(core) < settings.min_length:
            return "too short to judge"
        if self.is_spelled(core):
            return "a dictionary word"
        if settings.require_unseen and self.in_vocabulary(core):
            return "rare, but the language model has seen it"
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

    def joins_into_a_word(self, core: str, neighbours: Sequence[str]) -> bool:
        """True if the word is half of a word written with a space in it.

        "Now adays", "manu factured", "undergra duate": a word split in two is
        not a misspelling, and the halves are never in the dictionary. This is
        the hyphen rule without the hyphen, and it needs the neighbours, so it
        lives here rather than in ``protection``.
        """
        lowered = core.lower()
        for neighbour in neighbours:
            _, other, _ = split_affixes(str(neighbour))
            if not other:
                continue
            for joined in (other.lower() + lowered, lowered + other.lower()):
                if joined in self.lex or joined in self.user_dictionary:
                    return True
        return False

    def in_vocabulary(self, core: str) -> bool:
        """True if the LM has seen every part of the word, however rarely."""
        tokens = [token for token in tokenize(core) if _HAS_LETTER.search(token)]
        return bool(tokens) and all(self.lm.in_vocab(token) for token in tokens)

    # --- one line ----------------------------------------------------------
    def suggest_words(self, words: Sequence[str], before: Sequence[str] = (), after: Sequence[str] = ()) -> dict[int, Suggestion]:
        """Spelling proposals by word index for one line of text.

        ``before`` and ``after`` are the neighbouring lines' words, so a word
        at the edge of a line is still scored in its sentence's context.
        """
        # "transpor- / tation": the hyphen protects the first half, and this
        # protects the second, which is not a word either.
        continuation = bool(before) and str(before[-1]).rstrip().endswith("-")
        suggestions: dict[int, Suggestion] = {}
        for index, word in enumerate(words):
            if index == 0 and continuation:
                continue
            if self.protection(word, index) is not None:
                continue
            prefix, core, suffix = split_affixes(word)
            neighbours = ([words[index - 1]] if index else list(before[-1:])) + \
                         ([words[index + 1]] if index + 1 < len(words) else list(after[:1]))
            if self.joins_into_a_word(core, neighbours):
                continue
            # Transpositions count as one edit: "recieve" is one slip, not two.
            options = self.lex.near(core, self.settings.max_edit_distance, transpositions=True)
            if not options:
                continue
            left = tokenize(" ".join(list(before) + list(words[:index])))[-2:]
            right = tokenize(" ".join(list(words[index + 1:]) + list(after)))[:2]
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

    def suggest_page(self, lines: Sequence[LineConfidence | None]) -> dict[int, dict[int, Suggestion]]:
        """Proposals for a whole page, by line index then word index.

        A page is read as running text: each line is scored with the line
        before and the line after as context, because a sentence does not stop
        at the edge of a line.
        """
        words = [[word.word for word in line.words] if line is not None else [] for line in lines]
        proposals: dict[int, dict[int, Suggestion]] = {}
        for index, line_words in enumerate(words):
            if not line_words:
                continue
            before = words[index - 1] if index else []
            after = words[index + 1] if index + 1 < len(words) else []
            found = self.suggest_words(line_words, before, after)
            if found:
                proposals[index] = found
        return proposals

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
