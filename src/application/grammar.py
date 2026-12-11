"""Grammar correction by confusion set: the cheap route, Route A.

The spelling pass (``src/application/spellcheck.py``) can never see a grammar
error, by construction. It only acts on words the LM has *never seen*, and
``their``, ``there``, ``your``, ``its`` and ``then`` are among the commonest
words in English. A writer who puts ``their`` where ``there`` belongs has
written a perfectly spelled word in the wrong place, and every earlier pass
waves it through:

=================  =========================  ==========================  =========================
                   B2 auto-correct            spelling pass               grammar pass (this one)
=================  =========================  ==========================  =========================
asks               "did the model misread?"   "did the writer misspell?"  "is this the wrong word?"
gate               OCR confidence < ceiling   none                        none
candidates         other beams, then lexicon  lexicon neighbours          **its confusion set only**
word must be       anything unprotected       absent from the lexicon     a known confusion word
=================  =========================  ==========================  =========================

**Candidates come from a fixed list, not from the lexicon.** That is the whole
safety argument. An edit-distance search over real words would propose ``form``
for ``from`` and ``on`` for ``in`` everywhere; a confusion set proposes only
within a group that is genuinely confusable, so the pass can be wrong about
*which* member belongs but never about what it is choosing between.

The scoring discipline is the spelling pass's, deliberately: a member of the
group is proposed only when it beats what the writer wrote by ``min_gain``
nats of context log-probability under the same WikiText LM. Nothing is ever
applied: each proposal is a tracked change the reader accepts or rejects, in a
third highlight colour (FINAL_APP_SPEC section 4).

**What this cannot do.** Agreement at a distance ("the list of items *are*"),
tense consistency across a sentence, missing articles, word order - none of
them are a choice between two spellings, so none are reachable this way.
Route B in FINAL_APP_SPEC (a T5 grammar model in ONNX) is what would cover
them, at a few hundred MB and the risk of rewriting meaning.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

from src.application.autocorrect import match_case, split_affixes
from src.application.review import Suggestion
from src.config import GRAMMAR_MAX_ALTERNATIVES, GRAMMAR_MIN_GAIN, GRAMMAR_SKIP_DOUBTFUL
from src.inference.word_confidence import LineConfidence
from src.lm.ngram import tokenize

GRAMMAR_SOURCE = "grammar"


# Groups of genuinely confusable words. Every member is a real, common word, so
# no earlier pass will touch any of them.
#
# Rules this list is built to:
#   - only words a writer confuses for *each other*, never a general synonym set;
#   - every member common enough that the LM has solid counts for it, since a
#     rare member would win on sparsity rather than on grammar;
#   - no proper nouns and no content words, so the pass can never rewrite a
#     name or a technical term (the failure the spelling pass is prone to);
#   - no group whose members are freely interchangeable in the same slot
#     (e.g. "shall"/"will"), where the LM's preference is style, not grammar.
CONFUSION_SETS: tuple[tuple[str, ...], ...] = (
    # homophones and near-homophones
    ("their", "there", "they're"),
    ("your", "you're"),
    ("its", "it's"),
    ("whose", "who's"),
    ("to", "too"),
    ("then", "than"),
    ("lose", "loose"),
    ("affect", "effect"),
    ("accept", "except"),
    ("advice", "advise"),
    ("practice", "practise"),
    ("principal", "principle"),
    ("stationary", "stationery"),
    ("complement", "compliment"),
    ("passed", "past"),
    ("led", "lead"),
    ("quiet", "quite"),
    ("weather", "whether"),
    ("were", "where", "we're"),
    ("off", "of"),
    # agreement and tense
    ("is", "are"),
    ("was", "were"),
    ("has", "have"),
    ("does", "do"),
    ("know", "knew", "known"),
    ("go", "went", "gone"),
    ("see", "saw", "seen"),
    ("take", "took", "taken"),
    ("give", "gave", "given"),
    ("write", "wrote", "written"),
    ("begin", "began", "begun"),
    ("choose", "chose", "chosen"),
    ("rise", "rose", "risen"),
    ("eat", "ate", "eaten"),
    ("drive", "drove", "driven"),
    # articles
    ("a", "an"),
)


def _build_index(groups: Iterable[Sequence[str]]) -> dict[str, tuple[str, ...]]:
    """Map each word to every other word it is confusable with.

    A word may appear in more than one group, and ``were`` does: it belongs to
    the tense pair ``was``/``were`` and to the homophone group
    ``were``/``where``/``we're``. Confusability is not a partition of the
    vocabulary, so the groups are unioned rather than kept apart. Union is
    order-independent, which a first-group-wins rule would not be; the result
    is sorted for the same reason.
    """
    index: dict[str, set[str]] = {}
    for group in groups:
        members = tuple(dict.fromkeys(word.lower() for word in group))
        if len(members) < 2:
            raise ValueError(f"a confusion set needs at least two members: {group!r}")
        for word in members:
            index.setdefault(word, set()).update(other for other in members if other != word)
    return {word: tuple(sorted(others)) for word, others in index.items()}


CONFUSION_INDEX: dict[str, tuple[str, ...]] = _build_index(CONFUSION_SETS)


@dataclass(frozen=True)
class GrammarSettings:
    """Thresholds of the grammar pass. Tune them on a hand-checked sample, never on test."""

    min_gain: float = GRAMMAR_MIN_GAIN
    """Context log-probability, in nats, the alternative must beat the written word by."""

    max_alternatives: int = GRAMMAR_MAX_ALTERNATIVES
    """Most members of a group to score; groups are small, this is a guard, not a tuning knob."""

    skip_doubtful: bool = GRAMMAR_SKIP_DOUBTFUL
    """Never judge a word the recogniser is unsure it read correctly.

    This pass's premise is "the writer chose the wrong word". When the OCR is
    doubtful, that premise is unsound - we do not know what the writer wrote,
    so arguing about which of two words belongs is answering the wrong
    question. The failure it prevents is real and was measured: at a lower
    threshold, 3 of 7 proposals on recognised text sat on a **misread** word,
    including ``creative`` read as ``a active``, where the ``a`` the pass then
    reasoned about was never on the page.

    It is defence in depth, not a tuning knob. At the shipped threshold the
    pass makes no proposals on recognised text at all, so this changes nothing
    today; it matters if the threshold is ever lowered or a retrain moves the
    confidence calibration.
    """


class GrammarChecker:
    """Proposes a different member of a word's confusion set when context prefers it."""

    def __init__(self, lm, settings: GrammarSettings | None = None, confusion_index=None):
        self.lm = lm
        self.settings = settings or GrammarSettings()
        self.index = CONFUSION_INDEX if confusion_index is None else confusion_index

    def with_settings(self, **changes) -> "GrammarChecker":
        return GrammarChecker(self.lm, replace(self.settings, **changes), self.index)

    def alternatives_for(self, word: str) -> tuple[str, ...]:
        """The other members of this word's confusion set, or empty if it is not in one."""
        _, core, _ = split_affixes(word)
        return self.index.get(core.lower(), ())[: self.settings.max_alternatives]

    def suggest_words(
        self,
        words: Sequence[str],
        before: Sequence[str] = (),
        after: Sequence[str] = (),
        doubtful: Sequence[bool] = (),
    ) -> dict[int, Suggestion]:
        """Grammar proposals by word index for one line.

        ``before`` and ``after`` are the neighbouring lines' words, so a word at
        a line edge is still judged in its sentence's context - which matters
        more here than for spelling, because agreement reaches across the break.

        ``doubtful`` marks words the recogniser is unsure of; with
        ``skip_doubtful`` they are left alone. Pass it whenever it is known -
        ``suggest_line`` and ``suggest_page`` take it from the recognised line.
        """
        suggestions: dict[int, Suggestion] = {}
        for index, word in enumerate(words):
            if self.settings.skip_doubtful and index < len(doubtful) and doubtful[index]:
                continue
            options = self.alternatives_for(word)
            if not options:
                continue
            prefix, core, suffix = split_affixes(word)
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
                reason=f"{core!r} and {best!r} are easily confused; {best!r} fits the sentence "
                       f"(+{best_score - baseline:.1f} nats)",
                source=GRAMMAR_SOURCE,
            )
        return suggestions

    def suggest_line(self, line: LineConfidence) -> dict[int, Suggestion]:
        """The same proposals for a recognised line, skipping words the OCR doubts."""
        return self.suggest_words(
            [word.word for word in line.words],
            doubtful=[word.doubtful for word in line.words],
        )

    def suggest_page(self, lines: Sequence[LineConfidence | None]) -> dict[int, dict[int, Suggestion]]:
        """Proposals for a whole page, by line index then word index.

        Each line is scored with its neighbours as context: a sentence does not
        stop at the edge of a line, and subject-verb agreement in particular is
        routinely split across one.
        """
        page: dict[int, dict[int, Suggestion]] = {}
        for position, line in enumerate(lines):
            if line is None:
                continue
            before = _words_of(lines[position - 1]) if position else ()
            after = _words_of(lines[position + 1]) if position + 1 < len(lines) else ()
            found = self.suggest_words(
                [word.word for word in line.words], before, after,
                doubtful=[word.doubtful for word in line.words],
            )
            if found:
                page[position] = found
        return page

    def suggest_text(self, text: str) -> dict[int, Suggestion]:
        """Proposals for a plain line of text, for evaluation and tests."""
        return self.suggest_words(text.split())

    def corrected_text(self, text: str) -> str:
        """The line with every proposal applied. For measurement only - the app never does this."""
        words = text.split()
        for index, suggestion in self.suggest_text(text).items():
            words[index] = suggestion.proposed
        return " ".join(words)


def _words_of(line: LineConfidence | None) -> tuple[str, ...]:
    return tuple(word.word for word in line.words) if line is not None else ()
