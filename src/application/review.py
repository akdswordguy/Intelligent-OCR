"""Word-level review model for the Word-style editor (spec B3).

Pure data and rules, no Tk, so it is unit tested on its own. Raw OCR is never
changed: each ``ReviewWord`` keeps its immutable ``raw`` reading and a
``final`` reading that only changes through an explicit decision (or a typed
edit the editor reports).

Issues are words that still need the user's attention:
- ``doubtful``: low B1 confidence (calibrated thresholds in ``src.config``),
  left unchanged and highlighted yellow;
- ``suggestion``: a proposed replacement where the recogniser was unsure (B2
  auto-correct). It is shown applied and highlighted green until accepted or
  rejected;
- ``spelling``: a suspected *writer* misspelling, from the pass in
  ``src.application.spellcheck``. It is a tracked change, not an edit: the
  word keeps its exact reading and the proposal only shows in the clean copy,
  in its own colour, until the user accepts or rejects it.

Hence two readings per word, and two texts per page:

- the **exact transcript** (``ReviewWord.exact``) is what is on the paper, the
  writer's own spelling included, plus the user's own decisions;
- the **clean copy** (``ReviewWord.clean``) is that text with the spelling
  corrections the user has not rejected.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from src.inference.word_confidence import LineConfidence, low_confidence_flags

# Decision states, stored in the review JSON.
PENDING = "pending"  # needs a decision
NO_ISSUE = "none"  # never flagged
KEPT = "kept"  # user confirmed the OCR reading ("Keep original")
ACCEPTED = "accepted"  # suggestion accepted
REJECTED = "rejected"  # suggestion rejected, raw reading restored
REPLACED = "replaced"  # user picked one of the alternatives
EDITED = "edited"  # user typed a different reading
IGNORED = "ignored"  # user dismissed the flag without checking

RESOLVED = {KEPT, ACCEPTED, REJECTED, REPLACED, EDITED, IGNORED}

# The two renderings of a page. EXACT never contains an automatic correction.
EXACT = "exact"
CLEAN = "clean"
VIEWS = (EXACT, CLEAN)


@dataclass(frozen=True)
class Suggestion:
    proposed: str
    reason: str
    source: str  # e.g. "beam", "dictionary", "language_model"


@dataclass
class ReviewWord:
    line: int  # index of the line region on the page
    index: int  # word index within the line
    raw: str
    confidence: float | None
    alternatives: tuple[str, ...] = ()
    doubtful: bool = False
    suggestion: Suggestion | None = None
    char_span: tuple[int, int] = (0, 0)  # [start, end) in the raw line text
    spelling: Suggestion | None = None  # suspected writer misspelling (tracked change)
    spelling_status: str = NO_ISSUE
    grammar: Suggestion | None = None  # suspected confused word (tracked change, third colour)
    grammar_status: str = NO_ISSUE
    final: str = ""
    status: str = NO_ISSUE
    history: list[str] = field(default_factory=list)  # decisions in order, for the audit trail

    def __post_init__(self) -> None:
        if not self.final:
            self.final = self.suggestion.proposed if self.suggestion else self.raw
        if self.status == NO_ISSUE and (self.doubtful or self.suggestion):
            self.status = PENDING
        if self.spelling is not None and self.spelling_status == NO_ISSUE:
            self.spelling_status = PENDING
        if self.grammar is not None and self.grammar_status == NO_ISSUE:
            self.grammar_status = PENDING

    @property
    def key(self) -> str:
        return f"w{self.line}_{self.index}"

    @property
    def is_issue(self) -> bool:
        return self.status == PENDING or self.spelling_pending or self.grammar_pending

    @property
    def spelling_pending(self) -> bool:
        return self.spelling is not None and self.spelling_status == PENDING

    @property
    def grammar_pending(self) -> bool:
        return self.grammar is not None and self.grammar_status == PENDING

    @property
    def exact(self) -> str:
        """What the writer wrote, as decided: a spelling fix never changes it."""
        return self.final

    @property
    def clean(self) -> str:
        """The clean-copy reading: the spelling or grammar fix unless the user rejected it.

        The two cannot both fire on one word - the spelling pass only acts on
        words no lexicon holds, the grammar pass only on a fixed list of very
        common ones - but spelling wins if they ever do, because it is about
        what the word *is* rather than which word belongs.
        """
        if self.spelling is not None and self.spelling_status in (PENDING, ACCEPTED):
            return self.spelling.proposed
        if self.grammar is not None and self.grammar_status in (PENDING, ACCEPTED):
            return self.grammar.proposed
        return self.final

    def reading(self, view: str = EXACT) -> str:
        if view not in VIEWS:
            raise ValueError(f"Unknown view: {view!r}")
        return self.clean if view == CLEAN else self.exact

    @property
    def choices(self) -> list[str]:
        """Readings offered in the click menu: suggestion first, then beam alternatives, raw last if changed."""
        options: list[str] = []
        candidates = ([self.suggestion.proposed] if self.suggestion else []) + list(self.alternatives)
        if self.final != self.raw:
            candidates.append(self.raw)
        for candidate in candidates:
            if candidate and candidate != self.final and candidate not in options:
                options.append(candidate)
        return options

    def _set(self, final: str, status: str) -> None:
        changed = final != self.final
        self.final = final
        self.status = status
        self.history.append(status)
        # A spelling proposal was made for the old reading; once the reading
        # changes it no longer applies, so it is dropped rather than carried over.
        if changed and self.spelling_pending:
            self.spelling_status = REJECTED
            self.history.append("spelling_dropped")
        if changed and self.grammar_pending:
            self.grammar_status = REJECTED
            self.history.append("grammar_dropped")

    # Each decision returns the new final reading so the editor can update its text.
    def keep_original(self) -> str:
        self._set(self.raw, REJECTED if self.suggestion and self.status == PENDING else KEPT)
        return self.final

    def accept(self) -> str:
        if self.suggestion is None:
            return self.keep_original()
        self._set(self.suggestion.proposed, ACCEPTED)
        return self.final

    def reject(self) -> str:
        self._set(self.raw, REJECTED)
        return self.final

    def choose(self, reading: str) -> str:
        if self.suggestion is not None and reading == self.suggestion.proposed:
            return self.accept()
        if reading == self.raw:
            return self.keep_original()
        self._set(reading, REPLACED)
        return self.final

    def edit(self, reading: str) -> str:
        """A typed change; no-op when the reading is unchanged."""
        if reading != self.final:
            self._set(reading, EDITED)
        return self.final

    def ignore(self) -> str:
        self._set(self.final, IGNORED)
        if self.spelling_pending:
            self.reject_spelling()
        if self.grammar_pending:
            self.reject_grammar()
        return self.final

    # Spelling decisions are separate: they change the clean copy, never the
    # exact transcript, and never the word's OCR status.
    def accept_spelling(self) -> str:
        if self.spelling is None:
            return self.clean
        self.spelling_status = ACCEPTED
        self.history.append("spelling_accepted")
        return self.clean

    def reject_spelling(self) -> str:
        if self.spelling is None:
            return self.clean
        self.spelling_status = REJECTED
        self.history.append("spelling_rejected")
        return self.clean

    # Grammar decisions behave exactly like spelling ones: the clean copy
    # changes, the exact transcript never does, and the OCR status is untouched.
    def accept_grammar(self) -> str:
        if self.grammar is None:
            return self.clean
        self.grammar_status = ACCEPTED
        self.history.append("grammar_accepted")
        return self.clean

    def reject_grammar(self) -> str:
        if self.grammar is None:
            return self.clean
        self.grammar_status = REJECTED
        self.history.append("grammar_rejected")
        return self.clean

    def to_record(self) -> dict[str, object]:
        return {
            "line": self.line,
            "word": self.index,
            "raw": self.raw,
            "final": self.final,
            "confidence": self.confidence,
            "doubtful": self.doubtful,
            "alternatives": list(self.alternatives),
            "suggestion": None if self.suggestion is None else {
                "proposed": self.suggestion.proposed, "reason": self.suggestion.reason, "source": self.suggestion.source,
            },
            "grammar": None if self.grammar is None else {
                "proposed": self.grammar.proposed, "reason": self.grammar.reason,
                "source": self.grammar.source, "decision": self.grammar_status,
            },
            "spelling": None if self.spelling is None else {
                "proposed": self.spelling.proposed, "reason": self.spelling.reason, "source": self.spelling.source,
                "decision": self.spelling_status,
            },
            "exact": self.exact,
            "clean": self.clean,
            "decision": self.status,
            "history": list(self.history),
        }


def build_line_words(
    line_index: int,
    line: LineConfidence | None,
    user_dictionary: Iterable[str] = (),
    suggestions: dict[int, Suggestion] | None = None,
    spellings: dict[int, Suggestion] | None = None,
    grammars: dict[int, Suggestion] | None = None,
) -> list[ReviewWord]:
    """Review words for one recognized line.

    ``suggestions`` maps a word index to a B2 proposal (OCR uncertainty),
    ``spellings`` to a writer-spelling proposal and ``grammars`` to a
    confusion-set proposal (both tracked changes).

    Words in the user dictionary are never flagged as doubtful. Words whose
    character span could not be located in the line text are skipped, since the
    editor could not highlight them.
    """
    if line is None:
        return []
    protected = {word.lower() for word in user_dictionary}
    flags = low_confidence_flags(line)
    suggestions = suggestions or {}
    spellings = spellings or {}
    grammars = grammars or {}
    words: list[ReviewWord] = []
    for index, (word, flagged) in enumerate(zip(line.words, flags)):
        start, end = word.char_span
        if end <= start:
            continue
        words.append(ReviewWord(
            line=line_index,
            index=index,
            raw=word.word,
            confidence=word.confidence,
            alternatives=word.alternatives,
            doubtful=flagged and word.word.lower().strip(".,;:!?\"'()") not in protected and word.word.lower() not in protected,
            suggestion=suggestions.get(index),
            # A word B2 already rewrites is not also questioned for spelling:
            # the proposal was made for a reading that is no longer shown.
            spelling=None if index in suggestions else spellings.get(index),
            # Same reasoning for grammar, one step further: a word B2 rewrites
            # or the speller respells is not also questioned for being the
            # wrong word, since the reading the proposal was made for is gone.
            grammar=None if (index in suggestions or index in spellings) else grammars.get(index),
            char_span=word.char_span,
        ))
    return words


def line_segments(text: str, words: Sequence[ReviewWord], view: str = EXACT) -> list[tuple[str, ReviewWord | None]]:
    """Split a raw line into (text, word) runs: words carry their ReviewWord, gaps carry None.

    Word runs hold the word's reading in ``view``: the exact transcript by
    default, or the clean copy with the spelling corrections applied.
    """
    segments: list[tuple[str, ReviewWord | None]] = []
    cursor = 0
    for word in sorted(words, key=lambda item: item.char_span[0]):
        start, end = word.char_span
        if start < cursor:
            continue
        if start > cursor:
            segments.append((text[cursor:start], None))
        segments.append((word.reading(view), word))
        cursor = end
    if cursor < len(text):
        segments.append((text[cursor:], None))
    return segments


def issue_order(words: Sequence[ReviewWord]) -> list[ReviewWord]:
    """Pending issues in reading order."""
    return sorted((word for word in words if word.is_issue), key=lambda item: (item.line, item.char_span[0]))


def next_issue(words: Sequence[ReviewWord], current: ReviewWord | None, step: int = 1) -> ReviewWord | None:
    """The next (step=1) or previous (step=-1) pending issue after ``current``, wrapping around."""
    issues = issue_order(words)
    if not issues:
        return None
    if current is None:
        return issues[0] if step > 0 else issues[-1]
    position = (current.line, current.char_span[0])
    if step > 0:
        return next((word for word in issues if (word.line, word.char_span[0]) > position), issues[0])
    return next((word for word in reversed(issues) if (word.line, word.char_span[0]) < position), issues[-1])


def accept_all(words: Iterable[ReviewWord]) -> list[ReviewWord]:
    """Accept every pending suggestion and spelling fix, and keep every remaining doubtful word as read."""
    changed = []
    for word in words:
        if not word.is_issue:
            continue
        if word.spelling_pending:
            word.accept_spelling()
        if word.status == PENDING:
            word.accept()
        changed.append(word)
    return changed


def reject_all(words: Iterable[ReviewWord]) -> list[ReviewWord]:
    """Reject every pending suggestion and spelling fix (restoring the raw reading). Doubtful words stay flagged."""
    changed = []
    for word in words:
        if not word.is_issue:
            continue
        touched = False
        if word.spelling_pending:
            word.reject_spelling()
            touched = True
        if word.status == PENDING and word.suggestion is not None:
            word.reject()
            touched = True
        if touched:
            changed.append(word)
    return changed


def issue_counts(words: Iterable[ReviewWord]) -> tuple[int, int, int, int]:
    """(pending suggestions, pending doubtful words without one, spelling fixes, grammar fixes).

    Four counts, one per thing the reader can be asked about, in the order the
    editor colours them.
    """
    suggestions = doubtful = spelling = grammar = 0
    for word in words:
        if word.spelling_pending:
            spelling += 1
        if word.grammar_pending:
            grammar += 1
        if word.status == PENDING:
            if word.suggestion is not None:
                suggestions += 1
            else:
                doubtful += 1
    return suggestions, doubtful, spelling, grammar


def issue_summary(words: Iterable[ReviewWord]) -> str:
    suggestions, doubtful, spelling, grammar = issue_counts(words)
    summary = (f"{suggestions} suggestion{'s' if suggestions != 1 else ''}, "
               f"{doubtful} doubtful word{'s' if doubtful != 1 else ''}")
    # The spelling and grammar passes are silent when they have nothing to say.
    if spelling:
        summary += f", {spelling} spelling fix{'es' if spelling != 1 else ''}"
    if grammar:
        summary += f", {grammar} word choice{'s' if grammar != 1 else ''}"
    return summary


# Plain words for a confidence score, because a percentage is a developer's
# unit: the reader cannot act on "24%", only on "this one is hard to read".
# The boundaries are the shipped B1 thresholds rounded outward, so the wording
# agrees with the highlighting rather than cutting across it.
CONFIDENCE_WORDS: tuple[tuple[float, str], ...] = (
    (0.30, "hard to read"),
    (0.60, "not very clear"),
    (2.00, "clear"),
)


def confidence_phrase(confidence: float | None) -> str:
    """How sure the recogniser was, in words a reader can act on."""
    if confidence is None:
        return ""
    return next(phrase for limit, phrase in CONFIDENCE_WORDS if confidence < limit)


def describe(word: ReviewWord, *, dev: bool = False) -> str:
    """The menu header: what the page says, and what is being offered instead.

    Both words are named, in that order, because the header sits next to the
    highlighted word and an unlabelled pair reads backwards - "was 'X',
    changed because ..." left the reader unsure which of the two they were
    looking at. ``dev`` adds the raw confidence figure; without it the score
    is only ever given in words (``confidence_phrase``).
    """
    proposal = word.suggestion or word.spelling or word.grammar
    # What the recogniser read, not what the draft currently shows: a pending
    # B2 suggestion pre-fills the word with its own proposal, so reading(EXACT)
    # would name the proposal twice and the two halves would collapse.
    shown = word.raw
    if proposal is not None and proposal.proposed != shown:
        headline = f'Read as "{shown}" - suggesting "{proposal.proposed}"'
    else:
        headline = f'Read as "{shown}"'

    notes: list[str] = []
    phrase = confidence_phrase(word.confidence)
    if phrase and (word.doubtful or word.status == PENDING):
        notes.append(phrase)
    if word.spelling is not None or word.grammar is not None:
        notes.append("clean copy only")
    if word.status not in (PENDING, NO_ISSUE):
        notes.append(word.status)
    if dev and word.confidence is not None:
        notes.append(f"confidence {word.confidence:.0%}")
    return f"{headline} ({', '.join(notes)})" if notes else headline


def explain(word: ReviewWord) -> str:
    """Why a proposal was made, in the pass's own words. Empty when there is none."""
    proposal = word.suggestion or word.spelling or word.grammar
    return proposal.reason if proposal is not None else ""


STYLE_TAGS = ("doubtful", "suggested", "spelling", "grammar", "edited")


def style_for(word: ReviewWord) -> str | None:
    """The one highlight a word gets, in order of precedence.

    OCR uncertainty outranks everything: if we are not sure what the word
    *says*, how it is spelled or whether it is the right word comes second.
    Spelling outranks grammar for the same reason one step down - a word that
    is not a word is a bigger problem than a word in the wrong place. In
    practice the two never collide, because the spelling pass only acts on
    words no lexicon holds and the grammar pass only on a fixed list of very
    common ones.
    """
    if word.status == PENDING:
        return "suggested" if word.suggestion is not None else "doubtful"
    if word.spelling is not None and word.spelling_status in (PENDING, ACCEPTED):
        return "spelling"
    if word.grammar is not None and word.grammar_status in (PENDING, ACCEPTED):
        return "grammar"
    if word.status in (EDITED, REPLACED):
        return "edited"
    return None


def rendered_text(lines: Sequence[tuple[str, bool]], words: Sequence[ReviewWord], view: str = EXACT) -> str:
    """One page's text in ``view``: raw line texts with every review word's reading substituted.

    ``lines`` is (raw text, paragraph_before) per line region, in page order,
    as the editor is given it; a paragraph break adds a blank line.
    """
    by_line: dict[int, list[ReviewWord]] = {}
    for word in words:
        by_line.setdefault(word.line, []).append(word)
    rendered: list[str] = []
    for index, (raw, paragraph_before) in enumerate(lines):
        if paragraph_before and index:
            rendered.append("")
        rendered.append("".join(segment for segment, _ in line_segments(raw, by_line.get(index, []), view)))
    return "\n".join(rendered)


def spelling_changes(words: Iterable[ReviewWord]) -> list[dict[str, object]]:
    """Every tracked spelling change on a page, for the export record."""
    return [
        {
            "line": word.line, "word": word.index, "exact": word.exact,
            "clean": word.spelling.proposed, "reason": word.spelling.reason,
            "decision": word.spelling_status, "applied": word.clean != word.exact,
        }
        for word in words if word.spelling is not None
    ]


def grammar_changes(words: Iterable[ReviewWord]) -> list[dict[str, object]]:
    """Every tracked grammar change on a page, for the export record."""
    return [
        {
            "line": word.line, "word": word.index, "exact": word.exact,
            "clean": word.grammar.proposed, "reason": word.grammar.reason,
            "decision": word.grammar_status, "applied": word.clean != word.exact,
        }
        for word in words if word.grammar is not None
    ]


def load_user_dictionary(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def add_to_user_dictionary(path: Path, word: str) -> None:
    word = word.strip()
    if not word or word in load_user_dictionary(path):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(word + "\n")
