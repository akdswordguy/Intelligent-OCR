"""Word-level review model for the Word-style editor (spec B3).

Pure data and rules, no Tk, so it is unit tested on its own. Raw OCR is never
changed: each ``ReviewWord`` keeps its immutable ``raw`` reading and a
``final`` reading that only changes through an explicit decision (or a typed
edit the editor reports).

Issues are words that still need the user's attention:
- ``doubtful``: low B1 confidence (calibrated thresholds in ``src.config``),
  left unchanged and highlighted yellow;
- ``suggestion``: a proposed replacement (B2 auto-correct, not built yet). It is
  shown applied and highlighted green until accepted or rejected.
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
    final: str = ""
    status: str = NO_ISSUE
    history: list[str] = field(default_factory=list)  # decisions in order, for the audit trail

    def __post_init__(self) -> None:
        if not self.final:
            self.final = self.suggestion.proposed if self.suggestion else self.raw
        if self.status == NO_ISSUE and (self.doubtful or self.suggestion):
            self.status = PENDING

    @property
    def key(self) -> str:
        return f"w{self.line}_{self.index}"

    @property
    def is_issue(self) -> bool:
        return self.status == PENDING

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
        self.final = final
        self.status = status
        self.history.append(status)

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
        return self.final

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
            "decision": self.status,
            "history": list(self.history),
        }


def build_line_words(
    line_index: int,
    line: LineConfidence | None,
    user_dictionary: Iterable[str] = (),
    suggestions: dict[int, Suggestion] | None = None,
) -> list[ReviewWord]:
    """Review words for one recognized line. ``suggestions`` maps word index to a proposal (B2).

    Words in the user dictionary are never flagged as doubtful. Words whose
    character span could not be located in the line text are skipped, since the
    editor could not highlight them.
    """
    if line is None:
        return []
    protected = {word.lower() for word in user_dictionary}
    flags = low_confidence_flags(line)
    suggestions = suggestions or {}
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
            char_span=word.char_span,
        ))
    return words


def line_segments(text: str, words: Sequence[ReviewWord]) -> list[tuple[str, ReviewWord | None]]:
    """Split a raw line into (text, word) runs: words carry their ReviewWord, gaps carry None.

    Word runs hold the word's current ``final`` reading, so a suggestion is shown applied.
    """
    segments: list[tuple[str, ReviewWord | None]] = []
    cursor = 0
    for word in sorted(words, key=lambda item: item.char_span[0]):
        start, end = word.char_span
        if start < cursor:
            continue
        if start > cursor:
            segments.append((text[cursor:start], None))
        segments.append((word.final, word))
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
    """Accept every pending suggestion and keep every remaining doubtful word as read. Returns changed words."""
    changed = []
    for word in words:
        if word.is_issue:
            word.accept()
            changed.append(word)
    return changed


def reject_all(words: Iterable[ReviewWord]) -> list[ReviewWord]:
    """Reject every pending suggestion (restoring the raw reading). Doubtful words stay flagged."""
    changed = []
    for word in words:
        if word.is_issue and word.suggestion is not None:
            word.reject()
            changed.append(word)
    return changed


def issue_counts(words: Iterable[ReviewWord]) -> tuple[int, int]:
    """(pending suggestions, pending doubtful words without a suggestion)."""
    suggestions = doubtful = 0
    for word in words:
        if word.is_issue:
            if word.suggestion is not None:
                suggestions += 1
            else:
                doubtful += 1
    return suggestions, doubtful


def issue_summary(words: Iterable[ReviewWord]) -> str:
    suggestions, doubtful = issue_counts(words)
    return f"{suggestions} suggestion{'s' if suggestions != 1 else ''}, {doubtful} doubtful word{'s' if doubtful != 1 else ''}"


def describe(word: ReviewWord) -> str:
    """Short explanation shown in the menu header and the status bar."""
    parts = []
    if word.suggestion is not None:
        parts.append(f"was '{word.raw}', changed because {word.suggestion.reason}")
    if word.confidence is not None:
        parts.append(f"OCR confidence {word.confidence:.0%}")
    if word.doubtful:
        parts.append("low confidence")
    if word.status not in (PENDING, NO_ISSUE):
        parts.append(word.status)
    return "; ".join(parts) or "no issue"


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
