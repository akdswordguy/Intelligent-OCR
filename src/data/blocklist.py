"""Words that must never be written into synthetic training data.

The synthetic generator invents lines, so nothing stops it from inventing the
benchmarks' own vocabulary - and the first version did exactly that, because
its word lists were written by reading the user's pages: "Aditya", "Kiran",
"microsporangium", "geitonogamy", "xenogamy", "aniridia", and the username
stem "swordsguy" out of `akdswordsguy`. Training on those words is training on
the benchmark.

The blocklist is therefore built from the benchmark texts themselves:

- every `data/user_samples/ground_truth/*.txt` (the user's own pages),
- the school_notebooks **val and test** transcripts,
- the IAM **validation and test** transcripts.

Words that also occur in **IAM train** are subtracted. They are already in the
training data by the fair route, so writing "water" or "the" into a synthetic
line leaks nothing, while blocking them would leave the generator unable to
write English at all (the benchmark texts contain most common words). What
survives the subtraction is the vocabulary that is specific to the
benchmarks - names, usernames and technical terms - which is exactly what the
generator must not reproduce.
"""

from __future__ import annotations

import csv
import html
import re
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Benchmark texts: nothing from these may appear in synthetic lines.
BENCHMARK_TEXT_GLOBS = ("data/user_samples/ground_truth/*.txt",)
BENCHMARK_CSVS = (
    "data/derived/school_notebooks_en/lines/val.csv",
    "data/derived/school_notebooks_en/lines/test.csv",
    "data/processed/validation.csv",
    "data/processed/test.csv",
)
# Training text: a word already here is not benchmark-specific.
ALLOWED_CSVS = ("data/processed/train.csv",)

TOKEN = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*", re.UNICODE)
# Shorter tokens are fragments ("a", "of"), never a name or a technical term.
MIN_BLOCKED_LENGTH = 3
# Three words are enough to carry a benchmark line's phrasing ("say my name",
# "conditions for xenogamy") while still letting ordinary English through.
PHRASE_LENGTH = 3


def tokenize(text: str) -> set[str]:
    """Lower-cased words of a transcript, with IAM's XML entities decoded."""
    return {match.group(0).lower() for match in TOKEN.finditer(html.unescape(text))}


def ordered_tokens(text: str) -> list[str]:
    """The words of one line, in order, lower-cased and without punctuation."""
    return [match.group(0).lower() for match in TOKEN.finditer(html.unescape(text))]


def phrases(text: str, length: int = PHRASE_LENGTH) -> set[tuple[str, ...]]:
    """Every ``length``-word sequence of one line."""
    words = ordered_tokens(text)
    return {tuple(words[index:index + length]) for index in range(len(words) - length + 1)}


def _csv_lines(path: Path) -> list[str]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return [str(row.get("text") or "") for row in csv.DictReader(handle)]


def _text_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines() if path.is_file() else []


@lru_cache(maxsize=4)
def benchmark_lines(project_root: Path = PROJECT_ROOT) -> tuple[str, ...]:
    """Every transcript line of every benchmark this project reports on."""
    lines: list[str] = []
    for pattern in BENCHMARK_TEXT_GLOBS:
        for path in sorted(project_root.glob(pattern)):
            lines.extend(_text_lines(path))
    for relative in BENCHMARK_CSVS:
        lines.extend(_csv_lines(project_root / relative))
    return tuple(lines)


@lru_cache(maxsize=4)
def training_lines(project_root: Path = PROJECT_ROOT) -> tuple[str, ...]:
    """Transcript lines of the training split, which leak nothing."""
    lines: list[str] = []
    for relative in ALLOWED_CSVS:
        lines.extend(_csv_lines(project_root / relative))
    return tuple(lines)


def benchmark_words(project_root: Path = PROJECT_ROOT) -> set[str]:
    """Every word of every benchmark transcript this project reports on."""
    return {word for line in benchmark_lines(project_root) for word in tokenize(line)}


def training_words(project_root: Path = PROJECT_ROOT) -> set[str]:
    """Words already available through the training split, which leak nothing."""
    return {word for line in training_lines(project_root) for word in tokenize(line)}


@lru_cache(maxsize=4)
def blocked_words(project_root: Path = PROJECT_ROOT) -> frozenset[str]:
    """Benchmark-specific vocabulary: in a benchmark transcript, not in IAM train."""
    blocked = benchmark_words(project_root) - training_words(project_root)
    return frozenset(word for word in blocked if len(word) >= MIN_BLOCKED_LENGTH)


@lru_cache(maxsize=4)
def blocked_phrases(project_root: Path = PROJECT_ROOT) -> frozenset[tuple[str, ...]]:
    """Benchmark-specific three-word sequences: in a benchmark line, not in IAM train."""
    benchmark = {phrase for line in benchmark_lines(project_root) for phrase in phrases(line)}
    allowed = {phrase for line in training_lines(project_root) for phrase in phrases(line)}
    return frozenset(benchmark - allowed)


def contains_blocked_phrase(
    text: str,
    blocked: frozenset[tuple[str, ...]] | None = None,
) -> set[tuple[str, ...]]:
    """Which benchmark three-word sequences a line of text repeats."""
    blocked = blocked_phrases() if blocked is None else blocked
    return phrases(text) & blocked


def is_blocked(word: str, blocked: frozenset[str] | None = None) -> bool:
    """True when a word (or any word inside it) is benchmark vocabulary."""
    blocked = blocked_words() if blocked is None else blocked
    return any(part in blocked for part in tokenize(word))


def contains_blocked(text: str, blocked: frozenset[str] | None = None) -> set[str]:
    """Which blocked words a line of text contains."""
    blocked = blocked_words() if blocked is None else blocked
    return tokenize(text) & blocked


def blocked_substrings(handle: str, blocked: frozenset[str] | None = None) -> set[str]:
    """Blocked words hiding inside a username, in either direction.

    ``akdswordsguy`` is one token in the transcript, so the stem ``swordsguy``
    only shows up as a substring; and a handle built from a blocked word, such
    as ``xenogamy21``, has to go the same way.
    """
    blocked = blocked_words() if blocked is None else blocked
    lowered = handle.lower()
    return {
        word for word in blocked
        if len(word) >= MIN_BLOCKED_LENGTH + 1 and (word in lowered or (len(lowered) >= 4 and lowered in word))
    }
