"""Build a word trigram LM (src/lm/ngram.py) from allowed text only.

Sources (rule 5 in CLAUDE.md: never LOB, never IAM validation/test text):
- ``iam-train``: data/processed/train.csv transcripts, one segment per form
  (lines joined in order, since IAM lines break mid-sentence).
- ``wikitext``: WikiText-103 *train* file (wiki.train.raw), one segment per
  paragraph; headings are skipped. Files named like valid/test are refused.

    .\\.venv\\Scripts\\python.exe scripts\\build_ngram_lm.py --source iam-train --output-dir outputs\\lm\\iam_train_3gram_20261027
    .\\.venv\\Scripts\\python.exe scripts\\build_ngram_lm.py --source wikitext --min-bigram-count 2 --output-dir outputs\\lm\\wikitext103_3gram_20261027
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import sys
import time
from collections.abc import Iterator
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.lm.ngram import build  # noqa: E402

IAM_TRAIN = PROJECT_ROOT / "data" / "processed" / "train.csv"
WIKITEXT_TRAIN = PROJECT_ROOT / "data" / "external" / "wikitext-103-raw" / "wiki.train.raw"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", nargs="+", choices=("iam-train", "wikitext"), required=True)
    parser.add_argument("--wikitext-path", type=Path, default=WIKITEXT_TRAIN)
    parser.add_argument("--min-word-count", type=int, default=2, help="Rarer words become <unk>.")
    parser.add_argument("--min-trigram-count", type=int, default=2, help="Stored trigrams and contexts need this count.")
    parser.add_argument("--min-bigram-count", type=int, default=1, help="Stored bigrams need this continuation count.")
    parser.add_argument("--buckets", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def iam_train_segments(path: Path = IAM_TRAIN) -> Iterator[str]:
    if path.resolve() != IAM_TRAIN.resolve():
        raise ValueError("Only the IAM train split may be used for the LM.")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = sorted(csv.DictReader(handle), key=lambda row: row["line_id"])
    forms: dict[str, list[str]] = {}
    for row in rows:
        forms.setdefault(row["form_id"], []).append(row["text"])
    for lines in forms.values():
        yield " ".join(lines)


def wikitext_segments(path: Path) -> Iterator[str]:
    name = path.name.lower()
    if "valid" in name or "test" in name or "train" not in name:
        raise ValueError(f"Only the WikiText train file may be used, not {path.name}.")
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped and not (stripped.startswith("=") and stripped.endswith("=")):
                yield stripped


def file_info(path: Path) -> dict[str, object]:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def main() -> None:
    args = parse_args()
    sources, generators = [], []
    if "iam-train" in args.source:
        sources.append({"name": "iam-train", **file_info(IAM_TRAIN)})
        generators.append(iam_train_segments())
    if "wikitext" in args.source:
        sources.append({"name": "wikitext-103-raw train", **file_info(args.wikitext_path)})
        generators.append(wikitext_segments(args.wikitext_path))

    def segments() -> Iterator[str]:
        for generator in generators:
            yield from generator

    started = time.monotonic()
    info = build(
        segments(), args.output_dir,
        min_word_count=args.min_word_count, min_trigram_count=args.min_trigram_count,
        min_bigram_count=args.min_bigram_count, buckets=args.buckets, progress=True,
        meta={"sources": sources, "built": dt.datetime.now().isoformat(timespec="seconds")},
    )
    print(f"Built {args.output_dir} in {(time.monotonic() - started) / 60:.1f} min: {info['tokens']} tokens, "
          f"vocab {info['vocab_size']}, stored {info['stored']}")


if __name__ == "__main__":
    main()
