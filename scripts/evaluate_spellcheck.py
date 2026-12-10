"""Measure the writer-spelling pass (src/application/spellcheck.py).

**CER and WER cannot judge this pass.** The benchmark transcripts record what
the writers actually wrote, their own mistakes included, so every spelling
error the pass fixes moves the text *away* from the reference and raises WER.
A pass that scores perfectly on WER is a pass that fixes nothing.

So each proposal is judged on its own, as a decision:

- ``fixed``   - the writer really did misspell the word, and the proposal is
                the word they meant: the clean copy is better;
- ``wrong``   - the word was correctly spelled (a name, a technical term, a
                rare but real word) and the pass changed it: the failure that
                matters;
- ``neutral`` - a misspelling turned into a different wrong word, or a change
                with no clear verdict;
- ``ocr_*``   - the OCR had already misread the word, so this proposal says
                nothing about writer spelling. ``ocr_fix`` means it happened
                to repair the misreading, ``ocr_other`` that it did not.

Which of those a proposal is cannot be decided from the reference alone: when
the OCR read the word correctly, only a reader can say whether the writer
misspelled it. The script therefore works in two steps.

1. ``--propose`` writes ``proposals.csv``: one row per proposal, with the line
   it came from, the aligned reference word, and a ``verdict`` column that is
   pre-filled only where the reference settles it (an OCR misreading). Rows
   marked ``check`` are the hand-checked sample.
2. ``--score`` reads that file back once the verdicts are filled in and writes
   ``summary.json``: the counts above, the precision
   ``fixed / (fixed + wrong)``, and - as context, never as the target - what
   the corrections did to CER and WER.

``--source reference`` runs the pass over the reference transcripts instead of
the OCR output. That removes OCR noise entirely, so every proposal is about
the writer's spelling and nothing else; it is the cleaner measurement of the
pass itself, and the OCR run is what the user will actually see.

    .venv/Scripts/python.exe scripts/evaluate_spellcheck.py --propose \
        --cache-dir outputs/evaluation/autocorrect_school_val_v4_20261127 \
        --output-dir outputs/evaluation/spellcheck_school_val_20261210
    .venv/Scripts/python.exe scripts/evaluate_spellcheck.py --score \
        --output-dir outputs/evaluation/spellcheck_school_val_20261210
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_autocorrect import CACHE_NAME, read_cache  # noqa: E402
from src.application.spellcheck import SpellChecker, SpellSettings  # noqa: E402
from src.config import SPELLCHECK_LM  # noqa: E402
from src.lm.rescore import load_lms  # noqa: E402
from src.metrics import compute_cer_wer  # noqa: E402

PROPOSALS_NAME = "proposals.csv"
FIELDS = ("line_id", "word_index", "written", "proposal", "reference_word", "ocr_read_it_right",
          "verdict", "verdict_source", "line", "reason")
VERDICTS = ("fixed", "wrong", "neutral", "ocr_fix", "ocr_other", "check")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, required=True, help="Run directory; holds proposals.csv and summary.json.")
    parser.add_argument("--propose", action="store_true", help="Step 1: write proposals.csv for hand-checking.")
    parser.add_argument("--score", action="store_true", help="Step 2: read the filled-in verdicts and write summary.json.")
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="A run directory from scripts/evaluate_autocorrect.py --cache (needs no GPU here).")
    parser.add_argument("--dataset-csv", type=Path, default=None,
                        help="With --source reference: a line CSV with a 'text' column, instead of a cache.")
    parser.add_argument("--source", choices=("ocr", "reference"), default="ocr",
                        help="Run the pass over the recognised text, or over the reference transcripts themselves.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--lm", type=Path, nargs="+", default=[SPELLCHECK_LM])
    parser.add_argument("--lm-mix", type=float, default=1.0)
    parser.add_argument("--user-dictionary", type=Path, default=None)
    parser.add_argument("--min-gain", type=float, default=SpellSettings.min_gain)
    parser.add_argument("--max-edit-distance", type=int, default=SpellSettings.max_edit_distance)
    parser.add_argument("--min-length", type=int, default=SpellSettings.min_length)
    parser.add_argument("--lexicon-size", type=int, default=SpellSettings.lexicon_size)
    parser.add_argument("--allow-known-words", action="store_true",
                        help="Ablation: question rare words the LM has seen too (SpellSettings.require_unseen off).")
    parser.add_argument("--no-name-protection", action="store_true",
                        help="Ablation: question acronyms and mid-line capitals too, to show what protection is worth.")
    return parser.parse_args(argv)


def load_lines(args: argparse.Namespace) -> list[tuple[str, str, str]]:
    """(line_id, reference, text to spell-check) per line."""
    if args.dataset_csv is not None:
        with args.dataset_csv.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        records = [(row.get("line_id", str(index)), row["text"], row["text"]) for index, row in enumerate(rows)]
    else:
        if args.cache_dir is None:
            raise SystemExit("Give --cache-dir (a run of evaluate_autocorrect.py --cache) or --dataset-csv.")
        cached = read_cache(args.cache_dir / CACHE_NAME)
        records = [(line_id, reference, reference if args.source == "reference" else line.text)
                   for line_id, reference, line in cached]
    return records[: args.limit] if args.limit else records


def aligned_reference(written: list[str], reference: list[str]) -> list[str]:
    """For each written word, the reference word it lines up with ('' if it has none)."""
    matcher = difflib.SequenceMatcher(
        a=[word.lower() for word in written], b=[word.lower() for word in reference], autojunk=False)
    aligned = [""] * len(written)
    for operation, a_start, a_end, b_start, b_end in matcher.get_opcodes():
        if operation == "delete":
            continue
        for offset in range(a_end - a_start):
            if b_start + offset < b_end:
                aligned[a_start + offset] = reference[b_start + offset]
    return aligned


def propose(args: argparse.Namespace, checker: SpellChecker) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for line_id, reference, text in load_lines(args):
        words = text.split()
        suggestions = checker.suggest_words(words)
        if not suggestions:
            continue
        aligned = aligned_reference(words, reference.split())
        for index, suggestion in sorted(suggestions.items()):
            written, reference_word = words[index], aligned[index]
            read_right = reference_word.lower() == written.lower()
            if args.source == "reference":
                # There is no OCR in the loop: the written word *is* the reference.
                verdict, source = "check", "hand"
            elif not reference_word:
                verdict, source = "check", "hand"
            elif read_right:
                # The model read the writer's word correctly, so only a reader
                # can say whether the writer spelled it right.
                verdict, source = "check", "hand"
            else:
                verdict = "ocr_fix" if suggestion.proposed.lower() == reference_word.lower() else "ocr_other"
                source = "reference"
            rows.append({
                "line_id": line_id, "word_index": index, "written": written,
                "proposal": suggestion.proposed, "reference_word": reference_word,
                "ocr_read_it_right": "yes" if read_right else "no",
                "verdict": verdict, "verdict_source": source,
                "line": text, "reason": suggestion.reason,
            })
    return rows


def score(rows: list[dict[str, str]], lines: list[tuple[str, str, str]], checker: SpellChecker) -> dict[str, object]:
    unknown = sorted({row["verdict"] for row in rows} - set(VERDICTS))
    if unknown:
        raise SystemExit(f"Unknown verdict(s) in {PROPOSALS_NAME}: {unknown}. Use one of {VERDICTS}.")
    counts = {verdict: sum(1 for row in rows if row["verdict"] == verdict) for verdict in VERDICTS}
    decided = counts["fixed"] + counts["wrong"]
    references = [reference for _, reference, _ in lines]
    before = [text for _, _, text in lines]
    after = [checker.corrected_text(text) for text in before]
    raw_cer, raw_wer = compute_cer_wer(references, before)
    new_cer, new_wer = compute_cer_wer(references, after)
    return {
        "proposals": len(rows),
        "lines": len(lines),
        "counts": counts,
        "hand_checked": len(rows) - counts["check"] - counts["ocr_fix"] - counts["ocr_other"],
        "precision_on_writer_spelling": (counts["fixed"] / decided) if decided else None,
        "still_unchecked": counts["check"],
        "against_the_reference": {
            "note": "Context only. The references keep the writers' own mistakes, so a correct fix raises these.",
            "cer_before": raw_cer, "cer_after": new_cer,
            "wer_before": raw_wer, "wer_after": new_wer,
        },
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.propose == args.score:
        raise SystemExit("Choose exactly one of --propose and --score.")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    user_dictionary = ()
    if args.user_dictionary is not None and args.user_dictionary.is_file():
        user_dictionary = [w.strip() for w in args.user_dictionary.read_text(encoding="utf-8").splitlines() if w.strip()]
    protection = {"protect_capitalised": not args.no_name_protection,
                  "protect_all_caps": not args.no_name_protection}
    settings = SpellSettings(min_gain=args.min_gain, max_edit_distance=args.max_edit_distance,
                             min_length=args.min_length, lexicon_size=args.lexicon_size,
                             require_unseen=not args.allow_known_words, **protection)
    checker = SpellChecker(load_lms(args.lm, args.lm_mix), settings, user_dictionary)

    path = args.output_dir / PROPOSALS_NAME
    if args.propose:
        rows = propose(args, checker)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        to_check = sum(1 for row in rows if row["verdict"] == "check")
        print(f"{len(rows)} proposals, {to_check} need a hand-checked verdict "
              f"(the rest the reference settles). Fill the 'verdict' column of {path} "
              f"with one of {VERDICTS[:3]}, then run --score.")
        return

    if not path.is_file():
        raise SystemExit(f"No {PROPOSALS_NAME} in {args.output_dir}. Run --propose first.")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    summary = score(rows, load_lines(args), checker)
    summary["settings"] = {"min_gain": args.min_gain, "max_edit_distance": args.max_edit_distance,
                           "min_length": args.min_length, "lexicon_size": args.lexicon_size,
                           "name_protection": not args.no_name_protection,
                           "require_unseen": not args.allow_known_words,
                           "lms": [str(p) for p in args.lm], "source": args.source,
                           "user_dictionary_words": len(user_dictionary)}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                                  encoding="utf-8")
    counts = summary["counts"]
    precision = summary["precision_on_writer_spelling"]
    print(f"{summary['proposals']} proposals on {summary['lines']} lines | "
          f"{counts['fixed']} real spelling errors fixed, {counts['wrong']} correct words wrongly changed, "
          f"{counts['neutral']} neutral | {counts['ocr_fix']} also repaired an OCR misreading, "
          f"{counts['ocr_other']} did not | {counts['check']} still unchecked")
    if precision is not None:
        print(f"precision on writer spelling: {precision:.0%}")
    print(f"Wrote {args.output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
