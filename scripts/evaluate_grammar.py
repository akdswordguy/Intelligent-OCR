"""Measure the grammar pass (src/application/grammar.py) proposal by proposal.

**CER and WER cannot judge this pass**, for the same reason they cannot judge
the spelling pass: a correction moves the text away from what the writer
actually wrote. So every proposal is judged on its own, against a hand-written
reference that records what the writer *meant*:

- ``fixed``   - the written word is wrong and the proposal is the right one;
- ``wrong``   - the written word was already correct and the pass changed it.
                This is the damage the threshold exists to prevent;
- ``misleading`` - the written word is wrong, but the proposal is a *different*
                wrong member of the group. Counted apart from ``wrong``
                because the text was broken either way, but it is still not a
                fix and still costs the reader attention;
- ``missed``  - the written word is wrong and nothing was proposed.

``precision`` is fixed / (fixed + wrong + misleading): of everything the pass
said, how much was right. ``recall`` is fixed / errors in the set.

    .venv/Scripts/python.exe scripts/evaluate_grammar.py --output-dir outputs/evaluation/grammar_v1_<date>
    .venv/Scripts/python.exe scripts/evaluate_grammar.py --output-dir ... --sweep

The threshold is tuned for **precision**, the way SPELLCHECK_MIN_GAIN was: a
confident-looking wrong suggestion is worse than a missed one, because it
reads as though it belonged and the reader has no reason to doubt it.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.application.grammar import GrammarChecker, GrammarSettings  # noqa: E402
from src.config import GRAMMAR_LM, GRAMMAR_MIN_GAIN  # noqa: E402
from src.lm.ngram import NGramLM  # noqa: E402

DEFAULT_SET = PROJECT_ROOT / "benchmarks" / "grammar_confusion_v1.csv"
SWEEP_GAINS = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_SET)
    parser.add_argument("--lm", type=Path, default=GRAMMAR_LM)
    parser.add_argument("--min-gain", type=float, default=GRAMMAR_MIN_GAIN)
    parser.add_argument("--sweep", action="store_true", help="Score every threshold in SWEEP_GAINS.")
    parser.add_argument(
        "--no-skip-doubtful", action="store_true",
        help="Judge words the recogniser doubts too. Only for measuring what the gate is worth.",
    )
    parser.add_argument(
        "--control-csv", type=Path, default=None,
        help="A transcript CSV of ordinary correct English (e.g. data/processed/validation.csv). "
             "Every proposal on it is a candidate false alarm. This is the larger and more "
             "trustworthy half of the measurement: the hand-built set has only a few control "
             "lines, so it cannot show a false-alarm rate.",
    )
    parser.add_argument(
        "--ocr-cache", type=Path, default=None,
        help="A line_confidence.jsonl from evaluate_autocorrect.py --cache. Counts proposals on "
             "real OCR *output* rather than on transcripts, which is where a misread word can "
             "land inside a confusion group and draw a grammar highlight onto an OCR error.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def ocr_rate(path: Path, checker: GrammarChecker) -> dict:
    """Proposals on recognised text, split by whether the OCR read the word correctly.

    The transcript control cannot see this case: there, every word is what the
    writer wrote. Here a word like ``user`` misread as ``was`` is suddenly a
    member of a confusion set, and a grammar proposal on top of an OCR error is
    worse than either alone - it argues confidently about the wrong word.
    """
    from scripts.tune_word_confidence import label_words

    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    words_total = 0
    found: list[dict] = []
    for record in records:
        words = [w["word"] for w in record["words"]]
        words_total += len(words)
        # Pass the doubt flags, so this measures what the app would actually do
        # (GrammarSettings.skip_doubtful). With the gate off they are ignored.
        suggestions = checker.suggest_words(
            words, doubtful=[bool(w.get("doubtful", False)) for w in record["words"]]
        )
        if not suggestions:
            continue
        correct = label_words(record.get("reference", ""), words)
        for index, suggestion in sorted(suggestions.items()):
            found.append({
                "line_id": record.get("line_id", ""),
                "written": words[index],
                "proposed": suggestion.proposed,
                "ocr_read_it_right": bool(correct[index]) if index < len(correct) else None,
                "doubtful": bool(record["words"][index].get("doubtful", False)),
                "confidence": round(float(record["words"][index].get("confidence", 0.0)), 4),
                "ocr_text": record.get("text", ""),
                "reference": record.get("reference", ""),
                "reason": suggestion.reason,
            })
    on_misread = sum(1 for f in found if f["ocr_read_it_right"] is False)
    return {
        "source": str(path),
        "lines": len(records),
        "words": words_total,
        "proposals": len(found),
        "per_1000_words": round(len(found) / words_total * 1000, 3) if words_total else 0.0,
        "on_a_misread_word": on_misread,
        "on_a_doubtful_word": sum(1 for f in found if f["doubtful"]),
        "examples": found,
    }


def control_rate(path: Path, checker: GrammarChecker) -> dict:
    """Proposals per 1000 words on text that is already correct.

    Not every proposal here is wrong - real transcripts contain real grammar
    errors - so this is an upper bound on the false-alarm rate, and the
    examples are written out to be read by hand.
    """
    import html

    texts = [html.unescape(row["text"] or "") for row in csv.DictReader(path.open(encoding="utf-8", newline=""))]
    words = sum(len(t.split()) for t in texts)
    found = []
    for text in texts:
        tokens = text.split()
        for index, suggestion in sorted(checker.suggest_text(text).items()):
            found.append({"written": tokens[index], "proposed": suggestion.proposed,
                          "line": text, "reason": suggestion.reason})
    return {
        "source": str(path),
        "lines": len(texts),
        "words": words,
        "proposals": len(found),
        "per_1000_words": round(len(found) / words * 1000, 3) if words else 0.0,
        "examples": found,
    }


def load_set(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    missing = {"id", "category", "written", "corrected"} - set(rows[0])
    if missing:
        raise SystemExit(f"{path} is missing columns: {sorted(missing)}")
    for row in rows:
        if len(row["written"].split()) != len(row["corrected"].split()):
            raise SystemExit(
                f"{row['id']}: written and corrected must align word for word "
                "(this pass only ever substitutes one word for another)."
            )
    return rows


def judge(rows: list[dict[str, str]], checker: GrammarChecker) -> dict:
    """Classify every proposal, and count the errors nothing was proposed for."""
    per_proposal: list[dict] = []
    counts = {"fixed": 0, "wrong": 0, "misleading": 0, "missed": 0}
    total_errors = 0

    for row in rows:
        written = row["written"].split()
        corrected = row["corrected"].split()
        suggestions = checker.suggest_words(written)
        wrong_positions = {i for i, (a, b) in enumerate(zip(written, corrected)) if a != b}
        total_errors += len(wrong_positions)

        for index, suggestion in sorted(suggestions.items()):
            was_wrong = index in wrong_positions
            if not was_wrong:
                verdict = "wrong"
            elif suggestion.proposed == corrected[index]:
                verdict = "fixed"
            else:
                verdict = "misleading"
            counts[verdict] += 1
            per_proposal.append({
                "id": row["id"], "category": row["category"], "word_index": index,
                "written": written[index], "proposed": suggestion.proposed,
                "expected": corrected[index], "verdict": verdict, "reason": suggestion.reason,
            })

        for index in sorted(wrong_positions - set(suggestions)):
            counts["missed"] += 1
            per_proposal.append({
                "id": row["id"], "category": row["category"], "word_index": index,
                "written": written[index], "proposed": "", "expected": corrected[index],
                "verdict": "missed", "reason": "",
            })

    said = counts["fixed"] + counts["wrong"] + counts["misleading"]
    return {
        "lines": len(rows),
        "errors_in_set": total_errors,
        "counts": counts,
        "proposals_made": said,
        "precision": counts["fixed"] / said if said else 0.0,
        "recall": counts["fixed"] / total_errors if total_errors else 0.0,
        "damage": counts["wrong"] + counts["misleading"],
        "clean_lines_touched": len({
            p["id"] for p in per_proposal
            if p["verdict"] == "wrong"
        }),
        "proposals": per_proposal,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rows = load_set(args.dataset)
    if not args.lm.exists():
        raise SystemExit(f"language model not found: {args.lm}")
    lm = NGramLM(args.lm, mmap=False)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    gains = SWEEP_GAINS if args.sweep else (args.min_gain,)
    results = []

    header = f"{'min_gain':>9}{'said':>7}{'fixed':>7}{'wrong':>7}{'misld':>7}{'missed':>8}{'precision':>11}{'recall':>9}"
    print(f"{len(rows)} lines | {sum(1 for r in rows if r['written'] != r['corrected'])} with an error "
          f"| LM {args.lm.name}")
    print(header)
    print("-" * len(header))
    for gain in gains:
        checker = GrammarChecker(lm, GrammarSettings(min_gain=gain, skip_doubtful=not args.no_skip_doubtful))
        scored = judge(rows, checker)
        results.append({"min_gain": gain, **{k: v for k, v in scored.items() if k != "proposals"}})
        c = scored["counts"]
        print(f"{gain:9.1f}{scored['proposals_made']:7d}{c['fixed']:7d}{c['wrong']:7d}"
              f"{c['misleading']:7d}{c['missed']:8d}{scored['precision'] * 100:10.1f}%"
              f"{scored['recall'] * 100:8.1f}%")
        if gain == args.min_gain and not args.sweep:
            with (args.output_dir / "proposals.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(scored["proposals"][0]))
                writer.writeheader()
                writer.writerows(scored["proposals"])

    summary = {
        "dataset": str(args.dataset),
        "lm": str(args.lm),
        "swept": bool(args.sweep),
        "results": results,
    }

    if args.control_csv is not None:
        if args.control_csv.stem.lower() == "test":
            raise SystemExit(f"{args.control_csv} is a sealed test split (CLAUDE.md hard rule 1).")
        controls = []
        print(f"\ncontrol: proposals on {args.control_csv} (already-correct text)")
        print(f"{'min_gain':>9}{'proposals':>11}{'per 1000 words':>16}")
        print("-" * 36)
        for gain in gains:
            measured = control_rate(args.control_csv, GrammarChecker(lm, GrammarSettings(min_gain=gain, skip_doubtful=not args.no_skip_doubtful)))
            controls.append({"min_gain": gain, **{k: v for k, v in measured.items() if k != "examples"},
                             "examples": measured["examples"]})
            print(f"{gain:9.1f}{measured['proposals']:11d}{measured['per_1000_words']:16.2f}")
        summary["control"] = controls

    if args.ocr_cache is not None:
        ocr_controls = []
        print(f"\nOCR control: proposals on recognised text from {args.ocr_cache}")
        header = f"{'min_gain':>9}{'proposals':>11}{'per 1000 words':>16}{'on a misread':>14}{'on doubtful':>13}"
        print(header)
        print("-" * len(header))
        for gain in gains:
            measured = ocr_rate(args.ocr_cache, GrammarChecker(lm, GrammarSettings(min_gain=gain, skip_doubtful=not args.no_skip_doubtful)))
            ocr_controls.append({"min_gain": gain, **measured})
            print(f"{gain:9.1f}{measured['proposals']:11d}{measured['per_1000_words']:16.2f}"
                  f"{measured['on_a_misread_word']:14d}{measured['on_a_doubtful_word']:13d}")
        summary["ocr_control"] = ocr_controls
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWrote {args.output_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
