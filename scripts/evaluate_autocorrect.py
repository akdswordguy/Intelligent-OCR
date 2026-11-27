"""Raw vs auto-corrected CER/WER on a line benchmark (spec B2's "must be proven on data").

Two phases, so thresholds can be tuned without touching the GPU again:

1. ``--cache`` writes one JSON record per line: the recognised text, each
   word's confidence and the other beams' readings at that position.
   This is the only phase that needs a checkpoint.
2. Every later run reads the cache and only re-runs the autocorrect engine.

Reported for each setting: CER and WER before and after, and every edit
classified by what it did to its line's word errors - **helpful** (fewer),
**harmful** (more, i.e. a correct word turned wrong) or neutral. B2 may only
be switched on by default if it lowers WER, does not raise CER, and makes
fewer harmful edits than helpful ones.

    .venv/Scripts/python.exe scripts/evaluate_autocorrect.py --cache --dataset-csv data/derived/school_notebooks_en/lines/val.csv --checkpoint outputs/checkpoints/stage1_v4_20261125/best_model --output-dir outputs/evaluation/autocorrect_school_val_v4_20261127
    .venv/Scripts/python.exe scripts/evaluate_autocorrect.py --output-dir outputs/evaluation/autocorrect_school_val_v4_20261127 --sweep
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.application.autocorrect import Autocorrector, AutocorrectSettings  # noqa: E402
from src.config import APP_DEFAULT_DECODER, AUTOCORRECT_LM, DECODERS  # noqa: E402
from src.inference.word_confidence import LineConfidence, WordConfidence  # noqa: E402
from src.lm.rescore import load_lms  # noqa: E402
from src.metrics import compute_cer_wer, normalize_text  # noqa: E402

CACHE_NAME = "line_confidence.jsonl"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, required=True, help="Run directory; holds the cache and every result.")
    parser.add_argument("--cache", action="store_true", help="Phase 1: recognise the split and write the cache (needs a GPU).")
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="Read the cache from another run directory, so an ablation never re-recognises the split.")
    parser.add_argument("--label", type=str, default=None, help="Suffix for the result file, e.g. 'no_protection'.")
    parser.add_argument("--dataset-csv", type=Path, default=PROJECT_ROOT / "data" / "derived" / "school_notebooks_en" / "lines" / "val.csv")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint for --cache.")
    parser.add_argument("--decoder", default=APP_DEFAULT_DECODER, choices=tuple(DECODERS))
    parser.add_argument("--alternatives", type=int, default=5, help="Beams kept per line, used as correction candidates.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="Smoke test: cap the line count.")
    parser.add_argument("--lm", type=Path, nargs="+", default=[AUTOCORRECT_LM],
                        help="LM directories. Prefer WikiText alone for real documents (the IAM-train LM recalls IAM passages).")
    parser.add_argument("--lm-mix", type=float, default=1.0)
    parser.add_argument("--user-dictionary", type=Path, default=None)
    parser.add_argument("--confidence-ceiling", type=float, nargs="+", default=[AutocorrectSettings.confidence_ceiling])
    parser.add_argument("--min-gain", type=float, nargs="+", default=[AutocorrectSettings.min_gain])
    parser.add_argument("--max-edit-distance", type=int, nargs="+", default=[AutocorrectSettings.max_edit_distance])
    parser.add_argument("--min-length", type=int, nargs="+", default=[AutocorrectSettings.min_length])
    parser.add_argument("--lexicon-size", type=int, default=AutocorrectSettings.lexicon_size)
    parser.add_argument("--sweep", action="store_true", help="Try every combination of the threshold lists above.")
    parser.add_argument("--no-name-protection", action="store_true",
                        help="Ablation: correct acronyms and mid-line capitals too, to show what protection is worth.")
    return parser.parse_args(argv)


# --- phase 1: cache --------------------------------------------------------

def image_path(csv_path: Path, value: str) -> Path:
    raw = Path(value.replace("\\", "/"))
    for candidate in (raw, csv_path.parent / raw, csv_path.parent.parent / raw,
                      PROJECT_ROOT / raw, PROJECT_ROOT / "data" / "processed" / raw):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(value)


def write_cache(args: argparse.Namespace, rows: list[dict]) -> None:
    from PIL import Image

    from src.data.preprocessing import prepare_line_image
    from src.inference.trocr_inference import TrOCRInference

    if args.checkpoint is None:
        raise SystemExit("--cache needs --checkpoint.")
    images = [prepare_line_image(Image.open(image_path(args.dataset_csv, row["image_path"])).convert("RGB"),
                                 "autocontrast_grayscale") for row in rows]
    inference = TrOCRInference(checkpoint_path=str(args.checkpoint))
    lines = inference.predict_with_confidence(images, num_alternatives=args.alternatives,
                                              batch_size=args.batch_size, **DECODERS[args.decoder])
    # predict_with_confidence raises num_beams to num_alternatives, so the
    # preset's name alone does not say how the baseline was decoded: a
    # beam4_suppress cache with 5 alternatives really decodes with 5 beams and
    # scores differently from the evaluator's beam4. Record what actually ran.
    path = args.output_dir / CACHE_NAME
    with path.open("w", encoding="utf-8") as handle:
        for row, line in zip(rows, lines):
            handle.write(json.dumps({
                "line_id": row["line_id"], "reference": row["text"], "text": line.text,
                "sequence_score": line.sequence_score, "beam_texts": list(line.beam_texts),
                "words": [{"word": word.word, "confidence": word.confidence,
                           "mean_confidence": word.mean_confidence, "char_span": list(word.char_span),
                           "alternatives": list(word.alternatives), "doubtful": word.doubtful}
                          for word in line.words],
            }, ensure_ascii=False) + "\n")
    (args.output_dir / "cache_manifest.json").write_text(json.dumps({
        "checkpoint": str(args.checkpoint), "decoder": args.decoder, "alternatives": args.alternatives,
        "effective_num_beams": max(int(DECODERS[args.decoder]["num_beams"]), args.alternatives),
        "dataset_csv": str(args.dataset_csv), "lines": len(rows),
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Cached {len(rows)} lines in {path}")


def read_cache(path: Path) -> list[tuple[str, str, LineConfidence]]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for raw in handle:
            row = json.loads(raw)
            line = LineConfidence(
                text=row["text"], sequence_score=row["sequence_score"],
                beam_texts=tuple(row["beam_texts"]),
                words=tuple(WordConfidence(word=word["word"], confidence=word["confidence"],
                                           mean_confidence=word["mean_confidence"],
                                           char_span=tuple(word["char_span"]),
                                           alternatives=tuple(word["alternatives"]),
                                           doubtful=word["doubtful"]) for word in row["words"]),
            )
            records.append((row["line_id"], row["reference"], line))
    return records


# --- phase 2: measure ------------------------------------------------------

def word_errors(reference: str, hypothesis: str) -> int:
    """Word-level edit distance under the shared metric normalization."""
    a, b = normalize_text(reference).split(), normalize_text(hypothesis).split()
    previous = list(range(len(b) + 1))
    for i, wa in enumerate(a, 1):
        current = [i]
        for j, wb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (wa != wb)))
        previous = current
    return previous[-1]


def classify_edits(reference: str, words: list[str], suggestions: dict) -> list[dict]:
    """Each edit judged on its own: does applying only it lower or raise the line's word errors?"""
    before = word_errors(reference, " ".join(words))
    classified = []
    for index, suggestion in suggestions.items():
        alone = list(words)
        alone[index] = suggestion.proposed
        after = word_errors(reference, " ".join(alone))
        classified.append({
            "raw": words[index], "proposed": suggestion.proposed, "source": suggestion.source,
            "effect": "helpful" if after < before else "harmful" if after > before else "neutral",
        })
    return classified


def measure(records, corrector: Autocorrector) -> dict:
    references, raw_texts, corrected_texts = [], [], []
    edits: list[dict] = []
    for _, reference, line in records:
        words = [word.word for word in line.words]
        suggestions = corrector.suggest_line(line)
        edits.extend(classify_edits(reference, words, suggestions))
        corrected = list(words)
        for index, suggestion in suggestions.items():
            corrected[index] = suggestion.proposed
        references.append(reference)
        raw_texts.append(line.text)
        corrected_texts.append(" ".join(corrected) if words else line.text)
    raw_cer, raw_wer = compute_cer_wer(references, raw_texts)
    new_cer, new_wer = compute_cer_wer(references, corrected_texts)
    counts = {effect: sum(1 for edit in edits if edit["effect"] == effect)
              for effect in ("helpful", "harmful", "neutral")}
    return {
        "settings": asdict(corrector.settings),
        "lines": len(records),
        "raw": {"cer": raw_cer, "wer": raw_wer},
        "corrected": {"cer": new_cer, "wer": new_wer},
        "delta": {"cer": new_cer - raw_cer, "wer": new_wer - raw_wer},
        "edits": {"total": len(edits), **counts},
        "examples": edits[:60],
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir or args.output_dir
    cache_path = cache_dir / CACHE_NAME

    if args.cache:
        with args.dataset_csv.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        write_cache(args, rows[: args.limit] if args.limit else rows)
        return

    if not cache_path.is_file():
        raise SystemExit(f"No cache in {cache_dir}. Run once with --cache first, or point --cache-dir at a run that has one.")
    records = read_cache(cache_path)
    if args.limit:
        records = records[: args.limit]

    user_dictionary = ()
    if args.user_dictionary is not None and args.user_dictionary.is_file():
        user_dictionary = [w.strip() for w in args.user_dictionary.read_text(encoding="utf-8").splitlines() if w.strip()]

    lm = load_lms(args.lm, args.lm_mix)
    protection = {"protect_capitalised": not args.no_name_protection,
                  "protect_all_caps": not args.no_name_protection}
    base = AutocorrectSettings(lexicon_size=args.lexicon_size, **protection)
    corrector = Autocorrector(lm, base, user_dictionary)
    print(f"{len(records)} lines | lexicon {len(corrector.lexicon)} words | "
          f"name protection {'off' if args.no_name_protection else 'on'}", flush=True)

    grid = list(itertools.product(args.confidence_ceiling, args.min_gain, args.max_edit_distance, args.min_length))
    if not args.sweep:
        grid = grid[:1]
    results = []
    for ceiling, gain, distance, length in grid:
        tuned = corrector.with_settings(confidence_ceiling=ceiling, min_gain=gain,
                                        max_edit_distance=distance, min_length=length)
        result = measure(records, tuned)
        results.append(result)
        edits = result["edits"]
        print(f"ceiling {ceiling:.2f} gain {gain:4.1f} dist {distance} len {length} | "
              f"CER {result['raw']['cer']:.4f} -> {result['corrected']['cer']:.4f} "
              f"WER {result['raw']['wer']:.4f} -> {result['corrected']['wer']:.4f} | "
              f"{edits['total']} edits: {edits['helpful']} helpful, {edits['harmful']} harmful, "
              f"{edits['neutral']} neutral", flush=True)

    stem = "sweep" if args.sweep else "summary"
    name = f"{stem}_{args.label}.json" if args.label else f"{stem}.json"
    manifest = json.loads((cache_dir / "cache_manifest.json").read_text(encoding="utf-8"))
    (args.output_dir / name).write_text(json.dumps({
        "cache": manifest, "lms": [str(path) for path in args.lm], "lm_mix": args.lm_mix,
        "name_protection": not args.no_name_protection,
        "user_dictionary_words": len(user_dictionary), "results": results,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output_dir / name}")


if __name__ == "__main__":
    main()
