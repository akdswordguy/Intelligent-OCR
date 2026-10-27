"""Create a deterministic error report from an existing evaluator CSV.

Besides per-line categories, the report splits word errors (strict,
case-sensitive alignment) into case-only, punctuation/spacing-only and real
word errors, and adds CER/WER with punctuation ignored as secondary numbers.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import jiwer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.metrics import compute_cer_wer, normalize_text

WORD_ERROR_CATEGORIES = ("case_only", "punctuation_spacing_only", "word")


def _edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, start=1):
        current = [i]
        for j, right_char in enumerate(right, start=1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (left_char != right_char),
            ))
        previous = current
    return previous[-1]


def _line_error(reference: str, prediction: str) -> float:
    reference = normalize_text(reference)
    prediction = normalize_text(prediction)
    return _edit_distance(reference, prediction) / max(1, len(reference))


def _category(reference: str, prediction: str) -> str:
    if not prediction.strip():
        return "empty"
    if len(prediction.strip()) < max(1, len(reference.strip()) * 0.35):
        return "short_prediction"
    if re.search(r"\b([\w']+)(?:\s+\1){2,}\b", prediction, re.IGNORECASE):
        return "repeated_phrase"
    return "other"


def _letters(text: str) -> str:
    return re.sub(r"[\W_]", "", text.lower())


def classify_word_error(reference_words: list[str], predicted_words: list[str]) -> str:
    """Category of one aligned error region (consecutive substitutions, insertions, deletions).

    ``case_only``: identical ignoring case. ``punctuation_spacing_only``: identical
    once case, punctuation and spaces are dropped (``word ,`` vs ``word.``,
    ``to day`` vs ``today``; case may differ too). Anything else is a real word error.
    """
    reference, prediction = " ".join(reference_words), " ".join(predicted_words)
    if reference.lower() == prediction.lower():
        return "case_only"
    if _letters(reference) == _letters(prediction):
        return "punctuation_spacing_only"
    return "word"


def _chunk_errors(chunk: jiwer.AlignmentChunk) -> int:
    if chunk.type == "insert":
        return chunk.hyp_end_idx - chunk.hyp_start_idx
    return chunk.ref_end_idx - chunk.ref_start_idx


def word_error_breakdown(references: list[str], predictions: list[str], *, strict: bool = True, examples: int = 15) -> dict[str, object]:
    """Count word errors (S + D + I, as in WER) per category over all lines.

    Adjacent non-matching alignment chunks are merged into one region before
    classifying, so a split word (``today`` -> ``to day``: one substitution and
    one insertion) is judged as a whole.
    """
    normalized_references = [normalize_text(text, lowercase=not strict) for text in references]
    normalized_predictions = [normalize_text(text, lowercase=not strict) for text in predictions]
    output = jiwer.process_words(normalized_references, normalized_predictions)
    errors = Counter({category: 0 for category in WORD_ERROR_CATEGORIES})
    pairs: dict[str, Counter] = {category: Counter() for category in WORD_ERROR_CATEGORIES}
    for ref_words, hyp_words, chunks in zip(output.references, output.hypotheses, output.alignments):
        regions: list[list[jiwer.AlignmentChunk]] = []
        previous_equal = True
        for chunk in chunks:
            if chunk.type == "equal":
                previous_equal = True
                continue
            if previous_equal:
                regions.append([])
            regions[-1].append(chunk)
            previous_equal = False
        for region in regions:
            ref_span = ref_words[region[0].ref_start_idx:region[-1].ref_end_idx]
            hyp_span = hyp_words[region[0].hyp_start_idx:region[-1].hyp_end_idx]
            category = classify_word_error(ref_span, hyp_span)
            if category != "word":
                errors[category] += sum(_chunk_errors(chunk) for chunk in region)
                pairs[category][(" ".join(ref_span), " ".join(hyp_span))] += 1
                continue
            # A real error in the region: judge each aligned pair or lone token on its own,
            # so "The cat" -> "the cut" counts one case-only and one word error.
            for chunk in region:
                refs = ref_words[chunk.ref_start_idx:chunk.ref_end_idx]
                hyps = hyp_words[chunk.hyp_start_idx:chunk.hyp_end_idx]
                if chunk.type == "substitute":
                    items = list(zip(refs, hyps))
                elif chunk.type == "delete":
                    items = [(word, "") for word in refs]
                else:
                    items = [("", word) for word in hyps]
                for ref, hyp in items:
                    category = classify_word_error([ref] if ref else [], [hyp] if hyp else [])
                    errors[category] += 1
                    pairs[category][(ref, hyp)] += 1
    total = sum(errors.values())
    reference_words = sum(len(words) for words in output.references)
    return {
        "strict": strict,
        "reference_words": reference_words,
        "word_errors": total,
        "wer": total / max(1, reference_words),
        "categories": {
            category: {
                "errors": errors[category],
                "share_of_errors": errors[category] / max(1, total),
                "wer_contribution": errors[category] / max(1, reference_words),
            }
            for category in WORD_ERROR_CATEGORIES
        },
        "most_common": {
            category: [{"reference": ref, "prediction": hyp, "count": n} for (ref, hyp), n in pairs[category].most_common(examples)]
            for category in WORD_ERROR_CATEGORIES
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top", type=int, default=50)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.top < 1:
        raise ValueError("--top must be positive")
    with args.csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    records = []
    for row in rows:
        reference = row.get("reference", "")
        prediction = row.get("prediction", "")
        records.append({
            "line_id": row.get("line_id", ""),
            "reference": reference,
            "prediction": prediction,
            "normalized_reference": normalize_text(reference),
            "normalized_prediction": normalize_text(prediction),
            "character_error_ratio": _line_error(reference, prediction),
            "category": _category(reference, prediction),
            "image_path": row.get("image_path", ""),
        })
    category_counts: dict[str, int] = {}
    for record in records:
        category = str(record["category"])
        category_counts[category] = category_counts.get(category, 0) + 1
    references = [str(record["reference"]) for record in records]
    predictions = [str(record["prediction"]) for record in records]
    metrics = {}
    for name, options in (("", {}), ("strict_", {"strict": True}), ("no_punct_", {"ignore_punctuation": True})):
        metrics[f"{name}cer"], metrics[f"{name}wer"] = compute_cer_wer(references, predictions, **options)
    breakdown = {
        "strict": word_error_breakdown(references, predictions, strict=True),
        "case_insensitive": word_error_breakdown(references, predictions, strict=False),
    }
    report = {
        "source_csv": str(args.csv_path.resolve()),
        "sample_count": len(records),
        "metrics": metrics,
        "word_error_breakdown": breakdown,
        "category_counts": category_counts,
        "top_errors": sorted(records, key=lambda item: float(item["character_error_ratio"]), reverse=True)[:args.top],
        "empty_predictions": [item for item in records if item["category"] == "empty"],
        "short_predictions": [item for item in records if item["category"] == "short_prediction"][:args.top],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    shares = {
        alignment: {category: round(values["share_of_errors"], 4) for category, values in result["categories"].items()}
        for alignment, result in breakdown.items()
    }
    print(json.dumps({
        "sample_count": len(records), "metrics": metrics, "word_error_shares": shares,
        "category_counts": category_counts, "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
