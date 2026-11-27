"""Rescore validation n-best lists with word language models (Phase 3, step 1).

    total = OCR log-prob + lambda * LM log-prob + beta * word count

The OCR score is the beam's summed token log-probability (``log_prob`` in the
evaluator's ``*.nbest.jsonl``); the LM score is the natural-log probability of
the line's LM tokens; word count is the number of LM tokens (words and
punctuation marks, see ``src.lm.ngram.tokenize``). With two LMs, the LM score
is their token-level mixture and the first LM's weight is tuned too.

The lines are split into two halves by writer (or by page, ``--group-column``),
seeded. Weights are tuned on one half (lowest WER, then CER) and reported on
the other, then the halves swap, so every line is rescored with weights it was
not tuned on ("cross-fitted"). Also reported: a "no LM" control (beta only),
the oracle (best hypothesis in the list), and the weights tuned on *all* lines,
which are the ones to carry over to another dataset (``tuned_on_all``).

With ``--overlap-csv`` (default: the IAM train transcripts; ``none`` switches it
off) it also reports the lines sharing no 6-word sequence with that text. IAM
writers copied the same LOB passages, so an LM built from IAM train can partly
recall IAM validation lines, and the subset without overlap is the honest
estimate. Pass ``none`` for any dataset that is not IAM.

    .\\.venv\\Scripts\\python.exe scripts\\rescore_nbest.py --nbest <eval dir>\\candidate__autocontrast_grayscale__beam8_suppress.nbest.jsonl --lm outputs\\lm\\wikitext103_3gram_20261027 outputs\\lm\\iam_train_3gram_20261027 --output-dir outputs\\evaluation\\rescore_<name>_<date>

    # school_notebooks val: folds by page, and no IAM-overlap report
    ... --dataset-csv data\\derived\\school_notebooks_en\\lines\\val.csv --group-column form_id --overlap-csv none
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import jiwer
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.lm.ngram import NGramLM, tokenize  # noqa: E402
from src.lm.rescore import dedupe  # noqa: E402
from src.metrics import compute_cer_wer, normalize_text  # noqa: E402

VALIDATION = PROJECT_ROOT / "data" / "processed" / "validation.csv"
IAM_TRAIN = PROJECT_ROOT / "data" / "processed" / "train.csv"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nbest", type=Path, required=True)
    parser.add_argument("--lm", type=Path, nargs="+", required=True, help="One or two LM directories (two: also tune their mixture).")
    parser.add_argument("--dataset-csv", type=Path, default=VALIDATION, help="CSV the n-best lines come from, read only for each line's fold group (default: IAM validation).")
    parser.add_argument("--split-name", type=str, default="validation", help="Split name recorded in the summary.")
    parser.add_argument("--group-column", type=str, default="writer_id", help="Column that defines the two folds, so tuning never sees a line's own writer or page (school_notebooks val has 3 writers but 16 pages: use form_id).")
    parser.add_argument("--overlap-csv", type=str, default=str(IAM_TRAIN), help="Transcripts for the 6-word-overlap-free subset; 'none' switches that report off (use it for every non-IAM dataset).")
    parser.add_argument("--baseline-csv", type=Path, default=None, help="Evaluator CSV of the current default decoder, for reference on the same lines.")
    parser.add_argument("--lambdas", type=float, nargs=3, default=(0.0, 1.5, 0.05), metavar=("START", "STOP", "STEP"))
    parser.add_argument("--betas", type=float, nargs=3, default=(-2.0, 4.0, 0.1), metavar=("START", "STOP", "STEP"))
    parser.add_argument("--mix-step", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def grid(start: float, stop: float, step: float) -> np.ndarray:
    return np.round(np.arange(start, stop + step / 2, step), 6)


def load_nbest(path: Path) -> list[dict]:
    """Lines with hypotheses de-duplicated by text (the same text from two tokenizations keeps its best log-prob)."""
    lines = []
    with path.open(encoding="utf-8") as handle:
        for raw in handle:
            row = json.loads(raw)
            lines.append({"line_id": row["line_id"], "reference": row["reference"],
                          "hypotheses": dedupe(row["nbest"]), "top1": row["nbest"][0]["text"]})
    return lines


def edit_errors(reference: str, hypothesis: str) -> tuple[int, int]:
    """(character errors, word errors) under the default metric normalization."""
    ref, hyp = normalize_text(reference), normalize_text(hypothesis)
    chars = jiwer.process_characters(ref, hyp)
    words = jiwer.process_words(ref, hyp)
    return (chars.substitutions + chars.deletions + chars.insertions,
            words.substitutions + words.deletions + words.insertions)


def train_overlap_free(lines: list[dict], overlap_csv: Path, n: int = 6) -> np.ndarray:
    """True for lines sharing no n-word sequence with any transcript in ``overlap_csv``."""
    def ngrams(text: str) -> set[tuple[str, ...]]:
        words = normalize_text(text).split()
        return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}

    with overlap_csv.open(newline="", encoding="utf-8") as handle:
        seen = set().union(*(ngrams(row["text"]) for row in csv.DictReader(handle)))
    return np.array([not (ngrams(line["reference"]) & seen) for line in lines])


class Matrices:
    """Per-hypothesis features padded to [lines, K]; padding never wins (OCR score -inf)."""

    def __init__(self, lines: list[dict], lms: list[NGramLM]):
        k = max(len(line["hypotheses"]) for line in lines)
        shape = (len(lines), k)
        self.ocr = np.full(shape, -np.inf)
        self.words = np.zeros(shape)
        self.char_errors = np.zeros(shape)
        self.word_errors = np.zeros(shape)
        self.token_scores: list[list[list[np.ndarray]]] = [[[] for _ in lines] for _ in lms]
        for i, line in enumerate(lines):
            for j, hypothesis in enumerate(line["hypotheses"]):
                tokens = tokenize(hypothesis["text"])
                self.ocr[i, j] = hypothesis["log_prob"]
                self.words[i, j] = len(tokens)
                self.char_errors[i, j], self.word_errors[i, j] = edit_errors(line["reference"], hypothesis["text"])
                for m, lm in enumerate(lms):
                    self.token_scores[m][i].append(lm.token_log_probs(tokens))
        self.ref_chars = np.array([len(normalize_text(line["reference"])) for line in lines], dtype=float)
        self.ref_words = np.array([len(normalize_text(line["reference"]).split()) for line in lines], dtype=float)
        self.shape = shape

    def lm_scores(self, weights: list[float]) -> np.ndarray:
        """Line LM score for each hypothesis under the mixture with these component weights."""
        result = np.zeros(self.shape)
        with np.errstate(divide="ignore"):
            log_weights = np.log(np.asarray(weights))
        for i in range(self.shape[0]):
            for j in range(len(self.token_scores[0][i])):
                stacked = np.stack([scores[i][j] for scores in self.token_scores]) + log_weights[:, None]
                result[i, j] = np.logaddexp.reduce(stacked, axis=0).sum() if stacked.shape[1] else 0.0
        return result


def choose(m: Matrices, lm: np.ndarray, lam: float, beta: float, rows: np.ndarray) -> np.ndarray:
    total = m.ocr[rows] + lam * lm[rows] + beta * m.words[rows]
    return np.argmax(total, axis=1)


def rates(m: Matrices, rows: np.ndarray, picks: np.ndarray) -> tuple[float, float]:
    chars = m.char_errors[rows, picks].sum() / m.ref_chars[rows].sum()
    words = m.word_errors[rows, picks].sum() / m.ref_words[rows].sum()
    return float(chars), float(words)


def tune(m: Matrices, lm_by_mix: dict[float, np.ndarray], lambdas: np.ndarray, betas: np.ndarray, rows: np.ndarray) -> dict[str, float]:
    """Grid search: lowest WER on ``rows``, CER breaks ties. Vectorized over beta."""
    best: tuple[float, float, dict[str, float]] | None = None
    sub = np.arange(len(rows))
    for mix, lm in lm_by_mix.items():
        for lam in lambdas:
            base = m.ocr[rows] + lam * lm[rows]
            totals = base[:, :, None] + betas[None, None, :] * m.words[rows][:, :, None]
            picks = np.argmax(totals, axis=1)  # [lines, betas]
            word_err = m.word_errors[rows][sub[:, None], picks].sum(axis=0) / m.ref_words[rows].sum()
            char_err = m.char_errors[rows][sub[:, None], picks].sum(axis=0) / m.ref_chars[rows].sum()
            for b, beta in enumerate(betas):
                key = (float(word_err[b]), float(char_err[b]))
                if best is None or key < best[:2]:
                    best = (*key, {"mix": float(mix), "lambda": float(lam), "beta": float(beta)})
    return best[2]


def metrics(references: list[str], predictions: list[str]) -> dict[str, float]:
    out = {}
    for name, options in (("", {}), ("strict_", {"strict": True}), ("no_punct_", {"ignore_punctuation": True})):
        out[f"{name}cer"], out[f"{name}wer"] = compute_cer_wer(references, predictions, **options)
    return out


def line_changes(m: Matrices, rows: np.ndarray, before: np.ndarray, after: np.ndarray) -> dict[str, int]:
    """Lines whose edit errors (characters, then words) got better or worse."""
    delta_c = m.char_errors[rows, after] - m.char_errors[rows, before]
    delta_w = m.word_errors[rows, after] - m.word_errors[rows, before]
    return {"lines": int(len(rows)), "changed_hypothesis": int((after != before).sum()),
            "better_cer": int((delta_c < 0).sum()), "worse_cer": int((delta_c > 0).sum()),
            "better_wer": int((delta_w < 0).sum()), "worse_wer": int((delta_w > 0).sum())}


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if len(args.lm) > 2:
        raise ValueError("Give one or two LMs.")
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite: {output_dir}")
    lines = load_nbest(args.nbest)
    with args.dataset_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if args.group_column not in (reader.fieldnames or []):
            raise ValueError(f"{args.dataset_csv} has no column {args.group_column!r}; it has {reader.fieldnames}.")
        dataset_rows = list(reader)
    writer_of = {row["line_id"]: row[args.group_column] for row in dataset_rows}
    missing = [line["line_id"] for line in lines if line["line_id"] not in writer_of]
    if missing:
        raise ValueError(f"{len(missing)} n-best line(s) are not in {args.dataset_csv} (first: {missing[0]}).")
    writers = sorted({writer_of[line["line_id"]] for line in lines})
    random.Random(args.seed).shuffle(writers)
    half_a = set(writers[: len(writers) // 2])
    in_a = np.array([writer_of[line["line_id"]] in half_a for line in lines])
    folds = {"A": np.flatnonzero(in_a), "B": np.flatnonzero(~in_a)}
    overlap_csv = None if args.overlap_csv.lower() == "none" else Path(args.overlap_csv)
    clean = (train_overlap_free(lines, overlap_csv) if overlap_csv is not None
             else np.ones(len(lines), dtype=bool))

    lms = [NGramLM(path) for path in args.lm]
    names = [path.name for path in args.lm]
    print(f"Scoring {sum(len(line['hypotheses']) for line in lines)} hypotheses for {len(lines)} lines with {names}", flush=True)
    m = Matrices(lines, lms)
    lambdas, betas = grid(*args.lambdas), grid(*args.betas)

    # Variants: no LM (beta only), each LM alone, and their mixture (weight of the first LM tuned).
    variants: dict[str, dict[float, np.ndarray]] = {"no_lm": {1.0: np.zeros(m.shape)}}
    for index, name in enumerate(names):
        weights = [0.0] * len(lms)
        weights[index] = 1.0
        variants[name] = {1.0: m.lm_scores(weights)}
    if len(lms) == 2:
        mixes = grid(args.mix_step, 1 - args.mix_step, args.mix_step)
        variants["mixture"] = {float(mix): m.lm_scores([mix, 1 - mix]) for mix in mixes}

    references = [line["reference"] for line in lines]
    top1 = np.zeros(len(lines), dtype=int)  # hypotheses keep beam order; index 0 is the beam8 top-1
    oracle = np.argmin(m.word_errors * 1000 + m.char_errors + np.where(np.isinf(m.ocr), 1e9, 0), axis=1)
    baseline = None
    if args.baseline_csv is not None:
        with args.baseline_csv.open(newline="", encoding="utf-8") as handle:
            by_id = {row["line_id"]: row["prediction"] for row in csv.DictReader(handle)}
        baseline = [by_id[line["line_id"]] for line in lines]

    def text(picks: np.ndarray) -> list[str]:
        return [lines[i]["hypotheses"][j]["text"] for i, j in enumerate(picks)]

    def subset_metrics(predictions: list[str], rows: np.ndarray) -> dict[str, float]:
        return metrics([references[i] for i in rows], [predictions[i] for i in rows])

    everything, clean_rows = np.arange(len(lines)), np.flatnonzero(clean)
    reference_rows = {
        "beam8_top1 (before)": text(top1),
        "oracle": text(oracle),
        **({"beam4_suppress (app default)": baseline} if baseline is not None else {}),
    }
    summary: dict[str, object] = {
        "split": args.split_name, "lines": len(lines), "is_full_split": len(lines) == len(writer_of),
        "dataset_csv": str(args.dataset_csv.resolve()), "group_column": args.group_column,
        "overlap_csv": str(overlap_csv.resolve()) if overlap_csv is not None else None,
        "nbest": str(args.nbest.resolve()), "lms": {name: lm.meta for name, lm in zip(names, lms)},
        "score": "ocr_log_prob + lambda * lm_log_prob + beta * lm_tokens",
        "folds": {fold: {"lines": int(len(rows)), "writers": len({writer_of[lines[i]['line_id']] for i in rows})} for fold, rows in folds.items()},
        "train_overlap_free_lines": int(clean.sum()) if overlap_csv is not None else None,
        "grid": {"lambdas": [float(lambdas[0]), float(lambdas[-1]), len(lambdas)], "betas": [float(betas[0]), float(betas[-1]), len(betas)]},
        "references": {name: {"all": subset_metrics(preds, everything),
                              **({"train_overlap_free": subset_metrics(preds, clean_rows)} if overlap_csv is not None else {})}
                       for name, preds in reference_rows.items()},
        "variants": {},
    }
    per_line: dict[str, np.ndarray] = {}
    for variant, lm_by_mix in variants.items():
        picks = top1.copy()
        result: dict[str, object] = {"folds": {}}
        for tune_fold, report_fold in (("A", "B"), ("B", "A")):
            tune_rows, report_rows = folds[tune_fold], folds[report_fold]
            params = tune(m, lm_by_mix, lambdas if variant != "no_lm" else np.array([0.0]), betas, tune_rows)
            lm = lm_by_mix[params["mix"]]
            picks[report_rows] = choose(m, lm, params["lambda"], params["beta"], report_rows)
            tuned_on = choose(m, lm, params["lambda"], params["beta"], tune_rows)
            result["folds"][f"tune_{tune_fold}_report_{report_fold}"] = {
                "params": params,
                "tune_rates": dict(zip(("cer", "wer"), rates(m, tune_rows, tuned_on))),
                "report_before": subset_metrics(text(top1), report_rows),
                "report_after": subset_metrics(text(picks), report_rows),
                "report_changes": line_changes(m, report_rows, top1[report_rows], picks[report_rows]),
            }
        all_params = tune(m, lm_by_mix, lambdas if variant != "no_lm" else np.array([0.0]), betas, everything)
        all_picks = choose(m, lm_by_mix[all_params["mix"]], all_params["lambda"], all_params["beta"], everything)
        result["tuned_on_all"] = {
            "params": all_params,
            "rates": dict(zip(("cer", "wer"), rates(m, everything, all_picks))),
            "note": "tuned and measured on the same lines: optimistic here, but these are the weights to reuse elsewhere",
        }
        result["cross_fitted"] = {
            "all": subset_metrics(text(picks), everything),
            **({"train_overlap_free": subset_metrics(text(picks), clean_rows)} if overlap_csv is not None else {}),
            "changes_vs_before": line_changes(m, everything, top1, picks),
            **({"changes_vs_before_overlap_free": line_changes(m, clean_rows, top1[clean_rows], picks[clean_rows])}
               if overlap_csv is not None else {}),
        }
        summary["variants"][variant] = result
        per_line[variant] = picks
        print(f"{variant}: cross-fitted {result['cross_fitted']['all']}", flush=True)

    output_dir.mkdir(parents=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "per_line.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["line_id", "fold", "train_overlap_free", "reference", "beam8_top1", *variants, "char_errors_top1", *[f"char_errors_{v}" for v in variants]])
        for i, line in enumerate(lines):
            writer.writerow([line["line_id"], "A" if in_a[i] else "B", bool(clean[i]), line["reference"], text(top1)[i],
                             *[text(per_line[v])[i] for v in variants], int(m.char_errors[i, 0]),
                             *[int(m.char_errors[i, per_line[v][i]]) for v in variants]])
    print(f"Wrote {output_dir}")


if __name__ == "__main__":
    main()
