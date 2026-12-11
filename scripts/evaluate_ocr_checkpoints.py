"""Compare local TrOCR checkpoints on the same IAM validation samples.

The evaluator never downloads weights. Each completed configuration is written
immediately and can be skipped when resuming.

**The IAM test split is sealed.** Reading it also needs
``--final-test-run "<who asked and why>"``, which goes in the run manifest: it
may be read once, at the end, with the configuration already chosen on
validation (CLAUDE.md hard rule 1).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.split_validation import validate_writer_independent_splits  # noqa: E402
from src.config import DECODERS  # noqa: E402
from src.metrics import compute_cer_wer  # noqa: E402
from src.training.recipe import read_recipe  # noqa: E402
from src.data.preprocessing import PREPROCESSORS, prepare_line_image as _prepare  # noqa: E402


REPEATED_PHRASE = re.compile(r"\b([\w']+)(?:\s+\1){2,}\b", re.IGNORECASE | re.UNICODE)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--final-test-run", type=str, default=None, metavar="REASON",
                        help="Required for the sealed split: who asked for it to be read, and why. "
                             "It is recorded in the run manifest.")
    parser.add_argument("--dataset-csv", type=Path, default=None,
                        help="Evaluate this CSV (IAM columns) instead of IAM validation, e.g. a school_notebooks or GNHK split.")
    parser.add_argument("--dataset-name", type=str, default=None,
                        help="Name recorded as the split for --dataset-csv (default: <dataset>/<file stem>).")
    parser.add_argument("--limit", type=int, default=None, help="Exploratory cap; capped results are not full validation metrics.")
    parser.add_argument("--checkpoints", nargs="+", choices=("best_model", "latest_checkpoint", "candidate"), default=None)
    parser.add_argument("--preprocessors", nargs="+", choices=PREPROCESSORS, default=None)
    parser.add_argument("--decoders", nargs="+", choices=tuple(DECODERS), default=None)
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument("--progress-every", type=int, default=25, help="Print progress after this many samples per configuration.")
    parser.add_argument("--batch-size", type=int, default=4, help="Conservative inference batch size; CUDA OOM retries at smaller sizes.")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted run only if its manifest/settings match.")
    parser.add_argument("--validate-config", action="store_true", help="Validate CLI selections without reading data or loading a model.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "evaluation" / "validation_compare")
    parser.add_argument("--candidate-checkpoint", type=Path, default=None, help="Optional local model directory, e.g. a newly trained best_model.")
    parser.add_argument("--nbest", type=int, default=None, help="Also save the N best beams per line with scores (<config>.nbest.jsonl) for LM rescoring; needs a decoder with at least N beams.")
    return parser.parse_args(argv)


def _selected_names(args: argparse.Namespace, checkpoint_names: set[str]) -> tuple[list[str], list[str], list[str]]:
    default_checkpoints = [name for name in ("best_model", "latest_checkpoint", "candidate") if name in checkpoint_names]
    checkpoints = args.checkpoints or default_checkpoints
    preprocessors = args.preprocessors or list(PREPROCESSORS)
    decoders = args.decoders or list(DECODERS)
    unknown_checkpoints = set(checkpoints) - checkpoint_names
    if unknown_checkpoints:
        raise ValueError(f"Selected checkpoint is unavailable: {', '.join(sorted(unknown_checkpoints))}")
    for name, selected in (
        ("checkpoint", checkpoints),
        ("preprocessor", preprocessors),
        ("decoder", decoders),
    ):
        if len(selected) != len(set(selected)):
            raise ValueError(f"Duplicate {name} selections are not allowed.")
    return checkpoints, preprocessors, decoders


def _assert_manifest_compatible(saved: dict[str, object], expected: dict[str, object]) -> None:
    if saved != expected:
        raise ValueError("Cannot resume because validation samples, checkpoint weights, or selected configurations differ.")


def _image_path(csv_path: Path, value: str) -> Path:
    raw = Path(value.replace("\\", "/"))
    candidates = (raw,) if raw.is_absolute() else (
        csv_path.parent / raw,
        # data/derived/<dataset>/lines/<split>.csv keeps its crops one level up.
        csv_path.parent.parent / raw,
        PROJECT_ROOT / raw,
        PROJECT_ROOT / "data" / "processed" / raw,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Validation image was not found: {value}")


def _format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _progress_message(
    *,
    checkpoint_index: int,
    checkpoint_total: int,
    checkpoint: str,
    preprocessing: str,
    decoder: str,
    sample_index: int,
    sample_total: int,
    config_elapsed: float,
    total_elapsed: float,
    estimated_remaining: float,
) -> str:
    return (
        f"checkpoint {checkpoint_index}/{checkpoint_total}={checkpoint} "
        f"preprocessing={preprocessing} decoder={decoder} "
        f"samples={sample_index}/{sample_total} "
        f"config_elapsed={_format_duration(config_elapsed)} "
        f"total_elapsed={_format_duration(total_elapsed)} "
        f"estimated_remaining={_format_duration(estimated_remaining)}"
    )


def _atomic_write_json(path: Path, value: object) -> None:
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary_path.replace(path)


def _persist_configuration(
    output_dir: Path,
    summary_rows: list[dict[str, object]],
    summary: dict[str, object],
    prediction_rows: list[dict[str, str]],
) -> None:
    """Atomically save one finished CSV, then commit it to the summary."""
    result_name = (
        f"{summary['checkpoint']}__{summary['preprocessing']}__{summary['decoder']}.csv"
    )
    result_path = output_dir / result_name
    temporary_path = result_path.with_name(result_path.name + ".tmp")
    with temporary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(prediction_rows[0]))
        writer.writeheader()
        writer.writerows(prediction_rows)
    temporary_path.replace(result_path)

    summary_rows.append(summary)
    _atomic_write_json(output_dir / "summary.json", summary_rows)


def _sample_signature(rows: list[dict[str, str]]) -> str:
    payload = [
        (row.get("line_id", ""), row.get("image_path", ""), row.get("text", ""))
        for row in rows
    ]
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _checkpoint_signature(checkpoint_paths: dict[str, Path]) -> dict[str, dict[str, object]]:
    result: dict[str, dict[str, object]] = {}
    for name, path in checkpoint_paths.items():
        weights = path / "model.safetensors"
        if not weights.is_file():
            raise FileNotFoundError(f"Expected local model weights at {weights}")
        stat = weights.stat()
        digest = hashlib.sha256()
        with weights.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        result[name] = {
            "path": str(path.resolve()),
            "weight_size": stat.st_size,
            "weight_mtime_ns": stat.st_mtime_ns,
            "weight_sha256": digest.hexdigest(),
            # Phase 2 checkpoints: label format and the preprocessing TrOCRInference applies itself.
            "recipe": read_recipe(path),
        }
    return result


def _read_completed(
    output_dir: Path,
    rows: list[dict[str, str]],
    expected_configurations: set[tuple[str, str, str]],
) -> list[dict[str, object]]:
    summary_path = output_dir / "summary.json"
    if not summary_path.is_file():
        return []
    summaries = json.loads(summary_path.read_text(encoding="utf-8"))
    expected_line_ids = [row.get("line_id", "") for row in rows]
    seen: set[tuple[str, str, str]] = set()
    for entry in summaries:
        key = (entry["checkpoint"], entry["preprocessing"], entry["decoder"])
        if key not in expected_configurations or key in seen:
            raise ValueError(f"Unexpected or duplicate completed configuration in {summary_path}: {key}")
        result_path = output_dir / f"{key[0]}__{key[1]}__{key[2]}.csv"
        if not result_path.is_file():
            raise ValueError(f"Summary entry has no prediction CSV: {result_path}")
        with result_path.open(newline="", encoding="utf-8") as handle:
            saved_line_ids = [row["line_id"] for row in csv.DictReader(handle)]
        if saved_line_ids != expected_line_ids or entry["sample_count"] != len(rows):
            raise ValueError(f"Completed result does not match this run's exact samples: {result_path}")
        seen.add(key)
    return summaries


def _partial_path(output_dir: Path, key: tuple[str, str, str]) -> Path:
    return output_dir / f"{key[0]}__{key[1]}__{key[2]}.partial.jsonl"


def _load_partial_predictions(
    output_dir: Path,
    rows: list[dict[str, str]],
    configurations: set[tuple[str, str, str]],
) -> dict[tuple[str, str, str], list[dict[str, str]]]:
    """Load validated JSONL prefixes and discard a torn final record if present."""
    expected_ids = [row.get("line_id", "") for row in rows]
    expected_references = [row.get("text", "") for row in rows]
    loaded: dict[tuple[str, str, str], list[dict[str, str]]] = {}
    for key in configurations:
        path = _partial_path(output_dir, key)
        if not path.exists():
            loaded[key] = []
            continue
        raw_lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        valid_lines: list[str] = []
        predictions: list[dict[str, str]] = []
        for line_index, line in enumerate(raw_lines):
            try:
                prediction = json.loads(line)
            except json.JSONDecodeError:
                if line_index != len(raw_lines) - 1:
                    raise ValueError(f"Partial result contains a malformed non-final record: {path}")
                break
            index = len(predictions)
            if index >= len(rows):
                raise ValueError(f"Partial result has more samples than this run: {path}")
            if (prediction.get("line_id") != expected_ids[index]
                    or prediction.get("reference") != expected_references[index]):
                raise ValueError(f"Partial result does not match validation sample order: {path}")
            predictions.append(prediction)
            valid_lines.append(line if line.endswith("\n") else line + "\n")
        # Replace the journal atomically with its valid prefix if its final record was torn.
        if len(valid_lines) != len(raw_lines) or (raw_lines and not raw_lines[-1].endswith("\n")):
            temporary_path = path.with_name(path.name + ".tmp")
            temporary_path.write_text("".join(valid_lines), encoding="utf-8")
            temporary_path.replace(path)
        loaded[key] = predictions
    return loaded


def _append_partial_prediction(path: Path, prediction: dict[str, str]) -> None:
    """Append and flush one complete prediction record for interruption recovery."""
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(prediction, ensure_ascii=False) + "\n")
        handle.flush()


def _complete_configuration(
    output_dir: Path,
    summaries: list[dict[str, object]],
    key: tuple[str, str, str],
    rows: list[dict[str, str]],
    prediction_rows: list[dict[str, str]],
    is_full_split: bool,
    split_label: str = "validation",
) -> dict[str, object]:
    checkpoint_name, preprocessing, decoder_name = key
    predictions = [item["prediction"] for item in prediction_rows]
    references = [str(item.get("text") or "") for item in rows]
    cer, wer = compute_cer_wer(references, predictions)
    strict_cer, strict_wer = compute_cer_wer(references, predictions, strict=True)
    no_punct_cer, no_punct_wer = compute_cer_wer(references, predictions, ignore_punctuation=True)
    sample_count = len(predictions)
    decoder_options = DECODERS[decoder_name]
    summary: dict[str, object] = {
        "checkpoint": checkpoint_name,
        "split": split_label,
        "sample_count": sample_count,
        "is_full_split": is_full_split,
        "preprocessing": preprocessing,
        "decoder": decoder_name,
        **decoder_options,
        "cer": cer,
        "wer": wer,
        "strict_cer": strict_cer,
        "strict_wer": strict_wer,
        "no_punct_cer": no_punct_cer,
        "no_punct_wer": no_punct_wer,
        "empty_output_rate": sum(not item.strip() for item in predictions) / sample_count,
        "repeated_phrase_rate": sum(bool(REPEATED_PHRASE.search(item)) for item in predictions) / sample_count,
    }
    if prediction_rows and "nbest" in prediction_rows[0]:
        nbest_path = output_dir / f"{checkpoint_name}__{preprocessing}__{decoder_name}.nbest.jsonl"
        temporary_path = nbest_path.with_name(nbest_path.name + ".tmp")
        with temporary_path.open("w", encoding="utf-8", newline="\n") as handle:
            for item in prediction_rows:
                handle.write(json.dumps({key: item[key] for key in ("line_id", "reference", "nbest")}, ensure_ascii=False) + "\n")
        temporary_path.replace(nbest_path)
        prediction_rows = [{key: value for key, value in item.items() if key != "nbest"} for item in prediction_rows]
    _persist_configuration(output_dir, summaries, summary, prediction_rows)
    _partial_path(output_dir, key).unlink(missing_ok=True)
    return summary


def is_sealed_dataset_csv(path: Path) -> bool:
    """Whether a --dataset-csv names a frozen benchmark's test split.

    Every split CSV in this project is named after its split, so a stem of
    ``test`` is the test split - IAM's or a derived benchmark's such as
    school_notebooks (CLAUDE.md hard rule 1 seals both). Deliberately
    conservative: it would rather ask for --final-test-run than let a test
    split be read by accident.
    """
    return path.stem.lower() == "test"


def _check_sealed_split(args: argparse.Namespace) -> None:
    """A sealed test split is read once, on request, with nothing left to decide.

    Two ways in: ``--split test`` (IAM) and ``--dataset-csv .../test.csv`` (a
    derived benchmark). Both need --final-test-run; the second was unguarded
    until 2026-12-11.
    """
    if args.split == "test" and args.dataset_csv is not None:
        raise SystemExit("--split test and --dataset-csv name two different splits; pass only one.")

    sealed_csv = args.dataset_csv is not None and is_sealed_dataset_csv(args.dataset_csv)
    if args.split != "test" and not sealed_csv:
        return

    what = "the sealed IAM test split" if args.split == "test" else f"a sealed test split ({args.dataset_csv})"
    if not (args.final_test_run or "").strip():
        raise SystemExit(
            f"this run reads {what}. It is read once, at the end, only when the "
            "user asks for it, with the configuration already chosen on validation. Pass "
            "--final-test-run \"<who asked and why>\" to record that."
        )
    if args.limit is not None:
        raise SystemExit("--limit on a test split would spend the one reading on a partial result.")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    _check_sealed_split(args)
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive.")
    if args.progress_every < 1:
        raise ValueError("--progress-every must be positive.")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive.")
    if args.nbest is not None and (args.nbest < 1 or any(DECODERS[name]["num_beams"] < args.nbest for name in args.decoders or DECODERS)):
        raise ValueError("--nbest must be positive and no larger than every selected decoder's num_beams.")
    checkpoint_paths = {
        "best_model": PROJECT_ROOT / "outputs" / "checkpoints" / "best_model",
        "latest_checkpoint": PROJECT_ROOT / "outputs" / "checkpoints" / "latest_checkpoint",
    }
    # The old latest_checkpoint was deleted (2026-10-27); only offer directories that exist.
    checkpoint_paths = {name: path for name, path in checkpoint_paths.items() if path.is_dir()}
    if args.candidate_checkpoint is not None:
        candidate_path = args.candidate_checkpoint.expanduser().resolve()
        if candidate_path in checkpoint_paths.values():
            raise ValueError("Candidate checkpoint duplicates one of the default checkpoints.")
        checkpoint_paths["candidate"] = candidate_path
    selected_checkpoints, selected_preprocessors, selected_decoders = _selected_names(args, set(checkpoint_paths))
    if args.validate_config:
        print(json.dumps({
            "split": args.dataset_name or args.split,
            "checkpoints": selected_checkpoints,
            "preprocessors": selected_preprocessors,
            "decoders": selected_decoders,
            "limit": args.limit,
            "resume": args.resume,
        }, indent=2))
        return

    output_dir = args.output_dir.resolve()
    if args.dataset_csv is not None:
        split_path = args.dataset_csv.resolve()
        if not split_path.is_file():
            raise FileNotFoundError(f"Dataset CSV not found: {split_path}")
        split_label = args.dataset_name or f"{split_path.parent.parent.name}/{split_path.stem}"
        # Each derived dataset records its own split discipline in its manifest.
        split_writer_counts = f"not checked here for {split_label}; see its split_manifest.json"
    else:
        split_path = PROJECT_ROOT / "data" / "processed" / f"{args.split}.csv"
        split_label = args.split
        split_writer_counts = validate_writer_independent_splits(split_path.parent)
    with split_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if args.limit is not None:
        rows = rows[: args.limit]
    if not rows:
        raise ValueError(f"No samples found in {split_path}")

    selected_checkpoint_paths = {name: checkpoint_paths[name] for name in selected_checkpoints}
    checkpoint_metadata = _checkpoint_signature(selected_checkpoint_paths)

    run_manifest = {
        "split": split_label,
        "sample_count": len(rows),
        "is_full_split": args.limit is None,
        "final_test_run": args.final_test_run,
        "limit": args.limit,
        "sample_signature": _sample_signature(rows),
        "checkpoints": checkpoint_metadata,
        "preprocessors": selected_preprocessors,
        "decoders": {name: DECODERS[name] for name in selected_decoders},
        "nbest": args.nbest,
    }
    manifest_path = output_dir / "run_manifest.json"
    if output_dir.exists():
        if not args.resume:
            raise FileExistsError(f"Refusing to overwrite evaluation output: {output_dir}. Use --resume only for the exact same run.")
        if not manifest_path.is_file():
            raise ValueError(f"Cannot resume: run manifest is missing from {output_dir}")
        saved_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        _assert_manifest_compatible(saved_manifest, run_manifest)
    else:
        if args.resume:
            raise FileNotFoundError(f"Cannot resume because the output directory does not exist: {output_dir}")
        output_dir.mkdir(parents=True)
        _atomic_write_json(manifest_path, run_manifest)
        _atomic_write_json(output_dir / "summary.json", [])

    all_configurations = {
        (checkpoint_name, preprocessing, decoder_name)
        for checkpoint_name in selected_checkpoints
        for preprocessing in selected_preprocessors
        for decoder_name in selected_decoders
    }
    summaries = _read_completed(output_dir, rows, all_configurations)
    completed_configurations = {
        (str(row["checkpoint"]), str(row["preprocessing"]), str(row["decoder"]))
        for row in summaries
    }
    remaining_configurations = all_configurations - completed_configurations
    partial_predictions = _load_partial_predictions(output_dir, rows, remaining_configurations)
    for key in sorted(remaining_configurations):
        if len(partial_predictions[key]) == len(rows):
            summary = _complete_configuration(
                output_dir, summaries, key, rows, partial_predictions[key], args.limit is None, split_label
            )
            print(
                f"Completed {key[0]}/{key[1]}/{key[2]}: CER={summary['cer']:.4f} "
                f"WER={summary['wer']:.4f} (recovered from saved samples)"
            )
    remaining_configurations -= {
        (str(item["checkpoint"]), str(item["preprocessing"]), str(item["decoder"]))
        for item in summaries
    }
    total_jobs = sum(len(rows) - len(partial_predictions[key]) for key in remaining_configurations)
    if not total_jobs:
        print(f"All {len(all_configurations)} configurations are already complete in {output_dir}")
        return

    print(f"Writer-independent split check: {split_writer_counts}")
    print(
        f"Evaluating {len(rows)} {split_label} samples across "
        f"{len(remaining_configurations)} remaining configurations; "
        f"completed configurations will be checkpointed to {output_dir}"
    )
    from src.inference.trocr_inference import TrOCRInference

    started_at = time.monotonic()
    completed_jobs = 0
    checkpoint_total = len(selected_checkpoint_paths)
    for checkpoint_index, (checkpoint_name, checkpoint_path) in enumerate(selected_checkpoint_paths.items(), start=1):
        checkpoint_configurations = {
            key for key in remaining_configurations if key[0] == checkpoint_name
        }
        if not checkpoint_configurations:
            continue
        print(f"Loading checkpoint {checkpoint_index}/{checkpoint_total}: {checkpoint_name} ({checkpoint_path})")
        inference = TrOCRInference(
            checkpoint_path,
            device=args.device,
            local_files_only=True,
        )
        config_predictions = {key: partial_predictions[key] for key in checkpoint_configurations}
        config_started: dict[tuple[str, str, str], float] = {}

        for key in sorted(checkpoint_configurations):
            _, preprocessing, decoder_name = key
            start_index = len(config_predictions[key])
            if start_index == len(rows):
                continue
            config_started.setdefault(key, time.monotonic())
            decoder_options = DECODERS[decoder_name]
            for batch_start in range(start_index, len(rows), args.batch_size):
                batch_rows = rows[batch_start:batch_start + args.batch_size]
                batch_images: list[Image.Image] = []
                for row in batch_rows:
                    with Image.open(_image_path(split_path, row["image_path"])) as source:
                        batch_images.append(_prepare(source, preprocessing))
                if args.nbest is None:
                    nbest_lists = None
                    predictions = inference.predict_images(batch_images, batch_size=args.batch_size, **decoder_options)
                else:
                    nbest_lists = inference.predict_nbest(batch_images, num_hypotheses=args.nbest, batch_size=args.batch_size, **decoder_options)
                    predictions = [str(hypotheses[0]["text"]) for hypotheses in nbest_lists]
                if len(predictions) != len(batch_rows):
                    raise RuntimeError("Batch inference returned a different number of predictions than input rows.")
                for index, (row, prediction) in enumerate(zip(batch_rows, predictions)):
                    record = {
                        "line_id": row.get("line_id", ""),
                        "reference": str(row["text"] or ""),
                        "prediction": prediction,
                        "empty": str(not prediction.strip()),
                        "repeated_phrase": str(bool(REPEATED_PHRASE.search(prediction))),
                    }
                    if nbest_lists is not None:
                        record["nbest"] = nbest_lists[index]
                    config_predictions[key].append(record)
                    _append_partial_prediction(_partial_path(output_dir, key), record)
                    completed_jobs += 1
                sample_index = batch_start + len(batch_rows)
                elapsed = time.monotonic() - started_at
                average_job_seconds = elapsed / max(1, completed_jobs)
                remaining = average_job_seconds * (total_jobs - completed_jobs)
                if sample_index % args.progress_every < len(batch_rows) or sample_index == len(rows):
                    print(
                        _progress_message(
                            checkpoint_index=checkpoint_index,
                            checkpoint_total=checkpoint_total,
                            checkpoint=checkpoint_name,
                            preprocessing=preprocessing,
                            decoder=decoder_name,
                            sample_index=sample_index,
                            sample_total=len(rows),
                            config_elapsed=time.monotonic() - config_started[key],
                            total_elapsed=elapsed,
                            estimated_remaining=remaining,
                        )
                    )
            summary = _complete_configuration(
                output_dir, summaries, key, rows, config_predictions[key], args.limit is None, split_label
            )
            print(
                f"Completed {checkpoint_name}/{preprocessing}/{decoder_name}: "
                f"CER={summary['cer']:.4f} WER={summary['wer']:.4f} "
                f"empty={summary['empty_output_rate']:.2%} "
                f"repeated={summary['repeated_phrase_rate']:.2%}"
            )
        del inference

    print(f"Wrote {len(summaries)} comparable configurations for {len(rows)} {split_label} lines to {output_dir}")


if __name__ == "__main__":
    main()
