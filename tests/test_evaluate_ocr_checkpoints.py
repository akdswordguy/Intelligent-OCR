"""Unit coverage for evaluation progress and incremental result persistence."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.evaluate_ocr_checkpoints import (
    _assert_manifest_compatible,
    _load_partial_predictions,
    _read_completed,
    _partial_path,
    _persist_configuration,
    _progress_message,
    _selected_names,
    parse_args,
)


class EvaluationCheckpointTests(unittest.TestCase):
    def test_configuration_filters_select_only_requested_options(self) -> None:
        args = parse_args([
            "--checkpoints", "latest_checkpoint",
            "--preprocessors", "autocontrast_grayscale",
            "--decoders", "beam4_penalty",
        ])

        self.assertEqual(
            _selected_names(args, {"best_model", "latest_checkpoint"}),
            (["latest_checkpoint"], ["autocontrast_grayscale"], ["beam4_penalty"]),
        )
        self.assertEqual(args.limit, None)

        default_args = parse_args([])
        self.assertEqual(
            _selected_names(default_args, {"best_model", "latest_checkpoint"}),
            (["best_model", "latest_checkpoint"], ["native", "autocontrast_grayscale"], ["greedy", "beam4", "beam4_penalty", "beam4_penalty_norepeat3"]),
        )

    def test_resume_manifest_requires_exact_compatibility(self) -> None:
        manifest = {
            "split": "validation",
            "sample_signature": "abc",
            "checkpoints": {"latest_checkpoint": {"weight_size": 10}},
            "preprocessors": ["autocontrast_grayscale"],
            "decoders": {"beam4_penalty": {"num_beams": 4}},
        }
        _assert_manifest_compatible(dict(manifest), manifest)
        for incompatible in (
            dict(manifest, sample_signature="different"),
            dict(manifest, preprocessors=["native"]),
            dict(manifest, checkpoints={"latest_checkpoint": {"weight_size": 11}}),
        ):
            with self.subTest(incompatible=incompatible), self.assertRaisesRegex(ValueError, "Cannot resume"):
                _assert_manifest_compatible(manifest, incompatible)

    def test_partial_predictions_resume_from_matching_sample_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            key = ("latest_checkpoint", "autocontrast_grayscale", "beam4_penalty")
            prediction = {"line_id": "line-1", "reference": "Hello", "prediction": "Hello"}
            _partial_path(output_dir, key).write_text(json.dumps(prediction) + "\n", encoding="utf-8")
            rows = [
                {"line_id": "line-1", "text": "Hello"},
                {"line_id": "line-2", "text": "World"},
            ]

            loaded = _load_partial_predictions(output_dir, rows, {key})

            self.assertEqual(loaded[key], [prediction])

    def test_progress_message_reports_configuration_samples_and_time(self) -> None:
        message = _progress_message(
            checkpoint_index=1,
            checkpoint_total=2,
            checkpoint="best_model",
            preprocessing="native",
            decoder="beam4",
            sample_index=25,
            sample_total=2078,
            config_elapsed=12,
            total_elapsed=90,
            estimated_remaining=300,
        )

        for expected in (
            "checkpoint 1/2=best_model",
            "preprocessing=native",
            "decoder=beam4",
            "samples=25/2078",
            "config_elapsed=00:00:12",
            "total_elapsed=00:01:30",
            "estimated_remaining=00:05:00",
        ):
            self.assertIn(expected, message)

    def test_each_configuration_is_persisted_without_replacing_prior_results(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            summaries: list[dict[str, object]] = []
            predictions = [
                {"line_id": "line-1", "reference": "Hello", "prediction": "Hello"},
                {"line_id": "line-2", "reference": "World", "prediction": "World"},
            ]

            for decoder in ("greedy", "beam4"):
                _persist_configuration(
                    output_dir,
                    summaries,
                    {"checkpoint": "best_model", "preprocessing": "native", "decoder": decoder, "sample_count": 2},
                    predictions,
                )

            saved_summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual([item["decoder"] for item in saved_summary], ["greedy", "beam4"])
            for decoder in ("greedy", "beam4"):
                with (output_dir / f"best_model__native__{decoder}.csv").open(newline="", encoding="utf-8") as handle:
                    self.assertEqual([row["line_id"] for row in csv.DictReader(handle)], ["line-1", "line-2"])

    def test_completed_configuration_is_skipped_when_another_configuration_remains(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            rows = [{"line_id": "line-1", "text": "Hello"}]
            predictions = [{"line_id": "line-1", "reference": "Hello", "prediction": "Hello"}]
            summaries: list[dict[str, object]] = []
            _persist_configuration(
                output_dir,
                summaries,
                {"checkpoint": "best_model", "preprocessing": "native", "decoder": "beam4", "sample_count": 1},
                predictions,
            )

            configurations = {
                ("best_model", "native", "beam4"),
                ("latest_checkpoint", "native", "beam4"),
            }
            completed = _read_completed(output_dir, rows, configurations)

            self.assertEqual(
                {(item["checkpoint"], item["preprocessing"], item["decoder"]) for item in completed},
                {("best_model", "native", "beam4")},
            )


if __name__ == "__main__":
    unittest.main()
