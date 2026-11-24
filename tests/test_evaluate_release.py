"""Unit coverage for the release evaluation runner (no model is loaded)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.evaluate_release import (
    GROUND_TRUTH_DIR, line_metrics, page_metrics, parse_args, resolve_checkpoints, user_pages,
)


class ArgumentTests(unittest.TestCase):
    def test_checkpoints_need_name_and_path(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            self.assertEqual(resolve_checkpoints([f"v4={directory}"]), {"v4": directory.resolve()})
            with self.assertRaises(SystemExit):
                resolve_checkpoints([str(directory)])  # no NAME=
            with self.assertRaises(SystemExit):
                resolve_checkpoints([f"v4={directory / 'missing'}"])

    def test_defaults(self) -> None:
        args = parse_args(["--checkpoint", "v4=.", "--output-dir", "out"])
        self.assertEqual(args.decoder, "beam4_suppress")
        self.assertIsNone(args.limit)
        self.assertEqual(tuple(args.skip), ())


class SummaryReadingTests(unittest.TestCase):
    def test_line_metrics_picks_the_matching_configuration(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "summary.json"
            path.write_text(json.dumps([
                {"decoder": "greedy", "preprocessing": "autocontrast_grayscale", "cer": 0.9},
                {"decoder": "beam4_suppress", "preprocessing": "native", "cer": 0.5},
                {"decoder": "beam4_suppress", "preprocessing": "autocontrast_grayscale", "cer": 0.031, "wer": 0.079},
            ]), encoding="utf-8")
            entry = line_metrics(path, "beam4_suppress")
            self.assertEqual((entry["cer"], entry["wer"]), (0.031, 0.079))
            self.assertEqual(line_metrics(path, "beam8_suppress"), {})
            self.assertEqual(line_metrics(Path(name) / "absent.json", "beam4_suppress"), {})

    def test_page_metrics_reads_the_aggregate(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "summary.json"
            path.write_text(json.dumps({"pages": 7, "aggregate": {"e2e_cer": 0.41}}), encoding="utf-8")
            self.assertEqual(page_metrics(path), {"e2e_cer": 0.41})
            self.assertEqual(page_metrics(Path(name) / "absent.json"), {})


@unittest.skipUnless(GROUND_TRUTH_DIR.is_dir(), "the user's ground-truth pages are not available")
class PageDiscoveryTests(unittest.TestCase):
    def test_every_transcript_is_paired_with_its_image(self) -> None:
        pages = user_pages()
        names = {name for name, _, _ in pages}
        transcripts = {path.stem for path in GROUND_TRUTH_DIR.glob("*.txt")}
        self.assertEqual(names, transcripts, "a transcript lost its page image")
        for _, image, gt_path in pages:
            self.assertTrue(image.is_file())
            self.assertTrue(gt_path.is_file())


if __name__ == "__main__":
    unittest.main()
