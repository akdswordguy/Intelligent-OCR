"""Writer split integrity tests; these do not read project data manifests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.data.split_validation import validate_writer_independent_splits


class SplitValidationTests(unittest.TestCase):
    def test_disjoint_writer_ids_pass(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for split, writer in (("train", "w1"), ("validation", "w2"), ("test", "w3")):
                (root / f"{split}.csv").write_text(f"writer_id,line_id\n{writer},l1\n", encoding="utf-8")
            self.assertEqual(validate_writer_independent_splits(root), {"train": 1, "validation": 1, "test": 1})

    def test_shared_writer_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for split, writer in (("train", "w1"), ("validation", "w1"), ("test", "w3")):
                (root / f"{split}.csv").write_text(f"writer_id,line_id\n{writer},l1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Writer leakage"):
                validate_writer_independent_splits(root)


if __name__ == "__main__":
    unittest.main()
