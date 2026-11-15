"""Unit tests for scripts/evaluate_realworld.py helpers."""

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_realworld import _char_edit_distance, align_lines, load_gt_lines


class TestCharEditDistance(unittest.TestCase):
    def test_identical(self):
        self.assertEqual(_char_edit_distance("hello", "hello"), 0)

    def test_empty(self):
        self.assertEqual(_char_edit_distance("", "abc"), 3)
        self.assertEqual(_char_edit_distance("abc", ""), 3)

    def test_substitution(self):
        self.assertEqual(_char_edit_distance("cat", "bat"), 1)

    def test_insertion(self):
        self.assertEqual(_char_edit_distance("ac", "abc"), 1)

    def test_deletion(self):
        self.assertEqual(_char_edit_distance("abc", "ac"), 1)


class TestAlignLines(unittest.TestCase):
    def test_perfect_match(self):
        gt = ["hello world", "foo bar"]
        det = ["hello world", "foo bar"]
        alignment = align_lines(gt, det)
        actions = [a for a, _, _ in alignment]
        self.assertEqual(actions, ["match", "match"])

    def test_all_missed(self):
        gt = ["line one", "line two"]
        det = []
        alignment = align_lines(gt, det)
        actions = [a for a, _, _ in alignment]
        self.assertEqual(set(actions), {"miss"})
        self.assertEqual(len(alignment), 2)

    def test_all_extra(self):
        gt = []
        det = ["spurious one", "spurious two"]
        alignment = align_lines(gt, det)
        actions = [a for a, _, _ in alignment]
        self.assertEqual(set(actions), {"extra"})
        self.assertEqual(len(alignment), 2)

    def test_one_missed_in_middle(self):
        # GT: A B C, det: A C  → B should be "miss", A and C "match"
        gt = ["alpha", "beta", "gamma"]
        det = ["alpha", "gamma"]
        alignment = align_lines(gt, det)
        actions = [a for a, _, _ in alignment]
        self.assertIn("miss", actions)
        self.assertEqual(actions.count("match"), 2)

    def test_extra_line_at_end(self):
        gt = ["alpha"]
        det = ["alpha", "extra noise"]
        alignment = align_lines(gt, det)
        actions = [a for a, _, _ in alignment]
        self.assertIn("extra", actions)
        self.assertIn("match", actions)

    def test_order_preserved(self):
        # Alignment must be in reading order (no cross-overs).
        gt = ["first", "second", "third"]
        det = ["first", "SECOND", "third"]
        alignment = align_lines(gt, det)
        gt_seen = [g for a, g, _ in alignment if a == "match"]
        self.assertEqual(gt_seen, ["first", "second", "third"])

    def test_case_insensitive_cost(self):
        # "Hello" vs "hello" should have zero normalized cost → they match.
        gt = ["Hello World"]
        det = ["hello world"]
        alignment = align_lines(gt, det)
        self.assertEqual(len(alignment), 1)
        self.assertEqual(alignment[0][0], "match")

    def test_empty_inputs(self):
        self.assertEqual(align_lines([], []), [])


class TestLoadGtLines(unittest.TestCase):
    def test_skips_comments_and_blanks(self, tmp_path=None):
        import tempfile
        content = "# This is a comment\n\nFirst line\nSecond line\n"
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", encoding="utf-8", delete=False
        ) as fh:
            fh.write(content)
            path = Path(fh.name)
        try:
            lines = load_gt_lines(path)
        finally:
            path.unlink()
        self.assertEqual(lines, ["First line", "Second line"])


if __name__ == "__main__":
    unittest.main()
