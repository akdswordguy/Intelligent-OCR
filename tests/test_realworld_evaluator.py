"""Unit tests for scripts/evaluate_realworld.py helpers."""

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_realworld import (
    _char_edit_distance,
    align_lines,
    gt_crop_paths,
    line_metrics,
    load_gt_lines,
    rescoring_changes,
)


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


class TestGtCropPaths(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def _page(self, name, filenames):
        page_dir = self.root / name
        page_dir.mkdir(parents=True)
        for filename in filenames:
            (page_dir / filename).write_bytes(b"")
        return page_dir

    def test_crops_are_returned_in_filename_order(self):
        self._page("bio1", ["0003.png", "0001.png", "0002.png"])
        paths = gt_crop_paths(self.root, "bio1", 3)
        self.assertEqual([p.name for p in paths], ["0001.png", "0002.png", "0003.png"])

    def test_jpeg_crops_are_accepted(self):
        self._page("bio1", ["0001.jpg", "0002.jpeg"])
        self.assertEqual(len(gt_crop_paths(self.root, "bio1", 2)), 2)

    def test_non_image_files_are_ignored(self):
        self._page("bio1", ["0001.png", "notes.txt"])
        self.assertEqual([p.name for p in gt_crop_paths(self.root, "bio1", 1)], ["0001.png"])

    def test_missing_page_directory_is_an_error(self):
        with self.assertRaises(SystemExit):
            gt_crop_paths(self.root, "absent", 3)

    def test_crop_count_must_equal_the_ground_truth_line_count(self):
        # Pairing crops with transcript lines is positional, so a mismatch
        # would silently score the wrong pairs.
        self._page("bio1", ["0001.png", "0002.png"])
        with self.assertRaises(SystemExit):
            gt_crop_paths(self.root, "bio1", 3)


class TestLoadGtLines(unittest.TestCase):
    def test_skips_comments_and_blanks(self, tmp_path=None):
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


class TestLineMetrics(unittest.TestCase):
    """line_metrics must give the same counts the evaluator used to compute inline."""

    def test_a_perfect_page(self):
        result = line_metrics(["one two", "three four"], ["one two", "three four"])
        self.assertEqual((result["matched_lines"], result["missed_lines"], result["extra_lines"]), (2, 0, 0))
        self.assertEqual((result["recog_cer"], result["e2e_wer"]), (0.0, 0.0))

    def test_a_missed_line_counts_as_deletions_end_to_end(self):
        result = line_metrics(["one two", "three four"], ["one two"])
        self.assertEqual((result["matched_lines"], result["missed_lines"]), (1, 1))
        self.assertEqual(result["recog_wer"], 0.0)       # the matched line is perfect
        self.assertEqual(result["e2e_wer"], 0.5)         # two of four words are gone

    def test_an_extra_line_is_reported(self):
        result = line_metrics(["one two"], ["one two", "noise"])
        self.assertEqual((result["matched_lines"], result["extra_lines"]), (1, 1))


class TestRescoringChanges(unittest.TestCase):
    """Rescoring is only worth keeping if it changes more lines for the better than for the worse."""

    @staticmethod
    def alignment(pairs):
        return [(action, gt, det) for action, gt, det in pairs]

    def test_an_improved_line_counts_as_better(self):
        alignment = self.alignment([("match", "the cat sat", "the cot sat")])
        changes = rescoring_changes(alignment, ["the cot sat"], ["the cat sat"])
        self.assertEqual(changes, {"changed_lines": 1, "better_wer": 1, "worse_wer": 0,
                                   "better_cer": 1, "worse_cer": 0})

    def test_a_damaged_line_counts_as_worse(self):
        alignment = self.alignment([("match", "the cat sat", "the cat sat")])
        changes = rescoring_changes(alignment, ["the cat sat"], ["the cat set"])
        self.assertEqual(changes["worse_wer"], 1)
        self.assertEqual(changes["better_wer"], 0)

    def test_an_unchanged_line_is_not_counted(self):
        alignment = self.alignment([("match", "the cat sat", "the cat sat")])
        self.assertEqual(rescoring_changes(alignment, ["the cat sat"], ["the cat sat"])["changed_lines"], 0)

    def test_a_real_but_wrong_word_costs_characters_without_helping_words(self):
        """The LM's typical trade, and the reason CER is reported next to WER."""
        alignment = self.alignment([("match", "the mat", "the mta")])
        changes = rescoring_changes(alignment, ["the mta"], ["the matter"])
        self.assertEqual(changes["better_wer"], 0)
        self.assertEqual(changes["worse_cer"], 1)

    def test_detected_line_indices_skip_missed_ground_truth_lines(self):
        """A missed GT line consumes no detected line, so later lines must not shift."""
        alignment = self.alignment([("miss", "first line", ""), ("match", "second line", "second lime")])
        changes = rescoring_changes(alignment, ["second lime"], ["second line"])
        self.assertEqual(changes["better_wer"], 1)

    def test_a_changed_line_the_raw_run_left_unmatched_is_only_counted_as_changed(self):
        alignment = self.alignment([("extra", "", "noise")])
        changes = rescoring_changes(alignment, ["noise"], ["noises"])
        self.assertEqual(changes, {"changed_lines": 1, "better_wer": 0, "worse_wer": 0,
                                   "better_cer": 0, "worse_cer": 0})
