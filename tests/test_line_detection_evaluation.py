"""Geometry tests for IAM detection evaluation; do not invoke the evaluator here."""

from __future__ import annotations

import unittest

from scripts.evaluate_line_detection import _iou, _match


class DetectionEvaluationTests(unittest.TestCase):
    def test_iou_of_identical_boxes_is_one(self) -> None:
        self.assertEqual(_iou((0, 0, 100, 20), (0, 0, 100, 20)), 1.0)

    def test_matching_maximizes_one_to_one_matches(self) -> None:
        truth = [
            ("line-a", (0, 0, 100, 20)),
            ("line-b", (10, 0, 110, 20)),
        ]
        detected = [
            (5, 0, 105, 20),
            (0, 0, 60, 20),
        ]

        matched, missed, false = _match(detected, truth, 0.5)

        self.assertEqual(matched, 2)
        self.assertEqual(missed, [])
        self.assertEqual(false, [])


if __name__ == "__main__":
    unittest.main()
