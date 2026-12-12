"""The contract between the app and its reader child process."""

from __future__ import annotations

import json
import sys
import unittest
from dataclasses import fields
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app_qt.line_json import line_from_dict, line_to_dict  # noqa: E402
from src.inference.word_confidence import LineConfidence, WordConfidence  # noqa: E402


def a_line() -> LineConfidence:
    return LineConfidence(
        text="done in refractory glaucoma",
        sequence_score=-0.214,
        words=(
            WordConfidence("done", 0.91, 0.95, (0, 4), ("dome",), False),
            WordConfidence("in", 0.42, 0.50, (5, 7), ("in", "is"), True),
        ),
        beam_texts=("done in refractory glaucoma", "dome in refractory glaucoma"),
    )


class RoundTripTests(unittest.TestCase):
    def test_a_line_survives_json_unchanged(self) -> None:
        line = a_line()
        back = line_from_dict(json.loads(json.dumps(line_to_dict(line))))
        self.assertEqual(back, line)

    def test_tuples_come_back_as_tuples(self) -> None:
        # The review code slices and compares these; a list would compare
        # unequal to the same data and quietly change behaviour.
        back = line_from_dict(json.loads(json.dumps(line_to_dict(a_line()))))
        self.assertIsInstance(back.words, tuple)
        self.assertIsInstance(back.beam_texts, tuple)
        self.assertIsInstance(back.words[0].alternatives, tuple)
        self.assertIsInstance(back.words[0].char_span, tuple)

    def test_nothing_is_carried_for_a_line_that_has_no_confidence(self) -> None:
        self.assertIsNone(line_to_dict(None))
        self.assertIsNone(line_from_dict(None))

    def test_every_field_is_carried(self) -> None:
        # A field added to either dataclass and forgotten here would be lost
        # silently, and only in a packaged build.
        carried = set(line_to_dict(a_line()))
        self.assertEqual(carried, {field.name for field in fields(LineConfidence)})
        word = line_to_dict(a_line())["words"][0]
        self.assertEqual(set(word), {field.name for field in fields(WordConfidence)})


if __name__ == "__main__":
    unittest.main()
