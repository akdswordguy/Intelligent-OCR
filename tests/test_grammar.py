"""The confusion-set grammar pass (src/application/grammar.py)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from PIL import Image  # noqa: E402
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.application.grammar import (  # noqa: E402
    CONFUSION_INDEX, CONFUSION_SETS, GRAMMAR_SOURCE, GrammarChecker, GrammarSettings, _build_index,
)
from src.application.review import CLEAN, EXACT, ReviewWord, Suggestion, grammar_changes  # noqa: E402
from src.application.mvp_pipeline import DocumentPage, LineRegion, recognize_page  # noqa: E402
from src.inference.word_confidence import LineConfidence, WordConfidence  # noqa: E402
from src.lm.ngram import NGramLM, build  # noqa: E402

# Enough repetition that the LM has solid counts for the right readings.
CORPUS = [
    "there are many reasons to study",
    "there are many reasons to work",
    "the students left their books",
    "the students left their notes",
    "they have taken the early train",
    "the results were very clear",
] * 40


class ConfusionSetTests(unittest.TestCase):
    def test_every_member_maps_to_the_others(self) -> None:
        self.assertEqual(CONFUSION_INDEX["their"], ("there", "they're"))
        self.assertEqual(CONFUSION_INDEX["a"], ("an",))

    def test_groups_are_unioned_not_partitioned(self) -> None:
        """'were' is in both was/were and were/where/we're; it gets all of them."""
        self.assertEqual(CONFUSION_INDEX["were"], ("was", "we're", "where"))

    def test_the_index_is_order_independent(self) -> None:
        forwards = _build_index(CONFUSION_SETS)
        backwards = _build_index(tuple(reversed(CONFUSION_SETS)))
        self.assertEqual(forwards, backwards)

    def test_a_one_word_group_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _build_index((("lonely",),))

    def test_no_group_member_is_capitalised_or_a_name(self) -> None:
        """Proper nouns here would let the pass rewrite someone's name."""
        for group in CONFUSION_SETS:
            for word in group:
                self.assertEqual(word, word.lower(), f"{word!r} is not lower case")
                self.assertTrue(all(c.isalpha() or c == "'" for c in word), f"{word!r} has odd characters")


class CheckerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        build(CORPUS, Path(cls.tmp.name) / "lm", min_word_count=1, min_trigram_count=1, buckets=2)
        cls.lm = NGramLM(Path(cls.tmp.name) / "lm", mmap=False)
        # A low gain, so these tests exercise the mechanism rather than the
        # shipped threshold, which is tuned on a benchmark and moves.
        cls.checker = GrammarChecker(cls.lm, GrammarSettings(min_gain=0.5))

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_a_confused_word_is_proposed(self) -> None:
        found = self.checker.suggest_text("Their are many reasons to study")
        self.assertIn(0, found)
        self.assertEqual(found[0].proposed, "There")
        self.assertEqual(found[0].source, GRAMMAR_SOURCE)

    def test_the_case_of_the_written_word_is_kept(self) -> None:
        found = self.checker.suggest_text("Their are many reasons to study")
        self.assertTrue(found[0].proposed[0].isupper())

    def test_a_word_outside_every_confusion_set_is_never_touched(self) -> None:
        self.assertEqual(self.checker.alternatives_for("microsporangium"), ())
        self.assertNotIn(0, self.checker.suggest_text("microsporangium are many reasons"))

    def test_a_correct_word_is_left_alone(self) -> None:
        self.assertEqual(self.checker.suggest_text("there are many reasons to study"), {})

    def test_min_gain_blocks_a_weak_proposal(self) -> None:
        strict = self.checker.with_settings(min_gain=1e6)
        self.assertEqual(strict.suggest_text("Their are many reasons to study"), {})

    def test_punctuation_is_preserved(self) -> None:
        found = self.checker.suggest_text("the students left there books.")
        self.assertIn(3, found)
        self.assertEqual(found[3].proposed, "their")

    def test_corrected_text_applies_every_proposal(self) -> None:
        self.assertEqual(
            self.checker.corrected_text("Their are many reasons to study"),
            "There are many reasons to study",
        )

    def test_neighbouring_lines_supply_context(self) -> None:
        """A word at a line edge is judged with the next line's words."""
        alone = self.checker.suggest_words(["their"])
        with_context = self.checker.suggest_words(["their"], after=["are", "many", "reasons"])
        self.assertEqual(alone, {})
        self.assertIn(0, with_context)
        self.assertEqual(with_context[0].proposed, "there")

    def test_a_word_the_ocr_doubts_is_not_judged(self) -> None:
        """The pass asks "did the writer choose wrong?", which is unanswerable
        when we are not sure what the writer wrote."""
        words = ["Their", "are", "many", "reasons", "to", "study"]
        self.assertIn(0, self.checker.suggest_words(words))
        gated = self.checker.suggest_words(words, doubtful=[True, False, False, False, False, False])
        self.assertNotIn(0, gated)

    def test_the_gate_can_be_turned_off(self) -> None:
        ungated = self.checker.with_settings(skip_doubtful=False)
        words = ["Their", "are", "many", "reasons", "to", "study"]
        found = ungated.suggest_words(words, doubtful=[True, False, False, False, False, False])
        self.assertIn(0, found)

    def test_a_confident_word_is_still_judged_when_a_neighbour_is_doubtful(self) -> None:
        words = ["the", "students", "left", "there", "books"]
        found = self.checker.suggest_words(words, doubtful=[True, False, False, False, False])
        self.assertIn(3, found)
        self.assertEqual(found[3].proposed, "their")

    def test_suggest_line_takes_the_doubt_flags_from_the_line(self) -> None:
        from src.inference.word_confidence import LineConfidence, WordConfidence

        def word(text: str, doubtful: bool) -> WordConfidence:
            return WordConfidence(text, 0.9, 0.9, (0, 0), (), doubtful)

        confident = LineConfidence(
            "Their are many reasons", -0.3,
            tuple(word(w, False) for w in ("Their", "are", "many", "reasons")), (),
        )
        doubted = LineConfidence(
            "Their are many reasons", -0.3,
            (word("Their", True),) + tuple(word(w, False) for w in ("are", "many", "reasons")), (),
        )
        self.assertIn(0, self.checker.suggest_line(confident))
        self.assertNotIn(0, self.checker.suggest_line(doubted))

    def test_the_reason_names_both_words_and_the_gain(self) -> None:
        reason = self.checker.suggest_text("Their are many reasons to study")[0].reason
        # The written word keeps the writer's capitalisation in the reason: the
        # message is about the word on their page, not its dictionary form.
        self.assertIn("Their", reason)
        self.assertIn("there", reason)
        self.assertIn("nats", reason)


class ReviewIntegrationTests(unittest.TestCase):
    """A grammar proposal is a tracked change: the exact transcript never moves."""

    def _word(self) -> ReviewWord:
        return ReviewWord(
            line=0, index=0, raw="their", confidence=0.9,
            grammar=Suggestion(proposed="there", reason="confused", source=GRAMMAR_SOURCE),
        )

    def test_a_proposal_starts_pending_and_counts_as_an_issue(self) -> None:
        word = self._word()
        self.assertTrue(word.grammar_pending)
        self.assertTrue(word.is_issue)

    def test_the_exact_transcript_keeps_the_written_word(self) -> None:
        word = self._word()
        self.assertEqual(word.exact, "their")
        self.assertEqual(word.reading(EXACT), "their")

    def test_the_clean_copy_shows_the_proposal(self) -> None:
        word = self._word()
        self.assertEqual(word.clean, "there")
        self.assertEqual(word.reading(CLEAN), "there")

    def test_rejecting_restores_the_clean_copy(self) -> None:
        word = self._word()
        word.reject_grammar()
        self.assertEqual(word.clean, "their")
        self.assertEqual(word.exact, "their")
        self.assertFalse(word.grammar_pending)

    def test_accepting_changes_only_the_clean_copy(self) -> None:
        word = self._word()
        word.accept_grammar()
        self.assertEqual(word.clean, "there")
        self.assertEqual(word.exact, "their")

    def test_editing_the_word_drops_a_pending_proposal(self) -> None:
        word = self._word()
        word.edit("theirs")
        self.assertFalse(word.grammar_pending)
        self.assertEqual(word.clean, "theirs")
        self.assertIn("grammar_dropped", word.history)

    def test_spelling_wins_when_both_fire_on_one_word(self) -> None:
        word = ReviewWord(
            line=0, index=0, raw="thier", confidence=0.9,
            spelling=Suggestion(proposed="their", reason="misspelled", source="spelling"),
            grammar=Suggestion(proposed="there", reason="confused", source=GRAMMAR_SOURCE),
        )
        self.assertEqual(word.clean, "their")

    def test_changes_are_recorded_for_the_export(self) -> None:
        word = self._word()
        changes = grammar_changes([word])
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0]["exact"], "their")
        self.assertEqual(changes[0]["clean"], "there")
        self.assertTrue(changes[0]["applied"])


class EvaluationSetTests(unittest.TestCase):
    """The hand-built benchmark must stay well formed, or its numbers mean nothing."""

    @classmethod
    def setUpClass(cls) -> None:
        import csv
        path = PROJECT_ROOT / "benchmarks" / "grammar_confusion_v1.csv"
        with path.open(encoding="utf-8", newline="") as handle:
            cls.rows = list(csv.DictReader(handle))

    def test_written_and_corrected_align_word_for_word(self) -> None:
        for row in self.rows:
            self.assertEqual(
                len(row["written"].split()), len(row["corrected"].split()),
                f"{row['id']} does not align; the pass only substitutes one word for another",
            )

    def test_ids_are_unique(self) -> None:
        ids = [row["id"] for row in self.rows]
        self.assertEqual(len(ids), len(set(ids)))

    def test_the_set_has_control_lines(self) -> None:
        """Without already-correct lines there is nothing to measure damage against."""
        correct = [r for r in self.rows if r["written"] == r["corrected"]]
        self.assertGreaterEqual(len(correct), 10, "too few control lines to see a false alarm")

    def test_every_difference_is_inside_a_confusion_set(self) -> None:
        """An error the pass structurally cannot reach would understate its recall."""
        for row in self.rows:
            for written, corrected in zip(row["written"].split(), row["corrected"].split()):
                if written == corrected:
                    continue
                core = written.strip(".,;:!?\"'").lower()
                self.assertIn(
                    core, CONFUSION_INDEX,
                    f"{row['id']}: {written!r} is not in any confusion set, so the pass can never fix it",
                )


def _lm() -> NGramLM:
    """A throwaway LM over CORPUS, for the tests that need their own."""
    tmp = tempfile.mkdtemp()
    build(CORPUS, Path(tmp) / "lm", min_word_count=1, min_trigram_count=1, buckets=2)
    return NGramLM(Path(tmp) / "lm", mmap=False)


class PipelineWiringTests(unittest.TestCase):
    """recognize_page must actually attach grammar proposals to review words.

    The pass, the review model and the editor styling all existed before the
    pipeline passed a checker in, so a page could never show the third colour.
    These tests pin the wiring end to end.
    """

    @staticmethod
    def _line(text: str, *, doubtful: bool = False) -> LineConfidence:
        words = []
        cursor = 0
        for token in text.split():
            start = text.index(token, cursor)
            cursor = start + len(token)
            words.append(WordConfidence(
                word=token, confidence=0.99, mean_confidence=0.99,
                char_span=(start, cursor), alternatives=(), doubtful=doubtful,
            ))
        return LineConfidence(text=text, sequence_score=-0.1, words=tuple(words), beam_texts=(text,))

    def _page(self, texts):
        lines = [self._line(text) for text in texts]

        class Recognizer:
            supports_confidence = True

            def predict_image(self, image):  # pragma: no cover - confidence path is used
                raise AssertionError("the confidence path should be taken")

            def predict_with_confidence(self, images):
                return lines

        page = DocumentPage(1, Image.new("RGB", (800, 600), "white"), (600.0, 450.0))
        page.regions = [LineRegion((10, 10 + 70 * i, 700, 60 + 70 * i)) for i in range(len(texts))]
        return page, Recognizer()

    def test_without_a_checker_no_word_carries_a_grammar_proposal(self) -> None:
        page, recognizer = self._page(["their are two"])
        recognize_page(page, recognizer)
        self.assertTrue(page.review_words)
        self.assertTrue(all(word.grammar is None for word in page.review_words))

    def test_a_checker_reaches_the_review_words(self) -> None:
        page, recognizer = self._page(["their are two"])
        checker = GrammarChecker(_lm(), GrammarSettings(min_gain=0.0))
        recognize_page(page, recognizer, grammarchecker=checker)
        proposed = {word.raw: word.grammar for word in page.review_words if word.grammar}
        self.assertTrue(proposed, "no grammar proposal survived the pipeline")
        for suggestion in proposed.values():
            self.assertEqual(suggestion.source, GRAMMAR_SOURCE)

    def test_the_exact_transcript_is_untouched_and_the_clean_copy_differs(self) -> None:
        page, recognizer = self._page(["their are two"])
        checker = GrammarChecker(_lm(), GrammarSettings(min_gain=0.0))
        raw_text = recognize_page(page, recognizer, grammarchecker=checker)
        self.assertEqual(raw_text, "their are two")
        self.assertEqual(page.raw_text, "their are two")
        self.assertNotEqual(page.clean_text, page.raw_text)

    def test_the_page_is_scored_with_its_neighbouring_lines(self) -> None:
        seen = {}

        class Spy:
            def suggest_page(self, lines):
                seen["count"] = len(lines)
                return {}

        page, recognizer = self._page(["one two", "three four", "five six"])
        recognize_page(page, recognizer, grammarchecker=Spy())
        self.assertEqual(seen["count"], 3, "the checker must see the whole page, not one line")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
