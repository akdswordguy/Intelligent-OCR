"""The writer-spelling pass (src/application/spellcheck.py) and its two outputs.

What separates it from B2 auto-correct is the first test here: a word the
recogniser was *sure* about is still questioned, because the mistake being
looked for is the writer's, not the model's. Everything after that is the
protection B2 already has - names, acronyms, the user dictionary - which must
survive a pass that no longer has a confidence gate to hide behind, and the
rule that a correction never touches the exact transcript.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.application.review import (  # noqa: E402
    ACCEPTED, CLEAN, EXACT, PENDING, REJECTED, ReviewWord, Suggestion, accept_all, build_line_words,
    issue_counts, reject_all, rendered_text, spelling_changes,
)
from src.application.lexicon import bounded_edit_distance, bounded_osa_distance  # noqa: E402
from src.application.spellcheck import SPELLING_SOURCE, SpellChecker, SpellSettings  # noqa: E402
from src.inference.word_confidence import LineConfidence, WordConfidence  # noqa: E402
from src.lm.ngram import NGramLM, build  # noqa: E402

CORPUS = [
    "i did not receive the letter from the teacher .",
    "the student will receive a separate notebook for the lesson .",
    "please receive the parcel and keep the letter safe .",
    "the teacher gave a separate notebook to every student .",
    "the letter from the teacher was about the lesson .",
    "every student in the class will keep a notebook .",
    "the teacher took the notebook from the student .",
]
# Singletons below min_word_count become the UNK class, as a real corpus's
# long tail does; without them the LM has no unknown mass to charge for.
RARE = [f"the {chr(97 + i // 26)}{chr(97 + i % 26)}zz is rare ." for i in range(200)]


def line(words, confidences=None) -> LineConfidence:
    """A recognised line; the confidences default to 0.99 - the model is sure."""
    confidences = confidences or [0.99] * len(words)
    text = " ".join(words)
    cursor, entries = 0, []
    for word, confidence in zip(words, confidences):
        start = text.index(word, cursor)
        entries.append(WordConfidence(word=word, confidence=confidence, mean_confidence=confidence,
                                      char_span=(start, start + len(word)), alternatives=(),
                                      doubtful=confidence < 0.5))
        cursor = start + len(word)
    return LineConfidence(text=text, sequence_score=-1.0, words=tuple(entries), beam_texts=(text,))


class DistanceTests(unittest.TestCase):
    def test_a_swapped_pair_is_one_edit_for_the_speller_and_two_for_levenshtein(self):
        self.assertEqual(bounded_osa_distance("recieve", "receive", 2), 1)
        self.assertEqual(bounded_edit_distance("recieve", "receive", 2), 2)
        self.assertEqual(bounded_osa_distance("thier", "their", 2), 1)

    def test_the_bound_is_respected(self):
        self.assertEqual(bounded_osa_distance("letter", "notebook", 1), 2)
        self.assertEqual(bounded_osa_distance("letter", "letter", 1), 0)


class SpellCheckerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        directory = Path(cls.temporary.name) / "lm"
        build(CORPUS * 40 + RARE, directory, min_word_count=2, min_trigram_count=1, min_bigram_count=1)
        cls.lm = NGramLM(directory, mmap=False)
        cls.checker = SpellChecker(cls.lm, SpellSettings(min_gain=0.0, lexicon_size=60))

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def proposals(self, words, **changes):
        checker = self.checker.with_settings(**changes) if changes else self.checker
        return {index: suggestion.proposed for index, suggestion in checker.suggest_words(words).items()}

    # --- the point of the pass ---------------------------------------------
    def test_a_confidently_read_misspelling_is_still_corrected(self):
        """B2 would never see this word: the recogniser is 99% sure of it."""
        words = ["i", "did", "not", "recieve", "the", "letter"]
        self.assertEqual(self.proposals(words), {3: "receive"})
        self.assertEqual(self.checker.suggest_line(line(words))[3].source, SPELLING_SOURCE)

    def test_a_dictionary_word_is_never_corrected(self):
        self.assertEqual(self.proposals(["the", "student", "will", "receive", "the", "letter"]), {})

    def test_punctuation_and_case_are_carried_over(self):
        self.assertEqual(self.proposals(["please", "recieve,", "the", "letter"]), {1: "receive,"})
        self.assertEqual(self.proposals(["Recieve", "the", "letter"]), {0: "Receive"})

    # --- protection ---------------------------------------------------------
    def test_a_name_in_mid_line_is_left_alone(self):
        # 'Teacher' is one edit from the frequent 'teacher' and still protected.
        self.assertEqual(self.proposals(["i", "met", "Teachre", "today"]), {})

    def test_an_acronym_a_number_and_a_short_word_are_left_alone(self):
        self.assertEqual(self.proposals(["the", "CSE", "lesson"]), {})
        self.assertEqual(self.proposals(["the", "lesson", "2024b"]), {})
        self.assertEqual(self.proposals(["the", "stdt", "will", "keep"]), {})  # 4 letters, but no close word
        self.assertIsNotNone(self.checker.protection("ltr", 1))

    def test_a_user_dictionary_word_is_left_alone(self):
        checker = SpellChecker(self.lm, SpellSettings(min_gain=0.0, lexicon_size=60),
                               user_dictionary=["recieve"], lexicon=self.checker.lex)
        self.assertEqual(checker.suggest_words(["i", "did", "not", "recieve", "the", "letter"]), {})

    def test_a_word_broken_over_two_lines_is_left_alone(self):
        """'transpor-' is half of 'transportation', not a misspelling of 'transport'."""
        self.assertEqual(self.proposals(["the", "lettr-", "is", "here"]), {})
        self.assertIsNotNone(self.checker.protection("lettr-", 1))

    def test_the_second_half_of_a_broken_word_is_left_alone_too(self):
        """'transpor- / tation': the hyphen marks the break, the next line carries the rest."""
        page = self.checker.suggest_page([line(["the", "lettr-"]), line(["ter", "is", "here"])])
        self.assertEqual(page, {})

    def test_a_word_written_with_a_space_in_it_is_left_alone(self):
        """"note book" is one word split in two, not two misspellings ("manu factured")."""
        self.assertTrue(self.checker.joins_into_a_word("book", ["note"]))   # -> notebook
        self.assertFalse(self.checker.joins_into_a_word("book", ["the"]))
        # Alone, "book" is an unknown word one edit from "took" and gets a proposal.
        self.assertEqual(self.proposals(["the", "teacher", "book", "it"], min_length=4), {2: "took"})
        self.assertEqual(self.proposals(["the", "note", "book", "it"], min_length=4), {})

    def test_a_page_is_scored_as_running_text(self):
        """A word at the edge of a line still has the neighbouring line as context."""
        page = self.checker.suggest_page([line(["i", "did", "not", "recieve"]), line(["the", "letter"])])
        self.assertEqual({index: {i: s.proposed for i, s in found.items()} for index, found in page.items()},
                         {0: {3: "receive"}})

    def test_a_technical_word_with_no_near_dictionary_word_is_left_alone(self):
        self.assertEqual(self.proposals(["geitonogamy", "and", "xenogamy", "differ"]), {})

    def test_a_rare_word_the_model_has_seen_is_left_alone(self):
        """Outside the dictionary is suspicious; never seen at all is what it acts on."""
        narrow = SpellChecker(self.lm, SpellSettings(min_gain=0.0, lexicon_size=5))
        self.assertEqual(narrow.protection("letter", 1), "rare, but the language model has seen it")
        self.assertIsNone(narrow.with_settings(require_unseen=False).protection("letter", 1))

    def test_min_gain_blocks_a_weakly_supported_change(self):
        self.assertEqual(self.proposals(["i", "did", "not", "recieve", "the", "letter"], min_gain=1000.0), {})

    def test_contractions_and_possessives_are_not_misspellings(self):
        self.assertTrue(self.checker.is_spelled("teacher's"))
        self.assertTrue(self.checker.is_spelled("didn't"))

    def test_changing_the_lexicon_size_needs_a_new_checker(self):
        with self.assertRaises(ValueError):
            self.checker.with_settings(lexicon_size=10)


class TwoTranscriptsTests(unittest.TestCase):
    """A spelling fix is a tracked change: it exists only in the clean copy."""

    def setUp(self):
        self.words = build_line_words(
            0, line(["i", "did", "not", "recieve", "the", "letter"]),
            spellings={3: Suggestion("receive", "not in the dictionary", SPELLING_SOURCE)},
        )
        self.word = self.words[3]
        self.lines = [("i did not recieve the letter", False)]

    def test_exact_keeps_the_writers_spelling_and_clean_applies_the_fix(self):
        self.assertEqual(self.word.exact, "recieve")
        self.assertEqual(self.word.clean, "receive")
        self.assertEqual(rendered_text(self.lines, self.words, EXACT), "i did not recieve the letter")
        self.assertEqual(rendered_text(self.lines, self.words, CLEAN), "i did not receive the letter")

    def test_the_fix_is_pending_and_counted_separately(self):
        self.assertEqual(self.word.spelling_status, PENDING)
        self.assertTrue(self.word.is_issue)
        self.assertEqual(issue_counts(self.words), (0, 0, 1, 0))

    def test_rejecting_keeps_the_writers_spelling_in_both(self):
        self.word.reject_spelling()
        self.assertEqual(self.word.spelling_status, REJECTED)
        self.assertEqual(self.word.clean, "recieve")
        self.assertFalse(self.word.is_issue)
        self.assertEqual(rendered_text(self.lines, self.words, CLEAN), "i did not recieve the letter")

    def test_accepting_changes_the_clean_copy_only(self):
        self.word.accept_spelling()
        self.assertEqual(self.word.spelling_status, ACCEPTED)
        self.assertEqual(self.word.exact, "recieve")
        self.assertEqual(rendered_text(self.lines, self.words, EXACT), "i did not recieve the letter")
        self.assertEqual(rendered_text(self.lines, self.words, CLEAN), "i did not receive the letter")

    def test_accept_all_and_reject_all_cover_spelling_fixes(self):
        accept_all(self.words)
        self.assertEqual(self.word.spelling_status, ACCEPTED)
        self.setUp()
        reject_all(self.words)
        self.assertEqual(self.words[3].spelling_status, REJECTED)

    def test_a_typed_change_drops_the_proposal_made_for_the_old_reading(self):
        self.word.edit("received")
        self.assertEqual(self.word.exact, "received")
        self.assertEqual(self.word.clean, "received")
        self.assertEqual(self.word.spelling_status, REJECTED)

    def test_b2_and_the_speller_never_rewrite_the_same_word(self):
        words = build_line_words(
            0, line(["i", "did", "not", "recieve", "the", "letter"]),
            suggestions={3: Suggestion("receipt", "beam", "beam")},
            spellings={3: Suggestion("receive", "spelling", SPELLING_SOURCE)},
        )
        self.assertIsNone(words[3].spelling)
        self.assertEqual(words[3].clean, "receipt")

    def test_the_export_record_lists_every_tracked_change(self):
        self.word.accept_spelling()
        self.assertEqual(spelling_changes(self.words), [
            {"line": 0, "word": 3, "exact": "recieve", "clean": "receive",
             "reason": "not in the dictionary", "decision": ACCEPTED, "applied": True},
        ])

    def test_a_word_without_a_proposal_reads_the_same_in_both_views(self):
        plain = ReviewWord(0, 0, "letter", 0.9, (), False, None, (0, 6))
        self.assertEqual((plain.exact, plain.clean), ("letter", "letter"))


if __name__ == "__main__":
    unittest.main()
