"""B2 auto-correct (src/application/autocorrect.py), above all its name protection.

The benchmark pages are full of words no lexicon holds - "aditya",
"swordguy", "CSE", "Geitonogamy", "Papaya". An unprotected speller turns every
one of them into a common word, which is the failure mode these tests exist to
prevent.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.application.autocorrect import (  # noqa: E402
    Autocorrector, AutocorrectSettings, bounded_edit_distance, match_case, split_affixes,
)
from src.inference.word_confidence import LineConfidence, WordConfidence  # noqa: E402
from src.lm.ngram import NGramLM, build  # noqa: E402

CORPUS = [
    "the plant is bisexual and the pollinator is required .",
    "transfer of pollen grains from the anther to the stigma .",
    "the plant is required for the transfer of pollen .",
    "species are the same but the plant is different .",
    "the pollen is required and the plant is bisexual .",
    "the plant did n't grow and the pollen is different .",
    "the plant 's pollen did n't reach the stigma .",
]
# The engine relies on the LM charging for an unknown word, and a model built
# from CORPUS alone has no unknown types to charge for. These singletons fall
# below min_word_count and become the UNK class, as a real corpus's long tail
# does (WikiText-103: 226,914 types, a 12.3-nat penalty).
RARE = [f"the {chr(97 + i // 26)}{chr(97 + i % 26)}zz is rare ." for i in range(200)]


def line(words, confidences=None, alternatives=None) -> LineConfidence:
    confidences = confidences or [0.1] * len(words)
    alternatives = alternatives or [()] * len(words)
    text = " ".join(words)
    cursor = 0
    entries = []
    for word, confidence, alts in zip(words, confidences, alternatives):
        start = text.index(word, cursor)
        entries.append(WordConfidence(word=word, confidence=confidence, mean_confidence=confidence,
                                      char_span=(start, start + len(word)), alternatives=tuple(alts),
                                      doubtful=confidence < 0.5))
        cursor = start + len(word)
    return LineConfidence(text=text, sequence_score=-1.0, words=tuple(entries), beam_texts=(text,))


class HelperTests(unittest.TestCase):
    def test_split_affixes_keeps_punctuation_out_of_the_core(self):
        self.assertEqual(split_affixes("(xeno-"), ("(", "xeno", "-"))
        self.assertEqual(split_affixes("plant."), ("", "plant", "."))
        self.assertEqual(split_affixes("plant"), ("", "plant", ""))

    def test_split_affixes_handles_a_word_that_is_only_punctuation(self):
        self.assertEqual(split_affixes("--")[1], "")

    def test_match_case_copies_the_originals_capitalisation(self):
        self.assertEqual(match_case("Plant", "plant"), "Plant")
        self.assertEqual(match_case("PLANT", "plant"), "PLANT")
        self.assertEqual(match_case("plant", "plant"), "plant")

    def test_bounded_edit_distance_gives_up_past_the_limit(self):
        self.assertEqual(bounded_edit_distance("plant", "plant", 2), 0)
        self.assertEqual(bounded_edit_distance("plont", "plant", 2), 1)
        self.assertEqual(bounded_edit_distance("plant", "elephant", 2), 3)


class CorrectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        build(CORPUS * 6 + RARE, Path(cls.tmp.name) / "lm", min_word_count=2, min_trigram_count=1, buckets=2)
        cls.lm = NGramLM(Path(cls.tmp.name) / "lm", mmap=False)
        # min_length and confidence_ceiling are pinned, not inherited from
        # src/config.py: those are retuned for every checkpoint (they moved to
        # 6 and 0.20 for v5), while these fixtures deliberately use five-letter
        # words like "plont". The behaviour under test is the engine's, not the
        # shipped threshold's - test_shipped_defaults below covers that.
        cls.corrector = Autocorrector(cls.lm, AutocorrectSettings(
            min_gain=0.0, lexicon_size=5000, min_length=4, confidence_ceiling=0.30))

    @classmethod
    def tearDownClass(cls) -> None:
        del cls.corrector, cls.lm
        cls.tmp.cleanup()

    def why(self, words, index, confidence=0.1):
        return self.corrector.protection(words[index], index, confidence)

    # --- protection ----------------------------------------------------
    def test_a_mid_line_capitalised_word_is_protected_as_a_name(self):
        self.assertIn("name", self.why(["i", "am", "Aditya"], 2))

    def test_an_acronym_is_protected(self):
        self.assertEqual(self.why(["of", "CSE"], 1), "acronym")

    def test_a_word_with_a_digit_is_protected(self):
        self.assertEqual(self.why(["task", "1a2b"], 1), "contains a digit")

    def test_a_short_word_is_protected(self):
        self.assertEqual(self.why(["the", "cta"], 1), "too short to judge")

    def test_a_confident_word_is_protected(self):
        self.assertEqual(self.why(["plont", "different"], 0, confidence=0.99), "the recogniser is confident")

    def test_a_known_word_is_protected(self):
        self.assertEqual(self.why(["pollen", "different"], 0), "a known word")

    def test_a_user_dictionary_word_is_protected(self):
        corrector = Autocorrector(self.lm, AutocorrectSettings(min_gain=0.0, min_length=4),
                                  user_dictionary=["Swordguy"])
        self.assertEqual(corrector.protection("swordguy", 0, 0.1), "in the user dictionary")

    def test_an_unknown_lower_case_word_at_the_line_start_is_not_protected(self):
        self.assertIsNone(self.why(["plont", "is", "different"], 0))

    # --- suggestions ---------------------------------------------------
    def test_a_misread_word_is_corrected(self):
        suggestions = self.corrector.suggest_line(line(["the", "plont", "is", "bisexual"]))
        self.assertEqual(suggestions[1].proposed, "plant")

    def test_the_correction_keeps_the_originals_punctuation_and_case(self):
        suggestions = self.corrector.suggest_line(line(["plont,", "is", "different"]))
        self.assertEqual(suggestions[0].proposed, "plant,")

    def test_a_name_is_never_corrected_even_when_a_lexicon_word_is_close(self):
        """'Plont' mid-line is capitalised, so it stays, although 'plant' is one edit away."""
        self.assertEqual(self.corrector.suggest_line(line(["the", "Plont", "is", "different"])), {})

    def test_turning_protection_off_corrects_the_name(self):
        corrector = Autocorrector(self.lm, AutocorrectSettings(
            min_gain=0.0, protect_capitalised=False, protect_all_caps=False, min_length=4))
        suggestions = corrector.suggest_line(line(["the", "Plont", "is", "different"]))
        self.assertEqual(suggestions[1].proposed, "Plant")

    def test_a_known_word_is_left_alone_even_if_the_language_model_prefers_another(self):
        self.assertEqual(self.corrector.suggest_line(line(["the", "pollen", "is", "different"])), {})

    def test_min_gain_blocks_a_weak_proposal(self):
        strict = self.corrector.with_settings(min_gain=1e6)
        self.assertEqual(strict.suggest_line(line(["the", "plont", "is", "bisexual"])), {})

    def test_a_beam_alternative_is_offered_before_the_lexicon(self):
        suggestions = self.corrector.suggest_line(
            line(["the", "plont", "is", "different"], alternatives=[(), ("plant",), (), ()]))
        self.assertEqual(suggestions[1].source, "beam")

    def test_correct_words_applies_every_suggestion(self):
        self.assertEqual(self.corrector.correct_words(line(["the", "plont", "is", "bisexual"])),
                         ["the", "plant", "is", "bisexual"])

    # --- contractions and possessives ----------------------------------
    def test_a_contraction_is_a_known_word(self):
        """The LM splits didn't into did + n't, so looking the whole string up
        would call every contraction unknown. That mistake was 24 of the first
        measurement's 57 edits (didn't -> didn, won't -> won, can't -> cast)."""
        self.assertTrue(self.corrector.is_known("didn't"))
        self.assertTrue(self.corrector.is_known("plant's"))
        self.assertFalse(self.corrector.is_known("plont"))

    def test_a_contraction_is_left_alone(self):
        self.assertEqual(self.corrector.suggest_line(line(["the", "plant", "didn't", "grow"])), {})

    def test_a_possessive_is_left_alone(self):
        self.assertEqual(self.corrector.protection("plant's", 2, 0.1), "a known word")

    def test_with_settings_refuses_to_change_the_lexicon_size(self):
        with self.assertRaises(ValueError):
            self.corrector.with_settings(lexicon_size=10)




class ShippedDefaultTests(unittest.TestCase):
    """The v5 retune's values (2026-12-11), so a later edit cannot move them quietly."""

    def test_shipped_defaults(self):
        from src.config import (
            AUTOCORRECT_CONFIDENCE_CEILING, AUTOCORRECT_MAX_EDIT_DISTANCE,
            AUTOCORRECT_MIN_GAIN, AUTOCORRECT_MIN_LENGTH, SPELLCHECK_MIN_GAIN,
        )
        settings = AutocorrectSettings()
        self.assertEqual(settings.confidence_ceiling, AUTOCORRECT_CONFIDENCE_CEILING)
        self.assertEqual(settings.min_gain, AUTOCORRECT_MIN_GAIN)
        self.assertEqual(settings.min_length, AUTOCORRECT_MIN_LENGTH)
        # Retuned for stage1_v5_20261210 on school_notebooks val: 3 helpful, 0
        # harmful edits. v4's 0.30 / 2.0 / 4 raised CER on v5.
        self.assertEqual(AUTOCORRECT_CONFIDENCE_CEILING, 0.20)
        self.assertEqual(AUTOCORRECT_MIN_GAIN, 3.0)
        self.assertEqual(AUTOCORRECT_MIN_LENGTH, 6)
        # Distance 2 was swept and is uniformly worse.
        self.assertEqual(AUTOCORRECT_MAX_EDIT_DISTANCE, 1)
        # The writer-spelling pass: 10.0, not 3.0 - 97.7% precision against
        # 86.5% on the 74 hand-labelled reference proposals.
        self.assertEqual(SPELLCHECK_MIN_GAIN, 10.0)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
