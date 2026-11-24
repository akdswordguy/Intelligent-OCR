"""The synthetic generator must never write a benchmark word (hard rule 8).

The first version of the generator's word lists was written by reading the
user's own pages, so it produced "Aditya", "Kiran", "microsporangium",
"geitonogamy", "xenogamy", "aniridia", "glaucoma" and the username stem
"swordsguy" (out of `akdswordsguy`) - the exact vocabulary the benchmarks are
scored on. These tests fail if any of that comes back.
"""

from __future__ import annotations

import random
import unittest

from src.data.blocklist import (
    benchmark_words, blocked_substrings, blocked_words, contains_blocked, tokenize, training_words,
)

# Words the benchmarks use that IAM train does not: the generator leaked these.
KNOWN_LEAKS = ("aditya", "kiran", "microsporangium", "geitonogamy", "xenogamy", "aniridia", "glaucoma")


class BlocklistSourceTests(unittest.TestCase):
    def test_tokenize_decodes_entities_and_keeps_words(self) -> None:
        self.assertEqual(tokenize("&quot;Xeno-gamy&quot; is 42!"), {"xeno-gamy", "is"})
        self.assertEqual(tokenize("Don't stop"), {"don't", "stop"})

    def test_blocklist_is_built_from_the_benchmarks_minus_iam_train(self) -> None:
        blocked = blocked_words()
        self.assertTrue(blocked, "the blocklist is empty: the benchmark transcripts were not found")
        self.assertTrue(blocked <= benchmark_words(), "a blocked word came from outside the benchmarks")
        self.assertFalse(blocked & training_words(), "IAM train words must not be blocked")
        for word in KNOWN_LEAKS:
            self.assertIn(word, blocked, f"{word!r} is benchmark vocabulary and must be blocked")
        # Ordinary English the model already learns from IAM train stays usable.
        for word in ("the", "water", "page", "plant"):
            self.assertNotIn(word, blocked)

    def test_username_substrings_are_caught_in_both_directions(self) -> None:
        self.assertTrue(blocked_substrings("swordsguy"), "a stem hiding inside a blocked handle")
        self.assertTrue(blocked_substrings("xenogamy21"), "a handle built from a blocked word")
        self.assertFalse(blocked_substrings("mossfox"))


@unittest.skipUnless(blocked_words(), "benchmark transcripts are not available")
class SyntheticVocabularyTests(unittest.TestCase):
    """Every pool the generator draws from, and what it actually writes."""

    def setUp(self) -> None:
        import src.data.synthetic as synthetic

        self.synthetic = synthetic
        self.blocked = blocked_words()

    def test_no_pool_entry_uses_a_benchmark_word(self) -> None:
        pools = {
            "INDIAN_GIVEN_NAMES": self.synthetic.INDIAN_GIVEN_NAMES,
            "INDIAN_SURNAMES": self.synthetic.INDIAN_SURNAMES,
            "OTHER_GIVEN_NAMES": self.synthetic.OTHER_GIVEN_NAMES,
            "OTHER_SURNAMES": self.synthetic.OTHER_SURNAMES,
            "TECHNICAL_WORDS": self.synthetic.TECHNICAL_WORDS,
            "CONTENT_WORDS": self.synthetic.CONTENT_WORDS,
            "COMMON_WORDS": self.synthetic.COMMON_WORDS,
            "DEPARTMENTS": self.synthetic.DEPARTMENTS,
        }
        for name, pool in pools.items():
            self.assertTrue(pool, f"{name} is empty")
            for entry in pool:
                self.assertFalse(tokenize(entry) & self.blocked, f"{name} still contains {entry!r}")

    def test_no_username_part_hides_a_benchmark_word(self) -> None:
        for stem in (*self.synthetic.USERNAME_STEMS, *self.synthetic.USERNAME_PREFIXES):
            self.assertFalse(blocked_substrings(stem), f"username part {stem!r} hides a benchmark word")

    def test_no_frame_literal_uses_a_benchmark_word(self) -> None:
        for frame in self.synthetic.SENTENCE_FRAMES:
            literal = self.synthetic.SLOT.sub(" ", frame)
            self.assertFalse(tokenize(literal) & self.blocked, f"frame {frame!r} uses a benchmark word")

    def test_generated_lines_carry_no_benchmark_word(self) -> None:
        rng = random.Random(31)
        offenders: dict[str, set[str]] = {}
        for _ in range(2000):
            text = self.synthetic.random_text(rng)
            found = contains_blocked(text, self.blocked)
            if found:
                offenders[text] = found
        self.assertEqual(offenders, {}, "synthetic lines leaked benchmark vocabulary")

    def test_generated_usernames_carry_no_benchmark_word(self) -> None:
        for seed in range(500):
            handle = self.synthetic._username(random.Random(seed))
            self.assertFalse(blocked_substrings(handle), f"handle {handle!r} hides a benchmark word")

    def test_the_old_leaks_are_gone_from_every_pool(self) -> None:
        everything = " ".join([
            *self.synthetic.INDIAN_GIVEN_NAMES, *self.synthetic.INDIAN_SURNAMES,
            *self.synthetic.OTHER_GIVEN_NAMES, *self.synthetic.OTHER_SURNAMES,
            *self.synthetic.TECHNICAL_WORDS, *self.synthetic.CONTENT_WORDS,
            *self.synthetic.USERNAME_STEMS, *self.synthetic.USERNAME_PREFIXES,
            *self.synthetic.DEPARTMENTS, *self.synthetic.SENTENCE_FRAMES,
        ]).lower()
        for word in (*KNOWN_LEAKS, "swordsguy", "akd"):
            self.assertNotIn(word, everything, f"{word!r} is back in the synthetic vocabulary")


if __name__ == "__main__":
    unittest.main()
