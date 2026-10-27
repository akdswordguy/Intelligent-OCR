"""Word trigram LM (src/lm/ngram.py): tokenization, normalization, OOV handling, mixture."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.lm.ngram import UNK, MixtureLM, NGramLM, build, tokenize  # noqa: E402

CORPUS = [
    "the cat sat on the mat .",
    "the dog sat on the log .",
    "the cat ate the fish , and the dog ate the bone .",
    "a cat is not a dog .",
    "the rare word zyx appeared once .",
]


class TokenizeTests(unittest.TestCase):
    def test_iam_and_wikitext_tokenize_alike(self) -> None:
        self.assertEqual(tokenize("Don't"), tokenize("Do n't"))
        self.assertEqual(tokenize("it's well-known: 1,000"), tokenize("it 's well @-@ known : 1 @,@ 000"))
        self.assertEqual(tokenize("&quot;'To be&quot;"), ['"', "'", "to", "be", '"'])


class NGramTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        build(CORPUS, root / "full", min_word_count=1, min_trigram_count=1, buckets=4, chunk_tokens=7)
        build(CORPUS, root / "pruned", min_word_count=2, min_trigram_count=2, buckets=3)
        cls.full, cls.pruned = NGramLM(root / "full"), NGramLM(root / "pruned")

    @classmethod
    def tearDownClass(cls) -> None:
        del cls.full, cls.pruned
        cls.tmp.cleanup()

    def _distribution(self, lm: NGramLM, context: list[str]) -> float:
        return sum(float(np.exp(lm.token_log_probs(context + [word])[-1])) for word in lm.words)

    def test_unpruned_model_is_normalized(self) -> None:
        for context in ([], ["the"], ["sat"], ["the", "cat"], ["on", "the"], ["dog", "cat"], ["zyx", "mat"]):
            self.assertAlmostEqual(self._distribution(self.full, context), 1.0, places=5, msg=context)

    def test_seen_continuations_score_higher(self) -> None:
        self.assertGreater(self.full.log_prob("sat on the mat"), self.full.log_prob("sat on the fish"))
        self.assertGreater(self.full.log_prob("the cat sat"), self.full.log_prob("cat the sat"))

    def test_oov_word_is_less_likely_than_a_known_rare_word(self) -> None:
        self.assertEqual(self.pruned.meta["unk_types"], len({t for line in CORPUS for t in tokenize(line)}) - (len(self.pruned.words) - 1))
        self.assertFalse(self.pruned.in_vocab("zyx"))
        self.assertFalse(self.pruned.in_vocab(UNK))
        self.assertTrue(self.pruned.in_vocab("Cat"))
        oov = self.pruned.token_log_probs(["the", "qqq"])[-1]
        unk = self.pruned.token_log_probs(["the", UNK])[-1]
        self.assertAlmostEqual(oov, unk)
        self.assertAlmostEqual(oov, self.pruned.window_log_prob(["the"], ["qqq"]))

    def test_mixture(self) -> None:
        tokens = tokenize("the cat sat on the log")
        same = MixtureLM([self.full, self.full], [0.3, 0.7]).token_log_probs(tokens)
        np.testing.assert_allclose(same, self.full.token_log_probs(tokens))
        with self.assertRaises(ValueError):
            MixtureLM([self.full], [0.5])

    def test_refuses_to_overwrite(self) -> None:
        with self.assertRaises(FileExistsError):
            build(CORPUS, self.full.directory)


if __name__ == "__main__":
    unittest.main()
