"""Unit coverage for per-word confidence, beam alignment and the confidence API (no model)."""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

import torch
from PIL import Image

from src.config import DECODERS
from src.inference.trocr_inference import TrOCRInference
from src.inference.word_confidence import (
    align_alternatives,
    build_line_confidence,
    char_spans,
    group_word_tokens,
)


def _join(tokens: list[str]) -> str:
    return "".join(tokens).replace("Ġ", " ")


class HelperTests(unittest.TestCase):
    def test_tokens_group_into_whitespace_words_with_attached_punctuation(self) -> None:
        tokens = ["Since", "Ġ19", "58", ",", "ĠMr", ".", "ĠTears"]
        self.assertEqual(group_word_tokens(tokens), [[0], [1, 2, 3], [4, 5], [6]])

    def test_char_spans_follow_reading_order_for_repeated_words(self) -> None:
        text = "the cat and the dog"
        self.assertEqual(char_spans(text, ["the", "cat", "and", "the", "dog"]),
                         [(0, 3), (4, 7), (8, 11), (12, 15), (16, 19)])
        self.assertEqual(char_spans("abc", ["x"]), [(0, 0)])

    def test_alignment_collects_replacements_and_flags_drops(self) -> None:
        best = ["life", "Tears", "and", "the"]
        others = [
            ["life", "Hers", "and", "the"],
            ["life", "Peers", "and"],          # replace + drop "the"
            ["life", "Hers", "and", "the"],    # duplicate reading
            ["life", "Tears", "and", "the"],   # identical beam
        ]
        alternatives, doubtful = align_alternatives(best, others)
        self.assertEqual(alternatives[1], ("Hers", "Peers"))
        self.assertEqual(doubtful, [False, True, False, True])
        self.assertEqual(alternatives[3], ())

    def test_unequal_replacement_offers_the_whole_phrase(self) -> None:
        alternatives, doubtful = align_alternatives(["cannot", "go"], [["can", "not", "go"]])
        self.assertEqual(alternatives[0], ("can not",))
        self.assertEqual(doubtful, [True, False])

    def test_insertions_in_other_beams_do_not_flag_best_words(self) -> None:
        _alternatives, doubtful = align_alternatives(["a", "b"], [["a", "x", "b"]])
        self.assertEqual(doubtful, [False, False])

    def test_line_confidence_uses_min_and_mean_token_probability(self) -> None:
        line = build_line_confidence(
            tokens=["Hel", "lo", "Ġ", "Ġworld"],
            log_probs=[math.log(0.9), math.log(0.5), math.log(0.99), math.log(0.8)],
            tokens_to_string=_join,
            text="Hello world",
            beam_texts=["Hello world", "Hello word"],
            sequence_score=-0.2,
        )
        self.assertEqual([word.word for word in line.words], ["Hello", "world"])
        hello, world = line.words
        self.assertAlmostEqual(hello.confidence, 0.5)
        self.assertAlmostEqual(hello.mean_confidence, 0.7)
        self.assertEqual(hello.char_span, (0, 5))
        self.assertEqual(world.char_span, (6, 11))
        self.assertEqual(world.alternatives, ("word",))
        self.assertTrue(world.doubtful)
        self.assertFalse(hello.doubtful)
        with self.assertRaises(ValueError):
            build_line_confidence(tokens=["a"], log_probs=[], tokens_to_string=_join, text="a",
                                  beam_texts=["a"], sequence_score=0.0)


# Fake vocabulary: 0 <s>, 1 <pad>, 2 </s>, then word pieces.
VOCAB = {0: "<s>", 1: "<pad>", 2: "</s>", 10: "Hello", 11: "Ġworld", 12: "Ġword", 13: "!"}


class _FakeTokenizer:
    bos_token_id = 0
    pad_token_id = 1
    eos_token_id = 2
    all_special_ids = [0, 1, 2]

    def convert_ids_to_tokens(self, ids):
        return [VOCAB[i] for i in ids]

    def convert_tokens_to_string(self, tokens):
        return _join(tokens)

    def batch_decode(self, sequences, skip_special_tokens=True):
        return [_join([VOCAB[i] for i in row if i not in self.all_special_ids]) for row in sequences.tolist()]


class _FakeProcessor:
    tokenizer = _FakeTokenizer()

    def __call__(self, images, return_tensors):
        return {"pixel_values": torch.zeros(len(images), 3, 4, 4)}


class _FakeModel:
    """Mimics generate(..., return_dict_in_generate=True) for 2 beams per image."""

    def __init__(self, sequences, transition, sequences_scores=None):
        self.generation_config = SimpleNamespace(decoder_start_token_id=0)
        self.sequences = torch.tensor(sequences)
        self.transition = torch.tensor(transition)
        self.sequences_scores = None if sequences_scores is None else torch.tensor(sequences_scores)
        self.generate_calls: list[dict] = []
        self.transition_calls: list[dict] = []

    def generate(self, **kwargs):
        self.generate_calls.append(kwargs)
        return SimpleNamespace(sequences=self.sequences, scores=("unused",),
                               beam_indices="beam-indices", sequences_scores=self.sequences_scores)

    def compute_transition_scores(self, sequences, scores, beam_indices, normalize_logits):
        self.transition_calls.append({"beam_indices": beam_indices, "normalize_logits": normalize_logits})
        return self.transition


def _fake_inference(model: _FakeModel) -> TrOCRInference:
    inference = TrOCRInference.__new__(TrOCRInference)
    inference.device = torch.device("cpu")
    inference.processor = _FakeProcessor()
    inference.model = model
    return inference


class PredictWithConfidenceTests(unittest.TestCase):
    def test_forced_bos_prefix_is_excluded_and_beams_become_alternatives(self) -> None:
        log = math.log
        # Two-token prefix [0, 0]; transition scores cover the 4 generated steps only.
        model = _FakeModel(
            sequences=[[0, 0, 10, 11, 13, 2], [0, 0, 10, 12, 2, 1]],
            transition=[[log(0.9), log(0.4), log(0.95), log(0.99)], [log(0.9), log(0.3), log(0.9), 0.0]],
            sequences_scores=[-0.3, -0.6],
        )
        inference = _fake_inference(model)
        [line] = inference.predict_with_confidence(
            [Image.new("RGB", (8, 8))], num_alternatives=2, **DECODERS["beam4_penalty_norepeat3_bos_suppress"]
        )
        self.assertEqual(line.text, "Hello world!")
        self.assertEqual(line.beam_texts, ("Hello world!", "Hello word"))
        self.assertEqual([word.word for word in line.words], ["Hello", "world!"])
        self.assertAlmostEqual(line.words[0].confidence, 0.9)
        self.assertAlmostEqual(line.words[1].confidence, 0.4)
        self.assertEqual(line.words[1].alternatives, ("word",))
        self.assertEqual(line.words[1].char_span, (6, 12))
        self.assertAlmostEqual(line.sequence_score, -0.3)
        call = model.generate_calls[0]
        self.assertEqual(call["num_return_sequences"], 2)
        self.assertTrue(call["output_scores"] and call["return_dict_in_generate"])
        self.assertEqual(call["decoder_input_ids"].tolist(), [[0, 0]])
        self.assertEqual(model.transition_calls[0], {"beam_indices": "beam-indices", "normalize_logits": False})

    def test_beams_are_raised_to_the_number_of_alternatives(self) -> None:
        model = _FakeModel(sequences=[[0, 10, 2]] * 5, transition=[[-0.1, -0.1]] * 5, sequences_scores=[-0.1] * 5)
        _fake_inference(model).predict_with_confidence([Image.new("RGB", (8, 8))], num_alternatives=5,
                                                       **DECODERS["beam4_penalty_norepeat3"])
        self.assertEqual(model.generate_calls[0]["num_beams"], 5)

    def test_greedy_normalizes_logits_and_has_no_beam_indices(self) -> None:
        model = _FakeModel(sequences=[[0, 10, 2]], transition=[[math.log(0.7), math.log(0.9)]])
        [line] = _fake_inference(model).predict_with_confidence([Image.new("RGB", (8, 8))], num_alternatives=1,
                                                                **DECODERS["greedy"])
        self.assertEqual(model.generate_calls[0]["num_beams"], 1)
        self.assertEqual(model.transition_calls[0], {"beam_indices": None, "normalize_logits": True})
        self.assertAlmostEqual(line.words[0].confidence, 0.7)
        self.assertAlmostEqual(line.sequence_score, math.log(0.7) + math.log(0.9))

    def test_lines_keep_image_order_in_a_batch(self) -> None:
        model = _FakeModel(
            sequences=[[0, 10, 2], [0, 10, 2], [0, 12, 2], [0, 11, 2]],
            transition=[[-0.1, -0.1]] * 4,
            sequences_scores=[-0.1] * 4,
        )
        lines = _fake_inference(model).predict_with_confidence([Image.new("RGB", (8, 8))] * 2,
                                                               num_alternatives=2, **DECODERS["beam4"])
        self.assertEqual([line.text for line in lines], ["Hello", "word"])


if __name__ == "__main__":
    unittest.main()
