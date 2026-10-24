"""Unit coverage for shared decoder presets, strict metrics and raw-token inspection."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch
from PIL import Image

from scripts.inspect_empty_predictions import describe_generation, select_empty_rows
from src.config import DECODERS
from src.inference.trocr_inference import TrOCRInference
from src.metrics import compute_cer_wer


class _FakeTokenizer:
    bos_token_id = 0
    pad_token_id = 1
    eos_token_id = 2

    def batch_decode(self, ids, skip_special_tokens=True):
        return ["text"] * len(ids)


class _FakeProcessor:
    tokenizer = _FakeTokenizer()

    def __init__(self):
        self.batch_decode = self.tokenizer.batch_decode

    def __call__(self, images, return_tensors):
        return {"pixel_values": torch.zeros(len(images), 3, 4, 4)}


class _FakeModel:
    def __init__(self):
        self.generation_config = SimpleNamespace(decoder_start_token_id=0)
        self.calls: list[dict[str, object]] = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return torch.tensor([[0, 5, 2]] * kwargs["pixel_values"].shape[0])


def _fake_inference() -> TrOCRInference:
    inference = TrOCRInference.__new__(TrOCRInference)
    inference.device = torch.device("cpu")
    inference.processor = _FakeProcessor()
    inference.model = _FakeModel()
    return inference


class DecoderPresetTests(unittest.TestCase):
    def test_presets_share_one_option_schema(self) -> None:
        keys = {frozenset(options) for options in DECODERS.values()}
        self.assertEqual(len(keys), 1)

    def test_original_presets_keep_their_settings(self) -> None:
        self.assertEqual(DECODERS["beam4_penalty"]["repetition_penalty"], 1.15)
        self.assertEqual(DECODERS["beam4_penalty_norepeat3"]["no_repeat_ngram_size"], 3)
        for name in ("greedy", "beam4", "beam4_penalty", "beam4_penalty_norepeat3"):
            self.assertEqual(DECODERS[name]["max_new_tokens"], 128)
            self.assertFalse(DECODERS[name]["suppress_special"])

    def test_phase1_grid_covers_beams_length_penalties_and_prefix(self) -> None:
        for tag, prefix in (("suppress", False), ("bos_suppress", True)):
            for beams in (4, 5):
                for suffix, length_penalty in (("_lp08", 0.8), ("", 1.0), ("_lp12", 1.2)):
                    options = DECODERS[f"beam{beams}_penalty_norepeat3_{tag}{suffix}"]
                    self.assertEqual(options["num_beams"], beams)
                    self.assertEqual(options["length_penalty"], length_penalty)
                    self.assertEqual(options["max_new_tokens"], 64)
                    self.assertTrue(options["suppress_special"])
                    self.assertEqual(options["bos_prefix"], prefix)


class GenerationArgumentTests(unittest.TestCase):
    def test_default_generation_has_no_suppression_or_prefix(self) -> None:
        inference = _fake_inference()
        inference.predict_images([Image.new("RGB", (8, 8))])
        call = inference.model.calls[0]
        self.assertNotIn("suppress_tokens", call)
        self.assertNotIn("decoder_input_ids", call)

    def test_suppress_and_bos_prefix_reach_generate(self) -> None:
        inference = _fake_inference()
        inference.predict_images([Image.new("RGB", (8, 8))] * 2, **DECODERS["beam4_bos_suppress"])
        call = inference.model.calls[0]
        self.assertEqual(call["suppress_tokens"], [0, 1])
        self.assertEqual(call["decoder_input_ids"].tolist(), [[0, 0], [0, 0]])
        self.assertEqual(call["max_new_tokens"], 64)


class MetricAndInspectionTests(unittest.TestCase):
    def test_strict_metrics_are_case_sensitive(self) -> None:
        self.assertEqual(compute_cer_wer(["Hello  World"], ["hello world"]), (0.0, 0.0))
        strict_cer, strict_wer = compute_cer_wer(["Hello  World"], ["hello world"], strict=True)
        self.assertAlmostEqual(strict_cer, 2 / 11)
        self.assertEqual(strict_wer, 1.0)

    def test_select_empty_rows_keeps_order_and_count(self) -> None:
        rows = [{"line_id": str(i), "prediction": "" if i % 2 else "x"} for i in range(10)]
        self.assertEqual([row["line_id"] for row in select_empty_rows(rows, 3)], ["1", "3", "5"])

    def test_describe_generation_flags_special_only_loops(self) -> None:
        loop = describe_generation([0, 0, 0, 0, 1, 1], ["<s>"] * 4 + ["<pad>"] * 2, {0, 1, 2}, 1)
        self.assertEqual(loop["length"], 4)
        self.assertTrue(loop["only_special_tokens"])
        text = describe_generation([0, 0, 5, 2], ["<s>", "<s>", "Hi", "</s>"], {0, 1, 2}, 1)
        self.assertFalse(text["only_special_tokens"])


if __name__ == "__main__":
    unittest.main()
