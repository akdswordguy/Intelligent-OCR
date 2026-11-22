"""Unit coverage for the Phase 2 training recipe: labels, batching, loss, schedule, augmentation, preprocessing."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from scripts.train import parse_args
from src.config import DEFAULT_LABEL_FORMAT, RECIPE_FILENAME
from src.data.augmentation import MARGIN_HORIZONTAL_RANGE, MARGIN_VERTICAL_RANGE, LineAugmenter
from src.data.preprocessing import prepare_line_image
from src.inference.trocr_inference import TrOCRInference
from src.training.recipe import (
    IGNORE_INDEX, build_scheduler, collate_batch, decoder_start_token_id, encode_label,
    read_recipe, smoothed_loss, validation_subset_indices, write_recipe,
)


class FakeTokenizer:
    """RoBERTa-style ids: <s>=0, <pad>=1, </s>=2; one id per character."""

    bos_token_id = cls_token_id = 0
    pad_token_id = 1
    eos_token_id = sep_token_id = 2

    def __call__(self, text, add_special_tokens=True):
        return SimpleNamespace(input_ids=[0] + [10 + ord(c) % 50 for c in text] + [2])


def _line_image() -> Image.Image:
    image = Image.new("RGB", (400, 60), (230, 225, 210))
    ImageDraw.Draw(image).text((10, 20), "Handwritten line", fill=(40, 40, 60))
    return image


class LabelTests(unittest.TestCase):
    def test_default_follows_pretrained_convention(self):
        tokenizer = FakeTokenizer()
        self.assertEqual(DEFAULT_LABEL_FORMAT, "eos_start")
        self.assertEqual(decoder_start_token_id(tokenizer, "eos_start"), 2)
        labels = encode_label(tokenizer, "ab", "eos_start").tolist()
        self.assertNotEqual(labels[0], 0)  # no leading <s>: the decoder never learns to emit it
        self.assertEqual(labels[-1], 2)

    def test_legacy_and_ablation_formats(self):
        tokenizer = FakeTokenizer()
        self.assertEqual(encode_label(tokenizer, "ab", "legacy").tolist()[0], 0)
        self.assertEqual(decoder_start_token_id(tokenizer, "legacy"), 0)
        self.assertNotEqual(encode_label(tokenizer, "ab", "bos_start").tolist()[0], 0)
        self.assertEqual(decoder_start_token_id(tokenizer, "bos_start"), 0)
        with self.assertRaises(ValueError):
            encode_label(tokenizer, "ab", "unknown")

    def test_truncation_keeps_end_token(self):
        labels = encode_label(FakeTokenizer(), "x" * 50, "eos_start", max_length=8)
        self.assertEqual(len(labels), 8)
        self.assertEqual(labels[-1].item(), 2)

    def test_collate_pads_to_longest_with_ignore_index(self):
        batch = collate_batch([
            {"pixel_values": torch.zeros(3, 4, 4), "labels": torch.tensor([5, 6, 2])},
            {"pixel_values": torch.ones(3, 4, 4), "labels": torch.tensor([7, 2])},
        ])
        self.assertEqual(batch["pixel_values"].shape, (2, 3, 4, 4))
        self.assertEqual(batch["labels"].tolist(), [[5, 6, 2], [7, 2, IGNORE_INDEX]])


class LossAndScheduleTests(unittest.TestCase):
    def test_loss_matches_cross_entropy_and_ignores_padding(self):
        torch.manual_seed(0)
        logits = torch.randn(2, 3, 11)
        labels = torch.tensor([[1, 2, IGNORE_INDEX], [3, IGNORE_INDEX, IGNORE_INDEX]])
        expected = F.cross_entropy(logits[labels != IGNORE_INDEX], labels[labels != IGNORE_INDEX])
        self.assertAlmostEqual(smoothed_loss(logits, labels, 0.0).item(), expected.item(), places=5)
        # Smoothing penalises an over-confident correct prediction.
        confident = torch.full((1, 1, 11), -20.0)
        confident[0, 0, 4] = 20.0
        target = torch.tensor([[4]])
        self.assertGreater(smoothed_loss(confident, target, 0.1).item(), smoothed_loss(confident, target, 0.0).item())

    def test_warmup_then_linear_decay_to_zero(self):
        optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
        scheduler = build_scheduler(optimizer, total_steps=100, warmup_ratio=0.1)
        rates = []
        for _ in range(100):
            rates.append(scheduler.get_last_lr()[0])
            optimizer.step()
            scheduler.step()
        self.assertEqual(rates[0], 0.0)
        self.assertAlmostEqual(rates[10], 1.0)
        self.assertAlmostEqual(max(rates), 1.0)
        self.assertAlmostEqual(scheduler.get_last_lr()[0], 0.0)
        self.assertTrue(all(a >= b for a, b in zip(rates[10:], rates[11:])))

    def test_cosine_schedule_midpoint(self):
        optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
        scheduler = build_scheduler(optimizer, total_steps=110, warmup_ratio=10 / 110, kind="cosine")
        for _ in range(60):
            optimizer.step()
            scheduler.step()
        self.assertAlmostEqual(scheduler.get_last_lr()[0], 0.5, places=2)

    def test_validation_subset_is_fixed_and_sorted(self):
        first = validation_subset_indices(2078, 500, seed=42)
        self.assertEqual(first, validation_subset_indices(2078, 500, seed=42))
        self.assertEqual(len(set(first)), 500)
        self.assertEqual(first, sorted(first))
        self.assertEqual(validation_subset_indices(10, 500, seed=42), list(range(10)))

    def test_train_defaults_match_plan(self):
        args = parse_args([])
        self.assertEqual((args.batch_size * args.gradient_accumulation_steps, args.epochs, args.patience), (16, 20, 4))
        self.assertEqual((args.label_smoothing, args.warmup_ratio, args.weight_decay), (0.1, 0.1, 0.01))
        # Crop-margin augmentation follows --augment-prob unless it is set on its own.
        self.assertEqual((args.augment_prob, args.margin_prob), (0.5, None))
        self.assertTrue(args.gradient_checkpointing)


class AugmentationTests(unittest.TestCase):
    def test_probability_zero_is_identity(self):
        image = _line_image()
        self.assertIs(LineAugmenter(0.0)(image), image)

    def test_seeded_and_mild(self):
        image = prepare_line_image(_line_image(), "autocontrast_grayscale")
        first = LineAugmenter(1.0, seed=3)(image)
        second = LineAugmenter(1.0, seed=3)(image)
        self.assertEqual(first.tobytes(), second.tobytes())
        self.assertEqual(first.mode, "RGB")
        # Rotation and shear may enlarge the canvas a little, never shrink it a lot.
        self.assertGreaterEqual(first.width, image.width * 0.95)
        self.assertLess(first.height, image.height * 2.5)
        # The background stays paper-like.
        self.assertGreater(np.asarray(first.convert("L")).mean(), 180)

    def test_margin_pads_the_crop_without_touching_the_writing(self):
        image = prepare_line_image(_line_image(), "autocontrast_grayscale")
        padded = LineAugmenter(0.0, seed=5, margin_probability=1.0)(image)  # margin only

        def dark_pixels(picture):
            return int((np.asarray(picture.convert("L")) < 128).sum())

        self.assertGreater(padded.height, image.height)
        self.assertLessEqual(padded.height, image.height * (1 + 2 * MARGIN_VERTICAL_RANGE[1]) + 1)
        self.assertLessEqual(padded.width, image.width + image.height * 2 * MARGIN_HORIZONTAL_RANGE[1] + 1)
        # The writing is pasted in unchanged; the new margin is paper.
        self.assertEqual(dark_pixels(padded), dark_pixels(image))
        self.assertGreater(np.asarray(padded.convert("L")).mean(), 180)

    def test_margin_probability_defaults_to_the_shared_one_and_can_be_disabled(self):
        self.assertEqual(LineAugmenter(0.4).probability_of("margin"), 0.4)
        self.assertEqual(LineAugmenter(0.4, margin_probability=0.0).probability_of("margin"), 0.0)
        self.assertEqual(LineAugmenter(0.4).probability_of("rotate"), 0.4)
        image = prepare_line_image(_line_image(), "autocontrast_grayscale")
        self.assertIs(LineAugmenter(0.0, margin_probability=0.0)(image), image)
        self.assertIsNot(LineAugmenter(0.0, margin_probability=1.0)(image), image)
        with self.assertRaises(ValueError):
            LineAugmenter(0.5, margin_probability=1.5)


class EntityTests(unittest.TestCase):
    def test_metrics_decode_iam_entities(self):
        from src.metrics import compute_cer_wer
        self.assertEqual(compute_cer_wer(["&quot;yes&quot; &amp; no"], ['"yes" & no']), (0.0, 0.0))

    def test_dataset_labels_decode_entities(self):
        from src.data.trocr_dataset import IAMTrOCRDataset
        with tempfile.TemporaryDirectory() as name:
            csv_path = Path(name) / "split.csv"
            csv_path.write_text('image_path,text,writer_id,form_id,line_id\nx.png,"&quot;Hi&quot; &amp; bye",w,f,l\n', encoding="utf-8")
            dataset = IAMTrOCRDataset(csv_path, processor=None)
            self.assertEqual(dataset.text(0), '"Hi" & bye')


class PreprocessingTests(unittest.TestCase):
    def test_autocontrast_grayscale_is_idempotent(self):
        once = prepare_line_image(_line_image(), "autocontrast_grayscale")
        self.assertEqual(once.tobytes(), prepare_line_image(once, "autocontrast_grayscale").tobytes())
        self.assertEqual(prepare_line_image(_line_image().convert("L"), "native").mode, "RGB")

    def test_recipe_round_trip(self):
        with tempfile.TemporaryDirectory() as name:
            self.assertEqual(read_recipe(name), {})
            write_recipe(Path(name), {"preprocessing": "autocontrast_grayscale"})
            self.assertTrue((Path(name) / RECIPE_FILENAME).is_file())
            self.assertEqual(read_recipe(name)["preprocessing"], "autocontrast_grayscale")


class _RecordingProcessor:
    def __init__(self):
        self.tokenizer = FakeTokenizer()
        self.images = []

    def __call__(self, images, return_tensors):
        self.images.extend(images)
        return {"pixel_values": torch.zeros(len(images), 3, 4, 4)}


class _Model:
    def __init__(self, start):
        self.config = SimpleNamespace(decoder_start_token_id=start, pad_token_id=None, eos_token_id=None)
        self.generation_config = SimpleNamespace(decoder_start_token_id=None, pad_token_id=None, eos_token_id=None, use_cache=False)
        self.calls = []

    def parameters(self):
        return iter([torch.zeros(1)])

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return torch.tensor([[2, 5, 2]] * kwargs["pixel_values"].shape[0])


class InferenceRecipeTests(unittest.TestCase):
    def test_saved_start_token_is_respected_and_cache_enabled(self):
        inference = TrOCRInference.from_model(_Model(start=2), _RecordingProcessor(), preprocessing="native", device="cpu")
        self.assertEqual(inference.model.generation_config.decoder_start_token_id, 2)
        self.assertTrue(inference.model.generation_config.use_cache)
        legacy = TrOCRInference.from_model(_Model(start=None), _RecordingProcessor(), preprocessing="native", device="cpu")
        self.assertEqual(legacy.model.generation_config.decoder_start_token_id, 0)

    def test_checkpoint_preprocessing_is_applied(self):
        processor = _RecordingProcessor()
        inference = TrOCRInference.from_model(_Model(start=2), processor, preprocessing="autocontrast_grayscale", device="cpu")
        inference.generate_token_ids([_line_image()])
        red, green, blue = processor.images[0].split()
        self.assertEqual(red.tobytes(), blue.tobytes())  # grayscale
        self.assertEqual(np.asarray(processor.images[0].convert("L")).min(), 0)  # autocontrast


if __name__ == "__main__":
    unittest.main()
