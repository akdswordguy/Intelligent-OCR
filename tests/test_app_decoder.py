"""The review app must decode with a named preset, not TrOCR defaults."""

import sys
import unittest
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.application.mvp_pipeline import DocumentPage, LineRegion, PresetRecognizer, recognize_page  # noqa: E402
from src.config import APP_CHECKPOINT, APP_DECODER_CHOICES, APP_DEFAULT_DECODER, DECODERS  # noqa: E402
from src.training.recipe import read_recipe  # noqa: E402


class RecordingBackend:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def predict_image(self, image: Image.Image, **options: object) -> str:
        self.calls.append(options)
        return "recognized"


class AppDecoderTests(unittest.TestCase):
    def test_app_choices_are_known_presets(self) -> None:
        self.assertIn(APP_DEFAULT_DECODER, APP_DECODER_CHOICES)
        for name in APP_DECODER_CHOICES:
            self.assertIn(name, DECODERS)

    def test_default_preset_blocks_bos_loop(self) -> None:
        options = DECODERS[APP_DEFAULT_DECODER]
        self.assertTrue(options["suppress_special"] or options["no_repeat_ngram_size"])

    def test_app_presets_fit_eos_start_checkpoint(self) -> None:
        # eos_start checkpoints never saw <s>: no <s> prefix, and <s> stays suppressed.
        self.assertEqual(APP_DEFAULT_DECODER, "beam4_suppress")
        for name in APP_DECODER_CHOICES:
            self.assertTrue(DECODERS[name]["suppress_special"], name)
            self.assertFalse(DECODERS[name]["bos_prefix"], name)
        recipe = read_recipe(APP_CHECKPOINT)
        if not recipe:
            self.skipTest(f"{APP_CHECKPOINT} is not present (outputs/ is not in git).")
        self.assertEqual(recipe["label_format"], "eos_start")

    def test_page_ocr_passes_preset_options(self) -> None:
        backend = RecordingBackend()
        page = DocumentPage(1, Image.new("RGB", (800, 600), "white"), (600.0, 450.0))
        page.regions = [LineRegion((10, 10, 700, 60)), LineRegion((10, 80, 700, 130))]
        recognize_page(page, PresetRecognizer(backend, DECODERS[APP_DEFAULT_DECODER]))
        self.assertEqual(len(backend.calls), 2)
        for call in backend.calls:
            self.assertEqual(call, DECODERS[APP_DEFAULT_DECODER])


if __name__ == "__main__":
    unittest.main()
