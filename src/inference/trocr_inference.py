"""Reusable TrOCR inference utilities for saved checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence, Union

import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from transformers.utils import logging

logging.set_verbosity_error()


class TrOCRInference:
    """Load a TrOCR checkpoint and run inference on a single image."""

    def __init__(
        self,
        checkpoint_path: Union[str, Path],
        device: str | torch.device | None = None,
        *,
        local_files_only: bool = False,
    ):
        self.checkpoint_path = str(checkpoint_path)
        selected_device = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(selected_device)

        self.processor = TrOCRProcessor.from_pretrained(
            self.checkpoint_path, local_files_only=local_files_only
        )
        self.model = VisionEncoderDecoderModel.from_pretrained(
            self.checkpoint_path, local_files_only=local_files_only
        ).to(self.device)
        self.model.eval()

        self.model.config.decoder_start_token_id = self.processor.tokenizer.cls_token_id
        self.model.config.pad_token_id = self.processor.tokenizer.pad_token_id
        self.model.config.eos_token_id = self.processor.tokenizer.sep_token_id
        self.model.generation_config.decoder_start_token_id = self.model.config.decoder_start_token_id
        self.model.generation_config.pad_token_id = self.model.config.pad_token_id
        self.model.generation_config.eos_token_id = self.model.config.eos_token_id

    def generate_token_ids(
        self,
        images: Sequence[Image.Image],
        *,
        num_beams: int = 4,
        repetition_penalty: float = 1.15,
        no_repeat_ngram_size: int = 0,
        max_new_tokens: int = 128,
        length_penalty: float = 1.0,
        suppress_special: bool = False,
        bos_prefix: bool = False,
    ) -> torch.Tensor:
        """Generate raw token ids, including special tokens, for one image batch."""
        if num_beams < 1 or max_new_tokens < 1 or repetition_penalty <= 0:
            raise ValueError("num_beams and max_new_tokens must be positive; repetition_penalty must be greater than zero.")
        prepared = [image.convert("RGB") for image in images]
        pixel_values = self.processor(images=prepared, return_tensors="pt")["pixel_values"].to(self.device)
        tokenizer = self.processor.tokenizer
        extra: dict[str, object] = {}
        if suppress_special:
            extra["suppress_tokens"] = [tokenizer.bos_token_id, tokenizer.pad_token_id]
        if bos_prefix:
            prefix = [self.model.generation_config.decoder_start_token_id, tokenizer.bos_token_id]
            extra["decoder_input_ids"] = torch.tensor([prefix] * len(prepared), device=self.device)
        with torch.inference_mode():
            return self.model.generate(
                pixel_values=pixel_values,
                num_beams=num_beams,
                max_new_tokens=max_new_tokens,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                length_penalty=length_penalty,
                early_stopping=num_beams > 1,
                **extra,
            )

    def predict_image(
        self,
        image: Union[str, Path, Image.Image],
        **decoder_options: Any,
    ) -> str:
        """Recognize text from a single image file or PIL image object."""
        if isinstance(image, Image.Image):
            rgb_image = image.convert("RGB")
        else:
            with Image.open(image) as loaded_image:
                rgb_image = loaded_image.convert("RGB")
        return self.predict_images([rgb_image], batch_size=1, **decoder_options)[0]

    def predict_images(
        self,
        images: Sequence[Image.Image],
        *,
        batch_size: int = 4,
        **decoder_options: Any,
    ) -> list[str]:
        """Recognize an ordered image batch with conservative OOM backoff.

        The returned list always has the same order as ``images``. A CUDA OOM
        retries the failed chunk at half its size, down to one image, without
        changing model weights or the process environment. ``decoder_options``
        are the keyword arguments of ``generate_token_ids``.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        if not images:
            return []

        def recognize_chunk(chunk: Sequence[Image.Image]) -> list[str]:
            generated_ids = self.generate_token_ids(chunk, **decoder_options)
            return [text.strip() for text in self.processor.batch_decode(generated_ids, skip_special_tokens=True)]

        results: list[str] = []
        index = 0
        current_batch_size = min(batch_size, len(images))
        while index < len(images):
            size = min(current_batch_size, len(images) - index)
            try:
                results.extend(recognize_chunk(images[index:index + size]))
                index += size
            except RuntimeError as error:
                is_cuda_oom = self.device.type == "cuda" and "out of memory" in str(error).lower()
                if not is_cuda_oom or size == 1:
                    raise
                current_batch_size = max(1, size // 2)
                torch.cuda.empty_cache()
        return results


def predict_image(image_path: Union[str, Path, Image.Image], checkpoint_path: Union[str, Path], device: str | torch.device | None = None) -> str:
    """Convenience function for one-off image prediction."""
    return TrOCRInference(checkpoint_path=checkpoint_path, device=device).predict_image(image_path)
