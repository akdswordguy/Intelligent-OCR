"""Reusable TrOCR inference utilities for saved checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence, TypeVar, Union

import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from transformers.utils import logging

from src.data.preprocessing import prepare_line_image
from src.inference.word_confidence import LineConfidence, build_line_confidence
from src.training.recipe import read_recipe

logging.set_verbosity_error()

T = TypeVar("T")


class TrOCRInference:
    """Load a TrOCR checkpoint and run inference on a single image.

    Images get the preprocessing named in the checkpoint's ``ocr_recipe.json``
    (``native`` for checkpoints made before Phase 2), and decoding starts from
    the checkpoint's saved ``decoder_start_token_id``.
    """

    preprocessing: str = "native"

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
        self.preprocessing = str(read_recipe(self.checkpoint_path).get("preprocessing", "native"))
        self._configure_special_tokens()

    @classmethod
    def from_model(
        cls,
        model: VisionEncoderDecoderModel,
        processor: TrOCRProcessor,
        *,
        preprocessing: str,
        device: str | torch.device | None = None,
    ) -> "TrOCRInference":
        """Wrap a model already in memory (e.g. during training) without copying it."""
        inference = cls.__new__(cls)
        inference.checkpoint_path = ""
        inference.model = model
        inference.processor = processor
        inference.device = torch.device(device) if device is not None else next(model.parameters()).device
        inference.preprocessing = preprocessing
        inference._configure_special_tokens()
        return inference

    def _configure_special_tokens(self) -> None:
        tokenizer = self.processor.tokenizer
        # Old checkpoints saved start = <s> (0); Phase 2 "eos_start" checkpoints save </s> (2).
        if self.model.config.decoder_start_token_id is None:
            self.model.config.decoder_start_token_id = tokenizer.cls_token_id
        self.model.config.pad_token_id = tokenizer.pad_token_id
        self.model.config.eos_token_id = tokenizer.sep_token_id
        self.model.generation_config.decoder_start_token_id = self.model.config.decoder_start_token_id
        self.model.generation_config.pad_token_id = self.model.config.pad_token_id
        self.model.generation_config.eos_token_id = self.model.config.eos_token_id
        # trocr-base-stage1 ships use_cache=False; the KV cache changes speed only, not the output.
        self.model.generation_config.use_cache = True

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
        return self._generate(
            images,
            num_beams=num_beams,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            max_new_tokens=max_new_tokens,
            length_penalty=length_penalty,
            suppress_special=suppress_special,
            bos_prefix=bos_prefix,
        )

    def _generate(
        self,
        images: Sequence[Image.Image],
        *,
        num_beams: int,
        repetition_penalty: float,
        no_repeat_ngram_size: int,
        max_new_tokens: int,
        length_penalty: float,
        suppress_special: bool,
        bos_prefix: bool,
        **generate_kwargs: Any,
    ) -> Any:
        """Shared generation path; ``generate_kwargs`` go straight to ``model.generate``."""
        if num_beams < 1 or max_new_tokens < 1 or repetition_penalty <= 0:
            raise ValueError("num_beams and max_new_tokens must be positive; repetition_penalty must be greater than zero.")
        prepared = [prepare_line_image(image, self.preprocessing) for image in images]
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
                **generate_kwargs,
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
        def recognize_chunk(chunk: Sequence[Image.Image]) -> list[str]:
            generated_ids = self.generate_token_ids(chunk, **decoder_options)
            return [text.strip() for text in self.processor.batch_decode(generated_ids, skip_special_tokens=True)]

        return self._run_with_backoff(images, batch_size, recognize_chunk)

    def predict_nbest(
        self,
        images: Sequence[Image.Image],
        *,
        num_hypotheses: int,
        batch_size: int = 4,
        **decoder_options: Any,
    ) -> list[list[dict[str, object]]]:
        """Return the ``num_hypotheses`` best beams per image, best first, for rescoring.

        Each hypothesis has ``text``, ``log_prob`` (sum of the generated tokens'
        log-probabilities under the processed distribution, ``</s>`` included),
        ``score`` (the beam score, ``log_prob`` divided by length**length_penalty)
        and ``num_tokens``. The preset must use at least ``num_hypotheses`` beams.
        """
        num_beams = int(decoder_options.get("num_beams", 4))
        if not 1 <= num_hypotheses <= num_beams:
            raise ValueError(f"num_hypotheses must be between 1 and num_beams ({num_beams}).")
        tokenizer = self.processor.tokenizer

        def recognize_chunk(chunk: Sequence[Image.Image]) -> list[list[dict[str, object]]]:
            output = self._generate(
                chunk,
                num_beams=num_beams,
                repetition_penalty=decoder_options.get("repetition_penalty", 1.15),
                no_repeat_ngram_size=decoder_options.get("no_repeat_ngram_size", 0),
                max_new_tokens=decoder_options.get("max_new_tokens", 128),
                length_penalty=decoder_options.get("length_penalty", 1.0),
                suppress_special=decoder_options.get("suppress_special", False),
                bos_prefix=decoder_options.get("bos_prefix", False),
                num_return_sequences=num_hypotheses,
                output_scores=True,
                return_dict_in_generate=True,
            )
            transition = self.model.compute_transition_scores(
                output.sequences, output.scores, getattr(output, "beam_indices", None) if num_beams > 1 else None,
                normalize_logits=num_beams == 1,
            ).cpu()
            texts = [text.strip() for text in tokenizer.batch_decode(output.sequences, skip_special_tokens=True)]
            prefix_length = output.sequences.shape[1] - transition.shape[1]
            generated = output.sequences[:, prefix_length:].cpu()
            # Positions after </s> are padding with a zero transition score.
            lengths = (generated != tokenizer.pad_token_id).sum(dim=1).tolist()
            log_probs = transition.sum(dim=1).tolist()
            scores = output.sequences_scores.cpu().tolist() if getattr(output, "sequences_scores", None) is not None else log_probs
            results = []
            for line_index in range(len(chunk)):
                rows = range(line_index * num_hypotheses, (line_index + 1) * num_hypotheses)
                results.append([
                    {"text": texts[row], "log_prob": float(log_probs[row]), "score": float(scores[row]), "num_tokens": int(lengths[row])}
                    for row in rows
                ])
            return results

        return self._run_with_backoff(images, batch_size, recognize_chunk)

    def predict_with_confidence(
        self,
        images: Sequence[Image.Image],
        *,
        num_alternatives: int = 5,
        batch_size: int = 4,
        **decoder_options: Any,
    ) -> list[LineConfidence]:
        """Recognize lines with per-word confidence and beam alternatives.

        ``decoder_options`` are the keyword arguments of ``generate_token_ids``
        (e.g. ``**DECODERS[name]``). Beam search keeps ``num_alternatives``
        hypotheses; if the preset uses fewer beams, ``num_beams`` is raised to
        ``num_alternatives`` so every alternative is a real beam. The best beam
        therefore matches ``predict_images`` only when the preset already has at
        least ``num_alternatives`` beams. With ``num_alternatives=1`` and a
        greedy preset, decoding stays greedy. Word confidence is the lowest token
        probability in the word under the decoder's processed distribution
        (repetition penalty and n-gram blocking included).
        """
        if num_alternatives < 1:
            raise ValueError("num_alternatives must be positive.")
        options = dict(decoder_options)
        options["num_beams"] = max(int(options.get("num_beams", 4)), num_alternatives)
        is_beam_search = options["num_beams"] > 1
        tokenizer = self.processor.tokenizer
        special_ids = set(tokenizer.all_special_ids)

        def recognize_chunk(chunk: Sequence[Image.Image]) -> list[LineConfidence]:
            output = self._generate(
                chunk,
                num_beams=options["num_beams"],
                repetition_penalty=options.get("repetition_penalty", 1.15),
                no_repeat_ngram_size=options.get("no_repeat_ngram_size", 0),
                max_new_tokens=options.get("max_new_tokens", 128),
                length_penalty=options.get("length_penalty", 1.0),
                suppress_special=options.get("suppress_special", False),
                bos_prefix=options.get("bos_prefix", False),
                num_return_sequences=num_alternatives,
                output_scores=True,
                return_dict_in_generate=True,
            )
            # Beam scores are already log-softmaxed; greedy scores are raw logits.
            transition = self.model.compute_transition_scores(
                output.sequences,
                output.scores,
                getattr(output, "beam_indices", None) if is_beam_search else None,
                normalize_logits=not is_beam_search,
            ).cpu()
            sequences = output.sequences.cpu()
            # Transition scores cover generated steps only: the forced prefix
            # (decoder start, plus <s> with bos_prefix) is never scored.
            prefix_length = sequences.shape[1] - transition.shape[1]
            texts = [text.strip() for text in tokenizer.batch_decode(sequences, skip_special_tokens=True)]
            sequence_scores = (
                output.sequences_scores.cpu().tolist()
                if getattr(output, "sequences_scores", None) is not None
                else transition.sum(dim=1).tolist()
            )
            lines: list[LineConfidence] = []
            for line_index in range(len(chunk)):
                best = line_index * num_alternatives
                kept = [
                    (token_id, float(log_prob))
                    for token_id, log_prob in zip(sequences[best, prefix_length:].tolist(), transition[best].tolist())
                    if token_id not in special_ids
                ]
                lines.append(build_line_confidence(
                    tokens=tokenizer.convert_ids_to_tokens([token_id for token_id, _ in kept]),
                    log_probs=[log_prob for _, log_prob in kept],
                    tokens_to_string=tokenizer.convert_tokens_to_string,
                    text=texts[best],
                    beam_texts=texts[best:best + num_alternatives],
                    sequence_score=float(sequence_scores[best]),
                ))
            return lines

        return self._run_with_backoff(images, batch_size, recognize_chunk)

    def _run_with_backoff(
        self,
        images: Sequence[Image.Image],
        batch_size: int,
        recognize_chunk: Callable[[Sequence[Image.Image]], list[T]],
    ) -> list[T]:
        """Run ``recognize_chunk`` over ordered chunks, halving the chunk on CUDA OOM."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        if not images:
            return []
        results: list[T] = []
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
