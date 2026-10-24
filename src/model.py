"""TrOCR model configuration and construction for the Stage1 experiment."""

from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from src.config import DEFAULT_LABEL_FORMAT
from src.training.recipe import decoder_start_token_id


MODEL_NAME = "microsoft/trocr-base-stage1"


def get_model(
    processor: TrOCRProcessor,
    model_name: str = MODEL_NAME,
    *,
    label_format: str = DEFAULT_LABEL_FORMAT,
    local_files_only: bool = False,
) -> VisionEncoderDecoderModel:
    """Load Stage1 and set its special tokens to match ``label_format``.

    The decoder start token is what ``shift_tokens_right`` puts in front of the
    labels during training, and what generation starts from; it is saved in the
    checkpoint config so inference uses the same one.
    """
    model = VisionEncoderDecoderModel.from_pretrained(model_name, local_files_only=local_files_only)
    tokenizer = processor.tokenizer
    model.config.decoder_start_token_id = decoder_start_token_id(tokenizer, label_format)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.vocab_size = model.config.decoder.vocab_size
    model.config.decoder.use_cache = False  # training never needs the KV cache; generation turns it on
    model.generation_config.decoder_start_token_id = model.config.decoder_start_token_id
    model.generation_config.pad_token_id = model.config.pad_token_id
    model.generation_config.eos_token_id = model.config.eos_token_id
    return model
