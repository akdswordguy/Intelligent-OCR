"""TrOCR model configuration and construction for the Stage1 experiment."""

from transformers import TrOCRProcessor, VisionEncoderDecoderModel


MODEL_NAME = "microsoft/trocr-base-stage1"


def get_model(
    processor: TrOCRProcessor,
    model_name: str = MODEL_NAME,
    *,
    local_files_only: bool = False,
) -> VisionEncoderDecoderModel:
    """Load Stage1 and configure its decoder with the active tokenizer."""
    model = VisionEncoderDecoderModel.from_pretrained(model_name, local_files_only=local_files_only)
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.eos_token_id = processor.tokenizer.sep_token_id
    model.config.vocab_size = model.config.decoder.vocab_size
    model.generation_config.decoder_start_token_id = model.config.decoder_start_token_id
    model.generation_config.pad_token_id = model.config.pad_token_id
    model.generation_config.eos_token_id = model.config.eos_token_id
    return model
