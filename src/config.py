"""Shared generation presets used by evaluation, inference and training.

Every preset lists all options passed to ``TrOCRInference.predict_images``:

- ``suppress_special``: forbid ``<s>`` and ``<pad>`` at every generated step,
  which stops the ``<s> <s> <s>`` loop that decodes to an empty line.
- ``bos_prefix``: start decoding from ``[decoder_start, <s>]`` instead of
  ``[decoder_start]``. Checkpoints trained with labels that begin with ``<s>``
  always saw this two-token prefix during training.
"""

from __future__ import annotations


def decoder_preset(
    *,
    num_beams: int = 4,
    repetition_penalty: float = 1.0,
    no_repeat_ngram_size: int = 0,
    length_penalty: float = 1.0,
    max_new_tokens: int = 128,
    suppress_special: bool = False,
    bos_prefix: bool = False,
) -> dict[str, object]:
    return {
        "num_beams": num_beams,
        "repetition_penalty": repetition_penalty,
        "no_repeat_ngram_size": no_repeat_ngram_size,
        "length_penalty": length_penalty,
        "max_new_tokens": max_new_tokens,
        "suppress_special": suppress_special,
        "bos_prefix": bos_prefix,
    }


# Longest IAM label is 39 tokens including <s> and </s>; 64 leaves headroom
# while cutting runaway loops short.
PHASE1_MAX_NEW_TOKENS = 64

DECODERS: dict[str, dict[str, object]] = {
    "greedy": decoder_preset(num_beams=1),
    "beam4": decoder_preset(),
    "beam4_penalty": decoder_preset(repetition_penalty=1.15),
    "beam4_penalty_norepeat3": decoder_preset(repetition_penalty=1.15, no_repeat_ngram_size=3),
}

for _bos_prefix, _tag in ((False, "suppress"), (True, "bos_suppress")):
    DECODERS[f"beam4_{_tag}"] = decoder_preset(
        max_new_tokens=PHASE1_MAX_NEW_TOKENS, suppress_special=True, bos_prefix=_bos_prefix
    )
    for _beams in (4, 5):
        for _length_penalty, _suffix in ((0.8, "_lp08"), (1.0, ""), (1.2, "_lp12")):
            DECODERS[f"beam{_beams}_penalty_norepeat3_{_tag}{_suffix}"] = decoder_preset(
                num_beams=_beams,
                repetition_penalty=1.15,
                no_repeat_ngram_size=3,
                length_penalty=_length_penalty,
                max_new_tokens=PHASE1_MAX_NEW_TOKENS,
                suppress_special=True,
                bos_prefix=_bos_prefix,
            )


# Decoders offered in the desktop review app (scripts/run_ocr_app.py).
# The default is provisional: it was best on the 32-line smoke test for the
# current best_model. Replace it with the full-validation winner of Phase 1
# Run A. The *_bos_suppress presets match checkpoints trained with labels that
# start with <s>; re-check the default after the Phase 2 retrain.
APP_DECODER_CHOICES: tuple[str, ...] = (
    "beam5_penalty_norepeat3_bos_suppress",
    "beam4_penalty_norepeat3_bos_suppress",
    "beam4_penalty_norepeat3",
    "beam4_penalty",
)
APP_DEFAULT_DECODER = APP_DECODER_CHOICES[0]


# Word-level review flags (spec B1). A word is highlighted as doubtful when its
# confidence (lowest token probability) is below the threshold; the first word
# of a line gets a lower threshold because it scores low even when correct.
# Calibrated with scripts/tune_word_confidence.py on 500 validation lines
# (best_model, APP_DEFAULT_DECODER; fitted on 250 lines, reported on the other
# 250: 9.5% of correct words flagged, 60.4% of wrong words caught).
# Re-run the tuning after any retrain or decoder change.
DOUBTFUL_FIRST_WORD_THRESHOLD = 0.24
DOUBTFUL_WORD_THRESHOLD = 0.45


# Phase 2 training recipe (docs/IMPROVEMENT_PLAN.md section 4). Training and
# inference share these through scripts/train.py, IAMTrOCRDataset and the
# ocr_recipe.json file saved next to every new checkpoint.
#
# Label formats: which token starts decoding and whether labels keep the
# tokenizer's leading <s>. "eos_start" follows the pretrained trocr-base-stage1
# convention (decoder_start_token_id = </s> = 2, labels = tokens + </s>), so the
# decoder never sees <s> and cannot learn the <s> <s> <s> loop. "bos_start" is
# the ablation (start = <s>, no leading <s> in labels). "legacy" reproduces the
# old checkpoints (start = <s>, labels = <s> tokens </s>).
LABEL_FORMATS: dict[str, dict[str, object]] = {
    "eos_start": {"decoder_start": "eos", "leading_bos": False},
    "bos_start": {"decoder_start": "bos", "leading_bos": False},
    "legacy": {"decoder_start": "bos", "leading_bos": True},
}
DEFAULT_LABEL_FORMAT = "eos_start"

# Same preprocessing as the review app (grayscale + autocontrast).
TRAINING_PREPROCESSING = "autocontrast_grayscale"

# Per-epoch selection decoder: the Phase 1 decoder without the <s> prefix
# (new labels have no leading <s>). Pick the final decoder on full validation.
TRAINING_VALIDATION_DECODER = "beam4_penalty_norepeat3_suppress"
TRAINING_VALIDATION_SUBSET = 500

# Saved in every new checkpoint directory; read by TrOCRInference.
RECIPE_FILENAME = "ocr_recipe.json"
