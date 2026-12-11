"""Shared generation presets used by evaluation, inference and training.

Every preset lists all options passed to ``TrOCRInference.predict_images``:

- ``suppress_special``: forbid ``<s>`` and ``<pad>`` at every generated step,
  which stops the ``<s> <s> <s>`` loop that decodes to an empty line.
- ``bos_prefix``: start decoding from ``[decoder_start, <s>]`` instead of
  ``[decoder_start]``. Checkpoints trained with labels that begin with ``<s>``
  always saw this two-token prefix during training.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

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

# Phase 3 n-best lists for LM rescoring: 8 beams, all returned (evaluator --nbest 8).
DECODERS["beam8_suppress"] = decoder_preset(num_beams=8, max_new_tokens=PHASE1_MAX_NEW_TOKENS, suppress_special=True)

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


# Checkpoint loaded by the desktop review app: the v5 mixture run (stage1_v5,
# epoch 8 of 8, eos_start labels, IAM 55% / GNHK 20% / school 10% / synthetic
# 15% at peak LR 5e-6). Full splits, beam4_suppress, from
# outputs/evaluation/release_20261211/comparison.json:
#   IAM validation (2,078 lines)      CER 3.22%  WER  8.10%  (strict 3.34% / 8.49%)
#   school_notebooks val (451 lines)  CER 6.39%  WER 16.76%
#   real pages (50 lines, end to end) CER 40.60% WER 74.68%
# It replaced stage1_v3_20261121/best_model on 2026-12-11 on both release
# gates: IAM CER <= 3.4% and WER < 10%, school WER below v4's 19.64%. v3 is
# still 0.12 CER points better on IAM; v5 is 3.69 points better on school.
# The doubtful-word thresholds below were retuned for it.
APP_CHECKPOINT = PROJECT_ROOT / "outputs" / "checkpoints" / "stage1_v5_20261210" / "best_model"

# Decoders offered in the desktop review app (scripts/run_ocr_app.py). The
# default won full validation for APP_CHECKPOINT (tied with the n-gram-blocking
# preset, which is slower). Only *_suppress presets: eos_start checkpoints never
# saw <s>, so the *_bos_suppress prefix and unsuppressed presets do not fit them.
APP_DECODER_CHOICES: tuple[str, ...] = (
    "beam4_suppress",
    "beam4_penalty_norepeat3_suppress",
    "beam5_penalty_norepeat3_suppress",
)
APP_DEFAULT_DECODER = APP_DECODER_CHOICES[0]


# Word-level review flags (spec B1). A word is highlighted as doubtful when its
# confidence (lowest token probability) is below the threshold; the first word
# of a line has its own threshold (the old checkpoints scored it low even when
# correct; APP_CHECKPOINT does not, so the two are now close).
# Calibrated with scripts/tune_word_confidence.py on 500 validation lines, seed
# 13 (APP_CHECKPOINT, APP_DEFAULT_DECODER; the `first_word` rule, which is what
# low_confidence_flags implements - fitted on 250 lines, reported on the other
# 250).
#
# **Tuned for precision, not recall, since 2026-12-11** (FINAL_APP_SPEC §4).
# The draft is fully editable and the user reads it anyway, so a missed error is
# cheap - they just fix it - while a false alarm is expensive, because yellow
# that is usually wrong stops being read at all. Budget: 3.5% of correct words.
#   v5, budget 3.5%:  0.40 / 0.26 -> 3.3% of correct words flagged, 44.8% of
#                     errors caught, 51.6% of flags real
#                     (word_confidence_val500_budget035_stage1_v5_20261211_v2)
#   v5, budget 9%:    0.40 / 0.59 -> 9.2% flagged, 77.6% caught, 39.9% real
#                     (word_confidence_val500_budget09_stage1_v5_20261211)
# The recall-tuned 9% row is what v3 shipped (0.61 / 0.50, 9.2% flagged, 74.3%
# caught); moving to 3.5% gives up about a third of the errors caught to flag
# a third as many words. (stage1_v2 used 0.53 / 0.50 from the 20261027 run.)
#
# **The `doubtful` rule is the preferred rule for the UI phase** (decided
# 2026-12-11, FINAL_APP_SPEC section 4): 0.25 / 0.25 plus a 0.31 cut on words
# already marked doubtful catches 50.4% of errors at 3.7% flagged - 5.6 points
# more errors for 0.4 points more yellow than the rule shipped above, so a
# strictly better trade at the same budget. It is not shipped yet only because
# low_confidence_flags takes two thresholds and this rule needs a third (a
# second, lower cut applied only to already-doubtful words). Adopt it when the
# review UI is built; the numbers can be re-checked on the existing words.csv
# without decoding. Re-run the tuning after any retrain or decoder change.
DOUBTFUL_FIRST_WORD_THRESHOLD = 0.40
DOUBTFUL_WORD_THRESHOLD = 0.26


# B2 auto-correct (src/application/autocorrect.py). Tuned on school_notebooks
# **val** (451 lines, stage1_v4_20261125, beam4_suppress, WikiText-103 LM):
# CER 7.87% unchanged, WER 19.55% -> 19.41%, 14 edits of which 4 helpful,
# 0 harmful, 10 neutral
# (outputs/evaluation/autocorrect_school_val_v4_20261127/sweep.json).
# The ceiling is what keeps it safe: only words the recogniser is under 30%
# sure of are candidates at all. Raising it to 0.40 already costs harmful
# edits. Retune after any retrain, like the B1 thresholds above.
#
# **STALE as of 2026-12-11:** these are v4's numbers, and APP_CHECKPOINT is now
# v5. B1 above was retuned for v5; B2 and the writer-spelling pass below were
# not. They are gated on OCR confidence, which v5 calibrates differently, so
# the edit counts above no longer describe what the app will do. The commands
# are in docs/REAL_WORLD_PLAN.md step 3. Nothing in the sealed test run
# (step 4) touches either pass - both evaluators score raw OCR - so this does
# not affect the reported test metrics.
AUTOCORRECT_CONFIDENCE_CEILING = 0.30
AUTOCORRECT_MIN_GAIN = 2.0
AUTOCORRECT_MAX_EDIT_DISTANCE = 1
AUTOCORRECT_MIN_LENGTH = 4
AUTOCORRECT_LEXICON_SIZE = 50_000
# For real documents, prefer WikiText alone: the IAM-train LM partly recalls
# IAM passages (IMPROVEMENT_PLAN Phase 3).
AUTOCORRECT_LM = PROJECT_ROOT / "outputs" / "lm" / "wikitext103_3gram_20261027"


# Writer-spelling pass (src/application/spellcheck.py). A separate pass from
# B2: it reads the final text with no OCR gate at all, so a word the model read
# confidently and correctly ("recieve") is still questioned. Its dictionary is
# the top-N frequency lexicon, not the LM vocabulary, because WikiText-103
# itself contains "teh", "wich" and "untill".
#
# It cannot be tuned on CER/WER: the benchmark transcripts keep the writers'
# own mistakes, so fixing one *raises* WER. Measured instead by
# scripts/evaluate_spellcheck.py as spelling errors fixed vs correct words
# wrongly changed, on a hand-checked sample. See docs/IMPROVEMENT_PLAN.md.
SPELLCHECK_MIN_GAIN = 3.0
SPELLCHECK_MAX_EDIT_DISTANCE = 1
# Five, not B2's four: at four letters the words that reach this pass are
# mostly fragments of a word broken over two lines ("gies" of "technolo-gies")
# and abbreviations, and each has a plausible real word one edit away.
SPELLCHECK_MIN_LENGTH = 5
SPELLCHECK_LEXICON_SIZE = AUTOCORRECT_LEXICON_SIZE
# A word the LM has seen anywhere is left alone even when it is outside the
# lexicon: see SpellSettings.require_unseen for what that is worth, measured.
SPELLCHECK_REQUIRE_UNSEEN = True
# The same LM as B2; the spelling pass loads it lazily in the review app.
SPELLCHECK_LM = AUTOCORRECT_LM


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
