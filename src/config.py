"""Shared generation presets used by evaluation, inference and training.

Every preset lists all options passed to ``TrOCRInference.predict_images``:

- ``suppress_special``: forbid ``<s>`` and ``<pad>`` at every generated step,
  which stops the ``<s> <s> <s>`` loop that decodes to an empty line.
- ``bos_prefix``: start decoding from ``[decoder_start, <s>]`` instead of
  ``[decoder_start]``. Checkpoints trained with labels that begin with ``<s>``
  always saw this two-token prefix during training.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _project_root() -> Path:
    """Where the model, the language model and the data live.

    In a PyInstaller build ``__file__`` points inside the unpacked bundle, which
    is a temporary folder that holds the code and nothing else - so the usual
    parents[1] would send every path constant somewhere that has no ``outputs``
    directory. A frozen app looks beside its own executable instead, which is
    where the release layout puts them:

        IntelligentOCR.exe
        outputs/checkpoints/stage1_v5_20261210/best_model/
        outputs/lm/wikitext103_3gram_20261027/

    An ``INTELLIGENT_OCR_ROOT`` in the environment overrides both, so a build
    can be pointed at a model kept elsewhere without being rebuilt.
    """
    override = os.environ.get("INTELLIGENT_OCR_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


PROJECT_ROOT = _project_root()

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

# Greedy for an eos_start checkpoint. Identical to beam4_suppress in every
# setting but the beam count, so a comparison of the two isolates beam search
# alone; the plain "greedy" preset above differs in max_new_tokens and
# suppress_special as well and does not fit an eos_start checkpoint.
DECODERS["greedy_suppress"] = decoder_preset(
    num_beams=1, max_new_tokens=PHASE1_MAX_NEW_TOKENS, suppress_special=True
)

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
# **The `doubtful` rule is shipped since 2026-12-11** (FINAL_APP_SPEC section 4,
# adopted as the UI phase began). A word is flagged when its confidence is below
# the plain threshold, *or* when some other beam reads that position differently
# ("doubtful") and its confidence is below the higher `BEAM` cut. The second
# clause is why this rule needs three numbers rather than two.
#
# Re-checked on the same words.csv, no decoding, held-out 250 lines:
#   rule        first  other  doubt |  correct flagged  errors caught  precision
#   single       0.26   0.26    -   |            2.9%          40.6%      52.7%
#   first_word   0.40   0.26    -   |            3.3%          44.8%      51.6%
#   doubtful     0.25   0.25   0.31 |            3.7%          50.3%      51.8%
#
# So 5.6 points more errors caught for 0.4 points more yellow, at the same
# precision - a strictly better trade inside the same 3.5% budget. The
# `first_word` rule it replaces (0.40 / 0.26) was shipped for the few hours
# between the v5 release and the UI work starting.
#
# One correction: FINAL_APP_SPEC and the earlier note here said 50.4% of errors
# caught. The summary.json says 0.5034965, which is 50.3%. The spec has been
# fixed; the difference changes nothing but the record should match the file.
#
# Re-run scripts/tune_word_confidence.py after any retrain or decoder change.
DOUBTFUL_FIRST_WORD_THRESHOLD = 0.25
DOUBTFUL_WORD_THRESHOLD = 0.25
# Applied only to words some other beam reads differently (WordConfidence.doubtful).
# Higher than the two above on purpose: beam disagreement is itself evidence, so
# a doubtful word needs less confidence lost before it is worth flagging.
DOUBTFUL_BEAM_THRESHOLD = 0.31


# B2 auto-correct (src/application/autocorrect.py). **Retuned for v5 on
# 2026-12-11** on school_notebooks val (451 lines, stage1_v5_20261210,
# beam4_suppress, WikiText-103 LM):
# CER 6.33% -> 6.31%, WER 16.59% -> 16.51%, 12 edits of which 3 helpful,
# **0 harmful**, 9 neutral
# (outputs/evaluation/autocorrect_school_val_v5_20261211/sweep.json).
#
# v4's settings (ceiling 0.30, gain 2.0, length 4) **fail the gate on v5**:
# they give CER 6.33% -> 6.34% (up) with 4 helpful against 4 harmful edits.
# v5 is better calibrated, so a 0.30 ceiling now admits words it reads
# correctly. The ceiling is what keeps this pass safe: only words the
# recogniser is under 20% sure of are candidates at all.
#
# Edit distance stays 1. Distance 2 was swept and is uniformly worse - it
# raises CER at every ceiling and adds harmful edits.
#
# **Be honest about the size of this effect.** 3 helpful edits in 451 lines is
# 0.08 WER points. B2 passes its gate (lowers WER, does not raise CER, no
# harmful edits) but it is close to a no-op on v5, because a more accurate
# recogniser leaves fewer low-confidence words to repair. It is kept because
# it is free at inference time and cannot now do damage, not because it moves
# the headline numbers. Retune after any retrain, like the B1 thresholds.
AUTOCORRECT_CONFIDENCE_CEILING = 0.20
AUTOCORRECT_MIN_GAIN = 3.0
AUTOCORRECT_MAX_EDIT_DISTANCE = 1
AUTOCORRECT_MIN_LENGTH = 6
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
#
# **MIN_GAIN raised from 3.0 to 10.0 on 2026-12-11**, the one real change this
# retune produced. Two independent samples agree on it:
#
# - On v5's OCR output (school_notebooks val, 451 lines) gain 3.0 proposed 20
#   edits, of which 5 concerned writer spelling: **1 correct, 4 misleading** -
#   a different real word from the one the writer meant. Four of those five
#   were word fragments or truncations ("duate" of "graduate", "factured" of
#   "manufactured", "healths" for "health", "legaly" for "legally"), exactly
#   the failure this pass is most prone to. At gain 10.0 all four are gone and
#   the one correct fix survives: **1 fixed, 0 misleading, precision 100%**
#   (outputs/evaluation/spellcheck_school_val_v5_20261211{,_gain10}/).
# - Rule-fitting on five examples proves nothing, so the threshold was checked
#   against the **74 hand-labelled reference-source proposals** from 2026-12-10
#   (64 fixed / 10 misleading at gain 3.0). There it keeps **43 fixed against
#   1 misleading, precision 86.5% -> 97.7%**, at the cost of 21 of the 64
#   fixes. Gain 12.0 reaches 25 / 0, which buys the last misleading proposal
#   for 18 more lost fixes - not worth it.
#
# The trade is deliberate and matches B1's: a misleading suggestion is worse
# than a missed one, because it reads as if it belonged and the user has no
# reason to doubt it. Note that the **reference-source measurement does not
# depend on the checkpoint** - it proposes over the transcripts - so the 2026-12-10
# figures were never stale; only the OCR-source behaviour needed re-measuring.
SPELLCHECK_MIN_GAIN = 10.0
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


# Grammar pass by confusion set (src/application/grammar.py), Route A of
# FINAL_APP_SPEC's grammar section. Proposes a different member of a fixed
# confusion group ("their"/"there"/"they're") when the LM prefers it by
# GRAMMAR_MIN_GAIN nats of context log-probability.
#
# It exists because the spelling pass cannot reach these words at all: that
# pass only touches words the LM has never seen, and every member of every
# confusion set is among the commonest words in English.
#
# Tuned for precision on 2026-12-11, the same way SPELLCHECK_MIN_GAIN was: a
# wrong suggestion is worse than a missed one, because it reads as if it
# belonged. Two measurements, scripts/evaluate_grammar.py
# (outputs/evaluation/grammar_v1_20261211/summary.json):
#
#   benchmarks/grammar_confusion_v1.csv, 50 hand-written lines, 36 with an error
#     gain   said  fixed  wrong  misleading  precision  recall
#      4.0     25     24      0           1      96.0%   66.7%
#      6.0     20     19      0           1      95.0%   52.8%
#      8.0     15     15      0           0     100.0%   41.7%
#     10.0      8      8      0           0     100.0%   22.2%
#
#   control: IAM validation transcripts, 2,078 lines / 16,095 words of ordinary
#   correct English, where every proposal is a candidate false alarm
#      4.0     11 proposals (0.68 per 1000 words)  - hand-checked: 9 false alarms,
#                                                    2 real errors in the source
#      6.0      1 proposal  (0.06)                 - a false alarm
#      8.0      0 proposals (0.00)
#
#   second control: v5's **OCR output** on school_notebooks val, 451 lines /
#   3,601 words. The transcript control cannot see a misread word landing
#   inside a confusion group, which is a worse failure than either error alone
#   - the pass argues confidently about a word that was never written.
#      4.0      3 proposals (0.83 per 1000 words), 0 on a misread word
#      6.0      0 proposals (0.00)
#      8.0      0 proposals (0.00)
#   Without GRAMMAR_SKIP_DOUBTFUL those become 7 (1.94) and 1 (0.28), with
#   **3 of the 7 sitting on a misread word** - "creative" read as "a active",
#   then a proposal about the "a". The OCR-output rate at gain 4.0 is nearly
#   three times the transcript rate (1.94 against 0.68), so the transcript
#   control understates the risk on its own.
#
# **8.0 is chosen.** It is the lowest threshold with no damage on either
# sample. The control is what decided it: on the 50-line set, 4.0 also shows
# zero correct words changed, but that set has only 14 correct lines (~120
# words) and simply cannot see a false-alarm rate. 16,095 words of real English
# can, and at 4.0 it finds roughly one spurious highlight per 1,800 words -
# about one per page. The hand-built set alone would have chosen 4.0 and been
# wrong.
#
# Recall is therefore 41.7% on the error set, and that number is optimistic:
# the set was written by the same hand that chose the threshold.
GRAMMAR_MIN_GAIN = 8.0
GRAMMAR_MAX_ALTERNATIVES = 4
# Never judge a word the recogniser is unsure it read. The pass asks "did the
# writer choose the wrong word?", which is the wrong question when we do not
# know what the writer wrote. Defence in depth: at GRAMMAR_MIN_GAIN = 8.0 the
# pass makes no proposals on recognised text at all, so this changes nothing
# today. It matters if the threshold is lowered or a retrain moves the
# confidence calibration. Measured at gain 4.0, where it removes 4 of 7
# proposals on school_notebooks val OCR output.
GRAMMAR_SKIP_DOUBTFUL = True
# The same LM as B2 and the spelling pass. Never an IAM-train LM: it partly
# recalls IAM passages (IMPROVEMENT_PLAN Phase 3).
GRAMMAR_LM = AUTOCORRECT_LM
# On since 2026-12-11: at gain 8.0 the pass makes zero proposals on 16,095
# words of correct transcripts and zero on 3,601 words of real OCR output,
# while fixing 15 of 36 errors on the hand-built set with no damage.
GRAMMAR_ENABLED = True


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
