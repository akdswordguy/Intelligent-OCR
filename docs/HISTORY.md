# Project history

The dated record of what was built, in reverse order, moved out of the README
(step 5 of the closing phase). Each entry is the result and where the detail
lives; the numbers themselves were read from the `summary.json` of the run
named in the linked plan, never from memory.

Two things hold for every line below: **every decision was made on a
validation split**, and the IAM test split and the school_notebooks test split
were never read. Unless a row says otherwise, line metrics are
case-insensitive with whitespace collapsed (`src/metrics.py`), full IAM
validation is 2,078 lines, school_notebooks val is 451 lines, and the decoder
is `beam4_suppress`.

## 2026-12-10 — Writer-spelling correction
A second correction pass, independent of OCR confidence, so a word the model
read correctly but the writer misspelled (`goverment`) is caught too
(`src/application/spellcheck.py`). Every proposal is a tracked change: the app
keeps an exact transcript and a clean copy, and the export writes both. CER
and WER cannot judge it, because the benchmark transcripts keep the writers'
own mistakes, so it is measured as fixes vs damage: on school_notebooks val's
451 reference lines, **74 proposals, 64 correct, 10 misleading, 0 correctly
spelled words changed** (`outputs/evaluation/spellcheck_school_val_20261210_v2/`).
Spec and measurement: [INTELLIGENT_REVIEW_SPEC.md](INTELLIGENT_REVIEW_SPEC.md) §B2b.

## 2026-11-27 — B2 auto-correct, rescoring on the real benchmarks, v5 prepared
B2 (`src/application/autocorrect.py`) proposes a word only where the
recogniser was unsure: on school_notebooks val, CER unchanged at 7.87%, WER
19.55% → 19.41%, 0 harmful edits of 14. LM rescoring applied to the same
benchmarks moved almost nothing (school val WER 19.36% → 19.30%; real pages
71.31% → 69.62% end to end) against an 8-beam oracle of 13.97% WER, so the
recogniser itself has to improve. v4's bio2 regression was traced to the
transcript, not the model: v4 reads the margin bullets `bio2.txt` omits.
[IMPROVEMENT_PLAN.md](IMPROVEMENT_PLAN.md) Phase 3, [REAL_WORLD_PLAN.md](REAL_WORLD_PLAN.md) §4.

## 2026-11-25 — v4: the mixture works and costs
`stage1_v4_20261125/best_model` (epoch 3, early-stopped after 7). school
notebooks val CER 10.08% → **7.94%** and WER 23.85% → **19.64%**, but IAM
validation CER 3.10% → 4.36% and WER 7.93% → 10.23%, so the real-world gate
failed and the app kept v3. Real pages did not move (end-to-end CER 0.41).
That trade is what v5's hard IAM constraint (`--val-cer-limit`) exists to
prevent. [REAL_WORLD_PLAN.md](REAL_WORLD_PLAN.md) §4.

## 2026-11-22 — Real-photo training data, and boxes that fit the writing
The v4 mixture (`src/data/mixture.py`): IAM, GNHK, school_notebooks and
handwriting-font synthesis, with photo-realistic augmentation. Real-photo line
crops are masked to their own line's word polygons, so a dense page's
neighbours never appear in a crop its transcript does not mention. Separately,
recognition turned out to be sensitive to how much blank paper surrounds a
line: the app now trims every hand-drawn box back to the writing, and training
gained a crop-margin augmentation. The app moved to v3 with re-tuned
doubtful-word thresholds. [REAL_WORLD_PLAN.md](REAL_WORLD_PLAN.md) §5.

## 2026-11-21 — v3: both IAM targets met
`stage1_v3_20261121/best_model` (epoch 10, peak LR 1e-5). Full IAM validation:
**CER 3.10%, WER 7.93%**, 0% empty (strict 3.23% / 8.33%). This is still the
app's checkpoint. [IMPROVEMENT_PLAN.md](IMPROVEMENT_PLAN.md) Phase 2.

## 2026-10-27 — v2, and n-best LM rescoring
`stage1_v2_20261025/best_model` (epoch 1): full validation CER 5.36%, WER
12.43%, 0% empty — the CER target met, WER not, with about 85% of word errors
real misreadings. Phase 3 step 1 built word trigram LMs from WikiText-103 and
IAM train only (`src/lm/`); cross-fitted on writer halves, 8-best rescoring
gave WER 12.31% → 11.26%. Validation loss rose after epoch 1, which set v3's
lower peak LR. [IMPROVEMENT_PLAN.md](IMPROVEMENT_PLAN.md) Phases 2–3.

## 2026-10-25 — The Phase 2 training recipe
`scripts/train.py`: the label/start-token fix (`eos_start`), warmup and decay,
label smoothing, augmentation, and one preprocessing shared by training and
inference. Overfit and smoke tests pass.
[IMPROVEMENT_PLAN.md](IMPROVEMENT_PLAN.md) §4.

## 2026-10-18 … 2026-10-24 — Decoder presets, and the `<s>` loop
The first fine-tune (lr 5e-5, 3 epochs) scored CER 44.7% / WER 53.1% with
23.8% empty outputs: a decoding bug in which the model looped on `<s>`.
Suppressing `<s>` and `<pad>` at every step fixed it (a 32-line probe with
`no_repeat_ngram_size=3` gave CER 8.2%), and the named decoder presets in
`src/config.py` date from here. The MVP review app for pages and PDFs was
built alongside ([MVP.md](MVP.md)).

## Before that — Dataset, splits and model choice
IAM: 13,353 line samples, 657 writers, 1,539 forms; writer-independent splits
of 9,350 / 2,078 / 1,925, audited by `scripts/audit_dataset.py`.
`microsoft/trocr-base-stage1` was chosen deliberately over
`trocr-base-handwritten`, which had already been fine-tuned on IAM and so
cannot give an honest IAM number. The retired handwritten baseline's CER
6.07% / WER 32.01% is historical context only.
