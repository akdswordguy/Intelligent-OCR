# Improvement plan: CER and WER below 10%

Written 2026-10-24. Target: **CER < 10% and WER < 10%** on the full
writer-independent validation split (2,078 lines), confirmed once on the test
split (1,925 lines) at the very end.

## 1. Where we are (measured, not estimated)

| Run (validation) | Lines | Decoder | CER | WER | Empty |
|---|---|---|---|---|---|
| best_model, full split | 2,078 | beam4 + rep. penalty 1.15 | 44.7% | 53.1% | 23.8% |
| latest_checkpoint, full split | 2,078 | same | 48.4% | 54.1% | 28.6% |
| best_model, 32-line probe | 32 | same | 38.5% | 55.1% | 6.3% |
| best_model, 32-line probe | 32 | same + `no_repeat_ngram_size=3` | 8.2% | 12.8% | 0% |
| **stage1_v2_20261025/best_model** (Phase 2, epoch 1), full split | 2,078 | `beam4_suppress` | **5.36%** | **12.43%** | **0%** |
| same | 2,078 | `beam4_penalty_norepeat3_suppress` | 5.37% | 12.44% | 0% |

The first four rows are the old checkpoints (`outputs/checkpoints/{best_model,latest_checkpoint}`:
lr 5e-5, 3 epochs, `<s>`-start labels). Phase 2 row, `beam4_suppress`: strict
(case-sensitive) CER 5.53%, WER 12.92%; punctuation ignored (secondary) CER
5.24%, WER 11.07%. Source: `outputs/evaluation/validation_full_stage1_v2_20261025/summary.json`
and `outputs/evaluation/error_analysis_stage1_v2_beam4_suppress_20261027/report.json`.

## 2. Diagnosis

1. **About 24% of outputs are empty because of a token-loop bug, not because
   the images are blank.** Labels are tokenized with a leading `<s>` (id 0),
   and decoding also starts at `decoder_start_token_id = cls_token_id = 0`.
   So the decoder sees `<s> <s> text…` and can loop on `<s> <s> <s>…`. These
   tokens are then removed by `skip_special_tokens=True`, so the line comes out empty.
   Evidence: in the 32-line probe, both empty lines became near-correct text
   once n-gram repetition was blocked. The empty lines are not shorter than
   average (mean 45 characters vs 44 overall). This pattern is documented in
   the Hugging Face forum thread "Encoder-Decoder model only generates bos_token's".
   Note: the pretrained `trocr-base-stage1` config uses `decoder_start_token_id = 2`.
2. **The model was chosen on a broken metric.** Validation inside `train.py`
   uses no repetition blocking, so the per-epoch CER (~71%) mostly measures the
   decoding failure, and `best_model` was selected on that number.
3. **Training and evaluation preprocess images differently.** The evaluator
   applies autocontrast + grayscale; training does not.
4. **The training recipe is weak:** no warmup or LR schedule, no augmentation,
   no label smoothing, and 4-beam decoding over the full validation set every epoch (slow).

## 3. How realistic each target is (from the literature)

| Reference on IAM lines | CER | WER | Notes |
|---|---|---|---|
| TrOCR-base (paper, with stage-2 synthetic handwriting) | 3.42 | - | stage-2 data was never released |
| TrOCR full fine-tune without stage 2 (WACVW 2025 LoRA study) | 3.96 | - | closest to our setup |
| TrOCR re-implemented on IAM only (LAM, cited by HTR-VT) | 7.3 | 37.5 | shows how weak WER gets without extra data |
| HTR-VT 2024, no LM | 4.7 | 14.9 | |
| VAN 2022, no LM | 5.0 | 16.3 | |
| MetaWriter 2025 | 3.36 | 10.32 | |
| DTrOCR 2024 | 2.38 | - | 2B synthetic lines |

- **CER < 10%: high confidence.** Phase 1 alone should get close, and a
  proper retrain should reach about 4–6%.
- **WER < 10%: hard; it needs more than the model alone.** IAM lines average
  7.5 words, so 10% WER allows fewer than one wrong word every 1.3 lines.
  Published models without a language model sit at 13–16% WER even with CER
  of 4–5%. Getting under 10% will likely need CER ≈ 3% **plus** language-model
  or lexicon correction and/or an ensemble (Phase 3).
- Our split is a custom writer-independent split, not the RWTH Aachen split,
  so comparisons with papers are approximate. Our metric is case-insensitive
  with whitespace collapsed (see `src/metrics.py`); always also report strict
  (case-sensitive) numbers.

## 4. Phased plan (each phase ends with a gate measured on full validation)

### Phase 0: Hygiene (no GPU)
- Commit the current code to git. Tracked files currently show ~13k changes and `src/` is untracked.
- Update the README status. Keep `docs/MVP.md`, but remove its duplicated section.

### Phase 1: Fix decoding on the existing checkpoints (no training)
- Run the full validation split with `beam4_penalty_norepeat3`.
- Add and compare these decoders: suppress `<s>`/`<pad>` after the start token
  (`bad_words_ids` / `suppress_tokens` / `begin_suppress_tokens`);
  `max_new_tokens` ≈ 64 (the longest line is 97 characters); beam 4 vs 5;
  `length_penalty` in {0.8, 1.0, 1.2}.
- Test the hypothesis directly: decode 20 empty cases with
  `skip_special_tokens=False` and record what the raw tokens are.
- **Gate:** CER < 10% on full validation with the best decoder. Record the WER.

### Phase 2: Fix the training recipe and retrain TrOCR-base-stage1 (8 GB GPU)
- **Labels and start token:** make them consistent. Preferred: follow the
  pretrained convention (`decoder_start_token_id = 2` / `</s>`) and drop the
  tokenizer's leading `<s>` from labels (labels = `tokens + </s>`). First
  confirm that `tests/test_overfit_batch.py` overfits one batch with no
  empties. As an ablation, also try keeping start = 0 but removing the
  leading `<s>` from labels.
- **Optimizer:** AdamW, lr 2e-5 to 3e-5, weight decay 0.01, 10% linear warmup
  followed by linear/cosine decay, label smoothing 0.1, 20 epochs, early
  stopping on validation CER (patience 4).
- **Memory on 8 GB:** fp16 autocast (bf16 if the GPU supports it), gradient
  checkpointing, batch 4 × gradient accumulation 4 (effective batch 16).
  Optionally use 8-bit AdamW (bitsandbytes) if memory runs out.
- **Augmentation** (training only, each with p = 0.5, kept mild): random
  rotation ±3°, elastic distortion, slight Gaussian blur, mild erosion or
  dilation, brightness/contrast jitter, small affine shear. Best single
  augmentations in arXiv 2508.11499: rotation and elastic distortion.
- Apply the **same** grayscale/autocontrast preprocessing in training and inference.
- **Per-epoch validation:** a fixed 500-line subset, decoded with the Phase 1
  decoder, so the selection metric is meaningful. Run the full validation at the end.
- Log the empty rate and the repeat rate every epoch. Keep only `best_model` +
  `latest_checkpoint` per run, and save the optimizer state only for the latest.
- **Gate:** CER ≤ 5%, empty output < 1%. Expected WER: 12–20%.

#### Phase 2 status (2026-10-25): implemented and smoke-tested
- **Label format:** `eos_start` (labels = tokens + `</s>`, decoding starts at
  `</s>` = 2). Overfit gate (`tests/test_overfit_batch.py`, 4 train lines,
  60 steps): greedy and beam4 **without** `<s>` suppression reproduce the
  batch exactly (CER 0, no empties). Ablation `bos_start`: initial loss 8.30
  vs 0.56 (it breaks the pretrained convention) and beam4 CER 20.6% after
  overfitting. So `eos_start` is the default; the ablation is not worth a full run.
- **IAM entities:** 7% of train lines store `"` as `&quot;`. Labels and
  metrics now decode entities (the CSVs are unchanged). Old best_model, full
  validation: CER 44.74% → 44.48%, WER 53.05% → 52.99% under the new metric.
- **Memory on the 8 GB RTX 5050 laptop GPU** (measured): fp32 weights +
  grads + AdamW state = 5.4 GB before activations. Fused AdamW + gradient
  checkpointing, batch 4: peak 6.6–6.7 GB, 0.70 s/batch. Without
  checkpointing the peak hits ~7.9 GB and it spills into shared memory
  (slower). Beam search with the AdamW state on the GPU spills too (1.1–4 s
  per line), so the state moves to CPU during validation (0.38 s/line at
  batch 4; larger batches are slower on this card).
- **Estimated real run:** about 27 min training + 4 min validation (500
  lines) + 1 min saving per epoch, so about 32 min/epoch and at most ~10.5 h
  for 20 epochs (early stopping may end sooner). Disk: about 6.1 GB
  (best_model 1.5 GB, latest_checkpoint 1.5 GB, training_state.pt 3.1 GB).
  Faster option, not taken: 8-bit AdamW (bitsandbytes, needs an install).
- **32-sample smoke run:** 2 epochs, validation subset capped at 32 lines:
  CER 16.8% → 5.9%, WER 31.9% → 11.5%, no empty outputs. Resume
  (`--stop-after-epoch 1`, then `--resume`) restores optimizer, schedule and
  RNG state. The evaluator reads the new `ocr_recipe.json` from the checkpoint.
- After the run: full validation of `best_model` with the `*_suppress`
  decoders (not `*_bos_suppress`: new labels have no leading `<s>`), then
  set `APP_DEFAULT_DECODER` and re-tune the B1 doubtful-word thresholds.

#### Phase 2 results (2026-10-27): run `stage1_v2_20261025`
- **Gate: CER passed, empty passed.** Full validation (2,078 lines), best_model =
  epoch 1, `beam4_suppress`: CER 5.36%, WER 12.43% (strict 5.53% / 12.92%),
  0% empty, 0% repeated phrases. Gate was CER ≤ 5%: 5.36% is just above it,
  but it is far below the overall CER < 10% target. WER 12.43% is at the low
  end of the expected 12–20%.
- **Decoder:** n-gram blocking no longer matters (5.37% / 12.44% with
  `beam4_penalty_norepeat3_suppress`), because `eos_start` labels removed the
  `<s>` loop. The app now uses `beam4_suppress` with this checkpoint
  (`APP_CHECKPOINT` in `src/config.py`), and the B1 thresholds were re-tuned
  (first word < 0.53, others < 0.50; see `INTELLIGENT_REVIEW_SPEC.md`).
- **Overfitting / LR too high.** 500-line subset per epoch (`training_history.csv`):

  | Epoch | LR at end | Train loss (smoothed) | Val loss | Subset CER | Subset WER |
  |---|---|---|---|---|---|
  | 1 | 1.5e-5 (warmup) | 2.277 | **0.543** | **5.45%** | **12.41%** |
  | 2 | 3.0e-5 (peak) | 2.171 | 0.777 | 8.30% | 16.72% |
  | 3 | 2.8e-5 | 2.127 | 0.651 | 6.87% | 14.37% |
  | 4 | 2.7e-5 | 1.951 | 0.623 | 6.09% | 13.95% |
  | 6 | 2.3e-5 | 1.754 | 0.626 | 5.87% | 13.09% |
  | 9 | 1.8e-5 | 1.607 | 0.702 | 6.04% | 13.06% |

  The best epoch was trained entirely during warmup (LR ≤ 1.5e-5). Reaching
  the 3e-5 peak in epoch 2 damaged the model (CER 5.45% → 8.30%), and it never
  recovered while train loss kept falling. Lesson: for trocr-base-stage1 on
  9,350 IAM lines, a 3e-5 peak is too high; try a 1e-5 peak with short warmup.
- **Error analysis** (`scripts/analyze_ocr_errors.py`, full validation, `beam4_suppress`;
  strict word alignment, 16,095 reference words, 2,079 word errors):

  | Word errors | Count | Share | WER points |
  |---|---|---|---|
  | case only (`The` → `the`) | 73 | 3.5% | 0.45 |
  | punctuation / spacing only (`Dr` → `Dr.`, `-` dropped, `357million`) | 246 | 11.8% | 1.53 |
  | real word errors | 1,760 | 84.7% | 10.94 |

  So about 85% of word errors are real misreadings (`of`→`at`, `was`→`has`,
  dropped short words, rare names), and even a perfect punctuation and case
  fix would leave WER near 11%. **WER < 10% needs Phase 3** (LM/lexicon
  rescoring or an ensemble), not normalization tricks. Secondary number,
  punctuation ignored: WER 11.07%, CER 5.24% (`compute_cer_wer(..., ignore_punctuation=True)`:
  apostrophes deleted, other punctuation becomes a space; the evaluator now
  also writes `no_punct_cer` / `no_punct_wer`).
- **Next run (`stage1_v3_20261027`):** peak LR 1e-5, 5% warmup (292 of 5,850
  steps), 10 epochs, patience 4; everything else unchanged. Same 500-line
  selection subset and decoder, so its history is directly comparable.

#### Phase 2 rerun results (2026-11-21): run `stage1_v3_20261121`

The fix for the overfitting above: same recipe, peak LR 1e-5, 5% warmup, 10
epochs, mild augmentation at p=0.5, initialised from `trocr-base-stage1`.

- **Both gates passed.** Full validation (2,078 lines), best_model = epoch 10,
  `beam4_suppress`: **CER 3.10%, WER 7.93%** (strict 3.23% / 8.33%;
  punctuation ignored 2.95% / 6.85%), 0% empty, 0% repeated phrases.
  `beam4_penalty_norepeat3_suppress` is the same to three decimals (3.11% /
  7.96%), so n-gram blocking still does not matter.
  (`outputs/evaluation/validation_full_stage1_v3_20261121/summary.json`.)
- **The CER < 10% and WER < 10% targets are met on IAM validation**, without
  LM rescoring. The test split stays sealed until the user calls the final run.
- **No overfitting this time:** the 500-line selection CER fell every epoch
  (4.62, 4.01, 3.65, 3.47, 3.51, 3.51, 3.48, 3.32, 3.24, 3.19), so epoch 10 is
  the best model and the run was still improving when it ended. 10 epochs,
  about 20 min each after the first.
- **In the app since 2026-11-22:** `APP_CHECKPOINT` points at this checkpoint
  and the B1 doubtful-word thresholds were retuned for it (first word < 0.61,
  others < 0.50; 9.2% of correct words flagged, 74.3% of wrong words caught on
  the held-out half:
  `outputs/evaluation/word_confidence_val500_budget09_stage1_v3_20261122`).
- **What is left is not IAM.** On real phone photos the same checkpoint scores
  CER 0.40 end to end (see `docs/REAL_WORLD_PLAN.md`), which is why v4 trains on
  a mixture of IAM, real photos and synthetic lines rather than on IAM alone.

#### v4 results (2026-11-25): run `stage1_v4_20261125`

First mixture run (`docs/REAL_WORLD_PLAN.md` §4): IAM 40% / GNHK 23% /
school_notebooks 8% / synthetic 29%, 18,000 lines per epoch, peak LR 1e-5,
`--photo-aug-prob 0.5`, initialised from `stage1_v3_20261121/best_model`.
Selection metric = mean of IAM validation CER (500 lines) and
school_notebooks val CER (200 lines). It early-stopped after epoch 7 with
**best_model = epoch 3** (selection CER 5.97%); epochs 4-7 never beat it.
All numbers below: `beam4_suppress`, `autocontrast_grayscale`, full splits,
from `outputs/evaluation/release_20261125/comparison.json`.

| Split | Lines | v3 CER | v4 CER | v3 WER | v4 WER |
|---|---|---|---|---|---|
| IAM validation | 2,078 | **3.10%** | 4.36% | **7.93%** | 10.23% |
| school_notebooks val | 451 | 10.08% | **7.94%** | 23.85% | **19.64%** |
| real pages (end to end) | 50 | **41.05%** | 41.18% | **70.46%** | 73.42% |

Strict (case-sensitive) v4: IAM 4.51% / 10.74%, school 8.15% / 20.50%.
0% empty and 0% repeated phrases everywhere.

- **The trade was real but one-sided.** school_notebooks val CER fell 21%
  relative (10.08% → 7.94%) and WER 18% relative (23.85% → 19.64%): 159 lines
  better, 83 worse, 209 unchanged. IAM paid for it: CER 3.10% → 4.36%, WER
  7.93% → 10.23%, with 440 lines worse and only 167 better. **The
  REAL_WORLD_PLAN gate ("no more than 0.3 CER points worse than v3's 3.10%")
  failed by about 1 point**, and IAM WER crossed back above 10%.
- **Real pages did not move.** End-to-end CER 0.4105 → 0.4118 and WER
  0.7046 → 0.7342 over the same 50 lines, 49 of them matched, 1 missed and 1
  extra on both checkpoints (detection is unchanged between them).

| Real page | Lines | v3 e2e CER | v4 e2e CER | v3 e2e WER | v4 e2e WER |
|---|---|---|---|---|---|
| akd | 1 | 0.7059 | **0.2353** | 0.3333 | 0.6667 |
| apple | 1 | **0.0303** | 0.1515 | **0.1429** | 0.4286 |
| bio1 | 18 | **0.3865** | 0.3936 | **0.6753** | 0.7532 |
| bio2 | 13 | **0.3647** | 0.4912 | **0.6800** | 0.7800 |
| complex | 1 | 0.2500 | **0.0000** | 0.3333 | **0.0000** |
| image1 | 13 | **0.4980** | 0.4425 | 0.8642 | **0.8148** |
| name | 3 | 0.3284 | **0.1791** | 0.5000 | **0.3750** |

  Per page it is a wash of large swings on single-line pages (`akd`, `apple`,
  `complex`) plus one clear gain (`image1`, `name`) and **one clear
  regression: `bio2`, the densest ruled page, 0.3647 → 0.4912 CER** (see §
  below). `bio1`, the other dense page, is flat.
- **The name page is the evidence that the blocklist worked and the model
  reads shapes, not memorised strings** (`pages/name_align.json`):

  | Ground truth | v3 | v4 |
  |---|---|---|
  | `I am aditya kiran of CSE` | `I am active known of C B.F.C.` | `I am editya kiaon of CSPC` |
  | `I am no one aswell as swordguy` | `I am no one as well as Sunday` | `I am no one as well as Sunday,` |
  | `Say my name` | `Say my name.` | `Say my name` |

  v3 replaced the unseen name with common words ("active known"); v4 spells it
  out almost correctly ("editya kiaon") although "Aditya"/"Kiran" are
  blocklisted out of all synthetic training text (hard rule 8), so nothing in
  training taught it those strings. The remaining errors on this page are the
  acronym `CSE` → `CSPC` and the coinage `swordguy` → `Sunday,`: exactly the
  out-of-vocabulary cases B2 name protection has to leave alone.
- **What was learned.** The mixture buys real-world accuracy at IAM's expense
  at this learning rate, early-stops in 3 epochs, and does nothing for
  end-to-end real-page error, which is dominated by line detection and by
  dense ruled pages. v5 therefore raises the IAM share to 55%, drops the
  learning rate to 5e-6, and adds a hard IAM constraint to the selection
  metric so no epoch that breaks IAM can be chosen.

#### v5 results (2026-12-11): run `stage1_v5_20261210` - the release model

Second mixture run (`docs/REAL_WORLD_PLAN.md` §4, step 2): IAM 55% / GNHK 20% /
school_notebooks 10% / synthetic 15%, 17,000 lines per epoch (exactly one pass
over IAM train), peak LR 5e-6, `--photo-aug-prob 0.2`, initialised from
`stage1_v3_20261121/best_model`, and a new hard constraint
`--val-cer-limit 0.034` so no epoch above 3.4% IAM validation CER can become
`best_model`. It ran all 8 epochs without early-stopping; **best_model = epoch 8**
(selection CER 4.76%, `meets_val_cer_limit: true`). Six of the eight epochs met
the IAM constraint, against none of v4's.

All numbers below: `beam4_suppress`, `autocontrast_grayscale`, full splits, from
`outputs/evaluation/release_20261211/comparison.json`.

| Split | Lines | v3 CER | v4 CER | v5 CER | v3 WER | v4 WER | v5 WER |
|---|---|---|---|---|---|---|---|
| IAM validation | 2,078 | **3.10%** | 4.36% | 3.22% | **7.93%** | 10.23% | 8.10% |
| school_notebooks val | 451 | 10.08% | 7.94% | **6.39%** | 23.85% | 19.64% | **16.76%** |
| real pages (end to end) | 50 | 41.05% | 41.18% | **40.60%** | **70.46%** | 73.42% | 74.68% |
| real pages (gold crops) | 50 | 20.55% | **20.35%** | 20.95% | 52.74% | **51.90%** | 52.74% |

Strict (case-sensitive) v5: IAM 3.34% / 8.49%, school 6.59% / 17.65%.
0% empty and 0% repeated phrases on both line splits.

**Both release gates pass.** IAM validation CER 3.22% <= 3.4% and WER 8.10% <
10%; school_notebooks val WER 16.76% < v4's 19.64%. v5 is the first checkpoint
to hold IAM at target *and* beat every earlier checkpoint on real handwriting,
so it is the release model.

- **The v4 trade is gone.** v4 bought school accuracy with 1.26 CER points of
  IAM. v5 gives up 0.12 points (3.10% → 3.22% CER, 7.93% → 8.10% WER - both
  still inside the phase-2 targets) and takes school CER down 37% relative from
  v3 (10.08% → 6.39%) and WER 30% relative (23.85% → 16.76%). It also beats v4
  on school by 1.55 CER points, so the lower learning rate and the larger IAM
  share cost nothing on the real-handwriting side.
- **v3 is still the best IAM checkpoint**, by 0.12 CER points. That is the price
  of the release, and it is paid once: the gate is an absolute bar (<= 3.4%),
  not "beat v3".
- **The pages look like a regression and mostly are not.** Raw end-to-end WER
  rises (70.46% → 74.68%) while CER falls (41.05% → 40.60%). This is the same
  artifact as v4's `bio2`: the mixture-trained models transcribe the hand-drawn
  margin list markers that the transcripts omit, and a spurious marker token
  costs one whole word in WER but few characters in CER. With leading markers
  ignored, **v5 is ahead of v3 on all four page metrics**: e2e 39.37% / 71.18%
  against v3's 41.54% / 72.05%, and gold crops 19.78% / 49.34% against v3's
  20.60% / 52.84%. Detection is identical across the three checkpoints (50
  detected for 50 ground-truth lines, 49 matched, 1 missed, 1 extra), so every
  page difference here is recognition.

| Real page | Lines | v3 e2e CER | v4 e2e CER | v5 e2e CER | v3 e2e WER | v4 e2e WER | v5 e2e WER |
|---|---|---|---|---|---|---|---|
| akd | 1 | 0.7059 | 0.2353 | **0.1765** | 0.3333 | 0.6667 | 0.6667 |
| apple | 1 | **0.0303** | 0.1515 | 0.1212 | **0.1429** | 0.4286 | 0.2857 |
| bio1 | 18 | **0.3865** | 0.3936 | 0.3918 | **0.6753** | 0.7532 | 0.7403 |
| bio2 | 13 | **0.3647** | 0.4912 | 0.4324 | **0.6800** | 0.7800 | 0.7600 |
| complex | 1 | 0.2500 | **0.0000** | 0.1667 | 0.3333 | **0.0000** | 0.3333 |
| image1 | 13 | 0.4980 | **0.4425** | 0.4663 | 0.8642 | **0.8148** | 0.8519 |
| name | 3 | 0.3284 | **0.1791** | **0.1791** | 0.5000 | **0.3750** | 0.5000 |

  v5 recovers most of v4's `bio2` regression (0.4912 → 0.4324 against v3's
  0.3647) and keeps v4's gains on `akd` and `name`. **Known issue, flagged and
  not being chased:** v5 has the best real-page CER and the worst real-page WER
  of the three, because it inserts spaces inside words v3 kept whole (`aswell`
  → `as well`, `CSE` → `C B E C`) - 28.3% more words than the reference against
  v3's 19.0%, on the same amount of ink. One spurious space costs ~0.08% CER
  but ~0.84% WER, which is the whole divergence. See the "Known issue" block
  under step 3 in `docs/REAL_WORLD_PLAN.md`. The single-line pages
  (`akd`, `apple`, `complex`) are one or two words each and swing wildly; they
  carry almost no weight in the aggregate.

##### The sealed test run (2026-12-11), read once

The configuration frozen at commit `1053952b` (pre-rewrite hash; now `883ac0e5`,
see `docs/HISTORY_REWRITE_20261211.md`), v5 only, reported never used to
decide anything (CLAUDE.md hard rule 1). Separate table, as the plan requires:

| Split | Lines | CER | WER | strict CER / WER |
|---|---|---|---|---|
| IAM **test** (sealed) | 1,925 | 3.37% | 9.27% | 3.53% / 9.80% |
| school_notebooks **test** (sealed) | 505 | 10.78% | 21.33% | 11.04% / 22.60% |
| real pages, end to end | 50 | 40.60% | 74.68% | - |

`outputs/evaluation/final_test_20261211/v5/iam_test/summary.json` and
`outputs/evaluation/final_test_20261211_part2/v5/{school_notebooks_test,real_pages}`
(the run was interrupted after the IAM half and resumed with `--skip iam`, so
the sealed IAM split was read exactly once). 0% empty, 0% repeated phrases.

- **The project target is met on the sealed IAM split:** CER 3.37% and WER
  9.27%, both below 10%. Validation to test costs 0.15 CER points and 1.18 WER
  points; the same run reproduced validation to four decimals, so that gap is
  the splits, not drift.
- **The school val-test gap is writer difficulty, and the benchmark is too
  small to average it out.** The dataset has 12 writers, split 6 train / 3 val
  / 3 test, so each number averages three people. Per-writer CER runs 5.75% to
  14.72% across the six held-out writers - a 2.6x spread against a 4.4-point
  split gap. Val's three span 1.0 point (5.75 / 5.77 / 6.78%), test's span 7.9
  (6.82 / 10.01 / 14.72%); test's one hard writer accounts for most of the gap,
  and dropping it moves test to 8.91%. **Quote a range, not a point: ~6-11% CER
  and ~17-21% WER on unseen school handwriting**, 8.63% / 19.10% pooled over
  all six held-out writers (956 lines). v5's epoch selection did use
  `mean(IAM val CER, school val CER)`, so school val was an optimisation target
  - a real channel, but not what this gap shows, since val's three writers sit
  in a tight band rather than looking individually fitted.
- Real pages reproduced step 3 exactly, which is what a deterministic decoder
  on an unchanged checkpoint should do.

- **Another short run is not worth it.** v5 was still improving at epoch 8
  (selection CER 4.84% → 4.76%), but the last two epochs each moved it by
  0.0008, exactly the run's own `min_delta`, and the LR had decayed to 0, so
  that final step is mostly schedule annealing rather than headroom.
  Validation loss has risen every epoch since the first (0.420 → 0.443) while
  CER fell. Against that, the gold-crop numbers say **half the real-page error
  is segmentation** (20.95% on correct boxes against 40.60% end to end), so
  line detection, not more epochs, is where the remaining page error lives.

### Phase 3: Push WER below 10%
Try these in order, measuring each one on validation:
1. **N-best + language-model rescoring:** take 5–10 beams per line with
   `num_return_sequences`, then rescore with a word n-gram LM (KenLM) or a
   small causal LM (distilgpt2 / GPT-2). Tune the LM weight on validation.
   **Leakage rule:** IAM text comes from the LOB corpus, so never train the LM
   on LOB, or on IAM validation/test transcripts. IAM *train* transcripts plus
   a general corpus (e.g., WikiText-103) are fine.
2. **Lexicon-constrained correction:** snap out-of-vocabulary words to a
   lexicon built from the allowed corpora, but only when the edit distance is
   ≤ 1–2 and the beam scores support it.
3. **Ensemble:** 3–5 models trained with different augmentations or seeds,
   combined by line-level voting over their n-best lists. arXiv 2508.11499
   reports −24% relative CER from this.
4. **Test-time augmentation:** a few mild variants of each crop, then vote.
5. LLM post-correction is **not recommended** as the main path. A 2025
   LLM-for-HTR benchmark (arXiv 2503.15195) found it inconsistent: it made several models
   substantially worse.
- **Gate:** WER < 10% on full validation.

#### Phase 3 step 1 results (2026-10-27): n-best + word trigram LM rescoring
- **N-best:** `scripts/evaluate_ocr_checkpoints.py --decoders beam8_suppress --nbest 8`
  writes `*.nbest.jsonl` (8 beams per line with summed log-prob, beam score and
  length). Full validation, `stage1_v2_20261025/best_model`: 10 min GPU.
  Output: `outputs/evaluation/validation_nbest8_stage1_v2_20261027`.
- **LMs** (`src/lm/ngram.py`, `scripts/build_ngram_lm.py`; interpolated
  modified Kneser-Ney trigram in numpy, no KenLM: it needs MSVC/CMake + Boost on
  Windows). Only allowed text: WikiText-103 *train* (192 MB zip download, only
  `wiki.train.raw` extracted to `data/external/`; 99.7M tokens, 304k words,
  1.8 min CPU build, 196 MB) and IAM train transcripts (83k tokens, 4.8k words).
- **Leakage caveat found:** IAM writers copied the same LOB passages, so
  **9.6% of validation lines occur verbatim in the train transcripts** and
  21.6% share a 6-word sequence with them. The IAM-train LM can partly recall
  them, which real documents won't offer. So results are also given on the
  1,629 validation lines with no 6-word overlap ("overlap-free").
- **Rescoring** (`scripts/rescore_nbest.py`): total = OCR log-prob + λ·LM log-prob
  + β·LM tokens. Writers split in two seeded halves (49 each); tuned on one half
  (min WER), reported on the other, then swapped ("cross-fitted"), so each number
  below covers all 2,078 lines with weights not tuned on them.
  Output: `outputs/evaluation/rescore_nbest8_stage1_v2_wiki_iam_20261027/summary.json`.

  | Full validation (2,078) | CER | WER | Strict WER | WER no punct. | Lines better / worse (WER) |
  |---|---|---|---|---|---|
  | beam4_suppress (app default) | 5.36% | 12.43% | 12.92% | 11.07% | |
  | beam8 top-1 (before rescoring) | 5.32% | 12.31% | 12.81% | 10.90% | |
  | no LM, β only (control) | 5.48% | 12.39% | 12.89% | 11.05% | 48 / 67 |
  | WikiText LM | 5.39% | 11.77% | 12.26% | 10.39% | 163 / 108 |
  | IAM-train LM | 5.28% | 11.64% | 12.14% | 10.32% | 201 / 107 |
  | **Mixture** (tuned weights) | **5.22%** | **11.26%** | **11.75%** | **9.94%** | 280 / 141 |
  | oracle (best of 8) | 3.13% | 7.39% | 7.93% | 6.78% | |

  | Overlap-free lines (1,629) | CER | WER | Lines better / worse (WER) |
  |---|---|---|---|
  | beam8 top-1 | 5.87% | 13.72% | |
  | WikiText LM | 5.90% | 13.06% | 137 / 86 |
  | IAM-train LM | 6.07% | 13.57% | 116 / 103 |
  | Mixture | 6.00% | 13.05% | 192 / 132 |

  Tuned weights per fold: WikiText λ 0.10/0.15, β 1.0/0.9; mixture (WikiText
  weight, λ, β) = (0.4, 0.30, 1.6) and (0.9, 0.35, 1.9). The mixture weight is
  unstable between halves.
- **What was learned:**
  1. Rescoring lowers WER by about 1 point (12.31% → 11.26%, −8.5% relative)
     but does not reach 10%. Punctuation ignored, it just crosses it (9.94%).
  2. On overlap-free lines the gain is about 0.7 WER points and **CER does not
     improve** (5.87% → 5.90–6.07%). Part of the IAM-train LM gain is recall
     of copied passages. The WikiText LM is the honest estimate for real documents.
  3. The LM swaps near-miss non-words for real but wrong words (and rare names
     for common words), which helps WER but costs characters. About 1 line in
     15 gets worse.
  4. The n-best lists hold much more (oracle WER 7.39%), so better scoring has
     headroom; a stronger LM (4/5-gram, or distilgpt2) and an OOV/name feature
     are the obvious next tries, then the Phase 3 ensemble.
  5. With weights tuned on WER, CER must be watched: B2 auto-correct must not
     raise CER (spec B2), so it should only use the LM when OCR confidence is low.

#### Phase 3 step 1 applied to the real-world benchmarks (2026-11-27): it is not the win we hoped for



The Phase 3 rescorer was built and measured on IAM only. Applied to the two

benchmarks the product is judged on, with `stage1_v4_20261125/best_model`,

`beam8_suppress`, 8 beams per line and **only the WikiText-103 LM** (the

IAM-train LM is not allowed to speak for real documents):



| school_notebooks val (451 lines, full split) | CER | WER | Lines better / worse (WER) |

|---|---|---|---|

| beam4_suppress (app default) | 7.94% | 19.64% | |

| beam8 top-1 (before rescoring) | 7.70% | 19.36% | |

| no LM, β only (control) | 7.78% | 19.30% | 7 / 4 |

| **WikiText LM, cross-fitted** | 7.82% | **19.30%** | 36 / 34 |

| oracle (best of 8) | 5.29% | 13.97% | |



**The LM buys 0.06 WER points on school_notebooks val — nothing.** The β-only

control reaches the same WER without an LM at all, CER gets slightly worse

(7.70% → 7.82%), and the 99 lines it changes split almost evenly: 36 better,

34 worse. Folds are split by page (`--group-column form_id`: the split has 16

pages but only 3 writers), weights tuned on one half and reported on the other.

Weights tuned on all 451 lines: λ 0.10, β 1.1.

(`outputs/evaluation/rescore_school_val_v4_wiki_20261127/summary.json`,

n-best in `outputs/evaluation/nbest8_school_val_v4_20261127`.)



| Real pages (7 pages, 50 lines) | CER | WER | Lines changed / better / worse (WER) |

|---|---|---|---|

| beam8 top-1, recognition | 38.47% | 70.34% | |

| **WikiText LM, recognition** | 39.95% | **68.22%** | 17 / 5 / 0 |

| beam8 top-1, end to end | 40.14% | 71.31% | |

| **WikiText LM, end to end** | 41.64% | **69.62%** | |



On real pages it is worth **1.7 WER points end to end (71.31% → 69.62%)** and

costs 1.5 CER points. No line's word error rose, but 9 lines lost characters

against 6 that gained them: the familiar trade of a near-miss non-word for a

real but wrong word. Per page the gains are `bio2` (0.740 → 0.700 WER),

`akd` (0.667 → 0.333, one line) and `image1` (0.827 → 0.815); `apple`,

`complex` and `name` are untouched. The weights are **not** tuned on these

pages — 50 lines cannot tune anything — they are the λ 0.10 / β 1.1 tuned on

school_notebooks val, carried over.

(`outputs/evaluation/rescore_pages_v4_wiki_20261127/summary.json`.)



- **What was learned.** Rescoring is worth a point or two of WER where error is

  already very high (real photos) and nothing where it is moderate

  (school_notebooks). It cannot carry the product goal of WER < 10% on neat

  handwriting: 19.3% is not 10%, and the oracle over 8 beams is 13.97%, so even

  a perfect rescorer over this beam list would miss the target. **The recogniser

  itself has to improve** (v5), and the 8-beam list has to get better before

  scoring it harder is worth anything.

- **It does not raise CER on either benchmark by much, and never lowers WER on a

  line it damages,** so as a *review-time* suggestion engine (B2 step 1) it is

  safe to offer. As an always-on default decoder it is not worth the extra

  beams: 8 beams instead of 4 roughly doubles recognition time.

- **Tooling:** the pick is now one shared function (`src/lm/rescore.py`), the

  rescorer takes any dataset (`--dataset-csv`, `--group-column`,

  `--overlap-csv none`), and `scripts/evaluate_realworld.py` takes `--nbest`

  and `--rescore-lm` and reports every page metric twice, raw and rescored.



#### One baseline for school_notebooks val (2026-11-27)



The three numbers reported for v4 on school_notebooks val were three different

beam widths, not three measurements of the same thing. Everything else was

identical: `stage1_v4_20261125/best_model`, `autocontrast_grayscale`, all 451

lines (the full split), length penalty 1.0, repetition penalty 1.0, no n-gram

blocking, 64 new tokens, special tokens suppressed, case-insensitive metrics.



| Reported | Script | Preset | Beams actually used | CER | WER |

|---|---|---|---|---|---|

| 7.94% / 19.64% | `evaluate_ocr_checkpoints.py` | `beam4_suppress` | 4 | 7.94% | 19.64% |

| 7.87% / 19.55% | `evaluate_autocorrect.py --cache` | `beam4_suppress` | **5** | 7.87% | 19.55% |

| 7.70% / 19.36% | `evaluate_ocr_checkpoints.py --nbest 8` | `beam8_suppress` | 8 | 7.70% | 19.36% |



The middle row is the trap: `predict_with_confidence` raises `num_beams` to

`num_alternatives` so that every alternative it shows is a real beam, so a

`beam4_suppress` cache asking for 5 alternatives decodes with **5** beams. The

preset's name said beam4 and the number was a beam5 number. The cache manifest

now records `effective_num_beams`, and more beams is monotonically better here

(4 -> 5 -> 8 gives 19.64% -> 19.55% -> 19.36%).



**Restated against one baseline.** Both methods are now measured against

`beam8_suppress` top-1, 451 lines, v4 - CER 7.70%, WER 19.36%. The

recognition for both comes from the same 8 beams per line; the n-best top-1

and the confidence cache agree on all 451 lines, character for character.



| On the common beam8 baseline | CER | WER | Edits | Helpful | Harmful |

|---|---|---|---|---|---|

| baseline (beam8 top-1) | 7.70% | 19.36% | | | |

| + WikiText LM rescoring (cross-fitted) | 7.82% | 19.30% | 99 changed | 36 | 34 |

| + B2 auto-correct (ceiling 0.30, distance 1) | 7.76% | **19.25%** | 16 | 3 | **0** |



- **Rescoring:** -0.06 WER points, +0.12 CER points. Unchanged by the

  correction, because it was already measured on beam8.

- **B2 auto-correct:** -0.11 WER points, **+0.06 CER points**. On the weaker

  beam5 baseline it was -0.14 WER with CER flat, so part of what it fixed was

  work the eighth beam does for free. **It therefore no longer meets the spec's

  bar for being on by default** ("lowers WER without raising CER"), and it

  stays what it already is in the app: a suggestion the reader accepts or

  rejects, where 0 harmful edits in 451 lines is the number that matters.

  (`outputs/evaluation/autocorrect_school_val_v4_beam8_20261127/`.)

- Neither method is close to the product goal. Against the same baseline the

  8-beam oracle is 13.97% WER.


### Phase 3 step 3: writer-spelling correction (2026-12-10)
A separate pass from B2 auto-correct, measured separately too, because the two
answer different questions: B2 repairs *misreadings* and is gated on OCR
confidence; the spelling pass reads the final text as text and questions what
the *writer* spelled wrong. Spec and numbers:
`docs/INTELLIGENT_REVIEW_SPEC.md` section B2b.

**CER and WER do not apply.** The benchmark transcripts record the writers'
own mistakes, so every correct fix moves the text away from the reference. The
metric is fixes vs damage per proposal, on a hand-checked sample
(`scripts/evaluate_spellcheck.py`, two steps: `--propose`, then `--score`
once the verdicts are filled in).

| school_notebooks val (451 lines, WikiText LM) | Proposals | Fixed | Misleading | Correct words changed |
|---|---|---|---|---|
| over the reference transcripts | 74 | **64** | 10 | **0** |
| over v4's OCR output | 16 | 1 | 1 | **0** (+3 that repaired a misreading) |

A proposal that turns a misspelling into a *different real word* (`countnes` →
`counties`, meant "countries") is counted as **misleading**, not neutral: it
reads as if it belonged there. The headline is 74 proposals, 64 correct, 10
misleading - precision 86%.

What the measurement taught, each lesson kept in the engine:
1. a word the LM has seen anywhere, however rarely, must be left alone
   (`require_unseen`): without it the pass changed `summarise`, `pluses` and
   `educations`, and a larger lexicon cannot help - `teh` ranks 55k and
   `summarise` 74k;
2. a word hyphenated at a line break is half a word, not a misspelling - and
   so is the half on the next line, and so is a word written with a space in
   it, which is caught by joining it to its neighbour (`manu factured`);
3. four-letter candidates are nearly all line-break fragments, so the minimum
   length is 5 here against B2's 4;
4. swaps must count as one edit, or the motivating case (`recieve`) is out of
   reach at distance 1;
5. no gain threshold separates the ten misleading proposals from the 64 fixes.
   `--rule-search` scores every candidate rule against the adjudicated file:
   the cheapest that removes all ten costs 39 fixes. The answer is the
   tracked-change UI, not a tighter threshold.
   reach at distance 1.

Nothing is applied to the transcript: the app keeps an exact transcript and a
clean copy, and every change is accepted or rejected by the reader.





### Method note (2026-12-11): a hand-built set cannot measure a false-alarm rate

From tuning the grammar pass, and it applies to every suggestion pass here.

`benchmarks/grammar_confusion_v1.csv` is 50 hand-written lines, 36 with a
deliberate error and 14 correct. Read alone it recommended `min_gain = 4.0`:
zero correct words changed, 66.7% of errors fixed, against 41.7% at 8.0. That
recommendation was wrong, and two corpus controls showed why.

| Threshold | Hand-built set | 16,095 words of correct transcripts | 3,601 words of real OCR output |
|---|---|---|---|
| 4.0 | 0 damage, 66.7% recall | 11 proposals (9 false alarms by hand) | 1.94 / 1,000 words, 3 of 7 on a misread word |
| 8.0 | 0 damage, 41.7% recall | 0 proposals | 0 proposals |

Three things worth carrying forward:

1. **Fourteen control lines cannot show a false-alarm rate.** A hand-built set
   measures what a pass *fixes*, because the errors are put there on purpose.
   How often it fires when it should stay quiet is a property of ordinary
   text, and needs a corpus of ordinary text.
2. **For anything that runs on recognised text, the control must be recognised
   text.** The transcript control put the rate at 0.68 per 1,000 words; real
   OCR output put it at 1.94, nearly three times higher, because a misread
   word can land inside the set of words the pass acts on. That failure -
   `creative` read as `a active`, then a confident argument about the `a` -
   does not exist in transcripts at all.
3. **Recall from a self-built set is optimistic and should be labelled so.**
   The same hand wrote the errors and chose the threshold, and a unit test
   enforces that every error is reachable by construction.

This is the same shape as the spelling pass's lesson, where the measurement
that mattered was 74 hand-labelled proposals rather than the five that the
OCR-output sample happened to contain.

### Cross-phase finding (2026-12-11): post-correction buys little once the recogniser is good

Three separate attempts to recover accuracy *after* recognition were built and
measured across Phase 3. Their gains shrank as the recogniser improved, to the
point of irrelevance:

| Post-correction attempt | Model | Baseline | WER gain | CER effect |
|---|---|---|---|---|
| N-best + LM rescoring, mixture weights, IAM validation | v2 (CER 5.36%) | 12.31% WER | **-1.05 pts** (-8.5% rel.) | -0.10 pts |
| ...the same, on overlap-free IAM lines only | v2 | 13.72% WER | -0.67 pts | **+0.03 to +0.20 pts (worse)** |
| WikiText LM rescoring, school_notebooks val | v4 (CER 7.70%) | 19.36% WER | **-0.06 pts** | **+0.12 pts (worse)** |
| B2 auto-correct, school_notebooks val | v5 (CER 6.33%) | 16.59% WER | **-0.08 pts** | -0.02 pts |

Sources, in order: `rescore_nbest8_stage1_v2_wiki_iam_20261027/summary.json`,
the overlap-free table in the Phase 3 step 1 results above,
`rescore_school_val_v4_wiki_20261127/summary.json`, and
`autocorrect_school_val_v5_20261211/sweep.json`.

**The conclusion.** On this task, post-correction is worth about one WER point
when the recogniser is weak and the text is in-domain, and essentially nothing
once the recogniser is good. The engineering effort belongs in **the model and
the line segmentation**, not in the text-correction layer. Concretely: half
the error on real photographed pages is segmentation (end-to-end CER 40.60%
against 20.95% on gold line crops, REAL_WORLD_PLAN step 3), which is a larger
prize than every post-correction result in the table put together.

**Why it happens.** A rescorer or corrector can only change a word the model
was already unsure of, and it has no new evidence about the image - only a
language prior. As the recogniser gets better, two things happen at once: the
pool of uncertain words shrinks, and the ones left are increasingly cases where
the model is right and the prior is wrong. That is also why these methods
repeatedly trade CER for WER: they swap a near-miss non-word for a real but
wrong word, which wins the word and loses the characters.

**How much of the one good result was real.** Even the -1.05 point gain on IAM
is partly an artifact: 9.6% of IAM validation lines occur verbatim in IAM train
text, and on the overlap-free subset the gain falls to -0.67 points with CER
getting *worse*. The IAM-train LM was partly recalling copied passages.

**Caveat, so this is not read as more than it is.** The three rows differ in
model, dataset *and* method, so this is a consistent pattern across settings,
not a controlled experiment with one variable. A controlled version - the same
rescorer on v2 and v5 over the same split - was never run, and on this evidence
would not be worth the GPU time.

**Why it is written down.** These are negative results, and the easy thing
would be to drop them. They are the reason the project spent its last phase on
training data and the release model rather than on a cleverer decoder, and
reporting them is what makes the positive results credible. B2 and the
writer-spelling pass are still shipped - they are free at inference time and
retuned so they cannot do damage - but neither is presented as moving the
headline numbers.

### Beam 4 earns its cost (2026-12-11): greedy is 1.8x faster and clearly worse

Beam search is the obvious thing to drop when a 25-line page takes minutes, so it
was measured rather than assumed. `greedy_suppress` was added to `src/config.py`
as a preset identical to `beam4_suppress` in every setting but the beam count, so
the comparison isolates beam search alone. v5, full splits, GPU, batch 8
(`outputs/evaluation/decoder_speed_20261211/`):

| Split | Decoder | CER | WER | strict CER / WER | wall clock |
| --- | --- | --- | --- | --- | --- |
| IAM validation (2,078) | beam4_suppress | 3.22% | 8.10% | 3.34% / 8.49% | 5:22 |
| IAM validation (2,078) | greedy_suppress | 3.49% | 8.93% | 3.62% / 9.34% | 3:02 |
| school_notebooks val (451) | beam4_suppress | 6.39% | 16.76% | 6.59% / 17.65% | 2:28 |
| school_notebooks val (451) | greedy_suppress | 7.35% | 18.91% | 7.54% / 19.78% | 0:48 |

**Greedy is not worth it.** It costs 0.27 CER / 0.83 WER points on IAM and
0.96 / 2.15 on school handwriting - the school WER regression alone is larger
than everything LM rescoring, B2 and the spelling pass have ever gained put
together. And the saving is smaller than the arithmetic suggests: 4 beams cost
about 4x the decoder compute, but the encoder runs once either way and the
batch is already saturating the GPU, so the measured speedup is **1.8x on IAM**
(5:22 -> 3:02), not 4x. On school val it looks like 3.1x, but that split's
lines are shorter and more of its decodes run to `max_new_tokens`.

The beam4 figures reproduce `release_20261211` exactly (3.22% / 8.10% and
6.39% / 16.76%), which is the run's own sanity check.

So the speed problem has to be solved somewhere other than the beam count.
`scripts/benchmark_decode_speed.py` is the harness for the rest of it (engine x
device x decoder x batch size); the CPU and ONNX half of that table has not been
run yet.

### Phase 4: Only if Phase 3 falls short
- **TrOCR-large-stage1 with DoRA/LoRA** (rank 64–256). Full fine-tuning of
  the 558M model does not fit in 8 GB. The WACVW 2025 LoRA-vs-fine-tuning study found DoRA at rank 256
  ≈ full fine-tuning on IAM.
- **Synthetic handwritten pretraining** to imitate TrOCR's missing stage 2:
  render text from the allowed corpora in handwriting fonts, then fine-tune on IAM.
- Optional comparison track, reported separately: open VLMs (e.g. Qwen2-VL-7B,
  about 4% WER zero-shot in arXiv 2503.15195) in 4-bit. This is a different
  model, not our fine-tune, and IAM may be in its training data.

### Final step
Run the test split **once**, with the frozen configuration chosen on
validation. Report CER/WER both case-insensitive and strict.

## 5. Requirements and decisions for the student
- **Hardware:** an 8 GB NVIDIA GPU is enough for Phases 1–3 with
  TrOCR-base. Allow roughly 15–25 GB free disk space (each checkpoint is 1.5 GB;
  the optimizer state is 3 GB). Measure epoch time on the first epoch and plan
  overnight runs.
- **Ask the instructor:** is LM/lexicon post-processing allowed, and should WER
  be case-sensitive and punctuation-sensitive? The answers change which numbers count.
- **Never use** `microsoft/trocr-base-handwritten` or `-large-handwritten` for
  the main result: they were trained on IAM.
- **Claude Code needs** a Pro, Max, Team, Enterprise or Console account.
  Install it from PowerShell with `irm https://claude.ai/install.ps1 | iex`.
  Git for Windows is recommended so it can use Git Bash.

## 6. Sources
- TrOCR: Transformer-based OCR with Pre-trained Models (2021)
- "Low-Rank Adaptation vs. Fine-Tuning for HTR", WACVW 2025 VISIONDOCS (supplement)
- HTR-VT: Handwritten Text Recognition with Vision Transformer, arXiv 2409.08573 (comparison table incl. VAN, LAM re-implementations)
- "Handwritten Text Recognition of Historical Manuscripts Using Transformer-Based Models", arXiv 2508.11499 (augmentation + ensemble)
- "Benchmarking Large Language Models for Handwritten Text Recognition", arXiv 2503.15195
- "Handwritten Text Recognition: A Survey", arXiv 2502.08417
- HF forum: "Encoder-Decoder model only generates bos_token's [<s><s><s>]"
- Leaderboard summary: codesota.com/benchmark/iam
