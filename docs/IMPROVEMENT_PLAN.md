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
