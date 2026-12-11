# Intelligent OCR

Fine-tuning preparation for **TrOCR Base Stage1** on English handwritten OCR.

## Current goal

Fine-tune `microsoft/trocr-base-stage1` on the IAM Handwriting Dataset using writer-independent splits. The project deliberately does **not** use `microsoft/trocr-base-handwritten` for the main experiment because it has already been fine-tuned on IAM.

## Dataset

- 13,353 line samples, 657 writers, and 1,539 forms
- Train: 9,350; validation: 2,078; test: 1,925
- Splits are writer-independent: no writer belongs to more than one split.

Raw IAM forms are in `data/raw/iam/archive/`; cropped line images and split CSVs are in `data/processed/`.

## Historical baseline

The retired `microsoft/trocr-base-handwritten` baseline obtained CER 0.0607 and WER 0.3201 on 1,925 test samples. This is historical context only, not the independent Stage1 experiment.

## Current project status (2026-12-11)

Target: CER < 10% and WER < 10% on full validation (2,078 lines). Roadmap:
[docs/IMPROVEMENT_PLAN.md](docs/IMPROVEMENT_PLAN.md).

- Dataset preparation, audit and writer-independent split: complete
- Dataset loader and Stage1 model selection: complete
- First fine-tune (old recipe: lr 5e-5, 3 epochs): done; checkpoints in
  `outputs/checkpoints/{best_model,latest_checkpoint}`
- Full validation, `best_model`, beam4 + repetition penalty 1.15:
  CER 44.7%, WER 53.1%, 23.8% empty outputs (a `<s>`-loop decoding bug)
- 32-line probe with `no_repeat_ngram_size=3`: CER 8.2%, WER 12.8%
- MVP review app for pages and PDFs: see [docs/MVP.md](docs/MVP.md)
- Phase 0 (hygiene): done. Phase 1 (decoder presets with `<s>`/`<pad>` suppression): done.
- Phase 2 (2026-10-25): new training recipe in `scripts/train.py` (label/start-token
  fix, warmup + decay, label smoothing, augmentation, shared preprocessing).
  Overfit test and 32-sample smoke run pass.
- **Phase 2 run done (2026-10-27)**, `outputs/checkpoints/stage1_v2_20261025/best_model`
  (epoch 1). Full validation (2,078 lines), decoder `beam4_suppress`:
  **CER 5.36%, WER 12.43%**, 0% empty; strict 5.53% / 12.92%; punctuation
  ignored WER 11.07%. CER target met; WER target not yet. About 85% of word
  errors are real misreadings, so WER < 10% needs Phase 3 (LM/lexicon rescoring).
  Validation loss rose after epoch 1 (peak LR 3e-5 too high); next run
  `stage1_v3`: peak LR 1e-5, 5% warmup, 10 epochs.
- **Phase 3 step 1 (2026-10-27): n-best + LM rescoring.** 8-best lists for full
  validation, word trigram LMs from WikiText-103 train + IAM train transcripts
  (`src/lm/`). Cross-fitted on writer halves: WER 12.31% → 11.26%, CER 5.32% →
  5.22% (beam8 top-1 → rescored); punctuation ignored WER 9.94%. On lines with
  no text overlap with IAM train, WER 13.72% → 13.05% and CER unchanged. Not
  yet in the app; the same LM is meant for B2 auto-correct.
- **Phase 2 rerun done (2026-11-21)**, `outputs/checkpoints/stage1_v3_20261121/best_model`
  (epoch 10, peak LR 1e-5). Full validation (2,078 lines), `beam4_suppress`:
  **CER 3.10%, WER 7.93%**, 0% empty; strict 3.23% / 8.33%. **Both targets met
  on IAM validation.** The app loads this checkpoint since 2026-11-22, with
  re-tuned doubtful-word thresholds (first word < 0.61, others < 0.50).
- **v4 data mix built (2026-11-22)** for real-photo accuracy: IAM 40%, GNHK
  23%, school_notebooks 8%, synthetic 29% (`src/data/mixture.py`), with
  photo-realistic augmentation (`src/data/photo_augmentation.py`) and
  handwriting-font synthesis of names, usernames and technical words
  (`src/data/synthetic.py`). Real-photo crops are masked to their own line's
  word polygons (`src/data/line_crops.py`), so a dense page's neighbours do
  not appear in a crop its transcript does not mention. Preview a run's data
  with `scripts/preview_training_samples.py`.
- **Loose line boxes (2026-11-22):** recognition is sensitive to how much blank
  paper surrounds a line. The app now trims every box the user draws back to the
  writing plus a standard margin, and training gained a random crop-margin
  augmentation for the v4 run (`--margin-prob`). Measured on real pages in
  [docs/REAL_WORLD_PLAN.md](docs/REAL_WORLD_PLAN.md) §5.
- **v4 trained (2026-11-25)**, `outputs/checkpoints/stage1_v4_20261125/best_model`
  (epoch 3, early-stopped after 7). The mixture works and costs: school_notebooks
  val CER 10.08% → **7.94%** and WER 23.85% → **19.64%**, but IAM validation CER
  3.10% → 4.36% and WER 7.93% → 10.23%, so the real-world gate (within 0.3 IAM
  CER points of v3) failed. Real pages did not move (e2e CER 0.41). **The app
  still loads v3.**
- **Rescoring applied to the real benchmarks (2026-11-27).** With v4 and the
  WikiText LM: school_notebooks val WER 19.36% → 19.30% (nothing; the β-only
  control matches it), real pages end-to-end WER 71.31% → 69.62%. The 8-beam
  oracle on school val is 13.97% WER, so rescoring cannot reach the product
  goal of WER < 10% on neat handwriting — the recogniser has to improve.
  `src/lm/rescore.py` holds the shared scoring rule.
- **B2 auto-correct built and measured (2026-11-27)**
  (`src/application/autocorrect.py`, `scripts/evaluate_autocorrect.py`). On
  school_notebooks val it leaves CER unchanged at 7.87%, lowers WER 19.55% →
  19.41%, and makes **0 harmful edits** out of 14. Name protection keeps
  `Xenogamy`, `CSE`, `aditya` and `swordguy` untouched. Wired into
  `recognize_page`, where every proposal is a pending review word.
- **Writer-spelling correction (2026-12-10)**
  (`src/application/spellcheck.py`, `scripts/evaluate_spellcheck.py`). A
  second pass, independent of OCR confidence, so a word the model read
  correctly but the writer misspelled (`goverment`) is caught too. Every
  proposal is a **tracked change**: the app shows an exact transcript and a
  clean copy (toggle in the review toolbar, purple highlight, accept or reject
  per word), and the export writes both. CER/WER cannot judge it - the
  benchmark transcripts keep the writers' mistakes - so it is measured as
  fixes vs damage: on school_notebooks val's 451 reference lines, **74
  proposals, 64 correct, 10 misleading** (a real word, but not the one the
  writer meant) and **0 correctly spelled words changed**;
  `outputs/evaluation/spellcheck_school_val_20261210_v2/`.
- **v5 trained and confirmed as the release model (2026-12-11)**,
  `outputs/checkpoints/stage1_v5_20261210/best_model` (epoch 8 of 8). IAM back
  to 55%, peak LR 5e-6, `--photo-aug-prob 0.2` (the probability is per
  transform, so it stacks: 0.35 averages 2.8 transforms an image, 0.5 averages
  4.0, which is what hurt bio2 in v4), and a hard IAM constraint on epoch
  selection (`--val-cer-limit 0.034`), so no epoch that breaks IAM can be
  chosen. Full splits, `beam4_suppress`
  (`outputs/evaluation/release_20261211/comparison.json`): **IAM validation
  CER 3.22% / WER 8.10%** (2,078 lines; strict 3.34% / 8.49%) and
  **school_notebooks val CER 6.39% / WER 16.76%** (451 lines). Both release
  gates pass - IAM CER <= 3.4% and WER < 10%, school WER below v4's 19.64% -
  so v5 replaces v3 as the shipping checkpoint: it holds IAM within 0.12 CER
  points of v3 while cutting school CER by 37% relative. Real pages are
  40.60% CER end to end and 20.95% on correct line boxes, i.e. **half the
  page error is still line segmentation, not reading.** See
  [docs/REAL_WORLD_PLAN.md](docs/REAL_WORLD_PLAN.md) §4 and step 3.
- **Sealed test run done, once (2026-12-11)**, on the frozen configuration,
  v5 only. Reported, never used to decide anything
  (`outputs/evaluation/final_test_20261211{,_part2}`):
  **IAM test (1,925 lines) CER 3.37% / WER 9.27%** - both below the project's
  10% goal - and **school_notebooks test (505 lines) CER 10.78% / WER 21.33%**
  against val's 6.39% / 16.76%. That gap is writer difficulty, not drift:
  school_notebooks has only 12 writers (6 train / 3 val / 3 test), and
  per-writer CER over the six held-out writers runs 5.75% to 14.72%. Real
  handwriting accuracy is therefore a **range, ~6-11% CER and ~17-21% WER**,
  not a single figure. Real pages are unchanged from step 3. See
  [docs/REAL_WORLD_PLAN.md](docs/REAL_WORLD_PLAN.md) step 4 and the known
  limits in [docs/FINAL_APP_SPEC.md](docs/FINAL_APP_SPEC.md).
- Review app: line detection v3 (phone photos), per-word confidence (B1), the
  Word-style review editor (B3), the B2 auto-correct engine and the
  writer-spelling pass. The app loads
  `stage1_v3_20261121` with `beam4_suppress` and re-tuned doubtful-word
  thresholds.

## Validate the loader

From the project root, run:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
.\.venv\Scripts\python.exe scripts\audit_dataset.py
```

The audit re-checks all data paths and split integrity.
