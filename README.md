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

## Current project status (2026-10-27)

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
  27%, school_notebooks 8%, synthetic 25% (`src/data/mixture.py`), with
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
- Review app: line detection v3 (phone photos), per-word confidence (B1) and
  the Word-style review editor (B3). The app now loads the Phase 2 checkpoint
  with `beam4_suppress` and re-tuned doubtful-word thresholds. Auto-correct (B2) is next.

## Validate the loader

From the project root, run:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
.\.venv\Scripts\python.exe scripts\audit_dataset.py
```

The audit re-checks all data paths and split integrity.
