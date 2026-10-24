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

## Current project status (2026-10-24)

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
  Overfit test and 32-sample smoke run pass; the real run (~32 min/epoch,
  up to ~10.5 h) has not been started yet.
- Review app: line detection v3 (phone photos), per-word confidence (B1) and
  the Word-style review editor (B3). Auto-correct (B2) is next.

## Validate the loader

From the project root, run:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
.\.venv\Scripts\python.exe scripts\audit_dataset.py
```

The audit re-checks all data paths and split integrity.
