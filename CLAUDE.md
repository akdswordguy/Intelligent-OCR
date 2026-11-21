# Intelligent-OCR — project guide for Claude Code

Handwritten-line OCR: fine-tune `microsoft/trocr-base-stage1` on IAM
using writer-independent splits, plus a Tkinter review app for pages and
PDFs. **Roadmap: `docs/IMPROVEMENT_PLAN.md` (accuracy) and
`docs/INTELLIGENT_REVIEW_SPEC.md` (line detection + Word-style review), and
`docs/PRODUCT_PLAN.md` (zero-budget on-device product), and
`docs/REAL_WORLD_PLAN.md` (real-photo readiness; current priority). Read them first.**
Target: CER < 10% and WER < 10% on full validation, then one final test run.

## Environment (Windows)
- Python: `.\.venv\Scripts\python.exe` (Python 3.13, torch 2.11+cu128,
  transformers 4.46.3). Never use the system Python. Don't recreate or
  upgrade `.venv` without asking.
- `.layout-venv` is a separate env (transformers 5.x), used only by
  `experiments/modality_heron/`. Never mix the two.
- GPU: 8 GB VRAM. Keep `--num-workers 0` unless worker loading is verified.

## Layout
- `src/` library code: `model.py`, `metrics.py`, `data/` (dataset, split
  checks), `inference/` (TrOCR, line detection, page OCR), `application/` (MVP app + export),
  `lm/` (word n-gram LM for rescoring and B2).
- `scripts/` CLI entry points (train, evaluate, analyze errors, app, data prep).
- `tests/` unittest tests (`test_*.py`). `diagnose_*`/`evaluate_*` in
  tests/ are diagnostic scripts, not tests.
- `experiments/` paused side explorations. Not part of the pipeline.
- `data/raw/iam/archive/` raw IAM. `data/processed/` line crops + `train/validation/test.csv`.
- `outputs/checkpoints/<run>/{best_model,latest_checkpoint}`, `outputs/evaluation/<run>/`, `outputs/logs/`.

## Hard rules
1. **Test splits are sealed.** Use only validation for every decision. Run on
   IAM `test.csv` once, at the end, only when the user says so. The same holds
   for the frozen school_notebooks benchmark
   (`data/derived/school_notebooks_en/`, seed 49, writer-independent): decide on
   its `val` split, report on its `test` split, and never train on either.
2. **Never modify** `data/raw/`, `data/processed/` or the split CSVs. Never
   run `scripts/prepare_iam.py` or `scripts/split_dataset.py`.
3. **Never overwrite** a checkpoint or evaluation directory. Every run gets a
   new dated directory (e.g. `outputs/checkpoints/stage1_v2_20261025`).
4. **Ask before** starting anything longer than ~10 minutes or using the GPU
   for a long time (training, full-split evaluation). Give the exact command,
   the expected duration and the expected disk usage. Short smoke tests
   (`--max-train-samples 32`, `--limit 32`) and unit tests are fine to run.
5. Do not use `trocr-base-handwritten` / `trocr-large-handwritten` for results:
   they were trained on IAM. Any LM or lexicon must not be built from the LOB
   corpus or from IAM validation/test text.
6. Don't download models or datasets without saying what is downloaded and how large it is.
7. Report metrics from files actually produced (summary.json), never from
   memory. Always state the split, sample count, checkpoint and decoder.

## Conventions
- Metrics: `src/metrics.py` (case-insensitive, whitespace collapsed). Also
  report strict (case-sensitive) CER/WER for headline results.
- Evaluation: `scripts/evaluate_ocr_checkpoints.py` writes `run_manifest.json`
  + `summary.json` + per-line CSVs. Extend it rather than writing new evaluators.
- Training and inference must share one preprocessing and one generation
  config. Keep it in one place (e.g. `src/config.py`), not copied around.
- Add or adjust a unit test for each behaviour change. Run
  `.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"` before committing.
- Commit after each working step, with a clear message. Never commit data,
  checkpoints, or outputs (see .gitignore).
- After each phase, update `docs/IMPROVEMENT_PLAN.md` (results table + what
  was learned) and the status section of `README.md`.

## Housekeeping (keep the folder lean as it grows)
At the end of each phase, list cleanup candidates with their sizes, then
**wait for the user's OK before deleting anything**:
- stale `__pycache__`, temp or smoke-test runs, scratch scripts;
- superseded checkpoints: keep `best_model` of each meaningful run; delete
  `latest_checkpoint/training_state.pt` once a run is finished;
- superseded evaluation runs go to `outputs/evaluation/archive/<date>/`;
- dead code: if it is still worth keeping, move it to `experiments/` (fix its
  `PROJECT_ROOT`), otherwise delete it after a git commit so it can be recovered.
Never delete anything under `data/`, or the only copy of a checkpoint that a
reported result depends on.

## Known state (2026-10-27)
- Phase 2 run `outputs/checkpoints/stage1_v2_20261025` (eos_start labels,
  peak LR 3e-5): best_model = epoch 1. Full validation, `beam4_suppress`:
  CER 5.36%, WER 12.43%, 0% empty (strict 5.53% / 12.92%; punctuation
  ignored WER 11.07%). It overfit after epoch 1 (LR too high).
- The app uses this checkpoint (`APP_CHECKPOINT` in `src/config.py`).
- `outputs/checkpoints/{best_model,latest_checkpoint}` are the old run
  (lr 5e-5, `<s>`-start labels; CER 44.7% from the `<s>` loop). Historical only.
- Phase 3 step 1 done: 8-best + trigram LM rescoring (`src/lm/`, WikiText-103
  train in `data/external/`), cross-fitted WER 12.31% → 11.26%. 9.6% of
  validation lines occur verbatim in IAM train text: always also report the
  overlap-free subset when an LM uses IAM train text.
- Next: run `stage1_v3_<date>` (peak LR 1e-5, 5% warmup, 10 epochs).
