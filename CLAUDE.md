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
8. **No benchmark text in training data, word or phrase.** Synthetic lines,
   lexicons and LMs must not contain vocabulary **or phrasing** that belongs to
   a benchmark transcript: `data/user_samples/ground_truth/*.txt`,
   school_notebooks val/test, IAM validation/test. `src/data/blocklist.py`
   builds both lists automatically - benchmark words, and every benchmark
   three-word sequence, each minus what IAM train already contains, since that
   leaks nothing. `src/data/synthetic.py` filters every pool, frame, username
   and generated line through them, and sentence frames may not be copied from
   a benchmark page ("Say my name", "I am ___ of ___" and "Conditions for ___ :-"
   were, and are gone). `tests/test_blocklist.py` fails on any overlap. Any new
   generator must go through the same filter.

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

## Known state (2026-11-22)
- **App checkpoint: `outputs/checkpoints/stage1_v3_20261121/best_model`**
  (`APP_CHECKPOINT`), epoch 10, peak LR 1e-5. Full validation, `beam4_suppress`:
  CER 3.10%, WER 7.93%, 0% empty (strict 3.23% / 8.33%). Both IAM targets met.
  B1 thresholds retuned for it: first word < 0.61, others < 0.50.
- Earlier runs, historical only: `stage1_v2_20261025` (CER 5.36%, WER 12.43%)
  and `outputs/checkpoints/{best_model,latest_checkpoint}` (the old `<s>` loop).
- Phase 3 step 1 (n-best + word trigram LM rescoring, `src/lm/`) is built but
  not in the app. 9.6% of validation lines occur verbatim in IAM train text:
  always also report the overlap-free subset when an LM uses IAM train text.
- **Real photos are the open problem:** end-to-end CER about 0.40 on the user's
  pages. Two fixes landed 2026-11-22: the app trims hand-drawn line boxes to the
  writing (`trim_box_to_ink`), and training gained crop-margin augmentation.
- **Synthetic vocabulary and phrasing are blocklist-filtered** (hard rule 8).
  The first version leaked the benchmarks' own words (Aditya, Kiran,
  microsporangium, geitonogamy, xenogamy, aniridia, glaucoma, the stem
  swordsguy) and their phrasing ("Say my name" is a whole line of the `name`
  page). The filter now keeps 2,414 benchmark-specific words and 20,029
  three-word sequences out of training data.
- **v4 data mix is ready but not trained.** `src/data/mixture.py` combines IAM
  train (9,350), GNHK train (4,196), school_notebooks train (1,438) and
  synthetic lines; `--mix`, `--epoch-lines`, `--photo-aug-prob` and
  `--init-checkpoint` in `scripts/train.py`. GNHK came from a mirror
  (`data/derived/gnhk`, image-independent split, training only, never a
  benchmark). Fonts for synthesis: `data/external/fonts` (12 SIL OFL families).
- **Real-photo line crops are masked to their own line** (`src/data/line_crops.py`):
  everything outside the annotation's word polygons becomes paper, and a line
  with more than 60% of its ink outside them is dropped. Rebuilt 2026-11-22 for
  GNHK (all splits) and school_notebooks **train only** - its val and test
  crops are the frozen benchmark and were deliberately left untouched, so the
  train crops are masked while the benchmark crops are not.
- `--num-workers 2` is verified on this machine (spawned workers, per-worker
  augmentation seeds); the mixture needs it to stay GPU-bound.
