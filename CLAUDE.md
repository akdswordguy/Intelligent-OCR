# Intelligent-OCR — project guide for Claude Code

Handwritten-line OCR: fine-tune `microsoft/trocr-base-stage1` on IAM
using writer-independent splits, plus a Tkinter review app for pages and
PDFs. **Roadmap: `docs/IMPROVEMENT_PLAN.md` (accuracy) and
`docs/INTELLIGENT_REVIEW_SPEC.md` (line detection + Word-style review), and
`docs/PRODUCT_PLAN.md` (zero-budget on-device product), and
`docs/REAL_WORLD_PLAN.md` (real-photo readiness), and
`docs/FINAL_APP_SPEC.md` (v1.0 product UI — the closing phase). Read them first.**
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
   Both seals are **enforced** in `scripts/evaluate_ocr_checkpoints.py`: a
   `--split test` run and a `--dataset-csv .../test.csv` run both refuse
   without `--final-test-run "<who asked and why>"`, which lands in the run
   manifest, and both refuse `--limit`. The `--dataset-csv` half of that guard
   was missing until 2026-12-11, so school_notebooks test was readable by any
   ordinary run for the three weeks it existed; nothing had read it.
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

## Known state (2026-12-13)
- **App checkpoint: `outputs/checkpoints/stage1_v5_20261210/best_model`**
  (`APP_CHECKPOINT`), since 2026-12-11. Full validation, `beam4_suppress`:
  CER 3.22%, WER 8.10%, 0% empty (strict 3.34% / 8.49%). Both IAM targets met.
  Details in the v5 entry below.
  **B1 is retuned for it and for precision, not recall** (FINAL_APP_SPEC §4):
  first word < 0.40, others < 0.26, which flags 3.3% of correct words and
  catches 44.8% of errors, against v3's 9.2% / 74.3%. A false alarm costs more
  than a miss, because the draft is editable and read anyway. The `doubtful`
  rule (50.4% caught at 3.7% flagged) is the preferred rule for the UI phase
  and needs a third threshold `low_confidence_flags` does not take.
  **B2 and the writer-spelling pass are retuned for v5** (2026-12-11), so
  nothing in `src/config.py` is stale any more. B2: ceiling 0.20, gain 3.0,
  length 6. Writer spelling: gain **10.0**, raised from 3.0. Details in the
  two bullets below.
- Previous app checkpoint, historical: `stage1_v3_20261121/best_model`
  (epoch 10, peak LR 1e-5), full validation CER 3.10% / WER 7.93%
  (strict 3.23% / 8.33%), B1 at 0.61 / 0.50. Still the best IAM checkpoint,
  by 0.12 CER points; v5 is 3.69 points better on school_notebooks.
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
- **v4 is superseded by v5, historical only.**
  `outputs/checkpoints/stage1_v4_20261125/best_model` (epoch 3, early-stopped
  after 7). school_notebooks val CER 7.94% / WER 19.64% (v3: 10.08% / 23.85%),
  but IAM validation CER 4.36% / WER 10.23% (v3: 3.10% / 7.93%), so it failed
  the real-world gate and the app still loads v3. Real pages unchanged
  (e2e CER 0.41). `outputs/evaluation/release_20261125/comparison.json`.
- **bio2's regression is the ground truth, not the model.** v4 transcribes the
  hand-drawn margin bullets that `bio2.txt` omits, on 8 of 13 lines; stripping
  them puts its WER below v3's. GNHK train is where it learnt list markers
  (6.6% of its lines) and capitals (4.6%). Photo augmentation is not implicated:
  at p=0.5 a clean-trained v3 still reads augmented crops at 3.82% CER
  (`outputs/evaluation/photo_aug_sensitivity_20261127.json`).
- **v1.0 app: PySide6 + ONNX Runtime fp32** (decided 2026-12-11,
  `docs/FINAL_APP_SPEC.md`). PySide6 because it is LGPL and MIT can ship it,
  where PyQt6 is GPL. `.build-venv` is the packaging env: PySide6, onnxruntime,
  pillow, pymupdf, numpy, and **no torch**; `.venv` keeps PyTorch for training.
  ONNX fp32 reproduces the checkpoint **exactly** - identical output on 50/50
  validation lines - so release numbers carry over. **int8 is rejected:** 6.93%
  CER against 1.00%, 28 of 50 lines changed. Two expectations failed: fp32 ONNX
  is the same size as the checkpoint (1,475 vs 1,472 MB - the saving is the
  runtime, not the weights), and ONNX is **slower** on CPU (0.74x), not faster.
  **Open problem: 7.6-10.2 s/line on CPU means a 25-line page takes 3-4
  minutes.** `outputs/evaluation/onnx_benchmark_20261211/summary.json`;
  benchmark lines are the first 50 of validation and are easy (1.00% CER
  against 3.22% full), so only the comparison is meaningful.
- **The v1.0 Qt app is feature-complete except the build** (2026-12-11,
  `src/app_qt/`, `scripts/run_app.py`). Five screens: start, progress, line
  boxes before OCR, two-pane draft (page + editable text, linked both ways,
  boxes editable with single-line re-read), camera. Export writes PDF
  (`QPdfWriter`), Word (`_write_docx`), a searchable PDF whose invisible layer
  can carry the reader's text (`_write_searchable_pdf(..., line_texts=)`), and
  the review JSON behind `--dev`; each save asks exact-or-clean only when the
  two differ. 556 tests.
  **Two things to know before changing it.** (1) The `DocumentPage` is shared
  between the worker thread and the window **by reference with no lock** - the
  editor holds the very same `ReviewWord` objects. Safe only because jobs are
  one at a time at the window's request and the window locks page structure
  (the box view included) while one runs. A second worker or any background job
  breaks it silently. Stated in the README's known limits and at the top of
  `src/app_qt/worker.py`. (2) `PROJECT_ROOT` in `src/config.py` is now
  frozen-aware: beside the executable when `sys.frozen`, overridable with
  `INTELLIGENT_OCR_ROOT`.
- **The Windows build works and is verified** (2026-12-11).
  `packaging/intelligent_ocr.spec` + `scripts/build_release.py`
  (`--check` / `--assets` / `--with-model`). `.build-venv` now has
  **CPU-only torch 2.11.0+cpu** (469 MB installed, against 4,415 MB for the CUDA
  wheel), transformers 4.46.3 and pyinstaller 6.22.3. **App folder: 726 MB**,
  4,290 files, ~4 minutes to build (712 MB before `torch.distributed` and
  `torch.testing` had to go back in).
  **Packaging is torch, not ONNX**, revising `FINAL_APP_SPEC`: the ONNX decision
  predates its own measurement (fp32 same size as the checkpoint, 0.74x CPU
  speed; int8 6.93% CER against 1.00%), and `optimum`'s ONNX path needs torch
  anyway, so torch-free means hand-writing numpy preprocessing and a 4-beam
  decoder.
  **Split distribution** (`src/app_qt/model_store.py`): the model and LM are
  published as two zips, **1,428 MB + 87 MB = 1,515 MB**, fetched on first run
  into `%LOCALAPPDATA%/IntelligentOCR` and SHA-256 verified before install.
  Hashes are in `packaging/assets.json`, and **`base_url` is set** (2026-12-13)
  to `https://huggingface.co/akdswordguy/intelligent-ocr-v5/resolve/main`;
  override it with `INTELLIGENT_OCR_BASE_URL`.
  `--with-model` still gives one ~2.5 GB folder; both shapes share one lookup
  path (cache, then beside the exe, which is also how a checkout resolves).
  App in `dist/app/KiraOCR/` (gitignored). **`dist/assets/` is gone** - the two
  archives live on Hugging Face now, and `--assets` rebuilds them when needed.
- **`--selftest` is how you tell whether a build works** (`src/app_qt/selftest.py`).
  A windowed exe has no console, so a broken build is silent. It runs the whole
  stack with no window or display, writes a JSON report and returns the verdict
  as an exit code; `--fetch` downloads a missing model so the first-run path is
  itself under test. **Verified end to end**: the packaged app reads IAM
  validation line `a01-007-00` identically to source, and a clean-cache run
  fetched 1,515 MB, verified both checksums, installed 1,750 MB and read the
  line. Measured first-line latency, packaged, CPU: **~30 s** (torch 17.5 s,
  checkpoint 7.8 s, read 7.1 s), then ~7 s a line.
  **Two bugs it caught, both otherwise silent:** the spec excluded
  `torch.distributed`/`torch.testing`, which `import torch` pulls in itself, and
  the self-test imported `jiwer` via `src.metrics`, which the bundle excludes.
  The exclude check that had passed compared only top-level module names;
  `tests/test_packaging.py` now parses the spec's list and compares full dotted
  names, in `.build-venv` (not `.venv`, where `accelerate` is installed and
  transformers imports it).
- **The build gates itself on a whole page, and the 0xc0000374 crash is still
  open** (2026-12-12). `scripts/build_release.py` ends by running the built exe
  over `data/user_samples/image1.png` (13 lines) through the real window and
  worker, failing the build on a crash, a hang, a bad check or an empty draft;
  `--no-gate`, `--gate-only`, `--gate-page`. The frozen build passes: 13 lines
  at **6.04 s a line** on the worker thread, 547 characters, text identical to
  the same page read from source on the GPU.
  **What the reported crash was not.** A packaged exe died twice with
  `0xc0000374` (heap corruption) in the user's GUI, and the faulthandler
  traceback named `app.exec()` on the main thread - where the heap was next
  touched, not where it was damaged. The leading theory was torch's OpenMP pool
  under a Qt worker thread. It is not supported: only one OpenMP runtime ships
  (`torch/lib/libiomp5md.dll`; `tests/test_runtime.py` fails if a second
  appears), there is no libgomp anywhere, `OMP_NUM_THREADS=1` changed nothing,
  and worker-thread inference frozen demonstrably works. **The crash has never
  been reproduced here and remains unexplained.**
  **Every "hang" was the self-test, not the app.** `src/app_qt/page_selftest.py`
  pressed Read before the window's queued slot had taken the detected boxes, so
  the app raised "Add at least one box first" - a modal dialog with nobody
  offscreen to dismiss it, which looks exactly like the crash being hunted. It
  then read the editor before the window had filled it and **exported an empty
  document twice with a green verdict**. Both are now waits on the state the
  flow needs, an empty draft fails, dialogs are recorded as failures rather than
  shown, and the window is `show()`n and really painted.
  **Thread pinning is kept but unproven, and applies only to the window**
  (`src/app_qt/runtime.py`, `packaging/rthook_threads.py`): `OMP_NUM_THREADS=1`
  and `KMP_DUPLICATE_LIB_OK=TRUE` from a PyInstaller runtime hook, plus
  `set_num_threads(1)` / `set_num_interop_threads(1)`. Insurance, not a fix -
  say so. **It is never applied in the reader child** (`is_reader_child`), and
  `child_environment()` strips any cap this process set itself.
  **The "about 4%" once written here was wrong** - two unmatched runs, reported
  as a measurement. One thread costs a **factor of six** on CPU: measured with
  the CPU-only wheel on four crops, 10.33 s a line at 1 thread, 1.96 s at 4,
  1.72 s at torch's default 8. That error is why the first child build read a
  page at 15.4 s a line.
  **How to debug the next one.** The window logs every stage, every line as it
  is read, and its pid; `faulthandler` is Unix-only for signals, so creating
  `%LOCALAPPDATA%/IntelligentOCR/logs/dump-now` makes a stuck process write
  every thread's traceback into its crash log and carry on. That is what found
  the dialog. It cannot help if the stuck thread holds the GIL.
- **Inference runs in a child process; the window has no torch in it**
  (2026-12-12). The packaged app died with `0xc0000374` inside the first
  inference of a page, on the worker thread, **with a window on screen**, while
  the same exe read the same page cleanly headless - so the offscreen gate
  could not see it and never will. `src/app_qt/infer_child.py` (`--infer`,
  `--infer-server`, dispatched at the top of `scripts/run_app.py` before Qt is
  imported) and `src/app_qt/child_reader.py` (`ChildReader`,
  `ChildRecognizer`). The adapter has the same two methods as
  `PresetRecognizer`, so `recognize_page`, `reread_region` and `retry_region`
  are untouched and the crops, not the page, cross the boundary.
  **Do not put torch back in the window process.** Two tests enforce it: the
  child is imported in a bare interpreter and fails if PySide6 appears, and
  `run_app.py` is parsed as code to check the dispatch precedes any Qt import.
  The self-test records `no torch in this process` and forces a reader failure
  to prove the window reports it and stays up.
  Measured: 13-line page read through the child, source (GPU), 2.08 s a line,
  text identical to in-process - same 547 characters, same 88 review words,
  same 9,219-byte PDF. The child is kept for the session (the checkpoint is
  ~25 s to load), stopped when the window closes, and the timeout is 180 s plus
  30 s a line because a flat 180 s would kill a working 25-line page.
  **Watch the thread count after any change here.** The first child build
  inherited the window's one-thread cap and read at 15.4 s a line against the
  in-process build's 6.0; un-pinning the child is what fixes it, and the child
  logs `reading with N torch threads` on every start so the next regression is
  one grep away.
  **The mechanism was never identified** - not duplicate OpenMP runtimes (only
  one ships), not thread count (`OMP_NUM_THREADS=1` changed nothing). The split
  works without knowing it, which is the point.
- **v1.0 and v1.1 are released** (both 2026-12-13, hours apart). Both on GitHub at
  `akdswordguy/Intelligent-OCR`, built from `.build-venv`, gated on a whole page
  before upload, and each asset's SHA-256 was checked by downloading the
  published file back and re-hashing it - not assumed from the local copy.
  * v1.0 `IntelligentOCR-v1.0-Windows.zip`, 296,794,390 B,
    sha256 `7e36c2a7...606e80`, tag `v1.0`.
  * v1.1 `KiraOCR-v1.1-Windows.zip`, 297,323,407 B,
    sha256 `df0131ee...8afc3b`, tag `v1.1` at commit `45c8eef`.
  **Both HF and GitHub are authenticated in this environment** - `hf` as
  `akdswordguy`, and GitHub CLI 2.106.1 (installed 2026-12-13, at
  `%ProgramFiles%\GitHub CLI\gh.exe`, not on PATH in an existing shell) with
  `repo` scope. The earlier note here saying there were no HF credentials is
  obsolete. **Never put a token in a file or in chat**: the user runs
  `hf auth login` / `gh auth login` and the CLI is used already-authenticated.
  **Zip the release with Python's `zipfile`, not PowerShell's
  `ZipFile.CreateFromDirectory`.** .NET Framework 4.x writes every entry with a
  backslash separator, which violates the ZIP spec; Windows Explorer hides it,
  but `unzip` on macOS or Linux extracts 4,289 flat files literally named
  `KiraOCR\_internal\...`. The first v1.0 archive had exactly that and was
  rebuilt. `tests/test_branding.py` does not catch this - check it by hand.
- **The app is KIRA.OCR since v1.1** (2026-12-13, `src/app_qt/branding.py`,
  `src/app_qt/splash.py`). Only the user-facing name changed: the package is
  still `src.app_qt`, the logger still `intelligent_ocr`, and the download
  cache still `%LOCALAPPDATA%/IntelligentOCR` - renaming that last one would
  hide a user's already-fetched 1.5 GB model from the app that fetched it, and
  `tests/test_branding.py` enforces all three. The executable and its folder
  are now **`KiraOCR.exe`** in `dist/app/KiraOCR/`; the spec, `build_release.py`
  and the gate were renamed together, because a mismatch there builds cleanly
  and only fails at the gate.
  **`asset_path` resolves through `sys._MEIPASS`, never `config.PROJECT_ROOT`.**
  They are different places in a frozen build - the model sits beside the
  executable, the branding files ship inside the bundle - so conflating them
  finds the icon only when running from source.
  **The splash is pure Qt in the window process and must stay torch-free** (a
  test parses its imports). It plays the GIF once by stopping at
  `frameCount()-1`, hands over when both the animation has finished and a
  2,600 ms minimum has passed, and is skipped entirely by `--selftest` and by
  the reader child. **`QMovie.isValid()` is not a sufficient guard**: it only
  reports that Qt found a handler for the format, so a truncated GIF passes it,
  plays nothing, and leaves every launch staring at a blank card for the full
  3 s safety timer. Frame 0 is decoded instead - which also fixed the aspect
  fit, since `currentImage()` is null before playback.
- **The export is typeset, not pinned to a corner** (2026-12-13,
  `src/application/layout.py` shared by both writers). A4, 25 mm sides /
  22 mm top, 11.5 pt body at 17 pt leading, `#1f2937`, 9 pt after each
  paragraph, one draft line per paragraph, flowing onto page 2+.
  **The reported cause was wrong and worth remembering**: it was blamed on
  "fixed `drawString` coordinates", but there is no reportlab and no
  `drawString` in this project - the PDF was already a flowable
  `QTextDocument`. The real defect was a dpi confusion, and two more were
  found by measuring: no page 2 at all, and **no extractable text** (every
  glyph drawn as a filled box).
  **Qt resolves a font's point size through the paint device's dpi (300 for
  `QPdfWriter`) but scales a block's margins and fixed line height by
  `device dpi / 96`.** The two conversions differ; converting block metrics
  through 300 gave 81.3 pt leading. `LAYOUT_DPI = 96.0` is why. Qt also
  **collapses adjacent block margins to the larger of the two**, which
  silently swallowed the blank-line gap until it was added to the top margin.
- **The first-run download has a timeout and says how it is going**
  (2026-12-13, `src/app_qt/model_store.py`). `urlopen` had none, so a quiet
  connection would have blocked for ever; it is 60 s now, and a stall raises
  `AssetError` naming the URL rather than a bare `TimeoutError`.
  **The reported "hang" was not one** - a thread dump (drop
  `%LOCALAPPDATA%/IntelligentOCR/logs/dump-now`) put it in `ssl.read`, and the
  killed run's scratch folder held 785 MB already downloaded. Three things made
  a working download look dead: the self-test passed `announce=lambda: None`
  and no progress callback, the part-file lives in a scratch subfolder, and
  **Windows reports 0 bytes for a file still open for buffered writing**.
  `model_store.periodic` now logs MB, percentage, rate and an estimate every
  10 s. Throughput varies a lot - 1.8 to 9.4 MB/s measured - so quote first-run
  time as roughly 4-15 minutes, not a single number.
- **No printed-vs-handwritten classifier exists.** GNHK's `type: H`/`P` is
  dataset annotation used by `src/data/gnhk.py` to keep printed lines out of
  training, not a predictor. Filtering printed regions automatically would mean
  training one; deleting those boxes on the line-review screen is the v1.0
  workaround, and it speeds the page up too. Future work, with the learnt line
  detector.
- **Grammar pass by confusion set is on** (2026-12-11,
  `src/application/grammar.py`, `GRAMMAR_ENABLED = True`,
  `GRAMMAR_MIN_GAIN = 8.0`, third highlight colour, tracked change like
  spelling). 36 groups / 84 words; candidates come from the fixed list, never
  the lexicon, so it can never rewrite a name. Measured three ways
  (`outputs/evaluation/grammar_v1_20261211/`): hand-built 50-line set 15 of 36
  errors fixed with 0 damage; 16,095 words of correct transcripts 0 proposals;
  3,601 words of v5 OCR output 0 proposals. **The hand-built set alone
  recommended gain 4.0 and would have been wrong** - it holds only 14 correct
  lines, so it cannot see a false-alarm rate; the corpora can, and at 4.0 found
  9 false alarms and 3 proposals sitting on misread words. `GRAMMAR_SKIP_DOUBTFUL`
  never judges a word the OCR doubts; it changes nothing at 8.0 and is there for
  if the threshold moves. Recall of 41.7% is optimistic by construction - see
  the method note in `docs/IMPROVEMENT_PLAN.md`.
- **Beam 4 stays; greedy is 1.8x faster and clearly worse** (2026-12-11,
  `outputs/evaluation/decoder_speed_20261211/`). New preset `greedy_suppress`
  differs from `beam4_suppress` only in beam count. v5, full splits: IAM val
  3.49% / 8.93% against 3.22% / 8.10%; school val 7.35% / 18.91% against
  6.39% / 16.76%. The school WER cost (2.15 points) exceeds every
  post-correction gain combined. The speedup is 1.8x, not 4x, because the
  encoder runs once either way. **The page-speed problem is still open** and
  must be solved elsewhere; `scripts/benchmark_decode_speed.py` is the harness
  for engine x device x batch size, not yet run.
- **Post-correction buys little once the recogniser is good** - a cross-phase
  finding, recorded in `docs/IMPROVEMENT_PLAN.md`. LM rescoring gained 1.05 WER
  points on IAM with v2, 0.06 on school val with v4, and B2 gained 0.08 on
  school val with v5. The effort belongs in the model and the segmentation:
  half the real-page error is segmentation (40.60% e2e against 20.95% on gold
  crops), a bigger prize than all three put together. Negative results, kept
  on purpose.
- **Rescoring does not reach the product goal.** With v4 and the WikiText LM,
  school_notebooks val WER 19.36% → 19.30% and real pages 71.31% → 69.62%
  end to end; the 8-beam oracle on school val is 13.97% WER. `src/lm/rescore.py`
  is the shared scoring rule; `scripts/rescore_nbest.py` now takes any dataset
  and `scripts/evaluate_realworld.py` takes `--nbest`/`--rescore-lm`.
- **B2 auto-correct exists and is measured** (`src/application/autocorrect.py`,
  `scripts/evaluate_autocorrect.py`, thresholds in `src/config.py`).
  **Retuned for v5 on 2026-12-11**: ceiling 0.20, gain 3.0, distance 1,
  length 6. school_notebooks val, 451 lines: CER 6.33% → 6.31%, WER
  16.59% → 16.51%, 12 edits of which 3 helpful, **0 harmful**, 9 neutral
  (`outputs/evaluation/autocorrect_school_val_v5_20261211/sweep.json`).
  v4's settings **fail the gate on v5** - CER rises to 6.34% with 4 helpful
  against 4 harmful - because v5 is better calibrated and a 0.30 ceiling now
  admits words it reads correctly. Distance 2 is uniformly worse at every
  ceiling. **The effect is tiny and should be described as such:** 3 helpful
  edits in 451 lines is 0.08 WER points. B2 is kept because it is free and can
  no longer do damage, not because it moves the headline numbers. Retune after
  any retrain, like B1's.
- **Writer-spelling correction is a second pass** (`src/application/spellcheck.py`,
  `scripts/evaluate_spellcheck.py`, thresholds in `src/config.py`). B2 is gated on
  OCR confidence, so it never sees a word the model read correctly and the writer
  misspelled; this pass reads the final text with no gate. Its dictionary is the
  top-50k lexicon (`src/application/lexicon.py`, shared with B2), it only acts on
  words the LM has never seen, and every proposal is a **tracked change**: the app
  keeps an exact transcript and a clean copy (toggle, purple highlight) and the
  export writes both. CER/WER cannot judge it - the benchmarks keep the writers'
  mistakes - so it is measured as fixes vs damage on a hand-checked sample:
  school_notebooks val, 74 proposals over the reference lines, **64 correct, 10
  misleading** (a real word, not the writer's), 0 correctly spelled words changed
  (`outputs/evaluation/spellcheck_school_val_20261210_v2/`).
  **Retuned for v5 on 2026-12-11: `SPELLCHECK_MIN_GAIN` 3.0 → 10.0**, which is
  the one real change that retune produced. On v5's OCR output at gain 3.0,
  five of 20 proposals concerned writer spelling and only **one was right**;
  the other four offered a different real word ("duate" → "date" for
  *graduate*, "factured" → "fractured" for *manufactured*, "healths" →
  "healthy" for *health*, "legaly" → "legal" for *legally*) - mostly fragments
  of a word split over a line break, the failure this pass is most prone to.
  Gain 10.0 removes all four and keeps the one fix. Because fitting a rule to
  five examples proves nothing, it was then checked against the **74
  hand-labelled reference proposals**: precision 86.5% → **97.7%** (64/10 →
  43/1), at the cost of 21 of the 64 fixes. Gain 12.0 reaches 25/0, buying the
  last misleading proposal for 18 more lost fixes - not worth it.
  (`outputs/evaluation/spellcheck_school_val_v5_20261211{,_gain10}/`.)
  The earlier note here said no gain threshold separates the ten from the 64;
  that was the wrong conclusion - 10.0 separates nine of the ten, and the
  question was only ever what the lost fixes are worth. For a user-facing
  suggestion they are worth less than the damage, as with B1.
  **The reference-source measurement does not depend on the checkpoint** - it
  proposes over the transcripts - so the 2026-12-10 figures were never stale;
  only the OCR-source behaviour needed re-measuring. Every proposal remains a
  tracked change: nothing is applied silently.
- **v5 is trained and is the confirmed release model** (2026-12-11), but the
  app does not load it yet. `outputs/checkpoints/stage1_v5_20261210/best_model`,
  epoch 8 of 8, `--mix "iam=0.55,gnhk=0.20,school=0.10,synthetic=0.15"`,
  `--epoch-lines 17000`, `--learning-rate 5e-6`, `--photo-aug-prob 0.2`,
  `--val-cer-limit 0.034` (an epoch above that IAM validation CER can never
  become best_model; 6 of 8 epochs met it, against none of v4's), initialised
  from `stage1_v3_20261121/best_model`. Full splits, `beam4_suppress`
  (`outputs/evaluation/release_20261211/comparison.json`): IAM validation CER
  3.22% / WER 8.10% (strict 3.34% / 8.49%), school_notebooks val CER 6.39% /
  WER 16.76%, real pages 40.60% / 74.68% end to end and 20.95% / 52.74% on
  gold crops. Both gates pass. Raw page WER rose while CER fell: that is the
  v4 list-marker artifact again, and with leading markers ignored v5 beats v3
  on all four page metrics (e2e 39.37% / 71.18%, gold crops 19.78% / 49.34%).
  **The app loads it since 2026-12-11** (`APP_CHECKPOINT` moved, B1 retuned);
  B2 and the writer-spelling pass are still to retune, as above. Not worth
  another training run - the epoch-8 gain was 0.0008 selection CER at LR 0,
  and half the page error is segmentation.
  **Known issue, flagged and not being chased:** on real pages v5 has the best
  CER and the worst WER of the three, because it inserts spaces inside words
  v3 kept whole (`aswell` -> `as well`, `CSE` -> `C B E C`): 28.3% more words
  than the reference against v3's 19.0%, on the same amount of ink. One
  spurious space costs ~0.08% CER and ~0.84% WER, which is the whole
  divergence. See the "Known issue" block under REAL_WORLD_PLAN step 3.
  **0.2, not 0.35:** the probability is per transform, so it stacks - 0.35
  averages 2.8 transforms per image and 0.5 averages 4.0, which is what hurt
  bio2 in v4. Anywhere still saying 0.35 is stale (REAL_WORLD_PLAN section 4
  is right).
- **The sealed test run is done (2026-12-11), once, v5 only.** Frozen at commit
  `1053952b` (pre-rewrite hash; now `883ac0e5` - see
  `docs/HISTORY_REWRITE_20261211.md`); reported, never used to decide anything.
  `outputs/evaluation/final_test_20261211/v5/iam_test` and
  `final_test_20261211_part2/v5/{school_notebooks_test,real_pages}` (the run was
  interrupted after the IAM half and resumed with `--skip iam`, so IAM test was
  read exactly once). IAM test (1,925): CER 3.37% / WER 9.27%, strict 3.53% /
  9.80% - **both project targets met on the sealed split.** school_notebooks
  test (505): CER 10.78% / WER 21.33%, strict 11.04% / 22.60%. Real pages
  unchanged from step 3. **Do not re-read either test split.**
  **The school val-test gap is writer difficulty, not contamination.**
  school_notebooks has only 12 writers, split 6 train / 3 val / 3 test, so each
  number averages three people. Per-writer CER over the six held-out writers:
  5.75 / 5.77 / 6.78% (val) and 6.82 / 10.01 / 14.72% (test) - a 2.6x spread
  against the 4.4-point split gap; dropping test's hardest writer moves it to
  8.91%. **Quote a range: ~6-11% CER, ~17-21% WER** on unseen school
  handwriting (pooled over all six: 8.63% / 19.10%, 956 lines). Never quote one
  split's figure as the product's accuracy. v5's epoch selection did use
  `mean(IAM val CER, school val CER)`, so school val was an optimisation target
  - real, but not what this gap shows.
- **v4 data mix (2026-11-22).** `src/data/mixture.py` combines IAM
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
