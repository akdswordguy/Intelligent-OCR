# KIRA.OCR

*(the repository, the package and the logs are still `intelligent_ocr`;
only the product's name changed, in v1.1)*

Reads handwritten pages on your own machine and gives you an editable draft.

## What it is

Point it at a photo of a notebook page or a scanned PDF. It straightens the
page, finds the lines of writing, reads them with a handwriting model, and
shows you the result as a draft you can edit - with the words it is unsure of
highlighted, so you know where to look. Then you save it as Word or PDF.

It is a **reading aid, not a transcription service.** On clean scanned lines it
reads at about 3% character error; on a phone photo of a real notebook page,
nearer 40% end to end. So expect to correct it. What it saves you is the typing
and, more usefully, it tells you which words to check: the highlights catch
about half the errors while flagging under 4% of the correct words
([Results](#results) has the measurements and their limits).

Everything runs locally. No account, no upload, no cloud service - the model
file sits on your disk and the page never leaves the machine.

Three things it is not:

- **Not a printed-text OCR.** It is trained on handwriting. Printed text, a
  calendar header on a diary page, a form's pre-printed labels - it will try to
  read them and do it badly. Delete those boxes before reading.
- **Not a layout engine.** It reads lines in reading order. Columns, tables,
  marginalia and diagrams come out as lines of text.
- **Not fast.** See [Install and run](#install-and-run-from-source) for the real numbers: a
  page takes seconds on a GPU and minutes on a CPU.

## Download (Windows)

Grab the latest release - no build needed:

**[KIRA.OCR v1.1 for Windows](https://github.com/akdswordguy/Intelligent-OCR/releases/download/v1.1/KiraOCR-v1.1-Windows.zip)** (~283 MB)

Unzip it anywhere and run `KiraOCR.exe`.

- Windows SmartScreen may warn you, because the app is **not code-signed**:
  click **More info**, then **Run anyway**. (Nothing here can make that warning
  go away except a signing certificate.)
- On first launch it downloads the handwriting model, about 1.5 GB, **once** -
  roughly 4 to 15 minutes depending on your connection. It is checked against a
  SHA-256 before anything is installed, and kept in
  `%LOCALAPPDATA%\IntelligentOCR`.
- After that it works **fully offline**. Nothing is uploaded, ever.

Windows 10 or 11, 64-bit. There is no macOS or Linux build.

## Install and run (from source)

For development, training, or any platform without a release. Windows,
Python 3.13, and about 4 GB of disk for the environment and the model.

```powershell
git clone <this repository>
cd Intelligent-OCR
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

That brings in PyTorch, Transformers, PySide6, Pillow and PyMuPDF. A CUDA build
of PyTorch is worth having: the app runs on the CPU, but see the speed note
below.

You also need the fine-tuned checkpoint in
`outputs/checkpoints/stage1_v5_20261210/best_model` (about 1.4 GB).
`src/config.py` names it as `APP_CHECKPOINT`; point that at wherever you put it.
Training it yourself is [Reproducing the work](#reproducing-the-work).

Then:

```powershell
.\.venv\Scripts\python.exe scripts\run_app.py                 # open the app
.\.venv\Scripts\python.exe scripts\run_app.py page.jpg         # with a page already chosen
.\.venv\Scripts\python.exe scripts\run_app.py --dev            # with the developer menu
```

**How long a page takes.** Reading is one line at a time, 4-beam search:
roughly **0.4 s a line on an 8 GB GPU** and **7-10 s a line on a CPU**. A
25-line page is therefore about 10 seconds on a GPU and **3-4 minutes on a
CPU**. The progress screen counts lines so the wait is honest rather than a
spinner, but there is no way around the arithmetic yet - this is the app's worst
remaining problem. Deleting the boxes you do not want before reading is the one
lever you have: the cost is per line, so ten fewer boxes is ten fewer lines.
Greedy decoding was measured as a fix and rejected - 1.8x faster and clearly
worse ([docs/IMPROVEMENT_PLAN.md](docs/IMPROVEMENT_PLAN.md)).

The first page of a session also pays about 30 seconds to load the model. Later
pages do not.

## Using it

1. **Choose a page** - a picture, a multi-page PDF, or **Take a picture** with
   the machine's camera. Fill the frame with the page, square on, in as much
   light as you have; a dim or angled photo is the single biggest cause of bad
   readings.
2. **Check the boxes before reading.** Every line it found is drawn on the page.
   Delete the ones that are not handwriting you want - printed headers, page
   numbers, stray marks - and draw a box round anything it missed. This screen
   exists because deleting a box costs nothing and deleting its text afterwards
   costs a re-read.
3. **Read it.** The progress screen names the stage and counts the lines.
4. **Edit the draft.** The page is on the left with its boxes, your draft on the
   right, and the two point at each other: click a box to put the cursor in that
   line, move the cursor to highlight that box. Type anywhere, any time - it is
   an ordinary text editor that happens to carry highlights.

   Three colours, and they mean different things:

   | Colour | Meaning | Where it shows |
   | --- | --- | --- |
   | Yellow | the model was unsure of this word | both versions |
   | Purple | this looks like a spelling slip by the writer | clean copy only |
   | Blue | this looks like the wrong word of a confusable pair (*their/there*) | clean copy only |

   Right-click a highlighted word for **Use this correction**, **Keep it as
   written**, **Never flag this word**, or one of the model's other readings.
   **F8** walks the flagged words in order. Typing freely in a line drops that
   line's highlights - the model no longer knows where its words are - and your
   text is never rewritten.

5. **Fix a bad box without redoing the page.** If a line read badly because its
   box was cropped too tight, drag or resize the box and re-read **that line
   only**. Everything else, your own edits included, survives. A line whose box
   you moved is greyed until you re-read it, so stale text cannot be mistaken
   for the new reading. Adding a box inserts its line in the right place;
   deleting one removes its line.
6. **Save it.** **Save as PDF** or **Save as Word** writes the draft as you left
   it. If the page has corrections you accepted, it asks which version you want:

   - the **exact transcript** keeps the writer's own spelling, as it is on the page;
   - the **clean copy** applies the corrections you accepted.

   The File menu also offers a **searchable PDF**: the original page image with
   the text laid over it invisibly, for when the scan should stay the document
   and the text is only there to make it findable.

With `--dev` a Developer menu appears, with the checkpoint and decoder in use
and a full review-record export (JSON: per-word confidences, every proposal and
every decision). Without it, no confidence number, threshold or checkpoint path
reaches the screen.

## Current goal

Fine-tune `microsoft/trocr-base-stage1` on the IAM Handwriting Dataset using writer-independent splits. The project deliberately does **not** use `microsoft/trocr-base-handwritten` for the main experiment because it has already been fine-tuned on IAM.

## Dataset

- 13,353 line samples, 657 writers, and 1,539 forms
- Train: 9,350; validation: 2,078; test: 1,925
- Splits are writer-independent: no writer belongs to more than one split.

Raw IAM forms are in `data/raw/iam/archive/`; cropped line images and split CSVs are in `data/processed/`.

## Historical baseline

The retired `microsoft/trocr-base-handwritten` baseline obtained CER 0.0607 and WER 0.3201 on 1,925 test samples. This is historical context only, not the independent Stage1 experiment.

## Current project status (2026-12-13)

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
  writer-spelling pass. The app loads `stage1_v5_20261210` with
  `beam4_suppress` and the precision-tuned doubtful-word thresholds
  (0.40 / 0.26). B2 and the writer-spelling pass are retuned for v5, so
  nothing in `src/config.py` is stale.
- **Shipped.** The two assets are published on Hugging Face at
  [akdswordguy/intelligent-ocr-v5](https://huggingface.co/akdswordguy/intelligent-ocr-v5)
  (weights only - no IAM data, no training images), and `base_url` in
  `packaging/assets.json` points at them, so a packaged app downloads the
  model on first run without a token.
- **Released (2026-12-13).** Two Windows builds, each gated on a whole page
  before upload, with the published asset downloaded back and re-hashed to
  confirm what users actually get:
  [v1.0](https://github.com/akdswordguy/Intelligent-OCR/releases/tag/v1.0),
  `IntelligentOCR-v1.0-Windows.zip`, 296,794,390 B, sha256 `7e36c2a7...606e80`;
  [v1.1](https://github.com/akdswordguy/Intelligent-OCR/releases/tag/v1.1),
  `KiraOCR-v1.1-Windows.zip`, 297,323,407 B, sha256 `df0131ee...8afc3b`.
- **v1.1 is the KIRA.OCR rebrand**: the product name, an app icon, and an
  animated splash that plays once while the window is built behind it. The
  executable is now `KiraOCR.exe`. Internals are untouched - the package is
  still `src.app_qt`, the logger `intelligent_ocr`, the cache
  `%LOCALAPPDATA%\IntelligentOCR` - so an existing installation keeps the
  1.5 GB model it already downloaded.
- **The export is typeset** (v1.1): A4, 25 mm sides, 11.5 pt body at 17 pt
  leading, one draft line per paragraph, flowing onto page 2 and beyond, in
  both the PDF and the Word file. It previously wrote everything in a tiny
  font in the top-left corner of a single page, with no extractable text.
- **The first-run download is bounded and reports progress** (v1.1): a 60 s
  socket timeout, and megabytes, percentage, rate and an estimate logged every
  ten seconds. Throughput varies enough that first-run time is best quoted as
  **roughly 4-15 minutes** for the 1,515 MB.

## Results

The released model is `outputs/checkpoints/stage1_v5_20261210/best_model`
(`microsoft/trocr-base-stage1`, fine-tuned). Decoder `beam4_suppress`,
preprocessing `autocontrast_grayscale`, every number below read from the
`summary.json` the evaluator wrote, never from memory.

**Every decision in this project was made on validation.** The table below is
what the choices were made on.

| Checkpoint | IAM validation (2,078 lines) | school_notebooks val (451) | 7 real pages, end to end (50) | the same pages, on correct line boxes |
|---|---|---|---|---|
| v3 | **3.10% / 7.93%** | 10.08% / 23.85% | 41.05% / **70.46%** | 20.55% / 52.74% |
| v4 | 4.36% / 10.23% | 7.94% / 19.64% | 41.18% / 73.42% | **20.35% / 51.90%** |
| **v5 (released)** | 3.22% / 8.10% | **6.39% / 16.76%** | **40.60%** / 74.68% | 20.95% / 52.74% |

CER / WER, case-insensitive, whitespace collapsed. v5 strict (case-sensitive):
IAM 3.34% / 8.49%, school 6.59% / 17.65%. 0% empty outputs and 0% repeated
phrases on both line splits. Source:
`outputs/evaluation/release_20261211/comparison.json`.

### The sealed test splits, read once

Read on 2026-12-11 on the frozen configuration, v5 only, **after** every
decision had been made. Reported, never used to choose anything.

| Split | Lines | CER | WER | strict |
|---|---|---|---|---|
| IAM test | 1,925 | **3.37%** | **9.27%** | 3.53% / 9.80% |
| school_notebooks test | 505 | 10.78% | 21.33% | 11.04% / 22.60% |

Source: `outputs/evaluation/final_test_20261211/v5/iam_test/` and
`outputs/evaluation/final_test_20261211_part2/v5/school_notebooks_test/`.
Both IAM targets - CER and WER under 10% - are met on the sealed split.

### What these numbers mean, and do not mean

- **IAM measures the recogniser, not the product.** IAM lines are clean,
  well-lit, pre-cropped scans. 3.37% CER there and ~40% on a phone photo of a
  notebook page are both true and measure different things.
- **Real handwriting accuracy is a range: ~6-11% CER, ~17-21% WER.**
  school_notebooks_EN has only **12 writers, split 6 train / 3 val / 3 test**,
  so each figure above averages three people's handwriting. Per-writer CER over
  the six held-out writers runs **5.75% to 14.72%** - a 2.6x spread, wider than
  the 4.4-point gap between the val and test splits, which is itself an
  accident of which writers landed where. Pooled over all six held-out writers:
  8.63% / 19.10% (956 lines). A new writer can fall outside the range; three
  writers cannot represent handwriting.
- **Half the real-page error is line segmentation, not reading** - 40.60%
  end to end against 20.95% on line boxes known to be correct.
- **The 7 real pages are a development signal, not a held-out estimate.** They
  were read many times while the app was built.

### Reading happens in another process

The window does not import torch. It starts the application again as a child
process (`--infer-server`), sends it line crops, and gets text and word
confidences back as JSON; `src/app_qt/infer_child.py` is that child and
`src/app_qt/child_reader.py` is the near side.

This is not an optimisation. The packaged app died with `0xc0000374` - Windows
heap corruption - inside the first inference of a page, on the worker thread,
with a window on screen, and the **same executable read the same page cleanly
with no display**. A native heap fault cannot be caught, and corruption that is
merely *detected* during inference may have been done at any earlier moment, so
there was nothing to handle and nothing to retry. Separating the two is the
only remedy that does not depend on knowing the mechanism, which was never
pinned down.

What follows from it:

- **The child must never import Qt.** `tests/test_infer_child.py` runs it in a
  bare interpreter and fails if `PySide6` appears, and reads `run_app.py` as
  code to check that `--infer` is dispatched before Qt is imported.
- **A child that dies is a message, not a crash.** Every failure - a child that
  will not start, one that stops answering, a timeout, a missing or short reply
  - becomes "Reading failed, please try again", with the pid, the exit code and
  the tail of the child's stderr in the log. The self-test forces a failure and
  asserts the window reports it, stays visible and still paints.
- **The model is loaded once**, not once a page: the child is kept for the
  session, so a single-line re-read stays quick. It is stopped when the window
  closes.
- **The child is not thread-pinned.** The window pins torch to one thread as
  insurance against a fault it can no longer have, holding no torch; the child
  is where reading happens and one thread costs it a factor of six on CPU
  (10.33 s a line against 1.72 s at torch's default). A cap you set yourself
  is passed through untouched.
- **The timeout scales with the page** - 180 s plus 30 s a line - because a
  25-line page on CPU legitimately takes minutes and a flat timeout would kill
  a working read.

`KiraOCR.exe --infer <page.png> <out.json> [--boxes <boxes.json>]` reads
a page from the command line with no window at all.

### Known limits of the app itself

- **A CPU-only machine is slow enough to matter:** 7-10 s a line, so 3-4
  minutes for a 25-line page. Unsolved.
- **Printed text is read as handwriting.** There is no printed-vs-handwritten
  classifier; GNHK's `type: H/P` labels are dataset annotation used to keep
  printed lines out of training (`src/data/gnhk.py`), not a predictor. Deleting
  those boxes on the line-review screen is the workaround, and it is also the
  cheapest speed-up there is.
- **Line detection is classical, not learnt** (`src/inference/line_detection.py`),
  and it is where about half the real-page error comes from.
- **Multi-page PDFs are read one page at a time and the app does not yet
  advance past the first page.** The worker takes a page position; the window
  never increments it.
- **The page is shared between threads by reference, with no lock.** This is
  the one invariant to know before changing the app's threading. The
  `DocumentPage` lives in the worker thread, and the window's draft editor holds
  *the very same* `ReviewWord` objects - not copies. The window mutates word
  decisions; the worker mutates line text and page structure (`insert_region`,
  `delete_region`, `reread_region`).

  What makes it safe is narrow, and it is worth stating exactly:

  - every worker job is requested by the window, one at a time, and the worker
    emits its result before another is accepted;
  - while a job is in flight the window locks everything that touches page
    *structure* - the box view and the re-read, add and delete actions (`busy`).
    The box view is included because dragging a box writes straight into
    `region.bbox`, which may be the region the worker is cropping;
  - the draft stays editable during a job, and that is safe only because a word
    decision mutates one `ReviewWord` and the worker never touches a word
    outside the line it was asked about.

  **A second worker, a background re-read, or any job the window did not
  initiate breaks this** - and it breaks silently, as a draft showing a
  half-updated page, rather than as a crash. Before adding concurrency, either
  copy the page at the thread boundary or put a lock around it. The same note
  is at the top of `src/app_qt/worker.py`.

Full discussion: [docs/IMPROVEMENT_PLAN.md](docs/IMPROVEMENT_PLAN.md),
[docs/REAL_WORLD_PLAN.md](docs/REAL_WORLD_PLAN.md) steps 3 and 4, and the
known limits in [docs/FINAL_APP_SPEC.md](docs/FINAL_APP_SPEC.md).

## How it works

Everything runs on your machine: one fine-tuned recognition model, no cloud
service, no account.

```
page image (photo or PDF)
  -> straighten          perspective and skew correction (src/inference/page_geometry.py)
  -> find the lines      text-line boxes in reading order (src/inference/line_detection.py),
                         each trimmed back to the writing itself
  -> read each line      TrOCR, fine-tuned (src/inference/trocr_inference.py),
                         4-beam search, one line at a time
  -> score each word     the model's own confidence per word (src/inference/word_confidence.py)
  -> two correction passes
                         misreadings, where the model was unsure (src/application/autocorrect.py)
                         writer spelling, over the whole text  (src/application/spellcheck.py)
  -> review              editable draft, highlights, accept or reject (src/application/review*.py)
  -> export              Word, PDF, searchable PDF, exact transcript and clean copy
```

The model is `microsoft/trocr-base-stage1`, fine-tuned on the IAM Handwriting
Database with writer-independent splits, then on a mixture that adds real-photo
and synthetic handwriting. `microsoft/trocr-base-handwritten` was deliberately
**not** used: it had already been fine-tuned on IAM, so an IAM score from it
would mean nothing.

Two rules shape the whole design. **Raw recognition is never overwritten:** the
first reading of a page is kept, every change is yours or one you accepted, and
the review record saves which. And **a correction is a proposal, not an edit:**
suspected misreadings and suspected spelling slips are shown in different
colours, the exact transcript keeps what was written, and the clean copy is a
separate output.

## Packaging a Windows build

The build environment is `.build-venv`, which is **CPU-only torch** - not the
CUDA wheel in `.venv`. 250 MB against 4,415 MB, and a packaged app cannot use a
GPU it was not built for.

```powershell
# once, to create that environment
py -3.13 -m venv .build-venv
.\.build-venv\Scripts\python.exe -m pip install PySide6 pillow pymupdf numpy
.\.build-venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu `
  --extra-index-url https://pypi.org/simple torch==2.11.0 transformers==4.46.3 pyinstaller

# every build
.\.build-venv\Scripts\python.exe scripts\build_release.py --check    # costs; writes nothing
.\.build-venv\Scripts\python.exe scripts\build_release.py            # the app folder
.\.build-venv\Scripts\python.exe scripts\build_release.py --assets --out dist\assets
```

`--check` first: it reports whether PyInstaller is there, whether torch is the
CPU wheel, and the size of everything that will be copied, without downloading
or writing anything. The build refuses to overwrite an existing `--out`.

### Two distribution shapes

The whole thing is about 2.5 GB, which is over GitHub Releases' 2 GB per-file
limit, so the default splits it:

| | App folder | Model | First run |
| --- | --- | --- | --- |
| **Split** (default) | **726 MB**, 4,290 files | two zips, **1,515 MB** together | downloads them once |
| **Single folder** (`--with-model`) | **~2.5 GB** | inside the folder | nothing to download |

Measured, not estimated: a build takes about 4 minutes, and the archives are
1,428 MB for the model (from 1,544 MB on disk) and 87 MB for the language model
(from 205 MB). The app folder was 712 MB until `torch.distributed` and
`torch.testing` had to be put back into the bundle - see below - which is 14 MB
for two modules `import torch` loads whether the app wants them or not.

**Split.** `--assets` writes two zips and records their real sizes and SHA-256
into `packaging/assets.json`. Upload both to a host that serves plain files over
HTTPS - a Hugging Face model repository is the obvious one - then set `base_url`
in that file to the download prefix (for Hugging Face,
`https://huggingface.co/<user>/<repo>/resolve/main`) and **rebuild the app**, so
the bundled manifest carries it. This is done: `base_url` is
`https://huggingface.co/akdswordguy/intelligent-ocr-v5/resolve/main`, and
`scripts/publish_assets.py` is what uploaded them.

On first run the app fetches them into `%LOCALAPPDATA%\IntelligentOCR`, before
torch is even imported, and shows megabytes on the progress screen - "Getting
the model, the first time only". It verifies the SHA-256 and installs nothing
unless it matches: a cut-off download is the likeliest failure on a 1.5 GB
transfer, and a half-installed model would be loaded and then fail somewhere
deep in the recogniser. If the download fails, the message names the asset, the
URL and the exact folder to unpack it into by hand - and the app then finds it
there on the next launch. An empty `base_url` means the app will not download
at all and says so.

**Single folder** (`--with-model`) copies both beside the executable, where
`src/config.py` looks for them when frozen. Nothing is ever downloaded. Host it
anywhere that takes a 2.5 GB file.

Both shapes use one code path: the app looks in the cache first, then beside the
executable. That second place is also how a development checkout works, so the
app you test from source and the app you ship resolve their model the same way.

The model and the LM are never put *inside* the bundle in either shape:
PyInstaller would unpack 1.7 GB into a temporary folder on every launch.

### Checking a build

```powershell
dist\app\KiraOCR\KiraOCR.exe --selftest --report check.json `
  --image <a line crop> --expect "<what it says>"
```

A packaged windowed app has no console, so a broken build says nothing: it opens
a window, or it does not. `--selftest` runs the whole stack with no window and
no display - find the model, import torch, load the checkpoint, read a line,
check Qt and the camera - writes a JSON report and puts the verdict in its exit
code. Add `--fetch` and a missing model is downloaded instead of reported, which
puts the first-run experience itself under test.

Run it before publishing. The bundle has a different Python, different DLLs and
a different working directory, and any of those could change a reading without
changing anything visible. On this machine the packaged app reads IAM validation
line `a01-007-00` as *"Since 1958, 13 Labour life Peers and"* - identical to the
development checkout - and the measured first-line latency is **about 30 seconds
from launch** (17.5 s to import torch, 7.8 s to load the checkpoint, 7.1 s to
read), then about 7 s a line.

It earned itself twice on its first use: the first build died with
`ModuleNotFoundError: torch.distributed` from a wrong exclude, and the second
died because the self-test imported `jiwer` through `src.metrics`, which the
bundle rightly excludes. Neither would have shown as anything but a window that
did not open.

**The build gates itself on a whole page.** `scripts/build_release.py` finishes
by running the built executable over
[data/user_samples/image1.png](data/user_samples/image1.png) - 13 handwritten
lines - through the real window and the real worker thread, and fails the build
on a crash, a hang, a bad check or an empty draft. `--no-gate` turns it off,
`--gate-only` runs it against a build that already exists, `--gate-page` picks
another page.

```powershell
.\.build-venv\Scripts\python.exe scripts\build_release.py --out dist\app   # builds, then gates
.\.build-venv\Scripts\python.exe scripts\build_release.py --gate-only --out dist\app
```

Two things that gate learned the hard way, both of which made it *hang* rather
than fail, which looks exactly like the crash it is hunting:

* **A modal dialog offscreen waits for ever.** The flow pressed Read before the
  window's own queued slot had put the detected boxes on screen, so the app
  said "Add at least one box first" to nobody. Every `QMessageBox` in the flow
  is now recorded instead of shown, and counts as a failure.
* **A queued slot has not run when the signal that triggers it returns.** The
  flow read the editor the moment the worker announced the page, got an empty
  string, and exported an empty document - twice, with a green verdict. It now
  waits for the state it needs and fails if the draft stays empty.

**When a page does die, the log says where.** The window logs each stage and
each line as it is read, and the pid plus a dump trick:
create `%LOCALAPPDATA%\IntelligentOCR\logs\dump-now` and a stuck process
writes every thread's traceback into its crash log and keeps running. That is
how the "OpenMP deadlock" above turned out to be a dialog. It works only while
the stuck thread holds no GIL; `faulthandler.register` is Unix-only, hence the
file.

### Why torch and not ONNX Runtime

This revises [docs/FINAL_APP_SPEC.md](docs/FINAL_APP_SPEC.md), which chose ONNX
before it was measured. Once measured: ONNX fp32 is the same size as the
checkpoint and **0.74x** the CPU speed, and int8 is 6.93% CER against 1.00%.
`optimum`'s ONNX path needs torch for its tensors anyway, so a genuinely
torch-free app would mean hand-writing numpy preprocessing and a 4-beam decoder
over raw ORT sessions - new code exactly where being wrong is expensive, for a
saving the 1.5 GB of weights dominates regardless.

## Reproducing the work

```powershell
# the released checkpoint (v5); run_config.json in the output records the exact flags and git commit
.\.venv\Scripts\python.exe scripts\train.py --mix "iam=0.55,gnhk=0.20,school=0.10,synthetic=0.15" `
  --epoch-lines 17000 --epochs 8 --learning-rate 5e-6 --photo-aug-prob 0.2 --val-cer-limit 0.034 `
  --init-checkpoint outputs\checkpoints\stage1_v3_20261121\best_model --num-workers 2 `
  --val-extra-csv data\derived\school_notebooks_en\lines\val.csv --val-extra-subset 200 `
  --output-dir outputs\checkpoints\stage1_v5_<date>

# the validation comparison that chose it
.\.venv\Scripts\python.exe scripts\evaluate_release.py --checkpoint v5=outputs\checkpoints\stage1_v5_20261210\best_model `
  --gt-crops-dir data\derived\user_pages_gt_crops --output-dir outputs\evaluation\release_<date>

# the test splits: one run, only when they are genuinely final (adds --final-test-run to the above)
```

Tests and a data-integrity audit:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
.\.venv\Scripts\python.exe scripts\audit_dataset.py
```

## Validate the loader

From the project root, run:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
.\.venv\Scripts\python.exe scripts\audit_dataset.py
```

The audit re-checks all data paths and split integrity.

## Licensing and data provenance

**The code** in this repository is MIT-licensed; see [`LICENSE`](LICENSE).
That covers `src/`, `scripts/`, `tests/` and the documents under `docs/`.

**The trained model is not.** Every released checkpoint is fine-tuned on the
IAM Handwriting Database, which is distributed for **non-commercial research
use only**. A model's weights carry that restriction with them, so
`outputs/checkpoints/stage1_v5_20261210/best_model` and every earlier
checkpoint may be used for research and personal use and **may not be used
commercially or redistributed as a product**. No checkpoint is committed to
this repository, and none should be published without re-reading the IAM
terms.

**No dataset is redistributed here.** Everything under `data/` and `outputs/`
is git-ignored. To reproduce the work you obtain each source yourself, under
its own terms:

| Source | Used for | Licence / terms |
| --- | --- | --- |
| IAM Handwriting Database (Marti & Bunke, 2002; FKI, University of Bern) | training, and the IAM validation/test benchmarks | Free for **non-commercial research** on registration. Not redistributable. |
| GNHK (GoodNotes Handwriting; Lee, Chung & Lee, ICDAR 2021) | training only, never a benchmark | **CC BY 4.0** — see the attribution below. |
| school_notebooks_EN (`ai-forever`) | training, and the held-out school benchmark | MIT |
| WikiText-103 | the word trigram LM used for rescoring | CC BY-SA 3.0 |
| 12 handwriting font families (`data/external/fonts`) | synthetic training lines | SIL Open Font License 1.1 |
| The author's own notebook pages (`data/user_samples`) | the real-page development set | Not distributed; author's own material. |

### GNHK attribution (required by CC BY 4.0)

> GNHK: GoodNotes Handwriting Dataset — Alex W. C. Lee, Jonathan Chung and
> Marco Lee, *GNHK: A Dataset for English Handwriting in the Wild*, ICDAR 2021.
> Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

GNHK was obtained from a third-party mirror after the original distribution
moved; `scripts/prepare_gnhk.py` records the exact source and archive size it
was prepared from. It is used for training only and is never reported as a
benchmark.

### If you fork or publish this

Three things to keep in mind. The code is yours to use under MIT. A checkpoint
you train from IAM is not, and stays non-commercial. And none of the datasets
above may be committed — `.gitignore` is what keeps that true, so check it
before adding a path under `data/` or `outputs/`.
