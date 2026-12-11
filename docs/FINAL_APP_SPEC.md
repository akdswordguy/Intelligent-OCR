# Final app spec (v1.0) — the last step of the project

Written 2026-12-10. This is the **closing phase**, after the accuracy work
(writer-spelling correction, v5, release model, sealed test run) is done.
Goal: turn the development tool into a product a normal person can use.

## The flow

```
Take a picture  OR  upload an image / PDF
        ↓
  model runs automatically
        ↓
  a DRAFT appears — fully editable text
        ↓
  user reads, fixes anything, accepts the few highlighted words
        ↓
  export as PDF or Word
```

## Requirements

### 1. Appify — remove the development surface
The user-facing app shows **none** of the research machinery. Remove or hide
from the UI: decoder drop-down, checkpoint paths, "Read whole image as one
line", debug overlays, detector names, confidence numbers, evaluation paths,
the "custom OCR instructions" box that does nothing. Keep them behind a
developer flag (e.g. `--dev`) or a hidden menu, not on the main screen.

### 2. Input: camera or file
- **Take a picture** — capture from a connected camera, or on mobile/web the
  device camera.
- **Upload** — JPG, PNG, multi-page PDF.
- After capture, the capture assistant still applies (straighten, resolution
  warning, retake prompt) but phrased for a normal user, not a developer.

### 3. One-click processing
No separate "detect lines" then "run OCR" steps. The user presses one button
and gets a draft. Line detection, straightening and recognition all run
behind it, with a progress indicator. Manual line-box editing stays available
but moves out of the main path (an "fix layout" option for when it goes wrong).

### 4. The draft: editable first, highlights second
- The result is a **normal editable text area**, not a read-only pane. The
  user can click anywhere and type at any time.
- **Highlight only the words the system is genuinely unsure about.** Do not
  flood the page with yellow.
  - Current thresholds flag ~9–10% of *correct* words to catch ~74% of wrong
    ones. That is tuned for recall and is too noisy for a product.
  - **Retune for precision:** target **≤3–4% of correct words flagged**, and
    report what share of real errors that still catches (expect ~45–55%).
  - **Done for v5 on 2026-12-11**, on 500 validation lines, seed 13, fitted on
    250 and reported on the held-out 250
    (`outputs/evaluation/word_confidence_val500_budget035_stage1_v5_20261211_v2`).
    Shipped: the `first_word` rule at **0.40 / 0.26** — 3.3% of correct words
    flagged, **44.8%** of errors caught, 51.6% of flags real. For comparison,
    v3 shipped a recall-tuned rule that flagged 9.2% to catch 74.3%.
  - **Adopted 2026-12-11: the `doubtful` rule is what ships.** Thresholds
    0.25 / 0.25 plus a **0.31 cut applied only to words another beam reads
    differently**. On the held-out 250 lines it catches **50.3% of errors at
    3.7% of correct words flagged**, at 51.8% precision - 5.6 points more
    errors than the `first_word` rule it replaces (44.8% at 3.3%) for 0.4
    points more yellow, inside the <= 3-4% target. `low_confidence_flags` now
    takes the third threshold (`DOUBTFUL_BEAM_THRESHOLD`), and a unit test
    asserts it agrees with `tune_word_confidence.py`'s `rule_flags` on every
    combination, so the shipped rule cannot drift from the one the numbers were
    fitted with. Re-checked on the existing words.csv with no decoding.
    *(Corrected: this section previously said 50.4%; summary.json says
    0.5034965, i.e. 50.3%.)*
  - Rationale: the draft is fully editable and the user reads it anyway, so
    missed errors are cheap (they just fix them) while false alarms are
    expensive (they erode trust in the highlighting).
- Clicking a highlighted word still offers alternative readings, edit, and
  "add to dictionary".
- Writer-spelling suggestions use a **different colour** from OCR-uncertainty,
  and are also kept sparse.

### 5. Export
- **PDF** and **Word (.docx)** from the edited draft, in one click each.
- Keep the searchable-PDF option (original page image + text layer) as a
  secondary choice, not the default.
- The review JSON stays, but as an advanced/developer export.

### 6. Visual design
Clean, modern, minimal. Large legible text for the draft, clear primary
action, no dense toolbars. The current Tkinter layout is a developer tool;
this needs a deliberate pass.

**The framework is PySide6** (decided 2026-12-11, see below). The paragraph
this replaces offered a choice between simplifying Tkinter and moving to a web
UI; neither was taken.

## Framework: PySide6 (decided 2026-12-11)

v1.0 is a desktop application built with **PySide6**, Qt's official Python
binding, packaged for Windows with PyInstaller. The model stays exactly as it
is: local PyTorch, loaded in-process, no API and no model changes.

**Why PySide6 over the alternatives.**

- **Licence.** PySide6 is **LGPL v3**, which a project under MIT can ship.
  **PyQt6 is GPL v3** (or a paid commercial licence), and shipping it would
  force this project's own code to GPL. That rules PyQt6 out, whatever its
  technical merits - the two have near-identical APIs, so nothing is lost.
- **It supplies what section 4 needs.** `QTextEdit` is a rich-text editor
  with styled ranges: the highlight spans this spec asks for are
  `QTextCharFormat` background colours over a `QTextDocument`, and they move
  correctly when the user types, which is the hard part. Tkinter's text
  widget has tags but no comparable model of a document.
- **The rest of the spec comes as stock widgets.** Camera capture
  (`QMediaCaptureSession`), context menus on a click, keyboard shortcuts for
  F8, and a PDF writer (`QPdfWriter`) are all in the box.
- **It looks like an application.** Qt widgets are natively styled and
  stylable with Qt Style Sheets, which is what section 6 is asking for and
  what Tkinter cannot give without heavy work.

**What this costs.** PySide6 is a large dependency (roughly 80-150 MB
installed on Windows against Tkinter's zero, since Tkinter ships with
Python), and it is the main reason the packaged `.exe` will be large. This is
accepted: the alternative is an app that looks like a research tool.

**LGPL compliance when packaging.** Shipping PySide6 inside a PyInstaller
one-file `.exe` is the one place the licence needs care. LGPL v3 requires that
a user be able to replace the library with their own version. The standard way
to satisfy this is to use PyInstaller's **one-folder** build (`--onedir`, not
`--onefile`), so the Qt DLLs sit beside the executable and can be swapped, and
to ship the PySide6 and Qt licence texts with it. Decide this before the first
release build, not after.

## Mobile is phase 2, and the UI framework is not what blocks it

Section 2 mentions "on mobile/web the device camera". **That is phase 2, not
v1.0.** The blocker is the model, not the interface:

- **TrOCR-base is too big for a phone.** The released checkpoint is a ~334M
  parameter encoder-decoder at fp32. A phone needs **TrOCR-small** (~62M),
  which is a different model and would have to be trained and re-benchmarked
  from scratch - a repeat of the whole accuracy phase, not a port.
- **PyTorch does not deploy to mobile here.** The runtime would be **ONNX**
  (or a vendor runtime), which means exporting encoder and decoder separately,
  reimplementing beam search outside PyTorch, and re-verifying that CER and
  WER survive the conversion and quantisation.
- **This is true whatever the UI is.** A React Native, Flutter, Qt for
  Android or web front end all hit the same wall. So choosing PySide6 for the
  desktop costs nothing against a future mobile version: the part that has to
  be redone is the model runtime, and that would have to be redone anyway.

Phase 2, if it happens, is therefore: train TrOCR-small on the v5 mixture,
export to ONNX, re-run the benchmarks, and only then pick a mobile UI.

## Explicitly out of scope for v1.0
TrOCR-large, new datasets, crossed-out-word handling, margin notes, the
on-device web app, multi-language. These are a second project.

## Known limits
What the documentation must say plainly, rather than let a single headline
number imply otherwise. Each is measured, with the file it comes from.

1. **Line segmentation is the weaker half.** On real phone photos, end-to-end
   CER is 40.60% but 20.95% on line boxes known to be correct
   (`outputs/evaluation/final_test_20261211_part2/v5/real_pages/summary.json`).
   Half the page error is finding the lines, not reading them. A photographed
   notebook page is a draft to correct, not a finished transcript.
2. **The real-handwriting benchmark is small, and its accuracy is a range, not
   a number.** school_notebooks_EN has **12 writers, split 6 train / 3 val /
   3 test**, so every reported figure averages just three people's handwriting.
   Per-writer CER over the six held-out writers runs **5.75% to 14.72%**, a
   2.6x spread - wider than the 4.4-point gap between the val and test splits,
   which is itself just an accident of which writers landed where. Quote
   **~6-11% CER and ~17-21% WER** for unseen school handwriting (val 6.39% /
   16.76%, test 10.78% / 21.33%, pooled 8.63% / 19.10% over 956 lines), and
   never one split's figure alone. A writer outside that range is entirely
   possible: three writers cannot represent handwriting.
3. **IAM is a clean-scan benchmark and flatters the model.** IAM test is 3.37%
   CER / 9.27% WER on 1,925 lines, roughly three times better than real photos
   of notebook pages. It measures the recogniser on tidy, well-lit, pre-cropped
   lines; it does not measure the product.
4. **The user's own 7 pages are a development signal, not an estimate.** They
   have been read many times during development, so their numbers are not
   held out and must be labelled that way wherever they appear.
5. **Word spacing on real pages.** v5 inserts spaces inside words
   (`aswell` -> `as well`, `CSE` -> `C B E C`), which is why its real-page WER
   is the worst of the three checkpoints while its CER is the best. Flagged,
   not fixed; see REAL_WORLD_PLAN step 3.

## Acceptance check
A person who has never seen the project should be able to: open the app,
photograph or upload a handwritten page, press one button, read the draft,
fix what's wrong, and save a PDF — without being told what a decoder,
checkpoint or line box is.
