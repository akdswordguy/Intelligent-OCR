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
  - **Preferred for the UI phase: the `doubtful` rule** — thresholds
    0.25 / 0.25 plus a 0.31 cut on words already marked doubtful. It catches
    **50.4% of errors at 3.7% of correct words flagged**: 5.6 points more
    errors than the shipped rule for 0.4 points more yellow, so it is strictly
    the better trade at essentially the same flag budget, and still inside the
    ≤3–4% target. It is not shipped only because it needs a third threshold
    that `low_confidence_flags` does not take — it applies a second, lower cut
    to words the model itself flagged as doubtful, which the current two-value
    rule cannot express. **Adopt it when the review UI is built:** add the
    third threshold to `low_confidence_flags` and `src/config.py`, then
    re-check both numbers on the same words.csv (free — no decoding).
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
this needs a deliberate pass. If staying in Tkinter, simplify ruthlessly;
a web UI (see PRODUCT_PLAN.md) would be the better long-term home.

## Explicitly out of scope for v1.0
TrOCR-large, new datasets, crossed-out-word handling, margin notes, the
on-device web app, multi-language. These are a second project.

## Acceptance check
A person who has never seen the project should be able to: open the app,
photograph or upload a handwritten page, press one button, read the draft,
fix what's wrong, and save a PDF — without being told what a decoder,
checkpoint or line box is.
