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
- A **third colour** marks a suspected confused word (their/there, has/have).
  See "Grammar correction" below for the pass, its measured numbers and why
  it is off by default.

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

## Grammar correction

Three passes now read the draft, and they do not overlap:

| Pass | Asks | Acts on |
|---|---|---|
| B2 auto-correct | did the model misread? | words the recogniser is unsure of |
| writer spelling | did the writer misspell? | words no lexicon holds |
| **grammar (new)** | **is this the wrong word?** | **a fixed list of confusable words** |

The grammar pass exists because the other two **structurally cannot** see a
their/there error. B2 only looks at low-confidence words; the spelling pass
only acts on words the LM has never seen, and every member of every confusion
set is among the commonest words in English. A correctly spelled word in the
wrong place passes both.

### Route A: confusion sets (built 2026-12-11)

`src/application/grammar.py`. 36 groups, 84 words: homophones
(their/there/they're, your/you're, its/it's, to/too, then/than, lose/loose,
affect/effect, ...), agreement (is/are, has/have, does/do), irregular
participles (know/knew/known, write/wrote/written, ...) and a/an. A member of
the group is proposed only when it beats what the writer wrote by
`GRAMMAR_MIN_GAIN` nats under the same WikiText LM the other passes use.

**Candidates come from the fixed list, never from the lexicon.** That is the
safety argument: an edit-distance search over real words would propose `form`
for `from` everywhere. The pass can be wrong about *which* member belongs, but
never about what it is choosing between. No proper nouns and no content words
are in any group, so it cannot rewrite a name or a technical term.

### Measured before enabling (`scripts/evaluate_grammar.py`)

Two samples, because one of them is not enough.

**`benchmarks/grammar_confusion_v1.csv`** - 50 hand-written lines, 36 with a
deliberate error, 14 already correct:

| min_gain | proposals | fixed | correct text changed | misleading | precision | recall |
|---|---|---|---|---|---|---|
| 4.0 | 25 | 24 | **0** | 1 | 96.0% | 66.7% |
| 6.0 | 20 | 19 | **0** | 1 | 95.0% | 52.8% |
| **8.0** | **15** | **15** | **0** | **0** | **100.0%** | **41.7%** |
| 10.0 | 8 | 8 | 0 | 0 | 100.0% | 22.2% |

**Control: 2,078 IAM validation transcripts, 16,095 words of ordinary correct
English**, where every proposal is a candidate false alarm:

| min_gain | proposals | per 1,000 words |
|---|---|---|
| 4.0 | 11 | 0.68 |
| 6.0 | 1 | 0.06 |
| **8.0** | **0** | **0.00** |

**Third control: real OCR output.** The two above are both *transcripts* -
text as written. They cannot show a misread word landing inside a confusion
group, which is a worse failure than either error alone, because the pass then
argues confidently about a word that was never on the page. Measured on v5's
recognised text for school_notebooks val, 451 lines / 3,601 words:

| min_gain | proposals | per 1,000 words | on a misread word |
|---|---|---|---|
| 4.0 | 3 | 0.83 | 0 |
| 6.0 | 0 | 0.00 | 0 |
| **8.0** | **0** | **0.00** | **0** |

**`GRAMMAR_MIN_GAIN = 8.0`, and the pass is on.** It is the lowest threshold
with no damage on any of the three samples: zero proposals on 16,095 words of
correct transcripts, zero on 3,601 words of real OCR output, 15 of 36 errors
fixed on the hand-built set with nothing broken.

### Why 8.0 and not 4.0: the controls decided it

**The hand-built set recommended 4.0, and it would have been wrong.** On those
50 lines, 4.0 shows zero correct words changed and 66.7% recall against 8.0's
41.7% - read alone, that set says to take 4.0 and the extra recall. It says
that because it holds only 14 correct lines, about 120 words, which is far too
little to see a false-alarm rate at all.

Each corpus control then found damage the set could not:

- **16,095 words of correct English**: at 4.0 the pass fires 11 times.
  Hand-checking all eleven found **9 false alarms and 2 real errors in the
  source** (`these three men has a date with destiny`). Nine spurious
  highlights per 16,000 words is about one per page - on a third colour
  competing for the reader's attention.
- **3,601 words of real OCR output**: at 4.0 the rate is **1.94 per 1,000
  words against the transcript control's 0.68**, nearly three times higher,
  and without the OCR-doubt gate **3 of 7 proposals sat on a misread word**.
  One was `creative` read as `a active`, after which the pass reasoned about
  an `a` the writer never wrote.

The general lesson, which is not specific to grammar: **a hand-built set with
a handful of controls can measure what a pass fixes, but it cannot measure how
often it fires when it should stay quiet.** That needs a corpus, and for
anything that runs on recognised text it needs a corpus of recognised text,
not of transcripts.

### The OCR-doubt gate

`GRAMMAR_SKIP_DOUBTFUL = True`. A word the recogniser is unsure of is never
judged, because the pass's question - "did the writer choose the wrong word?"
- is unanswerable when we do not know what the writer wrote.

It is **defence in depth and changes nothing at the shipped threshold**: at
8.0 there are no proposals on recognised text with the gate or without it. Its
value is at lower thresholds, where it removes every proposal that sat on a
misread word (at 4.0: 7 proposals down to 3, misreads 3 down to 0). It is
there in case the threshold is lowered or a retrain moves the confidence
calibration.

### Honest limits of these numbers

- **Recall of 41.7% is optimistic.** The error set was written by the same
  hand that chose the threshold, and every error in it is reachable by the
  confusion sets by construction (a unit test enforces that). Real writing
  contains grammar errors this pass can never see.
- **The threshold was tuned on the set it is reported on.** Only the IAM
  control is independent, and it measures false alarms, not fixes.
- **A page is ~300 words**, so at 8.0 the expected number of grammar
  highlights on a clean page is near zero, and on a page with real confusions
  it is a handful. That is the intended behaviour: sparse, like the other two.

### How it appears

A **third highlight colour** (blue, against yellow for OCR doubt and purple
for spelling), one more tracked change. Precedence when more than one applies:
OCR uncertainty, then spelling, then grammar - if we are unsure what the word
*says*, which word belongs comes last. Accept or reject per word from the
click menu, F8 steps through it with the others.

**The exact transcript is never altered.** Like the spelling pass, an accepted
grammar change appears only in the clean copy, and the export writes both.
Nothing is ever applied silently.

### Default: on since 2026-12-11

`GRAMMAR_ENABLED = True`, enabled on the strength of the three measurements
above rather than by the code landing.

### Route B (future work): a neural grammar model in ONNX

A small sequence-to-sequence grammar corrector - T5-small or similar, trained
on a GEC corpus such as C4_200M or JFLEG - exported to ONNX and run beside the
recogniser.

**What it would buy.** Everything Route A cannot reach: agreement at a
distance ("the list of items *are*"), tense consistency across a sentence,
missing or wrong articles, preposition choice, word order, run-on sentences.
Route A is limited to a substitution from a fixed list; Route B rewrites.

**What it would cost.**

- **A few hundred MB.** T5-small is ~240 MB at fp32, ~60 MB at int8 - on top
  of the recogniser's 1.5 GB. The int8 result for TrOCR in this project
  (6.93% CER against 1.00%) is a warning that quantisation has to be measured,
  not assumed.
- **CPU time.** Another encoder-decoder with its own beam search, on a machine
  already taking 7-10 s per line. Likely the larger practical obstacle.
- **It can change meaning.** This is the real risk and the reason it is not
  Route A. A GEC model rewrites a whole sentence and will happily "fix"
  technical writing, unusual but correct phrasing, or a student's own voice
  into something blander and sometimes different in substance. Route A cannot
  do this: it swaps one word for another from a list of two or three, and the
  reader sees exactly what changed.
- **Word-level tracked changes get harder.** The app's whole review model is
  per word. A sentence rewrite does not map onto that without a diff step, and
  a diff of a rewritten sentence is often unreadable as a set of word changes.

**If it is ever built**, it should be a second opinion shown per sentence and
off by default, measured the same way Route A was: proposals judged by hand
against a control of correct text, never by CER or WER.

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

## Runtime: ONNX Runtime, fp32 (measured 2026-12-11)

The packaged app runs the model on **ONNX Runtime, not PyTorch**, so the
bundle carries ~15 MB of runtime instead of ~800 MB (CPU torch) or ~2.5 GB
(CUDA torch). Training stays in `.venv` with PyTorch; `.build-venv` is the
packaging environment and deliberately has no torch in it. The export is also
what a mobile phase would need, so the work is not thrown away.

Measured with `scripts/benchmark_onnx.py` on 50 IAM validation lines,
`beam4_suppress`, `autocontrast_grayscale`, all three on **CPU**
(`outputs/evaluation/onnx_benchmark_20261211/summary.json`):

| Engine | CER | WER | s/line | Weights | Identical to PyTorch |
|---|---|---|---|---|---|
| PyTorch (CPU) | 1.00% | 3.33% | 7.62 | 1,468 MB | - |
| **ONNX fp32** | **1.00%** | **3.33%** | 10.25 | 1,475 MB | **50 / 50 lines** |
| ONNX int8 (dynamic, AVX2) | 6.93% | 13.89% | 11.79 | 379 MB | 22 / 50 lines |

**fp32 ships.** It reproduces the checkpoint exactly - identical output on all
50 lines, not merely similar error rates - so nothing about the release numbers
has to be re-measured for the packaged app.

**int8 is rejected.** Dynamic int8 quantisation costs **5.9 CER points**, a
seven-fold increase, and changes the reading of 28 of 50 lines. The 383 MB
download is not worth a model that reads visibly worse. (A first int8 run was
invalid: the quantiser writes `*_quantized.onnx` and ONNX Runtime silently
failed to load those names. The figures above are from the renamed files,
which load cleanly.) If the download size has to come down later, the thing to
try is quantising the **encoder only** and leaving the decoder at fp32, which
was not tested.

### Two expectations that did not hold

1. **fp32 ONNX is not smaller than the checkpoint.** 1,475 MB against
   1,472 MB - fp32 is fp32. The saving is entirely in the runtime libraries,
   not the weights. The first-run download is therefore ~1.5 GB, not the few
   hundred MB that "ONNX instead of torch" suggests.
2. **ONNX is slower here, not faster.** fp32 runs at **0.74x** PyTorch's CPU
   speed and int8 at 0.65x, against an expected 2-3x speed-up. The likely cause
   is that 4-beam search runs in Optimum's Python generation loop, so per-step
   overhead dominates. ONNX is still the right choice - the runtime size saving
   is real and large - but it is a size decision, not a speed one.

### The open problem: CPU speed

**7.6 s/line on PyTorch and 10.2 s/line on ONNX means a 25-line page takes
3-4 minutes.** That is the main product risk left in v1.0, and it is not
addressed by anything above. Options, none measured yet:

- fewer beams (greedy or 2) - the cheapest large win, at a cost in accuracy
  that would have to be measured on validation like any other decoder change;
- batching the lines of a page instead of decoding one at a time;
- an optional CUDA path for machines that have a GPU, with CPU as the default;
- `onnxruntime` graph optimisation and thread tuning, which was left at
  defaults here.

Decide this before the packaging step, because it changes what the progress
indicator in section 3 has to cover.

### A caveat on the benchmark itself

The 50 lines are the **first** 50 rows of `data/processed/validation.csv`, not
a random sample, and they are easy: 1.00% CER against 3.22% on full
validation. The absolute rates are therefore not representative. The
*comparison* is valid, because all three engines read exactly the same lines -
and the fp32 result (identical on every line) does not depend on difficulty.
Before release, re-run the chosen configuration on full validation.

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
