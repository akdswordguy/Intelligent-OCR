# Step 5: documentation structure (drafted 2026-12-10, ready to fill in)

The closing phase's last step. This is the **shape** of the final
documentation and where every number in it comes from; it is not the
documentation itself. Nothing here can be filled in before step 3 (the
release comparison) and, for the test row, step 4 (the sealed test run).

## 1. Who reads what

| Reader | Wants | Gets |
|---|---|---|
| Someone who wants to read their handwriting | Install it, open a page, get a draft, save a PDF | `README.md` sections 1-4 only |
| The instructor / examiner | What was built, what it scores, on which split, and whether the method is sound | `README.md` sections 5-7, then `docs/IMPROVEMENT_PLAN.md` and `docs/REAL_WORLD_PLAN.md` |
| Whoever picks this up later (including Claude Code) | Where the code is, how to train and evaluate, what the rules are | `CLAUDE.md`, `docs/` |

The present README serves none of them: it is a dated research log, and the
user-facing part (install, run, export) does not exist in it at all.

## 2. The README, section by section

Target: **about 120 lines**, no dated bullets. Every section below says what
fills it and the file the numbers must be read from (hard rule 7: never from
memory).

1. **What it is** - three sentences. A desktop app that turns a photo of
   English handwriting into editable text, running entirely on the user's
   machine, with no cloud service. One screenshot of the draft view.
   *Fills from:* the app once step 5's UI pass is done (FINAL_APP_SPEC section 6).
2. **What it does and does not do** - the honest paragraph. Neat handwriting
   on a clean page reads well; a phone photo of a notebook page is a draft you
   correct, not a finished transcript; line detection is the weaker half.
   *Fills from:* `outputs/evaluation/release_<date>/comparison.json` (pages,
   end to end vs gold crops), and FINAL_APP_SPEC's out-of-scope list.
3. **Install and run** - the venv, the checkpoint, one command. Must work
   verbatim on a fresh machine.
   *Fills from:* an actual walk-through on a clean checkout; list the
   checkpoint directory the app needs and its size.
4. **Using it** - photograph or open a page, press the button, read the draft,
   what each highlight colour means (yellow = the model is unsure, purple = a
   suspected spelling slip, grey = your own edit), exact transcript vs clean
   copy, export. Keep it to what is on screen; no decoder, no checkpoint, no
   line box.
   *Fills from:* `docs/INTELLIGENT_REVIEW_SPEC.md` sections B1/B2/B2b/B3, in
   plain words. **Needs item 0 of the fill-in order below:** the purple pass
   and the auto-correct pass must be retuned against v5 before this section
   describes what they do.
5. **Results** - one table, and the split named in its caption. Columns: IAM
   validation (2,078 lines), school_notebooks val (451), the user's 7 pages
   end to end and on gold crops. One row per released checkpoint. State the
   decoder (`beam4_suppress`) and that every decision was made on validation.
   *Fills from:* `outputs/evaluation/release_<date>/comparison.json`.
   The sealed IAM test row is added **only** after step 4, in its own table,
   with the date and the reason the run was made.
6. **How it works** - one paragraph and a diagram: page -> straighten ->
   line detection -> TrOCR per line -> word confidence -> two correction
   passes -> review -> export. Name the model (`microsoft/trocr-base-stage1`,
   fine-tuned) and say plainly that `trocr-base-handwritten` was never used,
   because it was trained on IAM.
   *Fills from:* `src/` layout as listed in `CLAUDE.md`.
7. **Reproducing the work** - the train command for the released checkpoint,
   the release comparison command, the test commands, and a pointer to the
   plans for everything else.
   *Fills from:* `docs/REAL_WORLD_PLAN.md` "Step 3" block and the run's own
   `run_config.json` (which records the exact flags and the git commit).

## 3. What leaves the README

The dated status bullets ("Rescoring applied...", "B2 built and measured...",
"v5 prepared...") become `docs/HISTORY.md`: one section per phase, newest
first, each three lines and a link to the plan that holds the detail. The
README then links to it once, under Results. Nothing is deleted - the log is
the evidence the work was done in order, and it is also what shows which
decisions were made on validation only.

## 4. Document inventory

| File | After step 5 |
|---|---|
| `README.md` | Rewritten to the outline above |
| `CLAUDE.md` | Keep. Prune the known-state section to the live checkpoint and the standing rules; the superseded runs move to `docs/HISTORY.md` |
| `docs/IMPROVEMENT_PLAN.md` | Keep as the accuracy record. Add a closing section: what the released model scores and which phase produced it |
| `docs/REAL_WORLD_PLAN.md` | Keep as the real-photo record. Close it with the v5 outcome and the open problem (line detection is half the page error) |
| `docs/INTELLIGENT_REVIEW_SPEC.md` | Keep as the review/correction spec; it is already written as spec + measurement |
| `docs/FINAL_APP_SPEC.md` | Keep until the UI work lands, then mark each requirement done or dropped |
| `docs/PRODUCT_PLAN.md` | Keep, marked as the next project (web/on-device), not v1.0 |
| `docs/MVP.md`, `docs/CLAUDE_CODE_PROMPT.md` | Superseded; move to `docs/archive/` with a one-line note at the top of each |
| `docs/HISTORY.md` | **Written 2026-12-10** from the README's status log; the README keeps one link to it |
| `docs/DOCUMENTATION_PLAN.md` | This file; delete it once the rewrite is done |

## 5. Fill-in order

0. **DONE 2026-12-11 - no longer blocking.** B2: ceiling 0.20, gain 3.0,
   length 6 (CER 6.33% -> 6.31%, WER 16.59% -> 16.51%, 3 helpful and 0 harmful
   edits). Writer spelling: `SPELLCHECK_MIN_GAIN` 3.0 -> 10.0 (precision 86.5%
   -> 97.7% on the 74 hand-labelled reference proposals, 43 fixes kept of 64).
   The staleness note in `src/config.py` is gone and `ShippedDefaultTests`
   pins both. Sections 4 and 6 can now describe the two passes honestly; what
   still blocks them is the UI pass, not these numbers. The original text of
   this item follows, for the record.

   ~~Blocking, before any of the below: retune B2 and the writer-spelling pass
   against v5.~~ Both were tuned against v4/v3 and were marked stale in
   `src/config.py`. They are **user-facing** - sections 4 and 6 describe them
   to the reader ("purple = a suspected spelling slip", "two correction
   passes") - so the README cannot describe them honestly until the numbers
   behind them are v5's. Both are gated on OCR confidence, which v5 calibrates
   differently, so the measured edit counts do not carry over. B1 was retuned
   for v5 on 2026-12-11 (0.40 / 0.26); these two were not.

   ```powershell
   # B2 auto-correct: cache the decode once, then sweep thresholds for free
   .\.venv\Scripts\python.exe scripts\evaluate_autocorrect.py --cache --dataset-csv data\derived\school_notebooks_en\lines\val.csv --checkpoint outputs\checkpoints\stage1_v5_20261210\best_model --output-dir outputs\evaluation\autocorrect_school_val_v5_<date>
   .\.venv\Scripts\python.exe scripts\evaluate_autocorrect.py --output-dir outputs\evaluation\autocorrect_school_val_v5_<date> --sweep

   # Writer spelling: re-propose on v5's output, then hand-check the verdicts
   .\.venv\Scripts\python.exe scripts\evaluate_spellcheck.py --propose --cache-dir outputs\evaluation\autocorrect_school_val_v5_<date> --output-dir outputs\evaluation\spellcheck_school_val_v5_<date>
   ```

   The spelling pass needs a hand-checked sample afterwards, as before: CER and
   WER cannot judge it, because the benchmarks keep the writers' mistakes. The
   v3 baseline to beat is 64 correct against 10 misleading over 74 proposals
   (`outputs/evaluation/spellcheck_school_val_20261210_v2/`). Update
   `src/config.py`, then delete the staleness note there.
1. *Needs step 3:* README section 5 (Results), sections 2 and 7.
2. *Needs step 4:* the test table in section 5. Not before.
3. *Needs the UI pass:* sections 1, 3, 4 and the screenshot - they describe
   the product, so they are written against the finished screens, not the
   current developer layout.
4. *Can be written now:* section 6 and `docs/HISTORY.md` - **both written on
   2026-12-10**: the history is at `docs/HISTORY.md`, and section 6's text is
   the block below, ready to paste once the README is rewritten. The archive
   moves are still to do.

## 7. README section 6, ready to paste

> ## How it works
>
> Everything runs on your machine: one fine-tuned recognition model, no cloud
> service, no account.
>
> ```
> page image (photo or PDF)
>   -> straighten          perspective and skew correction (src/inference/page_geometry.py)
>   -> find the lines      text-line boxes in reading order (src/inference/line_detection.py),
>                          each trimmed back to the writing itself
>   -> read each line      TrOCR, fine-tuned (src/inference/trocr_inference.py),
>                          4-beam search, one line at a time
>   -> score each word     the model's own confidence per word (src/inference/word_confidence.py)
>   -> two correction passes
>                          misreadings, where the model was unsure (src/application/autocorrect.py)
>                          writer spelling, over the whole text  (src/application/spellcheck.py)
>   -> review              editable draft, highlights, accept or reject (src/application/review*.py)
>   -> export              Word, PDF, searchable PDF, exact transcript and clean copy
> ```
>
> The model is `microsoft/trocr-base-stage1`, fine-tuned on the IAM Handwriting
> Database with writer-independent splits, then on a mixture that adds
> real-photo and synthetic handwriting. `microsoft/trocr-base-handwritten` was
> deliberately **not** used: it had already been fine-tuned on IAM, so an IAM
> score from it would mean nothing.
>
> Two rules shape the whole design. **Raw recognition is never overwritten:**
> the first reading of a page is kept, every change is yours or one you
> accepted, and the review record saves which. And **a correction is a
> proposal, not an edit:** suspected misreadings and suspected spelling slips
> are shown in different colours, the exact transcript keeps what was written,
> and the clean copy is a separate output.

The block is written for a reader who has never seen the project, as the
acceptance check in FINAL_APP_SPEC requires. It names source files because the
examiner reads this section too; drop the parenthesised paths if the README is
ever split into a user guide and a method section.

## 6. Rules for the writing

- Every metric names its split, sample count, checkpoint and decoder.
- No number is copied from a message or from memory; each is read from the
  `summary.json` or `comparison.json` that produced it, and the path is given.
- Say what is weak as plainly as what works: page-level error is still about
  40% CER end to end, and roughly half of it is line detection.
- The writer-spelling pass is described as what it is - 64 correct fixes and
  10 misleading ones on 451 reference lines, every one a tracked change the
  reader accepts or rejects.
