# Prompt to paste into Claude Code

Open PowerShell in the project folder, run `claude`, then paste:

---

Read CLAUDE.md and docs/IMPROVEMENT_PLAN.md fully, then skim src/, scripts/
and tests/ to confirm they match. My goal is CER < 10% and WER < 10% on the
full validation split for my TrOCR-base-stage1 IAM model, following the
phased plan.

Work phase by phase:
1. Phase 0 now: commit the existing code to git (no data, checkpoints or
   outputs), fix the README status, and remove the duplicate section in docs/MVP.md.
2. Phase 1: extend scripts/evaluate_ocr_checkpoints.py with the new decoder
   options from the plan, and add a small script that decodes 20 empty
   predictions with special tokens visible. Run the unit tests and a
   `--limit 32` smoke test yourself. Then give me the exact full-validation
   command(s) and the expected runtime. I will run them, or tell you to.
3. When I share the results (or you read summary.json), update the plan's
   results table and move to Phase 2: fix labels/start-token, add warmup +
   schedule, label smoothing, augmentation, shared preprocessing, gradient
   checkpointing and subset validation in train.py. Prove it with the overfit
   test and a 32-sample smoke run before asking me to launch real training.
4. Continue to Phase 3 (n-best + LM rescoring, lexicon correction, ensemble)
   only after Phase 2's gate is met or we agree to move on.

For each step: make a short plan first, keep changes small and tested,
commit after each working step, and stop to ask me before any long GPU job,
any download, and any deletion. At the end of each phase, give me a cleanup
list (with sizes) per the housekeeping rules in CLAUDE.md. Tell me plainly
when a target looks unreachable with the current approach, and what the
next option would cost.

---

## Tips
- Start each new session with: "Read CLAUDE.md and docs/IMPROVEMENT_PLAN.md,
  then continue from the current phase."
- Use plan mode (Shift+Tab) for bigger changes such as the train.py rewrite.
- For long runs, start them yourself in a separate terminal and paste the
  final summary.json back, so a closed Claude Code session never kills training.


---

# Prompt 2: line detection v2 + intelligent review

Paste when you want to work on the product track:

---

Read CLAUDE.md and docs/INTELLIGENT_REVIEW_SPEC.md. First commit the
uncommitted app-decoder changes (run the full test suite, review the diff).
Then build the spec in its build order, one step at a time:

1. Track A, line detection v2: Sauvola binarization, horizontal-only
   smearing, splitting tall bands at projection valleys instead of dropping
   them, ink-coverage confidence, and padding very short crops. Add
   `--split validation` to scripts/evaluate_line_detection.py and report
   recall/precision on validation pages before and after. I'll put my sample
   letter in data/user_samples/. Show me the boxes on it (save a debug PNG).
2. B1: per-word confidence from beam scores plus top-5 alternatives in
   TrOCRInference, with unit tests.
3. B3: the Word-style review editor in the Tkinter app: highlights,
   click-for-suggestions menu, linked line crop, next/previous issue, accept
   or reject all.
4. B2: the auto-correct engine behind a toggle, plus an evaluator mode
   comparing raw vs corrected CER/WER (and harmful edits) on validation.
   Tell me before downloading any dictionary or language model, and how big it is.

Keep raw OCR immutable, keep every change visible and reversible, and stop
to show me (a screenshot or debug image, plus numbers) after each step
before moving on.

---

---

# Prompt 3: product track (zero-budget, on-device web app)

Use this after the current work (B3 editor, Phase 2 training) is done:

---

Read CLAUDE.md and docs/PRODUCT_PLAN.md. We're turning this into a free,
open-source, on-device web app (no server). Start with Stage 1:
1. Export best_model (and the Phase 2 model when it exists) to ONNX. Make
   fp32, fp16 and int8 versions, check that their outputs match PyTorch on 50
   validation lines, and report size, CPU speed per line and CER/WER for each.
2. Fine-tune microsoft/trocr-small-stage1 on IAM with the same Phase 2 recipe
   (tell me the download size first). Then propose a distillation step from
   the base model. Compare small vs base on size, speed and CER/WER.
3. Build a minimal browser proof of concept in web/: load one line image,
   run our ONNX model with transformers.js or onnxruntime-web (WebGPU, WASM
   fallback), and show the text. Check that it matches Python on the same 20
   lines. Serve it locally first; we'll publish to GitHub Pages later.
Keep the Python code as the reference. Ask before downloads and long GPU jobs.

---

---

# Prompt 4: real-world readiness

---

Read CLAUDE.md and docs/REAL_WORLD_PLAN.md. The system works on IAM but
not yet on real phone photos: line detection v3 failed the untouched
held-out test (see the plan, section 1). Work in this order and stop to
report after each step:

1. **R0 benchmark.** Add a page-level end-to-end evaluator (detect → OCR →
   compare with page transcripts, aligning lines so missed lines count as
   deletions). Report detection-only, recognition on ground-truth crops,
   and end-to-end. Run it on data/user_samples/ground_truth/ (I have
   verified the transcripts) with the current app pipeline. For
   ground-truth crops on my pages, draft the line boxes and show them to
   me to confirm.
2. **GNHK.** Check the licence in the GoodNotes/GNHK-dataset repo and tell
   me the terms and download size before downloading. Then write a loader
   that builds line crops from word quadrilaterals grouped by line index,
   with writer-safe train/test splits, and evaluate the current model on
   GNHK test lines.
3. **Training data.** Implement photo-realistic augmentation (ruled and
   margin lines, coloured ink, watermark, shadow, perspective, blur, JPEG,
   low resolution, show-through) in the training dataset, with a preview
   script that saves a grid of augmented samples for me to check. Then
   prepare a training run mixing IAM + GNHK train (≥40% IAM per batch),
   peak LR 1e-5, from stage1_v2 best_model. Give me the overnight command.
4. **Trained line detector (R1).** Build the synthetic page generator and
   a small segmentation model as described in the plan. Evaluate it against
   v3 (and Kraken via WSL if I agree) on IAM validation pages, GNHK test and
   my held-out pages.
Keep the test split and held-out pages evaluation-only. Ask before any
download, long GPU job or deletion.

---
