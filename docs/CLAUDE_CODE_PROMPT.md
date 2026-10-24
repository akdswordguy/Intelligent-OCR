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
