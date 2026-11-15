# Real-world readiness plan

Written 2026-11-14. Goal: make the system work on **real phone photos of
everyday handwriting** (student notes, letters, forms), not just IAM scans.
Everything here uses free resources. Licences are noted per item.

## 1. Where we stand (measured)

| Stage | IAM validation | Real photos |
|---|---|---|
| Line detection v3 | 99.8% / 99.2% P/R (handwritten part) | **Held-out test (bio1, bio2), run once, untuned, 2026-11-14:** about 13 of 18 lines boxed cleanly on bio1 and about 9 of 13 on bio2. Boxes sit offset between the rules (this writer writes *on* the rules), continuation lines ("grains.", "gamy.") are missed or merged, and side notes ("eg. Maize") are merged into the line. Confidence still reported 0.84–0.87. **v3 does not generalise.** Overlays: `outputs/debug/heldout_v3_20261114/` |
| Recognition (stage1_v2, beam4_suppress) | CER 5.36%, WER 12.43% | **Unmeasured.** One phone-photo line: 6 of 7 words right |
| + trigram LM rescoring | WER 11.26% (part leakage) | not in app |

Not done since 2026-10-27: the stage1_v3 (LR 1e-5) retrain, neural-LM
rescoring, B2 autocorrect.

**The real-world gap has three causes:**
1. **Line detection:** hand-tuned rules fit the pages they were tuned on.
2. **Domain shift in recognition:** IAM is clean scans of 1960s British
   prose, black pen, one writer style per form. Real input is phone photos
   with ruled paper, margin lines, watermarks, coloured ink, shadows, low
   resolution, and technical vocabulary (biology, medicine) with abbreviations.
3. **No real-world benchmark:** we can't improve what we don't measure.

## 2. Step R0: build a real-world benchmark first

Everything below is judged on this, plus IAM validation.

1. **Your pages:** `data/user_samples/ground_truth/` has draft transcripts
   for `bio1`, `bio2` (held-out) and `image1`. **Verify them.** Add 10–20
   more pages from friends, with consent: different writers, pens, paper,
   lighting, subjects. Keep most of them **test-only**.
2. **GNHK** (GoodNotes): 687 phone-camera images from Europe, North America,
   Africa and Asia; 9,363 lines; word quadrilaterals with a **line index**,
   so line crops can be built. Has markers for illegible scribbles (%SC%),
   maths and printed text. **Check the licence in the GitHub repo
   (GoodNotes/GNHK-dataset) before use.** Use its test split as the main
   real-world line benchmark.
3. **New metric: page-level end-to-end CER/WER.** Detect lines → OCR →
   join → compare with the page transcript. Align lines by best match so
   that a missed line counts as deletions. Report detection-only,
   recognition-only (on ground-truth line crops) and end-to-end separately,
   so you know which stage to fix.

## 3. Step R1: trained line detector (replaces hand-tuned v3)

**Recommended: train our own small model.** Licence-clean, exportable to
ONNX for the future web app, and trainable on exactly our data.
- **Model:** a small segmentation network (e.g. torchvision
  LR-ASPP MobileNetV3 or a small U-Net) that predicts each line's
  **core strip** (the x-height band) plus the page's ruled lines as a
  second channel. Post-process: connected components of the core mask give
  line instances; grow each to its ink for the crop polygon.
- **Training data:**
  - IAM forms (train-split pages only; line boxes from XML);
  - GNHK train (line polygons from word quads grouped by line index);
  - **synthetic pages:** paste IAM/GNHK line crops onto generated
    backgrounds with ruled lines, margin lines, coloured ink, watermarks,
    show-through (mirrored faint text), shadows, perspective warp, blur,
    JPEG compression and low resolution. These are generated on the fly, so the
    labels are free.
- **Baselines to compare against** (same evaluator):
  - v3 heuristic;
  - **Kraken** `blla` (Apache-2.0, Linux/macOS only, so on Windows it needs WSL);
  - Surya line detector (weights free for research, personal use and
    startups under $5M; separate licence above that);
  - docTR detection (Apache-2.0; detects words, so lines must be grouped).
- **Gate:** at least 95% of lines found cleanly (IoU ≥ 0.5) on GNHK test
  **and** the user held-out pages, while staying ≥ 98% on IAM validation pages.

## 4. Step R2: recognition that holds up on real photos

In order of expected value per effort:

1. **Finish what's pending:** the stage1_v3 retrain (peak LR 1e-5). Then
   neural-LM rescoring (distilgpt2 / GPT-2 small) on n-best lists.
2. **Photo-realistic augmentation in training** (cheap, high value): ruled
   and margin lines drawn through the crop, coloured ink (blue, purple,
   green) via colour transforms, watermark overlay, shadow gradients,
   perspective/shear, motion and defocus blur, JPEG artefacts, downscale to
   20–30 px x-height, show-through. Apply to about 50% of IAM training lines.
3. **Add real-world lines to training:**
   - GNHK train line crops (licence permitting);
   - **IAM-OnDB** offline line images (221 writers, 13,049 lines, different
     writers from IAM; non-commercial). Caution: its text is also from the LOB
     corpus, so keep the IAM validation/test sentences out, or report the
     overlap;
   - **CVL** (310 writers, CC BY-NC 3.0; word-level, so stitch words into lines);
   - **IMGUR5K** (230k words from real photos, CC BY-NC 4.0; stitch into lines);
   - **IIIT-HW-English-Word** (758k words, 1,215 writers, phone photos
     and scans; licence not stated, so email CVIT first).
   - Mixing rule: keep at least about 40% IAM per batch, so IAM accuracy
     doesn't collapse. Watch IAM validation every epoch.
4. **Synthetic handwriting lines:**
   - **DiffusionPen** (ECCV 2024) generates styled words. Adding 55k synthetic
     samples improved IAM WER from 14.49% to 13.61% in the paper. Check the
     repo licence; it is GPU-heavy, so generate on Kaggle.
   - Cheaper: render text in free handwriting fonts (check each font's
     licence) with the augmentation above, using **domain text**:
     biology, medicine, engineering notes, so the model learns technical words.
5. **Domain vocabulary:** technical words (microsporangium, aniridia,
   trabeculo) break WER. Add subject word lists to the LM/lexicon and the
   user dictionary. Offer "subject packs" in the app.
6. **Teacher → student pseudo-labelling** (uses unlabelled real pages):
   - Run a strong open model on unlabelled real handwriting, keep only
     high-confidence lines, and fine-tune TrOCR on them.
   - **PaddleOCR-VL** (0.9B) had the best English handwriting edit distance
     (0.118) in its paper and is small enough for a free Kaggle GPU. Check its
     licence. A 2026 benchmark (WildHandBench) found compact OCR models
     invent less text than large general ones.
   - Never pseudo-label benchmark pages.
7. **Bigger model if still short:** TrOCR-large-stage1 with LoRA/DoRA
   (fits 8 GB), used as the teacher for the small web model later.
8. **Personal adaptation:** user-confirmed corrections (review editor) →
   periodic LoRA fine-tune per user, with a held-out part of their own pages
   to check it helps.

**Gate:** on verified real pages, end-to-end WER ≤ 15% before review, with
≥ 70% of wrong words highlighted. Keep IAM validation within 0.5 CER points of the best model.

## 5. Step R3: real-world page features

Seen in the samples so far:
- **Crossed-out words** (image1: struck "Pep"). Detect strike-throughs on
  word crops (a small classifier trained on synthetic strikes plus a few real
  ones). Drop them from the clean copy and show them struck through in review.
- **Bullets, arrows, circled numbers, margin marks:** detect them as
  non-text marks and output as list markers or omit, instead of
  misreading them as letters.
- **Hyphenated line breaks** ("pro- / vide", "Xeno- / gamy"): the clean copy
  joins them; the exact transcript keeps them.
- **Side notes on the same row** ("eg. Maize"): handle as separate
  regions in reading order.
- **Printed page furniture** (Date / Page No. boxes, notebook brand):
  ignore it, or OCR it separately.
- **Watermarks and show-through:** handled by augmentation and detection training.

## 6. Order of work

| Week | Work | You | Claude Code |
|---|---|---|---|
| 1 | R0 benchmark + page-level metric; stage1_v3 retrain overnight; GNHK licence check + loader | verify ground truth, collect 10+ pages | loaders, metric, eval |
| 2 | R2.2 photo augmentation + GNHK/IAM-OnDB mixing; retrain | run overnight training | training changes, smoke tests |
| 3–4 | R1 trained line detector (synthetic pages + IAM + GNHK) | run training | model, data generator, evaluator |
| 5 | Neural-LM rescoring + domain lexicon + B2 autocorrect | | |
| 6+ | Pseudo-labelling, strike-through detection, layout features | | |

Each step: report IAM validation, GNHK test and user pages (end-to-end),
and keep a results table in this file.
