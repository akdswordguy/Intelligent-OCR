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
   maths and printed text.
   **Licence checked 2026-11-21: CC BY 4.0** — the repo's `LICENSE` is the full
   Attribution 4.0 International legal code and the README says it is "free to
   download under a CC-BY-4.0 License". No non-commercial, no-derivatives or
   share-alike clause; attribution is the only condition, and nothing excludes
   training a model. That is more permissive than IAM-OnDB, CVL or IMGUR5K,
   which are all non-commercial.
   **But the data is not obtainable right now.** The repo holds only `LICENSE`,
   `README.md` and `gnhk_paper.pdf`; its one pointer, `goodnotes.com/gnhk/`, is
   now a generic Goodnotes product page with no dataset, download link, terms or
   file sizes. The 687-image / 9,363-line figures above are from the paper and
   are unverified against any downloadable copy. **Next step: email the paper
   authors (Alex W. C. Lee, Jonathan Chung) for the download location.** Until
   then GNHK cannot be used, and school_notebooks_EN stands in as the real-world
   benchmark.
3. **school_notebooks_EN** (`ai-forever`, **MIT**, 365 MB): 90 phone photos of
   English school notebooks, 2,484 lines, 12 writers. Downloaded 2026-11-21 to
   `data/external/school_notebooks_en/`. Annotations are COCO but **word-level**:
   each annotation holds one word in `attributes.translation` plus a `group_id`,
   and that `group_id` is the line index. The separate `text_line` polygons carry
   no text and no `group_id`, so they cannot be joined by id, and joining them
   geometrically loses about half the words. Grouping words by `group_id`
   reproduces the published line count exactly on all three splits.
   **Its published split is not writer-independent:** 9 of its 10 test pages come
   from writers that also appear in its train split (only writer 14 is unseen).
   `scripts/prepare_school_notebooks.py` therefore re-splits all 90 pages by
   writer, and records the leakage either way in `split_manifest.json`.
   Small for training (1,528 train lines against IAM's 9,350), but as a benchmark
   it is 20 real pages against the 3 we had.

   **Frozen split (2026-11-21, seed 49)** — chosen by searching 200 seeds for a
   writer-independent split with at least 2 writers in validation and a test set
   of 20–25% of pages; 51 seeds qualified and seed 49 was the balanced one, the
   only shape with 3 writers in both validation and test:

   | Split | Pages | Lines | Writers |
   |---|---|---|---|
   | train | 54 | 1,528 | 01, 03, 04, 05, 08, 09 |
   | val | 16 | 451 | 10, 11, 14 |
   | test | 20 | 505 | 02, 06, 07 |

   **This split is frozen. Validation drives every decision; test is for
   reporting only**, on the same terms as the sealed IAM test split. With only
   12 writers, a writer in test is a writer absent from training, so test
   diversity was preferred over the ~200 extra training lines other seeds gave.
4. **New metric: page-level end-to-end CER/WER.** Detect lines → OCR →
   join → compare with the page transcript. Align lines by best match so
   that a missed line counts as deletions. Report detection-only,
   recognition-only (on ground-truth line crops) and end-to-end separately,
   so you know which stage to fix.
   Built: `scripts/evaluate_realworld.py`. `--gt-crops-dir` (added 2026-11-21)
   scores recognition on ground-truth line crops, so detection errors cannot
   touch that number; compare it with `recog` to see how much detection costs.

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

   **Done 2026-11-22: random crop margins, for the v4 run.** IAM crops are cut
   at the writing's bounding box ±10 px, so every line the model has ever seen
   was tightly boxed, and a loosely boxed line is read as something else
   entirely (below). `src/data/augmentation.py` now has a `margin` transform:
   extra paper above and below (0–60% of the crop height per side) and at the
   sides (0–30%), filled with the crop's own paper colour, applied after the
   transforms that model the writing itself. It fires at `--augment-prob` like
   the others, and `--margin-prob` sets or ablates it on its own.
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

**How tightly a line is boxed is itself a real-world problem** (measured
2026-11-22). On the five pages with transcripts that align line-for-line with
detection (`apple`, `complex`, `akd`, `name`, `bio2`: 19 lines,
`stage1_v3_20261121/best_model`, `beam4_suppress`), growing every detector box
by 30% of its height above and below — a loosely drawn box — raised CER from
0.402 to 0.587 (0.648 at 60%). `An apple a day keeps doctor away.` came back as
`for smokers, day, keeps today. ...`. Trimming those boxes back to the writing
plus a standard margin recovers most of it: CER 0.433 at 30% and 0.497 at 60%
(stage1_v2: 0.580 → 0.473 and 0.668 → 0.517). The app does this to every box
the user draws (`trim_box_to_ink`, boxes from the detector are already cut to
the ink), and the v4 training run adds the matching margin augmentation (§4.2),
so both sides of the problem are covered. Overlays:
`outputs/debug/box_trim_20261122/`.

Trimming picks the band of ink the box is **centred** on, so a box that is
drawn more over its neighbour than over the line meant still follows the
neighbour; on a dense page (bio2) that limits the gain.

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
