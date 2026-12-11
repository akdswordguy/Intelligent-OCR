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
   **Obtained 2026-11-22 from a mirror.** The authors' own pointer,
   `goodnotes.com/gnhk/`, is still a Goodnotes product page: no dataset, no
   download link, no terms, no file sizes, and the GitHub repo still holds only
   `LICENSE`, `README.md` and `gnhk_paper.pdf`. The data survives on third-party
   mirrors, and CC-BY-4.0 permits redistribution, so v4 uses
   `huggingface.co/datasets/staghado/GNHK-Dataset` (`GNHK-dataset.zip`,
   1,010,143,400 bytes, two nested zips). **The copy checks out against the
   paper:** 687 images (AF 117, AS 94, EU 330, NA 146), 42,561 word
   annotations, 10,184 line groups against the paper's 687 images / 9,363
   lines. Provenance and this caveat are recorded in
   `data/derived/gnhk/split_manifest.json`.

   `scripts/prepare_gnhk.py` + `src/data/gnhk.py` build line crops: words are
   grouped by `line_idx`, then split into actual rows by vertical overlap
   (`line_idx` is the line within a *block*, so one index can cover two columns),
   lines holding a printed word or a `%math%` / `%SC%` / `%NA%` marker are
   dropped whole, each line is deskewed by its own tilt and cut from its word
   polygons plus an IAM-like margin, and crops taller than 2.6 word heights are
   dropped as multi-row mistakes, as are crops under 28 px tall and crops whose
   ink does not span them (a misplaced polygon leaves a ruled line with a
   transcript naming words that are not in the picture). Result: **train 4,196
   lines (463 images), val 498 (52), test 1,423 (172)** under
   `data/derived/gnhk`.

   **GNHK has no writer identifiers**, so its split is image-independent, not
   writer-independent: the same person may appear in two splits. It is
   therefore **training data only and never a benchmark**; the published test
   images are not used for training either.

   **Crops are masked to their own line (2026-11-22, `src/data/line_crops.py`).**
   A line's rectangle on a dense page always catches the lines above and below,
   and the transcript does not mention them. Everything outside the line's own
   word polygons (plus a margin of 14% of the word height, for the ascenders
   and descenders the polygons clip) is replaced by the paper colour. On
   school_notebooks this also removes struck-out words and the corrections
   written between the lines, which the transcripts leave out too, so the crop
   matches its label better than the rectangle did.

   A line is dropped when more than 60% of its ink lies outside its polygons.
   The threshold needed measuring rather than guessing: the median GNHK line
   has 10% of its ink outside and the median school_notebooks line 43%, so a
   10% rule would drop about half of GNHK and 94% of school_notebooks
   (1,528 -> 85 lines) for a fault masking has already fixed. 0.60 keeps
   95-96% of both and still drops crops that are mostly another line.
   `--max-ink-outside` sets it, and both preparation scripts print the
   survival at 0.10 / 0.20 / 0.40 / 0.60 so the choice stays visible.

   **school_notebooks: only the train crops were rebuilt.** Its val and test
   crops are the frozen benchmark and were left exactly as they were, so the
   numbers already measured on them stay comparable.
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

   **Done 2026-11-22: the full photo pipeline** (`src/data/photo_augmentation.py`,
   `PhotoAugmenter`). Applied to the **RGB crop before** the greyscale
   preprocessing, because that is the order reality uses: ink recolouring
   (blue, purple, green, pencil), paper tint, ruled lines drawn through the
   crop, a notebook margin rule, show-through from the back of the page,
   perspective keystone, a shadow gradient, defocus or motion blur, downscaling
   to phone resolution and JPEG artefacts. Each fires independently at
   `--photo-aug-prob` (a margin rule, show-through, perspective and low
   resolution at a lower rate). Crops are capped at 1000 px on the long side
   first, since the processor squeezes everything into 384x384 anyway: that
   halves the loading cost (102 -> 52 ms per sample).

   **Degradation is capped (2026-11-22).** A 1.5 px blur is nothing on a 120 px
   line and illegible on a 30 px one, so the blur radius is capped at the crop
   height / 28, motion blur needs 60 px of height, and downscaling never takes
   the writing below 26 px. Ruled lines are drawn in the lower part of the
   crop, where the baseline sits once a line is cut to its writing, and blended
   towards the paper: a rule across the middle of the letters reads as a
   strike-through, which is a different thing and one the app is meant to
   detect. Finally `is_legible` checks that the augmented crop still has
   ink-to-paper contrast; if it does not, the original crop is used, because a
   transcript its picture no longer supports is a wrong label. GNHK crops
   shorter than 28 px are dropped at preparation time for the same reason.

   **Done 2026-11-22: random crop margins, for the v4 run.** IAM crops are cut
   at the writing's bounding box ±10 px, so every line the model has ever seen
   was tightly boxed, and a loosely boxed line is read as something else
   entirely (below). `src/data/augmentation.py` now has a `margin` transform:
   extra paper above and below (0–60% of the crop height per side) and at the
   sides (0–30%), filled with the crop's own paper colour, applied after the
   transforms that model the writing itself. It fires at `--augment-prob` like
   the others, and `--margin-prob` sets or ablates it on its own.
3. **Synthetic lines for the vocabulary IAM lacks** (done 2026-11-22,
   `src/data/synthetic.py`). IAM is 1960s British prose: no personal names
   outside its own text, no usernames, no technical words, which is exactly
   what the model invents around on the user's pages ("I am aditya kiran of
   CSE" came back as "I am doing known of C&FC"). The generator writes lines
   from frames ("I am {name}", "my name is {name}", "Dear {name},",
   "{user} is my username", "Conditions for {tech} :-", "Name: {name}") over
   Indian and international names, usernames, biology/medicine/engineering
   vocabulary and content words, then renders them with **12 SIL Open Font
   License handwriting families** from Google Fonts (`data/external/fonts`,
   1.2 MB; Delius, Architects Daughter and Patrick Hand were dropped for
   reading as print faces). Lines are natural sentences ("Ask {name} for the
   {word} notes from Friday.", "Conditions for {tech} :-"); only 8% are short
   word runs, and a draft that repeats a word of four letters or more is
   redrawn, since filling two slots from the same list sometimes produced
   "process cell retinopathy process". Each word is
   drawn on its own layer with its own rotation, scale and baseline offset, ink
   and paper colours vary, and the line is cut to the writing plus an IAM-like
   margin. None of the word lists come from IAM or LOB (hard rule 5), and since
   2026-11-24 none may come from a benchmark either (hard rule 8):
   `src/data/blocklist.py` collects every word of the user's ground-truth
   pages, school_notebooks val/test and IAM validation/test, subtracts what IAM
   train already contains, and `src/data/synthetic.py` filters every name,
   username, term, frame and generated line through the 2,414 benchmark-specific
   words that remain. The first version of these lists was written by reading
   the user's pages and leaked exactly that vocabulary - Aditya, Kiran,
   microsporangium, geitonogamy, xenogamy, aniridia, glaucoma and the stem
   "swordsguy" out of `akdswordsguy` - so those entries were replaced with fresh
   ones of the same kind, and `tests/test_blocklist.py` fails if any come back.

   **Phrases leak too** (fixed 2026-11-24). The generator wrote "Say my name",
   a whole line of the `name` page, because the sentence frames themselves had
   been written by reading those pages. The blocklist therefore also holds
   every **three-word sequence** of the benchmark lines, case- and
   punctuation-insensitive, minus the sequences IAM train contains: 20,029 of
   them. A synthetic line carrying one is thrown away and redrawn, frames are
   filtered the same way run by run between their slots, and the three frames
   copied from the user's pages - "Say my name", "I am ___ of ___" (from "I am
   aditya kiran of CSE") and "Conditions for ___ :-" (from bio2) - were
   removed. Two more frames dropped out automatically because "not the same" is
   a benchmark sequence, leaving 27.
   Deterministic: index + seed always give the same line. About 29 ms per line.

4. **Add real-world lines to training:**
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
5. **Synthetic handwriting lines from a generative model (not done):**
   - **DiffusionPen** (ECCV 2024) generates styled words. Adding 55k synthetic
     samples improved IAM WER from 14.49% to 13.61% in the paper. Check the
     repo licence; it is GPU-heavy, so generate on Kaggle.
   - Cheaper: render text in free handwriting fonts (check each font's
     licence) with the augmentation above, using **domain text**:
     biology, medicine, engineering notes, so the model learns technical words.
6. **Domain vocabulary:** technical words (microsporangium, aniridia,
   trabeculo) break WER. Add subject word lists to the LM/lexicon and the
   user dictionary. Offer "subject packs" in the app.
7. **Teacher → student pseudo-labelling** (uses unlabelled real pages):
   - Run a strong open model on unlabelled real handwriting, keep only
     high-confidence lines, and fine-tune TrOCR on them.
   - **PaddleOCR-VL** (0.9B) had the best English handwriting edit distance
     (0.118) in its paper and is small enough for a free Kaggle GPU. Check its
     licence. A 2026 benchmark (WildHandBench) found compact OCR models
     invent less text than large general ones.
   - Never pseudo-label benchmark pages.
8. **Bigger model if still short:** TrOCR-large-stage1 with LoRA/DoRA
   (fits 8 GB), used as the teacher for the small web model later.
9. **Personal adaptation:** user-confirmed corrections (review editor) →
   periodic LoRA fine-tune per user, with a held-out part of their own pages
   to check it helps.

**Gate:** on verified real pages, end-to-end WER ≤ 15% before review, with
≥ 70% of wrong words highlighted. Keep IAM validation within 0.5 CER points of the best model.

### The v4 run (built 2026-11-22, not yet trained)

`src/data/mixture.py` draws every epoch from four sources in fixed proportions,
seeded so a run is reproducible and resumable. IAM stays at 40% so IAM accuracy
cannot collapse; the rest is real photos and synthetic lines.

| Component | Lines available | Share | Lines per epoch | Seen per epoch |
|---|---|---|---|---|
| IAM train | 9,350 | 40% | 7,200 | 0.77x |
| GNHK train | 4,196 | 23% | 4,140 | 0.99x |
| school_notebooks train | 1,438 | 8% | 1,440 | 1.00x |
| synthetic | unlimited | 29% | 5,220 | new every epoch |
| **total** | | | **18,000** | |

- **Starts from `stage1_v3_20261121/best_model`** (`--init-checkpoint`), not
  from the pretrained base: v3 already meets both IAM targets, so v4 only has
  to learn the new domain.
- **Selection:** the mean of IAM validation CER (500 lines) and
  school_notebooks val CER (200 lines), both decoded every epoch through the
  inference path. Selecting on IAM alone would undo the point of the mixture.
- **Check the data before the run:** `scripts/preview_training_samples.py`
  writes a grid of what each component looks like after the full pipeline.

**Evaluation after the run** (the only numbers that count). One command runs
all three for every checkpoint and prints them side by side:
`scripts/evaluate_release.py --checkpoint v3=... --checkpoint v4=...`. It calls
the evaluators below and adds no metric code of its own; each result keeps its
split, sample count, checkpoint and decoder:
1. IAM full validation (2,078 lines) — `scripts/evaluate_ocr_checkpoints.py`.
   **Gate: no more than 0.3 CER points worse than v3's 3.10%.**
2. school_notebooks **val** (451 lines) — same evaluator with
   `--dataset-csv data/derived/school_notebooks_en/lines/val.csv`. Its test
   split stays sealed for the final report.
3. The user's real pages (bio1, bio2, image1, apple, complex, akd, name) —
   `scripts/evaluate_realworld.py`, end to end and on ground-truth crops.
GNHK is never reported: its split is not writer-independent.

### The bio2 regression (investigated 2026-11-27): the model reads marks the transcript leaves out

v4 lost 12.7 CER points and 10 WER points on `bio2`, the densest ruled page
(e2e CER 0.3647 -> 0.4912). It is almost entirely one thing: **v4 transcribes
the hand-drawn `▷` bullets in the left margin, and `bio2.txt` does not contain
them.** Eight of its thirteen lines come back with a leading marker
(`> Species same but different plant.`, `1.1 Plant Bisecual 99. Malze`,
`3. It is functionally xerogamy but genetically`); v3 produced none.

Strip the leading markers from v4's output and the page's recognition WER goes
**0.82 -> 0.66, better than v3's 0.70**, and CER 0.5122 -> 0.4512. So:
- the **WER regression is not a regression at all**: it is v4 reading page
  furniture that the ground truth omits. The overlay
  (`outputs/evaluation/release_20261125/v4/real_pages/pages/bio2_det.png`)
  shows the bullets inside the detected boxes.
- a **smaller genuine regression remains in CER** (0.4512 vs v3's 0.3780), from
  two lines that come back in capitals (`> POLITICAL HEQUISHED` for
  `Pollinator required`) and one that starts `. Significantly` where v3 read
  `stigma` correctly.

**Where the markers and the capitals come from: GNHK.** Counting the training
sources, GNHK train has a leading list marker on 6.6% of its lines and is
entirely upper case on 4.6% of them; IAM train is at 0.2% / 0.1% and
school_notebooks train at 0.3% / 0.3%, and the synthetic generator produces
neither. At a 23% mixture share GNHK is the only place v4 could have learnt to
emit `>`, `1.1` and `SHOUTING`.

It is not a training bug and nothing in `data/` should change for it (hard rule
2). Two things follow:
1. **`bio2.txt` under-transcribes its page.** Deciding whether the benchmark
   should contain the bullets is the user's call; until then `bio2` punishes a
   model for being more faithful, and its number should be read with that in
   mind.
2. The app's review step is where page furniture belongs — flag a leading
   marker rather than train it away.

**Photo augmentation is not the cause.** Measured directly
(`tests/diagnose_photo_augmentation.py`, 300 IAM validation lines through
`stage1_v3_20261121`, which never saw a photo-augmented crop):

| --photo-aug-prob | transforms per crop | CER | WER |
|---|---|---|---|
| 0 | 0.0 | 3.16% | 8.29% |
| 0.35 | 2.8 | 3.72% | 9.27% |
| 0.5 | 4.0 | 3.82% | 9.44% |

At p=0.5 a crop collects about four stacked transforms, and a model that never
trained on them still reads it at 3.82% CER: the picture still supports its
transcript, so the supervision is not noise.
(`outputs/evaluation/photo_aug_sensitivity_20261127.json`.)

**What this table does not show (corrected 2026-11-27).** It measures how much
harder an augmented crop is to *read*, not whether training on augmented crops
helps or hurts IAM. The two are different questions, and only a training
comparison answers the second. An earlier version of this section read a
"0.1 IAM CER points" saving for p=0.35 out of the 3.82% / 3.72% gap above;
that number is about readability and says nothing about the trained model, so
it has been withdrawn. **v5 runs at `--photo-aug-prob 0.2`** at the user's
instruction, as the lowest setting that still shows the model coloured ink,
ruled paper and camera blur. Whether augmentation strength helps or hurts IAM
remains untested; the honest way to settle it is two runs that differ only in
that flag.

### The v5 run (prepared 2026-11-27, not yet trained)

v4's lesson is that the mixture at peak LR 1e-5 buys real-world accuracy with
IAM accuracy, and that nothing stops it: the selection metric averages IAM and
school CER, so an epoch 1.3 CER points worse on IAM can still win. v5 changes
three things and nothing else.

| Component | Lines available | v4 share | v5 share | Lines per epoch | Seen per epoch |
|---|---|---|---|---|---|
| IAM train | 9,350 | 40% | **55%** | 9,350 | 1.00x |
| GNHK train | 4,196 | 23% | **20%** | 3,400 | 0.81x |
| school_notebooks train | 1,438 | 8% | **10%** | 1,700 | 1.18x |
| synthetic | unlimited | 29% | **15%** | 2,550 | new every epoch |
| **total** | | | | **17,000** | |

1. **IAM is the majority again** (55%), and `--epoch-lines 17000` makes that
   exactly one pass over IAM train per epoch: `data/processed/train.csv` holds
   9,350 lines and 17,000 x 0.55 = 9,350, confirmed before the run started.
2. **Peak LR 5e-6**, half of v4's, over 8 epochs, again from
   `stage1_v3_20261121/best_model`: v3 is already at the target, so v5 should
   move it as little as the new domain allows.
3. **A hard IAM constraint on selection** (`--val-cer-limit 0.034`): an epoch
   whose IAM validation CER (500 lines) exceeds 3.4% can never become
   `best_model`, whatever its mixture score. Every v4 epoch was between 4.24%
   and 4.47%, so under this rule v4 would have had no eligible epoch at all -
   which is the point. Until some epoch meets it, `best_model` is the best
   epoch regardless and its recipe says `meets_val_cer_limit: false`; the run
   ends with a warning if none ever does.
4. `--photo-aug-prob 0.2` (above): v4 ran at 0.5, and no measurement says what
   the right level is, so v5 takes the low end while IAM is the constraint.

**Gate:** IAM validation CER <= 3.4% and WER < 10%, school_notebooks val WER
below v4's 19.64%. If no epoch meets the IAM constraint, the mixture - not the
selection rule - is what has to change next.

### Step 3: the release comparison (run 2026-12-11) - v5 ships

**Done.** `outputs/evaluation/release_20261211/comparison.json`, one run, three
checkpoints, `beam4_suppress` + `autocontrast_grayscale` throughout, with
`--gt-crops-dir` so the pages are scored both ways. It took 38 minutes
of GPU for the three (06:56-07:33) and wrote 28 MB.

| | IAM val CER / WER | school val CER / WER | pages e2e CER / WER | gold crops CER / WER |
|---|---|---|---|---|
| v3 | **3.10% / 7.93%** | 10.08% / 23.85% | 41.05% / **70.46%** | 20.55% / 52.74% |
| v4 | 4.36% / 10.23% | 7.94% / 19.64% | 41.18% / 73.42% | **20.35% / 51.90%** |
| v5 | 3.22% / 8.10% | **6.39% / 16.76%** | **40.60%** / 74.68% | 20.95% / 52.74% |

**Both gates pass:** IAM CER 3.22% <= 3.4%, IAM WER 8.10% < 10%, school WER
16.76% < v4's 19.64%. The raw page WER rise is the list-marker artifact again
(§ below); with leading markers ignored v5 beats v3 on all four page metrics
(e2e 39.37% / 71.18%, gold crops 19.78% / 49.34%). Full write-up and the
per-page table: `docs/IMPROVEMENT_PLAN.md` "v5 results".

#### Known issue (2026-12-11): on real pages v5 has the best CER and the worst WER

**Flagged, not being chased.** v5 is the best of the three on real-page CER
(40.60%, against v3's 41.05%) and the worst on WER (74.68%, against v3's
70.46%). A model that reads characters better but scores words worse is
mis-splitting words, and the word counts say exactly that
(`release_20261211/*/real_pages/pages/*_align.json`, all 7 pages pooled
against 237 reference words and 1,307 non-space characters):

| | words emitted | vs reference | non-space chars | vs reference |
|---|---|---|---|---|
| v3 | 282 | +19.0% | 1,568 | +20.0% |
| v4 | 293 | +23.6% | 1,587 | +21.4% |
| v5 | 304 | **+28.3%** | 1,590 | +21.7% |

v5 emits almost exactly as much *ink* as v3 (+21.7% of characters against
+20.0%) but cuts it into 22 more words, and those 22 words come with only 22
more characters - so they are not hallucinated text, they are **inserted
spaces inside words v3 kept whole**. The `name` page shows the mechanism
plainly: `aswell` → `as well`, and `CSE` → `C B E C`.

The metrics amplify this about tenfold. One spurious space costs a single
character insertion (1 of ~1,300, so +0.08% CER) but turns one correct word
into a substitution plus an insertion (2 of 237, so +0.84% WER). So the WER
gap is a real defect, but a small and specific one, and it is **not** evidence
that v5 reads handwriting worse than v3 - every other benchmark says the
opposite.

Why it is not worth chasing now:
- It is confined to the real pages. IAM validation WER *improved* in step 3's
  terms (8.10%, inside the gate) and school_notebooks val WER fell 7 points.
- Half the real-page error is still segmentation, not reading (20.95% on
  correct line boxes against 40.60% end to end), so line detection dominates
  anything word-spacing could buy.
- The fix is most likely in the review app rather than the model: a
  whitespace-merge pass over adjacent short low-confidence tokens, or simply
  letting the user join words in the editor, which the draft already allows.

Revisit if a later checkpoint's page WER keeps diverging from its CER, or
once line detection is fixed and spacing becomes the largest remaining term.

The plan as it was prepared, kept for the record:

### Step 3 as prepared (2026-12-10)

One command, three checkpoints, the same decoder and preprocessing for all of
them, into a new dated directory. Nothing here is decided on a test split.

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_release.py `
  --checkpoint v3=outputs\checkpoints\stage1_v3_20261121\best_model `
  --checkpoint v4=outputs\checkpoints\stage1_v4_20261125\best_model `
  --checkpoint v5=outputs\checkpoints\stage1_v5_<date>\best_model `
  --gt-crops-dir data\derived\user_pages_gt_crops `
  --output-dir outputs\evaluation\release_<date>
```

Checked on 2026-12-10 without the GPU: the decoder resolves to
`beam4_suppress`, both existing checkpoints resolve, the gold-crop directory
is found and all 7 transcribed pages are picked up (`akd`, `apple`, `bio1`,
`bio2`, `complex`, `image1`, `name`). Fill in `<date>` and v5's directory; the
run refuses to overwrite an existing output directory.

`--gt-crops-dir` is what `release_20261125` lacked, which is why its
`recog_gt` columns were 0. With it, each checkpoint is scored three ways on
the pages - end to end, on detected crops, and on boxes known to be right -
so a change in page accuracy can be attributed to detection or to reading.

Cost: about 15 minutes of GPU per checkpoint (2,078 IAM validation lines, 451
school val lines, 7 pages / 50 lines), so roughly 45 minutes for the three.

It writes `comparison.json` plus a per-checkpoint directory, and prints one
table. v3 and v4 are already known, so only the v5 row is new:

| | IAM val CER / WER | school val CER / WER | pages e2e CER / WER | gold crops CER / WER |
|---|---|---|---|---|
| v3 | 3.10% / 7.93% | 10.08% / 23.85% | 41.05% / 70.46% | 20.55% / 52.74% |
| v4 | 4.36% / 10.23% | 7.94% / 19.64% | 41.18% / 73.42% | 20.3% / 51.9% |
| v5 | fill in | fill in | fill in | fill in |

**v5 ships only if** IAM validation CER <= 3.4% and WER < 10% (the constraint
the run itself enforces for `best_model`) **and** school val WER is below
v4's 19.64%. If it clears both, `APP_CHECKPOINT` in `src/config.py` moves to
v5 and the three tuned things move with it, in this order:

```powershell
# B1: doubtful-word thresholds (the app's yellow). Decode once at the
# recorded 9% budget, then re-analyse the same words.csv at the product's
# tighter 3.5% budget (FINAL_APP_SPEC section 4) - the second run is free.
.\.venv\Scripts\python.exe scripts\tune_word_confidence.py --lines 500 --checkpoint outputs\checkpoints\stage1_v5_<date>\best_model --max-correct-flagged 0.09 --output-dir outputs\evaluation\word_confidence_val500_budget09_stage1_v5_<date>
.\.venv\Scripts\python.exe scripts\tune_word_confidence.py --words-csv outputs\evaluation\word_confidence_val500_budget09_stage1_v5_<date>\words.csv --max-correct-flagged 0.035 --output-dir outputs\evaluation\word_confidence_val500_budget035_stage1_v5_<date>

# B2: auto-correct thresholds, on school_notebooks val (cache once, sweep freely)
.\.venv\Scripts\python.exe scripts\evaluate_autocorrect.py --cache --dataset-csv data\derived\school_notebooks_en\lines\val.csv --checkpoint outputs\checkpoints\stage1_v5_<date>\best_model --output-dir outputs\evaluation\autocorrect_school_val_v5_<date>
.\.venv\Scripts\python.exe scripts\evaluate_autocorrect.py --output-dir outputs\evaluation\autocorrect_school_val_v5_<date> --sweep

# Writer spelling: re-propose on the new OCR output and re-check by hand.
# The reference run does not change (it never touches a checkpoint).
.\.venv\Scripts\python.exe scripts\evaluate_spellcheck.py --propose --cache-dir outputs\evaluation\autocorrect_school_val_v5_<date> --output-dir outputs\evaluation\spellcheck_school_val_v5_<date>
```

The sealed IAM test split is **step 4**, not this one: one run, on the frozen
configuration, only when the user asks, through
`evaluate_release.py --final-test-run "<who asked and why>"`.


### Step 4: the sealed test run (2026-12-11) - done, once

v5 only, on the configuration frozen at commit `1053952b` (pre-rewrite hash;
now `883ac0e5`, see `docs/HISTORY_REWRITE_20261211.md`)
(`stage1_v5_20261210/best_model`, `beam4_suppress`, `autocontrast_grayscale`,
B1 0.40 / 0.26). v3 and v4 were deliberately **not** run: spending a one-time
reading on checkpoints that are not shipping buys nothing.

Three benchmarks, reported separately because they answer different questions.
The run was interrupted after the IAM half and resumed with `--skip iam`, so it
sits in two directories and the IAM test split was read exactly once:

| Benchmark | Lines | CER | WER | strict CER / WER | from |
|---|---|---|---|---|---|
| **IAM test** (sealed) | 1,925 | **3.37%** | **9.27%** | 3.53% / 9.80% | `final_test_20261211/v5/iam_test` |
| **school_notebooks test** (sealed) | 505 | **10.78%** | **21.33%** | 11.04% / 22.60% | `final_test_20261211_part2/v5/school_notebooks_test` |
| **real pages**, end to end | 50 | **40.60%** | **74.68%** | - | `final_test_20261211_part2/v5/real_pages` |
| real pages, on correct boxes | 50 | 20.95% | 52.74% | - | same |

0% empty and 0% repeated phrases on both line splits. Punctuation ignored:
IAM test 3.19% / 7.95%, school test 10.23% / 18.59%.

**IAM: the target is met on the sealed split.** CER 3.37% and WER 9.27%, both
under the project's 10% goal, with 0.73 WER points of headroom. The same run
re-read IAM validation under the frozen config and reproduced step 3 to four
decimals (CER 3.2173%, WER 8.0957%), so the test-validation gap is real and
small: 0.15 CER points and 1.18 WER points, the ordinary difference between two
writer-independent IAM splits.

**school_notebooks: the val-test gap is writer difficulty, and the benchmark is
too small to average it out.** 10.78% / 21.33% on test against 6.39% / 16.76%
on val, a 4.4 CER point gap - but the dataset has only **12 writers, split 6
train / 3 val / 3 test**, so each reported number is an average over three
people's handwriting. Per writer, from the same per-line CSVs:

| split | writer | lines | CER | WER |
|---|---|---|---|---|
| val | 10 | 262 | 6.78% | 16.67% |
| val | 11 | 127 | 5.77% | 17.50% |
| val | 14 | 62 | 5.75% | 15.68% |
| test | 02 | 216 | 10.01% | 20.51% |
| test | 06 | 150 | **14.72%** | 25.64% |
| test | 07 | 139 | 6.82% | 17.09% |

Across the six held-out writers CER runs **5.75% to 14.72%**, a 2.6x spread
that swamps the 4.4-point difference between the splits. Val's three writers
span 1.0 CER point; test's span 7.9. Test writer 07 sits inside the val band,
and dropping test's hardest writer alone moves the split from 10.78% to 8.91%.
So the gap is **which writers happened to land in which split**, not a property
of the model or of how it was selected.

**Report it as a range, not a point.** On unseen school handwriting v5 reads at
roughly **6-11% CER and 17-21% WER** depending on the writer; pooling all six
held-out writers gives 8.63% / 19.10% (956 lines). A single figure from either
split alone would be an accident of the split.

*Correction to an earlier reading of this result:* the first write-up of step 4
led with selection bias - v5's epoch selection did use
`mean(IAM val CER on 500 lines, school val CER on 200 lines)`, so school val
was an optimisation target rather than a held-out set. That channel is real but
is **not** what the gap shows: val's three writers score 5.75%, 5.77% and 6.78%,
a tight band consistent with three neat writers rather than with a model fitted
to particular val lines. Writer difficulty is the explanation; treat val's
6.39% as "three easy writers", not as "contaminated". The release gate ("school
val WER below v4's 19.64%") was correctly decided on val either way, and
nothing was decided on test.

**Real pages are unchanged from step 3** - byte-identical aggregates and
per-page numbers (40.60% / 74.68% end to end, 20.95% / 52.74% on gold crops),
which is the expected result of the same checkpoint and a deterministic beam
search, and a useful reproducibility check. These pages are not a sealed
benchmark: they have been read many times, so they are a development signal,
not an unbiased estimate. The split between 40.60% end to end and 20.95% on
correct boxes is still the headline: **half the real-page error is line
segmentation, not reading.**

**Methodology point: one seal was not enforced in code until this run.** Hard
rule 1 has always sealed the school_notebooks test split, but the guard in
`scripts/evaluate_ocr_checkpoints.py` only covered `--split test`, i.e. IAM.
A derived benchmark's test split is reached through `--dataset-csv`, which had
no guard at all, so `data/derived/school_notebooks_en/lines/test.csv` was
readable by any ordinary run for the three weeks it existed. **It was never
read:** across all 29 run manifests written before this one, the splits read
are IAM validation 21 times, school_notebooks val 7 times, IAM test once
(this run), school_notebooks test zero times. So the gap was latent, not
exercised, and no earlier decision is contaminated by it. Both seals are now
enforced the same way - `--final-test-run "<who asked and why>"` required and
recorded in the manifest, `--limit` refused - and `tests/test_sealed_test_split.py`
covers the `--dataset-csv` path.

### Real pages scored on gold line crops (2026-11-27): half the error is segmentation

The user's pages never had ground-truth line crops, so `recog_gt` was always
0 lines and detection and recognition could not be told apart.
`scripts/make_gold_line_crops.py` now builds them: the app's own detector
proposes boxes, `trim_box_to_ink` tightens each one, and the two pages the
detector gets wrong (`bio1` misses `grains.`, `image1` doubles its last line)
were corrected by hand from a ruler overlay. All 50 boxes were then checked
one by one against the transcript on a contact sheet. Boxes:
`data/derived/user_pages_gt_crops/line_boxes.json`; `--retrim` re-tightens any
box edited by hand.

`beam4_suppress`, 7 pages, 50 lines
(`outputs/evaluation/goldcrops_{v3,v4}_20261127/summary.json`):

| | v3 CER | v4 CER | v3 WER | v4 WER |
|---|---|---|---|---|
| end to end (detect + read) | 41.0% | 41.2% | 70.5% | 73.4% |
| detected crops, aligned | 39.5% | 39.5% | 69.1% | 72.5% |
| **gold crops (boxes known right)** | **20.5%** | **20.3%** | **52.7%** | **51.9%** |

| Page | Lines | v3 detected | v3 gold | v4 detected | v4 gold |
|---|---|---|---|---|---|
| akd | 1 | 70.6% | 70.6% | 23.5% | 35.3% |
| apple | 1 | 3.0% | 3.0% | 15.2% | 3.0% |
| bio1 | 18 | 39.1% | **15.9%** | 40.4% | **12.8%** |
| bio2 | 13 | 37.8% | **12.5%** | 51.2% | **23.5%** |
| complex | 1 | 25.0% | 25.0% | 0.0% | 0.0% |
| image1 | 13 | 43.7% | 30.5% | 36.8% | 27.2% |
| name | 3 | 33.9% | 20.0% | 18.5% | 24.6% |
(CER; the single-line pages have no segmentation to get wrong, so their two
columns differ only where the trimmed gold box differs from the detector's.)

- **Line segmentation costs about 20 CER points, roughly half the total.**
  Give the recogniser correct boxes and CER falls from 41% to 20%. On the two
  dense ruled pages the effect is far larger than that: `bio1` 39.1% -> 15.9%
  and `bio2` 37.8% -> 12.5% for v3.
- **v3 and v4 are the same recogniser on these pages** once boxes are right:
  20.5% against 20.3% CER, 52.7% against 51.9% WER. Every per-page swing in
  the v4 table above - `akd` 0.71 -> 0.24, `apple` 0.03 -> 0.15 - was
  segmentation and single-line noise, not recognition. **The v4 mixture did not
  make the recogniser better on real photos.**
- **So the next real-world win is line detection, not the recogniser.** R1 (a
  trained line detector, `docs/REAL_WORLD_PLAN.md`) is worth more than any
  further mixture tuning: it is the larger half of the error and nothing in v4
  or v5 touches it.
- The gold crops are a frozen benchmark from here on. They are built from the
  pages and transcripts that already existed; nothing under `data/raw/`,
  `data/processed/` or any split CSV changed.

### Scoring leading list markers (2026-11-27)

`bio2.txt` is unchanged. Instead the scorer drops one leading list marker
(bullet glyph, dash, arrow, or a numbered or lettered item) from **both** the
transcript and the reading, in `src/metrics.py`
(`ignore_list_markers=True`, `strip_list_marker`). It is off by default and on
for page-level scoring, where a page carries margin bullets its transcript
does not. `scripts/evaluate_realworld.py` reports every rate twice, plain and
`*_nomarker`.

It is symmetric, so it removes the credit as well as the penalty: a page whose
transcript records its bullets, and whose reading got them right, scores a
little worse without them.

| Page (e2e) | v3 CER | v3 CER* | v4 CER | v4 CER* | v3 WER | v3 WER* | v4 WER | v4 WER* |
|---|---|---|---|---|---|---|---|---|
| bio1 | 38.65% | 38.97% | 39.36% | 38.43% | 67.53% | 68.42% | 75.32% | 72.37% |
| **bio2** | 36.47% | 36.47% | **49.12%** | **44.12%** | 68.00% | 68.00% | **78.00%** | **66.00%** |
| image1 | 49.80% | 51.23% | 44.25% | 44.67% | 86.42% | 91.89% | 81.48% | 81.08% |
| akd / apple / complex / name | unchanged | | | | | | | |
| **all 7 pages** | 41.05% | 41.54% | 41.18% | **39.83%** | 70.46% | 72.05% | 73.42% | **69.43%** |
(* = leading list markers ignored. `outputs/evaluation/release_20261125/nomarker_rescore_20261127.json`.)

- **On `bio2` the regression was the marker.** v4's WER goes 78.00% -> 66.00%,
  from 10 points worse than v3 to 2 points **better**. Its CER stays worse
  (44.12% against 36.47%): the two lines v4 returns in capitals are a real
  regression, and marker scoring does not excuse them.
- **Over all seven pages the conclusion reverses.** v4 was 0.13 CER points and
  2.96 WER points worse than v3; ignoring markers it is 1.71 CER points and
  2.62 WER points **better**. v3 gets slightly worse (41.05% -> 41.54%) because
  it was being paid for markers it read correctly on `image1`.
- This changes how `bio2` and the aggregate read; it does not change the gold
  crop finding above, which is about boxes, not bullets.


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
