# Spec: better line detection + Word-style intelligent review

Written 2026-10-24. Two product tracks that run alongside the accuracy plan
(`docs/IMPROVEMENT_PLAN.md`). Goal: the user opens a handwritten page, lines
are found automatically, and the user sees an **auto-corrected text with every
change and every doubtful word highlighted**. The user can accept, reject or
edit each one, like spelling and grammar review in Microsoft Word.

Guiding rule: **the app never silently changes what the model read.** Raw OCR
stays immutable. Every correction is visible, explained and reversible, and
the review record keeps it.

---

## Track A: line detection v2

### Problem (observed 2026-10-24 on a real letter)
- Tightly spaced paragraph lines have no fully white row between them, so the
  row-projection method merges five lines into one band.
- `detect_text_lines` silently drops any band taller than 18% of the page.
- Confidence starts at 0.92 and only falls for *kept* odd boxes, so the page
  scored 92% while most of its text was missing.
- Baseline on IAM test pages (`outputs/evaluation/line_detection_test.json`):
  recall 23.7%, precision 48.2%.

### Design (heuristic v2, no model download)
1. **Adaptive binarization:** Sauvola (`skimage.filters.threshold_sauvola`, or
   a numpy implementation) instead of the fixed `< 190` threshold, so phone
   photos with shadows and grey paper work. Keep a fixed-threshold fallback
   for clean scans.
2. **Horizontal-only smearing (RLSA):** close short horizontal white runs
   (about 2–4% of page width) so each line's words join into one blob. **No
   vertical dilation**: it merges descenders into the line below.
3. **Split tall bands, never drop them:** for any band taller than about 1.6×
   the median line height, smooth its row profile and cut at the valleys
   (local minima) spaced about one line height apart. Stretch goal: replace
   straight cuts with a minimum-ink path between lines (seam carving), so
   descenders aren't sliced.
4. **Honest confidence:** confidence = fraction of page ink covered by the
   accepted boxes, reduced for suspicious shapes. Ink left outside all boxes
   means low confidence, and the user gets "please check / draw manually".
5. **Per-line crop fixes before OCR:** pad very short crops (e.g. a single
   word) with white to a line-like aspect ratio (≥ 4:1) to stop repeats like
   "John John". Trim neighbour-line ink by cropping to the line's own blob,
   not just its rectangle.

### Measurement
- Use `scripts/evaluate_line_detection.py` on pages whose lines are in the
  **validation** split (add a `--split validation` option; the current
  default uses test pages, which must stay sealed for OCR decisions).
- Keep the user's sample letter(s) in `data/user_samples/` (gitignored) as a
  qualitative regression check.
- **Gate:** recall ≥ 85% and precision ≥ 85% at IoU 0.5 on validation pages.
  If the heuristic stalls below that, move to Track A-2.

### Results (2026-10-24, detector v2 in `src/inference/line_detection.py`)
Validation split, 246 IAM pages, 2,078 lines, IoU 0.5
(`outputs/evaluation/line_detection_validation_v1_{page,hw}_20261024.json`; v2b and the
intermediate v3/v3b/v3c runs are in `outputs/evaluation/archive/2026-10-25/`;
the current v3d results are `line_detection_validation_v3d_{page,hw}_20261024.json`):

| Detector | Region | Precision | Recall | Mean / min page confidence |
|---|---|---|---|---|
| v1 (fixed threshold) | full page | 46.5% | 20.8% | 0.72 / 0.00 |
| v1 | handwritten part | 92.9% | 25.3% | 0.41 / 0.00 |
| **v2** | full page | 69.0% | 96.4% | 0.97 / 0.90 |
| **v2** | handwritten part | **99.5%** | **99.8%** | 0.99 / 0.96 |

- **Gate met** on the handwritten region. Full-page precision is lower only
  because v2 also boxes the printed IAM header, which has no ground truth.
- Tight-spacing stress test (40 validation forms, line crops stacked with no
  white row between them): v1 finds **0** lines; v2 gets P 98.7 / R 100 with
  touching lines, 96.7 / 93.9 at 15% overlap, 94.2 / 89.0 at 30% overlap.
  Uneven line spacing is the remaining weakness (one global pitch per page).
- Implemented: Sauvola (numpy, integral images) with a fixed-threshold option,
  ruled-line and border removal, deskew on the ink mask, horizontal-only RLSA,
  valley splitting of tall bands, ink-coverage confidence, short crops padded
  to 4:1 with their own background. Not yet: trimming neighbour-line ink
  (per-line blob masks) and seam-carving cuts.
- Debug a real page: `scripts/debug_line_detection.py --image <file>`.

### Round 2 (2026-10-24): phone photos, detector v3 (now the default)
v2 passed IAM but failed the user's ruled notebook photos: tilted and curved
rules survived removal, spacing was estimated from the rules at 2–3× the
text pitch, and boxes mapped back onto a tilted photo were taller than a
line. v3 adds (`src/inference/page_geometry.py`):
- **Straighten first** (`rectify_page`; app button "Straighten photo"):
  0.25° deskew plus a strip-wise dewarp field, applied to the full-resolution
  image. Boxes are found and cropped on the straightened page, so rectangles
  fit the writing.
- **Ruled lines as guides:** drift-tolerant rule detection, a rule grid that
  drops off-grid rows (box edges, page borders), interpolates rules hidden
  under writing and handles faint ruling seen only every 2nd–3rd rule; one
  line per inked rule space, empty spaces skipped.
- **Colour-based rule removal** when rule and ink colours differ.
- **Show-through:** faint ink never creates a box; on photos (paper darker
  than grey level 235) segmentation uses dark ink only.
- **Honest confidence:** penalises over-tall boxes, boxes with two rows of
  writing, and ink left outside the boxes; the app keeps low-confidence
  boxes for review instead of discarding them.

| Check | v2 | v3 |
|---|---|---|
| IAM validation, handwritten part (P / R) | 99.5 / 99.8 | **99.8 / 99.3** |
| IAM validation, full page (P / R) | 69.0 / 96.4 | 67.3 / 97.7 |
| Stacked lines, 15% overlap (P / R) | 96.7 / 93.9 | **99.3 / 98.4** |
| Stacked lines, 30% overlap (P / R) | 94.2 / 89.0 | **97.3 / 92.6** |
| `image1.png` notebook photo | 15 boxes, mostly wrong, conf 1.00 | 15 boxes: all 13 lines, 1 desk-edge box, 1 duplicate; conf 0.84 |
| `image.png` low-res diary photo | 34 boxes, many off-line | 25 boxes for ~27 lines, several overlapping; conf 0.68 |
| `image2.png` clean note | 6/6 | 6/6 |

All three user samples were used for tuning (dev set). Held-out samples go in
`data/user_samples/heldout/` and are run once, untuned.

Round 3 (same day): duplicate boxes are removed by row ownership (each ink
row belongs to the overlapping box whose centre is nearest; near-duplicates
by containment), and low-ink or edge-band boxes at the image border are
dropped. `LineDetection` now carries `warnings`, `skew_degrees` and
`curvature_lines`: a low-resolution warning below 30 px line height, and the
app offers "Straighten photo" when tilt > 1° or curvature > 0.5 line spacing.
Results: `image1` 13 boxes for 13 lines (desk edge and duplicate gone), diary
24 boxes plus a low-resolution warning, IAM handwritten part P 99.8 / R 99.2.
The low-resolution warning ("Small text…") is about OCR accuracy at that size,
not a detection failure, and says so (2026-10-25).

### B1 threshold (2026-10-24)
`scripts/tune_word_confidence.py`: 500 random validation lines (90 writers,
3,915 words, 24% wrong with the old `best_model`), app default decoder.
Thresholds fitted on 250 lines, reported on the other 250.

| Rule | Thresholds | Correct words flagged | Wrong words caught | Flags that are wrong |
|---|---|---|---|---|
| single threshold | < 0.36 | 9.7% | 53.4% | 63.8% |
| **first word separate** (adopted) | first < 0.24, others < 0.45 | **9.5%** | **60.4%** | 67.1% |
| beam disagreement + threshold | < 0.27, or doubtful and < 0.46 | 10.1% | 59.7% | 65.4% |

Stored in `src/config.py` (`DOUBTFUL_*_THRESHOLD`); re-tune after retraining.

### B1 threshold re-tuned for the Phase 2 model (2026-10-27)
Same protocol (500 lines, seed 13, budget 9% of correct words), checkpoint
`stage1_v2_20261025/best_model`, decoder `beam4_suppress`: 3,923 words, 11.5%
wrong. The first word no longer scores low when correct (that was a quirk of
the old `<s>`-start checkpoints), so the two thresholds are now close.
Output: `outputs/evaluation/word_confidence_val500_budget09_stage1_v2_20261027`.

| Rule | Thresholds | Correct words flagged | Wrong words caught | Flags that are wrong |
|---|---|---|---|---|
| single threshold | < 0.50 | 10.0% | 73.8% | 47.6% |
| **first word separate** (adopted) | first < 0.53, others < 0.50 | **10.1%** | **75.7%** | 47.9% |
| beam disagreement + threshold | < 0.40, or doubtful and < 0.56 | 10.4% | 75.7% | 47.2% |

Catch rate rises from 60% to 76%, but fewer than half of the flags are now real
errors, because the model makes far fewer errors overall.

### Track A-2 (if needed): trained detector
Options, in order of effort: Kraken baseline segmenter, Surya line
detection, docTR / PaddleOCR text detection, or a small YOLO segmentation
model fine-tuned on IAM line boxes from the training-split pages. Compare
all of them with the same evaluator. Say how large any download is before
downloading.

---

## Track B: intelligent review (confidence, auto-correct, highlights)

### B1. Per-word confidence from the OCR model
- In `TrOCRInference`, generate with `output_scores=True,
  return_dict_in_generate=True` and use `model.compute_transition_scores(...)`
  (with `beam_indices` for beam search) to get each token's log-probability.
- Merge subword tokens into words: word confidence = minimum (or mean)
  token probability in the word.
- Also keep the top-k beam hypotheses (`num_return_sequences` = 5). Words where
  the beams disagree are doubtful, and the alternatives become suggestions.
- Output per line: `[{word, confidence, alternatives[], char_span}]`.

### B2. Auto-correct engine (suggest, never force)
Run in this order. Each step only proposes a change when the evidence is strong:
1. **Beam alternatives:** if another beam's word is far more plausible in
   context, propose it.
2. **Dictionary check:** flag words not in an English word list
   (symspellpy or pyspellchecker frequency dictionary) and propose the
   nearest dictionary words (edit distance ≤ 2), ranked by OCR confidence +
   word frequency.
3. **Context language model:** rescore the candidate sentence variants with
   a small LM (KenLM n-gram, or distilgpt2) and keep the best.
   **Leakage rule:** never build the LM or lexicon from the LOB corpus or from
   IAM validation/test text.
4. **Protect what's likely right:** don't change high-confidence words,
   capitalised words that look like names, numbers, or words in the user
   dictionary. Preserve the original's capitalisation and punctuation.
5. **User dictionary:** "Add to dictionary" stores words (names like Sarah,
   Michael) in `user_dictionary.txt`; they're never corrected again.
6. **Optional LLM correction:** off by default. A 2025 benchmark (arXiv
   2503.15195) found LLM post-correction made several models worse.

**Must be proven on data:** add an evaluator mode that reports CER/WER for
raw vs auto-corrected text on validation. Auto-correct is on by default only
if it lowers WER without raising CER. Report how often it changes a correct
word into a wrong one (harmful edits).

**LM available for B2 (2026-10-27).** Phase 3 built word trigram LMs with no
new dependencies (`src/lm/ngram.py`, `scripts/build_ngram_lm.py`):
`outputs/lm/wikitext103_3gram_20261027` (196 MB, 304k words) and
`outputs/lm/iam_train_3gram_20261027` (0.75 MB). The WikiText LM loads
memory-mapped in 0.4 s; scoring a candidate in context takes about 0.2 ms.
B2 should use the same objects as the rescorer:
- step 1 (beam alternatives) = the n-best rescoring score (OCR + λ·LM + β·words);
- step 2 lexicon = `lm.in_vocab(word)`, candidates from `lm.words` (edit
  distance ≤ 2) ranked by `lm.unigram_log_prob`;
- step 3 context = `lm.window_log_prob(left, candidate_tokens, right)`, comparing
  candidates for one word in the same context;
- `MixtureLM` combines the two LMs with the same interface.
For real user documents, prefer the WikiText LM (or a mixture weighted toward
it): the IAM-train LM partly recalls IAM passages (see IMPROVEMENT_PLAN Phase 3).

**B2 built and measured (2026-11-27).** `src/application/autocorrect.py`
(engine), `scripts/evaluate_autocorrect.py` (the raw vs corrected evaluator the
spec asks for), wired into `recognize_page(..., autocorrector=...)`, which
turns each proposal into a pending review word: nothing is applied silently.

A word is a candidate only if **all** of these hold - it is not a known word,
the recogniser is under `AUTOCORRECT_CONFIDENCE_CEILING` sure of it, and it is
not protected (a number, an acronym, a mid-line capital, or in the user
dictionary). Candidates are the other beams' readings plus lexicon words within
one edit, scored in the line's own context with `window_log_prob`.

Measured on **school_notebooks val** (451 lines, `stage1_v4_20261125`,
`beam4_suppress`, WikiText-103 LM, cache in
`outputs/evaluation/autocorrect_school_val_v4_20261127`):

| Setting | CER | WER | Edits | Helpful | Harmful | Neutral |
|---|---|---|---|---|---|---|
| raw (no autocorrect) | 7.87% | 19.55% | | | | |
| **ceiling 0.30, distance 1 (default)** | **7.87%** | **19.41%** | 14 | 4 | **0** | 10 |
| ceiling 0.50, distance 1 | 7.86% | 19.41% | 21 | 6 | 2 | 13 |
| ceiling 0.90, distance 1 | 7.89% | 19.50% | 24 | 6 | 5 | 13 |
| ceiling 0.90, distance 2 | 7.95% | 19.53% | 32 | 5 | 5 | 22 |

An edit is **harmful** when applying it on its own raises its line's word
errors. The default makes **none**, lowers WER by 0.14 points and leaves CER
unchanged, so B2 meets the spec's bar ("on by default only if it lowers WER
without raising CER"). It is deliberately timid: 14 edits over 451 lines.

**The first measurement was much worse and the reason is worth keeping.** With
the defaults first written (ceiling 0.90, distance 2) it made 57 edits, 24 of
them harmful, and raised both CER and WER. Nearly all of the damage was
contractions and possessives: the known-word test looked the whole string up,
but the LM tokenizes `didn't` as `did` + `n't`, so every contraction counted as
unknown and the speller proposed `didn` for `didn't`, `won` for `won't`,
`cast` for `can't`. `Autocorrector.is_known` now asks the LM's own tokenizer.

### B2b. Writer-spelling correction (2026-12-10)

B2 asks "did the model misread this?", so it only looks at words the
recogniser was unsure of. A word the model read **correctly and confidently**
that the writer themselves misspelled - `recieve`, `goverment` - never reaches
it. `src/application/spellcheck.py` is the second pass, over the final text,
with no OCR gate at all.

| | B2 auto-correct | writer-spelling pass |
|---|---|---|
| asks | did the model misread? | did the writer misspell? |
| gate | OCR confidence < ceiling | none: every word is read |
| dictionary | the LM's whole vocabulary | the top-50k frequency lexicon |
| candidates | other beams, then the lexicon | the lexicon only |
| distance | Levenshtein ≤ 1 | Levenshtein with swaps ≤ 1 (`recieve` is one slip) |
| shown as | the word, pre-corrected | a tracked change; the transcript keeps the word |

The dictionary differs on purpose: WikiText-103 contains `teh`, `wich` and
`untill`, so "in the LM vocabulary" would wave every common misspelling
through. A word *outside* the top-50k is suspicious; a word the LM has
**never seen at all** is what the pass acts on (`require_unseen`), which is
what keeps rare real words safe.

Protection, all measured as necessary: names and acronyms as in B2, plus a
word hyphenated at a line break (`transpor-` is half of `transportation`), a
minimum length of 5 (at 4 letters nearly everything that reaches the pass is a
line-break fragment), and the user dictionary.

**Two outputs, not one.** Each proposal is a tracked change: `ReviewWord` has
an `exact` and a `clean` reading, the editor shows either view and switches in
place (`set_view`), spelling gets its own **purple** highlight against B1's
yellow and B2's green, and each change is accepted or rejected on its own.
Export writes both: `.corrected.txt` / `.docx` are the exact transcript,
`.clean.txt` / `.clean.docx` the clean copy, and `review.json` lists every
tracked change with its decision.

**Measured differently, because CER/WER cannot judge it.** The benchmark
transcripts keep the writers' own mistakes, so a correct fix *raises* WER
against them - a pass that scores perfectly is a pass that fixes nothing.
`scripts/evaluate_spellcheck.py` therefore judges each proposal on its own:
`--propose` writes `proposals.csv` with a verdict filled in only where the
reference settles it (an OCR misreading), and `--score` reads back the
hand-checked verdicts.

A proposal that replaces a misspelling with a *different real word* is
counted as **misleading**, not neutral: `countnes` → `counties` (the writer
meant "countries") reads as if it belonged there, which is harder for a reader
to catch than the misspelling it replaced. The first adjudication filed twelve
such cases as neutral; they are damage and are now counted as damage.

school_notebooks **val**, 451 lines, WikiText-103 LM
(`outputs/evaluation/spellcheck_school_val_20261210_v2/`):

| Run | Proposals | Fixed | Misleading | Correct words changed | Repaired an OCR misreading |
|---|---|---|---|---|---|
| over the reference transcripts | 74 | **64** | 10 | **0** | n/a |
| over v4's OCR output | 16 | 1 | 1 | **0** | 3 of 14 |

The honest headline is **74 proposals, 64 correct, 10 misleading** - precision
86%, not "0 harmful". The ten are `duate` ("undergraduate"), `trush`,
`importants` ("importance"), `rechon` ("reckon"), `countnes` ("countries"),
`healths`, `dvities`, `cloced` ("conclude"), `metails` ("metals") and `legaly`
("legally"). Against the references the clean copy scores 0.37% CER / 2.12%
WER - that number *is* the corrections, and it is the reason WER is not the
metric here.

**Can a threshold remove them? No.** `--rule-search` asks the adjudicated file
directly and writes `rule_search.json`. Suppressing a small gain where the edit
changes the word's ending removes 3 of the 10 and costs 5 of the 64; a gain
threshold high enough to remove all ten (12 nats) costs 39 of the 64. The one
zero-cost variant (an edit in the first two letters, below 9 nats) removes 2
with a 0.4-nat margin to the nearest real fix: noise from ten adjudicated
points, not a rule.

What did work carries no threshold at all, and is the hyphen rule's twin: a
word is left alone when **joining it to its neighbour makes a dictionary word**
(`manu factured` → manufactured, `Now adays` → nowadays). A word written with a
space in it is not a misspelling. That removed 2 of the 12 originally
adjudicated, at no cost to any of the 64, and the table above includes it. The
remaining ten are what the tracked-change UI is for: the exact transcript keeps
the writer's word, and a proposal has to be accepted before it appears
anywhere.

**`require_unseen` is what makes the zero.** Without it the same run changed
three correctly spelled words: the British `summarise`, the plural `pluses`
and `educations`. All three are in WikiText's vocabulary but outside the top
50k - where common misspellings also live (`teh` is rank 55k, `wich` 87k), so
a bigger lexicon trades one error for the other. Leaving seen words alone
costs one real fix (`alway` → `always`) and removes all three. The ablation is
`--allow-known-words`.

The verdicts in `proposals.csv` were adjudicated by Claude, not by a second
reader; the file is kept so they can be checked.

**Name protection** costs nothing on school_notebooks val (same CER and WER,
three fewer neutral edits): IELTS essays have few proper nouns. It earns its
place on the user's pages. At edit distance 2 with protection off,
`Conditions for Xenogamy :-` becomes `Conditions for Monogamy :-`, and `CSE`
is rewritten; with it on, `aditya`, `kiran`, `swordguy`, `Xenogamy`,
`Geitonogamy`, `Papaya` and `CSE` all survive. Protection is what makes the
feature safe to leave on for a reader who writes names the lexicon has never
seen.

### B3. Review interface (Tkinter, like Word)
Replace the plain "Corrected text" box with a review editor:
- **Three layers:** raw OCR (read-only), suggested text (auto-corrected,
  highlighted), final text (what the user accepts or edits). Raw and
  suggested can be toggled; final is the main view.
- **Highlights** (Tk `Text` tags):
  - green underline = auto-corrected word (tooltip: "was 'Scarborough', changed because…");
  - yellow background = low-confidence word, left unchanged;
  - red wavy-style underline = not in dictionary, no confident fix;
  - grey = user-edited word.
- **Click a highlighted word** to get a menu (like Word's right-click):
  suggestions (beam alternatives + dictionary), *Keep original*, *Edit…*,
  *Add to dictionary*, *Ignore*.
- **Linked image:** clicking a word or line highlights its box on the page
  and shows a zoomed crop of that line above the editor, so the user can
  compare it with the handwriting.
- **Toolbar:** *Next issue* / *Previous issue* (keyboard F8 / Shift+F8),
  *Accept all suggestions*, *Reject all suggestions*, and an issue counter
  ("5 suggestions, 3 doubtful words").
- The user can still type anywhere. Typed edits are tracked as user edits.

### B4. Data model and export
- Per line: raw text, tokens with confidence, suggestions (original,
  proposed, reason, source, confidence), and the user's decision (accepted /
  rejected / edited / ignored).
- **Review JSON:** everything above, so every change is auditable.
- **TXT:** raw and final.
- **DOCX:** final text. Optionally, a "review copy" that keeps highlights for
  changed and doubtful words.
- **Searchable PDF:** currently uses raw OCR. Decision needed: use the
  user-accepted final text at the same line positions (recommended, since
  it's what the user approved), and keep raw in the JSON.

### B5. Learning from the user (later)
Save each user-corrected line (crop image + final text) to
`data/user_corrections/` (gitignored, never mixed into IAM splits). With
enough samples, fine-tune a small adapter (LoRA) on the user's own handwriting
and measure it on a held-out part of their corrections.

---

### B3 status (2026-10-25): built on B1 flags
- `src/application/review.py`: pure review model (tested without Tk);
  `src/application/review_editor.py`: the Tk editor; wired into `tk_app.py`.
- Page OCR now calls `predict_with_confidence`, so every word carries its
  confidence and beam alternatives. Doubtful words (calibrated B1
  thresholds) are yellow. Click a highlight (or right-click any word) for the
  menu: alternatives, Keep original, Edit…, Add to dictionary
  (`data/user_dictionary.txt`), Ignore. The selected line's box is
  highlighted on the page and its crop is shown above the editor; clicking a box
  jumps to its line. F8 / Shift+F8 step through issues; issue counter;
  Accept all / Reject all; "Raw OCR" vs "Suggested text" read-only view.
- Typed changes inside a word are recorded as user edits (grey). Every
  decision and its history is written to `word_review` in the review JSON.
- Until B2 exists there are no automatic suggestions: "Accept all" keeps the
  remaining doubtful words as read, and "Reject all" has nothing to reject.
- Demo (old best_model): `image2.png` 6 lines, 1 doubtful word ("desar" for
  "Dear", 1% confidence, alternatives Gear / bear / Jean), but "font" →
  "rent" was *not* flagged. `image1.png` (medical notebook photo): 69
  doubtful words on 14 lines; the old model mostly fails on it. Screenshots:
  `outputs/debug/review_editor_image{1,2}_20261025.png`.

## Build order
1. A1–A5 heuristic line detection v2 + validation-page evaluation.
2. B1 per-word confidence (backend + tests), shown as yellow highlights only.
3. B3 review editor with highlights, click menu, linked image crop.
4. B2 auto-correct engine behind a toggle + the raw vs corrected evaluator.
5. B4 export changes. B5 later.
Each step: unit tests, a short demo on the user's sample letter, commit.
