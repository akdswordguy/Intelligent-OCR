# Product plan: Intelligent OCR for everyone, on a zero budget

Written 2026-10-25. Goal: anyone can **photograph handwritten pages and get
a clean PDF/Word document**, with reading errors *and* the writer's own
mistakes fixed, while every change stays visible and reversible. Constraint:
**no server and no money**, only free resources.

---

## 1. The key decision: run everything on the user's device

Free server hosting for ML apps has mostly disappeared (checked Oct 2026):
- Hugging Face Spaces: according to user reports from July–Sept 2026 (no
  official announcement), new free accounts can no longer host Gradio/Docker
  apps on free CPU. **Static HTML Spaces are still free.** ZeroGPU gives free
  accounts about 5 GPU-minutes a day: a demo, not a product.
- Free GPU notebooks (Kaggle, about 30 h/week reported, 12 h sessions; Colab
  free, limited) are fine for **training**, but they can't serve users.

So the product should be a **static web app (PWA) that runs the models
inside the browser** (WebGPU, with WebAssembly as a fallback):
- **Costs nothing to host:** static files on GitHub Pages or a static
  Hugging Face Space. Model files live on the Hugging Face Hub (free public repos).
- **Works on phones** with the camera, and can be "installed" from the
  browser. It works offline after the first load.
- **Private by design:** documents never leave the device. This is a real
  selling point against Google/Microsoft, and it means no data-protection
  burden for you.
- Proven route: `transformers.js` already runs TrOCR in the browser
  (`Xenova/trocr-small-handwritten`, `image-to-text` pipeline).

Keep the **Python desktop app** as the reference implementation and the
power-user version (GPU, larger model). It can be shipped as a Windows
installer on GitHub Releases.

### Model size is the main engineering problem
- TrOCR-base (334M parameters) is about 1.3 GB in fp32. 8-bit quantization
  brings it to roughly a quarter of that: fine on a laptop, too heavy for most phones.
- TrOCR-small (62M) is small enough for phones once quantized.
- **Plan:** keep training **base** for the best quality (the teacher). Train a
  **small** model for the web (fine-tune on IAM, then distill from base on
  extra unlabelled text-line images). Offer "Fast" (small) and "Accurate"
  (base, desktop browsers with WebGPU) modes. Measure size, speed per line
  and CER/WER for each: never assume.

---

## 2. Licences: check before calling it a product

- **IAM dataset:** free for **non-commercial research** only. A model trained
  on IAM is fine for a free, non-commercial, open-source tool and for
  coursework. For anything commercial (paid app, ads, a company), you need
  training data you're allowed to use commercially: your own collected and
  consented data, or commercially licensed datasets.
- **GitHub Pages** forbids use as hosting for a business or commercial SaaS.
  Fine for a free, open-source tool.
- **Third-party models:** check each licence before shipping it (TrOCR: MIT;
  Kraken: Apache-2.0; some line or layout detectors restrict commercial
  use of their weights).
- **Recommendation:** launch as a **free, open-source, non-commercial** tool.
  That fits every free resource above.

---

## 3. What "fixes itself" should mean

There are two very different kinds of error in the output:

| Error | Example | Fix | Risk |
|---|---|---|---|
| **Reading error** (OCR) | "wondworking" for "woodworking" | OCR confidence + beam alternatives + dictionary + context LM | Low, if confident words are protected |
| **Writer's own mistake** | "recieve", "their going" | spell check; grammar correction model | **Higher:** grammar models can rewrite meaning |

Rules for the product:
1. **Auto-apply** only high-confidence spelling fixes, shown as green tracked
   changes. Grammar fixes are **suggestions** the user clicks to accept,
   like Word.
2. Never change names, numbers, dates, or words in the user's dictionary.
3. **Offer two outputs:** *exact transcript* (what was written, mistakes
   included) and *clean copy* (accepted corrections applied). Students
   writing notes want the clean copy; someone archiving a letter may want the exact one.
4. **Prove every correction layer on validation data**, including how often
   it turns a correct word into a wrong one.

Free, on-device tools for this: a frequency dictionary + SymSpell-style
lookup (a few MB), a small n-gram or tiny causal LM for context, and an
optional small grammar model (T5-small grammar-correction models exist in
ONNX form for transformers.js). Measure their size and accuracy before using them.

---

## 4. Real-world handwriting: the hard cases

| Case | What to do | Data needed |
|---|---|---|
| **Crossed-out words** (strike-throughs, scribbles) | Detect crossed-out words and drop them from the clean copy; show them struck through in review. Train the recognizer to output a marker token for crossed-out text, or add a small classifier for crossed-out word crops. | Synthetic strikes drawn on IAM words to start. Research (RMIT thesis) found **synthetic alone transfers poorly to real cross-outs**, so collect real samples and mix clean and messy data 1:1 with pretrained weights. |
| **Overwriting** (letter written over another) | Can't be reliably resolved: mark it low-confidence and let the user pick. Later: prefer the darker or top stroke. | Real samples |
| **Insertions** (caret ^ with words above the line) | Detect small text between lines next to a caret, then suggest inserting it at the caret. Start as a highlighted suggestion. | Real samples |
| **Slanted, curved, wavy lines; text not on the lines** | Straightening (done); a trained line detector that follows curved baselines (Kraken-style) | IAM + user pages |
| **Margin notes, boxes, arrows, multiple columns** | Layout step: find text regions vs drawings, detect lines per region, then put them in reading order. Drawings go into the PDF as images. | User pages with region labels |
| **Mixed print + handwriting** (forms, worksheets) | Classify each region as print or handwriting; use a printed-text OCR (e.g. Tesseract.js) for print. | Forms |
| **Bad photos** (blur, shadow, low resolution, page at an angle) | Capture assistant: detect page edges + correct perspective, remove shadows, check blur and resolution, and ask to **retake** before OCR | - |
| **Very short lines, single words** | Pad the crop (done) | - |
| Not in v1: other languages, maths, tables | State the limits clearly in the app | - |

**Building a "messy handwriting" dataset is the real moat.** Ask friends and
classmates to write a fixed set of paragraphs, including deliberate
cross-outs, insertions and corrections, then photograph them with a phone.
Get written consent. Label them in the review editor itself. Keep a
held-out portion untouched for testing.

---

## 5. Architecture

```
Camera / file
  → Capture assistant: page edges, perspective, shadow, blur/res check
  → Layout: text regions vs drawings, print vs handwriting, reading order
  → Line detection: per region; v3 heuristic now, trained detector later
  → Crossed-out / insertion detection
  → OCR per line: TrOCR small (web) / base (desktop); confidence + alternatives
  → Correction: OCR fixes (auto, high-confidence) + writer-mistake suggestions
  → Review editor: highlights, accept/reject, linked crops, user dictionary
  → Export: searchable PDF (photo + text layer), clean typed PDF, DOCX, TXT, review JSON
```

- **Web stack:** plain HTML/JS or a light framework; `transformers.js` /
  `onnxruntime-web` for models; OpenCV.js for image steps; `pdf-lib` for PDFs
  in the browser; IndexedDB for caching models and saving drafts on the device.
- **One source of truth for quality:** the Python evaluators stay the
  reference. Export each model to ONNX and check that the browser output
  matches Python on a fixed set of lines before shipping.

---

## 6. Free resources

| Need | Free option | Limits / notes |
|---|---|---|
| Training | Your 8 GB GPU; Kaggle notebooks; Colab free | Kaggle ~30 h/week reported, 12 h sessions |
| Model hosting | Hugging Face Hub (public model repos) | Free |
| App hosting | GitHub Pages, or a static HF Space | Pages: 1 GB site, ~100 GB/month bandwidth, no commercial SaaS |
| Desktop downloads | GitHub Releases | |
| CI / tests | GitHub Actions (free for public repos) | |
| Feedback / bugs | GitHub Issues, a Google Form | |
| Demo for reviewers | HF ZeroGPU Space | ~5 GPU-min/day on free accounts; demo only |

Free tiers change without notice. Re-check before each launch step.

---

## 7. Roadmap

| Stage | What | Rough time (student pace) |
|---|---|---|
| **0. Engine** (now) | Phase 2 retrain, B3 review editor, held-out line-detection test | 1–2 weeks |
| **1. Small model** | ONNX export + quantization of base; train/distill TrOCR-small; benchmark size/speed/CER on laptop and phone | 1–2 weeks |
| **2. Web app MVP** | Capture assistant, line detection in JS (or as an ONNX model), in-browser OCR, review editor in HTML, PDF/DOCX export, offline caching. Host on GitHub Pages. | 3–5 weeks |
| **3. Corrections** | Spelling + context LM (auto, high-confidence), grammar suggestions, user dictionary, exact vs clean output | 2–3 weeks |
| **4. Messy handwriting** | Collect consented dataset; crossed-out detection, insertions, layout regions, trained line detector | 4–8 weeks, ongoing |
| **5. Beta** | 10–20 real users, feedback form, fix the top failures, publish v1 | 2–3 weeks |

**Launch criteria for v1:** on the held-out set of real phone photos (not
IAM), at most about 1 wrong word in 15 after review suggestions, a page
processed in under about 10 s on a mid-range laptop, and the app works
offline after first load.
