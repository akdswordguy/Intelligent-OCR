---
license: other
license_name: iam-non-commercial-research
license_link: https://fki.tic.heia-fr.ch/databases/iam-handwriting-database
language:
  - en
library_name: transformers
pipeline_tag: image-to-text
tags:
  - trocr
  - handwriting
  - ocr
  - non-commercial
base_model: microsoft/trocr-base-stage1
---

# Intelligent OCR — handwriting model (v5)

A TrOCR model fine-tuned to read **handwritten English lines**, and the word
trigram language model the companion app's correction passes share. Together
they are the two assets the app downloads on first run.

## Licence and permitted use — read this first

This model is fine-tuned on the **IAM Handwriting Database**, which is
distributed for **non-commercial research use only**. Those terms travel with
the weights:

- **Permitted:** research, study, teaching, personal use.
- **Not permitted:** commercial use of any kind, or redistribution as part of a
  product.

The *code* of the project is MIT-licensed and carries no such restriction. The
weights are not the code. If you build on this, train your own checkpoint from
data you are licensed for.

**This repository holds weights only.** It contains the fine-tuned checkpoint
and the word trigram language model, and nothing else: no IAM data, no training
images, no transcripts. The IAM Handwriting Database is **not** redistributed
here and is not ours to redistribute — obtain it from its own maintainers,
under their terms, if you need it.

## What it is

- **Base model:** `microsoft/trocr-base-stage1`. Deliberately **not**
  `trocr-base-handwritten`, which had already been fine-tuned on IAM — an IAM
  score from it would mean nothing.
- **Input:** one cropped line of handwriting. Not a page: line detection is the
  app's job.
- **Decoding:** 4-beam search with special tokens suppressed
  (`beam4_suppress`). Greedy was measured and rejected — 1.8x faster and
  clearly worse.
- **Training data:** IAM train (writer-independent split) 55%, GNHK train 20%,
  school_notebooks_EN train 10%, synthetic lines 15%; 8 epochs,
  17,000 lines an epoch, LR 5e-6, photo augmentation p=0.2 per transform,
  initialised from an earlier IAM-only checkpoint of the same project.

## How well it reads

Measured on sealed test splits, read **once**, never used to choose anything.
Case-insensitive, whitespace collapsed; strict (case-sensitive) in brackets.

| Split | Lines | CER | WER |
| --- | --- | --- | --- |
| IAM test | 1,925 | **3.37%** (3.53%) | **9.27%** (9.80%) |
| school_notebooks_EN test | 505 | 10.78% (11.04%) | 21.33% (22.60%) |

**Quote a range, not one number.** school_notebooks_EN has only 12 writers,
split 6 train / 3 val / 3 test, so each figure averages three people. Per-writer
CER over the six held-out writers runs **5.75% to 14.72%** — a 2.6x spread,
wider than the gap between the splits. On unseen school handwriting, expect
**~6–11% CER and ~17–21% WER**. A new writer can fall outside it.

## Limits worth knowing

- **IAM measures the recogniser, not a product.** IAM lines are clean, well-lit,
  pre-cropped scans. On a phone photo of a real notebook page the app reaches
  about 40% CER end to end — and about 21% on line boxes known to be correct,
  so **roughly half of that error is line segmentation, not reading**.
- **Handwriting only.** Printed text is read, and read badly.
- **Lines, in reading order.** Columns, tables, marginalia and diagrams come out
  as lines of text.
- **Known artefact:** this checkpoint sometimes inserts a space inside a word
  (`aswell` → `as well`, `CSE` → `C B E C`). It has the best CER and the worst
  WER of the project's three checkpoints for that reason alone.
- **English only.**

## Citation of the data sources

IAM: Marti & Bunke, *The IAM-database: an English sentence database for offline
handwriting recognition*, IJDAR 2002. GNHK: Lee, Chung & Lee, *GNHK: A Dataset
for English Handwriting in the Wild*, ICDAR 2021, CC BY 4.0.
school_notebooks_EN: `ai-forever`, MIT. WikiText-103 (language model only):
CC BY-SA 3.0.
