# Handwritten OCR MVP

## Run locally

Use the existing protected `.venv`; the MVP does not modify the TrOCR checkpoint or IAM files.

```powershell
.\.venv\Scripts\python.exe scripts\run_ocr_app.py
```

To open a sample image at startup:

```powershell
.\.venv\Scripts\python.exe scripts\run_ocr_app.py --image "data\raw\iam\archive\data\001\a01-000x.png"
```

The application requires the already-installed TrOCR stack, Pillow, Tkinter, and
the separately declared PDF dependency in `requirements-mvp.txt`.

## Page review workflow

Automatic line detection is available using a lightweight image-projection
heuristic. It does not load the Docling Layout Heron model: that existing model
detects page objects rather than handwritten text lines. Treat detected boxes
as estimates and use the remove/draw controls to correct them before OCR.

1. Open one JPG, PNG, or PDF. PDF pages are rendered at 150 DPI; source PDF pages
   are retained as the background of the searchable-PDF export.
2. Choose **Auto-detect lines and run OCR** to estimate individual handwritten
   line boxes. The detector uses image projections and does not load a separate
   model. Review its boxes in the page view; confirm to run OCR immediately, or
   decline and correct/draw boxes before choosing **Run OCR on page**. Larger
   vertical gaps are retained as paragraph breaks where the image supports that
   estimate. Empty or low-confidence results explain why and direct you to
   manual selection. Use **Fit**, **+**, and zoom controls to inspect the page.
   Clicking a box selects that line; remove selected boxes or draw replacements
   as needed. Manual selection remains available on every unrecognized page.
3. OCR passes each line crop separately to TrOCR using `APP_CHECKPOINT` from
   `src/config.py` (currently `outputs/checkpoints/stage1_v2_20261025/best_model`,
   decoder `beam4_suppress`).
4. Review suspicious symbols and nonalphabetic output flags against the image.
   Select a line and optionally retry it with sharpening or thresholding. Retry
   output is labeled separately and never replaces the original OCR or corrected
   text.
5. Compare the immutable raw OCR column with the editable corrected column.
   Edits are manual; use `[[?uncertain text?]]` to keep an uncertain span marked.
6. The custom-instructions field is stored in review JSON only. TrOCR does not
   consume it, and it does not affect image processing or recognition.
7. Repeat for every page and export to a new folder. Existing output folders are
   never overwritten.

The searchable PDF uses the raw OCR line text at its selected page coordinates.
Corrected text and the edit/uncertainty record are exported separately; editing
text does not silently move PDF text to a guessed location.

## Decoder and quick one-line test

The app decodes with a named preset from `src/config.py` (default:
`APP_DEFAULT_DECODER`, provisional until the Phase 1 full-validation run).
This avoids the `<s>`-loop that made about a quarter of lines come back empty.
Switch presets with the **Decoder** drop-down in the toolbar; the choice
applies to the next OCR run or line retry. Start with a specific preset:

```powershell
.\.venv\Scripts\python.exe scripts\run_ocr_app.py --decoder beam4_penalty_norepeat3
```

**Read whole image as one line** runs OCR on the entire opened image as a single
line, for testing a photo or scan already cropped to one line of handwriting.
The result opens in a separate window. It is not stored on the page and is not exported.

## Manual verification commands

Run these yourself from the project root when ready:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_line_detection.py"
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_mvp_document_pipeline.py"
.\.venv\Scripts\python.exe scripts\run_ocr_app.py --image "data\raw\iam\archive\data\001\a01-000x.png"
```

The first two commands run unit tests. The last opens the desktop app and only
loads the local TrOCR checkpoint after you choose an OCR action.

## Manual test plan (do not run without explicit authorization)

### One image first

1. Start the app with the sample-image command above.
2. Draw boxes around the page's text lines in reading order; verify each box and
   line count on screen.
3. Run OCR for the page. Confirm the raw text is shown separately and is not
   editable.
4. Make a small, known manual edit in corrected text and add one uncertainty
   marker. Export to a new empty folder.
5. Confirm separate raw and corrected TXT files, an editable DOCX, a searchable
   PDF with the page image intact, and a JSON review file recording the change
   and uncertainty. Search for raw OCR text in the PDF.

### Then a multipage PDF

1. Open a small multipage PDF; confirm page count and page navigation.
2. On every page, manually box lines, run OCR, and review the raw/corrected
   columns. Do not export until all pages have been processed.
3. Export to a new folder. Verify all page backgrounds and searchable raw text
   are present, the DOCX retains page breaks, and review JSON records each page.

No script, OCR inference, evaluation, or test has been run as part of preparing
this MVP.
