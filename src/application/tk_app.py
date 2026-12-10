"""Tkinter review interface for the handwritten OCR MVP."""

from __future__ import annotations

import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from src.application.mvp_pipeline import (
    DocumentPage,
    LineRegion,
    _crop_region,
    OCRDocument,
    PresetRecognizer,
    RetryPreprocessing,
    apply_detected_lines,
    detect_page_lines,
    export_document,
    is_page_sized_region,
    load_document,
    preprocess_page,
    recognize_page,
    needs_straightening,
    retry_region,
    straighten_page,
    suspicion_flags,
    trim_region_box,
)
from src.application.review import CLEAN, EXACT, issue_summary, line_segments, load_user_dictionary
from src.application.review_editor import ReviewEditor
from src.application.spellcheck import SpellChecker
from src.config import APP_CHECKPOINT, APP_DECODER_CHOICES, APP_DEFAULT_DECODER, DECODERS, SPELLCHECK_LM
from src.inference.trocr_inference import TrOCRInference


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_PATH = APP_CHECKPOINT
# "Add to dictionary" words (names etc.); never flagged as doubtful again. data/ is gitignored.
USER_DICTIONARY_PATH = PROJECT_ROOT / "data" / "user_dictionary.txt"


class OCRReviewApp:
    """OCR review interface with automatic detection and manual box correction."""

    def __init__(
        self,
        root: tk.Tk,
        initial_image: str | None = None,
        checkpoint_path: str | Path = CHECKPOINT_PATH,
        decoder_name: str = APP_DEFAULT_DECODER,
    ) -> None:
        if decoder_name not in DECODERS:
            raise ValueError(f"Unknown decoder preset: {decoder_name}")
        self.root = root
        self.decoder_choices = list(APP_DECODER_CHOICES)
        if decoder_name not in self.decoder_choices:
            self.decoder_choices.insert(0, decoder_name)
        self.decoder_name = tk.StringVar(value=decoder_name)
        self.root.title("Intelligent OCR - Handwritten Document Review")
        self.root.geometry("1440x900")
        self.document: OCRDocument | None = None
        self.current_index = 0
        self.inference: TrOCRInference | None = None
        self.checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        self.page_photo: ImageTk.PhotoImage | None = None
        self.display_scale = 1.0
        self.zoom_factor = 1.0
        self.image_origin = (0.0, 0.0)
        self.selection_start: tuple[float, float] | None = None
        self.selection_rectangle: int | None = None
        self.selected_region_index: int | None = None
        self.editors: dict[int, ReviewEditor] = {}  # one review editor per recognized page
        self.user_dictionary_path = USER_DICTIONARY_PATH
        self.spellchecker: SpellChecker | None = None  # built on first recognition, if the LM is there
        self.spellcheck_enabled = tk.BooleanVar(value=True)
        self.clean_view = tk.BooleanVar(value=False)
        self.raw_view = tk.StringVar(value="raw")
        self.crop_photo: ImageTk.PhotoImage | None = None

        self._build_widgets()
        self.root.bind("<F8>", lambda _event: self._step_issue(1))
        self.root.bind("<Shift-F8>", lambda _event: self._step_issue(-1))
        if initial_image:
            self._open_path(Path(initial_image))

    def _build_widgets(self) -> None:
        toolbar = ttk.Frame(self.root, padding=8)
        toolbar.pack(fill=tk.X)

        ttk.Button(toolbar, text="Open JPG / PNG / PDF", command=self._choose_document).pack(side=tk.LEFT)
        self.previous_button = ttk.Button(toolbar, text="Previous page", command=lambda: self._change_page(-1))
        self.previous_button.pack(side=tk.LEFT, padx=(8, 0))
        self.next_button = ttk.Button(toolbar, text="Next page", command=lambda: self._change_page(1))
        self.next_button.pack(side=tk.LEFT, padx=(4, 0))
        ttk.Button(toolbar, text="Undo last line box", command=self._undo_region).pack(side=tk.LEFT, padx=(12, 0))
        ttk.Button(toolbar, text="Remove selected box", command=self._remove_selected_region).pack(side=tk.LEFT, padx=(4, 0))
        ttk.Button(toolbar, text="Clear page boxes", command=self._clear_regions).pack(side=tk.LEFT, padx=(4, 0))
        ttk.Button(toolbar, text="Straighten photo", command=self._straighten_page).pack(side=tk.LEFT, padx=(12, 0))
        ttk.Button(toolbar, text="Auto-detect lines and run OCR", command=self._auto_detect_and_run).pack(side=tk.LEFT, padx=(4, 0))
        ttk.Button(toolbar, text="Run OCR on page", command=self._run_page_ocr).pack(side=tk.LEFT, padx=(12, 0))
        ttk.Button(toolbar, text="Read whole image as one line", command=self._read_whole_image_as_line).pack(side=tk.LEFT, padx=(4, 0))
        ttk.Label(toolbar, text="Decoder:").pack(side=tk.LEFT, padx=(12, 2))
        ttk.Combobox(
            toolbar,
            textvariable=self.decoder_name,
            values=self.decoder_choices,
            state="readonly",
            width=38,
        ).pack(side=tk.LEFT)
        ttk.Button(toolbar, text="Export document", command=self._export).pack(side=tk.RIGHT)

        self.status = tk.StringVar(value="Open an image or PDF, then auto-detect lines or draw boxes manually.")
        ttk.Label(self.root, textvariable=self.status, padding=(10, 2)).pack(fill=tk.X)

        panes = ttk.Panedwindow(self.root, orient=tk.HORIZONTAL)
        panes.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        canvas_frame = ttk.Frame(panes)
        zoom_toolbar = ttk.Frame(canvas_frame, padding=(0, 0, 0, 4))
        zoom_toolbar.pack(fill=tk.X)
        ttk.Button(zoom_toolbar, text="Fit", command=self._fit_page).pack(side=tk.LEFT)
        ttk.Button(zoom_toolbar, text="−", width=3, command=lambda: self._zoom_page(1 / 1.25)).pack(side=tk.LEFT, padx=(4, 0))
        ttk.Button(zoom_toolbar, text="+", width=3, command=lambda: self._zoom_page(1.25)).pack(side=tk.LEFT, padx=(4, 0))
        self.zoom_label = tk.StringVar(value="Fit to window")
        ttk.Label(zoom_toolbar, textvariable=self.zoom_label).pack(side=tk.LEFT, padx=8)

        canvas_body = ttk.Frame(canvas_frame)
        canvas_body.pack(fill=tk.BOTH, expand=True)
        self.canvas = tk.Canvas(canvas_body, background="#d9d9d9", highlightthickness=0)
        horizontal_scroll = ttk.Scrollbar(canvas_body, orient=tk.HORIZONTAL, command=self.canvas.xview)
        vertical_scroll = ttk.Scrollbar(canvas_body, orient=tk.VERTICAL, command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=horizontal_scroll.set, yscrollcommand=vertical_scroll.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        vertical_scroll.grid(row=0, column=1, sticky="ns")
        horizontal_scroll.grid(row=1, column=0, sticky="ew")
        canvas_body.rowconfigure(0, weight=1)
        canvas_body.columnconfigure(0, weight=1)
        self.canvas.bind("<Configure>", lambda _event: self._render_page())
        self.canvas.bind("<ButtonPress-1>", self._start_region)
        self.canvas.bind("<B1-Motion>", self._update_region)
        self.canvas.bind("<ButtonRelease-1>", self._finish_region)
        ttk.Label(canvas_frame, text="Select a box to retry that line; draw new boxes in reading order.").pack(anchor=tk.W, pady=(4, 0))
        retry_toolbar = ttk.Frame(canvas_frame, padding=(0, 4, 0, 0))
        retry_toolbar.pack(fill=tk.X)
        self.selected_line_label = tk.StringVar(value="No line selected")
        ttk.Label(retry_toolbar, textvariable=self.selected_line_label).pack(side=tk.LEFT)
        ttk.Button(
            retry_toolbar,
            text="Retry (sharpen)",
            command=lambda: self._retry_selected("sharpened_grayscale"),
        ).pack(side=tk.RIGHT)
        ttk.Button(
            retry_toolbar,
            text="Retry (threshold)",
            command=lambda: self._retry_selected("threshold_170"),
        ).pack(side=tk.RIGHT, padx=(0, 4))
        panes.add(canvas_frame, weight=3)

        text_frame = ttk.Frame(panes, padding=(8, 0, 0, 0))
        panes.add(text_frame, weight=2)
        instructions_frame = ttk.LabelFrame(text_frame, text="Custom OCR instructions / preferences", padding=6)
        instructions_frame.pack(fill=tk.X, pady=(0, 8))
        self.instructions_text = tk.Text(instructions_frame, height=2, wrap=tk.WORD)
        self.instructions_text.pack(fill=tk.X)
        ttk.Label(
            instructions_frame,
            text="Saved with the review record only. TrOCR does not consume these instructions.",
            wraplength=450,
        ).pack(anchor=tk.W)
        raw_header = ttk.Frame(text_frame)
        raw_header.pack(fill=tk.X)
        ttk.Label(raw_header, text="Read-only:").pack(side=tk.LEFT)
        ttk.Radiobutton(raw_header, text="Raw OCR + retries", value="raw", variable=self.raw_view, command=self._refresh_raw_panel).pack(side=tk.LEFT, padx=(4, 0))
        ttk.Radiobutton(raw_header, text="Suggested text", value="suggested", variable=self.raw_view, command=self._refresh_raw_panel).pack(side=tk.LEFT, padx=(4, 0))
        raw_body = ttk.Frame(text_frame)
        raw_body.pack(fill=tk.X)
        self.raw_text = tk.Text(raw_body, height=5, wrap=tk.WORD, state=tk.DISABLED)
        raw_scroll = ttk.Scrollbar(raw_body, orient=tk.VERTICAL, command=self.raw_text.yview)
        self.raw_text.configure(yscrollcommand=raw_scroll.set)
        self.raw_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        raw_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        crop_frame = ttk.LabelFrame(text_frame, text="Selected line (compare with the text below)", padding=4)
        crop_frame.pack(fill=tk.X, pady=(8, 0))
        self.crop_canvas = tk.Canvas(crop_frame, height=80, background="#ffffff", highlightthickness=0)
        self.crop_canvas.pack(fill=tk.X)

        review_toolbar = ttk.Frame(text_frame, padding=(0, 6, 0, 2))
        review_toolbar.pack(fill=tk.X)
        ttk.Button(review_toolbar, text="< Previous issue", command=lambda: self._step_issue(-1)).pack(side=tk.LEFT)
        ttk.Button(review_toolbar, text="Next issue >", command=lambda: self._step_issue(1)).pack(side=tk.LEFT, padx=(4, 0))
        ttk.Button(review_toolbar, text="Accept all", command=self._accept_all).pack(side=tk.LEFT, padx=(12, 0))
        ttk.Button(review_toolbar, text="Reject all", command=self._reject_all).pack(side=tk.LEFT, padx=(4, 0))
        ttk.Checkbutton(review_toolbar, text="Clean copy", variable=self.clean_view,
                        command=self._toggle_view).pack(side=tk.LEFT, padx=(12, 0))
        self.issue_counter = tk.StringVar(value="")
        ttk.Label(review_toolbar, textvariable=self.issue_counter).pack(side=tk.RIGHT)

        ttk.Label(
            text_frame,
            text="Final text. Yellow = OCR unsure, green underline = misreading fix, "
            "purple = suspected writer spelling, grey = your change. 'Clean copy' shows the spelling fixes "
            "applied; unticked you see the exact transcript. Click a highlight (right-click any word) for "
            "options; F8 / Shift+F8 = next / previous issue.",
            wraplength=470,
        ).pack(anchor=tk.W)
        self.editor_area = ttk.Frame(text_frame)
        self.editor_area.pack(fill=tk.BOTH, expand=True)
        self.editor_placeholder = tk.Text(self.editor_area, height=10, wrap=tk.WORD, foreground="#777777")
        self.editor_placeholder.insert("1.0", "Run OCR on this page to review and correct its text here.")
        self.editor_placeholder.configure(state=tk.DISABLED)
        self.editor_placeholder.pack(fill=tk.BOTH, expand=True)
        self.review_hint = tk.StringVar(value="Auto-detected boxes are estimates. Review them and use manual boxes when needed.")
        ttk.Label(text_frame, textvariable=self.review_hint, wraplength=470, foreground="#33557a").pack(anchor=tk.W, pady=(4, 0))

    def _choose_document(self) -> None:
        filename = filedialog.askopenfilename(
            title="Choose a handwritten document",
            filetypes=[("Supported documents", "*.jpg *.jpeg *.png *.pdf"), ("All files", "*.*")],
        )
        if filename:
            self._open_path(Path(filename))

    def _open_path(self, path: Path) -> None:
        try:
            document = load_document(path)
        except (OSError, RuntimeError, ValueError) as error:
            messagebox.showerror("Could not open document", str(error))
            return
        self._save_editor_state()
        for editor in self.editors.values():
            editor.destroy()
        self.editors.clear()
        self.document = document
        self.current_index = 0
        self.selected_region_index = None
        self.instructions_text.delete("1.0", tk.END)
        self._show_page()

    @property
    def _current_page(self) -> DocumentPage | None:
        if self.document is None:
            return None
        return self.document.pages[self.current_index]

    def _save_editor_state(self) -> None:
        if self.document is not None:
            self.document.ocr_instructions = self.instructions_text.get("1.0", "end-1c").strip()
        page = self._current_page
        editor = self.editors.get(self.current_index)
        if page is not None and page.recognized and editor is not None:
            # Both transcripts, whichever view is on screen.
            page.corrected_text = editor.view_text(EXACT)
            page.clean_text = editor.view_text(CLEAN)

    def _show_page(self) -> None:
        self._save_editor_state()
        page = self._current_page
        self.selected_region_index = None
        self._render_page()
        self.instructions_text.delete("1.0", tk.END)
        self.instructions_text.insert("1.0", self.document.ocr_instructions if self.document else "")
        self._refresh_raw_panel()
        self._show_editor()
        self._show_line_crop(None)
        self._update_status()

    # ----- review editor (spec B3) -----
    def _show_editor(self) -> None:
        """Show the current page's review editor, creating it after OCR; hide the others."""
        page = self._current_page
        for editor in self.editors.values():
            editor.pack_forget()
        self.editor_placeholder.pack_forget()
        if page is None or not page.recognized:
            self.editor_placeholder.pack(fill=tk.BOTH, expand=True)
            self.issue_counter.set("")
            return
        editor = self.editors.get(self.current_index)
        if editor is None:
            editor = ReviewEditor(
                self.editor_area,
                page.editor_lines,
                page.review_words,
                user_dictionary_path=self.user_dictionary_path,
                view=CLEAN if self.clean_view.get() else EXACT,
                on_line_selected=self._select_line,
                on_change=self._on_review_change,
                on_hint=self.review_hint.set,
            )
            self.editors[self.current_index] = editor
        editor.pack(fill=tk.BOTH, expand=True)
        self._on_review_change()

    def _toggle_view(self) -> None:
        """Switch every open page between the exact transcript and the clean copy."""
        view = CLEAN if self.clean_view.get() else EXACT
        for editor in self.editors.values():
            editor.set_view(view)
        self.review_hint.set(
            "Clean copy: accepted and pending spelling fixes are applied. The exact transcript keeps the writer's spelling; both are exported."
            if view == CLEAN else
            "Exact transcript: every word as written, spelling mistakes included. Tick 'Clean copy' to see the spelling fixes."
        )
        self._on_review_change()

    def _spellchecker(self) -> SpellChecker | None:
        """The writer-spelling pass, built once. Without its LM the app simply runs without it."""
        if not self.spellcheck_enabled.get():
            return None
        if self.spellchecker is None:
            if not (SPELLCHECK_LM / "meta.json").is_file():
                self.spellcheck_enabled.set(False)
                self.review_hint.set(f"No language model at {SPELLCHECK_LM}; spelling check is off.")
                return None
            from src.lm.ngram import NGramLM

            self.spellchecker = SpellChecker(NGramLM(SPELLCHECK_LM))
        # Words added to the dictionary since the last page are protected too.
        self.spellchecker.user_dictionary = {word.lower() for word in load_user_dictionary(self.user_dictionary_path)}
        return self.spellchecker

    def _current_editor(self) -> ReviewEditor | None:
        page = self._current_page
        return self.editors.get(self.current_index) if page is not None and page.recognized else None

    def _on_review_change(self) -> None:
        page = self._current_page
        self.issue_counter.set(issue_summary(page.review_words) if page is not None and page.recognized else "")
        if self.raw_view.get() == "suggested":
            self._refresh_raw_panel()

    def _step_issue(self, step: int) -> None:
        editor = self._current_editor()
        if editor is None:
            self.status.set("Run OCR on this page first; then F8 / Shift+F8 move between doubtful words.")
            return
        editor.step_issue(step)
        editor.text.focus_set()

    def _accept_all(self) -> None:
        editor = self._current_editor()
        if editor is None:
            return
        count = editor.accept_all()
        self.review_hint.set(
            f"Accepted {count} item(s): suggestions applied, remaining doubtful words kept as read. "
            "Raw OCR is unchanged; every decision is saved in the review record."
        )

    def _reject_all(self) -> None:
        editor = self._current_editor()
        if editor is None:
            return
        count = editor.reject_all()
        self.review_hint.set(
            f"Rejected {count} suggestion(s); those words show the original OCR again. Doubtful words stay highlighted."
            if count else "No pending suggestions to reject (automatic suggestions arrive with B2). Doubtful words stay highlighted."
        )

    def _select_line(self, line: int | None) -> None:
        """Link the editor to the page: highlight the line's box and show its crop."""
        page = self._current_page
        if page is None or line is None or not 0 <= line < len(page.regions):
            return
        if line != self.selected_region_index:
            self.selected_region_index = line
            self._draw_regions()
            self._scroll_to_region(line)
        self._show_line_crop(line)

    def _scroll_to_region(self, index: int) -> None:
        page = self._current_page
        if page is None or self.zoom_factor <= 1.0:
            return
        x0, y0, _, _ = page.regions[index].bbox
        region = self.canvas.cget("scrollregion").split()
        if len(region) == 4 and float(region[2]) > 0 and float(region[3]) > 0:
            self.canvas.xview_moveto(max(0.0, (self.image_origin[0] + x0 * self.display_scale - 40) / float(region[2])))
            self.canvas.yview_moveto(max(0.0, (self.image_origin[1] + y0 * self.display_scale - 40) / float(region[3])))

    def _show_line_crop(self, line: int | None) -> None:
        self.crop_canvas.delete("all")
        page = self._current_page
        if page is None or line is None or not 0 <= line < len(page.regions):
            self.crop_photo = None
            self.crop_canvas.create_text(8, 40, anchor=tk.W, fill="#888888", text="Click a word or line in the text to see its handwriting here.")
            return
        try:
            crop = _crop_region(page, page.regions[line])
        except ValueError:
            return
        width = max(50, self.crop_canvas.winfo_width() - 8)
        scale = min(width / crop.width, 76 / crop.height)
        shown = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.Resampling.LANCZOS)
        self.crop_photo = ImageTk.PhotoImage(shown)
        self.crop_canvas.create_image(4, 40, image=self.crop_photo, anchor=tk.W)
        self.crop_canvas.create_text(width, 4, anchor=tk.NE, fill="#ec7a10", text=f"line {line + 1}")

    def _refresh_raw_panel(self) -> None:
        page = self._current_page
        content = ""
        if page is not None and page.recognized:
            content = self._format_suggested(page) if self.raw_view.get() == "suggested" else self._format_raw_review(page)
        self.raw_text.configure(state=tk.NORMAL)
        self.raw_text.delete("1.0", tk.END)
        self.raw_text.insert("1.0", content)
        self.raw_text.configure(state=tk.DISABLED)

    @staticmethod
    def _format_suggested(page: DocumentPage) -> str:
        """Raw OCR with every automatic suggestion applied (no user decisions)."""
        lines: list[str] = []
        for index, region in enumerate(page.regions):
            words = [word for word in page.review_words if word.line == index]
            text = "".join(
                segment if word is None else (word.suggestion.proposed if word.suggestion else word.raw)
                for segment, word in line_segments(region.raw_text, words)
            )
            lines.append(("\n" if region.paragraph_before else "") + text)
        has_suggestions = any(word.suggestion for word in page.review_words)
        note = "" if has_suggestions else "[No misreading suggestions on this page: B2 only proposes a word the recogniser was unsure of, so this equals the raw OCR. Suspected writer misspellings are shown in the editor instead, in purple.]\n\n"
        return note + "\n".join(lines)

    def _render_page(self) -> None:
        self.canvas.delete("all")
        page = self._current_page
        if page is None:
            self.page_photo = None
            self.canvas.configure(scrollregion=(0, 0, 1, 1))
            return

        canvas_width = max(1, self.canvas.winfo_width())
        canvas_height = max(1, self.canvas.winfo_height())
        fit_scale = min(
            max(1, canvas_width - 24) / page.image.width,
            max(1, canvas_height - 24) / page.image.height,
        )
        self.display_scale = max(0.05, fit_scale * self.zoom_factor)
        display_size = (
            max(1, round(page.image.width * self.display_scale)),
            max(1, round(page.image.height * self.display_scale)),
        )
        display_image = page.image.resize(display_size, Image.Resampling.LANCZOS)
        self.page_photo = ImageTk.PhotoImage(display_image)
        self.image_origin = (
            max(12, (canvas_width - display_size[0]) / 2),
            max(12, (canvas_height - display_size[1]) / 2),
        )
        self.canvas.configure(
            scrollregion=(
                0,
                0,
                max(canvas_width, self.image_origin[0] + display_size[0] + 12),
                max(canvas_height, self.image_origin[1] + display_size[1] + 12),
            )
        )
        self.canvas.create_image(*self.image_origin, image=self.page_photo, anchor=tk.NW, tags="page")
        self._draw_regions()
        self.zoom_label.set(f"{self.display_scale * 100:.0f}%")

    def _draw_regions(self) -> None:
        """Redraw only the line boxes (cheap; used when the selection changes)."""
        self.canvas.delete("region")
        page = self._current_page
        if page is None:
            return
        for index, region in enumerate(page.regions, start=1):
            x0, y0, x1, y1 = region.bbox
            screen_box = (
                self.image_origin[0] + x0 * self.display_scale,
                self.image_origin[1] + y0 * self.display_scale,
                self.image_origin[0] + x1 * self.display_scale,
                self.image_origin[1] + y1 * self.display_scale,
            )
            selected = index - 1 == self.selected_region_index
            color = "#ec7a10" if selected else "#148c45"
            self.canvas.create_rectangle(*screen_box, outline=color, width=3 if selected else 2, tags="region")
            self.canvas.create_text(
                screen_box[0] + 4,
                screen_box[1] + 4,
                text=str(index),
                anchor=tk.NW,
                fill=color,
                tags="region",
            )
        if self.selected_region_index is None or self.selected_region_index >= len(page.regions):
            self.selected_line_label.set("No line selected")
        else:
            self.selected_line_label.set(f"Selected line {self.selected_region_index + 1}")

    @staticmethod
    def _format_raw_review(page: DocumentPage) -> str:
        lines: list[str] = []
        for index, region in enumerate(page.regions, start=1):
            lines.append(f"Line {index} — ORIGINAL OCR:\n{region.raw_text or '[empty OCR output]'}")
            flags = suspicion_flags(region.raw_text)
            if flags:
                lines.extend(f"  REVIEW FLAG: {flag}" for flag in flags)
            for retry_index, retry in enumerate(region.retries, start=1):
                lines.append(f"  RETRY {retry_index} [{retry.preprocessing}]:\n  {retry.text or '[empty OCR output]'}")
                lines.extend(f"  RETRY REVIEW FLAG: {flag}" for flag in retry.suspicion_flags)
            lines.append("")
        return "\n".join(lines).rstrip()

    def _fit_page(self) -> None:
        self.zoom_factor = 1.0
        self._render_page()
        self.canvas.xview_moveto(0)
        self.canvas.yview_moveto(0)

    def _zoom_page(self, multiplier: float) -> None:
        self.zoom_factor = min(8.0, max(0.5, self.zoom_factor * multiplier))
        self._render_page()

    def _canvas_position(self, event: tk.Event) -> tuple[float, float]:
        return self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)

    def _region_at(self, canvas_x: float, canvas_y: float) -> int | None:
        page = self._current_page
        if page is None:
            return None
        image_x = (canvas_x - self.image_origin[0]) / self.display_scale
        image_y = (canvas_y - self.image_origin[1]) / self.display_scale
        for index in range(len(page.regions) - 1, -1, -1):
            x0, y0, x1, y1 = page.regions[index].bbox
            if x0 <= image_x <= x1 and y0 <= image_y <= y1:
                return index
        return None

    def _start_region(self, event: tk.Event) -> None:
        page = self._current_page
        if page is None or self.page_photo is None:
            return
        canvas_position = self._canvas_position(event)
        self.selected_region_index = self._region_at(*canvas_position)
        if self.selected_region_index is not None:
            self._draw_regions()
            editor = self._current_editor()
            if editor is not None:
                editor.focus_line(self.selected_region_index)
                self._show_line_crop(self.selected_region_index)
            return
        if page.recognized:
            return
        page_x = (canvas_position[0] - self.image_origin[0]) / self.display_scale
        page_y = (canvas_position[1] - self.image_origin[1]) / self.display_scale
        if not (0 <= page_x < page.image.width and 0 <= page_y < page.image.height):
            self.selection_start = None
            return
        self.selection_start = canvas_position
        self.selection_rectangle = self.canvas.create_rectangle(
            *canvas_position, *canvas_position, outline="#ec7a10", width=2
        )

    def _update_region(self, event: tk.Event) -> None:
        if self.selection_rectangle is not None and self.selection_start is not None:
            canvas_position = self._canvas_position(event)
            self.canvas.coords(
                self.selection_rectangle,
                self.selection_start[0],
                self.selection_start[1],
                canvas_position[0],
                canvas_position[1],
            )

    def _finish_region(self, event: tk.Event) -> None:
        page = self._current_page
        start = self.selection_start
        if page is None or start is None or self.selection_rectangle is None:
            return

        self.canvas.delete(self.selection_rectangle)
        self.selection_rectangle = None
        self.selection_start = None

        end = self._canvas_position(event)
        canvas_start = start
        origin_x, origin_y = self.image_origin
        image_box = (
            round((min(canvas_start[0], end[0]) - origin_x) / self.display_scale),
            round((min(canvas_start[1], end[1]) - origin_y) / self.display_scale),
            round((max(canvas_start[0], end[0]) - origin_x) / self.display_scale),
            round((max(canvas_start[1], end[1]) - origin_y) / self.display_scale),
        )
        x0, y0, x1, y1 = image_box
        image_box = (
            max(0, min(page.image.width, x0)),
            max(0, min(page.image.height, y0)),
            max(0, min(page.image.width, x1)),
            max(0, min(page.image.height, y1)),
        )
        if image_box[2] - image_box[0] < 5 or image_box[3] - image_box[1] < 5:
            self.status.set("Line box is too small; draw a larger rectangle.")
            return
        # A hand-drawn box is looser than any crop the recogniser was trained
        # on, so keep the writing plus a standard margin and drop the rest.
        drawn_box = image_box
        image_box = trim_region_box(page, image_box)
        candidate = LineRegion(image_box)
        if is_page_sized_region(page, candidate):
            self.status.set("That box is too large to be one line. Zoom in and draw separate boxes for each text line.")
            messagebox.showwarning(
                "Select individual text lines",
                "This box covers too much of the page to be a single line. Split it into one box per line.",
            )
            return
        page.regions.append(candidate)
        self.selected_region_index = len(page.regions) - 1
        self._render_page()
        self._update_status()
        drawn_height = drawn_box[3] - drawn_box[1]
        if drawn_height and (image_box[3] - image_box[1]) < drawn_height * 0.9:
            self.status.set(f"Line box {len(page.regions)} trimmed to the writing it contains.")

    def _change_page(self, direction: int) -> None:
        if self.document is None:
            return
        next_index = self.current_index + direction
        if not 0 <= next_index < len(self.document.pages):
            return
        self._save_editor_state()
        self.current_index = next_index
        self.selected_region_index = None
        self._show_page()

    def _undo_region(self) -> None:
        page = self._current_page
        if page is None or not page.regions:
            return
        if page.recognized:
            if not messagebox.askyesno(
                "Clear OCR for this page?",
                "Changing line boxes clears this page's OCR and manual corrections. Continue?",
            ):
                return
            self._reset_page(page)
        page.regions.pop()
        self._show_page()

    def _remove_selected_region(self) -> None:
        page = self._current_page
        index = self.selected_region_index
        if page is None or index is None or not 0 <= index < len(page.regions):
            messagebox.showinfo("Select a line", "Click a line box before removing it.")
            return
        if page.recognized:
            if not messagebox.askyesno(
                "Clear OCR for this page?",
                "Changing line boxes clears this page's OCR and manual corrections. Continue?",
            ):
                return
            self._reset_page(page)
        page.regions.pop(index)
        self.selected_region_index = None
        self._show_page()

    def _clear_regions(self) -> None:
        page = self._current_page
        if page is None:
            return
        if page.recognized:
            if not messagebox.askyesno(
                "Clear OCR for this page?",
                "Clearing line boxes also clears this page's OCR and manual corrections. Continue?",
            ):
                return
            self._reset_page(page)
        page.regions.clear()
        self.selected_region_index = None
        self._show_page()

    def _reset_page(self, page: DocumentPage) -> None:
        page.recognized = False
        page.corrected_text = ""
        page.clean_text = ""
        page.review_words = []
        editor = self.editors.pop(self.current_index, None)
        if editor is not None:
            editor.destroy()
        for region in page.regions:
            region.raw_text = ""
            region.confidence = None
            region.retries.clear()

    def _straighten_page(self) -> None:
        """Deskew and dewarp the current photo page; only before boxes or OCR exist."""
        page = self._current_page
        if page is None:
            messagebox.showinfo("No document", "Open a JPG, PNG, or PDF first.")
            return
        if page.recognized or page.regions:
            messagebox.showinfo(
                "Straighten before drawing boxes",
                "Straightening changes the page image, so it is only available before line boxes or OCR. "
                "Use Clear page boxes first; pages with raw OCR cannot be straightened.",
            )
            return
        self.root.configure(cursor="watch")
        self.root.update_idletasks()
        try:
            rectification = straighten_page(page)
        except (OSError, ValueError) as error:
            messagebox.showerror("Could not straighten the photo", str(error))
            return
        finally:
            self.root.configure(cursor="")
        self._show_page()
        shift = float(abs(rectification.dewarp_offsets).max()) / rectification.scale
        self.status.set(
            f"Page straightened: rotated {rectification.angle:.2f} degrees, curvature corrected by up to {shift:.0f} px. "
            "OCR and export use the straightened image."
        )

    def _auto_detect_and_run(self) -> None:
        page = self._current_page
        if page is None:
            messagebox.showinfo("No document", "Open a JPG, PNG, or PDF first.")
            return
        if page.recognized:
            messagebox.showinfo(
                "Raw OCR is preserved",
                "This page already has immutable raw OCR. Export it or select a line for a retry.",
            )
            return
        if page.regions and not messagebox.askyesno(
            "Replace current line boxes?",
            "Automatic detection will replace the line boxes currently drawn for this page. Continue?",
        ):
            return
        detection = detect_page_lines(page)
        if needs_straightening(detection) and messagebox.askyesno(
            "Straighten the photo first?",
            f"The page is tilted {detection.skew_degrees:+.1f} degrees and its lines bend by up to "
            f"{detection.curvature_lines:.1f} line spacings. Line boxes are rectangles, so they fit "
            "much better on a straightened page.\n\nStraighten the photo now (recommended)? "
            "OCR and export will then use the straightened image.",
        ):
            page.regions = []  # the user already agreed to replace any boxes
            try:
                straighten_page(page)
            except (OSError, ValueError) as error:
                messagebox.showerror("Could not straighten the photo", str(error))
                return
            self._show_page()
            detection = detect_page_lines(page)
        warning_text = "".join(f"\n\nNote: {warning}" for warning in detection.warnings)
        if not detection.boxes:
            messagebox.showwarning(
                "Automatic line detection found no lines",
                f"{detection.message}{warning_text}\n\nPlease draw the text lines manually, then use Run OCR on page.",
            )
            self.status.set("Automatic line detection found no lines; manual line selection is available.")
            return
        apply_detected_lines(page, detection)
        self.selected_region_index = None
        self._show_page()
        if detection.confidence < 0.8:
            # Keep the boxes so the user can fix them, but do not offer to run OCR yet.
            messagebox.showwarning(
                "Detected lines need review",
                f"{detection.message}\nEstimated confidence: {detection.confidence:.0%}.\n\n"
                "Remove, redraw or add boxes where needed, then use Run OCR on page. "
                "For a tilted or curved phone photo: Clear page boxes, Straighten photo, then detect again."
                + warning_text,
            )
            self.status.set(f"Detected lines need review (confidence {detection.confidence:.0%}).")
            return
        self.status.set(f"{detection.message} Confidence estimate: {detection.confidence:.0%}.")
        if messagebox.askyesno(
            "Review detected lines",
            f"{detection.message}\nEstimated confidence: {detection.confidence:.0%}.\n\n"
            "Run OCR now? Choose No to inspect or correct the boxes first." + warning_text,
        ):
            self._run_page_ocr()

    def _run_page_ocr(self) -> None:
        page = self._current_page
        if page is None:
            messagebox.showinfo("No document", "Open a JPG, PNG, or PDF first.")
            return
        self._save_editor_state()
        if page.recognized:
            messagebox.showinfo(
                "Raw OCR is preserved",
                "This page already has its original OCR. Select a line and use one of the retry buttons instead.",
            )
            return
        if not page.regions:
            messagebox.showerror("No line boxes", "Draw one box around each text line before running OCR.")
            return
        if not self._ensure_inference():
            return

        self.root.configure(cursor="watch")
        self.root.update_idletasks()
        start = time.perf_counter()
        try:
            recognize_page(page, self._recognizer(), load_user_dictionary(self.user_dictionary_path),
                           spellchecker=self._spellchecker())
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            messagebox.showerror("OCR failed", str(error))
            return
        finally:
            self.root.configure(cursor="")

        elapsed = time.perf_counter() - start
        self._show_page()
        flagged_lines = sum(bool(suspicion_flags(region.raw_text)) for region in page.regions)
        self.status.set(
            f"Page {page.page_number}: {len(page.regions)} lines, "
            f"{elapsed:.1f}s on {self.inference.device} with {self.decoder_name.get()}; "
            f"{flagged_lines} line(s) flagged for review; {issue_summary(page.review_words)}. Press F8 to review."
        )

    def _ensure_inference(self) -> bool:
        """Load the local checkpoint once; report a missing checkpoint or load error."""
        if self.inference is not None:
            return True
        if not (self.checkpoint_path / "config.json").is_file():
            messagebox.showerror(
                "TrOCR checkpoint not found",
                f"Expected a local TrOCR checkpoint here:\n{self.checkpoint_path}",
            )
            return False
        self.root.configure(cursor="watch")
        self.root.update_idletasks()
        try:
            self.inference = TrOCRInference(self.checkpoint_path, local_files_only=True)
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            messagebox.showerror("Could not load the OCR model", str(error))
            return False
        finally:
            self.root.configure(cursor="")
        return True

    def _recognizer(self) -> PresetRecognizer:
        """Bind the loaded model to the decoder currently selected in the toolbar."""
        return PresetRecognizer(self.inference, DECODERS[self.decoder_name.get()])

    def _read_whole_image_as_line(self) -> None:
        """Quick test: treat the whole current page image as one text line."""
        page = self._current_page
        if page is None:
            messagebox.showinfo("No document", "Open a JPG, PNG, or PDF first.")
            return
        if not self._ensure_inference():
            return
        self.root.configure(cursor="watch")
        self.root.update_idletasks()
        start = time.perf_counter()
        try:
            text = self._recognizer().predict_image(preprocess_page(page.image))
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            messagebox.showerror("OCR failed", str(error))
            return
        finally:
            self.root.configure(cursor="")
        elapsed = time.perf_counter() - start
        note = ""
        if page.image.width < page.image.height * 2:
            note = (
                "This image is not wide like a single text line. The model reads one line "
                "at a time, so crop to one line or use line boxes for full pages.\n\n"
            )
        self._show_quick_result(
            f"Whole image as one line — {self.decoder_name.get()} — {elapsed:.1f}s on {self.inference.device}",
            note + (text or "(empty output)"),
        )
        self.status.set(
            "Quick one-line read complete. It is not stored on the page and is not exported."
        )

    def _show_quick_result(self, title: str, body: str) -> None:
        window = tk.Toplevel(self.root)
        window.title("Quick OCR result")
        window.geometry("760x220")
        ttk.Label(window, text=title, padding=(10, 8)).pack(anchor=tk.W)
        text = tk.Text(window, height=6, wrap=tk.WORD, font=("Segoe UI", 13))
        text.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        text.insert("1.0", body)
        ttk.Button(window, text="Close", command=window.destroy).pack(pady=(0, 10))

    def _retry_selected(self, method: RetryPreprocessing) -> None:
        page = self._current_page
        index = self.selected_region_index
        if page is None or index is None or index >= len(page.regions):
            messagebox.showinfo("Select a line", "Click a line box on the page before retrying OCR.")
            return
        if not page.recognized:
            messagebox.showinfo("Run original OCR first", "Run OCR on the page before retrying an individual line.")
            return
        if self.inference is None:
            messagebox.showerror("OCR model unavailable", "The original TrOCR model is not loaded. Run page OCR first.")
            return

        self.root.configure(cursor="watch")
        self.root.update_idletasks()
        start = time.perf_counter()
        try:
            result = retry_region(page, index, self._recognizer(), method)
        except (ImportError, OSError, RuntimeError, ValueError, IndexError) as error:
            messagebox.showerror("OCR retry failed", str(error))
            return
        finally:
            self.root.configure(cursor="")

        elapsed = time.perf_counter() - start
        self.raw_view.set("raw")
        self._refresh_raw_panel()
        self.status.set(
            f"Line {index + 1} retry ({result.preprocessing}) complete in {elapsed:.1f}s; "
            "original and corrected text were preserved."
        )

    def _export(self) -> None:
        if self.document is None:
            messagebox.showinfo("No document", "Open a JPG, PNG, or PDF first.")
            return
        self._save_editor_state()
        output_parent = filedialog.askdirectory(title="Choose an output folder")
        if not output_parent:
            return
        try:
            output_dir = export_document(self.document, output_parent)
        except (OSError, RuntimeError, ValueError) as error:
            messagebox.showerror("Export failed", str(error))
            return
        messagebox.showinfo(
            "Export complete",
            f"Files saved to:\n{output_dir}\n\n"
            "'.corrected.txt' / '.docx' are the exact transcript; "
            "'.clean.txt' / '.clean.docx' are the clean copy with the accepted spelling fixes.",
        )

    def _update_status(self) -> None:
        page = self._current_page
        if page is None or self.document is None:
            self.status.set("Open an image or PDF, then auto-detect lines or draw boxes manually.")
            return
        state = "OCR complete" if page.recognized else "draw line boxes in reading order"
        oversized = sum(is_page_sized_region(page, region) for region in page.regions)
        self.status.set(
            f"{self.document.source_path.name} — page {self.current_index + 1}/{len(self.document.pages)}; "
            f"{len(page.regions)} line boxes; {state}."
            + (f" {oversized} oversized box(es) need correction." if oversized else "")
        )
