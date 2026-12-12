"""Reading lines in a child process, with no Qt in it.

The packaged app crashed with ``0xc0000374`` - Windows heap corruption - inside
the first inference of a page, on the worker thread, in the real window. The
same executable reads the same page cleanly with no display, so the fault needs
both torch and a live Qt GUI in one process; past that, the mechanism was never
pinned down. A native heap fault cannot be caught, and corruption that is only
*detected* during inference may have been done at any earlier moment, so there
is nothing to handle and nothing to retry.

So the two are separated. This module is the half that imports torch, and it
must never import PySide6, directly or through ``src.app_qt.main_window``;
``tests/test_infer_child.py`` runs it in a bare interpreter and fails if Qt
appears in ``sys.modules``. The GUI keeps the window, the boxes and the review;
if this process dies, the GUI reports it and stays up.

It is reached by re-running the application executable, which in a frozen build
is the app itself and so already has torch and the model cache:

    IntelligentOCR.exe --infer <straightened page.png> <out.json> --boxes <boxes.json>

Two ways in, one body:

* ``--infer`` reads one page and exits. Simple, scriptable, and what the build
  gate drives.
* ``--infer-server`` serves one request per line of stdin and keeps the model
  loaded. The app uses this, because loading the checkpoint takes about 25
  seconds and paying that per page - and per single-line re-read - would be a
  worse app than the one that crashed. Its requests carry **crops**, already
  cut and preprocessed by the parent, so the page itself never crosses the
  boundary and the existing reading code upstream is unchanged.

Progress goes to stdout as ``progress <done> <total>`` lines, so the window can
keep counting lines; everything else it has to say goes to stderr, which the
parent captures and logs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

#: Printed by the server when it is ready for requests, so the parent does not
#: have to guess when the model has finished loading.
READY = "ready"


def _say(line: str) -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


class LineReader:
    """The model, loaded once. Reads crops; knows nothing about pages."""

    def __init__(self) -> None:
        import torch

        from src.app_qt import model_store
        from src.app_qt.diagnostics import LOGGER
        from src.application.mvp_pipeline import PresetRecognizer
        from src.config import APP_DEFAULT_DECODER, DECODERS
        from src.inference.trocr_inference import TrOCRInference

        # Threads are deliberately left alone here. This process has no Qt in
        # it, so there is nothing to protect by pinning them, and pinning costs
        # six times the speed on CPU - see src/app_qt/runtime.py.
        LOGGER.info("reading with %s torch threads on %s",
                    torch.get_num_threads(), "cpu" if not torch.cuda.is_available() else "cuda")
        _, assets = model_store.load_manifest()
        checkpoint, _ = (model_store.resolve(asset) for asset in assets)
        self.recognizer = PresetRecognizer(
            TrOCRInference(str(checkpoint)), DECODERS[APP_DEFAULT_DECODER]
        )

    def read_crops(self, crops: list[Path]) -> list[dict[str, Any] | None]:
        """Read line crops that the parent has already cut and preprocessed.

        This is what the app uses. The parent owns the page - straightening,
        detection, the boxes the person edited, the review - and sends only
        the images to be read, so the two processes never have to agree about
        anything but pixels.
        """
        from PIL import Image

        from src.app_qt.line_json import line_to_dict

        images = [Image.open(path).convert("RGB") for path in crops]
        return [line_to_dict(line)
                for line in self.recognizer.predict_with_confidence(images)]

    def read_page(self, image_path: Path, boxes: list[list[int]] | None,
                  announce: Callable[[int, int], None] | None = None,
                  chunk_size: int = 4) -> dict[str, Any]:
        """Read a whole page file. The command-line path, and the build gate's.

        The app does not use this - it sends crops - but a page in, text out
        is what makes the child testable on its own, and the gate drives it.
        """
        from PIL import Image

        from src.app_qt.line_json import line_to_dict
        from src.application.mvp_pipeline import (
            DocumentPage,
            LineRegion,
            apply_detected_lines,
            detect_page_lines,
            preprocess_page,
            _crop_region,
        )

        image = Image.open(image_path).convert("RGB")
        page = DocumentPage(page_number=1, image=image,
                            page_size_points=(float(image.width), float(image.height)))
        if boxes:
            page.regions = [LineRegion(bbox=tuple(box)) for box in boxes]
        else:
            apply_detected_lines(page, detect_page_lines(page))

        crops = [preprocess_page(_crop_region(page, region)) for region in page.regions]
        total = len(crops)
        if announce:
            announce(0, total)
        lines: list[dict[str, Any] | None] = []
        texts: list[str] = []
        step = max(int(chunk_size), 1)
        for start in range(0, total, step):
            chunk = list(self.recognizer.predict_with_confidence(crops[start:start + step]))
            lines.extend(line_to_dict(line) for line in chunk)
            texts.extend(line.text for line in chunk)
            if announce:
                announce(len(texts), total)
        return {
            "ok": True,
            "image": str(image_path),
            "lines": [
                {"bbox": list(region.bbox), "text": text, "confidence": line}
                for region, text, line in zip(page.regions, texts, lines)
            ],
        }


def _progress(done: int, total: int) -> None:
    _say(f"progress {done} {total}")


def read_one(image: Path, out_path: Path, boxes_path: Path | None) -> int:
    """``--infer``: read a page, write the JSON, exit."""
    boxes = json.loads(boxes_path.read_text(encoding="utf-8")) if boxes_path else None
    try:
        reply = LineReader().read_page(Path(image), boxes, announce=_progress)
    except Exception as error:  # noqa: BLE001 - the reply is the error channel
        reply = {"ok": False, "error": f"{type(error).__name__}: {error}"}
        import traceback

        traceback.print_exc(file=sys.stderr)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(reply), encoding="utf-8")
    return 0 if reply.get("ok") else 1


def serve(stdin=None, stdout=None) -> int:
    """``--infer-server``: one JSON request per line of stdin, until it closes.

    A request is ``{"image": ..., "boxes": [...], "out": ...}``; the reply is
    written to ``out`` and announced with ``done <out>``. Keeping the reply in
    a file rather than on the pipe keeps the protocol line-oriented however
    much text a page holds.
    """
    source = stdin or sys.stdin
    try:
        reader = LineReader()
    except Exception as error:  # noqa: BLE001
        import traceback

        traceback.print_exc(file=sys.stderr)
        _say(f"failed {type(error).__name__}: {error}")
        return 1
    _say(READY)
    for raw in source:
        raw = raw.strip()
        if not raw:
            continue
        request: dict[str, Any] = {}
        try:
            request = json.loads(raw)
            if "crops" in request:
                reply = {"ok": True,
                         "lines": reader.read_crops([Path(p) for p in request["crops"]])}
            else:
                reply = reader.read_page(Path(request["image"]), request.get("boxes"),
                                         announce=_progress)
        except Exception as error:  # noqa: BLE001 - the reply is the error channel
            import traceback

            traceback.print_exc(file=sys.stderr)
            reply = {"ok": False, "error": f"{type(error).__name__}: {error}"}
        out = request.get("out")
        if out:
            Path(out).write_text(json.dumps(reply), encoding="utf-8")
            _say(f"done {out}")
        else:
            _say("done")
    return 0


def main(argv: list[str]) -> int:
    """Dispatch ``--infer`` / ``--infer-server``. Returns an exit code."""
    if argv and argv[0] == "--infer-server":
        return serve()
    if not argv or argv[0] != "--infer":
        raise ValueError("main() is only for --infer and --infer-server")
    rest = argv[1:]
    boxes_path = None
    if "--boxes" in rest:
        at = rest.index("--boxes")
        boxes_path = Path(rest[at + 1])
        rest = rest[:at] + rest[at + 2:]
    if len(rest) != 2:
        sys.stderr.write("usage: --infer <image> <out.json> [--boxes <boxes.json>]\n")
        return 2
    return read_one(Path(rest[0]), Path(rest[1]), boxes_path)
