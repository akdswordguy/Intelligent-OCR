"""Does this build actually work? One command, one report file.

A packaged windowed app has no console, so a build that is broken says nothing:
it opens a window, or it does not. This runs the whole stack without a window -
find the model, import torch, load the checkpoint, read one line - and writes
what happened to a file, with an exit code. It is the acceptance test for a
release, and it is the only way to tell from outside whether an exe is sound.

    IntelligentOCR.exe --selftest --report check.json [--image line.png]

With ``--image`` and ``--expect`` it also checks *what* was read, so a packaged
app can be shown to read a line exactly as the development checkout does. That
is the check worth running before publishing: the bundle has a different Python,
different DLLs and a different working directory, and any of those could change
a number without changing anything visible.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path


class _Stop(Exception):
    """A check failed badly enough that the ones after it cannot mean anything."""


def run_selftest(
    report: Path | None, image: Path | None, expect: str | None, fetch: bool = False
) -> int:
    """Check the build end to end. Returns 0 if everything passed.

    With ``fetch``, a missing asset is downloaded rather than reported as a
    failure, which makes this the whole first-run experience under test: the
    download, the checksum, the install, and then a line read out of what was
    installed. It is the check to run before publishing a release, and it needs
    no window, so it can run where there is no display.
    """
    result: dict[str, object] = {
        "frozen": bool(getattr(sys, "frozen", False)),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "executable": sys.executable,
        "checks": [],
        "ok": False,
    }

    def record(name: str, ok: bool, detail: object = "") -> bool:
        result["checks"].append({"check": name, "ok": ok, "detail": detail})
        return ok

    try:
        from src.app_qt import model_store
        from src.config import APP_DEFAULT_DECODER, PROJECT_ROOT

        record("project root", True, str(PROJECT_ROOT))
        base_url, assets = model_store.load_manifest()
        record("manifest", True, {"path": str(model_store.manifest_path()), "base_url": base_url})

        if fetch and model_store.missing(assets):
            outstanding = model_store.missing(assets)
            started = time.perf_counter()
            model_store.ensure(assets, base_url, announce=lambda text: None)
            record("downloaded what was missing", True, {
                "assets": [asset.name for asset in outstanding],
                "megabytes": round(model_store.total_bytes(outstanding) / 1e6),
                "seconds": round(time.perf_counter() - started, 1),
            })

        places: dict[str, str] = {}
        for asset in assets:
            where = model_store.installed_at(asset)
            if not record(f"asset: {asset.name}", where is not None,
                          str(where) if where else f"absent; expected {model_store.cache_root() / asset.install_as}"):
                # Stop here: loading a checkpoint that is not there, or timing an
                # import for it, would only bury the one thing that went wrong.
                raise _Stop
            places[asset.install_as] = str(where)

        started = time.perf_counter()
        import torch  # noqa: F401

        record("torch", True, {"version": torch.__version__,
                               "cuda": torch.version.cuda or "cpu only",
                               "import seconds": round(time.perf_counter() - started, 1)})

        from src.application.mvp_pipeline import PresetRecognizer
        from src.config import DECODERS
        from src.inference.trocr_inference import TrOCRInference

        checkpoint, language_model = (model_store.resolve(asset) for asset in assets)
        started = time.perf_counter()
        recognizer = PresetRecognizer(
            TrOCRInference(str(checkpoint)), DECODERS[APP_DEFAULT_DECODER]
        )
        record("checkpoint loaded", True,
               {"decoder": APP_DEFAULT_DECODER, "seconds": round(time.perf_counter() - started, 1)})

        from src.application.passes import build_passes

        passes = build_passes(lm_path=language_model)
        record("correction passes", not passes.note, passes.note or "all on")

        from PIL import Image

        if image is not None:
            page = Image.open(image).convert("RGB")
        else:
            page = Image.new("RGB", (640, 64), "white")
        started = time.perf_counter()
        text = recognizer.predict_image(page)
        seconds = round(time.perf_counter() - started, 2)
        record("read a line", True, {"text": text, "seconds": seconds})

        if expect is not None:
            # difflib, not src.metrics: that imports jiwer, which the bundle
            # excludes because the app never scores anything. Pulling a metrics
            # library into a 712 MB release for one self-test line would be the
            # wrong trade - and this very check is how that was found out.
            from difflib import SequenceMatcher

            similarity = SequenceMatcher(a=expect.strip(), b=text.strip()).ratio()
            record("matches the expected text", text.strip() == expect.strip(),
                   {"read": text, "expected": expect,
                    "similarity": round(similarity, 4),
                    "note": "exact match is the verdict; similarity is difflib, "
                            "not the project's CER"})

        from PySide6 import QtCore

        record("Qt", True, QtCore.__version__)
        try:
            from PySide6.QtMultimedia import QMediaDevices

            record("camera support", True, [d.description() for d in QMediaDevices.videoInputs()])
        except ImportError as error:
            record("camera support", False, str(error))
    except _Stop:
        pass
    except Exception as error:  # a failed self-test must say what failed, not vanish
        record("unhandled", False, f"{type(error).__name__}: {error}")

    return _finish(result, report)


def _finish(result: dict, report: Path | None) -> int:
    result["ok"] = all(check["ok"] for check in result["checks"])
    text = json.dumps(result, indent=2) + "\n"
    if report is not None:
        Path(report).parent.mkdir(parents=True, exist_ok=True)
        Path(report).write_text(text, encoding="utf-8")
    # A windowed build has no stdout, so this may go nowhere. That is why the
    # report file exists, and why the exit code carries the verdict.
    try:
        print(text)
    except Exception:
        pass
    return 0 if result["ok"] else 1
