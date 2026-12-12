"""Launch the v1.0 PySide6 app, or its reader child process.

    .\\.venv\\Scripts\\python.exe scripts/run_app.py [picture-or-pdf] [--dev]

``--dev`` adds the developer menu (checkpoint, decoder, line-box editing, the
review JSON) and the confidence figures. Without it the window shows nothing of
the research machinery, as FINAL_APP_SPEC section 1 requires.

**The first thing this file does is check for ``--infer``**, before Qt is
imported and before anything else happens. Inference runs in a child process
with no Qt in it - see ``src/app_qt/infer_child.py`` for why - and the child is
this same program, re-run. Importing PySide6 first would defeat the entire
arrangement, so the dispatch is here at the top rather than inside ``run()``.

    IntelligentOCR.exe --infer <page.png> <out.json> [--boxes <boxes.json>]
    IntelligentOCR.exe --infer-server

The old Tkinter app is still at scripts/run_ocr_app.py.
"""

from __future__ import annotations

import multiprocessing
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main(argv: list[str]) -> int:
    # Before anything: a frozen app re-runs its own executable, and without
    # this a child would start the whole program again instead of its task.
    multiprocessing.freeze_support()

    if argv and argv[0] in ("--infer", "--infer-server"):
        from src.app_qt.diagnostics import start_logging

        start_logging("infer")
        from src.app_qt.infer_child import main as child_main

        return child_main(argv)

    from src.app_qt.main_window import run

    return run(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
