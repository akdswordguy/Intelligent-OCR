"""Launch the v1.0 PySide6 app.

    .\\.venv\\Scripts\\python.exe scripts/run_app.py [picture-or-pdf] [--dev]

``--dev`` adds the developer menu (checkpoint, decoder, line-box editing, the
review JSON) and the confidence figures. Without it the window shows nothing of
the research machinery, as FINAL_APP_SPEC section 1 requires.

The old Tkinter app is still at scripts/run_ocr_app.py until this one covers
export and the camera.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app_qt.main_window import run  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(run(sys.argv[1:]))
