"""The product's name and where its pictures live.

The user-facing name is **KIRA.OCR**. Nothing internal is renamed with it: the
package is still ``src.app_qt``, the logger is still ``intelligent_ocr``, and
the download cache is still ``%LOCALAPPDATA%/IntelligentOCR``. A rename of any
of those would move a user's installed model out from under them, or orphan the
log files support asks for, and buys nothing a user can see.

``asset_path`` does not go through ``src.config.PROJECT_ROOT``. That constant
points *beside the executable* when frozen, because that is where the 1.5 GB
model is kept; the branding files are small and ship inside the bundle, which
PyInstaller unpacks to ``sys._MEIPASS``. The two roots are different places and
conflating them would find the icon only when running from source.
"""

from __future__ import annotations

import sys
from pathlib import Path

#: Shown in the window title, the About box and the installer.
APP_NAME = "KIRA.OCR"

#: The folder inside the bundle, and the folder in a checkout, that holds them.
ASSET_FOLDER = "assets"


def asset_root() -> Path:
    """The directory that holds the icon, the logo and the splash animation."""
    bundle = getattr(sys, "_MEIPASS", None)
    if bundle:  # frozen: PyInstaller unpacked the bundle here
        return Path(bundle) / ASSET_FOLDER
    return Path(__file__).resolve().parents[2] / ASSET_FOLDER


def asset_path(name: str) -> Path:
    """Resolve one branding file by name, e.g. ``asset_path("icon.ico")``.

    The path is returned whether or not the file is there. Every caller is
    drawing something optional - an icon, a splash - and a missing picture must
    degrade to a plain window rather than stop the program, so the checking
    belongs at the point of use where that decision can be made.
    """
    return asset_root() / name
