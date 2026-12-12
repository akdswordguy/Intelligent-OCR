"""Pin OpenMP to one thread, before any import in the frozen app.

A PyInstaller runtime hook runs before the bundled program's first line, which
is the only place early enough: OpenMP reads its environment when its DLL is
loaded, and ``import torch`` loads it. ``src/app_qt/runtime.py`` explains what
this is for - heap corruption, 0xc0000374 - and holds the values. This file
only has to find it, and the bundle's own ``src`` package is importable here.
"""

from src.app_qt.runtime import configure_threads

configure_threads()
