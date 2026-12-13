# PyInstaller spec for the KIRA.OCR app (internally still intelligent_ocr).
#
# Run it through scripts/build_release.py, not directly: that script checks the
# environment first and assembles the release folder afterwards.
#
# What is in the bundle and what is beside it
# -------------------------------------------
# The bundle holds code only. The model (about 1.5 GB) and the language model
# (about 206 MB) are copied *next to* the executable, where src/config.py looks
# for them when frozen. Two reasons: PyInstaller would otherwise unpack 1.7 GB
# into a temporary folder on every launch, and a model kept outside the bundle
# can be replaced without a rebuild.
#
#     KiraOCR/
#       KiraOCR.exe
#       outputs/checkpoints/stage1_v5_20261210/best_model/
#       outputs/lm/wikitext103_3gram_20261027/
#
# One executable, two jobs
# -----------------------
# The app re-runs this same exe with --infer-server to do its reading in a
# child process with no Qt in it, after the packaged app died with 0xc0000374
# inside inference on the worker thread with a window on screen. The dispatch
# is at the top of scripts/run_app.py, before PySide6 is imported.
#
# OpenMP, and why a runtime hook
# -----------------------------
# torch brings its own OpenMP runtime, and a frozen build corrupted its heap
# (0xc0000374) while a page was being read. Pinning the pool to one thread is
# insurance against that, not a proven fix - read the honest version in
# src/app_qt/runtime.py. OpenMP reads its environment when its DLL loads, so
# the settings have to be in place before the first import, and a runtime hook
# is the only thing that runs that early.
#
# Torch, not ONNX
# ---------------
# FINAL_APP_SPEC originally said ONNX Runtime. It was then measured: ONNX fp32
# is the same size as the checkpoint and 0.74x the speed on CPU, and int8 is
# 6.93% CER against 1.00%. A torch-free ONNX path would also mean writing
# numpy preprocessing and a 4-beam decoder by hand over raw ORT sessions, which
# is new code in the one place where being exactly right matters. A CPU-only
# torch wheel is about 250 MB against 4.4 GB for the CUDA build, needs no new
# inference code, and reproduces the checkpoint by definition. Build in an
# environment with CPU-only torch.

from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files

PROJECT_ROOT = Path(SPECPATH).resolve().parent

datas = []
# Transformers and tokenizers ship data files their loaders read at runtime.
datas += collect_data_files("transformers", include_py_files=False)
datas += collect_data_files("tokenizers", include_py_files=False)
# The asset manifest is read at runtime to find or fetch the model.
datas += [(str(PROJECT_ROOT / "packaging" / "assets.json"), "packaging")]
# Branding: the window/taskbar icon and the launch animation. These go
# *inside* the bundle, unlike the model, so src/app_qt/branding.py resolves
# them through sys._MEIPASS rather than through config.PROJECT_ROOT.
datas += [(str(PROJECT_ROOT / "assets"), "assets")]

hiddenimports = [
    # The app imports these inside functions, so the analysis cannot see them.
    "src.inference.trocr_inference",
    # Imported by the runtime hook, before anything else.
    "src.app_qt.runtime",
    # The reader child process and its half of the protocol. run_app.py
    # imports these inside a function, deliberately, so that starting the
    # window does not drag torch in; the analysis cannot see them.
    "src.app_qt.infer_child",
    "src.app_qt.child_reader",
    "src.app_qt.line_json",
    "src.application.passes",
    "src.app_qt.camera",
    # Qt's camera and video plugins are loaded by name at runtime.
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
]

# Every exclude below is checked against the app's real import closure by
# tests/test_packaging.py, comparing *full dotted* module names. That matters:
# an earlier version of this list excluded torch.distributed and torch.testing,
# which `import torch` pulls in itself, and a check that only compared top-level
# names said the list was fine. The built app then failed with
# ModuleNotFoundError at startup - which is what an exclude that is not true of
# the code buys you, and why the check now runs in the test suite.
excludes = [
    # Training, evaluation and research machinery: never run by the app.
    "matplotlib", "pandas", "jiwer", "scipy", "sklearn", "accelerate",
    "optimum", "onnxruntime", "datasets", "tensorboard",
    "torch.utils.tensorboard",
    # Qt modules the app does not touch; each is tens of megabytes.
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.Qt3DCore",
    "PySide6.QtCharts", "PySide6.QtDataVisualization", "PySide6.QtQuick",
    "PySide6.QtQml", "PySide6.QtDesigner", "PySide6.QtBluetooth",
    # The Tkinter app (src/application/tk_app.py) is not part of this build.
    "tkinter",
]

analysis = Analysis(
    [str(PROJECT_ROOT / "scripts" / "run_app.py")],
    pathex=[str(PROJECT_ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[str(PROJECT_ROOT / "packaging" / "rthook_threads.py")],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(analysis.pure)

executable = EXE(
    pyz,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name="KiraOCR",
    debug=False,
    strip=False,
    upx=False,  # UPX breaks Qt plugin loading often enough not to risk it
    console=False,  # a GUI app: no console window
    icon=str(PROJECT_ROOT / "assets" / "icon.ico"),
)

collection = COLLECT(
    executable,
    analysis.binaries,
    analysis.datas,
    strip=False,
    upx=False,
    name="KiraOCR",
)
