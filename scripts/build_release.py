"""Build the Windows release folder for the app.

    .\\.build-venv\\Scripts\\python.exe scripts\\build_release.py --check
    .\\.build-venv\\Scripts\\python.exe scripts\\build_release.py

``--check`` reports what the build needs and what it will cost without
downloading, installing or writing anything. Run it first.

When the build is assembled it **reads a whole page with the executable it just
made**, and fails if that crashes, hangs or comes back with a bad check. That
gate has to run against the frozen exe, because the failure it was written for
- heap corruption in torch's OpenMP pool under a Qt worker thread - never
happens from source. ``--no-gate`` turns it off; ``--gate-only`` runs it
against a build that already exists.

The build runs PyInstaller over ``packaging/intelligent_ocr.spec`` and then
copies the model and the language model next to the executable, which is where
``src.config`` looks for them in a frozen app. It never deletes an existing
release folder: pass ``--out`` a new one.

Build it in an environment with **CPU-only torch**. A CUDA torch wheel is
4.4 GB against about 250 MB, and the packaged app cannot use a GPU it was not
built for anyway. See the note at the top of the spec file for why this is
torch and not ONNX.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SPEC = PROJECT_ROOT / "packaging" / "intelligent_ocr.spec"
DEFAULT_OUT = PROJECT_ROOT / "dist"
#: The page the gate reads: a real photograph, not a clean scan, and the one
#: with the most lines - 13 against name.jpg's 8. A short page is not a gate.
GATE_PAGE = PROJECT_ROOT / "data" / "user_samples" / "image1.png"
#: A 13-line page is minutes on CPU. Past this the build is failed anyway: a
#: hang is as bad as a crash, and the hang is one of the shapes seen. This has
#: to be shorter than the self-test's own 20-minute wait, because in the hang
#: that was observed the main thread was stuck too and no timer inside the
#: process ever fired. Only a timeout out here can end that run.
GATE_TIMEOUT_SECONDS = 15 * 60


def folder_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def human(count: int) -> str:
    return f"{count / 1e6:,.0f} MB"


def payload() -> list[tuple[str, Path]]:
    """What has to sit beside the executable, with the names it must keep."""
    from src.config import APP_CHECKPOINT, AUTOCORRECT_LM, PROJECT_ROOT as root

    return [
        (str(APP_CHECKPOINT.relative_to(root)), APP_CHECKPOINT),
        (str(AUTOCORRECT_LM.relative_to(root)), AUTOCORRECT_LM),
    ]


def report() -> int:
    """Say what the build needs, what it will produce and how big it will be."""
    print("Build environment:", sys.executable)
    ok = True

    try:
        import PyInstaller  # noqa: F401

        print("  PyInstaller: present")
    except ImportError:
        print("  PyInstaller: MISSING - pip install pyinstaller (about 2 MB)")
        ok = False

    try:
        import torch

        cuda = getattr(torch.version, "cuda", None)
        size = folder_bytes(Path(torch.__file__).parent)
        print(f"  torch: {torch.__version__} ({'CUDA ' + cuda if cuda else 'CPU only'}), {human(size)}")
        if cuda:
            print("    a CUDA wheel makes the bundle several GB larger for no gain; "
                  "build with the CPU-only wheel")
    except ImportError:
        print("  torch: MISSING - the app cannot run without it")
        ok = False

    for module in ("PySide6", "transformers", "pymupdf", "PIL"):
        try:
            __import__(module)
            print(f"  {module}: present")
        except ImportError:
            print(f"  {module}: MISSING")
            ok = False

    total = 0
    print("Copied beside the executable:")
    for name, source in payload():
        size = folder_bytes(source)
        total += size
        state = "found" if source.exists() else "MISSING"
        print(f"  {name}: {state}, {human(size)}")
        ok = ok and source.exists()
    print(f"Payload total: {human(total)}")
    print("Expect the release folder to be that plus roughly 700 MB of code,")
    print("and the build itself to take some minutes and a few GB of scratch space.")
    return 0 if ok else 1


def build_assets(out: Path) -> int:
    """Zip the model and the language model, and write their hashes into the manifest.

    This is the publishing half of the split distribution: the two archives go
    to Hugging Face (or anywhere that serves plain files over HTTPS), and
    ``packaging/assets.json`` records what the app should expect. The app
    verifies the SHA-256 before it installs either, so these must be the exact
    archives that get uploaded.
    """
    import json

    from src.app_qt.model_store import MANIFEST, build_archive, load_manifest

    out.mkdir(parents=True, exist_ok=True)
    base_url, assets = load_manifest()
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for index, (asset, (_, source)) in enumerate(zip(assets, payload())):
        archive = out / asset.archive
        if archive.exists():
            print(f"{archive} already exists; delete it or choose another --out.")
            return 1
        print(f"zipping {human(folder_bytes(source))} from {source} ...")
        built = build_archive(source, archive)
        data["assets"][index]["sha256"] = built.sha256
        data["assets"][index]["bytes"] = built.bytes
        print(f"  {archive.name}: {human(built.bytes)}  sha256 {built.sha256}")
    MANIFEST.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote the hashes into {MANIFEST}.")
    if not base_url:
        print("base_url in that file is still empty: set it to where you upload these,")
        print("e.g. https://huggingface.co/<user>/<repo>/resolve/main , and rebuild the app")
        print("so the bundled manifest carries it.")
    return 0


def gate(app: Path, page: Path, *, timeout: int = GATE_TIMEOUT_SECONDS) -> int:
    """Read a whole page with the executable that was just built.

    This is the build's gate, and it has to be the frozen exe: the bug it
    guards against - a silent exit with 0xc0000374 while reading - has only
    been seen in a packaged build, so a check that runs in the build
    environment cannot see it. The self-test drives the real window and the
    real worker thread with no display, so it fails the way the app fails.

    The page matters. It is the one with the most lines in the repository,
    because the first version of this gate used a short page, passed, and left
    a build that could not get through a long one.

    A crash, a hang and a failed check are all a failed build. Nothing here is
    cleaned up on failure: the report and the log are the evidence.
    """
    executable = app / "IntelligentOCR.exe"
    if not executable.exists():
        print(f"No executable at {executable}; nothing to gate.")
        return 1
    if not page.exists():
        print(f"Gate page missing: {page}")
        return 1

    report_path = app.parent / "gate-selftest.json"
    command = [str(executable), "--selftest", "--page", str(page),
               "--report", str(report_path)]
    print("\nGate: reading a page with the built executable.")
    print(" ".join(command))
    try:
        result = subprocess.run(command, cwd=PROJECT_ROOT, timeout=timeout)
    except subprocess.TimeoutExpired:
        print(f"GATE FAILED: no verdict within {timeout // 60} minutes - treat a hang as a crash.")
        print(f"Look in {log_folder()}.")
        return 1

    code = result.returncode
    if code == 0:
        print(f"Gate passed. Report: {report_path}")
        return 0
    print(f"GATE FAILED: the executable exited with {code}"
          f"{' (0xc0000374, heap corruption)' if code in (-1073740940, 3221226356) else ''}.")
    print(f"Report: {report_path} (absent if it died before writing one)")
    print(f"Logs and any faulthandler traceback: {log_folder()}")
    return 1


def log_folder() -> str:
    try:
        from src.app_qt.diagnostics import log_dir

        return str(log_dir())
    except Exception:
        return "%LOCALAPPDATA%/IntelligentOCR/logs"


def build(out: Path, *, work: Path, with_model: bool = False,
          run_gate: bool = True, gate_page: Path = GATE_PAGE) -> int:
    if out.exists():
        print(f"{out} already exists; choose another --out rather than overwriting a release.")
        return 1
    command = [
        sys.executable, "-m", "PyInstaller", str(SPEC),
        "--noconfirm", "--distpath", str(out), "--workpath", str(work),
    ]
    print(" ".join(command))
    result = subprocess.run(command, cwd=PROJECT_ROOT)
    if result.returncode:
        return result.returncode

    app = out / "IntelligentOCR"
    if with_model:
        for name, source in payload():
            target = app / name
            target.parent.mkdir(parents=True, exist_ok=True)
            print(f"copying {human(folder_bytes(source))} -> {target}")
            shutil.copytree(source, target)
        print(f"\nRelease folder: {app}  ({human(folder_bytes(app))})")
        print("Run IntelligentOCR.exe from inside that folder; the model is found beside it.")
    else:
        print(f"\nApp folder: {app}  ({human(folder_bytes(app))})")
        print("No model inside: it is fetched on first run into")
        print(f"  {Path.home() / 'AppData' / 'Local' / 'IntelligentOCR'}")
        print("Publish the archives with --assets and set base_url in packaging/assets.json.")

    if not run_gate:
        print("\nGate skipped (--no-gate). This build has not read a page.")
        return 0
    return gate(app, gate_page)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="Report what the build needs and costs; change nothing.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help=f"Where to put the release folder (default {DEFAULT_OUT}).")
    parser.add_argument("--work", type=Path, default=PROJECT_ROOT / "build",
                        help="Scratch directory for PyInstaller.")
    parser.add_argument("--assets", action="store_true",
                        help="Zip the model and the LM for publishing, and record their hashes.")
    parser.add_argument("--no-gate", action="store_true",
                        help="Do not read a page with the built executable afterwards. "
                             "The gate is the only check that sees a frozen-only crash, "
                             "so skip it for a throwaway build and nothing else.")
    parser.add_argument("--gate-only", action="store_true",
                        help="Run the gate against an existing build in --out and stop.")
    parser.add_argument("--gate-page", type=Path, default=GATE_PAGE,
                        help=f"The page the gate reads (default {GATE_PAGE.name}).")
    parser.add_argument("--with-model", action="store_true",
                        help="Copy the model into the release folder instead of fetching it "
                             "on first run. Gives one ~2.5 GB folder.")
    args = parser.parse_args(argv)
    if args.check:
        return report()
    if args.assets:
        return build_assets(args.out)
    if args.gate_only:
        return gate(args.out / "IntelligentOCR", args.gate_page)
    return build(args.out, work=args.work, with_model=args.with_model,
                 run_gate=not args.no_gate, gate_page=args.gate_page)


if __name__ == "__main__":
    raise SystemExit(main())
