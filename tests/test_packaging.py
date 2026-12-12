"""Where a packaged app looks for its model, and what the build script reports.

These tests do not build anything - a PyInstaller run takes minutes and gigabytes.
They cover the part of packaging that is ordinary code and can go wrong quietly:
path resolution in a frozen app, which if wrong gives a built app that starts
and then cannot find its model.
"""

from __future__ import annotations

import importlib
import os
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class ProjectRootTests(unittest.TestCase):
    """src.config.PROJECT_ROOT decides where the model and the LM are found."""

    def tearDown(self) -> None:
        # Leave the module as the rest of the suite expects to find it.
        if hasattr(sys, "frozen"):
            del sys.frozen
        os.environ.pop("INTELLIGENT_OCR_ROOT", None)
        importlib.reload(importlib.import_module("src.config"))

    def _root(self) -> Path:
        return importlib.reload(importlib.import_module("src.config")).PROJECT_ROOT

    def test_from_source_it_is_the_repository(self) -> None:
        self.assertEqual(self._root(), PROJECT_ROOT)

    def test_frozen_it_is_the_folder_holding_the_executable(self) -> None:
        """Not the unpacked bundle: that temporary folder has no outputs/ in it."""
        sys.frozen = True
        root = self._root()
        self.assertEqual(root, Path(sys.executable).resolve().parent)
        self.assertNotEqual(root, PROJECT_ROOT)

    def test_the_environment_overrides_both(self) -> None:
        os.environ["INTELLIGENT_OCR_ROOT"] = str(PROJECT_ROOT / "elsewhere")
        self.assertEqual(self._root(), (PROJECT_ROOT / "elsewhere").resolve())

    def test_the_override_wins_even_when_frozen(self) -> None:
        sys.frozen = True
        os.environ["INTELLIGENT_OCR_ROOT"] = str(PROJECT_ROOT / "elsewhere")
        self.assertEqual(self._root(), (PROJECT_ROOT / "elsewhere").resolve())

    def test_the_model_path_follows_the_root(self) -> None:
        """Every path constant has to move with it, not just PROJECT_ROOT."""
        os.environ["INTELLIGENT_OCR_ROOT"] = str(PROJECT_ROOT / "elsewhere")
        config = importlib.reload(importlib.import_module("src.config"))
        self.assertTrue(
            str(config.APP_CHECKPOINT).startswith(str((PROJECT_ROOT / "elsewhere").resolve())),
            config.APP_CHECKPOINT,
        )
        self.assertTrue(
            str(config.AUTOCORRECT_LM).startswith(str((PROJECT_ROOT / "elsewhere").resolve())),
            config.AUTOCORRECT_LM,
        )


class BuildScriptTests(unittest.TestCase):
    def setUp(self) -> None:
        self.module = importlib.import_module("scripts.build_release")

    def test_the_payload_is_the_model_and_the_language_model(self) -> None:
        names = [name for name, _ in self.module.payload()]
        self.assertEqual(len(names), 2)
        self.assertTrue(any("checkpoints" in name for name in names), names)
        self.assertTrue(any("lm" in name for name in names), names)

    def test_payload_names_are_relative_so_they_land_beside_the_executable(self) -> None:
        for name, _ in self.module.payload():
            self.assertFalse(Path(name).is_absolute(), name)

    def test_the_check_run_changes_nothing(self) -> None:
        """--check is for before a build, so it must not write or download."""
        import io
        from contextlib import redirect_stdout

        before = sorted(item.name for item in PROJECT_ROOT.iterdir())
        with redirect_stdout(io.StringIO()) as out:
            self.module.report()
        self.assertEqual(sorted(item.name for item in PROJECT_ROOT.iterdir()), before)
        self.assertIn("Payload total", out.getvalue())

    def test_a_build_refuses_to_overwrite_an_existing_release(self) -> None:
        import io
        from contextlib import redirect_stdout

        with redirect_stdout(io.StringIO()) as out:
            code = self.module.build(PROJECT_ROOT, work=PROJECT_ROOT / "build")
        self.assertEqual(code, 1)
        self.assertIn("already exists", out.getvalue())

    def test_the_spec_file_is_where_the_script_expects_it(self) -> None:
        self.assertTrue(self.module.SPEC.is_file(), self.module.SPEC)


class GateTests(unittest.TestCase):
    """The build reads a page with the exe it made, and fails if that fails.

    The crash this gate exists for happens only in a frozen build, so the
    gate is the only check between a broken release and a user. These tests
    stand in for the executable: what matters is that every way of failing
    fails the build.
    """

    def setUp(self) -> None:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "build_release_gate", PROJECT_ROOT / "scripts" / "build_release.py")
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        self.app = Path(self.enterContext(__import__("tempfile").TemporaryDirectory()))
        self.executable = self.app / "IntelligentOCR.exe"
        self.executable.write_bytes(b"not really an executable")

    def _gate(self, run):
        # ``self.module.subprocess`` is the one real subprocess module, so this
        # has to be put back exactly as it was: restoring it from a fresh
        # ``import subprocess`` restores the stand-in, which silently broke
        # every later test that runs a command.
        import io
        import subprocess
        from contextlib import redirect_stdout

        original = subprocess.run
        subprocess.run = run
        try:
            with redirect_stdout(io.StringIO()) as out:
                code = self.module.gate(self.app, self.module.GATE_PAGE, timeout=1)
        finally:
            subprocess.run = original
        return code, out.getvalue()

    def test_a_passing_self_test_passes_the_build(self) -> None:
        calls = []

        def fake_run(command, **kwargs):
            calls.append(command)
            return __import__("subprocess").CompletedProcess(command, 0)

        code, text = self._gate(fake_run)
        self.assertEqual(code, 0)
        self.assertIn("Gate passed", text)
        self.assertIn("--page", calls[0])
        self.assertIn("--selftest", calls[0])

    def test_a_crash_fails_the_build_and_is_named(self) -> None:
        def fake_run(command, **kwargs):
            # What Windows reports for heap corruption.
            return __import__("subprocess").CompletedProcess(command, 3221226356)

        code, text = self._gate(fake_run)
        self.assertEqual(code, 1)
        self.assertIn("GATE FAILED", text)
        self.assertIn("heap corruption", text)

    def test_a_hang_fails_the_build(self) -> None:
        import subprocess as sub

        def fake_run(command, **kwargs):
            raise sub.TimeoutExpired(command, kwargs.get("timeout", 1))

        code, text = self._gate(fake_run)
        self.assertEqual(code, 1)
        self.assertIn("GATE FAILED", text)
        self.assertIn("hang", text)

    def test_a_failed_check_fails_the_build(self) -> None:
        def fake_run(command, **kwargs):
            return __import__("subprocess").CompletedProcess(command, 1)

        code, _ = self._gate(fake_run)
        self.assertEqual(code, 1)

    def test_it_says_so_rather_than_passing_when_there_is_no_executable(self) -> None:
        import io
        from contextlib import redirect_stdout

        self.executable.unlink()
        with redirect_stdout(io.StringIO()) as out:
            code = self.module.gate(self.app, self.module.GATE_PAGE)
        self.assertEqual(code, 1)
        self.assertIn("nothing to gate", out.getvalue())

    def test_the_gate_page_is_a_real_photograph_in_the_repository(self) -> None:
        self.assertTrue(self.module.GATE_PAGE.is_file(), self.module.GATE_PAGE)

    def test_the_gate_is_on_unless_it_is_turned_off(self) -> None:
        import inspect

        signature = inspect.signature(self.module.build)
        self.assertIs(signature.parameters["run_gate"].default, True)
        self.assertIn("--no-gate", self.module.main.__doc__ or
                      (PROJECT_ROOT / "scripts" / "build_release.py").read_text(encoding="utf-8"))


class SpecExcludeTests(unittest.TestCase):
    """Every exclude in the spec must be a module the app really does not import.

    This test exists because the list was wrong and the build said nothing until
    it was run: torch.distributed and torch.testing were excluded, `import torch`
    pulls both in itself, and the packaged app died with ModuleNotFoundError on
    startup. The check that had passed compared only top-level names, so a
    dotted exclude was never examined. This one compares full dotted names.

    It imports the app in **the build environment**, in a subprocess. Both halves
    matter. A subprocess, so the modules the test suite has already loaded cannot
    mask or add to the answer. The build environment, because an exclude is only
    true of the environment the app is built in: `accelerate` is imported by
    transformers when it is installed, as it is in .venv, and is simply not there
    in .build-venv - excluding it is right for the build and wrong for .venv.
    """

    _modules: set[str] | None = None

    def spec_excludes(self) -> list[str]:
        """The exclude list, read out of the spec file by executing just that statement."""
        import ast

        source = (PROJECT_ROOT / "packaging" / "intelligent_ocr.spec").read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in tree.body:
            if (isinstance(node, ast.Assign)
                    and any(getattr(target, "id", "") == "excludes" for target in node.targets)):
                return ast.literal_eval(node.value)
        self.fail("the spec has no excludes list")

    def build_python(self) -> Path:
        candidate = PROJECT_ROOT / ".build-venv" / "Scripts" / "python.exe"
        if not candidate.is_file():
            self.skipTest("no .build-venv: the excludes are a property of the build environment")
        return candidate

    def app_modules(self) -> set[str]:
        """Every module importing the app pulls in, in the build environment."""
        import json
        import subprocess

        if SpecExcludeTests._modules is not None:
            return SpecExcludeTests._modules
        code = (
            "import json, sys;"
            " before=set(sys.modules);"
            " import src.app_qt.main_window, src.app_qt.worker, src.app_qt.export,"
            " src.app_qt.selftest, src.app_qt.model_store, src.inference.trocr_inference,"
            " src.application.mvp_pipeline, src.application.passes,"
            " src.inference.line_detection, src.inference.page_inference;"
            " print(json.dumps(sorted(set(sys.modules) - before)))"
        )
        result = subprocess.run(
            [str(self.build_python()), "-c", code], cwd=str(PROJECT_ROOT),
            capture_output=True, text=True,
            env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
        )
        self.assertEqual(result.returncode, 0, result.stderr[-1500:])
        SpecExcludeTests._modules = set(json.loads(result.stdout.strip().splitlines()[-1]))
        return SpecExcludeTests._modules

    def test_no_exclude_is_a_module_the_app_imports(self) -> None:
        loaded = self.app_modules()
        hit = sorted(
            exclude for exclude in self.spec_excludes()
            if any(name == exclude or name.startswith(exclude + ".") for name in loaded)
        )
        self.assertEqual(hit, [], f"these excludes are imported by the app: {hit}")

    def test_no_exclude_is_imported_while_a_page_is_actually_read(self) -> None:
        """Importing the modules is not the same as running them.

        This is the hole the silent crash came through: the closure test
        imported src.inference.line_detection and stopped there, while the
        detection path loads more as it runs - image codecs, numpy kernels,
        PDF handlers - none of which an import of the module reveals. So this
        one *runs* a page: opens a real image, straightens it, detects the
        lines, and reads them with a stub recogniser, then checks the excludes
        against everything that got loaded.

        The stub stands in for the model deliberately. Torch and the checkpoint
        are covered by --selftest; what needs covering here is the page path,
        and it runs in seconds without them.
        """
        import json
        import subprocess

        sample = PROJECT_ROOT / "data" / "user_samples" / "realtest_20261122" / "name.jpg"
        if not sample.is_file():
            self.skipTest("no sample page in this checkout")

        # Exactly what ReadPageWorker.prepare_page and read_page call, in order.
        script = (
            "import json, sys\n"
            "before = set(sys.modules)\n"
            "from src.application.mvp_pipeline import (apply_detected_lines,\n"
            "    detect_page_lines, load_document, recognize_page, straighten_page)\n"
            "class Stub:\n"
            "    supports_confidence = False\n"
            "    def predict_image(self, image):\n"
            "        return 'stub text'\n"
            "document = load_document(sys.argv[1])\n"
            "page = document.pages[0]\n"
            "straighten_page(page)\n"
            "apply_detected_lines(page, detect_page_lines(page))\n"
            "assert page.regions, 'no lines detected, so this proves nothing'\n"
            "recognize_page(page, Stub())\n"
            "print(json.dumps({'modules': sorted(set(sys.modules) - before),\n"
            "                  'lines': len(page.regions)}))\n"
        )
        result = subprocess.run(
            [str(self.build_python()), "-c", script, str(sample)],
            cwd=str(PROJECT_ROOT), capture_output=True, text=True,
            env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
        )
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        self.assertGreater(payload["lines"], 0, "the page path must really have run")
        loaded = set(payload["modules"])
        hit = sorted(
            exclude for exclude in self.spec_excludes()
            if any(name == exclude or name.startswith(exclude + ".") for name in loaded)
        )
        self.assertEqual(hit, [], f"reading a page imports these excluded modules: {hit}")

    def test_the_excludes_list_is_not_silently_empty(self) -> None:
        """A parse that found nothing would make the test above pass for free."""
        excludes = self.spec_excludes()
        self.assertGreater(len(excludes), 10, excludes)
        self.assertIn("tkinter", excludes)


if __name__ == "__main__":
    unittest.main()
