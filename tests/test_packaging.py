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


if __name__ == "__main__":
    unittest.main()
