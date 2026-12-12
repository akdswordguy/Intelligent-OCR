"""The build self-test: it must report, not crash, and never claim a false pass.

A packaged windowed app has no console, so this report file is the only way to
tell from outside whether a build is sound. That makes its failure behaviour the
important part: a missing model, a broken import or an unexpected exception all
have to come back as ``ok: false`` with a readable reason, because an exception
that escapes would leave no report at all and look like a crash of the app.

These tests never load the real checkpoint - they stop the run at the asset
check by pointing the cache somewhere empty, or stub what comes after.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app_qt.selftest import run_selftest  # noqa: E402


class ReportTests(unittest.TestCase):
    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory(prefix="ocr_selftest_")
        self.folder = Path(self._dir.name).resolve()
        self.report = self.folder / "report.json"

    def tearDown(self) -> None:
        # The self-test starts logging, which holds its crash file open on
        # purpose; without closing it this folder cannot be removed on Windows.
        from src.app_qt.diagnostics import stop_logging

        stop_logging()
        os.environ.pop("INTELLIGENT_OCR_CACHE", None)
        os.environ.pop("INTELLIGENT_OCR_ROOT", None)
        # Reload after clearing, not just clear: _isolate() reloaded src.config
        # with a temporary root, and leaving that in place would point every
        # later test in the suite at a folder this tearDown is about to delete.
        import importlib

        importlib.reload(importlib.import_module("src.config"))
        self._dir.cleanup()

    def _isolate(self) -> None:
        """Point both lookup places at empty folders, so no model is found."""
        os.environ["INTELLIGENT_OCR_CACHE"] = str(self.folder / "cache")
        os.environ["INTELLIGENT_OCR_ROOT"] = str(self.folder / "root")
        import importlib

        importlib.reload(importlib.import_module("src.config"))

    def test_a_missing_model_fails_and_says_where_it_looked(self) -> None:
        self._isolate()
        code = run_selftest(self.report, None, None)
        self.assertEqual(code, 1)
        result = json.loads(self.report.read_text(encoding="utf-8"))
        self.assertFalse(result["ok"])
        failed = [check for check in result["checks"] if not check["ok"]]
        self.assertTrue(failed, result["checks"])
        self.assertIn("absent", str(failed[0]["detail"]))
        self.assertIn(str(self.folder / "cache"), str(failed[0]["detail"]))

    def test_it_stops_at_the_missing_asset_rather_than_importing_torch(self) -> None:
        """Loading a 1.5 GB checkpoint that is not there is not a useful next step."""
        self._isolate()
        run_selftest(self.report, None, None)
        names = [check["check"] for check in json.loads(self.report.read_text())["checks"]]
        self.assertNotIn("torch", names)
        self.assertNotIn("checkpoint loaded", names)

    def test_the_report_records_what_kind_of_build_it_is(self) -> None:
        self._isolate()
        run_selftest(self.report, None, None)
        result = json.loads(self.report.read_text(encoding="utf-8"))
        self.assertIn("frozen", result)
        self.assertIn("platform", result)
        self.assertEqual(result["frozen"], bool(getattr(sys, "frozen", False)))

    def test_an_unexpected_failure_is_reported_not_raised(self) -> None:
        """Otherwise a broken build leaves no report and looks like a crash."""
        import src.app_qt.model_store as model_store

        original = model_store.load_manifest
        model_store.load_manifest = lambda *a, **k: (_ for _ in ()).throw(ValueError("boom"))
        try:
            code = run_selftest(self.report, None, None)
        finally:
            model_store.load_manifest = original
        self.assertEqual(code, 1)
        result = json.loads(self.report.read_text(encoding="utf-8"))
        self.assertFalse(result["ok"])
        self.assertIn("boom", json.dumps(result))

    def test_fetch_asks_for_the_missing_assets_and_nothing_else(self) -> None:
        """The flag's wiring. The download itself is tested in test_model_store.

        Deliberately a spy rather than a real fetch: letting this one run on to
        the real work costs a torch import and a checkpoint load - 25 seconds in
        a suite that is run constantly - and proves nothing the dedicated
        download tests do not already prove.
        """
        self._isolate()
        import src.app_qt.model_store as model_store

        calls: list[tuple] = []
        original = model_store.ensure
        model_store.ensure = lambda assets, url, **kwargs: calls.append((assets, url)) or {}
        try:
            run_selftest(self.report, None, None, True)
        finally:
            model_store.ensure = original

        self.assertEqual(len(calls), 1, "it must ask once, for everything missing")
        assets, url = calls[0]
        self.assertEqual(len(assets), 2, "both assets were absent")
        self.assertEqual(url, model_store.load_manifest()[0])
        names = [check["check"] for check in json.loads(self.report.read_text())["checks"]]
        self.assertIn("downloaded what was missing", names)

    def test_fetch_does_not_download_when_nothing_is_missing(self) -> None:
        self._isolate()
        import src.app_qt.model_store as model_store

        calls: list[object] = []
        original_ensure, original_missing = model_store.ensure, model_store.missing
        model_store.ensure = lambda *a, **k: calls.append(a) or {}
        model_store.missing = lambda assets: []
        try:
            run_selftest(self.report, None, None, True)
        finally:
            model_store.ensure, model_store.missing = original_ensure, original_missing
        self.assertEqual(calls, [], "a second run must not re-download")

    def test_it_works_with_no_report_file_asked_for(self) -> None:
        self._isolate()
        self.assertEqual(run_selftest(None, None, None), 1)
        self.assertFalse(self.report.exists())


class CommandLineTests(unittest.TestCase):
    """--selftest must not need a display, so it runs before QApplication."""

    def test_the_flag_is_accepted_and_does_not_open_a_window(self) -> None:
        import subprocess

        folder = Path(tempfile.mkdtemp(prefix="ocr_selftest_cli_")).resolve()
        report = folder / "r.json"
        result = subprocess.run(
            [sys.executable, "scripts/run_app.py", "--selftest", "--report", str(report)],
            cwd=str(PROJECT_ROOT), capture_output=True, text=True,
            env={**os.environ,
                 "INTELLIGENT_OCR_CACHE": str(folder / "cache"),
                 "INTELLIGENT_OCR_ROOT": str(folder / "root"),
                 # No display at all: not even the offscreen plugin is allowed,
                 # which is the point - a self-test runs where there is no GUI.
                 "QT_QPA_PLATFORM": "minimal"},
        )
        self.assertTrue(report.is_file(), result.stderr[-800:])
        self.assertFalse(json.loads(report.read_text(encoding="utf-8"))["ok"])
        self.assertEqual(result.returncode, 1)


class BundleSafetyTests(unittest.TestCase):
    """The self-test must not need anything the bundle excludes.

    It failed in the first working build for exactly this reason: it imported
    src.metrics for a CER figure, src.metrics imports jiwer, and jiwer is
    excluded because the app never scores anything. A self-test that cannot run
    in the build it is testing is worse than none.
    """

    def test_it_does_not_import_the_metrics_stack(self) -> None:
        import subprocess

        code = (
            "import sys; import src.app_qt.selftest;"
            " sys.exit(1 if {'jiwer', 'pandas'} & set(sys.modules) else 0)"
        )
        result = subprocess.run([sys.executable, "-c", code], cwd=str(PROJECT_ROOT))
        self.assertEqual(result.returncode, 0, "the self-test imported an excluded module")


if __name__ == "__main__":
    unittest.main()
