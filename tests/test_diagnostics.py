"""Logging that has to work when nothing else does.

Every test here is about the case the app was failing in: a windowed build with
no stdout or stderr, where an exception off the main thread or a hard crash in a
DLL leaves nothing behind. The log is the only evidence, so it has to exist
before the failure, cover every thread, and survive a stray print.
"""

from __future__ import annotations

import logging
import os
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app_qt import diagnostics  # noqa: E402


class LogSetupTests(unittest.TestCase):
    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory(prefix="ocr_log_test_")
        self.cache = Path(self._dir.name).resolve()
        os.environ["INTELLIGENT_OCR_CACHE"] = str(self.cache)
        self._handlers = list(diagnostics.LOGGER.handlers)
        self._root = list(logging.getLogger().handlers)
        self._hooks = (sys.excepthook, sys.stdout, sys.stderr)

    def tearDown(self) -> None:
        diagnostics.stop_logging()
        sys.excepthook, sys.stdout, sys.stderr = self._hooks
        os.environ.pop("INTELLIGENT_OCR_CACHE", None)
        self._dir.cleanup()

    def test_the_log_goes_beside_the_model_cache(self) -> None:
        path = diagnostics.start_logging("unit")
        self.assertEqual(path.parent, self.cache / "logs")
        self.assertTrue(path.is_file(), "the file must exist before anything can fail")

    def test_the_log_names_the_run_and_records_the_build(self) -> None:
        path = diagnostics.start_logging("unit")
        text = path.read_text(encoding="utf-8")
        self.assertIn("Intelligent OCR starting", text)
        self.assertIn("frozen=", text)
        self.assertIn("platform=", text)

    def test_a_crash_file_is_opened_in_advance(self) -> None:
        """faulthandler writes from a signal handler; it cannot open a file then."""
        import faulthandler

        diagnostics.start_logging("unit")
        self.assertTrue(faulthandler.is_enabled())
        self.assertIsNotNone(diagnostics._crash_file)
        self.assertTrue(Path(diagnostics._crash_file.name).is_file())

    def test_an_exception_on_another_thread_is_logged(self) -> None:
        """The failure the app was dying from: a worker thread, and no console."""
        import threading

        path = diagnostics.start_logging("unit")

        def boom() -> None:
            raise RuntimeError("off-thread failure")

        thread = threading.Thread(target=boom, name="TestWorker")
        thread.start()
        thread.join()
        text = path.read_text(encoding="utf-8")
        self.assertIn("off-thread failure", text)
        self.assertIn("RuntimeError", text)

    def test_a_missing_stdout_is_replaced_so_a_print_cannot_kill_the_app(self) -> None:
        """A windowed build gives None, and print to None raises."""
        sys.stdout = None
        sys.stderr = None
        path = diagnostics.start_logging("unit")
        print("something a library printed")
        print("to stderr", file=sys.stderr)
        sys.stdout.flush()
        sys.stderr.flush()
        text = path.read_text(encoding="utf-8")
        self.assertIn("something a library printed", text)
        self.assertIn("to stderr", text)

    def test_old_logs_are_pruned_but_the_new_one_is_kept(self) -> None:
        folder = self.cache / "logs"
        folder.mkdir(parents=True)
        for index in range(diagnostics.KEEP_LOGS + 5):
            (folder / f"run-2026010{index:02d}-000000.log").write_text("x", encoding="utf-8")
        path = diagnostics.start_logging("run")
        remaining = sorted(folder.glob("run-*.log"))
        self.assertLessEqual(len(remaining), diagnostics.KEEP_LOGS + 1)
        self.assertIn(path, remaining)

    def test_a_pruned_log_takes_its_crash_file_with_it(self) -> None:
        folder = self.cache / "logs"
        folder.mkdir(parents=True)
        for index in range(diagnostics.KEEP_LOGS + 5):
            stem = f"run-2026010{index:02d}-000000"
            (folder / f"{stem}.log").write_text("x", encoding="utf-8")
            # Two, as a window and its reader child would leave.
            (folder / f"{stem}-100.crash.log").write_text("", encoding="utf-8")
            (folder / f"{stem}-200.crash.log").write_text("", encoding="utf-8")
        diagnostics.start_logging("run")

        def has_a_log(crash: Path) -> bool:
            stem = crash.name.split(".crash.log")[0].rsplit("-", 1)[0]
            return (folder / f"{stem}.log").exists()

        orphans = [path.name for path in folder.glob("*.crash.log") if not has_a_log(path)]
        self.assertEqual(orphans, [], "crash files were left behind by pruning")

    def test_another_tag_does_not_push_out_the_runs_being_explained(self) -> None:
        # A self-test writes logs too, and it must not evict the GUI run
        # somebody is trying to read.
        folder = self.cache / "logs"
        folder.mkdir(parents=True)
        for index in range(diagnostics.KEEP_LOGS + 5):
            (folder / f"run-2026010{index:02d}-000000.log").write_text("x", encoding="utf-8")
        diagnostics.start_logging("selftest")
        self.assertEqual(len(list(folder.glob("run-*.log"))), diagnostics.KEEP_LOGS + 5)

    def test_stopping_releases_the_files_so_they_can_be_deleted(self) -> None:
        """Windows will not delete an open file, and the crash file is kept open."""
        import shutil

        diagnostics.start_logging("unit")
        diagnostics.stop_logging()
        shutil.rmtree(self.cache / "logs")  # raises PermissionError if still held
        self.assertFalse((self.cache / "logs").exists())

    def test_calling_it_twice_does_not_add_a_second_handler(self) -> None:
        diagnostics.start_logging("unit")
        count = len(diagnostics.LOGGER.handlers)
        diagnostics.start_logging("unit")
        self.assertEqual(len(diagnostics.LOGGER.handlers), count)

    def test_a_handled_exception_is_recorded_with_its_traceback(self) -> None:
        path = diagnostics.start_logging("unit")
        try:
            raise ValueError("handled, but worth keeping")
        except ValueError as error:
            diagnostics.log_exception("somewhere", error)
        text = path.read_text(encoding="utf-8")
        self.assertIn("handled, but worth keeping", text)
        self.assertIn("Traceback", text)



class HangDumpTests(unittest.TestCase):
    """A deadlock has to be diagnosable too, not only a crash."""

    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory()
        os.environ["INTELLIGENT_OCR_CACHE"] = self.folder.name

    def tearDown(self) -> None:
        diagnostics.stop_logging()
        os.environ.pop("INTELLIGENT_OCR_CACHE", None)
        self.folder.cleanup()

    def test_a_watcher_dumps_every_thread_when_the_file_appears(self) -> None:
        import time

        diagnostics.start_logging("hang")
        request = diagnostics.log_dir() / diagnostics.DUMP_REQUEST
        request.write_text("", encoding="utf-8")
        crash = next(diagnostics.log_dir().glob("hang-*.crash.log"))
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and request.exists():
            time.sleep(0.2)
        self.assertFalse(request.exists(), "the request file was never picked up")
        # Give the dump a moment to reach the file after the request is gone.
        for _ in range(20):
            if "every thread" in crash.read_text(encoding="utf-8", errors="replace"):
                break
            time.sleep(0.2)
        text = crash.read_text(encoding="utf-8", errors="replace")
        self.assertIn("every thread", text)
        self.assertIn("Thread", text)

    def test_the_log_says_where_to_ask_for_a_dump(self) -> None:
        path = diagnostics.start_logging("hang")
        diagnostics.stop_logging()
        text = path.read_text(encoding="utf-8")
        self.assertIn(f"pid={os.getpid()}", text)
        self.assertIn(diagnostics.DUMP_REQUEST, text)

    def test_stopping_shuts_the_watcher_down(self) -> None:
        diagnostics.start_logging("hang")
        self.assertIsNotNone(diagnostics._hang_watch)
        diagnostics.stop_logging()
        self.assertIsNone(diagnostics._hang_watch)

if __name__ == "__main__":
    unittest.main()
