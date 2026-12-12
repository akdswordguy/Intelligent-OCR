"""The headless page flow: the two ways it used to hang instead of reporting.

A self-test that hangs is worse than no self-test: it looks exactly like the
crash it was written to catch. Both causes were real and both are covered here
- a modal dialog with nobody to dismiss it, and pressing Read before the window
has taken the detected boxes.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtWidgets import QApplication, QMessageBox
except ImportError:  # pragma: no cover
    QApplication = None

from src.app_qt import page_selftest  # noqa: E402


@unittest.skipIf(QApplication is None, "PySide6 is not installed in this environment")
class DialogRecorderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_a_dialog_is_recorded_rather_than_shown(self) -> None:
        seen: list[dict] = []
        restore = page_selftest._record_dialogs(seen)
        try:
            # If this showed a real dialog the test would never return.
            answer = QMessageBox.information(None, "Nothing to read", "Add a box first.")
        finally:
            restore()
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0]["title"], "Nothing to read")
        self.assertEqual(seen[0]["kind"], "information")
        self.assertEqual(answer, QMessageBox.StandardButton.Ok)

    def test_every_kind_of_dialog_is_covered(self) -> None:
        seen: list[dict] = []
        restore = page_selftest._record_dialogs(seen)
        try:
            QMessageBox.warning(None, "w", "text")
            QMessageBox.critical(None, "c", "text")
            QMessageBox.question(None, "q", "text")
        finally:
            restore()
        self.assertEqual([item["kind"] for item in seen], ["warning", "critical", "question"])

    def test_the_originals_come_back(self) -> None:
        original = QMessageBox.information
        restore = page_selftest._record_dialogs([])
        self.assertIsNot(QMessageBox.information, original)
        restore()
        self.assertIs(QMessageBox.information, original)


@unittest.skipIf(QApplication is None, "PySide6 is not installed in this environment")
class WaitUntilTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_it_returns_at_once_when_the_state_is_already_there(self) -> None:
        self.assertTrue(page_selftest._wait_until(lambda: True, what="nothing"))

    def test_it_gives_up_rather_than_waiting_for_ever(self) -> None:
        self.assertFalse(
            page_selftest._wait_until(lambda: False, what="never", timeout_ms=200)
        )

    def test_it_returns_once_the_state_arrives(self) -> None:
        from PySide6.QtCore import QTimer

        arrived = {"yes": False}
        QTimer.singleShot(60, lambda: arrived.__setitem__("yes", True))
        self.assertTrue(
            page_selftest._wait_until(lambda: arrived["yes"], what="the flag",
                                      timeout_ms=5000)
        )


if __name__ == "__main__":
    unittest.main()
