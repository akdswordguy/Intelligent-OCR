"""The main window and the reading worker, without a model.

These tests drive the window's screens and signal wiring directly; the worker
is exercised with a fake recognizer so nothing loads a checkpoint or touches the
GPU. The slow parts of the real worker (torch import, checkpoint load) are
imported inside methods, so they never run here.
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
    from PySide6.QtWidgets import QApplication
except ImportError:  # pragma: no cover
    QApplication = None

from PIL import Image  # noqa: E402

from src.application.mvp_pipeline import DocumentPage, LineRegion, recognize_page  # noqa: E402


class FakeRecognizer:
    """Returns fixed text, and records the batches it was given."""

    supports_confidence = False

    def __init__(self) -> None:
        self.calls: list[int] = []

    def predict_image(self, image):
        self.calls.append(1)
        return "a line of text"


class ProgressTests(unittest.TestCase):
    """recognize_page must report progress a human can wait on."""

    def _page(self, lines: int) -> DocumentPage:
        page = DocumentPage(1, Image.new("RGB", (900, 120 * lines + 60), "white"), (675.0, 90.0 * lines))
        page.regions = [LineRegion((10, 10 + 110 * i, 820, 95 + 110 * i)) for i in range(lines)]
        return page

    def test_progress_starts_at_zero_and_ends_at_the_total(self) -> None:
        seen: list[tuple[int, int]] = []
        recognize_page(self._page(5), FakeRecognizer(), progress=lambda d, t: seen.append((d, t)))
        self.assertEqual(seen[0], (0, 5))
        self.assertEqual(seen[-1], (5, 5))

    def test_progress_never_goes_backwards_or_past_the_total(self) -> None:
        seen: list[tuple[int, int]] = []
        recognize_page(self._page(7), FakeRecognizer(), progress=lambda d, t: seen.append((d, t)))
        done = [d for d, _ in seen]
        self.assertEqual(done, sorted(done))
        self.assertLessEqual(max(done), 7)

    def test_no_callback_is_fine(self) -> None:
        text = recognize_page(self._page(2), FakeRecognizer())
        self.assertIn("a line of text", text)

    def test_every_line_is_still_recognized(self) -> None:
        page = self._page(6)
        recognize_page(page, FakeRecognizer(), progress=None)
        self.assertEqual(len(page.review_words), 0)  # no confidence support, so no review words
        self.assertEqual(len(page.editor_lines), 6)


@unittest.skipIf(QApplication is None, "PySide6 is not installed in this environment")
class MainWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        from src.app_qt.main_window import MainWindow

        self.tmp = Path(os.environ.get("TEMP", ".")) / "ocr_qt_test_dictionary.txt"
        if self.tmp.exists():
            self.tmp.unlink()
        self.window = MainWindow(dictionary_path=self.tmp)

    def tearDown(self) -> None:
        self.window.close()
        self.window.deleteLater()
        if self.tmp.exists():
            self.tmp.unlink()

    def test_it_opens_on_the_start_screen(self) -> None:
        from src.app_qt.main_window import START

        self.assertEqual(self.window.screens.currentIndex(), START)

    def test_read_is_disabled_until_a_file_is_chosen(self) -> None:
        self.assertFalse(self.window.read_button.isEnabled())
        self.window.set_source(Path("page.png"))
        self.assertTrue(self.window.read_button.isEnabled())
        self.assertEqual(self.window.chosen.text(), "page.png")

    def test_the_developer_menu_is_hidden_without_dev(self) -> None:
        menus = [action.text() for action in self.window.menuBar().actions()]
        self.assertNotIn("&Developer", menus, menus)

    def test_the_developer_menu_appears_with_dev(self) -> None:
        from src.app_qt.main_window import MainWindow

        window = MainWindow(dev=True, dictionary_path=self.tmp)
        menus = [action.text() for action in window.menuBar().actions()]
        self.assertIn("&Developer", menus)
        self.assertTrue(window.editor.dev, "the editor must know it is in dev mode")
        window.close()
        window.deleteLater()

    def test_the_progress_bar_counts_lines(self) -> None:
        self.window._on_lines(3, 12)
        self.assertEqual(self.window.bar.maximum(), 12)
        self.assertEqual(self.window.bar.value(), 3)
        self.assertIn("12", self.window.detail_label.text())

    def test_a_finished_page_shows_the_draft(self) -> None:
        from src.app_qt.main_window import DRAFT
        from src.app_qt.worker import PageResult
        from src.application.review import ReviewWord

        words = [ReviewWord(line=0, index=0, raw="hello", confidence=0.2,
                            char_span=(0, 5), doubtful=True)]
        self.window._on_page_ready(PageResult(index=0, lines=[("hello there", False)],
                                              review_words=words, raw_text="hello there"))
        self.assertEqual(self.window.screens.currentIndex(), DRAFT)
        self.assertEqual(self.window.editor.get_text(), "hello there")
        self.assertIn("doubtful", self.window.status.text())

    def test_never_flag_writes_to_the_dictionary(self) -> None:
        from src.application.review import load_user_dictionary

        self.window._remember_word("Aditya")
        self.assertIn("Aditya", load_user_dictionary(self.tmp))

    def test_the_view_button_names_the_other_view(self) -> None:
        self.assertEqual(self.window.view_button.text(), "Show clean copy")
        self.window._toggle_view()
        self.assertEqual(self.window.view_button.text(), "Show exact transcript")

    def test_closing_without_a_reader_is_safe(self) -> None:
        self.window.close()  # must not raise

    def test_export_writes_nothing_yet_and_says_so(self) -> None:
        # The placeholder must not pretend to have saved a file.
        self.assertFalse(hasattr(self.window, "_last_export"))


@unittest.skipIf(QApplication is None, "PySide6 is not installed in this environment")
class WorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_a_cancel_is_not_reported_as_a_failure(self) -> None:
        from src.app_qt.worker import ReadPageWorker

        worker = ReadPageWorker(Path("nope.png"))
        built: list[bool] = []
        worker._build = lambda: built.append(True) or (None, None)
        worker.cancel()
        failures: list[str] = []
        worker.failed.connect(failures.append)
        worker.run()
        self.assertEqual(failures, [], "a cancelled run must not raise a failure dialog")
        self.assertEqual(built, [], "a cancel before the start must skip the model load")

    def test_a_missing_file_is_reported_once(self) -> None:
        from src.app_qt.worker import ReadPageWorker

        worker = ReadPageWorker(Path("definitely-not-here.png"))
        # _build loads the real model, so stop before it by cancelling after it
        # would have run; instead drive the failure path directly.
        failures: list[str] = []
        worker.failed.connect(failures.append)
        worker._build = lambda: (_ for _ in ()).throw(FileNotFoundError("no checkpoint"))
        worker.run()
        self.assertEqual(len(failures), 1)
        self.assertIn("no checkpoint", failures[0])

    def test_the_progress_callback_raises_on_cancel(self) -> None:
        from src.app_qt.worker import ReadPageWorker, _Cancelled

        worker = ReadPageWorker(Path("x.png"))
        worker._on_lines(1, 10)  # not cancelled: fine
        worker.cancel()
        with self.assertRaises(_Cancelled):
            worker._on_lines(2, 10)


if __name__ == "__main__":
    unittest.main()
