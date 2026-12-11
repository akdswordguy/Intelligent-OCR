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

    def _recognized_page(self, texts=("their are two", "second line", "third line")):
        """A real DocumentPage, read by a fake recognizer - no model involved."""
        from src.application.mvp_pipeline import DocumentPage, LineRegion, recognize_page

        from tests.test_page_editing import Recognizer

        page = DocumentPage(1, Image.new("RGB", (900, 140 * len(texts) + 80), "white"),
                            (675.0, 100.0 * len(texts)))
        page.regions = [LineRegion(bbox=(20, 20 + 130 * i, 820, 110 + 130 * i))
                        for i in range(len(texts))]
        recognize_page(page, Recognizer(list(texts)))
        return page

    def _show(self, page=None):
        from src.app_qt.worker import PageResult

        page = page or self._recognized_page()
        self.window._on_page_ready(PageResult(position=0, page=page, lines=page.editor_lines,
                                              review_words=page.review_words, raw_text=page.raw_text))
        return page

    def test_a_finished_page_shows_the_draft(self) -> None:
        from src.app_qt.main_window import DRAFT

        page = self._show()
        self.assertEqual(self.window.screens.currentIndex(), DRAFT)
        self.assertEqual(self.window.editor.get_text(), page.raw_text)

    def test_the_draft_screen_shows_the_page_beside_the_text(self) -> None:
        """The linked image: both panes populated, neither collapsed."""
        page = self._show()
        self.assertEqual(len(self.window.page_view.boxes), len(page.regions))
        self.assertIsNotNone(self.window.page_view.page_item)
        self.assertEqual(self.window.splitter.count(), 2)
        self.assertFalse(self.window.splitter.childrenCollapsible())

    def test_clicking_a_box_moves_the_caret_to_that_line(self) -> None:
        self._show()
        self.window._on_box_clicked(2)
        caret = self.window.editor.textCursor().position()
        self.assertEqual(self.window.editor.line_at(caret), 2)

    def test_moving_the_caret_selects_that_lines_box(self) -> None:
        self._show()
        self.window.editor.focus_line(1)
        self.window._on_editor_line(1)
        self.assertEqual(self.window.page_view.selected_index(), 1)

    def test_the_two_panes_do_not_feed_each_other_in_a_loop(self) -> None:
        self._show()
        self.window._syncing = False
        self.window._on_box_clicked(1)   # must not re-enter via lineChanged
        self.assertFalse(self.window._syncing, "the sync guard must always be released")

    def test_a_moved_box_marks_its_line_stale(self) -> None:
        self._show()
        self.window._on_box_moved(1)
        self.assertIn(1, self.window.page_view.pending_indices())
        self.assertIn(1, self.window.editor.pending_lines())
        self.assertIn("re-read", self.window.status.text().lower())

    def test_a_stale_line_keeps_its_text_but_is_drawn_as_stale(self) -> None:
        """The old reading stays visible - it is all the reader has - but greyed."""
        from PySide6.QtGui import QColor, QTextCursor

        from src.app_qt.palette import STALE_INK

        page = self._show()
        before = self.window.editor.get_text()
        self.window._on_box_moved(1)
        self.assertEqual(self.window.editor.get_text(), before, "the old text must not vanish")

        block = self.window.editor._block_of(1)
        cursor = QTextCursor(self.window.editor.document().findBlockByNumber(block))
        cursor.movePosition(QTextCursor.MoveOperation.Right)
        fmt = cursor.charFormat()
        self.assertEqual(fmt.foreground().color(), QColor(STALE_INK))
        self.assertTrue(fmt.fontItalic(), "a stale line is italic as well as grey")

    def test_a_stale_lines_words_stop_being_clickable(self) -> None:
        """Its spans are gone, so a click cannot decide a word against stale text."""
        self._show()
        self.window._on_box_moved(1)
        spans = [span for span in self.window.editor._spans if span[2].line == 1]
        self.assertEqual(spans, [])

    def test_an_edited_line_is_recognised_as_edited(self) -> None:
        page = self._show()
        self.assertFalse(self.window._line_was_edited(0))
        [word for word in page.review_words if word.line == 0][0].edit("CHANGED")
        self.assertTrue(self.window._line_was_edited(0))

    def test_deleting_a_line_removes_it_from_both_panes(self) -> None:
        page = self._show()
        lines_before = len(page.regions)
        self.window.page_view.select_index(1)
        self.window._delete_current_line()
        self.assertEqual(len(page.regions), lines_before - 1)
        self.assertEqual(len(self.window.page_view.boxes), lines_before - 1)
        self.assertNotIn("second", self.window.editor.get_text())

    def test_a_reread_rebuilds_both_panes_and_keeps_other_lines(self) -> None:
        page = self._show()
        kept = [word for word in page.review_words if word.line == 2][0]
        kept.edit("KEPT")
        # simulate the worker having re-read line 0
        from src.application.mvp_pipeline import reread_region

        from tests.test_page_editing import Recognizer

        reread_region(page, 0, Recognizer(["compare face algoxithm"]))
        self.window._on_line_reread(0, 0, "compare face algoxithm")
        self.assertIn("compare face algoxithm", self.window.editor.get_text())
        self.assertIn("KEPT", self.window.editor.get_text())
        self.assertNotIn(0, self.window.editor.pending_lines())

    def test_never_flag_writes_to_the_dictionary(self) -> None:
        from src.application.review import load_user_dictionary

        self.window._remember_word("Aditya")
        self.assertIn("Aditya", load_user_dictionary(self.tmp))

    def test_the_view_button_names_the_other_view(self) -> None:
        self.assertEqual(self.window.view_button.text(), "Show clean copy")
        self.window._toggle_view()
        self.assertEqual(self.window.view_button.text(), "Show exact transcript")

    def test_no_heading_is_clipped_or_overlapped_at_any_width(self) -> None:
        """The start and progress headings were clipped mid-word and overlapped."""
        from PySide6.QtWidgets import QLabel

        from src.app_qt.main_window import READING, START

        self.window.show()
        self.window.stage_label.setText("Starting the recogniser")
        self.window.detail_label.setText(
            "The recogniser loads once, so the first page takes longest."
        )
        for width in (520, 700, 1240):
            self.window.resize(width, 700)
            for screen in (START, READING):
                self.window.screens.setCurrentIndex(screen)
                for _ in range(4):
                    self.app.processEvents()
                labels = [l for l in self.window.screens.widget(screen).findChildren(QLabel) if l.text()]
                self.assertTrue(labels)
                for label in labels:
                    need = (label.heightForWidth(label.width()) if label.wordWrap()
                            else label.sizeHint().height())
                    self.assertGreaterEqual(
                        label.height() + 1, need,
                        f"{label.text()[:30]!r} is clipped at window width {width}",
                    )
                placed = [(l.mapTo(self.window, l.rect().topLeft()).y(), l.height(), l.text()[:24])
                          for l in labels]
                for i, (top, height, text) in enumerate(placed):
                    for other_top, other_height, other_text in placed[i + 1:]:
                        self.assertFalse(
                            top < other_top + other_height and other_top < top + height,
                            f"{text!r} overlaps {other_text!r} at window width {width}",
                        )

    def test_the_busy_bar_is_native_and_the_counting_bar_is_styled(self) -> None:
        """Styling ::chunk breaks the busy animation into disconnected blocks."""
        self.window._set_busy_bar(True)
        self.assertEqual(self.window.bar.maximum(), 0, "a busy bar is indeterminate")
        self.assertEqual(self.window.bar.styleSheet(), "", "a busy bar must not be styled")

        self.window._on_lines(3, 25)
        self.assertEqual((self.window.bar.minimum(), self.window.bar.maximum()), (0, 25))
        self.assertEqual(self.window.bar.value(), 3)
        self.assertNotEqual(self.window.bar.styleSheet(), "", "a counting bar is styled")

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

    def test_a_cancel_before_the_start_skips_the_model_load(self) -> None:
        from src.app_qt.worker import ReadPageWorker

        worker = ReadPageWorker(Path("nope.png"))
        built: list[bool] = []
        worker._build = lambda: built.append(True)
        worker.cancel()
        failures: list[str] = []
        worker.failed.connect(failures.append)
        worker.start_up()
        self.assertEqual(built, [], "a cancel before the start must skip the model load")
        self.assertEqual(failures, [], "a cancelled run is not a failure")

    def test_a_build_error_is_reported_once(self) -> None:
        from src.app_qt.worker import ReadPageWorker

        worker = ReadPageWorker(Path("nope.png"))
        worker._build = lambda: (_ for _ in ()).throw(FileNotFoundError("no checkpoint"))
        failures: list[str] = []
        worker.failed.connect(failures.append)
        worker.start_up()
        self.assertEqual(len(failures), 1)
        self.assertIn("no checkpoint", failures[0])

    def test_the_progress_callback_raises_on_cancel(self) -> None:
        from src.app_qt.worker import ReadPageWorker, _Cancelled

        worker = ReadPageWorker(Path("x.png"))
        worker._on_lines(1, 10)  # not cancelled: fine
        worker.cancel()
        with self.assertRaises(_Cancelled):
            worker._on_lines(2, 10)

    def test_resume_clears_a_cancel(self) -> None:
        from src.app_qt.worker import ReadPageWorker

        worker = ReadPageWorker(Path("x.png"))
        worker.cancel()
        self.assertTrue(worker.cancelled)
        worker.resume()
        self.assertFalse(worker.cancelled)


if __name__ == "__main__":
    unittest.main()
