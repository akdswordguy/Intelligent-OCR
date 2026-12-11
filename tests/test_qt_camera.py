"""The camera screen, without taking a picture.

A real capture needs a device and a person pointing it, so what is tested here
is everything around the shutter: the device list, where a picture is put, the
no-camera path, and that a captured file is treated exactly like a chosen one.
These tests pass whether or not this machine has a webcam.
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

from PySide6.QtCore import QDateTime  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from src.app_qt.camera import CameraPane, available_cameras, capture_folder, capture_path  # noqa: E402


class CaptureFileTests(unittest.TestCase):
    def test_pictures_go_to_a_temporary_folder_not_the_users_pictures(self) -> None:
        import tempfile

        folder = capture_folder()
        self.assertTrue(folder.is_dir())
        self.assertTrue(
            str(folder).startswith(tempfile.gettempdir()),
            f"{folder} should sit under the temporary folder",
        )

    def test_the_name_carries_the_moment_it_was_taken(self) -> None:
        when = QDateTime.fromString("2026-12-11T09:05:07", "yyyy-MM-ddTHH:mm:ss")
        self.assertEqual(capture_path(when).name, "page-20261211-090507.jpg")

    def test_two_pictures_a_second_apart_do_not_collide(self) -> None:
        first = QDateTime.fromString("2026-12-11T09:05:07", "yyyy-MM-ddTHH:mm:ss")
        second = first.addSecs(1)
        self.assertNotEqual(capture_path(first), capture_path(second))


class PaneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.pane = CameraPane()

    def tearDown(self) -> None:
        self.pane.stop()
        self.pane.deleteLater()

    def test_the_shutter_matches_whether_a_camera_exists(self) -> None:
        self.assertEqual(self.pane.shutter.isEnabled(), bool(available_cameras()))

    def test_the_device_picker_is_hidden_unless_there_is_a_choice(self) -> None:
        self.assertEqual(self.pane.picker.isVisible(), False)  # never visible while unshown
        self.assertEqual(self.pane.picker.count(), len(available_cameras()))

    def test_with_no_camera_the_hint_says_so_instead_of_leaving_it_blank(self) -> None:
        import src.app_qt.camera as camera_module

        original = camera_module.available_cameras
        camera_module.available_cameras = lambda: []
        try:
            pane = CameraPane()
        finally:
            camera_module.available_cameras = original
        self.assertFalse(pane.shutter.isEnabled())
        self.assertIn("No camera", pane.hint.text())
        pane.deleteLater()

    def test_the_shutter_refuses_rather_than_crashes_with_no_camera(self) -> None:
        said: list[str] = []
        self.pane.failed.connect(said.append)
        self.pane._camera = None
        self.assertIsNone(self.pane.take())
        self.assertEqual(said, ["No camera found."])

    def test_a_saved_picture_is_announced_as_a_path(self) -> None:
        seen: list[Path] = []
        self.pane.captured.connect(seen.append)
        self.pane._on_saved(1, str(capture_folder() / "page-test.jpg"))
        self.assertEqual(seen, [capture_folder() / "page-test.jpg"])
        self.assertTrue(self.pane.shutter.isEnabled(), "the shutter must come back")


class WindowTests(unittest.TestCase):
    """The window's side: a picture taken is a file chosen."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        import tempfile

        from src.app_qt.main_window import MainWindow

        self.window = MainWindow(dictionary_path=Path(tempfile.gettempdir()) / "ocr_cam_test.txt")

    def tearDown(self) -> None:
        self.window.close()
        self.window.deleteLater()

    def test_there_is_a_camera_screen(self) -> None:
        from src.app_qt.main_window import CAMERA

        self.assertEqual(self.window.screens.count(), CAMERA + 1)

    def test_a_captured_picture_becomes_the_source_and_enables_reading(self) -> None:
        from src.app_qt.main_window import START

        self.window._on_captured(Path("page-20261211-090507.jpg"))
        self.assertEqual(self.window.source, Path("page-20261211-090507.jpg"))
        self.assertTrue(self.window.read_button.isEnabled())
        self.assertEqual(self.window.screens.currentIndex(), START)

    def test_cancelling_goes_back_to_the_start(self) -> None:
        from src.app_qt.main_window import CAMERA, START

        if self.window.camera is None:
            self.skipTest("no multimedia in this build")
        self.window.screens.setCurrentIndex(CAMERA)
        self.window.camera.cancelled.emit()
        self.assertEqual(self.window.screens.currentIndex(), START)

    def test_the_camera_is_not_left_running_when_the_screen_is_left(self) -> None:
        """A camera held open keeps its light on, which looks like spying."""
        if self.window.camera is None:
            self.skipTest("no multimedia in this build")
        from PySide6.QtGui import QHideEvent

        stopped: list[bool] = []
        self.window.camera.stop = lambda: stopped.append(True)
        self.window.camera.hideEvent(QHideEvent())
        self.assertEqual(stopped, [True])


if __name__ == "__main__":
    unittest.main()
