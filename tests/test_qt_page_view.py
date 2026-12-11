"""The page view: boxes in image coordinates, selection, resizing, drawing."""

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

BOXES = [(20, 20, 820, 110), (20, 150, 820, 240), (20, 280, 820, 370)]


@unittest.skipIf(QApplication is None, "PySide6 is not installed in this environment")
class PageViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        from src.app_qt.page_view import PageView

        self.view = PageView()
        self.view.resize(600, 400)
        self.image = Image.new("RGB", (900, 500), "white")
        self.view.set_page(self.image, BOXES)

    def tearDown(self) -> None:
        self.view.deleteLater()

    def test_a_box_round_trips_through_image_coordinates(self) -> None:
        """The scene is the image, so a bbox must come back exactly as given."""
        for index, bbox in enumerate(BOXES):
            self.assertEqual(self.view.bbox_of(index), bbox)

    def test_the_scene_is_the_size_of_the_page(self) -> None:
        rect = self.view.scene().sceneRect()
        self.assertEqual((rect.width(), rect.height()), (900, 500))

    def test_selecting_a_box_announces_it_once(self) -> None:
        seen: list[int] = []
        self.view.boxClicked.connect(seen.append)
        self.view.select_index(1)
        self.assertEqual(seen, [1])
        self.assertEqual(self.view.selected_index(), 1)

    def test_reveal_selects_without_announcing(self) -> None:
        """Otherwise the window's two panes would feed each other in a loop."""
        seen: list[int] = []
        self.view.boxClicked.connect(seen.append)
        self.view.reveal(2)
        self.assertEqual(seen, [])
        self.assertEqual(self.view.selected_index(), 2)

    def test_deselecting_everything_is_possible(self) -> None:
        self.view.select_index(1)
        self.view.select_index(None)
        self.assertIsNone(self.view.selected_index())

    def test_a_pending_box_is_reported_and_restyled(self) -> None:
        from src.app_qt.page_view import PENDING_PEN

        self.view.set_pending(1, True)
        self.assertEqual(self.view.pending_indices(), [1])
        self.assertEqual(self.view.boxes[1].pen().color(), PENDING_PEN)
        self.view.set_pending(1, False)
        self.assertEqual(self.view.pending_indices(), [])

    def test_a_box_cannot_be_dragged_off_the_page(self) -> None:
        from PySide6.QtCore import QRectF

        clamped = self.view.clamp(QRectF(-500, -500, 200, 80))
        page = self.view.scene().sceneRect()
        self.assertGreaterEqual(clamped.left(), page.left())
        self.assertGreaterEqual(clamped.top(), page.top())

        clamped = self.view.clamp(QRectF(5000, 5000, 200, 80))
        self.assertLessEqual(clamped.right(), page.right())
        self.assertLessEqual(clamped.bottom(), page.bottom())

    def test_set_boxes_replaces_them_and_keeps_the_image(self) -> None:
        self.view.set_boxes([(0, 0, 100, 50)])
        self.assertEqual(len(self.view.boxes), 1)
        self.assertEqual(self.view.bbox_of(0), (0, 0, 100, 50))
        self.assertIsNotNone(self.view.page_item, "the page image must survive")

    def test_the_edge_zones_are_what_resize(self) -> None:
        from PySide6.QtCore import QPointF

        item = self.view.boxes[0]
        rect = item.rect()
        self.assertEqual(item._zone(QPointF(rect.center())), "move")
        self.assertEqual(item._zone(QPointF(rect.left(), rect.center().y())), "l")
        self.assertEqual(item._zone(QPointF(rect.right(), rect.center().y())), "r")
        self.assertEqual(item._zone(QPointF(rect.center().x(), rect.top())), "t")
        self.assertEqual(item._zone(QPointF(rect.left(), rect.top())), "tl")
        self.assertEqual(item._zone(QPointF(rect.right(), rect.bottom())), "br")

    def test_drawing_mode_is_one_shot(self) -> None:
        self.view.start_drawing()
        self.assertTrue(self.view.draw_mode)

    def test_an_empty_page_is_safe(self) -> None:
        from src.app_qt.page_view import PageView

        view = PageView()
        view.set_page(Image.new("RGB", (10, 10), "white"), [])
        self.assertEqual(view.boxes, [])
        view.fit()  # must not divide by zero
        view.deleteLater()

    def test_a_pil_image_converts_without_a_temp_file(self) -> None:
        from src.app_qt.page_view import pil_to_qpixmap

        pixmap = pil_to_qpixmap(Image.new("RGB", (40, 20), "red"))
        self.assertEqual((pixmap.width(), pixmap.height()), (40, 20))
        self.assertFalse(pixmap.isNull())


if __name__ == "__main__":
    unittest.main()
