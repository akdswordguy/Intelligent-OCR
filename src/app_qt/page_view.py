"""The page image with its line boxes: the left half of the review screen.

This is the linked image INTELLIGENT_REVIEW_SPEC asks for. The reader needs to
check a word against the handwriting, which means the picture and the text have
to sit side by side and point at each other.

The scene's coordinates **are** the image's pixel coordinates, so a box's
``QRectF`` converts to a ``LineRegion.bbox`` by rounding and nothing else. That
is the whole reason this uses a ``QGraphicsView``: zooming and fitting then cost
nothing, and no code has to convert between widget pixels and image pixels.

A box can be dragged, resized from any edge or corner, added or deleted. Every
one of those is a change to where the text came from, so each emits a signal and
the window decides what it means - this widget never re-reads anything itself.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QImage, QPen, QPixmap
from PySide6.QtWidgets import (
    QGraphicsItem,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
)

# How near an edge counts as "grab to resize" rather than "grab to move",
# in scene (image) pixels, scaled by the current zoom so it stays usable.
EDGE_GRAB = 10.0
MIN_SIZE = 8.0

NORMAL_PEN = QColor("#2f5fd0")
SELECTED_PEN = QColor("#d08b2f")
PENDING_PEN = QColor("#c23b3b")  # box changed, line not re-read yet
FILL = QColor(47, 95, 208, 26)
SELECTED_FILL = QColor(208, 139, 47, 46)
PENDING_FILL = QColor(194, 59, 59, 40)


def pil_to_qpixmap(image) -> QPixmap:
    """A PIL image as a QPixmap, without going through a temporary file."""
    rgb = image.convert("RGBA")
    data = rgb.tobytes("raw", "RGBA")
    qimage = QImage(data, rgb.width, rgb.height, QImage.Format.Format_RGBA8888)
    # copy(), because QImage does not take ownership of `data` and the bytes
    # object is free the moment this function returns.
    return QPixmap.fromImage(qimage.copy())


class BoxItem(QGraphicsRectItem):
    """One line's rectangle: movable, resizable from any edge, and selectable."""

    def __init__(self, index: int, rect: QRectF, view: "PageView") -> None:
        super().__init__(rect)
        self.index = index
        self.view = view
        self.pending = False
        self._grab: str | None = None
        self._origin = QRectF()
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, True)
        self.setAcceptHoverEvents(True)
        self.setZValue(10)
        self.restyle()

    # ------------------------------------------------------------------ paint

    def restyle(self) -> None:
        selected = self.isSelected()
        if self.pending:
            pen, fill = PENDING_PEN, PENDING_FILL
        elif selected:
            pen, fill = SELECTED_PEN, SELECTED_FILL
        else:
            pen, fill = NORMAL_PEN, FILL
        width = 3.0 if selected else 2.0
        self.setPen(QPen(pen, width / max(self.view.zoom, 0.01)))
        self.setBrush(QBrush(fill))

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemSelectedChange:
            # restyle after the flag lands, not before
            self.pending = self.pending
        return super().itemChange(change, value)

    # ------------------------------------------------------------- the grips

    def _zone(self, pos: QPointF) -> str:
        """Which part of the box a point is on: an edge, a corner, or inside."""
        rect = self.rect()
        margin = EDGE_GRAB / max(self.view.zoom, 0.01)
        left = abs(pos.x() - rect.left()) <= margin
        right = abs(pos.x() - rect.right()) <= margin
        top = abs(pos.y() - rect.top()) <= margin
        bottom = abs(pos.y() - rect.bottom()) <= margin
        vertical = "t" if top else ("b" if bottom else "")
        horizontal = "l" if left else ("r" if right else "")
        return (vertical + horizontal) or "move"

    def hoverMoveEvent(self, event) -> None:  # noqa: N802 - Qt naming
        cursors = {
            "tl": Qt.CursorShape.SizeFDiagCursor, "br": Qt.CursorShape.SizeFDiagCursor,
            "tr": Qt.CursorShape.SizeBDiagCursor, "bl": Qt.CursorShape.SizeBDiagCursor,
            "t": Qt.CursorShape.SizeVerCursor, "b": Qt.CursorShape.SizeVerCursor,
            "l": Qt.CursorShape.SizeHorCursor, "r": Qt.CursorShape.SizeHorCursor,
            "move": Qt.CursorShape.SizeAllCursor,
        }
        self.setCursor(cursors[self._zone(event.pos())])
        super().hoverMoveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if event.button() == Qt.MouseButton.LeftButton:
            self._grab = self._zone(event.pos())
            self._origin = self.rect()
            self.view.select_index(self.index)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if self._grab is None:
            super().mouseMoveEvent(event)
            return
        delta = event.pos() - event.buttonDownPos(Qt.MouseButton.LeftButton)
        rect = QRectF(self._origin)
        if self._grab == "move":
            rect.translate(delta)
        else:
            if "l" in self._grab:
                rect.setLeft(min(rect.left() + delta.x(), rect.right() - MIN_SIZE))
            if "r" in self._grab:
                rect.setRight(max(rect.right() + delta.x(), rect.left() + MIN_SIZE))
            if "t" in self._grab:
                rect.setTop(min(rect.top() + delta.y(), rect.bottom() - MIN_SIZE))
            if "b" in self._grab:
                rect.setBottom(max(rect.bottom() + delta.y(), rect.top() + MIN_SIZE))
        self.setRect(self.view.clamp(rect))
        event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if self._grab is not None:
            self._grab = None
            if self.rect() != self._origin:
                self.view.boxGeometryChanged.emit(self.index)
            event.accept()
            return
        super().mouseReleaseEvent(event)


class PageView(QGraphicsView):
    """The page, its boxes, and the gestures that change them."""

    boxClicked = Signal(int)  # a box was selected, by index
    boxGeometryChanged = Signal(int)  # a box was moved or resized
    boxAdded = Signal(object)  # a new QRectF, in image coordinates
    boxDoubleClicked = Signal(int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.page_item: QGraphicsPixmapItem | None = None
        self.boxes: list[BoxItem] = []
        self.zoom = 1.0
        self._drawing_from: QPointF | None = None
        self._draft_rect: QGraphicsRectItem | None = None
        self.draw_mode = False

        self.setRenderHints(self.renderHints())
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setBackgroundBrush(QColor("#f1f1f4"))
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)

    # ------------------------------------------------------------------ setup

    def set_page(self, image, boxes: list[tuple[int, int, int, int]]) -> None:
        """Show a PIL page image and one rectangle per line, in reading order."""
        self._scene.clear()
        self.boxes = []
        pixmap = pil_to_qpixmap(image)
        self.page_item = self._scene.addPixmap(pixmap)
        self.page_item.setZValue(0)
        self._scene.setSceneRect(QRectF(pixmap.rect()))
        for index, bbox in enumerate(boxes):
            self._add_item(index, QRectF(*self._as_rect(bbox)))
        self.fit()

    @staticmethod
    def _as_rect(bbox: tuple[int, int, int, int]) -> tuple[float, float, float, float]:
        left, top, right, bottom = bbox
        return float(left), float(top), float(right - left), float(bottom - top)

    def _add_item(self, index: int, rect: QRectF) -> BoxItem:
        item = BoxItem(index, rect, self)
        self._scene.addItem(item)
        self.boxes.append(item)
        return item

    def set_boxes(self, boxes: list[tuple[int, int, int, int]]) -> None:
        """Replace every box, keeping the page image. Indices are positional."""
        for item in self.boxes:
            self._scene.removeItem(item)
        self.boxes = []
        for index, bbox in enumerate(boxes):
            self._add_item(index, QRectF(*self._as_rect(bbox)))

    def bbox_of(self, index: int) -> tuple[int, int, int, int] | None:
        for item in self.boxes:
            if item.index == index:
                rect = item.rect()
                return (round(rect.left()), round(rect.top()), round(rect.right()), round(rect.bottom()))
        return None

    def clamp(self, rect: QRectF) -> QRectF:
        """Keep a box inside the page; a crop outside it has no pixels to read."""
        page = self._scene.sceneRect()
        moved = QRectF(rect)
        if moved.left() < page.left():
            moved.moveLeft(page.left())
        if moved.top() < page.top():
            moved.moveTop(page.top())
        if moved.right() > page.right():
            moved.moveRight(page.right())
        if moved.bottom() > page.bottom():
            moved.moveBottom(page.bottom())
        return moved

    # -------------------------------------------------------------- selection

    def select_index(self, index: int | None) -> None:
        """Highlight one box (or none) and announce it."""
        for item in self.boxes:
            item.setSelected(item.index == index)
            item.restyle()
        if index is not None:
            self.boxClicked.emit(index)

    def selected_index(self) -> int | None:
        for item in self.boxes:
            if item.isSelected():
                return item.index
        return None

    def reveal(self, index: int) -> None:
        """Scroll a box into view and select it, without emitting a click."""
        for item in self.boxes:
            item.setSelected(item.index == index)
            item.restyle()
            if item.index == index:
                self.ensureVisible(item, 40, 40)

    def set_pending(self, index: int, pending: bool) -> None:
        """Mark a line's box as changed-but-not-re-read, so stale text is visible as stale."""
        for item in self.boxes:
            if item.index == index:
                item.pending = pending
                item.restyle()

    def pending_indices(self) -> list[int]:
        return sorted(item.index for item in self.boxes if item.pending)

    # ------------------------------------------------------------------- zoom

    def fit(self) -> None:
        if self.page_item is None:
            return
        self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self.zoom = self.transform().m11()
        for item in self.boxes:
            item.restyle()

    def zoom_by(self, factor: float) -> None:
        self.scale(factor, factor)
        self.zoom = self.transform().m11()
        for item in self.boxes:
            item.restyle()

    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.zoom_by(1.15 if event.angleDelta().y() > 0 else 1 / 1.15)
            event.accept()
            return
        super().wheelEvent(event)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt naming
        super().resizeEvent(event)
        self.fit()

    # --------------------------------------------------------- drawing a box

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if self.draw_mode and event.button() == Qt.MouseButton.LeftButton:
            self._drawing_from = self.mapToScene(event.position().toPoint())
            self._draft_rect = self._scene.addRect(
                QRectF(self._drawing_from, self._drawing_from),
                QPen(SELECTED_PEN, 2.0 / max(self.zoom, 0.01)), QBrush(SELECTED_FILL),
            )
            self._draft_rect.setZValue(20)
            event.accept()
            return
        if not self.itemAt(event.position().toPoint()):
            self.select_index(None)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if self._draft_rect is not None and self._drawing_from is not None:
            here = self.mapToScene(event.position().toPoint())
            self._draft_rect.setRect(self.clamp(QRectF(self._drawing_from, here).normalized()))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if self._draft_rect is not None:
            rect = self._draft_rect.rect()
            self._scene.removeItem(self._draft_rect)
            self._draft_rect = None
            self._drawing_from = None
            self.draw_mode = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
            if rect.width() >= MIN_SIZE and rect.height() >= MIN_SIZE:
                self.boxAdded.emit(rect)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 - Qt naming
        index = self.selected_index()
        item = self.itemAt(event.position().toPoint())
        if isinstance(item, BoxItem):
            index = item.index
        if index is not None:
            self.boxDoubleClicked.emit(index)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def start_drawing(self) -> None:
        """Next drag on the page draws a new box instead of selecting one."""
        self.draw_mode = True
        self.setCursor(Qt.CursorShape.CrossCursor)
