"""Taking a picture of a page with the machine's own camera.

A laptop webcam is a poor scanner - it is the reason the real-page error rate
is what it is - so this screen does the two things that help most: it shows the
whole frame so the page can be squared up before the shutter, and it keeps the
capture at the camera's highest resolution rather than the viewfinder's.

The pane owns the camera and nothing else does. It is started when shown and
stopped when hidden, because a camera left running holds the device open and
keeps its light on, which looks like spying even when it is only a bug.
"""

from __future__ import annotations

from pathlib import Path
import tempfile

from PySide6.QtCore import QDateTime, Signal
from PySide6.QtMultimedia import (
    QCamera,
    QCameraDevice,
    QImageCapture,
    QMediaCaptureSession,
    QMediaDevices,
)
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


def available_cameras() -> list[QCameraDevice]:
    """Every video input the system offers, in its own order."""
    return list(QMediaDevices.videoInputs())


def capture_folder() -> Path:
    """Where a picture is put before it is read.

    The temporary folder, not the user's pictures: a page they photographed to
    read once is not something to leave lying in their library. The saved file
    is named after the moment it was taken so two pictures never collide.
    """
    folder = Path(tempfile.gettempdir()) / "intelligent-ocr-captures"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def capture_path(now: QDateTime | None = None) -> Path:
    stamp = (now or QDateTime.currentDateTime()).toString("yyyyMMdd-HHmmss")
    return capture_folder() / f"page-{stamp}.jpg"


class CameraPane(QWidget):
    """A viewfinder and a shutter. Emits ``captured`` with the file it wrote."""

    captured = Signal(Path)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._camera: QCamera | None = None
        self._session = QMediaCaptureSession(self)
        self._capture = QImageCapture(self)
        self._session.setImageCapture(self._capture)
        self._capture.imageSaved.connect(self._on_saved)
        self._capture.errorOccurred.connect(self._on_error)

        self.viewfinder = QVideoWidget()
        self.viewfinder.setMinimumHeight(240)
        self._session.setVideoOutput(self.viewfinder)

        self.hint = QLabel("Fill the frame with the page, square on, in as much light as you have.")
        self.hint.setProperty("role", "hint")
        self.hint.setWordWrap(True)

        self.picker = QComboBox()
        self.picker.currentIndexChanged.connect(self._use_camera)

        self.shutter = QPushButton("Take the picture")
        self.shutter.setProperty("role", "primary")
        self.shutter.clicked.connect(self.take)
        back = QPushButton("Cancel")
        back.clicked.connect(self.cancelled.emit)

        bottom = QHBoxLayout()
        bottom.addWidget(self.picker, 1)
        bottom.addWidget(back)
        bottom.addWidget(self.shutter)

        layout = QVBoxLayout()
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(10)
        layout.addWidget(self.hint)
        layout.addWidget(self.viewfinder, 1)
        layout.addLayout(bottom)
        self.setLayout(layout)
        self.refresh()

    # ------------------------------------------------------------- the device

    def refresh(self) -> None:
        """Re-read the device list. A camera can be plugged in after startup."""
        devices = available_cameras()
        self.picker.blockSignals(True)
        self.picker.clear()
        for device in devices:
            self.picker.addItem(device.description())
        self.picker.blockSignals(False)
        self.picker.setVisible(len(devices) > 1)
        self.shutter.setEnabled(bool(devices))
        if not devices:
            self.hint.setText("No camera found. Choose a picture or PDF instead.")
            return
        self._use_camera(0)

    def _use_camera(self, index: int) -> None:
        devices = available_cameras()
        if not 0 <= index < len(devices):
            return
        self.stop()
        self._camera = QCamera(devices[index], self)
        self._camera.errorOccurred.connect(lambda _, text: self.failed.emit(text))
        self._session.setCamera(self._camera)
        if self.isVisible():
            self._camera.start()

    def start(self) -> None:
        if self._camera is not None:
            self._camera.start()

    def stop(self) -> None:
        if self._camera is not None:
            self._camera.stop()

    # ------------------------------------------------------------ the shutter

    def take(self) -> Path | None:
        """Ask for a picture. The file arrives later, through ``captured``."""
        if self._camera is None:
            self.failed.emit("No camera found.")
            return None
        target = capture_path()
        self.shutter.setEnabled(False)
        self._capture.captureToFile(str(target))
        return target

    def _on_saved(self, _id: int, filename: str) -> None:
        self.shutter.setEnabled(True)
        self.captured.emit(Path(filename))

    def _on_error(self, _id: int, _error, message: str) -> None:
        self.shutter.setEnabled(True)
        self.failed.emit(message or "The picture could not be taken.")

    # ---------------------------------------------------------- Qt lifecycle

    def showEvent(self, event) -> None:  # noqa: N802 - Qt naming
        super().showEvent(event)
        self.start()

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt naming
        self.stop()
        super().hideEvent(event)
