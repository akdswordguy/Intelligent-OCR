"""The launch animation: logo, scan sweep, slide, KIRA.OCR.

Pure Qt, in the window process. There is no torch here and there must never be:
the splash runs while the main window is being built, and the whole reason
inference lives in a child process is that torch in this process, on a thread,
with a window on screen, corrupted the heap. See ``src/app_qt/infer_child.py``.

Three things make this harder than showing a picture.

**The GIF loops and we want it once.** ``QMovie`` has no play-once mode, so the
last frame is detected on ``frameChanged`` and the movie is stopped there.
``frameCount()`` is 0 for some encoders, in which case there is no last frame to
wait for and only the timer below ends it.

**It must never be what stops the app starting.** Every exit from this screen is
guarded by a single-shot timer, so a GIF that fails to decode, reports the wrong
frame count, or stalls mid-play costs a short wait and nothing else. If the file
is missing or unreadable, ``Splash.start`` returns None and the caller shows the
window immediately.

**The window must not appear mid-animation.** The caller has two events to wait
for - the animation finishing and the window being ready - in either order, so
the close is requested by whichever happens last. ``MINIMUM_MS`` stops the
splash flashing past when the window turns out to be quick to build.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QEasingCurve, QPropertyAnimation, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QMovie, QPainter, QPainterPath
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from src.app_qt.branding import asset_path
from src.app_qt.diagnostics import LOGGER

#: The animation is drawn at this size, aspect ratio kept.
SPLASH_WIDTH, SPLASH_HEIGHT = 720, 360
#: Matches the application palette's darkest surface.
SPLASH_BACKGROUND = "#090A0B"
CORNER_RADIUS = 14
#: However the animation behaves, the splash is gone by about this long.
SAFETY_MS = 3000
#: ... and never visible for less than this, so it cannot flash past.
MINIMUM_MS = 2600
FADE_MS = 200


class Splash(QWidget):
    """A frameless, translucent window that plays the launch animation once."""

    #: Emitted when the animation has finished, or the safety timer fired.
    finished = Signal()

    def __init__(self, movie: QMovie) -> None:
        super().__init__(None, Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setFixedSize(SPLASH_WIDTH, SPLASH_HEIGHT)

        self._done = False
        self._movie = movie
        self._fade: QPropertyAnimation | None = None

        self._label = QLabel(self)
        self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._label.setMovie(movie)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._label)

        movie.setScaledSize(self._scaled_size(movie))
        movie.frameChanged.connect(self._on_frame)

        # Whatever the animation does, this ends the splash.
        QTimer.singleShot(SAFETY_MS, self._announce)

    def _scaled_size(self, movie: QMovie) -> QSize:
        """The animation's own size, fitted into the splash, aspect kept.

        ``currentImage`` is null until a frame has been decoded, so frame 0 is
        decoded here rather than guessing the proportions.
        """
        movie.jumpToFrame(0)
        native = movie.currentImage().size()
        if not native.isValid() or native.isEmpty():
            return QSize(SPLASH_WIDTH, SPLASH_HEIGHT)
        return native.scaled(SPLASH_WIDTH, SPLASH_HEIGHT,
                             Qt.AspectRatioMode.KeepAspectRatio)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt's name
        """The dark rounded card. Translucent windows paint nothing by default."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        path = QPainterPath()
        path.addRoundedRect(self.rect().adjusted(0, 0, -1, -1), CORNER_RADIUS, CORNER_RADIUS)
        painter.fillPath(path, QColor(SPLASH_BACKGROUND))
        painter.end()

    def _on_frame(self, frame: int) -> None:
        """Stop at the last frame: QMovie would otherwise loop for ever."""
        total = self._movie.frameCount()
        if total > 0 and frame >= total - 1:
            self._movie.stop()
            self._announce()

    def _announce(self) -> None:
        """Say the animation is over, once, whoever noticed first."""
        if self._done:
            return
        self._done = True
        self.finished.emit()

    def fade_out(self, then) -> None:
        """Fade to nothing over FADE_MS, then call ``then`` and close."""
        self._movie.stop()
        animation = QPropertyAnimation(self, b"windowOpacity", self)
        animation.setDuration(FADE_MS)
        animation.setStartValue(self.windowOpacity())
        animation.setEndValue(0.0)
        animation.setEasingCurve(QEasingCurve.Type.InOutQuad)

        def done() -> None:
            self.close()
            then()

        animation.finished.connect(done)
        self._fade = animation  # a local would be collected mid-animation
        animation.start()


def load_movie(path: Path | None = None) -> QMovie | None:
    """The launch animation, or None if it cannot be played.

    None is a normal outcome, not an error: a build without the asset, or a Qt
    without the GIF plugin, should start the app rather than refuse to.
    """
    gif = path if path is not None else asset_path("kira-splash.gif")
    if not gif.is_file():
        LOGGER.info("no splash animation at %s; starting without one", gif)
        return None
    movie = QMovie(str(gif))
    # isValid() only says Qt found a handler for the format, not that the
    # frames decode: a truncated GIF passes it and then plays nothing, which
    # would make every launch wait out the safety timer behind a blank card.
    # Decoding frame 0 is the cheapest question that distinguishes the two.
    if not movie.isValid() or not movie.jumpToFrame(0) or movie.currentImage().isNull():
        LOGGER.warning("splash animation at %s will not play; starting without one", gif)
        return None
    return movie


def show_splash() -> Splash | None:
    """Build, centre and show the splash, or return None if there is none."""
    movie = load_movie()
    if movie is None:
        return None
    splash = Splash(movie)
    screen = splash.screen()
    if screen is not None:
        geometry = screen.availableGeometry()
        splash.move(geometry.center() - splash.rect().center())
    splash.show()
    movie.start()
    LOGGER.info("splash: %s frames", movie.frameCount() or "an unknown number of")
    return splash
