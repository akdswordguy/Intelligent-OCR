"""Logging that survives the two ways a packaged GUI app dies quietly.

A windowed PyInstaller build has no console: ``sys.stdout`` and ``sys.stderr``
are ``None``. So the two failures that matter both leave nothing behind.

1. **A Python exception off the main thread.** The worker catches ``Exception``
   and shows a dialog, but anything outside that - an exception in a Qt slot, in
   a callback, or a ``BaseException`` - unwinds into C++ and the traceback goes
   to a stream that does not exist.
2. **A hard crash.** An access violation in a DLL (Qt plugin, OpenBLAS, MuPDF,
   torch) kills the process outright. No Python code runs afterwards, so no
   ``except`` and no ``atexit`` can report it. Only ``faulthandler``, which
   writes from the signal handler to a file descriptor it opened in advance,
   gets anything out.

So everything here is set up **before the application starts**, writes to a real
file, and is flushed on every record. The log is at
``%LOCALAPPDATA%\\IntelligentOCR\\logs``, beside the model cache.

Nothing in here depends on Qt, so it is installed before Qt is imported.
"""

from __future__ import annotations

import faulthandler
import logging
import os
import platform
import sys
import threading
from datetime import datetime
from pathlib import Path

LOGGER = logging.getLogger("intelligent_ocr")
KEEP_LOGS = 10  # the last ten runs; a log is a few KB unless something went wrong

_crash_file = None  # kept open for faulthandler's lifetime, deliberately global


def log_dir() -> Path:
    """``%LOCALAPPDATA%\\IntelligentOCR\\logs``, beside the model cache."""
    from src.app_qt.model_store import cache_root

    return cache_root() / "logs"


def _prune(folder: Path) -> None:
    logs = sorted(folder.glob("run-*.log"), key=lambda path: path.name)
    for stale in logs[:-KEEP_LOGS]:
        try:
            stale.unlink()
        except OSError:
            pass  # a locked or vanished log is not worth failing a launch over


class _StreamToLog:
    """Stands in for a missing stdout/stderr so a stray print cannot crash us.

    A windowed build gives None for both, and ``print`` to None raises. Any
    library that writes to stderr - a warning, a progress bar - would take the
    app down with it, in a place with no traceback.
    """

    def __init__(self, level: int) -> None:
        self._level = level
        self._buffer = ""

    def write(self, text: str) -> int:
        self._buffer += text
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            if line.strip():
                LOGGER.log(self._level, "[stream] %s", line)
        return len(text)

    def flush(self) -> None:
        if self._buffer.strip():
            LOGGER.log(self._level, "[stream] %s", self._buffer)
        self._buffer = ""

    def isatty(self) -> bool:
        return False


def start_logging(tag: str = "run", *, level: int = logging.INFO) -> Path:
    """Install file logging, faulthandler and the exception hooks. Returns the log path.

    Safe to call twice; the second call returns the same path and adds nothing.
    """
    global _crash_file

    folder = log_dir()
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = folder / f"{tag}-{stamp}.log"

    if any(getattr(handler, "_intelligent_ocr", False) for handler in LOGGER.handlers):
        return Path(getattr(LOGGER.handlers[0], "baseFilename", path))

    handler = logging.FileHandler(path, encoding="utf-8", delay=False)
    handler.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)-7s [%(threadName)s] %(name)s: %(message)s"
    ))
    handler._intelligent_ocr = True  # so a second call recognises its own work
    LOGGER.addHandler(handler)
    LOGGER.setLevel(level)
    LOGGER.propagate = False
    # The root logger too: transformers and urllib log through their own names.
    logging.getLogger().addHandler(handler)
    logging.getLogger().setLevel(logging.WARNING)

    # faulthandler needs its own file, not the logging handler's: it writes from
    # a signal handler, where acquiring the logging lock could deadlock.
    _crash_file = (folder / f"{tag}-{stamp}.crash.log").open("w", encoding="utf-8")
    faulthandler.enable(file=_crash_file, all_threads=True)

    if sys.stdout is None:
        sys.stdout = _StreamToLog(logging.INFO)
    if sys.stderr is None:
        sys.stderr = _StreamToLog(logging.ERROR)

    def on_exception(kind, value, trace) -> None:
        LOGGER.critical("unhandled exception on the main thread",
                        exc_info=(kind, value, trace))

    def on_thread_exception(args) -> None:
        LOGGER.critical("unhandled exception on thread %s", args.thread,
                        exc_info=(args.exc_type, args.exc_value, args.exc_traceback))

    sys.excepthook = on_exception
    threading.excepthook = on_thread_exception

    LOGGER.info("Intelligent OCR starting")
    LOGGER.info("frozen=%s python=%s", bool(getattr(sys, "frozen", False)),
                sys.version.split()[0])
    LOGGER.info("platform=%s", platform.platform())
    LOGGER.info("executable=%s", sys.executable)
    LOGGER.info("log=%s crash=%s", path, _crash_file.name)
    _prune(folder)
    return path


def stop_logging() -> None:
    """Close the log and the crash file, and put the hooks back.

    The app never needs this - it logs until the process ends. Tests do: the
    crash file is held open on purpose, so on Windows a temporary folder cannot
    be deleted while it lives, and a test that cannot clean up after itself
    fails the next one.
    """
    global _crash_file

    import faulthandler

    for logger in (LOGGER, logging.getLogger()):
        for handler in list(logger.handlers):
            if getattr(handler, "_intelligent_ocr", False):
                handler.close()
                logger.removeHandler(handler)
    faulthandler.disable()
    if _crash_file is not None:
        _crash_file.close()
        _crash_file = None
    sys.excepthook = sys.__excepthook__
    if isinstance(sys.stdout, _StreamToLog):
        sys.stdout = None
    if isinstance(sys.stderr, _StreamToLog):
        sys.stderr = None


def install_qt_handler() -> None:
    """Send Qt's own messages to the log. Called once Qt is importable.

    Qt reports a missing plugin or a failed platform through this channel and
    nowhere else, and ``qFatal`` arrives here just before the process dies -
    which is exactly the message worth having when an app closes silently.
    """
    from PySide6.QtCore import QtMsgType, qInstallMessageHandler

    levels = {
        QtMsgType.QtDebugMsg: logging.DEBUG,
        QtMsgType.QtInfoMsg: logging.INFO,
        QtMsgType.QtWarningMsg: logging.WARNING,
        QtMsgType.QtCriticalMsg: logging.ERROR,
        QtMsgType.QtFatalMsg: logging.CRITICAL,
    }

    def handler(kind, context, message) -> None:
        LOGGER.log(levels.get(kind, logging.INFO), "[qt] %s", message)
        if kind == QtMsgType.QtFatalMsg:
            for stream in (_crash_file,):
                if stream is not None:
                    stream.write(f"qFatal: {message}\n")
                    stream.flush()

    qInstallMessageHandler(handler)


def log_exception(where: str, error: BaseException) -> None:
    """Record an exception that is being handled, so a dialog is not the only trace."""
    LOGGER.error("%s: %s", where, error, exc_info=error)
