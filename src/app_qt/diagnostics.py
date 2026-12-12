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
#: Set by the app for its reader child, so both append to one log.
LOG_PATH_ENV = "INTELLIGENT_OCR_LOG"

_crash_file = None  # kept open for faulthandler's lifetime, deliberately global


def log_dir() -> Path:
    """``%LOCALAPPDATA%\\IntelligentOCR\\logs``, beside the model cache."""
    from src.app_qt.model_store import cache_root

    return cache_root() / "logs"


def _prune(folder: Path, tag: str = "run") -> None:
    """Keep the last ``KEEP_LOGS`` runs of this tag, crash files included.

    Per tag, because a self-test run must not push out the log of the GUI run
    somebody is trying to explain. The crash file goes with its log: deleting
    one and not the other left a folder of orphaned tracebacks with nothing to
    say which run they came from.
    """
    logs = sorted(
        (path for path in folder.glob(f"{tag}-*.log") if not path.name.endswith(".crash.log")),
        key=lambda path: path.name,
    )
    for stale in logs[:-KEEP_LOGS]:
        # A log may have more than one crash file beside it - the window's and
        # its reader child's, told apart by pid - so match on the stem.
        for path in [stale, *folder.glob(f"{stale.stem}*.crash.log")]:
            try:
                path.unlink()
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


#: Create this file in the log folder and a hung app writes every thread's
#: traceback into its crash log, then deletes the file and carries on.
DUMP_REQUEST = "dump-now"
_hang_watch: threading.Event | None = None


def _start_hang_watch(interval: float = 2.0) -> bool:
    """Make a hang dumpable, not only a crash.

    A crash dumps itself; a deadlock says nothing at all, and a deadlock is one
    of the two shapes the frozen OpenMP bug took - the headless page flow
    simply stopped, with no CPU and no output, and killing it then tells you
    nothing about where it stopped. ``faulthandler`` can dump on a signal, but
    ``faulthandler.register`` is Unix-only, so on Windows the trigger has to be
    something else: a file.

        New-Item "$env:LOCALAPPDATA\IntelligentOCR\logs\dump-now"

    A daemon thread watches for it. This can only work while the deadlocked
    thread is inside native code with the GIL released, which is the case for
    an OpenMP wait inside torch; a thread stuck holding the GIL stops this
    watcher too, and then only a native debugger will do.
    """
    global _hang_watch

    if _hang_watch is not None:
        return True
    stop = threading.Event()
    request = log_dir() / DUMP_REQUEST

    def watch() -> None:
        while not stop.wait(interval):
            try:
                if not request.exists():
                    continue
                request.unlink(missing_ok=True)
                if _crash_file is None:
                    continue
                _crash_file.write(f"\n--- every thread, asked for at {_stamp()} ---\n")
                faulthandler.dump_traceback(file=_crash_file, all_threads=True)
                _crash_file.flush()
            except Exception:  # noqa: BLE001 - a diagnostic must never raise
                return

    thread = threading.Thread(target=watch, name="hang-watch", daemon=True)
    thread.start()
    _hang_watch = stop
    return True


def _stamp() -> str:
    return datetime.now().strftime("%H:%M:%S")


def current_log_path() -> Path | None:
    """The file this process is logging to, if logging has been started."""
    for handler in LOGGER.handlers:
        if getattr(handler, "_intelligent_ocr", False):
            name = getattr(handler, "baseFilename", None)
            if name:
                return Path(name)
    return None


def start_logging(tag: str = "run", *, level: int = logging.INFO) -> Path:
    """Install file logging, faulthandler and the exception hooks. Returns the log path.

    Safe to call twice; the second call returns the same path and adds nothing.
    """
    global _crash_file

    folder = log_dir()
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    # The reader child is told to append to the window's log, so one file
    # tells the whole story of a page in order - the window's stages and the
    # child's, interleaved as they happened. Reading two files side by side
    # to reconstruct one minute is how the last crash wasted an afternoon.
    shared = os.environ.get(LOG_PATH_ENV)
    path = Path(shared) if shared else folder / f"{tag}-{stamp}.log"
    folder = path.parent

    if any(getattr(handler, "_intelligent_ocr", False) for handler in LOGGER.handlers):
        return Path(getattr(LOGGER.handlers[0], "baseFilename", path))

    # Append, always. Two processes write this file - the window and its
    # reader child - and a handler opened "w" keeps its own write position: it
    # would silently overwrite whatever the child had appended since its last
    # line. O_APPEND puts every write at the end instead. The name carries a
    # timestamp, so appending never mixes two runs.
    handler = logging.FileHandler(path, mode="a", encoding="utf-8", delay=False)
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
    # The crash file is never shared: two faulthandlers writing one file would
    # interleave two native tracebacks into nonsense, and this file has to be
    # readable at precisely the moment nothing else is.
    _crash_file = (folder / f"{tag}-{stamp}-{os.getpid()}.crash.log").open(
        "w", encoding="utf-8")
    faulthandler.enable(file=_crash_file, all_threads=True)
    _start_hang_watch()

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
    LOGGER.info("pid=%s; create %s to dump every thread into the crash file",
                os.getpid(), folder / DUMP_REQUEST)
    _prune(folder, tag)
    return path


def stop_logging() -> None:
    """Close the log and the crash file, and put the hooks back.

    The app never needs this - it logs until the process ends. Tests do: the
    crash file is held open on purpose, so on Windows a temporary folder cannot
    be deleted while it lives, and a test that cannot clean up after itself
    fails the next one.
    """
    global _crash_file, _hang_watch

    import faulthandler

    for logger in (LOGGER, logging.getLogger()):
        for handler in list(logger.handlers):
            if getattr(handler, "_intelligent_ocr", False):
                handler.close()
                logger.removeHandler(handler)
    faulthandler.disable()
    if _hang_watch is not None:
        _hang_watch.set()
        _hang_watch = None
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
