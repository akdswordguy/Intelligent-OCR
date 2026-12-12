"""Thread settings that have to be in place before torch is imported.

A frozen build crashed with ``0xc0000374`` - Windows heap corruption - while a
page was being read, and the traceback named the main thread inside
``app.exec()``, which is where the heap happened to be touched next rather than
where it was damaged. Pinning torch to one thread is cheap insurance against
that class of fault: torch brings its own OpenMP runtime
(``torch/lib/libiomp5md.dll``), PyInstaller loads it from a one-off directory,
and its pool allocates while a Qt worker thread drives inference.

**Be honest about what this is.** The crash has not been reproduced since, and
it has not been reproduced *with* these settings either, so they are not a
demonstrated fix - they are a narrowing of the one mechanism that could plausibly
corrupt a heap from a second thread. What was measured:

* the headless page flow hanging, which looked like the same bug for an
  afternoon, was something else entirely - a modal dialog with nobody to
  dismiss it (``src/app_qt/page_selftest.py``);
* worker-thread inference in the frozen build is fine: a 13-line page reads
  at 6.04 s a line and gives the same text as the GPU does from source;
* the cost of pinning on CPU is a **factor of six**, not the 4% an earlier
  pair of unmatched runs seemed to show: 10.33 s a line at one thread, 1.96 s
  at four, 1.72 s at torch's default of eight. That is why the child is never
  pinned, and why the measurement is written down here rather than trusted to
  memory.

Two halves, because one is not enough:

* the environment, which OpenMP reads **once** when its DLL is loaded, so it
  has to be set before anything imports torch. In the frozen app that is a
  PyInstaller runtime hook (``packaging/rthook_threads.py``), which runs before
  any of our own code; from source it is ``run()``, before Qt. Setting these
  from outside the process was measured and changed nothing on its own.
* ``torch.set_num_threads`` and ``set_num_interop_threads``, which is what
  torch itself consults and which the environment does not reach once torch is
  in the process.

Nothing here overrides a value the person set: every variable is a default, so
a run can be told to behave differently for an experiment without editing code.
"""

from __future__ import annotations

import os
import sys

#: Set before torch is imported. ``KMP_DUPLICATE_LIB_OK`` is insurance rather
#: than a fix: only one real OpenMP runtime ships (see ``tests/test_runtime.py``,
#: which fails if a second one appears), but a duplicate loaded from the system
#: would otherwise abort the process outright instead of running slowly.
THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "KMP_DUPLICATE_LIB_OK": "TRUE",
}


#: What this process actually set, so the reader child can be given back the
#: defaults rather than inheriting a cap meant for the window.
_applied: dict[str, str] = {}


def is_reader_child(argv: list[str] | None = None) -> bool:
    """Is this process the reader child rather than the app?"""
    arguments = sys.argv[1:] if argv is None else argv
    return any(argument in ("--infer", "--infer-server") for argument in arguments)


def configure_threads(env: dict[str, str] | None = None,
                      argv: list[str] | None = None) -> dict[str, str]:
    """Pin the OpenMP thread count. Call before importing torch.

    Returns the variables this call set, so a caller can log them; a variable
    that already had a value is left alone and is not in the result.

    **Never in the reader child.** The child is where torch actually runs and
    it has no Qt in it, so it has nothing to be protected from - and one
    thread costs it a factor of six (10.33 s a line against 1.72 s, measured
    on this machine's CPU-only wheel). The cap is for the window's process,
    which these days imports no torch at all.
    """
    if is_reader_child(argv):
        return {}
    target = env if env is not None else os.environ
    applied: dict[str, str] = {}
    for name, value in THREAD_ENV.items():
        if not target.get(name):
            target[name] = value
            applied[name] = value
    if env is None:
        _applied.update(applied)
    return applied


def applied_defaults() -> dict[str, str]:
    """The variables this process set itself, as opposed to inheriting."""
    return dict(_applied)


def limit_torch_threads() -> int:
    """Pin torch's own thread counts. Call once, before loading a model.

    Returns the intra-op thread count that actually took effect.
    """
    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # Only settable before any inter-op work has started. If something
        # already ran, the intra-op pool above is the one that matters.
        pass
    return torch.get_num_threads()
