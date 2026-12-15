# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Minimal PySide6 stand-in so GUI-free modules can be imported headless.

Used by the tests (tests/conftest.py, always) and by offline tools/benchmarks.
With ``force=True`` it is installed even when PySide6 is present: the tests and
simulators rely on its simple semantics (a signal calls its slots at once, in
the emitting thread; QThread is a plain Python thread). Real Qt would queue
those calls for an event loop that the tests don't run.
"""
import sys
import types


def install(force=False):
    current = sys.modules.get('PySide6.QtCore')
    if current is not None:
        # Already set up: our stand-in (nothing to do), or the real Qt, which
        # can't be swapped out under modules that already imported it.
        return bool(getattr(current, '_kfds_stub', False))
    if not force:
        try:
            import PySide6  # noqa: F401
            return False
        except ImportError:
            pass
    qtcore = types.ModuleType('PySide6.QtCore')
    qtcore._kfds_stub = True

    class QThread:
        def __init__(self, *a, **k):
            self._interrupt = False

        def isInterruptionRequested(self):
            return self._interrupt

        def requestInterruption(self):
            self._interrupt = True

        def start(self):
            import threading
            self._t = threading.Thread(target=self.run, daemon=True)
            self._t.start()

        def wait(self, *a):
            if hasattr(self, '_t'):
                self._t.join(5)
            return True

    class _Sig:
        def __init__(self, *a, **k):
            self._slots = []

        def __set_name__(self, owner, name):
            self._name = name

        def __get__(self, obj, owner=None):
            if obj is None:
                return self
            key = '_sig_' + self._name
            if key not in obj.__dict__:
                obj.__dict__[key] = _Bound()
            return obj.__dict__[key]

    class _Bound:
        def __init__(self):
            self.slots = []

        def connect(self, fn):
            self.slots.append(fn)

        def emit(self, *a):
            for fn in self.slots:
                fn(*a)

    qtcore.QThread = QThread
    qtcore.Signal = _Sig
    root = types.ModuleType('PySide6')
    root.QtCore = qtcore
    sys.modules['PySide6'] = root
    sys.modules['PySide6.QtCore'] = qtcore
    return True
