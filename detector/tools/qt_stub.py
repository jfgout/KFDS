# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Minimal PySide6 stand-in so GUI-free modules can be imported headless.

Only used by offline tools/benchmarks when PySide6 is not installed.
"""
import sys
import types


def install():
    try:
        import PySide6  # noqa: F401
        return False
    except ImportError:
        pass
    qtcore = types.ModuleType('PySide6.QtCore')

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
