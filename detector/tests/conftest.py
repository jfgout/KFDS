# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Test set-up: the Qt stand-in (tools/qt_stub.py) for every test.

The tests run the viewer's logic without a display: a signal calls its slots
at once and QThread is a plain Python thread. With the real PySide6 installed,
signals emitted from those threads would wait for a Qt event loop that the
tests don't run, so the stand-in is installed first, before any test module
imports lunar_viewer. (Tests that need the real Qt, such as the QHY camera
thread check, run it in a separate process.)
"""
import sys
from pathlib import Path

DETECTOR = Path(__file__).resolve().parents[1]
for p in (DETECTOR, DETECTOR / 'tools'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import fake_camera_harness  # noqa: E402

fake_camera_harness.install_permissive_qt()
