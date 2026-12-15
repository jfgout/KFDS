# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Run lunar_viewer.CameraThread against a fake ZWO SDK (no Qt, no camera).

Checks that the acquisition loop delivers immutable, correctly sized packets
to the flash worker, emits previews, and handles both the buffer_ API and an
older zwoasi without it.

    python tools/fake_camera_harness.py
"""
from __future__ import annotations

import pathlib
import sys
import threading
import time
import types

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))


def install_permissive_qt():
    """The Qt stand-in (qt_stub, forced even if PySide6 is installed) plus
    permissive QtWidgets/QtGui, so lunar_viewer imports without a display."""
    import qt_stub
    if not qt_stub.install(force=True):
        raise RuntimeError('the real PySide6.QtCore is already imported in this process; '
                           'install the Qt stand-in first (tests/conftest.py does)')
    if 'PySide6.QtWidgets' in sys.modules:
        return

    class _Meta(type):
        def __getattr__(cls, name):
            return _Dummy()

    class _Dummy(metaclass=_Meta):
        def __init__(self, *a, **k):
            pass

        def __getattr__(self, name):
            return _Dummy()

        def __call__(self, *a, **k):
            return _Dummy()

        @classmethod
        def __class_getitem__(cls, item):
            return cls

    def make(name):
        mod = types.ModuleType(name)
        mod._lfv_stub = True

        def __getattr__(attr):
            cls = type(attr, (_Dummy,), {})
            setattr(mod, attr, cls)
            return cls
        mod.__getattr__ = __getattr__
        return mod
    for name in ('PySide6.QtWidgets', 'PySide6.QtGui'):
        sys.modules[name] = make(name)
    core = sys.modules['PySide6.QtCore']
    for attr in ('Qt', 'QTimer', 'QPointF', 'QRectF', 'QPoint', 'QRect', 'QSize', 'QObject'):
        if not hasattr(core, attr):
            setattr(core, attr, type(attr, (_Dummy,), {}))


class FakeZwoError(Exception):
    pass


def fake_asi_module(width=640, height=480, buffer_api=True, raw16_msb=False):
    asi = types.ModuleType('zwoasi')
    asi.ASI_IMG_RAW8, asi.ASI_IMG_RAW16 = 0, 2
    asi.ASI_EXPOSURE, asi.ASI_GAIN, asi.ASI_HIGH_SPEED_MODE = 1, 0, 14
    asi.ASI_TEMPERATURE, asi.ASI_COOLER_POWER_PERC, asi.ASI_COOLER_ON, asi.ASI_TARGET_TEMP = 8, 15, 17, 16
    asi.ZWO_Error = FakeZwoError
    state = dict(calls=0, buffers=[])

    class Camera:
        def __init__(self, idx):
            self.roi = (0, 0, width, height)
            self.bin = 1
            self.type = asi.ASI_IMG_RAW8
            self.rng = np.random.default_rng(0)

        def get_camera_property(self):
            return dict(Name='FakeASI', MaxWidth=width, MaxHeight=height, BitDepth=12,
                        SupportedVideoFormat=[0, 2], SupportedBins=[1, 2])

        def get_controls(self):
            return dict(Exposure=dict(MinValue=32, MaxValue=10_000_000, DefaultValue=1000),
                        Gain=dict(MinValue=0, MaxValue=500, DefaultValue=100))

        def set_control_value(self, *a, **k):
            pass

        def get_control_value(self, *a):
            return (0, False)

        def set_roi(self, start_x, start_y, width, height, bins, image_type):
            self.roi = (start_x, start_y, width, height)
            self.bin = bins
            self.type = image_type

        def get_roi(self):
            return self.roi

        def get_bin(self):
            return self.bin

        def start_video_capture(self):
            pass

        def stop_video_capture(self):
            pass

        def close(self):
            pass

        def get_dropped_frames(self):
            return 0

        def _frame(self):
            w, h = self.roi[2], self.roi[3]
            if self.type == asi.ASI_IMG_RAW16:
                v = self.rng.integers(0, 4096, (h, w)).astype(np.uint16)
                if raw16_msb:
                    v <<= 4
                return v.tobytes()
            return self.rng.integers(0, 255, (h, w)).astype(np.uint8).tobytes()

        if buffer_api:
            def get_video_data(self, timeout=None, buffer_=None):
                time.sleep(0.002)
                payload = self._frame()
                state['calls'] += 1
                if buffer_ is None:
                    return bytearray(payload)
                if not isinstance(buffer_, bytearray):     # as python-zwoasi does
                    raise TypeError('Supplied buffer must be a bytearray')
                mv = memoryview(buffer_).cast('B')
                assert len(mv) == len(payload), (len(mv), len(payload))
                mv[:] = payload
                state['buffers'].append(id(buffer_))
                return buffer_
        else:
            def get_video_data(self, timeout=None):
                time.sleep(0.002)
                state['calls'] += 1
                return bytearray(self._frame())
    asi.Camera = Camera
    asi._state = state
    return asi


def run(buffer_api=True, raw16=False, raw16_msb=False, seconds=1.0):
    install_permissive_qt()
    asi = fake_asi_module(buffer_api=buffer_api, raw16_msb=raw16_msb)
    sys.modules['zwoasi'] = asi
    import importlib
    import lunar_viewer
    importlib.reload(lunar_viewer)
    lunar_viewer.asi = asi
    cam = lunar_viewer.CameraThread(0)

    class Sink:
        enabled = True

        def __init__(self):
            self.packets = []

        def submit(self, packet, roi):
            self.packets.append(packet)
    sink = Sink()
    cam.flash_worker = sink
    previews = []
    cam.frame_ready.connect(lambda *a: previews.append(a))
    errors = []
    cam.failed.connect(lambda m: errors.append(m))
    if raw16:
        cam.change_format(asi.ASI_IMG_RAW16)
    t = threading.Thread(target=cam.run, daemon=True)
    t.start()
    time.sleep(seconds)
    cam.requestInterruption()
    t.join(5)
    return sink.packets, previews, errors, asi._state


def main():
    for api in (True, False):
        for raw16, msb in ((False, False), (True, False), (True, True)):
            packets, previews, errors, state = run(buffer_api=api, raw16=raw16, raw16_msb=msb)
            assert not errors, errors
            p = packets[-1]
            nbytes = p[0].nbytes if hasattr(p[0], 'nbytes') else len(p[0])
            expect = p[1] * p[2] * (2 if p[3] else 1)
            ids = {id(q[0]) for q in packets[-50:]}
            print(f'buffer_api={api!s:5} raw16={raw16!s:5} msb={msb!s:5}: {len(packets)} packets, '
                  f'{len(previews)} previews, bytes ok={nbytes == expect}, distinct buffers={len(ids) == min(50, len(packets))}, '
                  f'snapshot shared={packets[-1][7] is packets[-2][7]}')
            assert nbytes == expect and len(previews) > 3


if __name__ == '__main__':
    main()
