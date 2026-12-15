# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Run lunar_viewer.CameraThread on a QHY camera, with real Qt, and print JSON.

Used by tests/test_qhy_camera.py with the stand-in SDK (tools/fake_qhyccd.c,
QHYCCD_LIB pointing to the compiled library). It also works with a real QHY
camera, as a quick acquisition check without the GUI:

    python tools/qhy_thread_check.py [--seconds 4] [--camera-id QHY174M-...]

Scenario: RAW8 full frame, then RAW16, then bin2, then an ROI with new exposure,
gain and cooler settings (and a high-speed request, which QHY cameras refuse).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

try:
    import zwoasi  # noqa: F401  (only its constants are used here)
except ImportError:
    import fake_camera_harness
    sys.modules['zwoasi'] = fake_camera_harness.fake_asi_module()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seconds', type=float, default=1.6)
    ap.add_argument('--camera-id', default=None, help='QHY camera id (default: the first one)')
    ap.add_argument('--offset', type=int, default=None)
    ap.add_argument('--usb-traffic', type=int, default=None)
    ap.add_argument('--hold-camera', action='store_true', help='open the camera first (it is then busy)')
    ap.add_argument('--steps', default='raw16,bin2,roi', help='comma-separated: raw16, bin2, roi')
    args = ap.parse_args(argv)

    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv[:1])
    import qhy_camera
    import lunar_viewer

    cam_id = args.camera_id or qhy_camera.list_qhy_cameras()[0][0]
    held = qhy_camera.QhyCamera(cam_id) if args.hold_camera else None
    th = lunar_viewer.CameraThread(cam_id, camera_factory=lambda ident: qhy_camera.QhyCamera(
        ident, offset=args.offset, usb_traffic=args.usb_traffic))

    class Sink:
        enabled = True

        def __init__(self):
            self.sizes = set()
            self.count = 0
            self.whole = True
            self.last = None
            self.last_gps = None

        def submit(self, packet, roi):        # called in the camera thread
            nbytes = packet[0].nbytes if hasattr(packet[0], 'nbytes') else len(packet[0])
            self.whole &= nbytes == packet[1] * packet[2] * (2 if packet[3] else 1)
            self.sizes.add((packet[1], packet[2], packet[3]))
            self.count += 1
            snap = packet[7] or {}
            self.last_gps = (packet[8] or {}).get('gps') if len(packet) > 8 and packet[8] else None
            self.last = dict(width=packet[1], height=packet[2], raw16=packet[3], roi=list(roi),
                             exposure_us=snap.get('exposure_us'), gain=snap.get('gain'),
                             camera_name=snap.get('camera_name'), cooler_on=snap.get('cooler_on'),
                             target_temperature_c=snap.get('target_temperature_c'),
                             pixel_format=snap.get('pixel_format'), binning=snap.get('binning'))
    sink = Sink()
    th.flash_worker = sink
    out = dict(previews=0, errors=[], ready=None, configs=[], temps=[], high_speed=[], stats=[], gps_status=[])
    th.frame_ready.connect(lambda *a: out.__setitem__('previews', out['previews'] + 1))
    th.failed.connect(out['errors'].append)
    th.ready.connect(lambda d: out.__setitem__('ready', d))
    th.configuration.connect(lambda d: out['configs'].append(dict(d, roi=list(d['roi']))))
    th.temperature.connect(lambda t: out['temps'].append(list(t)))
    th.high_speed_status.connect(lambda *a: out['high_speed'].append(list(a)))
    th.stats.connect(lambda fps, drops: out['stats'].append([fps, drops]))
    th.gps_status.connect(lambda g: out['gps_status'].append(g))

    steps = [s for s in args.steps.split(',') if s]
    actions = dict(
        raw16=lambda: th.change_format(lunar_viewer.asi.ASI_IMG_RAW16),
        bin2=lambda: th.change_bin(2),
        roi=lambda: (th.change_roi((100, 50, 300, 200)), th.change_high_speed(True),
                     th.change_target_temp(-5), th.change_cooler(True), th.change_exposure(4000),
                     th.change_gain(250)))
    step_ms = int(args.seconds * 1000 / (len(steps) + 1))
    for i, name in enumerate(steps, 1):
        QTimer.singleShot(step_ms * i, actions[name])

    def finish():
        th.requestInterruption()
        th.wait(5000)
        app.quit()
    QTimer.singleShot(int(args.seconds * 1000), finish)
    th.start()
    app.exec()
    if held is not None:
        held.close()
    out.update(packets=sink.count, sizes=sorted(list(s) for s in sink.sizes), whole=sink.whole, last=sink.last,
               sdk_drops_final=th.sdk_drops_final, gps=th.gps_report(),
               last_gps={k: v for k, v in (sink.last_gps or {}).items() if not k.endswith('_unix')} or None, session_camera_info=getattr(th, 'session_camera_info', None))
    print(json.dumps(out, default=str))
    return 0


if __name__ == '__main__':
    sys.exit(main())
