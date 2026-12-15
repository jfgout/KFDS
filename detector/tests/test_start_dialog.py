# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""The start window (start_dialog.py) and the program's entry point (kfds_start.py),
with real Qt in a separate process and the stand-in QHY SDK. Settings are kept
in a temporary folder. Needs a C compiler (Linux/macOS); skipped otherwise."""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

DETECTOR = pathlib.Path(__file__).resolve().parents[1]
CC = shutil.which('cc') or shutil.which('gcc') or shutil.which('clang')

SCRIPT = textwrap.dedent('''
    import json, os, sys
    sys.path.insert(0, {detector!r}); sys.path.insert(0, os.path.join({detector!r}, 'tools'))
    try:
        import zwoasi
    except ImportError:
        import fake_camera_harness
        sys.modules['zwoasi'] = fake_camera_harness.fake_asi_module()   # no SDK: "ZWO not searched"
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QMessageBox
    app = QApplication([])
    QMessageBox.critical = staticmethod(lambda *a: print('CRITICAL', a[1:], flush=True))
    import start_dialog, lunar_viewer
    step = sys.argv[1]
    out = {{}}
    if step == 'dialog':
        import argparse
        d = start_dialog.StartDialog(argparse.Namespace())
        out['cameras'] = [d.camera_combo.itemText(i) for i in range(d.camera_combo.count())]
        out['qhy_box_visible'] = not d.qhy_box.isHidden()
        out['problems'] = d.problems.text()
        d.bin_combo.setCurrentIndex(1); d.roi_check.setChecked(True); d.roi_w.setValue(640); d.roi_h.setValue(480)
        d.preview_fps.setValue(5); d.qhy_offset.setValue(40); d.qhy_gps.setCurrentIndex(2)
        d.accept()
        args = argparse.Namespace()
        cam = d.apply_to(args)
        out['args'] = {{k: v for k, v in vars(args).items()}}
        out['camera'] = [cam.sdk, cam.ident]
        d2 = start_dialog.StartDialog(argparse.Namespace())          # remembered next time
        out['remembered'] = [d2.bin_combo.currentData(), d2.roi_w.value(), d2.preview_fps.value(),
                             d2.qhy_offset.value(), d2.qhy_gps.currentData(), d2.qhy_usb.value() < 0]
    else:                                                            # the whole start, one click
        def press_start():
            for w in app.topLevelWidgets():
                if isinstance(w, start_dialog.StartDialog) and w.isVisible():
                    w.accept()
                    return
            QTimer.singleShot(100, press_start)
        def check_window():
            w = next((w for w in app.topLevelWidgets() if isinstance(w, lunar_viewer.MainWindow)), None)
            out['window'] = w is not None
            if w is not None:
                out['camera_name'] = w.camera_name
                out['gps_label'] = w.gps_label.text()
                w.close()
            app.quit()
        QTimer.singleShot(100, press_start)
        QTimer.singleShot(4000, check_window)
        import kfds_start
        sys.argv = ['kfds_start.py']
        out['exit'] = kfds_start.main()
    print('RESULT ' + json.dumps(out), flush=True)
''')


class StartDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if CC is None or sys.platform == 'win32':
            raise unittest.SkipTest('needs a C compiler (Linux/macOS)')
        cls.tmp = pathlib.Path(tempfile.mkdtemp(prefix='kfds_start_'))
        cls.lib = cls.tmp / 'libqhyccd_fake.so'
        subprocess.run([CC, '-shared', '-fPIC', '-O2', '-o', str(cls.lib),
                        str(DETECTOR / 'tools' / 'fake_qhyccd.c')], check=True)
        (cls.tmp / 'run.py').write_text(SCRIPT.format(detector=str(DETECTOR)))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def run_step(self, step, **env):
        e = dict(os.environ, QT_QPA_PLATFORM='offscreen', QHYCCD_LIB=str(self.lib), HOME=str(self.tmp),
                 XDG_CONFIG_HOME=str(self.tmp / 'config'), XDG_STATE_HOME=str(self.tmp / 'state'), **env)
        r = subprocess.run([sys.executable, str(self.tmp / 'run.py'), step], capture_output=True, text=True,
                           timeout=120, env=e, cwd=str(self.tmp))
        line = next((l for l in r.stdout.splitlines() if l.startswith('RESULT ')), None)
        self.assertIsNotNone(line, r.stdout[-2000:] + r.stderr[-3000:])
        return json.loads(line[7:]), r

    def test_choices_are_applied_and_remembered(self):
        out, _ = self.run_step('dialog')
        self.assertEqual(out['cameras'], ['QHY QHY174M (QHY174M-fake0001)'])
        self.assertTrue(out['qhy_box_visible'])
        self.assertEqual(out['camera'], ['qhy', 'QHY174M-fake0001'])
        a = out['args']
        self.assertEqual((a['bin'], a['width'], a['height'], a['preview_fps']), (2, 640, 480, 5.0))
        self.assertEqual((a['qhy_offset'], a['qhy_usb_traffic'], a['qhy_read_mode'], a['qhy_gps']),
                         (40, None, None, 'off'))
        self.assertEqual(out['remembered'], [2, 640, 5, 40, 'off', True])

    def test_one_click_start_through_the_entry_point(self):
        out, r = self.run_step('start', FAKE_QHY_GPS='3')
        self.assertTrue(out.get('window'), r.stdout[-2000:] + r.stderr[-2000:])
        self.assertEqual(out['camera_name'], 'QHY174M')
        self.assertEqual(out['exit'], 0)
        logs = list((self.tmp / 'state' / 'KFDS' / 'logs').glob('kfds_*.log'))
        if sys.stdout is None:                     # only without a console; here prints stay on stdout
            self.assertTrue(logs)


if __name__ == '__main__':
    unittest.main()
