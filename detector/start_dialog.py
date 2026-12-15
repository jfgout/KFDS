# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Start window: choose the camera and the start-up options without the command line.

Shown by ``lunar_viewer.py --start-dialog``, and always by the Windows program
(``kfds_start.py`` started without arguments). Everything chosen here is
remembered (QSettings "KFDS" / "Lunar Flash Detector"), including where the
camera SDK libraries are, so the next start is one click.
"""
from __future__ import annotations

import os
import sys

from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QLabel, QPushButton, QSpinBox, QVBoxLayout, QWidget)

from camera_discovery import find_cameras

ORG, APP = 'KFDS', 'Lunar Flash Detector'
SDK_ENV = {'zwo': 'ZWO_ASI_LIB', 'qhy': 'QHYCCD_LIB'}
SDK_FILES = {
    'zwo': ('ASICamera2.dll' if sys.platform == 'win32' else
            'libASICamera2.dylib' if sys.platform == 'darwin' else 'libASICamera2.so'),
    'qhy': ('qhyccd.dll' if sys.platform == 'win32' else
            'libqhyccd.dylib' if sys.platform == 'darwin' else 'libqhyccd.so'),
}


def settings():
    return QSettings(ORG, APP)


def apply_saved_sdk_paths():
    """Use the SDK libraries located earlier in the start window, unless the
    environment already names one (ZWO_ASI_LIB / QHYCCD_LIB win)."""
    s = settings()
    for sdk, env in SDK_ENV.items():
        path = s.value(f'sdk/{sdk}', '', type=str)
        if path and not os.environ.get(env) and os.path.isfile(path):
            os.environ[env] = path


def _optional_spin(lo, hi, special):
    """A spin box whose lowest value means "the camera's default"."""
    box = QSpinBox()
    box.setRange(lo - 1, hi)
    box.setSpecialValueText(special)
    box.setValue(lo - 1)
    return box


class StartDialog(QDialog):
    def __init__(self, args, parent=None):
        super().__init__(parent)
        self.args = args
        self.cameras = []
        self.setWindowTitle('KFDS — Lunar Flash Detector')
        self.setMinimumWidth(560)
        layout = QVBoxLayout(self)

        cam_box = QGroupBox('Camera')
        cam = QVBoxLayout(cam_box)
        row = QHBoxLayout()
        self.camera_combo = QComboBox()
        self.camera_combo.currentIndexChanged.connect(self._camera_changed)
        refresh = QPushButton('Search again')
        refresh.clicked.connect(self.refresh)
        row.addWidget(self.camera_combo, 1)
        row.addWidget(refresh)
        cam.addLayout(row)
        self.problems = QLabel()
        self.problems.setWordWrap(True)
        self.problems.setStyleSheet('color: #b60;')
        cam.addWidget(self.problems)
        sdk_row = QHBoxLayout()
        for sdk, label in (('zwo', 'Locate the ZWO SDK…'), ('qhy', 'Locate the QHY SDK…')):
            b = QPushButton(label)
            b.setToolTip(f'Choose {SDK_FILES[sdk]} (from the {sdk.upper()} camera SDK) if it is not found automatically')
            b.clicked.connect(lambda _=False, s=sdk: self.locate_sdk(s))
            sdk_row.addWidget(b)
        sdk_row.addStretch(1)
        cam.addLayout(sdk_row)
        layout.addWidget(cam_box)

        opts = QGroupBox('Start-up')
        form = QFormLayout(opts)
        self.bin_combo = QComboBox()
        self.bin_combo.addItem('Bin1 — full resolution', 1)
        self.bin_combo.addItem('Bin2 — 2×2 binning', 2)
        form.addRow('Binning', self.bin_combo)
        roi = QWidget()
        roi_row = QHBoxLayout(roi)
        roi_row.setContentsMargins(0, 0, 0, 0)
        self.roi_check = QCheckBox('Centred region of interest')
        self.roi_w, self.roi_h = QSpinBox(), QSpinBox()
        for box, default in ((self.roi_w, 1504), (self.roi_h, 1400)):
            box.setRange(8, 20000)
            box.setValue(default)
            box.setSuffix(' px')
        self.roi_check.toggled.connect(lambda on: (self.roi_w.setEnabled(on), self.roi_h.setEnabled(on)))
        roi_row.addWidget(self.roi_check)
        roi_row.addWidget(self.roi_w)
        roi_row.addWidget(QLabel('×'))
        roi_row.addWidget(self.roi_h)
        roi_row.addStretch(1)
        form.addRow('Image', roi)
        self.preview_fps = QSpinBox()
        self.preview_fps.setRange(1, 60)
        self.preview_fps.setValue(12)
        self.preview_fps.setSuffix(' frames/s')
        self.preview_fps.setToolTip('On-screen preview only; capture and flash analysis always run at full rate. '
                                    'Lower it (5) on slow computers.')
        form.addRow('Preview rate', self.preview_fps)
        self.threads = QSpinBox()
        self.threads.setRange(0, 32)
        self.threads.setSpecialValueText('automatic')
        form.addRow('Analysis threads', self.threads)
        layout.addWidget(opts)

        self.qhy_box = QGroupBox('QHY camera')
        qform = QFormLayout(self.qhy_box)
        self.qhy_offset = _optional_spin(0, 1023, "camera's default")
        self.qhy_usb = _optional_spin(0, 255, "camera's default")
        self.qhy_usb.setToolTip('Lower values give faster frames on a good USB 3 connection')
        self.qhy_read_mode = _optional_spin(0, 15, "camera's default")
        self.qhy_gps = QComboBox()
        for text, value in (('On when the camera has GPS (QHY174M-GPS)', 'auto'), ('On', 'on'), ('Off', 'off')):
            self.qhy_gps.addItem(text, value)
        qform.addRow('Offset (black level)', self.qhy_offset)
        qform.addRow('USB traffic', self.qhy_usb)
        qform.addRow('Read mode', self.qhy_read_mode)
        qform.addRow('GPS time stamps', self.qhy_gps)
        layout.addWidget(self.qhy_box)

        buttons = QDialogButtonBox()
        self.start_button = buttons.addButton('Start', QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton('Quit', QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._load()
        self.refresh()

    # cameras ----------------------------------------------------------------
    def refresh(self):
        wanted = self.camera_combo.currentData() or settings().value('start/camera', '', type=str)
        self.cameras, problems = find_cameras()
        self.camera_combo.blockSignals(True)
        self.camera_combo.clear()
        for c in self.cameras:
            self.camera_combo.addItem(c.label, self.camera_key(c))
        self.camera_combo.blockSignals(False)
        index = self.camera_combo.findData(wanted)
        self.camera_combo.setCurrentIndex(index if index >= 0 else 0)
        if not self.cameras:
            self.problems.setText('No camera found. Connect the camera, close other programs that use it '
                                  '(SharpCap, FireCapture, a KStars/INDI camera driver), then press '
                                  '"Search again". If its SDK is not installed where KFDS looks, use '
                                  '"Locate the … SDK".\n\n' + '\n'.join(problems))
        else:
            missing = [p.split(':', 1)[0] for p in problems if 'Unable to load' in p]
            self.problems.setText(' '.join(f'{sdk} SDK not found, so {sdk} cameras were not searched; '
                                           f'use "Locate the {sdk} SDK…" if you have one.' for sdk in missing))
        self.start_button.setEnabled(bool(self.cameras))
        self._camera_changed()

    @staticmethod
    def camera_key(choice):
        return f'{choice.sdk}:{choice.ident}'

    def chosen_camera(self):
        i = self.camera_combo.currentIndex()
        return self.cameras[i] if 0 <= i < len(self.cameras) else None

    def _camera_changed(self, *_):
        c = self.chosen_camera()
        self.qhy_box.setVisible(c is not None and c.sdk == 'qhy')
        self.adjustSize()

    def locate_sdk(self, sdk):
        name = SDK_FILES[sdk]
        path, _ = QFileDialog.getOpenFileName(self, f'Locate {name}', os.path.expanduser('~'),
                                              f'{name} ({name});;All files (*)')
        if not path:
            return
        settings().setValue(f'sdk/{sdk}', path)
        os.environ[SDK_ENV[sdk]] = path
        if sdk == 'qhy':
            import qhy_camera
            qhy_camera._SDK = None          # load the newly chosen library
        self.refresh()

    # remembered options ---------------------------------------------------------
    def _load(self):
        s = settings()
        self.bin_combo.setCurrentIndex(1 if s.value('start/bin', 1, type=int) == 2 else 0)
        self.roi_check.setChecked(s.value('start/roi', False, type=bool))
        self.roi_w.setValue(s.value('start/width', 1504, type=int))
        self.roi_h.setValue(s.value('start/height', 1400, type=int))
        self.roi_w.setEnabled(self.roi_check.isChecked())
        self.roi_h.setEnabled(self.roi_check.isChecked())
        self.preview_fps.setValue(s.value('start/preview_fps', 12, type=int))
        self.threads.setValue(s.value('start/threads', 0, type=int))
        for box, key in ((self.qhy_offset, 'offset'), (self.qhy_usb, 'usb_traffic'),
                         (self.qhy_read_mode, 'read_mode')):
            box.setValue(s.value(f'qhy/{key}', box.minimum(), type=int))
        self.qhy_gps.setCurrentIndex(max(0, self.qhy_gps.findData(s.value('qhy/gps', 'auto', type=str))))

    def _save(self):
        s = settings()
        c = self.chosen_camera()
        if c is not None:
            s.setValue('start/camera', self.camera_key(c))
        s.setValue('start/bin', self.bin_combo.currentData())
        s.setValue('start/roi', self.roi_check.isChecked())
        s.setValue('start/width', self.roi_w.value())
        s.setValue('start/height', self.roi_h.value())
        s.setValue('start/preview_fps', self.preview_fps.value())
        s.setValue('start/threads', self.threads.value())
        for box, key in ((self.qhy_offset, 'offset'), (self.qhy_usb, 'usb_traffic'),
                         (self.qhy_read_mode, 'read_mode')):
            s.setValue(f'qhy/{key}', box.value())
        s.setValue('qhy/gps', self.qhy_gps.currentData())
        s.sync()

    def accept(self):
        if self.chosen_camera() is None:
            return
        self._save()
        super().accept()

    def apply_to(self, args):
        """Copy the choices into lunar_viewer's argparse namespace; returns the camera."""
        opt = lambda box: None if box.value() < box.minimum() + 1 else box.value()
        args.bin = int(self.bin_combo.currentData())
        args.width, args.height = ((self.roi_w.value(), self.roi_h.value()) if self.roi_check.isChecked()
                                   else (None, None))
        args.preview_fps = float(self.preview_fps.value())
        args.analysis_threads = int(self.threads.value())
        args.qhy_offset = opt(self.qhy_offset)
        args.qhy_usb_traffic = opt(self.qhy_usb)
        args.qhy_read_mode = opt(self.qhy_read_mode)
        args.qhy_gps = self.qhy_gps.currentData()
        return self.chosen_camera()


def run(args):
    """Show the start window. Returns the chosen camera (args updated), or None if the user quits."""
    dialog = StartDialog(args)
    dialog.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, False)
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return None
    return dialog.apply_to(args)
