# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
# PyInstaller recipe for the KFDS detector program (a folder with KFDS.exe).
#
#   pyinstaller --noconfirm --clean packaging/windows/kfds.spec
#
# Builds on the system it runs on (Windows: KFDS.exe; it also builds on Linux,
# which is how it is tested). Camera SDK libraries are NOT included, unless you
# put them in packaging/windows/sdk/ (or point KFDS_SDK_DIR to a folder) and
# their licences allow you to distribute them; see packaging/windows/README.md.
import os
import sys

ROOT = os.path.abspath(os.path.join(SPECPATH, '..', '..'))
DETECTOR = os.path.join(ROOT, 'detector')

hidden = ['start_dialog', 'qhy_camera', 'camera_discovery', 'zwoasi']
if sys.platform == 'win32':
    hidden += ['win32com.client', 'pythoncom', 'pywintypes']      # ASCOM mounts (COM)

binaries = []
sdk_dir = os.environ.get('KFDS_SDK_DIR') or os.path.join(SPECPATH, 'sdk')
if os.path.isdir(sdk_dir):
    for name in sorted(os.listdir(sdk_dir)):
        if name.lower().endswith(('.dll', '.so', '.dylib')) or '.so.' in name:
            binaries.append((os.path.join(sdk_dir, name), 'sdk'))

excludes = ['tkinter', 'matplotlib', 'IPython', 'jupyter', 'PyQt5', 'PyQt6', 'pytest',
            'PySide6.QtNetwork', 'PySide6.QtQml', 'PySide6.QtQuick', 'PySide6.QtWebEngineCore',
            'PySide6.QtWebEngineWidgets', 'PySide6.Qt3DCore', 'PySide6.QtMultimedia', 'PySide6.QtPdf',
            'PySide6.QtCharts', 'PySide6.QtDataVisualization', 'PySide6.QtBluetooth', 'PySide6.QtSql',
            'PySide6.QtTest', 'PySide6.QtOpenGL', 'PySide6.QtSvg']

a = Analysis(
    [os.path.join(DETECTOR, 'kfds_start.py')],
    pathex=[DETECTOR],
    binaries=binaries,
    datas=[(os.path.join(SPECPATH, 'kfds.ico'), '.')],
    hiddenimports=hidden,
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='KFDS',
    console=False,                       # a window program; output goes to the log file
    icon=os.path.join(SPECPATH, 'kfds.ico'),
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name='KFDS', upx=False)
