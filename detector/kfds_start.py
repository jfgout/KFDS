#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Start the KFDS detector with its start window (the Windows program's entry point).

    python kfds_start.py               # start window: camera and options, remembered
    python kfds_start.py --camera qhy  # with options: exactly as lunar_viewer.py

When there is no console (the packaged Windows program), everything the
program prints goes to a log file, one per day:
Windows: %LOCALAPPDATA%\\KFDS\\logs, elsewhere: ~/.local/state/KFDS/logs.
An unexpected error is also shown in a message box, with the log's location.
"""
from __future__ import annotations

import datetime as dt
import faulthandler
import os
import pathlib
import sys
import traceback

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def log_dir():
    if sys.platform == 'win32':
        base = pathlib.Path(os.environ.get('LOCALAPPDATA') or pathlib.Path.home() / 'AppData' / 'Local')
    else:
        base = pathlib.Path(os.environ.get('XDG_STATE_HOME') or pathlib.Path.home() / '.local' / 'state')
    return base / 'KFDS' / 'logs'


def _to_log_file():
    folder = log_dir()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'kfds_{dt.date.today():%Y%m%d}.log'
    log = open(path, 'a', encoding='utf-8', buffering=1)
    log.write(f'\n===== {dt.datetime.now().isoformat(timespec="seconds")} KFDS started '
              f'(args: {" ".join(sys.argv[1:]) or "none"})\n')
    sys.stdout = sys.stderr = log
    faulthandler.enable(log)               # hard crashes (e.g. in a camera SDK) leave a trace
    return path


def main():
    log_path = None
    if sys.stdout is None or getattr(sys, 'frozen', False):
        log_path = _to_log_file()

    def excepthook(kind, value, tb):
        text = ''.join(traceback.format_exception(kind, value, tb))
        print(text, file=sys.stderr, flush=True)
        try:
            from PySide6.QtWidgets import QApplication, QMessageBox
            if QApplication.instance() is not None:
                where = f'\n\nDetails are in the log:\n{log_path}' if log_path else ''
                QMessageBox.critical(None, 'KFDS: unexpected error', f'{kind.__name__}: {value}{where}')
        except Exception:   # noqa: BLE001
            pass
    sys.excepthook = excepthook

    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName('KFDS')
    for icon in (pathlib.Path(sys.executable).parent / 'kfds.ico', HERE / 'kfds.ico'):
        if icon.is_file():
            app.setWindowIcon(QIcon(str(icon)))
            break
    import lunar_viewer
    return lunar_viewer.main(sys.argv[1:] or ['--start-dialog'])


if __name__ == '__main__':
    sys.exit(main())
