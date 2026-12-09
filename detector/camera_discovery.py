# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""SDK lookup and supported ZWO ASI USB camera enumeration."""
import os
from pathlib import Path
import sys
import zwoasi as asi


def sdk_candidates():
    env = os.environ.get('ZWO_ASI_LIB')
    candidates = [env] if env else []
    root = Path(__file__).resolve().parent
    if sys.platform == 'win32':
        filename = 'ASICamera2.dll'
        candidates += [str(root / filename), str(Path.cwd() / filename)]
        for e in ('PROGRAMFILES', 'PROGRAMFILES(X86)'):
            if os.environ.get(e):
                base = Path(os.environ[e])
                candidates += [str(base / 'ASICamera2.dll'),
                               str(base / 'ASIStudio' / 'ASICamera2.dll'),
                               str(base / 'ZWO ASI Camera' / 'ASICamera2.dll')]
    elif sys.platform == 'darwin':
        filename = 'libASICamera2.dylib'
        candidates += [str(root / filename), '/usr/local/lib/' + filename,
                       '/opt/homebrew/lib/' + filename, '/usr/lib/' + filename]
    else:
        filename = 'libASICamera2.so'
        candidates += [str(root / filename), '/usr/local/lib/' + filename,
                       '/usr/lib/' + filename, '/usr/lib/x86_64-linux-gnu/' + filename,
                       '/usr/lib/aarch64-linux-gnu/' + filename]
    return [p for p in dict.fromkeys(candidates) if p]


def load_asi_sdk():
    failures = []
    for candidate in sdk_candidates():
        if not Path(candidate).is_file():
            continue
        try:
            asi.init(str(candidate))
            return str(candidate)
        except Exception as exc:
            failures.append(f'{candidate}: {exc}')
    name = ('ASICamera2.dll' if sys.platform == 'win32' else
            'libASICamera2.dylib' if sys.platform == 'darwin' else 'libASICamera2.so')
    msg = f'Unable to load ZWO SDK ({name}). Set ZWO_ASI_LIB to its complete path.'
    if failures:
        msg += '\nLoad failures:\n' + '\n'.join(failures)
    raise RuntimeError(msg)


def list_zwo_cameras():
    return list(asi.list_cameras())
