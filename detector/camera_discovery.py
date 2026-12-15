# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""SDK lookup and camera enumeration: ZWO ASI (zwoasi) and QHYCCD (qhy_camera).

``--camera`` accepts a number (position in the list of all cameras found, ZWO
cameras first, so existing ``--camera N`` uses keep working), ``zwo`` or
``qhy`` (the first camera of that brand), ``zwo:N`` / ``qhy:N`` (the N-th of
that brand), or ``qhy:<camera id>`` (for example ``qhy:QHY174M-6b7c58b1e3d4``).
"""
from dataclasses import dataclass
import functools
import os
from pathlib import Path
import sys
import zwoasi as asi

SDKS = ('zwo', 'qhy')


def _sdk_filename():
    return ('ASICamera2.dll' if sys.platform == 'win32' else
            'libASICamera2.dylib' if sys.platform == 'darwin' else 'libASICamera2.so')


def sdk_candidates():
    env = os.environ.get('ZWO_ASI_LIB')
    candidates = [env] if env else []
    root = Path(__file__).resolve().parent
    if getattr(sys, 'frozen', False):          # the packaged program: its folder, then its sdk folder
        exe_dir = Path(sys.executable).resolve().parent
        bundle = Path(getattr(sys, '_MEIPASS', exe_dir))
        candidates += [str(exe_dir / 'sdk' / _sdk_filename()), str(bundle / 'sdk' / _sdk_filename()),
                       str(exe_dir / _sdk_filename())]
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


@dataclass(frozen=True)
class CameraChoice:
    sdk: str        # 'zwo' or 'qhy'
    ident: object   # ZWO: the SDK's camera index; QHY: the camera id string
    name: str

    @property
    def label(self):
        if self.sdk == 'qhy':
            return f'QHY {self.name} ({self.ident})'
        return self.name if self.name.upper().startswith('ZWO') else f'ZWO {self.name}'


def sdks_for_spec(spec):
    """The SDKs to load for a --camera value: only the named brand, else both."""
    text = str(spec or '').strip().lower()
    for sdk in SDKS:
        if text == sdk or text.startswith(sdk + ':'):
            return (sdk,)
    return SDKS


def find_cameras(sdks=SDKS):
    """(cameras, problems): every connected camera of the given SDKs, ZWO first,
    and why an SDK could not be used (shown only if no camera is found)."""
    cameras, problems = [], []
    if 'zwo' in sdks:
        try:
            load_asi_sdk()
            cameras += [CameraChoice('zwo', i, str(name)) for i, name in enumerate(list_zwo_cameras())]
        except Exception as exc:
            problems.append(f'ZWO: {exc}')
    if 'qhy' in sdks:
        try:
            from qhy_camera import list_qhy_cameras
            cameras += [CameraChoice('qhy', cam_id, model) for cam_id, model in list_qhy_cameras()]
        except Exception as exc:
            problems.append(f'QHY: {exc}')
    return cameras, problems


def _listing(cameras):
    return ', '.join(f'{i}: {c.label}' for i, c in enumerate(cameras)) or 'none'


def select_camera(spec, cameras):
    """The camera a --camera value names (see the module notes), or None when
    no value was given. Raises ValueError for a value that matches nothing."""
    if spec is None or not str(spec).strip():
        return None
    text = str(spec).strip()
    if text.lstrip('-').isdigit():
        index = int(text)
        if 0 <= index < len(cameras):
            return cameras[index]
        raise ValueError(f'Camera index {index} invalid. Connected: {_listing(cameras)}')
    sdk, _, rest = text.partition(':')
    sdk = sdk.lower()
    if sdk not in SDKS:
        raise ValueError(f'Unknown camera "{text}": use a number, zwo, zwo:N, qhy, qhy:N or qhy:<camera id>')
    own = [c for c in cameras if c.sdk == sdk]
    if not rest:
        if own:
            return own[0]
        raise ValueError(f'No {sdk.upper()} camera found. Connected: {_listing(cameras)}')
    if rest.isdigit():
        if int(rest) < len(own):
            return own[int(rest)]
        raise ValueError(f'{sdk.upper()} camera {rest} invalid: {len(own)} {sdk.upper()} camera(s) connected')
    match = [c for c in own if str(c.ident).lower() == rest.lower()]
    if match:
        return match[0]
    raise ValueError(f'No {sdk.upper()} camera "{rest}". Connected: {_listing(cameras)}')


def camera_factory(choice, qhy_read_mode=None, qhy_offset=None, qhy_usb_traffic=None, qhy_gps=None):
    """A callable(ident) that opens the chosen camera with zwoasi.Camera's API."""
    if choice.sdk == 'qhy':
        from qhy_camera import QhyCamera
        return functools.partial(QhyCamera, read_mode=qhy_read_mode, offset=qhy_offset,
                                 usb_traffic=qhy_usb_traffic, gps=qhy_gps)
    return lambda ident: asi.Camera(ident)
