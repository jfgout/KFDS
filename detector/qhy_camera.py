# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""QHYCCD cameras through QHY's own SDK (libqhyccd / qhyccd.dll), with ctypes.

QhyCamera offers the part of python-zwoasi's ``Camera`` API that
``lunar_viewer.CameraThread`` uses (properties, controls, ROI/binning/format,
video capture). The acquisition loop, flash detection, guiding and event files
are therefore the same code for ZWO and QHY cameras.

Control numbers are zwoasi's (``ASI_EXPOSURE``, ``ASI_GAIN``, ...); this module
translates them to the QHY SDK. Exposure is in microseconds for both SDKs.

What differs from ZWO:

* the QHY SDK has no dropped-frame counter: ``counts_dropped_frames`` is
  False, and the viewer shows "SDK drops: n/a" (``null`` in the session
  report) instead of a misleading 0;
* there is no equivalent of ZWO's high-speed ADC mode, so it is reported as
  not supported;
* colour cameras deliver their raw Bayer mosaic (debayering is switched off),
  as ZWO colour cameras do in RAW8/RAW16;
* the cooler target is re-sent every time the temperature is read (every 2 s
  in the viewer), as INDI's QHY driver does;
* GPS cameras (QHY174M-GPS): the camera writes a 44-byte header with
  GPS-latched exposure start/end times over the first bytes of every frame.
  It is decoded (``decode_gps_header``, the layout INDI's QHY driver uses),
  kept per frame in ``last_frame_metadata['gps']``, and those bytes are then
  replaced by the pixels just below them, so the detector never sees them.

The SDK library is found from ``QHYCCD_LIB`` (full path), next to this file,
or in the usual system locations.
"""
from __future__ import annotations

import atexit
import ctypes
import ctypes.util
import os
from pathlib import Path
import struct
import sys
import threading
import time

# --- QHY SDK constants (qhyccdstruct.h, qhyccderr.h) -------------------------
QHYCCD_SUCCESS = 0
QHYCCD_ERROR = 0xFFFFFFFF

CONTROL_GAIN = 6
CONTROL_OFFSET = 7
CONTROL_EXPOSURE = 8
CONTROL_SPEED = 9
CONTROL_TRANSFERBIT = 10
CONTROL_USBTRAFFIC = 12
CONTROL_CURTEMP = 14
CONTROL_CURPWM = 15
CONTROL_MANULPWM = 16
CONTROL_COOLER = 18
CAM_COLOR = 20
CAM_BIN1X1MODE = 21
CAM_BIN2X2MODE = 22
CAM_8BITS = 34
CAM_16BITS = 35
CAM_GPS = 36
DEFAULT_GAIN = 53
DEFAULT_OFFSET = 54
OUTPUT_DATA_ACTUAL_BITS = 55
CAM_LIVEVIDEOMODE = 58

BAYER_PATTERNS = {1: 'GBRG', 2: 'GRBG', 3: 'BGGR', 4: 'RGGB'}   # CAM_COLOR answers

# --- zwoasi numbers used by CameraThread (python-zwoasi) ---------------------
ASI_GAIN = 0
ASI_EXPOSURE = 1
ASI_TEMPERATURE = 8
ASI_HIGH_SPEED_MODE = 14
ASI_COOLER_POWER_PERC = 15
ASI_TARGET_TEMP = 16
ASI_COOLER_ON = 17
ASI_IMG_RAW8 = 0
ASI_IMG_RAW16 = 2


GPS_HEADER_BYTES = 44
# QHY GPS seconds count from JD 2450000.5 (1995-10-10 00:00 UTC)
QHY_GPS_EPOCH_UNIX = (2450000.5 - 2440587.5) * 86400.0
GPS_STATES = {0: 'on', 1: 'searching', 2: 'locking', 3: 'locked'}


def _gps_iso(unix_seconds):
    import datetime as _dt
    return _dt.datetime.fromtimestamp(unix_seconds, tz=_dt.timezone.utc).isoformat(timespec='microseconds')


def decode_gps_header(raw):
    """Decode the QHY174M-GPS frame header (first 44 bytes of the frame).

    Layout as in INDI's QHY driver (big-endian): sequence number, latitude and
    longitude, then three time stamps (exposure start, exposure end, "now"),
    each a flag byte, whole seconds since JD 2450000.5 and a 24-bit count of the
    camera's 10 MHz clock; last, that clock's count over the last GPS second
    (PPS), used here to correct the crystal's drift. The high nibble of the
    "now" flag is the GPS state (3 = locked).
    """
    b = bytes(raw[:GPS_HEADER_BYTES])
    if len(b) < GPS_HEADER_BYTES:
        raise ValueError('a GPS header has 44 bytes')
    u32 = lambda i: int.from_bytes(b[i:i + 4], 'big')
    u24 = lambda i: int.from_bytes(b[i:i + 3], 'big')
    pps = u24(41)
    per_second = pps if 9_500_000 <= pps <= 10_500_000 else 10_000_000   # 10 MHz nominal

    def stamp(sec_at, count_at):
        sec, count = u32(sec_at), u24(count_at)
        return QHY_GPS_EPOCH_UNIX + sec + count / per_second

    lat_raw, lon_raw = u32(9), u32(13)
    latitude = (lat_raw % 1_000_000_000) // 10_000_000 + (lat_raw % 10_000_000) / 6_000_000.0
    longitude = (lon_raw % 1_000_000_000) // 1_000_000 + (lon_raw % 1_000_000) / 600_000.0
    start, end, now = stamp(18, 22), stamp(26, 30), stamp(34, 38)
    state = (b[33] & 0xF0) >> 4
    return dict(sequence=u32(0), width=int.from_bytes(b[5:7], 'big'), height=int.from_bytes(b[7:9], 'big'),
                latitude=round(-latitude if lat_raw > 1_000_000_000 else latitude, 7),
                longitude=round(-longitude if lon_raw > 1_000_000_000 else longitude, 7),
                start_unix=start, end_unix=end, now_unix=now,
                start_utc=_gps_iso(start), end_utc=_gps_iso(end), now_utc=_gps_iso(now),
                exposure_us=round((end - start) * 1e6, 1),
                start_flag=b[17], end_flag=b[25], now_flag=b[33], pps_count=pps,
                state=GPS_STATES.get(state, f'unknown ({state})'), locked=state == 3,
                raw=b.hex())


class QhyError(Exception):
    """A QHY SDK call failed. A message containing 'timeout' means no frame
    arrived in time (CameraThread retries those, as for ZWO timeouts)."""


# --- the SDK library -----------------------------------------------------------
def _sdk_filename():
    return ('qhyccd.dll' if sys.platform == 'win32' else
            'libqhyccd.dylib' if sys.platform == 'darwin' else 'libqhyccd.so')


def sdk_candidates():
    env = os.environ.get('QHYCCD_LIB')
    candidates = [env] if env else []
    root = Path(__file__).resolve().parent
    if getattr(sys, 'frozen', False):          # the packaged program: its folder, then its sdk folder
        exe_dir = Path(sys.executable).resolve().parent
        bundle = Path(getattr(sys, '_MEIPASS', exe_dir))
        candidates += [str(exe_dir / 'sdk' / _sdk_filename()), str(bundle / 'sdk' / _sdk_filename()),
                       str(exe_dir / _sdk_filename())]
    if sys.platform == 'win32':
        filename = 'qhyccd.dll'
        candidates += [str(root / filename), str(Path.cwd() / filename)]
        for e in ('PROGRAMFILES', 'PROGRAMFILES(X86)'):
            if os.environ.get(e):
                base = Path(os.environ[e])
                candidates += [str(base / 'QHYCCD' / 'AllInOne' / 'sdk' / 'x64' / filename),
                               str(base / 'QHYCCD' / 'SDK' / 'x64' / filename),
                               str(base / 'QHYCCD' / filename)]
    elif sys.platform == 'darwin':
        filename = 'libqhyccd.dylib'
        candidates += [str(root / filename), '/usr/local/lib/' + filename,
                       '/opt/homebrew/lib/' + filename, '/usr/lib/' + filename]
    else:
        filename = 'libqhyccd.so'
        candidates += [str(root / filename), '/usr/local/lib/' + filename, '/usr/lib/' + filename,
                       '/usr/lib/x86_64-linux-gnu/' + filename, '/usr/lib/aarch64-linux-gnu/' + filename,
                       '/usr/lib/arm-linux-gnueabihf/' + filename]
    found = ctypes.util.find_library('qhyccd')
    if found:
        candidates.append(found)
    return [p for p in dict.fromkeys(candidates) if p]


def _bind(lib):
    """Declare the C signatures of the functions used (qhyccd.h)."""
    H, U32, U8, D = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint8, ctypes.c_double
    PU32, PD = ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_double)
    sigs = {
        'InitQHYCCDResource': (U32, []),
        'ReleaseQHYCCDResource': (U32, []),
        'ScanQHYCCD': (U32, []),
        'GetQHYCCDId': (U32, [U32, ctypes.c_char_p]),
        'OpenQHYCCD': (H, [ctypes.c_char_p]),
        'CloseQHYCCD': (U32, [H]),
        'SetQHYCCDStreamMode': (U32, [H, U8]),
        'InitQHYCCD': (U32, [H]),
        'IsQHYCCDControlAvailable': (U32, [H, ctypes.c_int]),
        'SetQHYCCDParam': (U32, [H, ctypes.c_int, D]),
        'GetQHYCCDParam': (D, [H, ctypes.c_int]),
        'GetQHYCCDParamMinMaxStep': (U32, [H, ctypes.c_int, PD, PD, PD]),
        'SetQHYCCDResolution': (U32, [H, U32, U32, U32, U32]),
        'GetQHYCCDMemLength': (U32, [H]),
        'BeginQHYCCDLive': (U32, [H]),
        'GetQHYCCDLiveFrame': (U32, [H, PU32, PU32, PU32, PU32, ctypes.c_void_p]),
        'StopQHYCCDLive': (U32, [H]),
        'SetQHYCCDBinMode': (U32, [H, U32, U32]),
        'SetQHYCCDBitsMode': (U32, [H, U32]),
        'GetQHYCCDChipInfo': (U32, [H, PD, PD, PU32, PU32, PD, PD, PU32]),
    }
    optional = {
        'GetQHYCCDModel': (U32, [ctypes.c_char_p, ctypes.c_char_p]),
        'SetQHYCCDReadMode': (U32, [H, U32]),
        'GetQHYCCDNumberOfReadModes': (U32, [H, PU32]),
        'GetQHYCCDReadModeName': (U32, [H, U32, ctypes.c_char_p]),
        'SetQHYCCDDebayerOnOff': (U32, [H, ctypes.c_bool]),
        'GetQHYCCDSDKVersion': (U32, [PU32, PU32, PU32, PU32]),
        'SetQHYCCDLogLevel': (None, [U8]),
        'EnableQHYCCDMessage': (None, [ctypes.c_bool]),
    }
    for name, (res, args) in list(sigs.items()) + list(optional.items()):
        try:
            fn = getattr(lib, name)
        except AttributeError:
            if name in sigs:
                raise QhyError(f'{name} is missing from the QHY SDK library') from None
            continue
        fn.restype, fn.argtypes = res, args
    return lib


class _Sdk:
    def __init__(self, path):
        loader = ctypes.WinDLL if sys.platform == 'win32' and struct.calcsize('P') == 4 else ctypes.CDLL
        if sys.platform == 'win32' and os.path.dirname(path) and hasattr(os, 'add_dll_directory'):
            os.add_dll_directory(os.path.dirname(os.path.abspath(path)))   # DLLs qhyccd.dll needs
        self.path = path
        self.lib = _bind(loader(path))
        for quiet in ('EnableQHYCCDMessage', 'SetQHYCCDLogLevel'):
            fn = getattr(self.lib, quiet, None)
            if fn is not None:
                try:
                    fn(False if quiet == 'EnableQHYCCDMessage' else 0)
                except Exception:   # noqa: BLE001 - only quietens the SDK's console output
                    pass
        ret = self.lib.InitQHYCCDResource()
        if ret != QHYCCD_SUCCESS:
            raise QhyError(f'InitQHYCCDResource failed (code {ret})')
        self.lock = threading.Lock()     # ScanQHYCCD/Open are not documented as thread-safe
        self.scanned = False             # OpenQHYCCD needs a ScanQHYCCD first
        atexit.register(self.release)

    def release(self):
        try:
            self.lib.ReleaseQHYCCDResource()
        except Exception:   # noqa: BLE001
            pass

    def version(self):
        fn = getattr(self.lib, 'GetQHYCCDSDKVersion', None)
        if fn is None:
            return None
        y, m, d, s = (ctypes.c_uint32() for _ in range(4))
        if fn(ctypes.byref(y), ctypes.byref(m), ctypes.byref(d), ctypes.byref(s)) != QHYCCD_SUCCESS:
            return None
        return f'{y.value}.{m.value}.{d.value}'


_SDK = None


def load_qhy_sdk():
    """Load the QHY SDK once; returns the loaded library's path."""
    global _SDK
    if _SDK is not None:
        return _SDK.path
    failures = []
    for candidate in sdk_candidates():
        if not Path(candidate).is_file() and os.sep in candidate:
            continue
        try:
            _SDK = _Sdk(candidate)
            return candidate
        except (OSError, QhyError) as exc:
            failures.append(f'{candidate}: {exc}')
    name = ('qhyccd.dll' if sys.platform == 'win32' else
            'libqhyccd.dylib' if sys.platform == 'darwin' else 'libqhyccd.so')
    msg = f'Unable to load the QHY SDK ({name}). Set QHYCCD_LIB to its complete path.'
    if failures:
        msg += '\nLoad failures:\n' + '\n'.join(failures)
    raise QhyError(msg)


def _sdk():
    load_qhy_sdk()
    return _SDK


def list_qhy_cameras():
    """[(camera id, model)] of the connected QHY cameras. The id (for example
    'QHY174M-6b7c58b1e3d4b8b5a') is what QhyCamera opens."""
    sdk = _sdk()
    out = []
    with sdk.lock:
        n = int(sdk.lib.ScanQHYCCD())
        sdk.scanned = True
        if n == QHYCCD_ERROR:
            return out
        for i in range(n):
            buf = ctypes.create_string_buffer(64)
            if sdk.lib.GetQHYCCDId(i, buf) != QHYCCD_SUCCESS:
                continue
            cam_id = buf.value.decode('ascii', 'replace')
            model = cam_id.rsplit('-', 1)[0] if '-' in cam_id else cam_id
            get_model = getattr(sdk.lib, 'GetQHYCCDModel', None)
            if get_model is not None:
                mbuf = ctypes.create_string_buffer(64)
                try:
                    if get_model(buf.value, mbuf) == QHYCCD_SUCCESS and mbuf.value:
                        model = mbuf.value.decode('ascii', 'replace')
                except Exception:   # noqa: BLE001
                    pass
            out.append((cam_id, model))
    return out


# --- the camera ------------------------------------------------------------------
def _valid(value):
    """GetQHYCCDParam answers QHYCCD_ERROR (as a double) for unknown controls."""
    return value is not None and abs(value) < 1e9


class QhyCamera:
    """One QHY camera in live-video mode, with zwoasi.Camera's methods."""

    counts_dropped_frames = False

    def __init__(self, cam_id, read_mode=None, offset=None, usb_traffic=None, gps=None):
        self.sdk = _sdk()
        self.lib = self.sdk.lib
        self.id = cam_id if isinstance(cam_id, str) else self._id_from_index(int(cam_id))
        self.model = self.id.rsplit('-', 1)[0] if '-' in self.id else self.id
        self.h = None
        self.live = False
        if not self.sdk.scanned:
            list_qhy_cameras()
        with self.sdk.lock:
            self.h = self.lib.OpenQHYCCD(self.id.encode('ascii'))
        if not self.h:
            raise QhyError(f'OpenQHYCCD({self.id}) failed: camera not found or already open '
                           '(close SharpCap, FireCapture or a connected INDI driver)')
        try:
            self._setup(read_mode, offset, usb_traffic, gps)
        except Exception:
            self.close()
            raise

    def _id_from_index(self, index):
        cams = list_qhy_cameras()
        if not 0 <= index < len(cams):
            raise QhyError(f'QHY camera index {index} invalid. Connected: {[c[0] for c in cams]}')
        return cams[index][0]

    # set-up -------------------------------------------------------------------
    def _check(self, ret, what):
        if ret != QHYCCD_SUCCESS:
            raise QhyError(f'{what} failed (QHY code {ret})')

    def _available(self, control):
        return self.lib.IsQHYCCDControlAvailable(self.h, control) == QHYCCD_SUCCESS

    def _range(self, control):
        lo, hi, step = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        if self.lib.GetQHYCCDParamMinMaxStep(self.h, control, ctypes.byref(lo), ctypes.byref(hi),
                                             ctypes.byref(step)) != QHYCCD_SUCCESS:
            return None
        return lo.value, hi.value, step.value

    def _get(self, control):
        value = self.lib.GetQHYCCDParam(self.h, control)
        return value if _valid(value) else None

    def _set(self, control, value, what):
        self._check(self.lib.SetQHYCCDParam(self.h, control, float(value)), what)

    def _setup(self, read_mode, offset, usb_traffic, gps=None):
        L, h = self.lib, self.h
        self.read_mode = None
        if read_mode is not None:
            fn = getattr(L, 'SetQHYCCDReadMode', None)
            if fn is None:
                raise QhyError('this QHY SDK has no read modes (SetQHYCCDReadMode)')
            self._check(fn(h, int(read_mode)), f'SetQHYCCDReadMode({read_mode})')
            self.read_mode = int(read_mode)
        self._check(L.SetQHYCCDStreamMode(h, 1), 'SetQHYCCDStreamMode(live video)')
        self._check(L.InitQHYCCD(h), 'InitQHYCCD')
        cw, ch, pw, ph = (ctypes.c_double() for _ in range(4))
        iw, ih, bpp = (ctypes.c_uint32() for _ in range(3))
        self._check(L.GetQHYCCDChipInfo(h, ctypes.byref(cw), ctypes.byref(ch), ctypes.byref(iw),
                                        ctypes.byref(ih), ctypes.byref(pw), ctypes.byref(ph),
                                        ctypes.byref(bpp)), 'GetQHYCCDChipInfo')
        self.max_width, self.max_height = int(iw.value), int(ih.value)
        self.pixel_size_um = float(pw.value)
        color = L.IsQHYCCDControlAvailable(h, CAM_COLOR)
        self.bayer = BAYER_PATTERNS.get(int(color))
        if self.bayer and getattr(L, 'SetQHYCCDDebayerOnOff', None) is not None:
            L.SetQHYCCDDebayerOnOff(h, False)        # the raw mosaic, one channel
        self.has_8bit = self._available(CAM_8BITS)
        self.has_16bit = self._available(CAM_16BITS)
        if not (self.has_8bit or self.has_16bit):
            self.has_8bit = True                      # very old SDKs don't answer: 8-bit works
        self.bins = [1] + ([2] if self._available(CAM_BIN2X2MODE) else [])
        # INDI's note: some SDKs report CAM_GPS on cameras without GPS; only the
        # QHY174 family has it, so both conditions are required.
        self.has_gps = self._available(CAM_GPS) and '174' in self.id
        self.gps_enabled = False
        if gps and not self.has_gps:
            raise QhyError(f'{self.model} has no GPS')
        if self.has_gps and gps is not False:
            self._set(CAM_GPS, 1, 'GPS header on')
            self.gps_enabled = True
        self.last_frame_metadata = None
        actual = self._get(OUTPUT_DATA_ACTUAL_BITS) if self._available(OUTPUT_DATA_ACTUAL_BITS) else None
        if actual and 8 <= actual <= 16:
            self.adc_bits = int(actual)
        else:
            self.adc_bits = int(bpp.value) if 8 <= bpp.value <= 16 else 16
        # exposure (µs) and gain
        self.exposure_range = self._range(CONTROL_EXPOSURE) or (1.0, 3_600_000_000.0, 1.0)
        self.gain_range = self._range(CONTROL_GAIN) or (0.0, 100.0, 1.0)
        default_gain = self._get(DEFAULT_GAIN) if self._available(DEFAULT_GAIN) else None
        if default_gain is None:
            default_gain = self._get(CONTROL_GAIN)
        lo, hi, _ = self.gain_range
        self.default_gain = int(max(lo, min(hi, default_gain if default_gain is not None else lo)))
        # offset (black level): an offset of 0 clips the sky background at zero
        self.offset = None
        if self._available(CONTROL_OFFSET):
            if offset is None and self._available(DEFAULT_OFFSET):
                offset = self._get(DEFAULT_OFFSET)
            if offset is not None:
                self._set(CONTROL_OFFSET, offset, f'offset {offset}')
                self.offset = offset
            else:
                self.offset = self._get(CONTROL_OFFSET)
        self.usb_traffic = None
        if usb_traffic is not None:
            if not self._available(CONTROL_USBTRAFFIC):
                raise QhyError('this camera has no USB traffic setting')
            self._set(CONTROL_USBTRAFFIC, usb_traffic, f'USB traffic {usb_traffic}')
            self.usb_traffic = usb_traffic
        elif self._available(CONTROL_USBTRAFFIC):
            self.usb_traffic = self._get(CONTROL_USBTRAFFIC)
        # temperature and cooler
        self.has_temperature = self._available(CONTROL_CURTEMP)
        self.has_cooler = self._available(CONTROL_COOLER)
        self.has_pwm = self._available(CONTROL_CURPWM)
        self.cooler_range = (self._range(CONTROL_COOLER) if self.has_cooler else None) or (-50.0, 50.0, 1.0)
        self.target_temp = int(max(self.cooler_range[0], min(self.cooler_range[1], 0)))
        self.cooler_on = False
        # state mirrored for CameraThread
        self.exposure_us = int(max(self.exposure_range[0], 10000))
        self.gain = self.default_gain
        self.bin = 1
        self.image_type = ASI_IMG_RAW8 if self.has_8bit else ASI_IMG_RAW16
        self.roi = (0, 0, self.max_width, self.max_height)
        self._scratch = None
        self._scratch_len = 0

    # zwoasi.Camera API ----------------------------------------------------------
    def get_camera_property(self):
        formats = ([ASI_IMG_RAW8] if self.has_8bit else []) + ([ASI_IMG_RAW16] if self.has_16bit else [])
        return dict(Name=self.model, CameraID=self.id, MaxWidth=self.max_width, MaxHeight=self.max_height,
                    IsColorCam=self.bayer is not None, BayerPattern=self.bayer, BitDepth=self.adc_bits,
                    SupportedVideoFormat=formats, SupportedBins=list(self.bins),
                    PixelSize=self.pixel_size_um, IsCoolerCam=self.has_cooler, Sdk='QHY',
                    HasGPS=self.has_gps, GPSHeader=self.gps_enabled, ReadMode=self.read_mode, Offset=self.offset,
                    USBTraffic=self.usb_traffic)

    def get_controls(self):
        def ctl(name, ctype, lo, hi, default, writable=True):
            return dict(Name=name, ControlType=ctype, MinValue=int(lo), MaxValue=int(hi),
                        DefaultValue=int(default), IsWritable=writable, IsAutoSupported=False)
        e, g = self.exposure_range, self.gain_range
        out = dict(Exposure=ctl('Exposure', ASI_EXPOSURE, max(1, e[0]), e[1], self.exposure_us),
                   Gain=ctl('Gain', ASI_GAIN, g[0], g[1], self.default_gain))
        if self.has_temperature:
            out['Temperature'] = ctl('Temperature', ASI_TEMPERATURE, -500, 1000, 0, writable=False)
        if self.has_cooler:
            lo, hi, _ = self.cooler_range
            out['TargetTemp'] = ctl('TargetTemp', ASI_TARGET_TEMP, lo, hi, self.target_temp)
            out['CoolerOn'] = ctl('CoolerOn', ASI_COOLER_ON, 0, 1, 0)
            if self.has_pwm:
                out['CoolerPowerPerc'] = ctl('CoolerPowerPerc', ASI_COOLER_POWER_PERC, 0, 100, 0,
                                             writable=False)
        return out

    def set_control_value(self, control, value, auto=False):
        if auto:
            raise QhyError('automatic exposure/gain is not used with QHY cameras')
        if control == ASI_EXPOSURE:
            self._set(CONTROL_EXPOSURE, int(value), f'exposure {value} µs')
            self.exposure_us = int(value)
        elif control == ASI_GAIN:
            self._set(CONTROL_GAIN, int(value), f'gain {value}')
            self.gain = int(value)
        elif control == ASI_TARGET_TEMP and self.has_cooler:
            self.target_temp = int(value)
            if self.cooler_on:
                self._set(CONTROL_COOLER, self.target_temp, f'cooler target {value} °C')
        elif control == ASI_COOLER_ON and self.has_cooler:
            if value:
                self._set(CONTROL_COOLER, self.target_temp, f'cooler target {self.target_temp} °C')
            elif self._available(CONTROL_MANULPWM):
                self._set(CONTROL_MANULPWM, 0, 'cooler off')
            self.cooler_on = bool(value)
        elif control == ASI_HIGH_SPEED_MODE:
            raise QhyError('high-speed readout is a ZWO setting; QHY cameras have no equivalent')
        else:
            raise QhyError(f'control {control} is not available on this QHY camera')

    def get_control_value(self, control):
        if control == ASI_EXPOSURE:
            return self.exposure_us, False
        if control == ASI_GAIN:
            return self.gain, False
        if control == ASI_TEMPERATURE:
            if self.cooler_on:              # the SDK's cooling loop expects the target regularly
                self.lib.SetQHYCCDParam(self.h, CONTROL_COOLER, float(self.target_temp))
            t = self._get(CONTROL_CURTEMP)
            return (int(round(t * 10)) if t is not None else 0), False   # zwoasi: tenths of °C
        if control == ASI_COOLER_POWER_PERC:
            pwm = self._get(CONTROL_CURPWM)
            return (int(round(max(0.0, min(255.0, pwm)) * 100 / 255)) if pwm is not None else 0), False
        if control == ASI_COOLER_ON:
            return int(self.cooler_on), False
        if control == ASI_TARGET_TEMP:
            return self.target_temp, False
        raise QhyError(f'control {control} is not available on this QHY camera')

    def set_roi(self, start_x=None, start_y=None, width=None, height=None, bins=None, image_type=None):
        """ROI in binned pixels, as zwoasi. Call with video stopped (CameraThread does)."""
        if self.live:
            raise QhyError('set_roi while live video is running')
        bins = int(bins or self.bin)
        if bins not in self.bins:
            raise QhyError(f'bin{bins} is not supported by {self.model} (supported: {self.bins})')
        image_type = self.image_type if image_type is None else image_type
        if image_type == ASI_IMG_RAW16 and not self.has_16bit:
            raise QhyError(f'{self.model} has no 16-bit video')
        if image_type not in (ASI_IMG_RAW8, ASI_IMG_RAW16):
            raise QhyError(f'image type {image_type} is not supported (RAW8 or RAW16 only)')
        bw, bh = self.max_width // bins, self.max_height // bins
        width = int(width if width is not None else bw)
        height = int(height if height is not None else bh)
        start_x = int(start_x if start_x is not None else (bw - width) // 2)
        start_y = int(start_y if start_y is not None else (bh - height) // 2)
        if width < 1 or height < 1 or start_x < 0 or start_y < 0 or start_x + width > bw or start_y + height > bh:
            raise QhyError(f'ROI {start_x},{start_y} {width}x{height} outside the {bw}x{bh} bin{bins} sensor')
        bits = 16 if image_type == ASI_IMG_RAW16 else 8
        self._check(self.lib.SetQHYCCDBitsMode(self.h, bits), f'{bits}-bit mode')
        self._check(self.lib.SetQHYCCDBinMode(self.h, bins, bins), f'bin{bins}')
        self._check(self.lib.SetQHYCCDResolution(self.h, start_x, start_y, width, height),
                    f'ROI {start_x},{start_y} {width}x{height}')
        self.roi, self.bin, self.image_type = (start_x, start_y, width, height), bins, image_type

    def get_roi(self):
        return self.roi

    def get_bin(self):
        return self.bin

    def start_video_capture(self):
        if self.live:
            return
        need = int(self.lib.GetQHYCCDMemLength(self.h))
        if need == QHYCCD_ERROR or need <= 0:
            need = self.max_width * self.max_height * 2
        need = max(need, self.roi[2] * self.roi[3] * 2)
        if need > self._scratch_len:
            self._scratch = (ctypes.c_uint8 * need)()
            self._scratch_len = need
        self._check(self.lib.BeginQHYCCDLive(self.h), 'BeginQHYCCDLive')
        self.live = True

    def stop_video_capture(self):
        if self.live:
            self.live = False
            self.lib.StopQHYCCDLive(self.h)

    def get_video_data(self, timeout=None, buffer_=None):
        """The next frame's raw pixels (bytes of one channel, 8 or 16 bit, little-endian).

        GetQHYCCDLiveFrame answers QHYCCD_ERROR until a new frame is ready, so it
        is polled. Frames whose size doesn't match the configured ROI/format
        (left over from before a reconfiguration) are discarded."""
        if not self.live:
            raise QhyError('video capture is not running')
        want_bpp = 16 if self.image_type == ASI_IMG_RAW16 else 8
        rx, ry, rw, rh = self.roi
        nbytes = rw * rh * want_bpp // 8
        if buffer_ is not None:
            if not isinstance(buffer_, bytearray):        # as python-zwoasi
                raise TypeError('Supplied buffer must be a bytearray')
            if len(buffer_) != nbytes:
                raise ValueError(f'buffer is {len(buffer_)} bytes, frame is {nbytes}')
        timeout_s = (timeout if timeout is not None and timeout > 0 else 5000) / 1000.0
        deadline = time.monotonic() + timeout_s
        w, h, bpp, ch = (ctypes.c_uint32() for _ in range(4))
        mismatch = None
        while True:
            ret = self.lib.GetQHYCCDLiveFrame(self.h, ctypes.byref(w), ctypes.byref(h), ctypes.byref(bpp),
                                              ctypes.byref(ch), self._scratch)
            if ret == QHYCCD_SUCCESS:
                if (w.value, h.value, bpp.value, ch.value) == (rw, rh, want_bpp, 1):
                    break
                mismatch = (w.value, h.value, bpp.value, ch.value)
            if time.monotonic() >= deadline:
                if mismatch is not None:
                    raise QhyError(f'{self.model} delivered {mismatch[0]}x{mismatch[1]} {mismatch[2]}-bit '
                                   f'{mismatch[3]}-channel frames, expected {rw}x{rh} {want_bpp}-bit mono')
                raise QhyError(f'timeout: no frame from {self.model} within {timeout_s:.1f} s')
            time.sleep(0.0005)
        out = bytearray(ctypes.string_at(self._scratch, nbytes)) if buffer_ is None else buffer_
        if buffer_ is not None:
            ctypes.memmove((ctypes.c_char * nbytes).from_buffer(buffer_), self._scratch, nbytes)
        self.last_frame_metadata = None
        if self.gps_enabled and nbytes >= GPS_HEADER_BYTES:
            try:
                gps = decode_gps_header(out[:GPS_HEADER_BYTES])
            except Exception as exc:   # noqa: BLE001 - a bad header must not stop acquisition
                gps = dict(error=str(exc))
            self.last_frame_metadata = dict(gps=gps)
            # Hide the header from the detector: replace it with the pixels of
            # the rows just below (whole rows, so the columns stay aligned).
            row_bytes = rw * want_bpp // 8
            rows = -(-GPS_HEADER_BYTES // row_bytes)
            src = rows * row_bytes
            if src + GPS_HEADER_BYTES <= nbytes:
                out[:GPS_HEADER_BYTES] = out[src:src + GPS_HEADER_BYTES]
        return out

    def get_dropped_frames(self):
        return 0           # the QHY SDK doesn't count dropped frames

    def close(self):
        if self.h:
            try:
                self.stop_video_capture()
            finally:
                with self.sdk.lock:
                    self.lib.CloseQHYCCD(self.h)
                self.h = None
