# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Mount pulse backends.  No mount commands run on the GUI thread.

Ekos uses the pre-existing, tested CEM70 D-Bus implementation. ASCOM uses
Windows COM PulseGuide, or the standards-based Alpaca HTTP PulseGuide method.
Neither ASCOM backend changes tracking rate or mount slew speed.
"""
import json
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

from ekos_tracking import (EkosPulseBridge, calibrate_vectors, corrections, estimate_backlash_ms,
                           PULSE_LIMITS_MS, GuideProfile, PROFILES, profile_for,
                           choose_correction, progress_verdict, direction_vector)

GUIDE_DIRECTIONS = {'N': 0, 'S': 1, 'E': 2, 'W': 3}


class ASCOMPulseBridge:
    """Serialized ASCOM PulseGuide backend (COM or Alpaca).

    Supports only PulseGuide-capable telescope drivers. The application's
    existing CEM70/Ekos manual slew rate slider does not apply to ASCOM.
    """
    def __init__(self, kind, address):
        if kind not in ('com', 'alpaca'):
            raise ValueError('Unknown ASCOM type')
        self.kind = kind
        self.address = address.strip()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='ascom-pulse')
        self.connected = False
        self.busy = False
        self._telescope = None
        self._com_python = None
        self._client_id = 418
        self._seq = 0
        self._device = 0
        self._base = None
        self._abort_requested = threading.Event()

    def _request(self, method, field, params=None):
        self._seq += 1
        params = dict(params or {})
        params.update(ClientID=self._client_id, ClientTransactionID=self._seq)
        base = f'{self._base}/api/v1/telescope/{self._device}/{field}'
        if method == 'GET':
            url = base + '?' + urlencode(params)
            req = Request(url, method='GET')
        else:
            req = Request(base, data=urlencode(params).encode('ascii'), method='PUT',
                          headers={'Content-Type': 'application/x-www-form-urlencoded'})
        with urlopen(req, timeout=5) as response:
            payload = json.loads(response.read().decode('utf8'))
        if int(payload.get('ErrorNumber', 0)) != 0:
            raise RuntimeError(f'ASCOM Alpaca {field}: {payload.get("ErrorMessage", "error")}')
        return payload.get('Value')

    def connect(self, requested_device='', speed_index=2):
        def task():
            if self.kind == 'com':
                if sys.platform != 'win32':
                    raise RuntimeError('ASCOM COM requires Windows. Use ASCOM Alpaca on Linux/macOS.')
                try:
                    import pythoncom
                    from win32com.client import Dispatch
                except ImportError as exc:
                    raise RuntimeError('ASCOM COM requires pywin32 (pip install pywin32)') from exc
                pythoncom.CoInitialize()
                self._com_python = pythoncom
                try:
                    progid = self.address or requested_device
                    if not progid:
                        raise RuntimeError('Enter a telescope ASCOM ProgID, e.g. ASCOM.Simulator.Telescope')
                    scope = Dispatch(progid)
                    scope.Connected = True
                    if not bool(scope.CanPulseGuide):
                        raise RuntimeError('ASCOM telescope does not support PulseGuide')
                    self._telescope = scope
                    self.connected = True
                    return f'ASCOM COM connected: {progid} (PulseGuide)'
                except Exception:
                    pythoncom.CoUninitialize()
                    self._com_python = None
                    raise
            else:
                parts = urlsplit(self.address)
                if parts.scheme not in ('http', 'https') or not parts.netloc:
                    raise RuntimeError('Alpaca address must be http://HOST:PORT or https://HOST:PORT')
                self._base = f'{parts.scheme}://{parts.netloc}'
                # Optional /0 suffix lets users select a nondefault Alpaca device.
                path = parts.path.strip('/')
                if path:
                    if not path.isdecimal():
                        raise RuntimeError('Alpaca address path must be empty or a numeric device ID')
                    self._device = int(path)
                if self._request('GET', 'connected') is not True:
                    self._request('PUT', 'connected', {'Connected': 'true'})
                if not self._request('GET', 'canpulseguide'):
                    raise RuntimeError('Alpaca telescope does not support PulseGuide')
                self.connected = True
                return f'ASCOM Alpaca connected: {self._base} device {self._device}'
        return self.executor.submit(task)

    # ASCOM PulseGuide is always a guide-rate pulse timed by the driver.
    mode = 'guide'
    guide_available = True

    def available_modes(self):
        return ('guide',)

    def set_mode(self, mode):
        if mode != 'guide':
            raise RuntimeError('ASCOM backend only supports PulseGuide (guide pulses)')
        return mode

    def pulse(self, direction, duration_ms, mode=None):
        if not self.connected or self.busy:
            raise RuntimeError('ASCOM mount disconnected or busy')
        ms = int(duration_ms)
        low, high = PULSE_LIMITS_MS['guide']
        if direction not in GUIDE_DIRECTIONS or not (low <= ms <= high):
            raise ValueError(f'Pulse must be N/S/E/W, duration {low}–{high} ms')
        self.busy = True
        self._abort_requested.clear()
        def task():
            try:
                if self.kind == 'com':
                    self._telescope.PulseGuide(GUIDE_DIRECTIONS[direction], ms)
                    # COM PulseGuide is normally blocking, but some drivers return early.
                    # Wait for the move to finish to avoid overlapping pulses.
                    deadline = time.monotonic() + max(3., ms/1000 + 2.)
                    while (time.monotonic() < deadline and
                           bool(self._telescope.IsPulseGuiding)):
                        if self._abort_requested.is_set():
                            break
                        time.sleep(0.02)
                else:
                    self._request('PUT', 'pulseguide',
                                  {'Direction': GUIDE_DIRECTIONS[direction], 'Duration': ms})
                    deadline = time.monotonic() + max(3., ms/1000 + 2.)
                    while time.monotonic() < deadline and self._request('GET', 'ispulseguiding'):
                        if self._abort_requested.is_set():
                            break
                        time.sleep(0.03)
                return direction, ms, time.monotonic()
            finally:
                self.busy = False
        return self.executor.submit(task)

    def _abort(self):
        self._abort_requested.set()
        # AbortSlew is the standards-based emergency stop. Not all drivers
        # interrupt PulseGuide using AbortSlew; warn users accordingly.
        if self.connected:
            if self.kind == 'com':
                # COM's apartment is thread-affine. For emergency stop from
                # the GUI's separate abort thread, use a fresh COM apartment.
                import pythoncom
                from win32com.client import Dispatch
                pythoncom.CoInitialize()
                try:
                    Dispatch(self.address).AbortSlew()
                finally:
                    pythoncom.CoUninitialize()
            else:
                self._request('PUT', 'abortslew')

    def stop(self):
        self._abort_requested.set()
        return self.executor.submit(self._abort)

    def shutdown(self):
        self._abort_requested.set()
        self.executor.shutdown(wait=False, cancel_futures=True)
        # Windows COM objects must be finalized in their initializing thread;
        # the executor may be busy. Leave COM apartment cleanup to process exit.
