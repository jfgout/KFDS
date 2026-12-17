# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Non-blocking Ekos D-Bus mount pulse controller and 2-D calibration math.

Commands run on one background executor thread. Never enable on a real mount
until the advertised DBus methods, direction mappings and slew speed are checked.
"""
from __future__ import annotations

import ast
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

SERVICE = 'org.kde.kstars'
PATH = '/KStars/Ekos/Mount'
INTERFACE = 'org.kde.kstars.Ekos.Mount'
INDI_PATH = '/KStars/INDI'
INDI_IFACE = 'org.kde.kstars.INDI'
CEM70_SLEW_RATES = ('1x', '2x', '8x', '16x', '64x', '128x', '256x', '512x', 'MAX')
DIRECTIONS = {'N': (0, -1), 'S': (1, -1), 'W': (-1, 0), 'E': (-1, 1)}
PULSE_MODES = ('guide', 'motion')
# Accepted pulse lengths per mode.  Guide pulses run at the mount guide rate
# (typically 0.5x sidereal), so useful lengths are ~10x longer than 8x moves.
PULSE_LIMITS_MS = {'motion': (50, 500), 'guide': (10, 6000)}
TIMED_GUIDE = {'N': ('TELESCOPE_TIMED_GUIDE_NS', 'TIMED_GUIDE_N', 'TIMED_GUIDE_S'),
               'S': ('TELESCOPE_TIMED_GUIDE_NS', 'TIMED_GUIDE_S', 'TIMED_GUIDE_N'),
               'W': ('TELESCOPE_TIMED_GUIDE_WE', 'TIMED_GUIDE_W', 'TIMED_GUIDE_E'),
               'E': ('TELESCOPE_TIMED_GUIDE_WE', 'TIMED_GUIDE_E', 'TIMED_GUIDE_W')}


def _run(args, timeout=4):
    p = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
    if p.returncode:
        raise RuntimeError((p.stderr or p.stdout or 'D-Bus call failed').strip())
    return p.stdout


class EkosPulseBridge:
    """Serialized, bounded motion pulses; no Qt objects used from worker thread."""

    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='ekos-pulse')
        self.connected = False
        self.busy = False
        self.last_pulse_finished = 0.0
        self.backend = None
        self.mount_name = None
        self.indi_slew_elements = []
        self.guide_available = False
        self.guide_rate = None
        self.state_query = False
        self.mode = None

    @staticmethod
    def _dbus(path, interface, method, *arguments, timeout=4):
        return _run(['gdbus', 'call', '--session', '--dest', SERVICE,
                     '--object-path', path, '--method', interface + '.' + method,
                     *[str(x) for x in arguments]], timeout=timeout)

    @staticmethod
    def _check_true(result):
        if 'true' not in result.lower():
            raise RuntimeError('KStars INDI rejected the property command: ' + result.strip())

    @staticmethod
    def _parse_list(raw):
        """Parse gdbus arrays, including typed/annotated variants of QStringList."""
        try:
            value = ast.literal_eval(raw.strip())
            if isinstance(value, tuple) and value and isinstance(value[0], (list, tuple)):
                return list(value[0])
            if isinstance(value, (list, tuple)):
                return list(value)
        except (ValueError, SyntaxError, TypeError):
            pass
        # Some gdbus versions annotate arrays with an explicit type name.
        quoted = re.findall(r"'((?:\\.|[^'])*)'", raw)
        if quoted and ('[' in raw or 'array' in raw.lower()):
            return [x.replace("\\'", "'") for x in quoted]
        raise RuntimeError('Cannot parse KStars D-Bus list: ' + raw[:400])

    def _indi_slew_options(self, properties):
        """Fetch driver-advertised switch element names; never assume 9 rates."""
        elems = []
        marker = '.TELESCOPE_SLEW_RATE.'
        for entry in properties:
            if marker in entry:
                element = entry.split(marker, 1)[1]
                if element and element not in elems:
                    elems.append(element)
        return elems

    def _mount_slew_index(self):
        """Read the actual writable Ekos Mount slewRate D-Bus property."""
        raw = self._dbus(PATH, 'org.freedesktop.DBus.Properties', 'Get',
                         INTERFACE, 'slewRate')
        # gdbus response usually resembles (<2>,) or (<int32 2>,).
        match = re.search(r'<(?:int32\s+)?(-?\d+)>', raw)
        if not match:
            raise RuntimeError('Cannot parse Ekos slewRate property: ' + raw)
        return int(match.group(1))

    def _apply_slew_rate(self, index):
        if index not in range(len(CEM70_SLEW_RATES)):
            raise ValueError('CEM70 speed index outside supported range')
        # The diagnostic supplied by the user confirms that Ekos exposes a
        # read/write property, NOT a setSlewRate() method. Use Properties.Set.
        if self.backend in ('indi', 'mount'):
            try:
                self._dbus(PATH, 'org.freedesktop.DBus.Properties', 'Set',
                           INTERFACE, 'slewRate', f'<int32 {index}>')
                for _ in range(7):
                    if self._mount_slew_index() == index:
                        return f'CEM70 slew speed: {CEM70_SLEW_RATES[index]} (Ekos property)'
                    time.sleep(0.15)
            except Exception as exc:
                raise RuntimeError('Cannot set/read Ekos Mount slewRate property: ' + str(exc)) from exc
            raise RuntimeError('Ekos did not confirm requested slew speed')
        raise RuntimeError('No active motion backend')

    def set_slew_rate(self, index):
        if not self.connected or self.busy:
            raise RuntimeError('Cannot change speed while a pulse is in progress')
        return self.executor.submit(self._apply_slew_rate, index)

    # ---- v3.28: discovery of the INDI mount and its timed-guide support ----
    def _discover_indi(self, requested_device=''):
        """Find exactly one INDI mount (a device with TELESCOPE_MOTION_NS/WE).

        Requiring the motion properties excludes cameras with an ST-4 port,
        which also advertise TELESCOPE_TIMED_GUIDE_NS/WE but are not the mount.
        Returns a dict describing what the KStars INDI D-Bus object can do.
        """
        raw = _run(['gdbus', 'introspect', '--session', '--dest', SERVICE,
                    '--object-path', INDI_PATH], timeout=5)
        if not all(name in raw for name in ('getDevices', 'getProperties', 'sendProperty')):
            raise RuntimeError('INDI D-Bus object does not expose getDevices/getProperties/sendProperty')
        names = self._parse_list(self._dbus(INDI_PATH, INDI_IFACE, 'getDevices'))
        candidates = [requested_device] if requested_device else names
        mounts, errors = [], []
        for name in candidates:
            try:
                props = self._parse_list(self._dbus(INDI_PATH, INDI_IFACE, 'getProperties', name))
            except Exception as exc:
                errors.append(f'INDI device {name!r}: {exc}')
                continue
            joined = '\n'.join(props)
            if 'TELESCOPE_MOTION_NS' in joined and 'TELESCOPE_MOTION_WE' in joined:
                mounts.append((name, props, joined))
        if len(mounts) != 1:
            raise RuntimeError(f'Expected one mount with N/S and E/W properties, found '
                               f'{[x[0] for x in mounts]} among devices {names}'
                               + ('; ' + '; '.join(errors) if errors else ''))
        name, props, joined = mounts[0]
        return dict(
            name=name, props=props,
            motion=all(m in raw for m in ('setSwitch', 'getSwitch')),
            guide=('TELESCOPE_TIMED_GUIDE_NS' in joined and 'TELESCOPE_TIMED_GUIDE_WE' in joined
                   and 'setNumber' in raw),
            state_query='getPropertyState' in raw,
            guide_rate_known='GUIDE_RATE' in joined and 'getNumber' in raw)

    def _read_guide_rate(self):
        """Mount guide rate in multiples of sidereal, if the driver reports it."""
        rates = []
        for element in ('GUIDE_RATE_WE', 'GUIDE_RATE_NS', 'GUIDE_RATE'):
            try:
                raw = self._dbus(INDI_PATH, INDI_IFACE, 'getNumber',
                                 self.mount_name, 'GUIDE_RATE', element)
                match = re.search(r'(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)', raw)
                if match:
                    value = float(match.group(1))
                    if 0 < value <= 5:
                        rates.append(value)
            except Exception:
                continue
        return rates[0] if rates else None

    def set_mode(self, mode):
        """Select 'guide' (firmware-timed guide pulses) or 'motion' (timed slew)."""
        if mode not in PULSE_MODES:
            raise ValueError('Unknown pulse mode ' + repr(mode))
        if mode == 'guide' and not self.guide_available:
            raise RuntimeError('This mount does not offer INDI timed guide pulses')
        if mode == 'motion' and self.backend is None:
            raise RuntimeError('This mount connection has no slew-motion backend')
        self.mode = mode
        return mode

    def available_modes(self):
        return tuple(m for m, ok in (('guide', self.guide_available),
                                     ('motion', self.backend is not None)) if ok)

    def connect(self, requested_device='', speed_index=2, prefer_guide=True):
        """Inspect both mount and INDI endpoints.

        v3.28: also detects INDI timed guide pulses (TELESCOPE_TIMED_GUIDE_NS/WE)
        on the mount device.  Guide pulses are preferred when available; the
        8x slew-motion path is kept (unchanged discovery order) for manual
        recentring and as a fallback.  A failure to set the slew speed is
        fatal only when no guide pulses are available.
        """
        def check():
            self.backend = None
            self.mount_name = None
            self.indi_slew_elements = []
            self.guide_available = False
            self.guide_rate = None
            self.state_query = False
            self.mode = None
            errors = []
            indi = None
            try:
                indi = self._discover_indi(requested_device)
            except Exception as exc:
                errors.append('INDI discovery: ' + str(exc))
            motion_message = None
            try:
                output = _run(['gdbus', 'introspect', '--session', '--dest', SERVICE,
                               '--object-path', PATH], timeout=5)
                if INTERFACE in output and 'motionCommand' in output and 'slewRate' in output:
                    self.backend = 'mount'
                    try:
                        motion_message = 'Ekos Mount motion; ' + self._apply_slew_rate(speed_index)
                    except Exception as exc:
                        errors.append('Mount speed command: ' + str(exc))
                        self.backend = None
                else:
                    errors.append('Ekos Mount lacks the required motion+speed methods')
            except Exception as exc:
                errors.append('Ekos Mount introspection: ' + str(exc))
            if indi is not None:
                self.mount_name = indi['name']
                self.indi_slew_elements = self._indi_slew_options(indi['props'])
                self.state_query = indi['state_query']
                if self.backend is None and indi['motion']:
                    self.backend = 'indi'
                    try:
                        motion_message = (f'INDI motion on {self.mount_name}; '
                                          + self._apply_slew_rate(speed_index))
                    except Exception as exc:
                        errors.append('INDI motion speed: ' + str(exc))
                        self.backend = None
                if indi['guide']:
                    self.guide_available = True
                    if indi['guide_rate_known']:
                        self.guide_rate = self._read_guide_rate()
            if not self.guide_available and self.backend is None:
                raise RuntimeError('Cannot safely connect: no timed guide pulses and no '
                                   'slew motion with verified speed. '
                                   + ' | '.join(errors)
                                   + ' | Run python ekos_diagnostics.py and share its output.')
            self.mode = 'guide' if (self.guide_available and (prefer_guide or self.backend is None)) \
                else 'motion'
            parts = []
            if self.guide_available:
                rate = (f' at {self.guide_rate:g}x sidereal' if self.guide_rate else
                        ' (guide rate set in the mount driver)')
                parts.append(f'INDI guide pulses on {self.mount_name}{rate}')
            parts.append(motion_message or '8x slew motion unavailable')
            parts.append('corrections use ' + ('guide pulses' if self.mode == 'guide'
                                               else 'slew motion'))
            return '; '.join(parts)
        return self.executor.submit(check)

    def _indi_switch(self, prop, element, state):
        result = self._dbus(INDI_PATH, INDI_IFACE, 'setSwitch',
                            self.mount_name, prop, element, state)
        self._check_true(result)

    def _indi_send(self, prop):
        self._check_true(self._dbus(INDI_PATH, INDI_IFACE, 'sendProperty', self.mount_name, prop))

    def _motion(self, command, direction):
        if self.backend == 'mount':
            ns, we = DIRECTIONS[direction]
            return self._dbus(PATH, INTERFACE, 'motionCommand', command, ns, we, timeout=3)
        if self.backend != 'indi':
            raise RuntimeError('No D-Bus motion backend is configured')
        axis = 'NS' if direction in 'NS' else 'WE'
        prop = 'TELESCOPE_MOTION_' + axis
        names = {'N': 'MOTION_NORTH', 'S': 'MOTION_SOUTH',
                 'W': 'MOTION_WEST', 'E': 'MOTION_EAST'}
        opposite = {'N': 'S', 'S': 'N', 'E': 'W', 'W': 'E'}[direction]
        self._indi_switch(prop, names[opposite], 'Off')
        self._indi_switch(prop, names[direction], 'On' if command == 0 else 'Off')
        self._indi_send(prop)

    def _abort(self):
        messages = []
        if self.guide_available and self.mount_name:
            # A zero-length timed guide value ends a running pulse on INDI drivers.
            for prop, a, b in (TIMED_GUIDE['N'], TIMED_GUIDE['W']):
                try:
                    self._indi_number(prop, a, 0)
                    self._indi_number(prop, b, 0)
                    self._indi_send(prop)
                except Exception as exc:
                    messages.append(f'{prop}: {exc}')
        if self.backend is None:
            if messages:
                raise RuntimeError('Guide abort failed: ' + '; '.join(messages))
            return 'Guide pulses cleared'
        if self.backend == 'mount':
            return self._dbus(PATH, INTERFACE, 'abort', timeout=3)
        if self.backend == 'indi':
            # Stop both motion axes explicitly; do not park or change tracking mode.
            for axis, elements in [('NS', ('MOTION_NORTH', 'MOTION_SOUTH')),
                                   ('WE', ('MOTION_WEST', 'MOTION_EAST'))]:
                prop = 'TELESCOPE_MOTION_' + axis
                for element in elements:
                    self._indi_switch(prop, element, 'Off')
                self._indi_send(prop)
            return 'INDI motion switches set OFF'
        raise RuntimeError('No backend connected')

    def _indi_number(self, prop, element, value):
        result = self._dbus(INDI_PATH, INDI_IFACE, 'setNumber',
                            self.mount_name, prop, element, f'{float(value):.1f}')
        self._check_true(result)

    def _property_state(self, prop):
        raw = self._dbus(INDI_PATH, INDI_IFACE, 'getPropertyState', self.mount_name, prop)
        match = re.search(r"'([^']*)'", raw)
        return (match.group(1) if match else raw).strip().lower()

    def _timed_guide(self, direction, duration_ms):
        """One firmware-timed guide pulse at the mount guide rate.

        The mount controller times the pulse, so there is no host sleep in the
        timing path, no acceleration ramp and no slew-rate switching.  We still
        wait for the pulse to finish (property leaves Busy) so pulses never
        overlap and the caller knows when the image may be measured.
        """
        prop, element, opposite = TIMED_GUIDE[direction]
        self._indi_number(prop, opposite, 0)
        self._indi_number(prop, element, duration_ms)
        started = time.monotonic()
        self._indi_send(prop)
        time.sleep(duration_ms / 1000.0)
        if self.state_query:
            deadline = started + duration_ms / 1000.0 + 2.0
            while True:
                try:
                    state = self._property_state(prop)
                except Exception:
                    break             # cannot query: the full duration has elapsed
                if state == 'alert':
                    raise RuntimeError(f'Mount rejected guide pulse {direction} {duration_ms} ms '
                                       f'({prop} Alert)')
                if state != 'busy':
                    break
                if time.monotonic() > deadline:
                    raise RuntimeError(f'Guide pulse {direction} {duration_ms} ms did not '
                                       'complete within 2 s of its duration')
                time.sleep(0.02)
        return time.monotonic() - started

    def pulse(self, direction, duration_ms, mode=None):
        if not self.connected:
            raise RuntimeError('Ekos connection has not been verified')
        if self.busy:
            raise RuntimeError('Mount pulse already in progress')
        mode = mode or self.mode or 'motion'
        if mode not in PULSE_MODES:
            raise ValueError('Unknown pulse mode ' + repr(mode))
        if mode == 'guide' and not self.guide_available:
            raise RuntimeError('Timed guide pulses are not available on this mount')
        if mode == 'motion' and self.backend is None:
            raise RuntimeError('Slew motion is not available on this mount connection')
        low, high = PULSE_LIMITS_MS[mode]
        if direction not in DIRECTIONS or not (low <= int(duration_ms) <= high):
            raise ValueError(f'Direction must be N/S/E/W and a {mode} pulse must be '
                             f'{low}–{high} ms')
        self.busy = True
        ms = int(duration_ms)

        if mode == 'guide':
            def action():
                self._timed_guide(direction, ms)
                return (direction, ms, time.monotonic())
            return self.executor.submit(action)

        def action():
            started = False
            try:
                self._motion(0, direction)  # MOTION_START
                started = True
                time.sleep(ms / 1000.0)
            finally:
                if started:
                    # Always send the corresponding MOTION_STOP, even if interrupted.
                    self._motion(1, direction)
            return (direction, ms, time.monotonic())
        return self.executor.submit(action)

    def stop(self):
        """Abort mount motion. Only used for emergency-stop/cleanup."""
        return self.executor.submit(self._abort)

    def shutdown(self):
        self.executor.shutdown(wait=False, cancel_futures=True)


def calibrate_vectors(samples, minimum_px=3.0):
    """Estimate image displacement in px/ms for mount N and E pulses.

    Samples is {'N': (dx,dy,ms), ...}. Opposing directions must yield a
    consistent response and the 2x2 matrix must not be singular.
    """
    for d in ('N', 'S', 'E', 'W'):
        if d not in samples:
            raise ValueError('Calibration needs all four directions')
    measured = {d: np.array(samples[d][:2], float) for d in samples}
    if any(np.linalg.norm(v) < minimum_px for v in measured.values()):
        raise ValueError('Calibration movement too small; increase pulse length or mount slew speed')
    for a, b in [('N', 'S'), ('E', 'W')]:
        cos = np.dot(measured[a], measured[b]) / (np.linalg.norm(measured[a])*np.linalg.norm(measured[b]))
        if cos > -0.4:
            raise ValueError(f'{a}/{b} movement is not consistently opposite; try again')
    n = (measured['N'] / samples['N'][2] - measured['S'] / samples['S'][2]) / 2
    e = (measured['E'] / samples['E'][2] - measured['W'] / samples['W'][2]) / 2
    matrix = np.column_stack([n, e])
    if not np.all(np.isfinite(matrix)) or np.linalg.cond(matrix) > 15:
        raise ValueError('Calibration axes are nearly parallel; cannot guide reliably')
    return matrix


def corrections(matrix, error_xy, max_pulse_ms=300, fraction=0.65, min_pulse_ms=50,
                allow_minimum_pulse=False):
    """Return at most two axis pulses that move the observed moon toward target.

    ``allow_minimum_pulse`` (v3.28): when the proportional pulse for an axis
    is shorter than the mount's minimum but a minimum pulse would still remove
    no more than 80 % of that axis' FULL error (no overshoot), send the
    minimum pulse.  Otherwise a small ``fraction`` creates a hidden dead zone
    far wider than the configured deadband.
    """
    error = np.asarray(error_xy, float)
    solution = np.linalg.solve(matrix, error * fraction)
    full = np.linalg.solve(matrix, error)
    result = []
    for (direction_plus, direction_minus), ms, ms_full in zip((('N', 'S'), ('E', 'W')),
                                                              solution, full):
        if abs(ms) >= min_pulse_ms:
            duration = abs(ms)
        elif allow_minimum_pulse and min_pulse_ms <= 0.8 * abs(ms_full) and np.sign(ms) == np.sign(ms_full):
            duration = min_pulse_ms
        else:
            continue
        result.append((direction_plus if ms > 0 else direction_minus,
                       int(min(max_pulse_ms, max(min_pulse_ms, round(duration))))))
    return result


def estimate_backlash_ms(responses):
    """Estimate the reversal slack (backlash) of each direction, in ms of pulse.

    ``responses[d]`` lists calibration pulses ``(dx, dy, ms[, run_id])``.

    With run ids (guide-pulse calibration): the last run of each direction
    is used.  Its final pulse gives the engaged rate (px/ms); every earlier
    pulse of the run contributes the part of its length that did not move
    the Moon at that rate.  Slack spread over several pulses (heavy backlash)
    is therefore added up, not capped at one pulse.

    Without run ids (8x motion calibration, v3.27 rule): compare the first
    pulse after a reversal with the following one, capped at one pulse.
    This is a *proxy* for slack: drift, acceleration and seeing also enter.
    """
    result = {}
    for direction in ('N', 'S', 'E', 'W'):
        measurements = responses.get(direction, [])
        if len(measurements) < 2:
            result[direction] = 0.0
            continue
        if all(len(m) >= 4 for m in measurements):
            last_run = measurements[-1][3]
            run = [m for m in measurements if m[3] == last_run]
            engaged = np.asarray(run[-1][:2], float) / max(float(run[-1][2]), 1e-9)
            speed = float(np.linalg.norm(engaged))
            if speed <= 0:
                result[direction] = 0.0
                continue
            unit = engaged / speed
            lost = 0.0
            for m in run[:-1]:
                ms = float(m[2])
                moved_ms = float(np.dot(np.asarray(m[:2], float), unit)) / speed
                lost += max(0.0, min(ms, ms - moved_ms))
            result[direction] = lost
            continue
        # For N/E use the LAST reversal pair after S/W, not the first
        # pair at calibration start or after switching axes.
        reversal_pair = measurements[-2:] if direction in ('N','E') else measurements[:2]
        first = np.asarray(reversal_pair[0][:2], float)
        settled = np.asarray(reversal_pair[1][:2], float)
        ms = float(reversal_pair[0][2])
        full = float(np.linalg.norm(settled))
        if full < 0.1 or ms <= 0:
            result[direction] = 0.0
            continue
        projection = float(np.dot(first, settled)/full)
        result[direction] = max(0.0, min(ms, ms*(1-projection/full)))
    return result


# ---------------------------------------------------------------------------
# v3.28 guiding policy, shared by the GUI and tools/simulate_guiding.py
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GuideProfile:
    """How often and how hard to correct, per pulse mechanism.

    'motion' keeps the v3.27 behaviour for 8x timed slews (50-250 ms, one
    correction per 5 s).  'guide' is for firmware-timed guide pulses at the
    mount guide rate (~0.5x sidereal): small, precise and frequent.
    """
    mode: str
    min_pulse_ms: int
    max_pulse_ms: int
    interval_s: float              # minimum time between corrections
    settle_s: float                # wait after the pulse before measuring
    reversal_extra_cap_ms: int     # max. extra length to take up reversal slack
    reversal_total_cap_ms: int     # max. total length of a reversal pulse
    calibration_ms: int            # default calibration pulse (0 = use the GUI field)
    calibration_max_ms: int        # adaptive calibration never exceeds this
    min_correction_px: float       # skip axis corrections smaller than this
    recommended_deadband_px: int
    no_progress_strikes: int       # consecutive pulses without progress before stopping
    progress_check_min_px: float   # judge progress only for pulses expected to move this much
    strike_margin: float = 0.0     # >0: no strike while error <= margin x deadband
    max_correction_px: float = 0.0 # >0: per-pulse limit is this distance at the calibrated rate
    max_pulse_cap_ms: int = 0      # ... but never longer than this


PROFILES = {
    'motion': GuideProfile('motion', 50, 250, 5.0, 0.8, 40, 140, 0, 500, 0.0, 12, 2, 0.0,
                           strike_margin=1.5),
    'guide': GuideProfile('guide', 20, 1500, 2.0, 0.3, 4000, 6000, 2000, 6000, 0.3, 5, 4, 2.0,
                          strike_margin=2.0, max_correction_px=6.0, max_pulse_cap_ms=6000),
}


def profile_for(mode):
    return PROFILES.get(mode or 'motion', PROFILES['motion'])


def direction_vector(matrix, direction):
    """Image displacement (px per ms) for one direction from the 2x2 matrix."""
    m = np.asarray(matrix, float)
    return {'N': m[:, 0], 'S': -m[:, 0], 'E': m[:, 1], 'W': -m[:, 1]}[direction]


def max_pulse_ms(matrix, profile, error_px=0.0):
    """Per-pulse length limit.  For guide pulses it is a DISTANCE at the
    calibrated rate of the slower axis (about 6 px, or 60 % of a larger
    error), so a slow guide rate, a coarse image scale or a sudden large
    offset still get enough correction authority - at guide-rate speed,
    i.e. without any image jump."""
    if profile.max_correction_px <= 0:
        return profile.max_pulse_ms
    m = np.asarray(matrix, float)
    rate = float(min(np.linalg.norm(m[:, 0]), np.linalg.norm(m[:, 1])))
    if not np.isfinite(rate) or rate <= 0:
        return profile.max_pulse_ms
    distance = max(profile.max_correction_px, 0.6 * float(error_px))
    return int(min(profile.max_pulse_cap_ms,
                   max(5 * profile.min_pulse_ms, distance / rate)))


def choose_correction(matrix, error_xy, profile, fraction, previous_direction=None,
                      backlash_ms=None):
    """Pick ONE axis pulse for this cycle, or None.

    The axis with the largest expected image displacement goes first.  (v3.27
    always took N/S first, so with short minimum pulses a residual N/S error
    could keep starving the E/W axis.)  A reversal on an axis gets extra
    length for slack, bounded per profile.
    Returns (direction, ms, axis).
    """
    limit = max_pulse_ms(matrix, profile, float(np.hypot(*np.asarray(error_xy, float))))
    pulses = corrections(matrix, error_xy, max_pulse_ms=limit,
                         fraction=fraction, min_pulse_ms=profile.min_pulse_ms,
                         allow_minimum_pulse=True)
    best = None
    for direction, ms in pulses:
        length = float(np.linalg.norm(direction_vector(matrix, direction) * ms))
        if length < profile.min_correction_px:
            continue
        if best is None or length > best[2]:
            best = (direction, ms, length)
    if best is None:
        return None
    direction, ms, _ = best
    axis = 'NS' if direction in 'NS' else 'EW'
    previous = (previous_direction or {}).get(axis)
    if previous is not None and previous != direction:
        extra = min(profile.reversal_extra_cap_ms,
                    round(float((backlash_ms or {}).get(direction, 0.0))))
        cap = (profile.reversal_total_cap_ms if profile.max_correction_px <= 0
               else max(profile.reversal_total_cap_ms, limit))
        ms = min(cap, ms + max(0, extra))
    return direction, int(ms), axis


def progress_verdict(profile, error_before, error_after, expected_px, along_px=None,
                     deadband_px=None):
    """'progress', 'none' (counts as a strike) or 'unjudged'.

    Each correction moves ONE axis, so the total centring error is a poor
    judge: drift on the other axis can hide a correct response.  When the
    displacement measured along the commanded direction (``along_px``) is
    known, progress means the Moon moved at least 35 % of the expected
    distance in that direction.  Pulses expected to move less than the
    measurement noise are not judged, and with guide pulses a missed small
    correction while still within ``strike_margin`` x deadband is harmless.
    """
    if expected_px < profile.progress_check_min_px:
        return 'unjudged'
    needed = min(1.5, 0.35 * expected_px)
    if along_px is not None:
        moved = along_px >= needed
    else:
        moved = error_after < error_before - needed
    if moved:
        return 'progress'
    if (deadband_px is not None and profile.strike_margin > 0 and
            error_after <= profile.strike_margin * deadband_px):
        return 'unjudged'
    return 'none'
