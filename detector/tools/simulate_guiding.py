# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Closed-loop guiding simulation: 8x slew motion vs. INDI guide pulses.

Runs the REAL v3.28 code paths end to end on a simulated clock:
MoonDetectionThread (geometry lock, trusted-centre guard, re-acquisition)
+ the MainWindow methods that handle detector results, calibrate the mount,
verify each correction and decide the next one (bound to a light stand-in
object; no Qt needed).  Only the camera and the mount are simulated.

Mount model (assumptions, stated so they can be argued with):
  * Image scale such that the guide rate (0.5x sidereal) moves the Moon
    ~4 px/s and 8x moves it ~65 px/s (about 1.85 arcsec/px).
  * 8x slew motion: start and stop each go through several D-Bus calls and
    a host sleep: start latency and stop latency 15-80 ms each (independent),
    plus ~25 ms lost to acceleration/deceleration.  Each of these moves is
    applied gradually over its real duration.
  * Guide pulses: timed by the mount, 2 % length scatter, 30 ms latency.
  * Declination backlash: 1.5 px of travel lost on every N/S reversal (the
    same angle for both methods).  At 8x, an East move reverses the RA motor
    too, so it loses 1.5 px of RA backlash; guide-rate East pulses only slow
    the RA motor and do not reverse it.
  * Telescope drift 0.42/-0.25 px/s plus 2 px periodic error (as in the
    lost-Moon simulation), seeing jitter from the scene model.

    python tools/simulate_guiding.py [--seconds 600] [--step 0.25]
"""
import argparse
import concurrent.futures
import math
import pathlib
import sys
import threading
import time as real_time
import types
import warnings

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
warnings.filterwarnings('ignore')
import fake_camera_harness  # noqa: E402
fake_camera_harness.install_permissive_qt()
sys.modules.setdefault('zwoasi', fake_camera_harness.fake_asi_module())
from synthetic_sequence import MoonScene            # noqa: E402
from robust_geometry import detect_lunar_geometry   # noqa: E402
import ekos_tracking                                 # noqa: E402
import lunar_viewer                                  # noqa: E402


# --------------------------------------------------------------- clock
class SimClock(types.ModuleType):
    """Replaces lunar_viewer.time: monotonic() is simulated, the rest real."""
    def __init__(self, start=1000.0):
        super().__init__('simclock')
        self.t = float(start)

    def monotonic(self):
        return self.t

    def __getattr__(self, name):
        return getattr(real_time, name)


# --------------------------------------------------------------- widgets
class W:
    """Minimal widget: value / checked / text / data, with a toggle hook."""
    def __init__(self, value=0, checked=False, data=None, text=''):
        self._value, self._checked, self._data, self._text = value, checked, data, text
        self.enabled = True
        self.on_toggle = None
        self.edit_preview_active = False
        self.circle_preview_active = False
        self.target_position = None
        self.moon_detection = None
        self.restarts = 0

    def value(self): return self._value
    def setValue(self, v): self._value = v
    def isChecked(self): return self._checked
    def setChecked(self, v):
        changed = bool(v) != self._checked
        self._checked = bool(v)
        if changed and self.on_toggle:
            self.on_toggle(bool(v))
    def setEnabled(self, v): self.enabled = bool(v)
    def setText(self, t): self._text = str(t)
    def text(self): return self._text
    def currentData(self): return self._data
    def blockSignals(self, *_): return False
    def update(self): pass
    def configure(self, restart=False, **_):
        if restart:
            self.restarts += 1


# --------------------------------------------------------------- mount
class SimMount(ekos_tracking.EkosPulseBridge):
    def __init__(self, sim, mode, rng):
        super().__init__()
        self.sim, self.rng = sim, rng
        self.connected = True
        self.backend = 'mount'
        self.guide_available = True
        self.mode = mode
        self.pending = []          # (t_done, future, result)
        self.last_ns = None
        self.ra_reversed = False
        self.commands = []

    def pulse(self, direction, duration_ms, mode=None):
        mode = mode or self.mode
        low, high = ekos_tracking.PULSE_LIMITS_MS[mode]
        assert low <= duration_ms <= high, (mode, duration_ms)
        sim, rng = self.sim, self.rng
        now = sim.clock.t
        rate = sim.guide_rate_px_ms if mode == 'guide' else sim.slew_rate_px_ms
        if mode == 'guide':
            start = now + 0.03
            effective = duration_ms * (1 + rng.normal(0, 0.02))
            end = start + effective / 1000.0
            done = end + 0.02
        else:
            l1, l2 = rng.uniform(15, 80, 2)
            start = now + l1 / 1000.0
            end = now + (duration_ms + l2) / 1000.0
            effective = max(0.0, (end - start) * 1000.0 - 25.0)
            done = end + 0.02
        vec = ekos_tracking.direction_vector(sim.true_matrix, direction) / \
            np.linalg.norm(sim.true_matrix[:, 0 if direction in 'NS' else 1])
        length = rate * effective
        if direction in 'NS':
            if self.last_ns is not None and self.last_ns != direction:
                length = max(0.0, length - sim.backlash_px)
            self.last_ns = direction
        elif direction == 'E' and mode == 'motion':
            length = max(0.0, length - sim.backlash_px)
        sim.add_motion(start, end, vec * length)
        future = concurrent.futures.Future()
        self.pending.append((done, future, (direction, int(duration_ms), done)))
        self.commands.append((now, mode, direction, int(duration_ms)))
        self.busy = True
        return future

    def tick(self):
        for item in list(self.pending):
            if self.sim.clock.t >= item[0]:
                item[1].set_result(item[2])
                self.pending.remove(item)

    def stop(self):
        f = concurrent.futures.Future(); f.set_result('stopped'); return f


# --------------------------------------------------------------- simulation
class Sim:
    def __init__(self, mode, seconds=600.0, step=0.25, seed=3, guide_px_s=4.0,
                 slew_px_s=65.0, drift=(0.42, -0.25), backlash_px=1.5, verbose=False,
                 deadband=None, bump_at=None, bump=(30.0, -28.0), scene_kw=None,
                 operator_reenables=False):
        self.mode, self.seconds, self.step, self.verbose = mode, seconds, step, verbose
        self.deadband, self.bump_at, self.bump = deadband, bump_at, bump
        self.bump_recovered_s = None
        self.operator_reenables = operator_reenables
        self.rng = np.random.default_rng(seed)
        self.clock = SimClock()
        lunar_viewer.time = self.clock
        ang = math.radians(12)
        unit = np.array([[math.sin(ang), math.cos(ang)], [-math.cos(ang), math.sin(ang)]])
        self.true_matrix = unit * (guide_px_s / 1000.0)     # columns N, E
        self.guide_rate_px_ms = guide_px_s / 1000.0
        self.slew_rate_px_ms = slew_px_s / 1000.0
        self.backlash_px = backlash_px
        self.motions = []
        kw = dict(seed=seed, width=700, height=640, r=230, cx=330, cy=320,
                  fraction=0.42, bright_angle_deg=110, earthshine=0.0,
                  peak_adu=330, glare_fraction=0.06, drift_px_per_s=drift,
                  periodic_px=2.0)
        kw.update(scene_kw or {})
        self.scene = MoonScene(**kw)
        base = self.scene.center
        self.scene.center = lambda t: base(t) + self.offset(t)

    def add_motion(self, start, end, vec):
        self.motions.append((start - self.t0, max(end - self.t0, start - self.t0 + 1e-3),
                             np.asarray(vec, float)))

    def offset(self, t):
        total = np.zeros(2)
        for a, b, v in self.motions:
            total += v * min(1.0, max(0.0, (t - a) / (b - a)))
        return total

    # The stand-in window: real MainWindow methods, minimal state.
    def build_window(self, det, geo):
        MW = lunar_viewer.MainWindow
        w = types.SimpleNamespace()
        for name in ('on_moon_detected', 'poll_ekos', 'start_calibration', 'advance_calibration',
                     'update_tracking', '_verify_tracking_response', '_direction_calibration_vector',
                     '_stop_unsafe_tracking', 'on_auto_track', 'start_pulse', 'tracking_failed',
                     'active_pulse_mode', 'guide_profile', 'lock_current_position',
                     '_pause_for_reconfirmation', '_position_reliable'):
            setattr(w, name, types.MethodType(getattr(MW, name), w))
        w.detector = det
        w.ekos = SimMount(self, self.mode, self.rng)
        w.ekos_future = None
        w.ekos_kind = None
        w.mount_speed_ready = True
        w.roi = (0, 0, self.scene.w, self.scene.h)
        w.detected_roi = w.roi
        w.auto_geom = None
        w.auto_geom_ready = False
        w.latest_image = None
        w._last_geometry_audit = None
        w.geometry_tracking_log = []
        for name in ('mount_slew_slider', 'connect_ekos_button', 'ekos_status', 'calibrate_button',
                     'lock_button', 'track_status', 'detect_status', 'canvas', 'flash_worker'):
            setattr(w, name, W())
        w.radius_spin = W(value=int(round(geo['circle'][2])))
        w.motion_buttons = {d: W() for d in 'NSEW'}
        w.geometry_lock = W(checked=True)
        w.detect_checkbox = W(checked=True)
        w.auto_track = W()
        w.auto_track.on_toggle = w.on_auto_track
        prof = ekos_tracking.profile_for(self.mode)
        w.correction_mode = W(data=self.mode)
        w.deadband_spinner = W(value=self.deadband or prof.recommended_deadband_px)
        w.guide_aggressiveness = W(value=50)
        w.pulse_duration = W(value=150)
        w.guide_cal_pulse = W(value=2000)
        w.calibration_step = None
        w.calibration_preflight_until = None
        w.calibration_samples = {}
        w.calibration_matrix = None
        w.calibration_mode = None
        w.calibration_guide_ms = 2000
        w.calibration_responses = {}
        w.calibration_sequence = ['N', 'N', 'S', 'S', 'N', 'N', 'E', 'E', 'W', 'W', 'E', 'E']
        w.calibration_baseline = None
        w.calibration_direction = None
        w.calibration_started = w.calibration_step_started = 0.0
        w.calibration_recovering = False
        w.calibration_pulse_ms = 0
        w.last_correction = 0.0
        w.settle_until = 0.0
        w.tracking_pulse_queue = []
        w.tracking_post_pulse = None
        w.tracking_verified = None
        w.tracking_measurements = []
        w.tracking_failure_reason = ''
        w.tracking_error_count = 0
        w.tracking_pulses_without_progress = 0
        w.tracking_target = None
        w.previous_track_direction = {'NS': None, 'EW': None}
        w.backlash_ms = {d: 0.0 for d in 'NSEW'}
        w.tracking_reconfirm = None
        w.tracking_jump_times = []
        w.tracking_recoveries = 0
        w.tracking_history = []
        w.JUMP_PAUSE_LIMIT = MW.JUMP_PAUSE_LIMIT
        w.JUMP_PAUSE_WINDOW_S = MW.JUMP_PAUSE_WINDOW_S
        w.latest_moon = None
        return w

    def run(self):
        f0, _ = self.scene.frame(0, 1.0)
        geo = detect_lunar_geometry(f0, illuminated_fraction=self.scene.fraction, margin_frac=0.03)
        det = lunar_viewer.MoonDetectionThread()
        roi = (0, 0, self.scene.w, self.scene.h)
        assert det.lock_geometry(dict(geo, stale=False, provisional=False), roi)
        self.t0 = self.clock.t
        w = self.build_window(det, geo)
        results = []
        det.result_ready.connect(lambda a, rr, tt: results.append((a, rr, tt)))
        th = threading.Thread(target=det.run, daemon=True); th.start()
        phase = 'calibrate'
        guide_start = None
        samples = []        # (t, truth offset from target, stale)
        prev_truth = None
        max_speed = 0.0
        stops = []
        calib_msg = ''
        restarts_at_start = 0
        bump_time = None
        self.verifications = []
        verify = w._verify_tracking_response

        def logged_verify(now):
            pending = w.tracking_post_pulse
            ok = verify(now)
            if pending is not None and w.tracking_post_pulse is None and w.tracking_target:
                after = w.tracking_measurements[-1] if w.tracking_measurements else None
                self.verifications.append(dict(
                    t=round(now - self.t0, 2), dir=pending.get('direction'),
                    expected=round(math.hypot(*pending['expected']), 2),
                    before=round(pending['error_before'], 2),
                    after=None if after is None else round(math.hypot(
                        w.tracking_target[0] - after[0], w.tracking_target[1] - after[1]), 2),
                    strikes=w.tracking_pulses_without_progress, ok=ok))
            return ok
        w._verify_tracking_response = logged_verify
        t = 0.0
        try:
            while t < self.seconds:
                t += self.step
                self.clock.t = self.t0 + t
                if (self.bump_at is not None and guide_start is not None and
                        t - self.step < guide_start + self.bump_at <= t):
                    self.motions.append((t, t + 0.05, np.asarray(self.bump, float)))
                    bump_time = t
                w.ekos.tick()
                f, truth = self.scene.frame(t, 1.0)
                truth = np.asarray(truth, float)
                if prev_truth is not None:
                    max_speed = max(max_speed, np.linalg.norm(truth - prev_truth) / self.step)
                prev_truth = truth
                n = len(results)
                det.submit(f, roi, self.clock.t)
                deadline = real_time.time() + 10
                while len(results) == n and real_time.time() < deadline:
                    real_time.sleep(0.001)
                a, rr, tt = results[-1]
                w.on_moon_detected(a, rr, tt)
                w.poll_ekos()
                status = w.track_status.text()
                if phase == 'calibrate':
                    if t > 1.0 and w.calibration_step is None and w.calibration_matrix is None \
                            and w.ekos_future is None and not calib_msg:
                        w.start_calibration()
                        if w.calibration_step is None and w.calibration_preflight_until is None:
                            calib_msg = 'calibration did not start: ' + status
                            break
                    if w.calibration_matrix is not None and w.calibration_step is None:
                        calib_msg = status
                        # Operator workflow: "Lock current Moon position", then
                        # enable drift correction.
                        w.lock_current_position()
                        w.auto_track.setChecked(True)
                        restarts_at_start = w.flash_worker.restarts
                        phase = 'guide'
                        guide_start = t
                    elif 'Calibration stopped' in status or 'failed' in status.lower():
                        calib_msg = status
                        break
                else:
                    if ('STOPPED' in status or 'halted' in status) and \
                            (not stops or stops[-1][1] != status[:100]):
                        stops.append((round(t, 1), status[:100]))
                        if self.operator_reenables:
                            w.track_status.setText('')
                            w.auto_track.setChecked(True)
                    err = float(np.linalg.norm(truth - np.asarray(w.tracking_target)))
                    if bump_time is not None:
                        if err > w.deadband_spinner.value() + 5.0:
                            self.bump_recovered_s = None
                        elif self.bump_recovered_s is None:
                            self.bump_recovered_s = t - bump_time
                        continue        # keep steady-state statistics separate
                    samples.append((t, err, bool(a.get('stale'))))
                if self.verbose and int(t / self.step) % 40 == 0:
                    print(f'  t={t:6.1f} {phase} {status[:110]}')
        finally:
            det.requestInterruption(); det.wakeup.set(); th.join(5)
            lunar_viewer.time = real_time
        e = np.array([s[1] for s in samples]) if samples else np.array([np.nan])
        stale = np.mean([s[2] for s in samples]) if samples else float('nan')
        self.commands_log = list(w.ekos.commands)
        cmds = [c for c in w.ekos.commands if guide_start is not None and c[0] - self.t0 >= guide_start]
        return dict(mode=self.mode, calibration=calib_msg, guided_s=(t - guide_start) if guide_start else 0,
                    median=float(np.median(e)), p95=float(np.percentile(e, 95)), max=float(e.max()),
                    stale=float(stale), pulses=len(cmds),
                    mean_ms=float(np.mean([c[3] for c in cmds])) if cmds else 0.0,
                    max_speed=max_speed, flash_restarts=w.flash_worker.restarts - restarts_at_start,
                    stops=stops, reacq=det.reacquisitions, recoveries=w.tracking_recoveries,
                    guiding_on_at_end=bool(w.auto_track.isChecked()),
                    bump_recovered_s=self.bump_recovered_s if self.bump_at is not None else None,
                    bump_px=float(np.hypot(*self.bump)) if self.bump_at is not None else 0.0)


def report(r):
    print(f"{r['mode']:6s}: guided {r['guided_s']:.0f} s | Moon offset from target median "
          f"{r['median']:.1f} px, 95% {r['p95']:.1f} px, max {r['max']:.1f} px | "
          f"{r['pulses']} pulses (mean {r['mean_ms']:.0f} ms) | centre held on "
          f"{100*r['stale']:.0f}% of frames | fastest image motion {r['max_speed']:.0f} px/s | "
          f"flash baseline restarts {r['flash_restarts']} | tracking stops {len(r['stops'])} | "
          f"re-acquisitions {r['reacq']} | automatic resumptions {r.get('recoveries', 0)} | "
          f"guiding on at end: {r.get('guiding_on_at_end')}")
    print('        calibration: ' + r['calibration'][:160])
    if r.get('bump_recovered_s') is not None:
        print(f"        after a sudden {r.get('bump_px', 0):.0f} px jump: back within deadband + 5 px after "
              f"{r['bump_recovered_s']:.1f} s")
    for s in r['stops'][:5]:
        print('        stop', s)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seconds', type=float, default=600)
    ap.add_argument('--step', type=float, default=0.25)
    ap.add_argument('--seed', type=int, default=3)
    ap.add_argument('--guide-px-s', type=float, default=4.0)
    ap.add_argument('--deadband', type=float, default=None)
    ap.add_argument('--bump-at', type=float, default=None,
                    help='seconds after guiding starts: sudden 41 px jump (gust / snag)')
    ap.add_argument('--bump', type=float, nargs=2, default=(30.0, -28.0))
    ap.add_argument('--modes', default='motion,guide')
    ap.add_argument('--verbose', action='store_true')
    a = ap.parse_args()
    for mode in a.modes.split(','):
        report(Sim(mode, a.seconds, a.step, a.seed, guide_px_s=a.guide_px_s,
                   verbose=a.verbose, deadband=a.deadband, bump_at=a.bump_at,
                   bump=tuple(a.bump)).run())
