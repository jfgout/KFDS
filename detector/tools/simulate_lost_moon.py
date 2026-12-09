# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Drift without/with re-acquisition through the real MoonDetectionThread.

    python tools/simulate_lost_moon.py [--seconds 240] [--no-reacquire]
"""
import argparse, math, pathlib, sys, threading, time, warnings
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
warnings.filterwarnings('ignore')
import fake_camera_harness
fake_camera_harness.install_permissive_qt()
sys.modules.setdefault('zwoasi', fake_camera_harness.fake_asi_module())
from synthetic_sequence import MoonScene
from robust_geometry import detect_lunar_geometry
import lunar_viewer


def run(seconds=240.0, reacquire=True, drift=(0.45, -0.2), gap=(100.0, 130.0), seed=3,
        deadband=None, verbose=False, scene_kw=None):
    kw = dict(seed=seed, width=700, height=640, r=230, cx=330, cy=320, fraction=0.42,
              bright_angle_deg=110, earthshine=0.0, peak_adu=330, glare_fraction=0.06,
              drift_px_per_s=drift, periodic_px=2.0)
    kw.update(scene_kw or {})
    sc = MoonScene(**kw)
    roi = (0, 0, sc.w, sc.h)
    f0, _ = sc.frame(0, 1.0)
    geo = detect_lunar_geometry(f0, illuminated_fraction=sc.fraction, margin_frac=0.03)
    det = lunar_viewer.MoonDetectionThread()
    assert det.lock_geometry(dict(geo, stale=False, provisional=False), roi)
    det.set_guiding_deadband(deadband)
    if not reacquire:
        det.reacquire_after_s = 1e9
    results = []
    det.result_ready.connect(lambda a, rr, t: results.append((a, t)))
    th = threading.Thread(target=det.run, daemon=True); th.start()
    t0 = time.monotonic() + 0.01
    truth = {}
    t = 0.0
    try:
        while t < seconds:
            t += 0.7
            f, tc = sc.frame(t, 1.0)
            if gap and gap[0] <= t < gap[1]:
                f = np.full_like(f, 9)               # clouds
            ts = t0 + t
            truth[round(ts, 3)] = tc
            n = len(results)
            det.submit(f, roi, ts)
            deadline = time.time() + 10
            while len(results) == n and time.time() < deadline:
                time.sleep(0.002)
    finally:
        det.requestInterruption(); det.wakeup.set(); th.join(5)
    fresh = [(a, tt) for a, tt in results if not a.get('stale')]
    errs = [math.dist(a['circle'][:2], truth[round(tt, 3)]) for a, tt in fresh]
    late = [(a, tt) for a, tt in results if tt - t0 > seconds - 40]
    late_fresh = sum(not a.get('stale') for a, _ in late)
    last = results[-1][0]
    print(f"reacquire={'on ' if reacquire else 'off'} drift {math.dist(sc.center(seconds), sc.center(0)):.0f}px: "
          f"fresh {len(fresh)}/{len(results)}, re-acquisitions {det.reacquisitions}, "
          f"fresh error median {np.median(errs) if errs else float('nan'):.2f} max {max(errs) if errs else float('nan'):.2f}px, "
          f"last 40 s fresh {late_fresh}/{len(late)}, final overlay error "
          f"{math.dist(last['circle'][:2], truth[round(results[-1][1], 3)]):.1f}px; last status: "
          f"{str(last.get('center_guard_status', last.get('method')))[:90]}")
    if verbose:
        for a, tt in results[::10]:
            print(f"  t={tt-t0:6.1f} stale={a.get('stale')} {a.get('method')} err={math.dist(a['circle'][:2], truth[round(tt,3)]):.1f} {str(a.get('center_guard_status',''))[:80]}")
    return det, results


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seconds', type=float, default=240)
    ap.add_argument('--verbose', action='store_true')
    a = ap.parse_args()
    run(a.seconds, reacquire=False, verbose=a.verbose)
    run(a.seconds, reacquire=True, verbose=a.verbose)


def run_guided(seconds=600.0, fraction=0.5, max_ms=250, allow_min=True, reacquire=True,
               drift=(0.42, -0.25), deadband=12.0, seed=3, label='', bump_at=None,
               bump=(45.0, 30.0)):
    """Closed loop: real detector + real corrections(); simplified GUI rules
    (one pulse, >=5 s apart, verify improvement before rebasing)."""
    from ekos_tracking import corrections
    kw = dict(seed=seed, width=700, height=640, r=230, cx=330, cy=320, fraction=0.42,
              bright_angle_deg=110, earthshine=0.0, peak_adu=330, glare_fraction=0.06,
              drift_px_per_s=drift, periodic_px=2.0)
    sc = MoonScene(**kw)
    offset = np.zeros(2)
    base_center = sc.center
    sc.center = lambda t: base_center(t) + offset
    rng = np.random.default_rng(seed)
    M = np.array([[0.004, 0.065], [-0.065, 0.004]])   # px per ms: columns N, E
    roi = (0, 0, sc.w, sc.h)
    f0, _ = sc.frame(0, 1.0)
    geo = detect_lunar_geometry(f0, illuminated_fraction=sc.fraction, margin_frac=0.03)
    det = lunar_viewer.MoonDetectionThread()
    assert det.lock_geometry(dict(geo, stale=False, provisional=False), roi)
    det.set_guiding_deadband(deadband)
    if not reacquire:
        det.reacquire_after_s = 1e9
    target = np.array(geo['circle'][:2])
    results = []
    det.result_ready.connect(lambda a, rr, tt: results.append((a, tt)))
    th = threading.Thread(target=det.run, daemon=True); th.start()
    t0 = time.monotonic() + 0.01
    t = 0.0
    last_pulse = -1e9
    pending = None
    pulses = 0
    lost_since = None
    offsets_err = []
    try:
        while t < seconds:
            t += 0.7
            if bump_at is not None and t - 0.7 < bump_at <= t:
                offset[:] += bump                     # wind gust / snag
            f, tc = sc.frame(t, 1.0)
            n = len(results)
            det.submit(f, roi, t0 + t)
            deadline = time.time() + 10
            while len(results) == n and time.time() < deadline:
                time.sleep(0.002)
            a = results[-1][0]
            offsets_err.append(math.dist(tc, target))
            if a.get('stale'):
                continue
            meas = np.array(a['circle'][:2])
            if pending is not None:
                if t < pending['settle']:
                    continue
                err_after = np.linalg.norm(target - meas)
                det.confirm_mount_motion()          # verified response -> rebase
                pending = None
            if t - last_pulse < 5.0:
                continue
            error = target - meas
            if np.linalg.norm(error) <= deadband:
                continue
            p = corrections(M, error, max_pulse_ms=max_ms, fraction=fraction,
                            allow_minimum_pulse=allow_min)
            if not p:
                continue
            d, ms = p[0]
            vec = M[:, 0] * ms if d == 'N' else -M[:, 0] * ms if d == 'S' else \
                M[:, 1] * ms if d == 'E' else -M[:, 1] * ms
            det.note_deliberate_mount_pulse()
            offset[:] += vec * rng.uniform(0.8, 1.2)        # imperfect mount response
            pulses += 1
            last_pulse = t
            pending = dict(settle=t + 1.5)
    finally:
        det.requestInterruption(); det.wakeup.set(); th.join(5)
    fresh = sum(not a.get('stale') for a, _ in results)
    late = results[-60:]
    e = np.array(offsets_err)
    print(f"{label:34s} pulses {pulses:3d}, re-acq {det.reacquisitions:2d}: Moon offset from target "
          f"median {np.median(e):5.1f} max {e.max():6.1f}px; fresh {fresh}/{len(results)}, "
          f"last 40 s fresh {sum(not a.get('stale') for a, _ in late)}/{len(late)}")


if __name__ == '__main__' and '--guided' in sys.argv:
    pass
