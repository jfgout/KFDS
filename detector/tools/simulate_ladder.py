# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""End-to-end simulation: reference fit -> exposure ladder -> science tracking.

    python tools/simulate_ladder.py [--minutes 30] [--scene all]

Simulated camera: brightness = exposure_ms * 10**(gain/200) (0.1 dB units);
each ladder step takes ~1.2 s of telescope drift.
"""
import argparse, math, pathlib, sys, warnings
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
warnings.filterwarnings('ignore')
from synthetic_sequence import MoonScene
from robust_geometry import detect_lunar_geometry
from exposure_ladder import ExposureRamp, SciencePositionTracker

SCENES = {
    'glare': dict(glare_fraction=0.12),
    'hyperstar': dict(glare_fraction=0.18, mirror_ghost=0.05, field_glare=0.10, cx=330, cy=300),
    'no_earthshine': dict(glare_fraction=0.15, earthshine=0.0, mirror_ghost=0.03),
    'gibbous': dict(fraction=0.78, glare_fraction=0.15, mirror_ghost=0.04, field_glare=0.06,
                    bright_angle_deg=200, earthshine=0.002),
    # v3.28: part of the Moon outside the field (~10 % of the disk area)
    'partial_edge': dict(glare_fraction=0.12, cx=900 - 0.70 * 300, bright_angle_deg=10,
                         drift_px_per_s=(0.0, 0.03)),
    'partial_tall': dict(glare_fraction=0.12, height=480, cy=240, mirror_ghost=0.03,
                         drift_px_per_s=(0.05, 0.0)),
}


def brightness(settings):
    return settings['exposure_us'] / 1000.0 * 10 ** (settings['gain'] / 200.0)


def run(name, minutes=30.0, verbose=False, start=dict(exposure_us=1000, gain=0),
        target=dict(exposure_us=12000, gain=120)):
    kw = dict(SCENES[name])
    sc = MoonScene(seed=3, **kw)
    t = 0.0
    ref, truth_c = sc.frame(t, brightness(start))
    geo = detect_lunar_geometry(ref, illuminated_fraction=sc.fraction)
    c0 = geo['circle']
    ref_err = math.dist(c0[:2], truth_c)
    ramp = ExposureRamp(ref, c0[:2], c0[2], start, target)
    while True:
        nxt = ramp.next_settings()
        if nxt is None:
            break
        t += 1.2
        f, tc = sc.frame(t, brightness(nxt))
        st = ramp.observe(f, nxt)
        if verbose:
            s = ramp.steps[-1] if ramp.steps else None
            print(f'  {name} step {nxt} -> {st} err {math.dist(ramp.center, tc):.2f}px'
                  + (f' ratio {s.ratio:.2f} ncc {s.ncc:.2f} sat {s.saturated_fraction:.2f} limb_agrees {s.limb_agrees} rim+{s.rim_offset_px}' if s else ''))
        if st == 'failed':
            print(f'{name}: ramp FAILED: {ramp.reason}')
            return None
    ladder_err = math.dist(ramp.center, tc)
    tracker = SciencePositionTracker(f, ramp.center, c0[2], target, (0, 0, sc.w, sc.h),
                                     certified=ramp.certified())
    errs, verified_errs, n, n_ver, indep = [], [], 0, 0, dict(agree=0, disagree=0, none=0)
    t_end = t + minutes * 60
    while t < t_end:
        t += 5.0
        f, tc = sc.frame(t, brightness(target))
        m = tracker.measure(f, t)
        n += 1
        if m is None:
            continue
        indep['agree' if m.independent else 'disagree' if m.independent is False else 'none'] += 1
        e = math.dist(m.center, tc)
        errs.append(e)
        if m.verified:
            n_ver += 1
            verified_errs.append(e)
    ve = np.array(verified_errs) if verified_errs else np.array([np.nan])
    drift = math.dist(sc.center(t), sc.center(0))
    print(f'{name:14s} ref err {ref_err:.2f}px | ladder {len(ramp.steps)} steps, err {ladder_err:.2f}px | '
          f'tracking {minutes:.0f} min, drift {drift:.0f}px: verified {n_ver}/{n}, '
          f'err median {np.median(ve):.2f} p95 {np.percentile(ve,95):.2f} max {ve.max():.2f}px, '
          f'limb referee {indep}, template refreshes {tracker.refreshes}')
    return ramp, tracker


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--minutes', type=float, default=30)
    ap.add_argument('--scene', default='all')
    ap.add_argument('--verbose', action='store_true')
    a = ap.parse_args()
    for nm in (SCENES if a.scene == 'all' else a.scene.split(',')):
        run(nm, a.minutes, a.verbose)
