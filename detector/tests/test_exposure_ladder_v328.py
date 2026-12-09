# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""v3.28 exposure ladder and science-exposure tracking (simulated, no Qt).

Scene: crescent with heavy glare, a defocused ghost mirrored through the
optical axis (moves opposite to the Moon, as with Hyperstar reflections),
field-dependent scatter, telescope drift and periodic error.
"""
import math
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))
warnings.filterwarnings('ignore')

from synthetic_sequence import MoonScene                       # noqa: E402
from robust_geometry import detect_lunar_geometry              # noqa: E402
from exposure_ladder import ExposureRamp, SciencePositionTracker, register  # noqa: E402

START = dict(exposure_us=1000, gain=0)
TARGET = dict(exposure_us=12000, gain=120)


def brightness(s):
    return s['exposure_us'] / 1000.0 * 10 ** (s['gain'] / 200.0)   # simulated camera


def _scene(**kw):
    base = dict(seed=3, glare_fraction=0.18, mirror_ghost=0.05, field_glare=0.10,
                cx=330, cy=300, width=700, height=640, r=230)
    base.update(kw)
    return MoonScene(**base)


def _ladder(sc, bump_at=None, bump=(0, 0)):
    ref, _ = sc.frame(0, brightness(START))
    geo = detect_lunar_geometry(ref, illuminated_fraction=sc.fraction)
    assert geo['circle_ok']
    ramp = ExposureRamp(ref, geo['circle'][:2], geo['circle'][2], START, TARGET)
    offset = np.zeros(2)
    orig = sc.center
    sc.center = lambda t: orig(t) + offset
    t = 0.0
    frame, truth = ref, None
    while (nxt := ramp.next_settings()) is not None:
        t += 1.2
        if bump_at is not None and len(ramp.steps) == bump_at:
            offset[:] = bump
        frame, truth = sc.frame(t, brightness(nxt))
        if ramp.observe(frame, nxt) == 'failed':
            break
    return ramp, geo['circle'][2], frame, truth, t


def test_ladder_carries_true_centre_into_saturation_and_glare():
    sc = _scene()
    ramp, r, frame, truth, _ = _ladder(sc)
    assert ramp.status == 'done', ramp.reason
    assert np.mean(frame >= 250) > 0.1                   # science frame is heavily clipped
    assert math.dist(ramp.center, truth) < 0.012 * r      # < ~3 px at R = 230
    log = ramp.log()
    assert log[-1]['exposure_us'] == TARGET['exposure_us'] and log[-1]['gain'] == TARGET['gain']
    # brightness ratios were measured (gain law learned from the data)
    assert all(e['brightness_ratio'] is None or 1.0 <= e['brightness_ratio'] < 2.1 for e in log)


def test_ladder_follows_a_mount_bump_between_steps():
    sc = _scene()
    ramp, r, frame, truth, _ = _ladder(sc, bump_at=4, bump=(20, -18))
    assert ramp.status == 'done'
    assert math.dist(ramp.center, truth) < 0.012 * r


def test_science_tracking_follows_drift_and_refuses_bad_states():
    sc = _scene(drift_px_per_s=(0.12, -0.07))
    ramp, r, frame, truth, t = _ladder(sc)
    assert ramp.certified()
    tr = SciencePositionTracker(frame, ramp.center, r, TARGET, (0, 0, sc.w, sc.h),
                                certified=ramp.certified())
    errors, verified = [], 0
    for k in range(1, 61):                                  # 5 minutes, ~40 px drift
        f, tc = sc.frame(t + 5 * k, brightness(TARGET))
        m = tr.measure(f, t + 5 * k)
        if m.verified:
            verified += 1
            errors.append(math.dist(m.center, tc))
    assert verified >= 45
    assert max(errors) < 0.015 * r
    # cloud: brightness drops -> refuse rather than guess
    f, _ = sc.frame(t + 400, 0.35 * brightness(TARGET))
    assert not tr.measure(f, t + 400).verified
    # Moon gone
    blank = np.clip(np.random.default_rng(0).normal(10, 2, f.shape), 0, 255).astype(np.uint8)
    assert not tr.measure(blank, t + 405).verified


def test_wrong_template_centre_is_caught_by_the_limb_referee():
    sc = _scene()
    ramp, r, frame, truth, t = _ladder(sc)
    bad = SciencePositionTracker(frame, (ramp.center[0] + 14, ramp.center[1] - 6), r, TARGET,
                                 (0, 0, sc.w, sc.h))
    results = [bad.measure(sc.frame(t + 5 * k, brightness(TARGET))[0], t + 5 * k) for k in range(1, 9)]
    # never verified: neither certified by an agreeing limb fit nor allowed
    # to verify on self-consistency alone
    assert not any(m.verified for m in results)
    assert all(m.independent is not True for m in results)


def test_registration_handles_exposure_ratio_and_static_ghost():
    sc = _scene(drift_px_per_s=(0, 0), periodic_px=0, jitter_px=0)
    a, ca = sc.frame(0, 3.0)
    offset = np.array([6.3, -4.1])
    orig = sc.center
    sc.center = lambda t: orig(t) + offset
    b, cb = sc.frame(0, 5.4)
    reg = register(a, ca, b, sc.r, ratio_hint=1.8)
    assert reg.ok
    assert math.dist(reg.shift, offset) < 0.6
    assert 1.6 < reg.ratio < 2.0
