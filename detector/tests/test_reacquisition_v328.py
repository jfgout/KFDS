# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""v3.28: lost-Moon re-acquisition, time-aware guard step, guide minimum pulse.

Regression for the field failure: drift outran the guide corrections, the
centre guard held "62.6 px from approved center; 32.2 px step", and nothing
ever searched for the Moon again.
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

from trusted_center import TrustedCenterGuard          # noqa: E402
from ekos_tracking import corrections                   # noqa: E402
from lunar_reacquire import MoonReacquirer              # noqa: E402
from synthetic_sequence import MoonScene                # noqa: E402


def test_guard_step_allowance_grows_with_time_since_last_accept():
    g = TrustedCenterGuard((500.0, 500.0))
    g.set_guiding_deadband(12)
    r = 500.0
    for k, t in enumerate((1.0, 1.7)):
        d = g.measure((500.0, 500.0), 'dark', t, r)
    assert d.accepted
    # 6 s without accepted frames while the Moon drifted 1.3 px/s (~8 px)
    # plus the 16 px allowance -> a 20 px step must still be acceptable.
    d1 = g.measure((520.0, 500.0), 'dark', 7.7, r)
    d2 = g.measure((520.5, 500.0), 'dark', 8.4, r)
    assert d2.accepted, d2.reason
    # but the leash from the approved anchor still applies
    g2 = TrustedCenterGuard((500.0, 500.0))
    g2.set_guiding_deadband(12)
    g2.measure((500.0, 500.0), 'dark', 1.0, r)
    g2.measure((500.0, 500.0), 'dark', 1.7, r)
    assert not g2.measure((560.0, 500.0), 'dark', 60.0, r).accepted


def test_minimum_pulse_closes_hidden_dead_zone():
    M = np.array([[0.0, 0.065], [-0.065, 0.0]])      # px per ms (N, E columns)
    error = (0.0, -20.0)                                 # 20 px: needs ~308 ms in full
    assert corrections(M, error, max_pulse_ms=110, fraction=0.12) == []   # v3.27 dead zone
    pulses = corrections(M, error, max_pulse_ms=250, fraction=0.12, allow_minimum_pulse=True)
    assert pulses == [('N', 50)]
    # a minimum pulse is never used when it would overshoot (< 1.25x full error)
    assert corrections(M, (0.0, -3.5), fraction=0.12, allow_minimum_pulse=True) == []
    # normal proportional behaviour above the minimum
    assert corrections(M, (0.0, -20.0), max_pulse_ms=250, fraction=0.5) == [('N', 154)]


def _scene(**kw):
    base = dict(seed=3, width=700, height=640, r=230, cx=330, cy=320, fraction=0.42,
                bright_angle_deg=110, earthshine=0.0, peak_adu=330, glare_fraction=0.06,
                drift_px_per_s=(0, 0), periodic_px=0, jitter_px=0.2)
    base.update(kw)
    return MoonScene(**base)


def test_reacquirer_finds_moon_after_a_large_jump_with_two_methods():
    sc = _scene()
    ref, c_ref = sc.frame(0, 1.0)
    offset = np.array([48.0, -35.0])
    orig = sc.center
    sc.center = lambda t: orig(t) + offset
    rq = MoonReacquirer()
    found = None
    for k in range(4):
        f, truth = sc.frame(1 + k * 0.7, 1.0)
        found, note = rq.attempt(f, 230.0, 1 + k * 0.7, dict(frame=ref, center=c_ref))
        if found is not None:
            break
    assert found is not None, note
    assert 'limb fit + registration' in note
    assert k == 1                                   # two agreeing attempts suffice
    assert math.dist(found, truth) < 3.0


def test_reacquirer_refuses_without_a_moon_and_resets_on_conflict():
    sc = _scene()
    ref, c_ref = sc.frame(0, 1.0)
    rq = MoonReacquirer()
    blank = np.full_like(ref, 9)
    for k in range(4):
        found, note = rq.attempt(blank, 230.0, k, dict(frame=ref, center=c_ref))
        assert found is None
    assert 'not found' in note
    # wrong reference centre (25 px off): methods disagree -> nothing adopted
    rq = MoonReacquirer()
    f, _ = sc.frame(1, 1.0)
    for k in range(3):
        found, note = rq.attempt(f, 230.0, k, dict(frame=ref, center=(c_ref[0] + 25, c_ref[1])))
        assert found is None
    assert 'disagree' in note


def test_detector_keeps_the_moon_through_drift_and_clouds():
    import simulate_lost_moon as sim
    det, results = sim.run(120.0, reacquire=True, drift=(0.5, -0.2), gap=(50.0, 70.0))
    assert det.reacquisitions >= 1
    t_last = results[-1][1]
    late = [a for a, t in results if t_last - t < 20]
    assert sum(not a.get('stale') for a in late) >= 0.6 * len(late)
    det2, results2 = sim.run(120.0, reacquire=False, drift=(0.5, -0.2), gap=(50.0, 70.0))
    t_last = results2[-1][1]
    late2 = [a for a, t in results2 if t_last - t < 20]
    assert sum(not a.get('stale') for a in late2) == 0      # v3.27 behaviour: lost for good
