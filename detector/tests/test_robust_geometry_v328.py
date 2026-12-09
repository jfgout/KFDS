# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""v3.28 robust limb circle + photometric terminator (no GUI/camera needed)."""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

from synthetic_moon import render, scenario_grid          # noqa: E402
from robust_geometry import detect_lunar_geometry, fit_limb_circle  # noqa: E402
from moon_detection import detect_moon, validate_search_boundary  # noqa: E402


def _offsets(res, truth):
    """Signed darkward clearance of the boundary from the TRUE terminator (fraction of R)."""
    cx, cy, r = truth.circle
    n = np.array([math.cos(truth.bright_angle), math.sin(truth.bright_angle)])
    P = np.asarray(res['terminator'], float)
    pu = ((P[:, 0] - cx) * n[0] + (P[:, 1] - cy) * n[1]) / r
    pv = (-(P[:, 0] - cx) * n[1] + (P[:, 1] - cy) * n[0]) / r
    order = np.argsort(pv)
    out = []
    for vv in (-0.8, -0.4, 0.0, 0.4, 0.8):
        if pv.min() <= vv <= pv.max():
            out.append(truth.k * math.sqrt(1 - vv * vv) - float(np.interp(vv, pv[order], pu[order])))
    return out


def test_circle_and_boundary_across_exposures_phases_and_crops():
    scenarios = scenario_grid(seed=3, count=14, size=(700, 700))
    accepted = 0
    for s in scenarios:
        kw = {k: v for k, v in s.items() if not k.startswith('_')}
        frame, truth = render(**kw)
        res = detect_lunar_geometry(frame, illuminated_fraction=truth.fraction, margin_frac=0.03)
        assert res is not None and res['circle'] is not None, s
        cx, cy, r = truth.circle
        err = math.hypot(res['circle'][0] - cx, res['circle'][1] - cy) / r
        assert err < 0.02, (s, res['circle'], truth.circle)
        assert abs(res['circle'][2] - r) / r < 0.03
        if res['boundary_ok']:
            accepted += 1
            assert validate_search_boundary(res['circle'], res['terminator'])
            # never more than ~1.5% R into daylight anywhere along the chord
            assert min(_offsets(res, truth)) > -0.015, (s, _offsets(res, truth))
            assert abs(res['fitted_fraction'] - truth.fraction) < 0.03
    assert accepted >= 10


def test_saturated_limb_center_is_unbiased():
    frame, truth = render(width=800, height=800, cx=410, cy=390, r=300, fraction=0.3,
                          bright_angle_deg=140, peak_adu=2500, earthshine=0.03, seed=9)
    res = detect_lunar_geometry(frame, illuminated_fraction=0.3)
    assert math.hypot(res['circle'][0] - 410, res['circle'][1] - 390) < 0.01 * 300
    assert res['saturated_limb_fraction'] > 0.3


def test_fails_closed_without_a_moon():
    rng = np.random.default_rng(2)
    blank = np.clip(rng.normal(10, 2, (600, 600)), 0, 255).astype(np.uint8)
    assert detect_moon(blank, 0.03) is None
    yy, xx = np.mgrid[:600, :600]
    gradient = np.clip(20 + 0.2 * xx + rng.normal(0, 2, (600, 600)), 0, 255).astype(np.uint8)
    assert detect_moon(gradient, 0.03) is None
    assert detect_moon(np.full((600, 600), 255, np.uint8), 0.03) is None


def test_phase_disagreement_blocks_automatic_boundary():
    frame, truth = render(width=700, height=700, r=260, fraction=0.62, bright_angle_deg=300, seed=4)
    good = detect_lunar_geometry(frame, illuminated_fraction=0.62)
    bad = detect_lunar_geometry(frame, illuminated_fraction=0.30)
    assert good['boundary_ok']
    assert not bad['boundary_ok']
    assert any('phase prior' in r for r in bad['boundary_reasons'])
    # the routine API then returns the circle only
    routine = detect_moon(frame, 0.03, illuminated_fraction=0.30)
    assert routine is not None and routine['terminator'] == []


def test_partially_visible_moon_and_near_full_moon():
    frame, truth = render(width=800, height=800, cx=-220, cy=400, r=330, fraction=0.6,
                          bright_angle_deg=0, seed=3)
    res = detect_lunar_geometry(frame, illuminated_fraction=0.6)
    assert math.hypot(res['circle'][0] + 220, res['circle'][1] - 400) < 0.02 * 330
    full, _ = render(width=800, height=800, r=320, fraction=0.975, seed=3)
    res = detect_lunar_geometry(full, illuminated_fraction=0.975)
    assert res['circle_ok'] and not res['boundary_ok']


def test_horn_clearance_is_never_zero():
    frame, truth = render(width=700, height=700, r=270, fraction=0.45, bright_angle_deg=75,
                          seed=12, peaks=0)
    res = detect_lunar_geometry(frame, illuminated_fraction=0.45, margin_frac=0.03)
    P = np.asarray(res['terminator'])
    cx, cy, r = res['circle']
    # end points lie on the limb ...
    assert np.allclose(np.hypot(P[[0, -1], 0] - cx, P[[0, -1], 1] - cy), r, atol=0.5)
    # ... but darkward of the fitted cusps (a pure sqrt taper would give 0)
    th = math.radians(res['bright_direction_deg'])
    n = np.array([math.cos(th), math.sin(th)])
    u_end = ((P[[0, -1]] - [cx, cy]) @ n) / r
    assert np.all(u_end < -0.4 * 0.03 + 0.002), u_end
    # and the residual cusp error is well inside the flash mask's horn guard
    true_n = np.array([math.cos(truth.bright_angle), math.sin(truth.bright_angle)])
    assert abs(math.degrees(math.acos(float(np.clip(n @ true_n, -1, 1))))) < 4.0


def test_limb_fit_ignores_terminator_edges_of_a_crescent():
    frame, truth = render(width=700, height=700, r=280, fraction=0.12, bright_angle_deg=200,
                          earthshine=0.0, peak_adu=220, seed=6)
    limb = fit_limb_circle(frame)
    assert limb is not None and limb['ok']
    cx, cy, r = truth.circle
    assert math.hypot(limb['circle'][0] - cx, limb['circle'][1] - cy) < 0.01 * r


def test_deep_validation_is_rotation_invariant():
    from automatic_geometry import validate_deep_boundary
    from robust_geometry import model_curve
    circle = (400.0, 400.0, 300.0)
    for deg in range(0, 360, 15):
        curve = model_curve(circle, math.radians(deg), 0.2)
        assert validate_deep_boundary(circle, curve.tolist()), deg


def test_autofind_consensus_with_robust_fitter():
    from automatic_geometry import examine_frame, consensus_geometry
    frame, truth = render(width=700, height=700, r=250, fraction=0.44, bright_angle_deg=45, seed=21)
    rng = np.random.default_rng(0)
    obs = []
    for j in range(6):
        f = np.clip(frame.astype(int) + rng.normal(0, 1.5, frame.shape).astype(int), 0, 255).astype(np.uint8)
        obs.append(examine_frame(f, (0, 0, 700, 700), 2000, 0, phase_fraction=0.44,
                                 dark_margin_frac=0.03, fitter='robust_v328'))
    assert sum(o['valid'] for o in obs) >= 5
    c = consensus_geometry(obs, required=4, allow_circle_only=True)
    assert c is not None and not c['provisional']
    assert math.hypot(c['circle'][0] - truth.circle[0], c['circle'][1] - truth.circle[1]) < 0.01 * 250
