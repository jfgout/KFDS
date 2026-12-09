# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""v3.28: Moon partly outside the field of view, and automatic recentring
after a sudden jump."""
import math
import pathlib
import sys
import types

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

import simulate_guiding as sg            # noqa: E402  (installs headless Qt stand-ins)
import benchmark_cropped as bc           # noqa: E402
import benchmark_geometry as bg          # noqa: E402
import synthetic_moon as sm              # noqa: E402
import lunar_viewer                      # noqa: E402
from robust_geometry import detect_lunar_geometry   # noqa: E402


# ------------------------------------------------------------ partial Moon
def _cropped(layout, cut_side, fraction, exposure='normal', earth=0.0, seed=11):
    kw = bc.case(0, layout, cut_side, fraction, exposure, earth, seed)
    frame, truth = sm.render(**kw)
    return kw, frame, truth


@pytest.mark.parametrize('layout,cut_side,fraction', [
    ('one', 'lit', 0.5), ('one', 'horns', 0.3), ('one', 'dark', 0.7),
    ('two', 'horns', 0.5), ('two', 'lit', 0.15), ('two', 'dark', 0.9)])
def test_about_90_percent_visible_moon_circle_and_boundary(layout, cut_side, fraction):
    kw, frame, truth = _cropped(layout, cut_side, fraction)
    vis = bc.visible_fraction(kw['cx'], kw['cy'], kw['r'], kw['width'], kw['height'])
    assert 0.87 <= vis <= 0.93
    res = detect_lunar_geometry(frame, illuminated_fraction=fraction, margin_frac=0.03)
    cx, cy, r = truth.circle
    assert res['circle_ok']
    assert math.dist(res['circle'][:2], (cx, cy)) < 0.01 * r
    assert abs(res['circle'][2] - r) < 0.01 * r
    assert res['boundary_ok'], res.get('boundary_reasons')
    s = bg.score(frame, truth, dict(res))
    assert s['mask_leak_main_px'] == 0
    assert s['min_offset'] > 0          # boundary stays on the dark side
    # the night side is a thin sliver near full Moon; margins take a larger share
    assert s['coverage'] > (0.7 if fraction <= 0.7 else 0.45)


def test_relaxed_coverage_rule_needs_a_phase_prior():
    kw, frame, truth = _cropped('one', 'lit', 0.5)
    res = detect_lunar_geometry(frame, illuminated_fraction=None, margin_frac=0.03)
    assert res['circle_ok']
    assert not res['boundary_ok']               # v3.27 rule without a prior


def test_relaxed_coverage_rule_not_for_heavily_cropped_moon():
    # Centre 0.15 R inside the frame edge: ~60 % of the disk outside.
    r = 250
    frame, truth = sm.render(width=900, height=700, cx=0.15 * r, cy=350, r=r, fraction=0.5,
                             bright_angle_deg=0, peak_adu=190, earthshine=0.0, seed=4)
    res = detect_lunar_geometry(frame, illuminated_fraction=0.5, margin_frac=0.03)
    if res.get('circle') is not None and res.get('disk_visible_fraction') is not None:
        assert res['disk_visible_fraction'] < 0.8
        assert not res['boundary_ok'] or (res['terminator_visible_fraction'] >= 0.8 and
                                          res['lit_limb_visible_fraction'] >= 0.5)


# ------------------------------------------------------------ jumps
class _Det:
    def set_mount_verification(self, *_): pass
    def set_guiding_deadband(self, *_): pass
    def set_calibration_active(self, *_): pass
    def confirm_mount_motion(self): pass


def _window():
    MW = lunar_viewer.MainWindow
    w = types.SimpleNamespace()
    for name in ('_pause_for_reconfirmation', '_position_reliable', '_stop_unsafe_tracking',
                 '_verify_tracking_response', 'guide_profile', 'active_pulse_mode'):
        setattr(w, name, types.MethodType(getattr(MW, name), w))
    w.JUMP_PAUSE_LIMIT, w.JUMP_PAUSE_WINDOW_S = MW.JUMP_PAUSE_LIMIT, MW.JUMP_PAUSE_WINDOW_S
    w.detector = _Det()
    w.roi = (0, 0, 1824, 1568)
    w.settle_until = 0.0
    w.tracking_history = []
    w.tracking_measurements = []
    w.tracking_verified = None
    w.tracking_post_pulse = None
    w.tracking_pulse_queue = []
    w.tracking_pulses_without_progress = 0
    w.tracking_reconfirm = None
    w.tracking_jump_times = []
    w.tracking_target = (900.0, 780.0)
    w.geometry_tracking_log = []
    w.track_status = sg.W()
    w.auto_track = sg.W(checked=True)
    w.deadband_spinner = sg.W(value=5)
    w.ekos = None
    w.correction_mode = sg.W(data='guide')
    return w


def _with_clock(t):
    clock = sg.SimClock(t)
    lunar_viewer.time = clock
    return clock


def teardown_function(_):
    import time as real_time
    lunar_viewer.time = real_time


def test_position_reliable_needs_four_agreeing_frames_over_a_second():
    w = _window()
    _with_clock(100.0)
    w.tracking_history = [(500.0, 400.0, 99.7), (500.5, 400.2, 99.8), (500.2, 399.9, 99.9)]
    assert not w._position_reliable()[0]                         # 3 frames
    w.tracking_history.append((500.1, 400.1, 100.0))
    assert not w._position_reliable()[0]                         # span 0.3 s
    w.tracking_history = [(500.0 + 0.1 * i, 400.0, 98.5 + 0.25 * i) for i in range(7)]
    assert w._position_reliable()[0]
    w.tracking_history[-1] = (540.0, 400.0, 100.0)               # one disagrees
    assert not w._position_reliable()[0]
    w.tracking_history = [(500.0, 400.0, 98.5 + 0.25 * i) for i in range(7)]
    w.settle_until = 99.6                                        # pulse ended recently
    assert not w._position_reliable()[0]


def test_far_larger_move_than_commanded_pauses_instead_of_stopping():
    w = _window()
    _with_clock(50.0)
    w.tracking_post_pulse = dict(before=(900.0, 790.0), expected=(0.0, -3.0),
                                 error_before=10.0, direction='N', settle_until=48.0)
    w.tracking_verified = (980.0, 860.0, 49.5)       # 106 px away: a jump
    assert w._verify_tracking_response(50.0) is False
    assert w.auto_track.isChecked()
    assert w.tracking_reconfirm is not None
    assert 'far more than' in w.track_status.text()


def test_wrong_direction_still_latches_guiding_off():
    w = _window()
    _with_clock(50.0)
    w.tracking_post_pulse = dict(before=(900.0, 790.0), expected=(0.0, -6.0),
                                 error_before=10.0, direction='N', settle_until=48.0)
    w.tracking_verified = (900.0, 797.0, 49.5)        # 7 px the wrong way
    assert w._verify_tracking_response(50.0) is False
    assert not w.auto_track.isChecked()
    assert 'STOPPED' in w.track_status.text()


def test_too_many_jumps_latch_guiding_off():
    w = _window()
    for i in range(w.JUMP_PAUSE_LIMIT):
        w._pause_for_reconfirmation('jump', now=100.0 + i)
        assert w.auto_track.isChecked()
    w._pause_for_reconfirmation('jump', now=200.0)
    assert not w.auto_track.isChecked()
    # old pauses fall out of the window
    w2 = _window()
    for i in range(w2.JUMP_PAUSE_LIMIT):
        w2._pause_for_reconfirmation('jump', now=100.0 + i)
    w2._pause_for_reconfirmation('jump', now=100.0 + w2.JUMP_PAUSE_WINDOW_S + 50)
    assert w2.auto_track.isChecked()


def test_closed_loop_recentres_after_a_large_jump_without_operator():
    """Real detector + real MainWindow guiding: 142 px jump (beyond the old
    'unexpectedly large drift' limit of 0.2 x frame), nobody re-enables."""
    sim = sg.Sim('guide', seconds=200, step=0.3, seed=7, bump_at=20, bump=(110.0, -90.0))
    r = sim.run()
    assert r['stops'] == [], r['stops']
    assert r['guiding_on_at_end']
    assert r['recoveries'] >= 1
    assert r['bump_recovered_s'] is not None and r['bump_recovered_s'] < 140
