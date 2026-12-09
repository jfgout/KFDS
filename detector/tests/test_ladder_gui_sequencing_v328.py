# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""v3.28: MainWindow exposure-ladder sequencing with a simulated camera.

The real MainWindow methods are bound to a light stand-in object (no Qt
widgets), so the step logic - expected settings, fresh frame sequence,
finish/abort, hand-over to the detector - is exercised end to end.
"""
import math
import sys
import tempfile
import types
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))
warnings.filterwarnings('ignore')

import fake_camera_harness  # noqa: E402
fake_camera_harness.install_permissive_qt()
sys.modules.setdefault('zwoasi', fake_camera_harness.fake_asi_module())

import lunar_viewer                                  # noqa: E402
from synthetic_sequence import MoonScene             # noqa: E402
from robust_geometry import detect_lunar_geometry    # noqa: E402


def brightness(exposure_us, gain):
    return exposure_us / 1000.0 * 10 ** (gain / 200.0)


class Label:
    def __init__(self):
        self.text = ''

    def setText(self, t):
        self.text = t


class Check:
    def __init__(self, v):
        self.v = v

    def isChecked(self):
        return self.v


class SimCamera:
    def __init__(self, scene, exposure_us, gain):
        self.scene = scene
        self.session_settings = dict(exposure_us=exposure_us, gain=gain)
        self.frame_sequence = 0
        self.capture = False
        self.t = 0.0

    def set_geometry_capture(self, on):
        self.capture = bool(on)

    def change_exposure(self, us):
        self.session_settings['exposure_us'] = int(us)

    def change_gain(self, g):
        self.session_settings['gain'] = int(g)

    def next_frame(self):
        self.t += 0.35
        self.frame_sequence += 1
        s = self.session_settings
        f, truth = self.scene.frame(self.t, brightness(s['exposure_us'], s['gain']))
        return f, dict(exposure_us=s['exposure_us'], gain=s['gain'],
                       frame_sequence=self.frame_sequence), truth


class SimDetector:
    def __init__(self, radius):
        self.enabled = True
        self.installed = None
        self.rechecks = 0
        self.radius = radius

    def set_enabled(self, v):
        self.enabled = v

    def install_science_tracker(self, tracker, center, roi):
        self.installed = (tracker, center, roi)
        return True

    def request_limb_recheck(self):
        self.rechecks += 1

    def locked_radius(self):
        return self.radius

    def is_geometry_locked(self):
        return True


def _window(scene, start):
    W = lunar_viewer.MainWindow
    win = types.SimpleNamespace()
    for name in ('_start_exposure_ramp', '_ramp_apply', '_ramp_on_frame', '_ramp_end',
                 '_ramp_record', '_ramp_finish', '_ramp_abort', 'on_auto_geom_frame',
                 '_divert_to_ramp', '_slider_target'):
        setattr(win, name, types.MethodType(getattr(W, name), win))
    win.exposure_ramp = None
    win.exposure_ramp_history = []
    win.roi = (0, 0, scene.w, scene.h)
    win.exp_min, win.exp_max, win.gain_min, win.gain_max = 32, 1_000_000, 0, 600
    win.camera_thread = SimCamera(scene, **start)
    win.flash_worker = types.SimpleNamespace(configure=lambda **k: None)
    win.latest_moon = win.tracking_verified = None
    win.tracking_measurements = []
    win.auto_geom_status = Label()
    win._auto_geom_display_settings = lambda e, g: None
    win.event_directory = types.SimpleNamespace(text=lambda: tempfile.mkdtemp())
    win.detect_checkbox = Check(True)
    return win


def test_gui_ladder_steps_to_target_and_hands_over():
    sc = MoonScene(seed=3, width=700, height=640, r=230, cx=330, cy=300, glare_fraction=0.18,
                   mirror_ghost=0.05, field_glare=0.10)
    start = dict(exposure_us=1000, gain=0)
    target = dict(exposure_us=12000, gain=120)
    ref, _ = sc.frame(0, brightness(**start))
    geo = detect_lunar_geometry(ref, illuminated_fraction=sc.fraction)
    win = _window(sc, start)
    win.detector = SimDetector(geo['circle'][2])
    win._start_exposure_ramp(ref, geo['circle'][:2], geo['circle'][2], start, target, 'auto-find')
    assert win.detector.enabled is False and win.camera_thread.capture
    truth = None
    for _ in range(80):
        if win.exposure_ramp is None:
            break
        f, settings, truth = win.camera_thread.next_frame()
        win.on_auto_geom_frame(f, win.roi, settings)
    assert win.exposure_ramp is None, win.auto_geom_status.text
    assert win.camera_thread.session_settings == target
    assert win.detector.enabled and not win.camera_thread.capture
    tracker, center, roi = win.detector.installed
    assert math.dist(center, truth) < 0.015 * 230
    assert win.exposure_ramp_history[-1]['status'] == 'completed'
    assert 'Exposure ladder complete' in win.auto_geom_status.text


def test_gui_ladder_aborts_when_moon_is_lost_and_falls_back():
    sc = MoonScene(seed=3, width=600, height=560, r=200, cx=300, cy=280)
    start = dict(exposure_us=1000, gain=0)
    ref, _ = sc.frame(0, 1.0)
    geo = detect_lunar_geometry(ref, illuminated_fraction=sc.fraction)
    win = _window(sc, start)
    win.detector = SimDetector(geo['circle'][2])
    win._start_exposure_ramp(ref, geo['circle'][:2], geo['circle'][2], start,
                             dict(exposure_us=20000, gain=0), 'manual')
    import numpy as np
    for _ in range(20):
        if win.exposure_ramp is None:
            break
        _, settings, _ = win.camera_thread.next_frame()
        blank = np.full((sc.h, sc.w), 12, np.uint8)       # clouds: Moon gone
        win.on_auto_geom_frame(blank, win.roi, settings)
    assert win.exposure_ramp is None
    assert win.detector.rechecks == 1 and win.detector.installed is None
    assert win.exposure_ramp_history[-1]['status'] == 'aborted'
    assert 'Exposure ladder stopped' in win.auto_geom_status.text


def test_frames_with_stale_settings_or_old_sequence_are_ignored():
    sc = MoonScene(seed=3, width=600, height=560, r=200, cx=300, cy=280)
    start = dict(exposure_us=1000, gain=0)
    ref, _ = sc.frame(0, 1.0)
    geo = detect_lunar_geometry(ref, illuminated_fraction=sc.fraction)
    win = _window(sc, start)
    win.detector = SimDetector(geo['circle'][2])
    win._start_exposure_ramp(ref, geo['circle'][:2], geo['circle'][2], start,
                             dict(exposure_us=4000, gain=0), 'manual')
    ladder = win.exposure_ramp['ladder']
    n0 = len(ladder.steps)
    # a frame still at the OLD exposure after a step was requested is ignored
    f, settings, _ = win.camera_thread.next_frame()
    win.on_auto_geom_frame(f, win.roi, settings)          # start check at 1 ms
    assert len(ladder.steps) == n0 + 1
    expected = win.exposure_ramp['expected']
    stale = dict(settings, exposure_us=1000, frame_sequence=settings['frame_sequence'] + 1)
    win.on_auto_geom_frame(f, win.roi, stale)
    assert len(ladder.steps) == n0 + 1 and win.exposure_ramp['expected'] == expected
    # an old sequence number is ignored even with the right settings
    old = dict(exposure_us=expected[0], gain=expected[1], frame_sequence=0)
    win.on_auto_geom_frame(f, win.roi, old)
    assert len(ladder.steps) == n0 + 1
