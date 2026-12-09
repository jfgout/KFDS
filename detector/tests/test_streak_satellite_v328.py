# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""v3.28: a satellite fast enough to be a streak in every frame must be
classified as a satellite, not as a pixel error (field event 2026-12-02)."""
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

import fake_camera_harness  # noqa: E402
fake_camera_harness.install_permissive_qt()
import flash_detection as fd                            # noqa: E402
from flash_injection import build_sequence, run_worker, _streak   # noqa: E402
from moon_detection import detect_moon                  # noqa: E402


def _background(n=13, shape=(400, 500), seed=3):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    base = 18 + 10 * np.exp(-((xx - 480) ** 2 + (yy - 380) ** 2) / (2 * 150.0 ** 2))
    return [base + rng.normal(0, 1.5, shape) for _ in range(n)]


def _u8(f):
    return np.clip(np.rint(f), 0, 255).astype(np.uint8)


def test_fast_streaking_satellite_is_recognised_with_velocity():
    frames = _background()
    T, u, speed, L = 6, np.array([0.55, 0.835]), 43.0, 18.0
    start = np.array([240.0, 200.0])
    out = []
    for j, f in enumerate(frames):
        c = start + (j - T) * speed * u
        out.append(_u8(f + _streak(f.shape, c - 0.5 * L * u, c + 0.5 * L * u, 16.0)))
    r = fd.streak_track_evidence(out, T, start)
    assert r is not None and r['satellite'], r
    assert r['matched_frames'] >= 3
    v = np.array(r['velocity_native'])
    assert np.linalg.norm(v - speed * u) < 3.0
    assert abs(r['streak_length_px'] - L) < 6


def test_single_frame_streak_is_not_a_satellite():
    frames = [_u8(f) for f in _background()]
    T = 6
    c = np.array([250.0, 220.0])
    frames[T] = _u8(frames[T] + _streak(frames[T].shape, c - (6, 4), c + (6, 4), 80.0, blur=0.6))
    r = fd.streak_track_evidence(frames, T, c)
    assert r is not None and not r['satellite']


def test_point_flash_is_not_examined_as_a_streak():
    frames = [_u8(f) for f in _background()]
    T = 6
    yy, xx = np.mgrid[0:400, 0:500]
    flash = 70 * np.exp(-((xx - 250) ** 2 + (yy - 220) ** 2) / (2 * 1.6 ** 2))
    frames[T] = _u8(frames[T] + flash)
    assert fd.streak_track_evidence(frames, T, (250, 220)) is None


def test_pipeline_fast_satellite_cosmic_ray_flash_and_slow_satellite():
    frames, ref, where, truth = build_sequence(streaks=True)
    det = detect_moon(ref, dark_margin_frac=0.03, illuminated_fraction=truth.fraction)
    events, _ = run_worker(fd, frames, dict(det, stale=False))
    cats = {seq: cat for cat, seq, _ in events}
    assert cats.get(31) == 'strong_candidate'        # impact-like flash unchanged
    assert cats.get(51) == 'likely_pixel_error'      # single-frame cosmic-ray streak
    fast = [cat for cat, seq, _ in events if 77 <= seq <= 92]
    assert fast and all(cat == 'likely_satellite' for cat in fast), events   # was pixel error
    assert cats.get(121) == 'likely_satellite'       # slow point-like satellite unchanged
    assert all(cat != 'strong_candidate' for cat, seq, _ in events if seq != 31)
