# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""v3.28: the real MoonDetectionThread tracking at science exposure via the
exposure-ladder template (headless Qt stand-ins, simulated camera)."""
import math
import sys
import threading
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))
warnings.filterwarnings('ignore')

import fake_camera_harness  # noqa: E402
fake_camera_harness.install_permissive_qt()
sys.modules.setdefault('zwoasi', fake_camera_harness.fake_asi_module())

from synthetic_sequence import MoonScene          # noqa: E402
from robust_geometry import detect_lunar_geometry  # noqa: E402
from exposure_ladder import ExposureRamp, SciencePositionTracker  # noqa: E402
import lunar_viewer                               # noqa: E402

START = dict(exposure_us=1000, gain=0)
TARGET = dict(exposure_us=12000, gain=120)


def brightness(s):
    return s['exposure_us'] / 1000.0 * 10 ** (s['gain'] / 200.0)


def _run_detector(det, frames):
    """Feed frames one at a time through the detector's real run() loop."""
    results = []
    det.result_ready.connect(lambda answer, roi, t: results.append((answer, t)))
    th = threading.Thread(target=det.run, daemon=True)
    th.start()
    try:
        for frame, roi, t in frames:
            n = len(results)
            det.submit(frame, roi, t)
            deadline = time.time() + 10
            while len(results) == n and time.time() < deadline:
                time.sleep(0.005)
    finally:
        det.requestInterruption()
        det.wakeup.set()
        th.join(5)
    return results


def test_detector_follows_drift_at_science_exposure_with_template():
    sc = MoonScene(seed=3, width=700, height=640, r=230, cx=330, cy=300, glare_fraction=0.18,
                   mirror_ghost=0.05, field_glare=0.10, drift_px_per_s=(0.08, -0.05))
    roi = (0, 0, sc.w, sc.h)
    ref, _ = sc.frame(0, brightness(START))
    geo = detect_lunar_geometry(ref, illuminated_fraction=sc.fraction, margin_frac=0.03)
    assert geo['boundary_ok']
    det = lunar_viewer.MoonDetectionThread()
    assert det.lock_geometry(dict(geo, stale=False, provisional=False), roi)
    ramp = ExposureRamp(ref, geo['circle'][:2], geo['circle'][2], START, TARGET)
    t = 0.0
    while (nxt := ramp.next_settings()) is not None:
        t += 1.2
        frame, _ = sc.frame(t, brightness(nxt))
        assert ramp.observe(frame, nxt) != 'failed', ramp.reason
    tracker = SciencePositionTracker(frame, ramp.center, geo['circle'][2], TARGET, roi,
                                     certified=ramp.certified())
    assert det.install_science_tracker(tracker, ramp.center, roi)
    # 10 minutes of science frames every 0.7 s (subsampled to keep the test fast)
    t0 = time.monotonic() + 0.01
    feed, truth = [], []
    for k in range(0, 160):
        ts = t + 0.7 * k * 5        # simulated time (3.5 s spacing)
        f, tc = sc.frame(ts, brightness(TARGET))
        feed.append((f, roi, t0 + ts))
        truth.append(tc)
    results = _run_detector(det, feed)
    assert len(results) >= 150
    fresh = [(a, tt) for a, tt in results if not a.get('stale')]
    assert len(fresh) >= 0.8 * len(results)
    assert all(a.get('limb_source') == 'template' for a, _ in fresh)
    by_time = {round(tt - t0, 3): tc for (f, r_, tt), tc in zip(feed, truth)}
    errs = [math.dist(a['circle'][:2], by_time[round(tt - t0, 3)]) for a, tt in fresh]
    assert max(errs) < 0.015 * 230, max(errs)
    drift = math.dist(truth[-1], truth[0])
    assert drift > 30          # the Moon really moved well beyond the old 16 px leash
    # the orange line moves with the circle
    a = fresh[-1][0]
    off = np.asarray(a['terminator']) - a['circle'][:2]
    ref_off = np.asarray(geo['terminator']) - geo['circle'][:2]
    assert np.allclose(off, ref_off, atol=1e-6)


def test_settings_change_discards_template():
    sc = MoonScene(seed=3, width=600, height=560, r=200, cx=300, cy=280)
    roi = (0, 0, sc.w, sc.h)
    ref, _ = sc.frame(0, 1.0)
    geo = detect_lunar_geometry(ref, illuminated_fraction=sc.fraction)
    det = lunar_viewer.MoonDetectionThread()
    assert det.lock_geometry(dict(geo, stale=False), roi)
    tracker = SciencePositionTracker(ref, geo['circle'][:2], geo['circle'][2], START, roi)
    assert det.install_science_tracker(tracker, geo['circle'][:2], roi)
    det.request_limb_recheck()
    assert det.science_tracker is None
    # radius mismatch / wrong ROI are refused
    bad = SciencePositionTracker(ref, geo['circle'][:2], geo['circle'][2] + 5, START, roi)
    assert not det.install_science_tracker(bad, geo['circle'][:2], roi)
    assert not det.install_science_tracker(tracker, geo['circle'][:2], (0, 0, 10, 10))
