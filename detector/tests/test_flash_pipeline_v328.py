# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""v3.28 flash worker: windowed analysis, event classification, RAW16 scaling.

Runs headless with the tiny PySide6.QtCore stand-in (tests/conftest.py
installs it for every test, whether or not PySide6 is installed).
"""
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))
import qt_stub  # noqa: E402
qt_stub.install(force=True)

import flash_detection as fd  # noqa: E402
from flash_injection import build_sequence, run_worker  # noqa: E402
from moon_detection import detect_moon  # noqa: E402


def _detection(ref, truth):
    det = detect_moon(ref, dark_margin_frac=0.03, illuminated_fraction=truth.fraction)
    assert det and det['terminator']
    return dict(det, stale=False)


def test_injected_events_are_found_and_classified():
    frames, ref, where, truth = build_sequence()
    events, worker = run_worker(fd, frames, _detection(ref, truth))
    cats = {seq: cat for cat, seq, _ in events}
    assert cats.get(31) == 'strong_candidate'        # 2-frame flash on the night side
    assert cats.get(101) == 'likely_pixel_error'     # single hot pixel
    assert cats.get(121) == 'likely_satellite'       # moving object
    # the satellite's tail re-triggers later: must not be a "strong" candidate
    assert all(cat != 'strong_candidate' for cat, seq, _ in events if seq > 121)
    # nothing on the day side
    lit = np.array(where['lit'])
    assert all(np.hypot(*(np.array(xy) - lit)) > 20 for _, _, xy in events)
    flash_xy = next(xy for cat, seq, xy in events if seq == 31)
    assert np.hypot(flash_xy[0] - where['dark'][0], flash_xy[1] - where['dark'][1]) < 2.0


def test_raw16_events_match_raw8():
    frames, ref, where, truth = build_sequence(raw16=True)
    events, _ = run_worker(fd, frames, _detection(ref, truth), raw16=True)
    assert {(c, s) for c, s, _ in events} >= {('strong_candidate', 31), ('likely_satellite', 121)}


def test_raw16_alignment_detection():
    rng = np.random.default_rng(0)
    right = rng.integers(0, 4096, (300, 300)).astype(np.uint16)
    assert fd.raw16_full_scale(right, 12) == 4095
    assert fd.raw16_full_scale(right << 4, 12) == 65535
    assert fd.raw16_full_scale((right >> 6) << 4, 12) is None   # dark & ambiguous: undecided
    assert fd.raw16_full_scale(np.zeros((50, 50), np.uint16), 12) is None
    assert fd.raw16_full_scale(right, 16) == 65535


def test_mask_follows_locked_translation_without_losing_evaluation():
    frames, ref, where, truth = build_sequence(nframes=90)
    det = _detection(ref, truth)
    shifted_det = dict(det)
    dx, dy = 3, -2
    shifted_det['circle'] = (det['circle'][0] + dx, det['circle'][1] + dy, det['circle'][2])
    shifted_det['terminator'] = [(x + dx, y + dy) for x, y in det['terminator']]
    worker = fd.FlashWorker()
    worker.q.maxsize = 1 << 30
    out = tempfile.mkdtemp()
    h, w = frames[0].shape
    roi = (0, 0, w, h)
    worker.configure(enabled=True, n=6, threshold=8.0, outdir=out, roi=roi, detection=det)
    worker.start()
    try:
        for i, f in enumerate(frames):
            if i == 45:
                time.sleep(0.2)
                worker.configure(detection=shifted_det)
            if i >= 45:
                f = np.roll(np.roll(f, dy, axis=0), dx, axis=1)
            worker.q.put(((f.tobytes(), w, h, False, 8, 1.7e9 + i * .01, i + 1, {}), roi))
            if i in (44,):
                deadline = time.time() + 10
                while worker.processed < 45 and time.time() < deadline:
                    time.sleep(0.01)
        deadline = time.time() + 20
        while worker.processed < len(frames) and time.time() < deadline:
            time.sleep(0.01)
    finally:
        worker.requestInterruption()
        worker.wait()
    # translation is applied to the cached mask, not a cold rebuild + warm-up
    assert worker.evaluated >= len(frames) - 6


def test_spot_guard_removes_isolated_sunlit_peaks():
    frames, ref, where, truth = build_sequence(nframes=2)
    det = _detection(ref, truth)
    img = frames[0].copy()
    cx, cy, r = truth.circle
    p = (int(cx - 0.3 * r), int(cy + 0.2 * r))
    img[p[1] - 1:p[1] + 2, p[0] - 1:p[0] + 2] = 160
    with_guard = fd.search_mask(img.shape, det, img)
    without = fd.search_mask(img.shape, det, img, spot_guard=False)
    assert without[p[1], p[0]] == 255
    assert with_guard[p[1], p[0]] == 0
    assert np.count_nonzero(with_guard) > 0.99 * np.count_nonzero(without)
