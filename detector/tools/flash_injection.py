# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Drive a FlashWorker synchronously with synthetic frames + injected events.

Used by tests/test_flash_pipeline_v328.py and for old/new comparisons:

    python tools/flash_injection.py [--module-dir DIR]
"""
from __future__ import annotations

import argparse
import importlib
import json
import pathlib
import sys
import tempfile
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent


def _streak(shape, p0, p1, amp, blur=1.2):
    import cv2
    canvas = np.zeros(shape, np.float32)
    cv2.line(canvas, (int(round(p0[0] * 8)), int(round(p0[1] * 8))),
             (int(round(p1[0] * 8)), int(round(p1[1] * 8))), 1.0, 1, cv2.LINE_AA, shift=3)
    if blur:
        canvas = cv2.GaussianBlur(canvas, (0, 0), blur)
    return amp * canvas / max(float(canvas.max()), 1e-6)


def build_sequence(w=900, h=840, nframes=140, seed=5, raw16=False, streaks=False,
                   streak_amp=26.0):
    """``streaks=True`` adds (v3.28): a single-frame cosmic-ray streak on the
    night side (frame 50) and a FAST satellite that is a ~18 px streak in
    every frame, moving 42 px/frame from the sky across the dark limb
    (frames 76-90), faint (``streak_amp`` ADU above background)."""
    sys.path.insert(0, str(HERE))
    from synthetic_moon import render
    r = 0.42 * min(w, h)
    cx, cy = w / 2, h / 2
    base, truth = render(width=w, height=h, cx=cx, cy=cy, r=r, fraction=0.35,
                         bright_angle_deg=10, peak_adu=700, earthshine=0.006, seed=seed,
                         peaks=30, hot_pixels=0, stars=0, read_noise=1.5)
    ref, _ = render(width=w, height=h, cx=cx, cy=cy, r=r, fraction=0.35,
                    bright_angle_deg=10, peak_adu=180, earthshine=0.006, seed=seed,
                    peaks=30, hot_pixels=0, stars=0, read_noise=1.5)
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    # dark side is opposite the bright angle (10 deg -> dark side to the left)
    dark_pt = (int(cx - 0.55 * r), int(cy + 0.15 * r))
    lit_pt = (int(cx + 0.75 * r), int(cy - 0.1 * r))
    events = {
        30: ('flash', dark_pt),                 # 2-frame point flash on night side
        31: ('flash2', dark_pt),
        70: ('lit_flash', lit_pt),               # on the day side: must be ignored
        100: ('hotpixel', (int(cx - 0.4 * r), int(cy - 0.35 * r))),
    }
    sat0 = np.array([cx - 0.75 * r, cy - 0.45 * r])
    frames = []
    for i in range(nframes):
        f = base.astype(np.float32) + rng.normal(0, 1.6, base.shape).astype(np.float32)
        ev = events.get(i)
        if ev and ev[0] in ('flash', 'flash2', 'lit_flash'):
            amp = 120.0 if ev[0] != 'flash2' else 50.0
            f += amp * np.exp(-((xx - ev[1][0]) ** 2 + (yy - ev[1][1]) ** 2) / (2 * 1.6 ** 2))
        if ev and ev[0] == 'hotpixel':
            f[ev[1][1], ev[1][0]] += 200
        if streaks and i == 50:      # cosmic ray: sharp single-frame streak
            c = np.array([cx - 0.62 * r, cy - 0.05 * r])
            f += _streak(f.shape, c - (5, 4), c + (5, 4), 90.0, blur=0.6)
        if streaks and 76 <= i < 91:  # fast satellite: streak in every frame
            start = np.array([20.0, 40.0]) + (i - 76) * np.array([30.0, 29.0])
            f += _streak(f.shape, start, start + np.array([13.0, 12.6]), streak_amp)
        if 120 <= i < 132:   # satellite: moves 4 px/frame across the night side
            p = sat0 + (i - 120) * np.array([4.0, 2.0])
            f += 90.0 * np.exp(-((xx - p[0]) ** 2 + (yy - p[1]) ** 2) / (2 * 1.3 ** 2))
        f = np.clip(np.rint(f), 0, 255)
        if raw16:
            frames.append((f.astype(np.uint16) * 16 + rng.integers(0, 16, f.shape).astype(np.uint16)))
        else:
            frames.append(f.astype(np.uint8))
    return frames, ref, dict(dark=dark_pt, lit=lit_pt, satellite=tuple(sat0)), truth


def run_worker(fd, frames, detection, n=6, raw16=False, outdir=None):
    worker = fd.FlashWorker()
    worker.q.maxsize = 1 << 30
    outdir = outdir or tempfile.mkdtemp(prefix='lfv_inject_')
    h, w = frames[0].shape
    roi = (0, 0, w, h)
    worker.configure(enabled=True, n=n, threshold=8.0, outdir=outdir, roi=roi, detection=detection)
    worker.start()
    for i, f in enumerate(frames):
        data = f.reshape(-1).view(np.uint8) if raw16 else f.tobytes()
        pkt = (data, w, h, raw16, 12 if raw16 else 8, 1.7e9 + i * 0.01, i + 1, {'exposure_us': 10000})
        worker.q.put((pkt, roi))
    deadline = time.time() + 60
    while time.time() < deadline:
        with worker.lock:
            if worker.processed >= len(frames):
                break
        time.sleep(0.01)
    deadline = time.time() + 30
    while worker.pending_saves and time.time() < deadline:
        if all(fu.done() for fu in worker.pending_saves):
            break
        time.sleep(0.02)
    time.sleep(0.2)
    worker.requestInterruption()
    worker.wait()
    events = []
    for meta in sorted(pathlib.Path(outdir).glob('*/*/event.json')):
        d = json.loads(meta.read_text())
        events.append((d['category'], d['trigger_sequence'], tuple(d['trigger_xy_native'])))
    return sorted(events, key=lambda e: e[1]), worker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--module-dir', default=str(HERE.parent))
    ap.add_argument('--raw16', action='store_true')
    ap.add_argument('--output', default=None,
                    help='folder for the saved events (default: a temporary folder)')
    ap.add_argument('--streaks', action='store_true',
                    help='also inject a fast streaking satellite and a cosmic-ray streak')
    args = ap.parse_args()
    sys.path.insert(0, str(HERE))
    import qt_stub
    qt_stub.install()
    frames, ref, where, truth = build_sequence(raw16=args.raw16, streaks=args.streaks)
    sys.path.insert(0, args.module_dir)
    sys.path.insert(1, str(HERE.parent))  # robust_geometry for the reference fit
    from moon_detection import detect_moon
    det = detect_moon(ref, dark_margin_frac=0.03, illuminated_fraction=truth.fraction)
    if 'robust' not in str(det.get('method', '')):
        sys.path.insert(0, str(HERE.parent))
    fd = importlib.import_module('flash_detection')
    print('module:', fd.__file__)
    outdir = None
    if args.output:
        outdir = str(pathlib.Path(args.output).expanduser().resolve())
        pathlib.Path(outdir).mkdir(parents=True, exist_ok=True)
    events, worker = run_worker(fd, frames, dict(det, stale=False), raw16=args.raw16,
                                outdir=outdir)
    print('injected:', where)
    for e in events:
        print('  event', e)
    print('processed', worker.processed, 'evaluated', worker.evaluated)
    if outdir:
        print('events saved under', outdir)


if __name__ == '__main__':
    main()
