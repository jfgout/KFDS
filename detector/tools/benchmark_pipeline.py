# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Measure the sustainable flash-analysis frame rate (no camera needed).

    python tools/benchmark_pipeline.py [--size 1504x1400] [--raw16] [--frames 600]
                                       [--threads N]

Frames are fed with a *blocking* put so the result is the maximum rate the
FlashWorker can sustain on this machine.  Also reports the per-frame cost of
the camera-thread hand-off (buffer copy + metadata) and a mask rebuild.
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import tempfile
import time

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import qt_stub  # noqa: E402
qt_stub.install()

from synthetic_moon import render  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--size', default='1504x1400')
    ap.add_argument('--frames', type=int, default=600)
    ap.add_argument('--raw16', action='store_true')
    ap.add_argument('--msb', action='store_true', help='RAW16 with ADC bits in the top of the word')
    ap.add_argument('--threads', type=int, default=0, help='cv2.setNumThreads (0 = default)')
    ap.add_argument('--fraction', type=float, default=0.35)
    args = ap.parse_args()
    if args.threads:
        cv2.setNumThreads(args.threads)
    w, h = map(int, args.size.split('x'))
    r = 0.42 * min(w, h)
    base, truth = render(width=w, height=h, cx=w / 2, cy=h / 2, r=r, fraction=args.fraction,
                         bright_angle_deg=20, peak_adu=900, earthshine=0.004, seed=11,
                         peaks=40, hot_pixels=0, stars=0)
    from moon_detection import detect_moon
    # Geometry at a lower exposure, as Auto-find would do.
    ref, _ = render(width=w, height=h, cx=w / 2, cy=h / 2, r=r, fraction=args.fraction,
                    bright_angle_deg=20, peak_adu=200, earthshine=0.004, seed=11,
                    peaks=40, hot_pixels=0, stars=0)
    det = detect_moon(ref, dark_margin_frac=0.03, illuminated_fraction=args.fraction)
    assert det and det['terminator'], 'geometry failed'
    det = dict(det, stale=False)
    rng = np.random.default_rng(0)
    nvar = 24
    frames = []
    for i in range(nvar):
        noisy = np.clip(base.astype(np.int16) + rng.normal(0, 2.0, base.shape).astype(np.int16), 0, 255)
        if args.raw16:
            # realistic 12-bit data: noise in every bit
            v12 = noisy.astype(np.uint16) * 16 + rng.integers(0, 16, base.shape).astype(np.uint16)
            frames.append((v12 << 4) if args.msb else v12)
        else:
            frames.append(noisy.astype(np.uint8))
    import flash_detection as fd
    worker = fd.FlashWorker()
    worker.q.maxsize = 1 << 30   # measure capacity, not drops
    tmp = tempfile.mkdtemp(prefix='lfv_bench_')
    roi = (0, 0, w, h)
    worker.configure(enabled=True, n=10, threshold=8.0, outdir=tmp, roi=roi, detection=det)
    worker.start()
    snapshot = dict(exposure_us=20000, gain=100, roi=list(roi), binning=1)
    # camera-thread hand-off cost, as implemented in lunar_viewer.CameraThread
    t0 = time.perf_counter()
    for i in range(200):
        data = frames[i % nvar]
        if hasattr(fd, 'make_packet'):
            pkt = fd.make_packet(data, w, h, args.raw16, 12 if args.raw16 else 8, time.time(), i, snapshot)
        else:
            pkt = (bytes(data), w, h, args.raw16, 12 if args.raw16 else 8, time.time(), i, dict(snapshot))
    handoff_ms = (time.perf_counter() - t0) / 200 * 1000
    packets = []
    for i in range(args.frames):
        data = frames[i % nvar]
        if hasattr(fd, 'make_packet'):
            pkt = fd.make_packet(data, w, h, args.raw16, 12 if args.raw16 else 8, time.time(), i + 1, snapshot)
        else:
            pkt = (data.tobytes(), w, h, args.raw16, 12 if args.raw16 else 8, time.time(), i + 1, dict(snapshot))
        packets.append(pkt)
    t0 = time.perf_counter()
    for pkt in packets:
        worker.q.put((pkt, roi))
    while True:
        with worker.lock:
            done = worker.processed
        if done >= args.frames:
            break
        time.sleep(0.002)
    elapsed = time.perf_counter() - t0
    with worker.lock:
        evaluated = worker.evaluated
    worker.requestInterruption()
    worker.wait()
    print(f'{w}x{h} {"RAW16" if args.raw16 else "RAW8"}: {args.frames / elapsed:7.1f} frames/s sustained '
          f'({1000 * elapsed / args.frames:.2f} ms/frame), evaluated {evaluated}/{args.frames}, '
          f'events {worker.events}; camera hand-off {handoff_ms:.3f} ms/frame')
    # mask rebuild cost
    factor = max(1, int(np.ceil(max(w, h) / 1050)))
    scale = fd.raw16_full_scale(frames[0], 12) if args.raw16 and hasattr(fd, 'raw16_full_scale') else None
    gray = (fd._preview_for_analysis(frames[0], factor, args.raw16, 12, scale) if scale
            else fd._preview_for_analysis(frames[0], factor, args.raw16, 12))
    ds = dict(det)
    ds['circle'] = tuple(v / factor for v in det['circle'])
    ds['terminator'] = [(x / factor, y / factor) for x, y in det['terminator']]
    t0 = time.perf_counter()
    for _ in range(10):
        m = fd.search_mask(gray.shape, ds, gray)
    print(f'search_mask rebuild: {(time.perf_counter() - t0) / 10 * 1000:.1f} ms '
          f'(mask pixels {0 if m is None else int(np.count_nonzero(m))})')


if __name__ == '__main__':
    main()
