# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Score Moon-circle and search-boundary detectors on synthetic ground truth.

    python tools/benchmark_geometry.py [--count 60] [--seed 0] [--detectors legacy,reviewed,robust]

Metrics per frame
-----------------
center_err, radius_err : fraction of true lunar radius
leak_main_px           : truly sunlit pixels of the MAIN lit body inside the
                         boundary-defined search region (any > 0 is unsafe)
leak_peaks_px          : isolated sunlit peaks inside the region (the live
                         mask must remove these separately)
mask_leak_px           : sunlit pixels inside the FINAL flash search mask
coverage               : fraction of the true night side (inside 0.98 R) that
                         is searchable through the final mask
"""
from __future__ import annotations

import argparse
import math
import pathlib
import sys
import time

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import qt_stub  # noqa: E402
qt_stub.install()

from synthetic_moon import render, scenario_grid  # noqa: E402


def region_from_boundary(shape, circle, terminator, gray):
    """Dark-side polygon between boundary and outer limb, as search_mask does."""
    h, w = shape
    cx, cy, r = map(float, circle)
    arc = np.asarray(terminator, np.float32)
    ends = arc[[0, -1]]
    a0, a1 = np.arctan2(ends[:, 1] - cy, ends[:, 0] - cx)
    disk = np.zeros((h, w), np.uint8)
    cv2.circle(disk, (round(cx), round(cy)), max(1, round(r * (1 - .018))), 255, -1)
    best = None
    for sweep in ((a1 - a0) % (2 * np.pi), -((a0 - a1) % (2 * np.pi))):
        angles = a0 + np.linspace(0., sweep, max(90, int(r * abs(sweep) / 3)))
        outer = np.column_stack((cx + r * np.cos(angles), cy + r * np.sin(angles)))
        poly = np.vstack((arc, outer[::-1])).round().astype(np.int32)
        region = np.zeros((h, w), np.uint8)
        cv2.fillPoly(region, [poly], 255)
        cv2.bitwise_and(region, disk, dst=region)
        vals = gray[region > 0]
        med = float(np.median(vals)) if vals.size else 1e9
        if best is None or med < best[0]:
            best = (med, region)
    return best[1] > 0


def score(frame, truth, det):
    out = dict(found=det is not None and det.get('circle') is not None)
    cx, cy, r = truth.circle
    h, w = frame.shape
    yy, xx = np.ogrid[:h, :w]
    night = ((xx - cx) ** 2 + (yy - cy) ** 2 < (0.98 * r) ** 2) & ~truth.lit_mask
    # "main" lit body = lit pixels within the true terminator model (no peaks)
    n = np.array([math.cos(truth.bright_angle), math.sin(truth.bright_angle)])
    X = xx - cx
    Y = yy - cy
    u = (X * n[0] + Y * n[1]) / r
    v = (-X * n[1] + Y * n[0]) / r
    half = np.sqrt(np.clip(1 - v * v, 0, 1))
    main_lit = truth.lit_mask & (u >= truth.k * half - 1e-3) & (truth.sun_adu >= 3.0)
    peaks = truth.lit_mask & ~main_lit
    if not out['found']:
        out.update(center_err=np.nan, radius_err=np.nan, boundary=False)
        return out
    dc = det['circle']
    out['center_err'] = math.hypot(dc[0] - cx, dc[1] - cy) / r
    out['radius_err'] = (dc[2] - r) / r
    term = det.get('terminator') or []
    out['boundary'] = bool(len(term) >= 8) and not det.get('stale') and not det.get('provisional')
    out['boundary_any'] = bool(len(term) >= 8)
    if len(term) >= 8:
        # Signed darkward offset of the boundary from the TRUE terminator,
        # sampled across the chord (fraction of R; negative = into daylight).
        P = np.asarray(term, float)
        pu = ((P[:, 0] - dc[0]) * n[0] + (P[:, 1] - dc[1]) * n[1]) / r
        pv = (-(P[:, 0] - dc[0]) * n[1] + (P[:, 1] - dc[1]) * n[0]) / r
        order = np.argsort(pv)
        offs = []
        for vv in (-0.85, -0.6, -0.3, 0.0, 0.3, 0.6, 0.85):
            if pv.min() <= vv <= pv.max():
                ub = float(np.interp(vv, pv[order], pu[order]))
                # true terminator in the TRUE circle frame
                tu = truth.k * math.sqrt(max(0.0, 1 - vv * vv))
                offs.append(tu - ub - ((dc[0]-cx)*n[0] + (dc[1]-cy)*n[1]) / r)
        out['min_offset'] = float(min(offs)) if offs else np.nan
        out['max_offset'] = float(max(offs)) if offs else np.nan
    if len(term) >= 8:
        region = region_from_boundary(frame.shape, dc, term, frame)
        out['leak_main_px'] = int(np.count_nonzero(region & main_lit))
        out['leak_peaks_px'] = int(np.count_nonzero(region & peaks))
        out['region_coverage'] = float(np.count_nonzero(region & night) / max(1, np.count_nonzero(night)))
        from flash_detection import search_mask
        mask = search_mask(frame.shape, dict(circle=dc, terminator=term, stale=False), frame)
        if mask is None:
            out.update(mask_leak_px=0, mask_leak_main_px=0, coverage=0.0, mask_ok=False)
        else:
            m = mask > 0
            out['mask_leak_px'] = int(np.count_nonzero(m & truth.lit_mask))
            out['mask_leak_main_px'] = int(np.count_nonzero(m & main_lit))
            out['coverage'] = float(np.count_nonzero(m & night) / max(1, np.count_nonzero(night)))
            out['mask_ok'] = True
    return out


def det_legacy(frame, truth, prior_fraction):
    from moon_detection import detect_moon_legacy
    return detect_moon_legacy(frame, dark_margin_frac=0.03)


def det_reviewed(frame, truth, prior_fraction):
    from automatic_geometry import examine_frame
    h, w = frame.shape
    obs = examine_frame(frame, (0, 0, w, h), 1000, 0, phase_fraction=prior_fraction,
                        dark_margin_frac=0.03, fitter='reviewed_v05')
    fit = obs.get('fit')
    if fit is None:
        return None
    d = dict(fit)
    if not obs.get('valid'):
        d['provisional'] = True
    return d


def det_robust(frame, truth, prior_fraction):
    from robust_geometry import detect_lunar_geometry
    res = detect_lunar_geometry(frame, illuminated_fraction=prior_fraction, margin_frac=0.03,
                                max_dim=DET_MAX_DIM)
    if res is None or res.get('circle') is None:
        return None
    d = dict(res)
    if not res.get('boundary_ok'):
        d['provisional'] = True
    return d


DET_MAX_DIM = 640


def det_routine(frame, truth, prior_fraction):
    from moon_detection import detect_moon
    return detect_moon(frame, dark_margin_frac=0.03, illuminated_fraction=prior_fraction)


DETECTORS = dict(routine=det_routine, legacy=det_legacy, reviewed=det_reviewed, robust=det_robust)


def summarize(name, rows):
    rows = list(rows)
    n = len(rows)
    found = [r for r in rows if r['found']]
    good_circle = [r for r in found if r['center_err'] < 0.02 and abs(r['radius_err']) < 0.03]
    bad_circle = [r for r in found if not (r['center_err'] < 0.05 and abs(r['radius_err']) < 0.06)]
    bnd = [r for r in rows if r.get('boundary')]
    unsafe = [r for r in bnd if r.get('leak_main_px', 0) > 25]
    offs = np.array([r.get('min_offset', np.nan) for r in bnd])
    offs_max = np.array([r.get('max_offset', np.nan) for r in bnd])
    mask_unsafe = [r for r in bnd if r.get('mask_leak_main_px', 0) > 0]
    cov = [r['coverage'] for r in bnd if 'coverage' in r]
    cerr = np.array([r['center_err'] for r in found]) if found else np.array([np.nan])
    times = [r['ms'] for r in rows]
    print(f"{name:9s} circle found {len(found):3d}/{n}  good(<2%) {len(good_circle):3d}  wrong(>5%) {len(bad_circle):3d}  "
          f"median ctr err {100*np.nanmedian(cerr):.2f}%R | auto boundary {len(bnd):3d}  "
          f"main-lit leak>25px {len(unsafe):2d}  mask leak(main) {len(mask_unsafe):2d}  "
          f"median coverage {100*np.median(cov) if cov else 0:.0f}% | offset min/med-max {100*np.nanmin(offs) if len(offs) else np.nan:+.1f}/{100*np.nanmedian(offs_max) if len(offs) else np.nan:+.1f}%R | {np.median(times):.0f} ms/frame")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--count', type=int, default=60)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--detectors', default='legacy,reviewed,robust')
    ap.add_argument('--size', default='900x900')
    ap.add_argument('--max-dim', type=int, default=640)
    ap.add_argument('--phase-error', type=float, default=0.02)
    ap.add_argument('--verbose', action='store_true')
    ap.add_argument('--no-prior', action='store_true', help='robust fitter without phase prior')
    args = ap.parse_args()
    w, h = map(int, args.size.split('x'))
    global DET_MAX_DIM
    DET_MAX_DIM = args.max_dim
    scenarios = scenario_grid(args.seed, args.count, (w, h))
    names = [d for d in args.detectors.split(',') if d]
    results = {k: [] for k in names}
    rng = np.random.default_rng(args.seed + 99)
    for i, s in enumerate(scenarios):
        kw = {k: v for k, v in s.items() if not k.startswith('_')}
        frame, truth = render(**kw)
        prior = float(np.clip(truth.fraction + rng.uniform(-1, 1) * args.phase_error, .03, .97))
        if args.no_prior:
            prior = None
        for name in names:
            t0 = time.perf_counter()
            try:
                det = DETECTORS[name](frame, truth, prior)
            except Exception as exc:  # pragma: no cover - diagnostics
                print(name, 'EXC', type(exc).__name__, exc)
                det = None
            ms = 1000 * (time.perf_counter() - t0)
            row = score(frame, truth, det)
            row['ms'] = ms
            row['i'] = i
            row['cls'] = s['_class']
            row['crop'] = s['_crop']
            row['f'] = truth.fraction
            row['sat'] = truth.params['saturated_fraction']
            results[name].append(row)
            if args.verbose:
                print(f"{i:3d} {name:8s} {s['_class']:7s} crop={int(s['_crop'])} f={truth.fraction:.2f} sat={row['sat']:.2f} "
                      f"found={int(row['found'])} ce={row.get('center_err', np.nan)*100:6.2f}% re={row.get('radius_err', np.nan)*100:6.2f}% "
                      f"bnd={int(row.get('boundary', 0))} leak={row.get('leak_main_px', '-')} peaks={row.get('leak_peaks_px', '-')} "
                      f"off={100*row.get('min_offset', np.nan):+.1f}..{100*row.get('max_offset', np.nan):+.1f} mleak={row.get('mask_leak_main_px', '-')} cov={row.get('coverage', float('nan')):.2f} {ms:.0f}ms")
    print()
    for name in names:
        summarize(name, results[name])
        for cls in ('low', 'normal', 'clipped', 'heavy'):
            summarize('  ' + cls, [r for r in results[name] if r['cls'] == cls])
        summarize('  cropped', [r for r in results[name] if r['crop']])
    return results


if __name__ == '__main__':
    main()
