# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Initial geometry when part of the Moon lies outside the field of view.

Each case renders a Moon with ~9-10 % of its disk area outside the frame:
  one  - one circular segment of depth 0.30 R cut off at a frame edge
  two  - Moon taller than the frame: depth 0.20 R cut at top AND bottom
The cut is placed on the sunlit limb, on the dark limb or across the horns.

    python tools/benchmark_cropped.py [--count 48] [--detector robust]
"""
import argparse
import math
import pathlib
import sys
import warnings

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
warnings.filterwarnings('ignore')
import synthetic_moon as sm               # noqa: E402
import benchmark_geometry as bg           # noqa: E402

EXPOSURE = dict(low=70.0, normal=190.0, clipped=420.0, heavy=1500.0)


def visible_fraction(cx, cy, r, w, h, n=400):
    yy, xx = np.mgrid[-1:1:n * 1j, -1:1:n * 1j]
    inside = xx ** 2 + yy ** 2 < 1
    px, py = cx + r * xx, cy + r * yy
    vis = inside & (px >= 0) & (px < w) & (py >= 0) & (py < h)
    return vis.sum() / inside.sum()


def case(i, layout, cut_side, fraction, exposure, earthshine, seed):
    rng = np.random.default_rng(seed)
    w, h = 900, 700
    if layout == 'two':
        r = h / (2 * 0.80)                       # 0.20 R cut at top and bottom
        cx, cy = w / 2 + rng.uniform(-30, 30), h / 2
        cut_dir = math.radians(90.0)             # +y (and -y)
    else:
        r = 0.36 * min(w, h)
        cut_dir = math.radians(float(rng.choice([0.0, 90.0, 180.0, 270.0])))
        d = r - 0.30 * r                         # centre distance from the cut edge
        cx = d if cut_dir == math.pi else (w - d if cut_dir == 0 else w / 2 + rng.uniform(-40, 40))
        cy = d if abs(cut_dir - 1.5 * math.pi) < 1e-6 else (
            h - d if abs(cut_dir - 0.5 * math.pi) < 1e-6 else h / 2 + rng.uniform(-30, 30))
    # Bright limb relative to the cut direction.
    offset = dict(lit=0.0, dark=180.0, horns=90.0)[cut_side] + rng.uniform(-25, 25)
    bright = math.degrees(cut_dir) + offset
    kw = dict(width=w, height=h, cx=cx, cy=cy, r=r, fraction=fraction,
              bright_angle_deg=bright, peak_adu=EXPOSURE[exposure] * rng.uniform(0.85, 1.2),
              earthshine=earthshine, seed=seed, stars=int(rng.integers(0, 8)),
              halo_fraction=float(rng.uniform(0.005, 0.04)),
              seeing_sigma=float(rng.uniform(0.8, 2.5)))
    return kw


def scenarios(count=48, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(count):
        layout = ('one', 'two')[i % 2]
        cut_side = ('lit', 'dark', 'horns')[(i // 2) % 3]
        fraction = float(rng.choice([0.15, 0.3, 0.5, 0.7, 0.9]))
        exposure = str(rng.choice(['low', 'normal', 'clipped', 'heavy'], p=[.15, .4, .3, .15]))
        earth = float(rng.choice([0.0, 0.03], p=[.5, .5]))
        kw = case(i, layout, cut_side, fraction, exposure, earth, seed * 1000 + i)
        kw['_tag'] = f'{layout}/{cut_side}/f{fraction:.2f}/{exposure}/es{earth:g}'
        out.append(kw)
    return out


def run(count=48, seed=0, detector='robust', verbose=False):
    det = bg.DETECTORS[detector]
    rows = []
    for kw in scenarios(count, seed):
        tag = kw.pop('_tag')
        frame, truth = sm.render(**kw)
        vis = visible_fraction(kw['cx'], kw['cy'], kw['r'], kw['width'], kw['height'])
        d = det(frame, truth, kw['fraction'])
        s = bg.score(frame, truth, d)
        s['tag'], s['visible'] = tag, vis
        rows.append(s)
        if verbose:
            print(f"{tag:36s} vis {vis:.2f} found {s['found']!s:5} "
                  f"c_err {s.get('center_err', np.nan) * 100:5.2f}%R r_err {s.get('radius_err', np.nan) * 100:+5.2f}% "
                  f"boundary {s.get('boundary')} leak {s.get('mask_leak_main_px', '-')}")
    found = [r for r in rows if r['found']]
    good = [r for r in found if r['center_err'] < 0.02 and abs(r['radius_err']) < 0.02]
    wrong = [r for r in found if r['center_err'] >= 0.05 or abs(r['radius_err']) >= 0.05]
    bnd = [r for r in rows if r.get('boundary')]
    leaks = [r for r in bnd if r.get('mask_leak_main_px', 0) > 0]
    vis = np.array([r['visible'] for r in rows])
    print(f"{detector}: {len(rows)} cropped frames (visible {vis.min():.2f}-{vis.max():.2f}); "
          f"circle found {len(found)}, accurate (<2% R) {len(good)}, WRONG (>=5% R) {len(wrong)}; "
          f"boundary accepted {len(bnd)}, main-lit mask leaks {len(leaks)}")
    if found:
        ce = np.array([r['center_err'] for r in found]) * 100
        print(f"   centre error median {np.median(ce):.2f}% R, max {ce.max():.2f}% R")
    for r in rows:
        if not r['found'] or r in wrong:
            print('   miss/wrong:', r['tag'], 'found' if r['found'] else 'not found',
                  f"{r.get('center_err', np.nan) * 100:.1f}%R")
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--count', type=int, default=48)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--detector', default='robust')
    ap.add_argument('--verbose', action='store_true')
    a = ap.parse_args()
    run(a.count, a.seed, a.detector, a.verbose)
