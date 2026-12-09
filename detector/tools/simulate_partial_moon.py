# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Locked tracking when part of the Moon is outside the field of view.

Runs the real MoonDetectionThread (geometry lock, trusted-centre guard,
limb trackers, saturated-rim registration, re-acquisition) through
tools/simulate_lost_moon.run on scenes whose disk is cut by the frame edge,
with drift, a slightly clipped bright limb, glare and a 30 s cloud gap.

    python tools/simulate_partial_moon.py [--seconds 240]
"""
import argparse
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import simulate_lost_moon as slm   # noqa: E402

# name: (scene overrides, drift px/s)
SCENARIOS = {
    'full disk (reference)': (dict(), (0.45, -0.2)),
    'right edge cut 0.30 R, horns side': (dict(cx=700 - 0.70 * 230), (0.0, 0.25)),
    'right edge cut 0.30 R, sunlit limb': (dict(cx=700 - 0.70 * 230, bright_angle_deg=10), (0.0, 0.25)),
    'right edge cut 0.30 R, dark limb': (dict(cx=700 - 0.70 * 230, bright_angle_deg=190,
                                              earthshine=0.004), (0.0, 0.25)),
    'cut grows 0.20 R -> 0.46 R (sunlit limb)': (dict(cx=700 - 0.80 * 230, bright_angle_deg=10),
                                                  (0.25, 0.0)),
    'Moon taller than frame, 0.20 R top+bottom': (dict(width=900, height=600, r=375, cx=450,
                                                       cy=300), (0.4, 0.0)),
}


def main(seconds=240.0, names=None):
    rows = []
    for name, (kw, drift) in SCENARIOS.items():
        if names and not any(n in name for n in names):
            continue
        print('==', name)
        det, results = slm.run(seconds, reacquire=True, drift=drift, scene_kw=kw)
        rows.append((name, det, results))
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seconds', type=float, default=240)
    ap.add_argument('--only', nargs='*')
    a = ap.parse_args()
    main(a.seconds, a.only)
