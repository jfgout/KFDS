# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Fingerprint each stage of the Moon geometry fit on one synthetic frame, to
find where two computers (e.g. Windows and Linux) start to disagree.

    python tools/diagnose_platform.py > diagnose_<computer>.txt

Uses the frame of tests/test_partial_moon_and_jumps_v328.py (Moon half lit,
cut off on the lit side). Prints versions, then per stage a short checksum and
key numbers. Compare two outputs line by line: the first differing line is
where the platforms diverge.
"""
from __future__ import annotations

import hashlib
import math
import platform
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import qt_stub  # noqa: E402
qt_stub.install(force=True)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402


def fp(a):
    a = np.ascontiguousarray(a)
    return f'{hashlib.md5(a.tobytes()).hexdigest()[:10]} {a.dtype} {a.shape} sum={float(a.astype(np.float64).sum()):.6g}'


def main():
    print('python', sys.version.split()[0], platform.system(), platform.machine())
    print('numpy', np.__version__, '| opencv', cv2.__version__, '| scipy', scipy.__version__)
    print('cv2 threads', cv2.getNumThreads(), '| optimized', cv2.useOptimized())
    print('numpy default int', np.dtype(int), '| intp', np.dtype(np.intp))
    import benchmark_cropped as bc
    import synthetic_moon as sm
    import robust_geometry as rg
    kw = bc.case(0, 'one', 'lit', 0.5, 'normal', 0.0, 11)
    print('case', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in sorted(kw.items())})
    frame, truth = sm.render(**kw)
    print('frame', fp(frame))
    print('truth circle', tuple(round(float(v), 3) for v in truth.circle))

    # OpenCV primitives on this frame
    f8 = rg._to_uint8(frame)
    print('to_uint8', fp(f8))
    blur = cv2.GaussianBlur(f8.astype(np.float32), (0, 0), 1.0)
    print('GaussianBlur', fp(blur))
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    print('Sobel', fp(gx))
    dx = cv2.Sobel(f8, cv2.CV_16S, 1, 0, ksize=3)
    dy = cv2.Sobel(f8, cv2.CV_16S, 0, 1, ksize=3)
    print('Canny(dx,dy)', fp(cv2.Canny(dx, dy, 20, 60, L2gradient=True)))
    print('resize', fp(cv2.resize(f8, (f8.shape[1] // 2, f8.shape[0] // 2), interpolation=cv2.INTER_AREA)))
    print('connectedComponents', fp(cv2.connectedComponentsWithStats((f8 > 100).astype(np.uint8), 8)[2]))
    print('rng', np.random.default_rng(7).integers(0, 1000, 5).tolist(), np.random.default_rng(7).random(2).round(12).tolist())

    # the fit, stage by stage
    rec = {}
    for name in ('_downsample', '_noise_and_sky', '_edge_points', '_bright_points', '_score_hypotheses',
                 'fit_limb_circle', 'fit_terminator', '_lit_limb_visible_fraction', '_disk_visible_fraction'):
        orig = getattr(rg, name)

        def wrap(*a, _orig=orig, _name=name, **k):
            out = _orig(*a, **k)
            rec.setdefault(_name, []).append(out)
            return out
        setattr(rg, name, wrap)
    res = rg.detect_lunar_geometry(frame, illuminated_fraction=0.5, margin_frac=0.03)

    def show(name, out):
        if isinstance(out, np.ndarray):
            return fp(out)
        if isinstance(out, tuple):
            return ' | '.join(show(name, o) for o in out)
        if isinstance(out, dict):
            keys = [k for k in out if not isinstance(out[k], (list, np.ndarray)) or k == 'circle']
            return ', '.join(f'{k}={round(out[k], 4) if isinstance(out[k], float) else out[k]}' for k in keys[:14])
        if isinstance(out, float):
            return f'{out:.6g}'
        return str(out)[:200]
    for name, outs in rec.items():
        for i, out in enumerate(outs[:3]):
            print(f'{name}[{i}]', show(name, out))
    print('RESULT circle_ok', res.get('circle_ok'), '| boundary_ok', res.get('boundary_ok'),
          '| circle', tuple(round(float(v), 2) for v in (res.get('circle') or ())))
    print('RESULT status', res.get('status'))
    cx, cy, r = truth.circle
    if res.get('circle'):
        print('RESULT centre error px', round(math.dist(res['circle'][:2], (cx, cy)), 3))


if __name__ == '__main__':
    main()
