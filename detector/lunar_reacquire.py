# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Re-acquire the Moon after the locked centre has been held/lost (v3.28).

Failure seen at the telescope: tracking drift outran the guide corrections,
the TrustedCenterGuard refused a measurement 62 px from its approved anchor,
and nothing ever searched for the Moon again - a held centre also stops
guiding, so the drift could never be corrected.

This module finds the Moon anywhere in the frame, with the KNOWN locked
radius, using two independent methods:

* a whole-frame fixed-radius limb fit (robust_geometry; gradient-polarity
  RANSAC, saturation-aware), and
* registration of the current frame against the last frame whose centre was
  confirmed at the same camera settings (exposure_ladder.register).

When both are available they must agree (max(4 px, 1.5 % R)), on 2
consecutive attempts.  With only one available, 3 consecutive attempts must
agree with each other along a smooth drift line.  Conflicting answers reset
the count.  The result only RE-ANCHORS the trusted centre; the normal locked
trackers must then confirm it on fresh frames before guiding or flash
monitoring use it.
"""
from __future__ import annotations

import math

import numpy as np


def _limb_center(frame, radius):
    from robust_geometry import detect_lunar_geometry
    res = detect_lunar_geometry(frame, expected_radius=radius, fit_terminator_model=False,
                                check_containment=False)
    if not res or not res.get('circle') or not res.get('circle_ok'):
        return None
    cx, cy, rr = res['circle']
    if abs(rr - radius) > max(4.0, 0.04 * radius):
        return None
    if res.get('limb_coverage_deg', 0) < 100:
        return None
    return (float(cx), float(cy))


def _registered_center(frame, radius, reference, guess_center=None):
    from exposure_ladder import register
    ref_frame = reference['frame']
    ref_c = tuple(map(float, reference['center']))
    if np.asarray(ref_frame).shape != np.asarray(frame).shape:
        return None, 0.0
    guess = (0.0, 0.0) if guess_center is None else (guess_center[0] - ref_c[0],
                                                     guess_center[1] - ref_c[1])
    reg = register(ref_frame, ref_c, frame, radius, guess=guess, ratio_hint=1.0,
                   max_shift_frac=0.6)
    if not reg.ok or reg.ncc < 0.6:
        return None, reg.ncc
    if math.isfinite(reg.ratio) and not (0.5 < reg.ratio < 2.0):
        return None, reg.ncc      # brightness changed: settings or clouds
    return (ref_c[0] + reg.shift[0], ref_c[1] + reg.shift[1]), reg.ncc


class MoonReacquirer:
    """Accumulates independent whole-frame detections until they agree."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.attempts = []          # (t, center, strength)
        self.last_note = ''

    def attempt(self, frame, radius, frame_time, reference=None):
        """Return (center or None, note).  ``center`` is ROI-local."""
        r = float(radius)
        tol = max(4.0, 0.015 * r)
        limb_c = _limb_center(frame, r)
        reg_c, ncc = (None, 0.0)
        if reference is not None:
            reg_c, ncc = _registered_center(frame, r, reference, limb_c)
            if reg_c is None and limb_c is not None:
                # second try: search around the reference position itself
                reg_c, ncc = _registered_center(frame, r, reference, None)
        if limb_c is not None and reg_c is not None:
            if math.dist(limb_c, reg_c) > tol:
                self.attempts.clear()
                self.last_note = ('limb fit and registration disagree by %.1f px'
                                  % math.dist(limb_c, reg_c))
                return None, self.last_note
            # Registration is relative to a frame whose centre was confirmed
            # by the same trackers that will take over: use it.
            center, strength = reg_c, 2
        elif limb_c is not None:
            center, strength = limb_c, 1
        elif reg_c is not None:
            center, strength = reg_c, 1
        else:
            self.attempts.clear()
            self.last_note = 'Moon not found in the frame'
            return None, self.last_note
        t = float(frame_time)
        # Keep only recent, mutually consistent attempts (smooth drift).
        self.attempts = [a for a in self.attempts if t - a[0] <= 15.0]
        self.attempts.append((t, center, strength))
        if not self._consistent(tol):
            self.attempts = self.attempts[-1:]
        need = 2 if all(a[2] == 2 for a in self.attempts[-2:]) else 3
        if len(self.attempts) >= need:
            note = ('re-acquired by %s' %
                    ('limb fit + registration' if strength == 2 else
                     'limb fit' if limb_c is not None else 'registration'))
            self.reset()
            self.last_note = note
            return center, note
        self.last_note = 're-acquiring Moon (%d/%d consistent detections)' % (
            len(self.attempts), need)
        return None, self.last_note

    def _consistent(self, tol):
        if len(self.attempts) < 2:
            return True
        ts = np.array([a[0] for a in self.attempts])
        xy = np.array([a[1] for a in self.attempts], float)
        if len(self.attempts) == 2 or np.ptp(ts) <= 0:
            return float(np.hypot(*(xy[-1] - xy[-2]))) <= tol + 2.0 * max(0.0, ts[-1] - ts[-2])
        A = np.column_stack((ts - ts.mean(), np.ones_like(ts)))
        res = []
        for k in range(2):
            coef, *_ = np.linalg.lstsq(A, xy[:, k], rcond=None)
            res.append(xy[:, k] - A @ coef)
        return float(np.sqrt(np.mean(np.square(res)))) <= 0.5 * tol
