# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Confidence-gated dark/bright limb selection for an already locked Moon.

Only the CENTER can be updated. This module does not alter the radius, the
operator-approved terminator curve, or the mount state. It deliberately makes
new-source switches require two separate frames, and never certifies a manual
starting position without a fresh image measurement.
"""
from __future__ import annotations

import math
from moon_detection import measure_locked_dark_limb, measure_locked_bright_limb


class LockedLimbSelector:
    def __init__(self, dark_measure=measure_locked_dark_limb,
                 bright_measure=measure_locked_bright_limb,
                 dark_retry_seconds=2.2):
        self.dark_measure = dark_measure
        self.bright_measure = bright_measure
        self.dark_retry_seconds = float(dark_retry_seconds)
        self.mode = None  # None, 'dark', or 'bright'
        self.pending = None  # (mode, x, y, frame_time), first candidate
        self.last_dark_probe = float('-inf')

    def force_dark_retry(self):
        """Call after exposure/gain changes; no stale image is auto-certified."""
        self.last_dark_probe = float('-inf')
        self.pending = None

    @staticmethod
    def _near(a, b, radius):
        return math.hypot(a[0]-b[0], a[1]-b[1]) <= max(6.0, 0.020*radius)

    def _confirm_switch(self, source, candidate, circle, t):
        """Return True after the same source independently agrees twice."""
        p = self.pending
        if (p is not None and p[0] == source and
                t > p[3] and t - p[3] < 8.0 and
                self._near(candidate, (p[1], p[2]), circle[2])):
            self.mode = source
            self.pending = None
            return True
        self.pending = (source, float(candidate[0]), float(candidate[1]), t)
        return False

    def measure(self, frame, circle, frame_time, reference_angles=None,
                search_radius=16):
        """Return (x, y, confidence, angle_mask, source) or None.

        Dark limb has priority when track mode is dark or uninitialized. When
        bright fallback is active, a *periodic* dark retry may switch back only
        after two consistent dark measurements. If neither source is supported,
        return None so the caller marks geometry stale and pauses guiding.
        """
        radius = circle[2]
        t = float(frame_time)
        if self.mode == 'bright':
            bright = self.bright_measure(frame, circle, search_radius=search_radius)
            check_dark = (t - self.last_dark_probe >= self.dark_retry_seconds or
                          (self.pending is not None and self.pending[0] == 'dark') or
                          bright is None)
            dark = None
            if check_dark:
                self.last_dark_probe = t
                dark = self.dark_measure(frame, circle,
                                         reference_angles=None,
                                         search_radius=search_radius)
            if dark is not None and (bright is None or self._near(dark, bright, radius)):
                if self._confirm_switch('dark', dark, circle, t):
                    return (*dark, 'dark')
            elif bright is not None:
                self.pending = None
            if bright is not None:
                return (*bright, 'bright')
            return None

        # Dark selected (or no previously confirmed method): retry it every
        # frame until there is real evidence that it has become unreliable.
        dark = self.dark_measure(frame, circle, reference_angles=reference_angles,
                                 search_radius=search_radius)
        self.last_dark_probe = t
        if dark is not None:
            self.mode = 'dark'
            self.pending = None
            return (*dark, 'dark')
        bright = self.bright_measure(frame, circle, search_radius=search_radius)
        if bright is not None and self._confirm_switch('bright', bright, circle, t):
            return (*bright, 'bright')
        if bright is None:
            self.pending = None
        return None
