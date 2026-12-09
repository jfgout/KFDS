# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Measure true translation of a saturated rim without trusting its halo offset.

An outer-limb detector may consistently put the center several pixels away
from the physical lunar limb when the crescent is strongly saturated. A pair
of new-setting frames establishes that *fixed* offset while the operator's
locked center remains authoritative. Subsequent measurements update the
center only by the DIFFERENCE relative to the offset reference.

The GUI's TrustedCenterGuard and independent mount verifier still decide
whether a proposed movement is safe. No motor commands are issued here.
"""
from __future__ import annotations
import math

class RelativeBrightRim:
    def __init__(self):
        self.guiding_deadband = None
        self.reset()

    def set_guiding_deadband(self, pixels):
        self.guiding_deadband = None if pixels is None else float(pixels)

    def rebase_after_verified_pulse(self, approved_center, radius):
        """Rebase fixed halo offset after an independently checked mount pulse.

        Keep this operation on the detector thread, never the GUI thread.
        The last observed bright rim must have produced the verified center.
        """
        if (self.last_observed is None or self.last_candidate is None or
                self.baseline_physical is None):
            return False
        center = tuple(map(float,approved_center))
        if math.dist(center,self.last_candidate) > max(5.0, .018*float(radius)):
            return False
        self.baseline_physical = center
        self.baseline_apparent = self.last_observed
        self.last_candidate = center
        return True

    def reset(self):
        self.roi = None
        self.pending = None
        self.baseline_apparent = None
        self.baseline_physical = None
        self.last_time = float('-inf')
        self.last_observed = None
        self.last_candidate = None

    def measure(self, observed, trusted_center, roi, timestamp, radius):
        """Return translated physical (x,y) or None (awaiting second frame)."""
        if observed is None:
            return None
        x,y = map(float,observed[:2])
        anchor=tuple(map(float,trusted_center[:2]))
        roi=tuple(roi)
        t=float(timestamp)
        r=float(radius)
        if (not all(math.isfinite(v) for v in (x,y,*anchor,t,r))
                or r<25):
            return None
        if self.roi is not None and self.roi != roi:
            self.reset()
        self.roi=roi
        if self.baseline_apparent is None:
            # This is a HALO offset, not a physical shift. Do not certify the
            # first frame or accept an unrelated bright object elsewhere.
            if math.dist((x,y),anchor)>max(12.,.045*r):
                self.pending=None
                return None
            if (self.pending is not None and t>self.pending[2] and
                    t-self.pending[2]<8. and
                    math.dist((x,y),self.pending[:2])<=max(3.5,.009*r)):
                self.baseline_apparent=(.5*(self.pending[0]+x),
                                        .5*(self.pending[1]+y))
                self.baseline_physical=anchor
                self.pending=None
                self.last_time=t
                return anchor
            self.pending=(x,y,t)
            return None
        delta=(x-self.baseline_apparent[0],y-self.baseline_apparent[1])
        candidate=(self.baseline_physical[0]+delta[0],
                   self.baseline_physical[1]+delta[1])
        # No large unverified leaps. Calibration retains the separate wide
        # reacquisition path with post-pulse confirmation.
        permitted = max(12.,.035*r)
        if self.guiding_deadband is not None:
            # The earlier 3.5% radius cap was ~12 px on the user's image,
            # exactly equal to the guiding deadband, so a correction could
            # never start when the bright-rim fallback was in use.
            permitted = max(permitted, min(30., max(2*self.guiding_deadband+6.,.075*r)))
        if math.dist(candidate,anchor)>permitted:
            return None
        self.last_observed = (x,y)
        self.last_candidate = candidate
        self.last_time=t
        return candidate
