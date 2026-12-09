# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Fail-closed guard against runaway center updates in locked lunar geometry.

A ring matcher may return a plausible but biased center, particularly when a
saturated halo replaces the physical limb. Do not recursively re-center its
search on each match. Keep the operator-approved reference, confirm every
change using a separate frame, and limit accumulated uncommanded displacement.

All centers are absolute SENSOR coordinates at the current bin factor. ROI
changes therefore do not change the reference coordinate system.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CenterDecision:
    accepted: bool
    center: tuple[float, float]
    reason: str


class TrustedCenterGuard:
    def __init__(self, center):
        self.guiding_deadband = None
        self.reanchor(center)

    def set_guiding_deadband(self, pixels):
        """Permit verified guiding drift to exceed the guide deadband.

        This never automatically reanchors the center or authorizes a mount
        pulse. Both multi-frame confirmation and the GUI's independent rim
        check are still required. The range is capped to protect from a
        drifting saturated halo.
        """
        if pixels is None:
            self.guiding_deadband = None
        else:
            value = float(pixels)
            if not math.isfinite(value) or value <= 0:
                raise ValueError('Guiding deadband must be positive')
            self.guiding_deadband = value

    def reanchor(self, center):
        xy = tuple(map(float, center))
        if len(xy) != 2 or not all(map(math.isfinite, xy)):
            raise ValueError('Invalid trusted lunar center')
        self.anchor = xy
        self.center = xy
        self.source = None
        self.pending = None
        self.last_frame_time = float('-inf')
        self.last_accept_time = None
        self.required_frames = 2
        self.motion_until = float('-inf')
        self.motion_pending = False
        self.motion_auto_commit = False
        self.calibration_mode = False

    def set_calibration_mode(self, enabled):
        self.calibration_mode = bool(enabled)

    def camera_settings_changed(self):
        """Never equate a halo/contrast change with an actual Moon translation."""
        self.pending = None
        self.required_frames = 3
        self.motion_until = float('-inf')
        self.motion_pending = False
        self.motion_auto_commit = False
        # Do NOT reset anchor/center; those are the approved physical geometry.

    def mount_pulse(self, now, duration_s=8.0, manual=False):
        """A deliberate mount movement can legitimately exceed the usual leash.

        Do not reanchor yet: only a fresh two-frame image measurement can do so.
        Existing mount response-direction checks remain mandatory for guiding.
        """
        self.pending = None
        self.required_frames = 2
        self.motion_until = float(now) + float(duration_s)
        self.motion_pending = True
        self.motion_auto_commit = bool(manual)

    def verify_mount_response(self):
        """Reanchor only after the GUI validates the actual pulse response."""
        if not self.motion_pending:
            return False
        self.anchor = self.center
        self.motion_pending = False
        self.motion_auto_commit = False
        self.motion_until = float('-inf')
        return True

    def cancel_mount_motion(self):
        """Fail closed if a commanded pulse errors or its outcome is uncertain."""
        self.motion_pending = False
        self.motion_auto_commit = False
        self.motion_until = float('-inf')
        self.pending = None

    def _measure_template(self, xy, t, r):
        """v3.28 science-template position (exposure_ladder.SciencePositionTracker).

        The tracker passes ONLY positions it has already verified: registered
        against a fixed template whose true centre was carried up the exposure
        ladder, and either confirmed by an unsaturated limb fit or certified
        and moving smoothly over several frames.  Such positions may follow
        slow telescope drift: the anchor moves with them, but each update is
        limited to a small step.  Commanded mount pulses keep the existing
        semantics (the anchor only moves once the GUI verifies the response).
        """
        commanded = self.motion_pending and t <= self.motion_until
        if commanded:
            step = max(50.0, 0.15*r) if self.calibration_mode else max(30.0, 0.065*r)
        else:
            step = max(6.0, 0.02*r)
            if self.guiding_deadband is not None:
                step = max(step, min(16.0, max(8.0, .04*r)))
        from_previous = math.dist(xy, self.center)
        if from_previous > step:
            self.pending = None
            return CenterDecision(False, self.center,
                                  'template position jumped %.1f px; holding' % from_previous)
        if self.source not in (None, 'template') and not commanded:
            # First template position after another source: it must agree
            # with the trusted centre (the template was seeded there).
            if from_previous > max(8.0, .025*r):
                self.pending = None
                return CenterDecision(False, self.center,
                                      'template position disagrees with trusted center')
        self.pending = None
        self.center = xy
        self.last_accept_time = t
        self.source = 'template'
        self.required_frames = 2
        if not self.motion_pending:
            self.anchor = xy          # follow verified slow drift
        elif commanded and self.motion_auto_commit:
            self.verify_mount_response()
        return CenterDecision(True, xy, 'template position verified')

    def measure(self, candidate, source, frame_time, radius):
        """Accept a center only after multiple consistent measurements.

        Ordinary uncommanded drift is bounded relative to the last approved
        anchor. During guiding the bounded search window must exceed the
        guider deadband; it never reanchors without a verified mount response.
        A camera-settings change cannot relax that bound. A deliberate
        mount pulse temporarily permits larger real movement, followed by a
        confirmed reanchor; missing/contradictory frames never update it.
        """
        t = float(frame_time)
        r = float(radius)
        if (not math.isfinite(t) or t <= self.last_frame_time or
                not math.isfinite(r) or r < 25):
            return CenterDecision(False, self.center, 'invalid frame timestamp or radius')
        self.last_frame_time = t
        if self.motion_pending and t > self.motion_until:
            # No successful confirmation arrived in time. Restore the strict
            # approved-reference bound, without adopting the latest candidate.
            self.cancel_mount_motion()
        try:
            xy = tuple(float(v) for v in candidate[:2])
        except (TypeError, ValueError, IndexError):
            return CenterDecision(False, self.center, 'invalid center measurement')
        if len(xy) != 2 or not all(map(math.isfinite, xy)):
            return CenterDecision(False, self.center, 'invalid center measurement')
        source = str(source)
        if source not in ('dark', 'bright', 'registered', 'template'):
            return CenterDecision(False, self.center, 'unknown limb source')
        if source == 'template':
            return self._measure_template(xy, t, r)
        # 2.0% of lunar radius is enough for small tracking errors, not for an
        # uncalibrated ~30-50px bias from the bright halo. It is a *leash* from
        # the human-approved position, not a per-frame threshold that creeps.
        commanded = self.motion_pending and t <= self.motion_until
        leash = max(9.0, 0.020*r)
        step = max(6.0, 0.012*r)
        # Registration can ALSO shift in response to seeing, glow, and clipped
        # crescent texture.  The old 7%-of-radius leash allowed a 20-40 px
        # drift of the overlay over several minutes, even without a mount
        # pulse.  Keep ordinary uncommanded movement within roughly one
        # guider deadband of the operator-approved center.  Verified physical
        # mount pulses can still use the larger bounds below and reanchor.
        if source == 'registered':
            leash = max(10.0, min(16.0, 0.038*r))
            step = max(11.0, min(13.0, 0.025*r))
        if self.guiding_deadband is not None:
            # Previously the detector froze at 9-16 px even though a 12 px
            # guider deadband REQUIRED >12 px of real drift before pulsing.
            # During active guiding, allow enough room for a correction to
            # start, but never permit an unlimited slow halo-induced walk.
            # A larger deadband cannot override the absolute 32 px cap.
            leash = max(leash, min(32.0, max(2.0*self.guiding_deadband+6.0, .075*r)))
            step = max(step, min(16.0, max(8.0, .04*r)))
        # v3.28: the per-step limit is relative to the last ACCEPTED centre.
        # Without a time allowance, a few rejected frames while the Moon keeps
        # drifting made the gap grow until it exceeded the step limit forever
        # (observed: "32 px step" with the Moon clearly visible).  Allow the
        # plausible drift since the last accepted frame (<= max(1 px/s,
        # 0.3 % R/s)); the leash from the approved anchor is unchanged.
        if self.last_accept_time is not None:
            gap = max(0.0, t - self.last_accept_time - 0.7)
            step = min(leash, step + min(gap, 30.0) * max(1.0, 0.003*r))
        if commanded:
            # The separately checked calibration response may exceed normal
            # drift bounds, especially after a reversal/backlash pulse.
            leash = max(60.0, 0.18*r) if self.calibration_mode else max(40.0, 0.085*r)
            step = max(50.0, 0.15*r) if self.calibration_mode else max(30.0, 0.065*r)
        from_anchor = math.dist(xy,self.anchor)
        from_previous = math.dist(xy,self.center)
        if from_anchor > leash or from_previous > step:
            self.pending = None
            return CenterDecision(False, self.center,
                                  'center held: %.1f px from approved center; %.1f px step; reacquire/verify before guiding' %
                                  (from_anchor, from_previous))
        # A source switch is precisely when saturated bright halo bias may
        # enter. Require the new source to agree especially closely with the
        # established, trusted physical center; never silently recalibrate a
        # source-specific positional offset into the lunar geometry.
        if self.source and source != self.source and not commanded:
            # Registration is anchored at the last approved physical center
            # after camera settings change, so tolerate the small genuine
            # displacement that occurred during the transition.
            switch_limit = max(8.0, .025*r) if source == 'registered' else max(4.0, .008*r)
            if from_previous > switch_limit:
                self.pending = None
                return CenterDecision(False, self.center,
                                      'limb-source offset disagrees with trusted center')
        # Once a source has been confirmed, a fresh frame that agrees with the
        # latest verified center within ordinary image jitter is safe to use
        # immediately. Requiring two frames even for an unchanged center
        # would otherwise mark every other detection stale, interrupting the
        # downstream flash search mask and mount calibration needlessly.
        if (self.source == source and self.required_frames == 2 and
                not self.motion_pending and
                math.dist(xy, self.center) <= max(2.5, 0.004*r)):
            self.pending = None
            self.last_accept_time = t
            return CenterDecision(True, self.center, 'stable %s limb confirmed' % source)
        p = self.pending
        tolerance = max(3.0, 0.006*r)
        if (p is None or p['source'] != source or
                t - p['time'] > 5.0 or
                math.dist(xy, p['center']) > tolerance):
            self.pending = dict(source=source, center=xy, time=t, count=1)
            return CenterDecision(False, self.center, 'confirming center on another frame')
        p['count'] += 1
        p['time'] = t
        # Average independent frames to reduce pixel-scale jitter.
        count = p['count']
        old = p['center']
        p['center'] = ((old[0]*(count-1)+xy[0])/count,
                       (old[1]*(count-1)+xy[1])/count)
        needed = max(self.required_frames, 3 if source != self.source and self.source else 2)
        if count < needed:
            return CenterDecision(False, self.center, 'confirming center on another frame')
        proposed = p['center']
        # Double-check the averaged result before committing.
        if (math.dist(proposed,self.anchor)>leash or
                math.dist(proposed,self.center)>step):
            self.pending = None
            return CenterDecision(False,self.center,'inconsistent center during confirmation')
        self.pending = None
        self.center = proposed
        self.source = source
        self.required_frames = 2
        self.last_accept_time = t
        if commanded and self.motion_auto_commit:
            # A user explicitly commanded a manual mount jog. Automated guide
            # pulses must await independent GUI-level direction/error checks.
            self.verify_mount_response()
        return CenterDecision(True, proposed, 'verified %s limb' % source)
