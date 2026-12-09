# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Carry the true lunar geometry from an unsaturated reference to science exposure.

Why
---
At science exposure the illuminated limb is buried in saturation and glare,
so the true lunar circle cannot be measured there.  It *can* be measured at a
low exposure.  This module transfers that measurement upward, and then keeps
the position at science exposure, using only two assumptions:

1. **Linearity** (holds for any optics): scattered light, ghosts and the Moon
   itself all scale with exposure x gain, and the sensor is linear until it
   clips.  A frame at 1.6x the brightness is predicted by
   ``clip(black + ratio * (previous - black))`` - including ghosts and glare -
   as long as nothing moved.  The ratio is *measured* from unsaturated pixels,
   so the camera's gain law does not need to be known.
2. **Moon-attached structure**: only features that physically belong to the
   Moon are used for position (sharp saturated outline, earthshine limb and
   surface detail, sunlit peaks).  Smooth glare and defocused ghosts are
   removed by a high-pass filter and by a mask that follows the Moon.  Ghosts
   reflected through the optical axis move differently from the Moon; they
   are *not* assumed to move rigidly with it.

Steps of the exposure ladder are seconds apart, so neither the Moon nor the
ghosts move appreciably between them, and the predicted frame matches the
next one closely.  At science exposure the position is registered against a
FIXED template whose true centre came from the ladder (no random-walk
accumulation).  Wherever the earthshine limb is visible, an independent
fixed-radius limb fit referees the result; if the two disagree the tracker
reports it and the caller must hold the overlay.

Pure NumPy/OpenCV; no Qt.  Every result is a *measurement* for the existing
TrustedCenterGuard - it never moves the mount or approves geometry by itself.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

SAT = 250


def REFEREE_TOLERANCE(radius):
    """Max. distance between registration and independent limb fit (px)."""
    return max(4.0, 0.02 * float(radius))


# ---------------------------------------------------------------------------
# registration primitives
# ---------------------------------------------------------------------------
def black_level(img):
    return float(np.percentile(np.asarray(img)[::4, ::4], 0.5))


def _moon_features(img, black, radius_s, sigma_hp):
    """High-passed, log-compressed image: Moon-attached edges and texture.

    log() makes a brightness ratio an additive constant (removed by the
    high-pass), so features do not depend on exposure/gain or transparency;
    the high-pass removes smooth glare, veiling light and defocused ghosts.
    """
    f = np.log1p(np.maximum(img.astype(np.float32) - black, 0.0))
    hp = f - cv2.GaussianBlur(f, (0, 0), sigma_hp)
    gx = cv2.Sobel(hp, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(hp, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def _disk_window(size, radius, inner=0.0, outer=1.08):
    """Soft mask: lunar disk + a thin band outside the limb (window coords)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    c = (size - 1) / 2.0
    d = np.hypot(xx - c, yy - c) / max(radius, 1e-6)
    m = np.clip((outer - d) / 0.04, 0, 1) * np.clip((d - inner) / 0.04 + 1, 0, 1)
    return m.astype(np.float32)


def _crop(img, center, size):
    return cv2.getRectSubPix(img, (size, size), (float(center[0]), float(center[1])))


@dataclass
class Registration:
    ok: bool
    shift: tuple = (0.0, 0.0)          # full-resolution pixels, cur - ref
    ratio: float = float('nan')        # measured brightness ratio cur/ref
    response: float = 0.0              # phase-correlation peak
    ncc: float = 0.0                   # feature correlation after alignment
    reason: str = ''


def register(ref, ref_center, cur, radius, guess=(0.0, 0.0), ratio_hint=None,
             max_shift_frac=0.25, work_px=320):
    """Translation of the Moon from ``ref`` to ``cur`` (8-bit frames).

    ``ref_center`` is the (true) lunar centre in ``ref``; ``guess`` a prior
    shift.  The analysis window (2.5 R square, downsampled to ``work_px``)
    follows the Moon in each frame, so static artefacts are not dragged along
    and ghosts outside ~1.08 R are ignored.
    """
    ref = np.asarray(ref)
    cur = np.asarray(cur)
    if ref.shape != cur.shape or ref.ndim != 2:
        return Registration(False, reason='frame shape mismatch')
    r = float(radius)
    scale = min(1.0, work_px / (2.5 * r))
    size = int(round(2.5 * r * scale)) | 1
    small_r = r * scale
    ref_s = cv2.resize(ref, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else ref
    cur_s = cv2.resize(cur, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else cur

    def to_s(p):
        return ((p[0] + 0.5) * scale - 0.5, (p[1] + 0.5) * scale - 0.5)
    b_ref = black_level(ref_s)
    b_cur = black_level(cur_s)
    sigma_hp = max(2.0, 0.05 * small_r)
    mask = _disk_window(size, small_r)
    hann = cv2.createHanningWindow((size, size), cv2.CV_32F)
    weight = mask * hann
    c_ref = to_s(ref_center)
    F_cur_full = _moon_features(cur_s, b_cur, small_r, sigma_hp)

    def align(ref_img, shift, passes=3):
        F_ref = _crop(_moon_features(ref_img, b_ref, small_r, sigma_hp), c_ref, size) * weight
        response = 0.0
        for _ in range(passes):
            # The cur window is re-centred on the updated Moon position.
            c_cur = (c_ref[0] + shift[0], c_ref[1] + shift[1])
            F_cur = _crop(F_cur_full, c_cur, size) * weight
            (dx, dy), response = cv2.phaseCorrelate(F_ref, F_cur)
            if not np.isfinite((dx, dy, response)).all():
                return None, 0.0, F_ref
            shift = shift + (dx, dy)
            if math.hypot(dx, dy) < 0.05:
                break
        return shift, response, F_ref

    def measure_ratio(shift):
        # Linear brightness ratio from pixels unclipped in BOTH frames
        # (disk, glare and ghosts all scale the same way).
        c_cur = (c_ref[0] + shift[0], c_ref[1] + shift[1])
        A = _crop(ref_s.astype(np.float32), c_ref, size)
        B = _crop(cur_s.astype(np.float32), c_cur, size)
        sel = (A > b_ref + 12) & (B > b_cur + 12) & (A < SAT) & (B < SAT)
        if np.count_nonzero(sel) > 200:
            return float(np.median((B[sel] - b_cur) / (A[sel] - b_ref)))
        return float(ratio_hint) if ratio_hint else float('nan')

    # Stage 1: exposure-invariant features of the reference itself.
    shift, response, F_ref = align(ref_s, np.array(guess, float) * scale)
    if shift is None:
        return Registration(False, reason='registration failed')
    ratio = measure_ratio(shift)
    # Stage 2: LINEAR PREDICTION of the current frame from the reference -
    # previous x ratio, clipped like the sensor.  New clipping contours of
    # disk, glare and ghosts then appear in both images.
    if math.isfinite(ratio) and ratio > 0 and abs(math.log(ratio)) > 0.03:
        pred = np.clip(b_cur + ratio * (ref_s.astype(np.float32) - b_ref), 0, 255)
        s2, resp2, F_pred = align(pred, shift.copy())
        if s2 is not None:
            shift, response, F_ref = s2, resp2, F_pred
            ratio = measure_ratio(shift)
    full_shift = shift / scale
    if math.hypot(*full_shift) > max_shift_frac * r:
        return Registration(False, tuple(full_shift), response=response,
                            reason='shift larger than plausible drift')
    c_cur = (c_ref[0] + shift[0], c_ref[1] + shift[1])
    F_cur = _crop(F_cur_full, c_cur, size) * weight
    a = F_ref[weight > 0.2].ravel()
    bb = F_cur[weight > 0.2].ravel()
    ncc = float(np.corrcoef(a, bb)[0, 1]) if a.size > 50 and a.std() > 0 and bb.std() > 0 else 0.0
    ok = response > 0.04 and ncc > 0.55
    return Registration(bool(ok), (float(full_shift[0]), float(full_shift[1])), ratio,
                        float(response), ncc, '' if ok else
                        f'weak match (response {response:.3f}, ncc {ncc:.2f})')


def independent_limb_center(frame, radius, prior_center, tolerance=None):
    """Fixed-radius limb fit (earthshine/dark limb when visible).

    Returns (center, strength): strength 'strong' when the fit is carried by
    unsaturated limb points (unbiased), 'weak' when mostly clipped limb points
    were used (bloom bias possible), or (None, None).  A weak referee may
    CONFIRM a position but must not overrule the registration chain: in
    simulations it degraded to 6-19 px errors where the chain stayed < 2 px.
    """
    from robust_geometry import detect_lunar_geometry
    # Silhouette containment is OFF: with the radius known, a terminator arc
    # cannot pose as the limb, and saturated glare beyond the limb would
    # otherwise veto the true circle.
    res = detect_lunar_geometry(frame, prior_circle=(prior_center[0], prior_center[1], radius),
                                expected_radius=radius, fit_terminator_model=False,
                                check_containment=False)
    if not res or not res.get('circle') or not res.get('circle_ok'):
        return None, None
    cx, cy, rr = res['circle']
    # Only an UNSATURATED limb (earthshine / dim horns) is unbiased.  A fit
    # carried by clipped, bloomed limb points alone is not a referee.
    sat = float(res.get('saturated_limb_fraction') or 0.0)
    if sat > 0.6 and res.get('bloom_offset_px') is None:
        return None, None
    if abs(rr - radius) > max(3.0, 0.03 * radius):
        return None, None
    return (float(cx), float(cy)), ('strong' if sat <= 0.3 else 'weak')


def apparent_rim_offset(frame, center, radius, bright_angle=None):
    """Median distance (px) of the saturated/glare outline beyond the true limb.

    Diagnostic of how glare grows with exposure; measured along rays where
    the frame is clipped just inside the limb.
    """
    img = np.asarray(frame, np.float32)
    h, w = img.shape
    cx, cy = center
    r = float(radius)
    offsets = []
    for a in np.linspace(0, 2 * np.pi, 180, endpoint=False):
        dx, dy = math.cos(a), math.sin(a)
        rr = np.linspace(0.9 * r, 1.6 * r, 140)
        xs = cx + rr * dx
        ys = cy + rr * dy
        ok = (xs >= 0) & (xs < w - 1) & (ys >= 0) & (ys < h - 1)
        if ok.sum() < 100:
            continue
        prof = cv2.remap(img, xs[ok].astype(np.float32).reshape(1, -1),
                         ys[ok].astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR).ravel()
        if prof[0] < SAT:
            continue
        below = np.flatnonzero(prof < SAT)
        if below.size:
            offsets.append(float(rr[ok][below[0]] - r))
    return float(np.median(offsets)) if len(offsets) >= 8 else None


# ---------------------------------------------------------------------------
# exposure ladder
# ---------------------------------------------------------------------------
@dataclass
class RampStep:
    settings: dict
    center: tuple
    shift: tuple
    ratio: float
    ncc: float
    response: float
    saturated_fraction: float
    rim_offset_px: float | None
    limb_check: tuple | None          # independent centre, if available
    limb_agrees: bool | None
    limb_strength: str | None = None


class ExposureRamp:
    """Step camera settings from a verified reference to a science target.

    Exposure is stepped first (exactly linear), then gain, each step limited
    to ``max_step`` in brightness.  The gain law is learned from the measured
    brightness ratios.  The caller applies ``next_settings()``, waits for a
    frame captured with those settings, and passes it to ``observe()``.
    """

    def __init__(self, reference_frame, reference_center, radius, start, target,
                 exposure_limits=(32, 2_000_000), gain_limits=(0, 1000), max_step=1.8,
                 max_failures=4, check_limb=True):
        self.radius = float(radius)
        self.prev = np.asarray(reference_frame).copy()
        self.center = tuple(map(float, reference_center))
        self.applied = dict(exposure_us=int(start['exposure_us']), gain=int(start['gain']))
        self.target = dict(exposure_us=int(target['exposure_us']), gain=int(target['gain']))
        self.exp_limits = exposure_limits
        self.gain_limits = gain_limits
        self.max_step = float(max_step)
        self.max_failures = int(max_failures)
        self.check_limb = bool(check_limb)
        self.gain_units_per_ln = None     # learned
        self.expected = None
        self.failures = 0
        self.steps: list[RampStep] = []
        self.status = 'ready'
        self.reason = ''
        self.started = time.monotonic()
        # First observation re-measures the start position at start settings
        # (the reference frame may be a few seconds old).
        self._pending_start_check = True

    # -- planning -----------------------------------------------------------
    def _next_exposure(self, cur, tgt):
        if cur == tgt:
            return cur
        if tgt > cur:
            return int(min(tgt, round(cur * self.max_step)))
        return int(max(tgt, round(cur / self.max_step)))

    def _next_gain(self, cur, tgt):
        if cur == tgt:
            return cur
        units = (self.gain_units_per_ln * math.log(self.max_step)
                 if self.gain_units_per_ln else 20)
        units = max(1, int(units))
        return int(min(tgt, cur + units) if tgt > cur else max(tgt, cur - units))

    def next_settings(self):
        if self.status in ('done', 'failed'):
            return None
        if self._pending_start_check:
            self.expected = dict(self.applied)
            return dict(self.expected)
        if self.applied == self.target:
            self.status = 'done'
            return None
        exp = self._next_exposure(self.applied['exposure_us'], self.target['exposure_us'])
        gain = self.applied['gain']
        if exp == self.applied['exposure_us']:
            gain = self._next_gain(self.applied['gain'], self.target['gain'])
        self.expected = dict(exposure_us=int(exp), gain=int(gain))
        self.status = 'stepping'
        return dict(self.expected)

    # -- measurement ----------------------------------------------------------
    def observe(self, frame, settings):
        """Register one frame captured with ``self.expected``.

        Returns 'ok', 'retry' (bad frame; try the next one), 'done',
        or 'failed'.  On 'failed' ``self.reason`` explains why.
        """
        if self.expected is None:
            return 'retry'
        if (int(settings.get('exposure_us', -1)) != self.expected['exposure_us'] or
                int(settings.get('gain', -1)) != self.expected['gain']):
            return 'retry'
        frame = np.asarray(frame)
        prev_settings = dict(self.applied)
        exp_ratio = self.expected['exposure_us'] / max(1, prev_settings['exposure_us'])
        reg = register(self.prev, self.center, frame, self.radius, ratio_hint=exp_ratio)
        if not reg.ok:
            self.failures += 1
            if self.failures >= self.max_failures:
                self.status = 'failed'
                self.reason = f'lost the Moon between exposure steps: {reg.reason}'
                return 'failed'
            return 'retry'
        self.failures = 0
        new_center = (self.center[0] + reg.shift[0], self.center[1] + reg.shift[1])
        # Learn the gain law from a pure gain step.
        dg = self.expected['gain'] - prev_settings['gain']
        if dg and math.isfinite(reg.ratio) and reg.ratio > 0:
            ln_gain = math.log(reg.ratio) - math.log(exp_ratio)
            if abs(ln_gain) > 0.05:
                self.gain_units_per_ln = abs(dg / ln_gain)
        limb_center, strength, agrees = None, None, None
        if self.check_limb:
            limb_center, strength = independent_limb_center(frame, self.radius, new_center)
            if strength:
                agrees = math.dist(limb_center, new_center) <= REFEREE_TOLERANCE(self.radius)
        sat = float(np.mean(frame[::4, ::4] >= SAT))
        self.steps.append(RampStep(dict(self.expected), new_center, reg.shift, reg.ratio,
                                   reg.ncc, reg.response, sat,
                                   apparent_rim_offset(frame, new_center, self.radius),
                                   limb_center, agrees, strength))
        if agrees is False and strength == 'strong' and sat < 0.02:
            # Unsaturated frame and the limb fit disagrees: something is wrong.
            self.status = 'failed'
            self.reason = 'registered centre disagrees with an unsaturated limb fit'
            return 'failed'
        self.center = new_center
        self.prev = frame.copy()
        self.applied = dict(self.expected)
        self._pending_start_check = False
        if self.applied == self.target:
            self.status = 'done'
            return 'done'
        return 'ok'

    def certified(self):
        """True when the limb referee agreed on at least one ladder step and
        no STRONG (unsaturated-limb) referee disagreed afterwards."""
        ok = False
        for s in self.steps:
            if s.limb_agrees is True:
                ok = True
            elif s.limb_agrees is False and s.limb_strength == 'strong':
                ok = False
        return ok

    def log(self):
        return [dict(exposure_us=s.settings['exposure_us'], gain=s.settings['gain'],
                     center=[round(v, 2) for v in s.center],
                     shift=[round(v, 2) for v in s.shift],
                     brightness_ratio=None if not math.isfinite(s.ratio) else round(s.ratio, 3),
                     feature_correlation=round(s.ncc, 3), response=round(s.response, 3),
                     saturated_fraction=round(s.saturated_fraction, 4),
                     glare_outline_beyond_limb_px=(None if s.rim_offset_px is None
                                                   else round(s.rim_offset_px, 1)),
                     independent_limb_center=(None if s.limb_check is None
                                              else [round(v, 2) for v in s.limb_check]),
                     independent_limb_agrees=s.limb_agrees,
                     independent_limb_strength=s.limb_strength)
                for s in self.steps]


# ---------------------------------------------------------------------------
# position at science exposure
# ---------------------------------------------------------------------------
@dataclass
class TrackMeasurement:
    center: tuple
    ncc: float
    response: float
    ratio: float
    independent: bool | None       # True agree / False disagree / None unavailable
    independent_center: tuple | None
    verified: bool                 # safe to follow (see SciencePositionTracker)
    reason: str = ''


class SciencePositionTracker:
    """Moon position at a fixed science exposure, against a fixed template.

    The template's true centre comes from the exposure ladder.  Each frame is
    registered to the template (not to the previous frame), so errors do not
    accumulate.  A measurement is ``verified`` when either the independent
    limb fit agrees, or - if no limb is measurable - several consecutive
    measurements agree with each other and the match quality is high.  Any
    independent disagreement blocks verification until it clears.

    The template is refreshed (re-centred on the current frame) after large
    drift or a long time, only from a verified measurement.

    Self-consistency cannot reveal a template whose centre is wrong, so the
    consistency-only path requires a *certified* template: certified by the
    limb referee on the exposure ladder (``certified=True``) or later during
    tracking.  Any referee disagreement revokes certification until the
    referee agrees again.
    """

    def __init__(self, template, template_center, radius, settings, roi,
                 refresh_after_s=600.0, refresh_after_frac=0.06, min_ncc=0.6,
                 certified=False):
        self.template = np.asarray(template).copy()
        self.template_center = tuple(map(float, template_center))
        self.radius = float(radius)
        self.settings = dict(exposure_us=int(settings['exposure_us']), gain=int(settings['gain']))
        self.roi = tuple(roi)
        self.template_time = None          # set from the first frame time
        self.refresh_after_s = float(refresh_after_s)
        self.refresh_after_frac = float(refresh_after_frac)
        self.min_ncc = float(min_ncc)
        self.last_center = self.template_center
        self.history = []                 # (t, center) of good registrations
        self.disagreements = 0
        self.refreshes = 0
        self.certified = bool(certified)
        self.last = None

    def matches(self, roi):
        return tuple(roi) == self.roi

    def measure(self, frame, frame_time=None, check_limb=True):
        t = time.monotonic() if frame_time is None else float(frame_time)
        if self.template_time is None:
            self.template_time = t
        frame = np.asarray(frame)
        if frame.shape != self.template.shape:
            return None
        guess = (self.last_center[0] - self.template_center[0],
                 self.last_center[1] - self.template_center[1])
        reg = register(self.template, self.template_center, frame, self.radius, guess=guess,
                       ratio_hint=1.0, max_shift_frac=0.3)
        if not reg.ok or reg.ncc < self.min_ncc:
            return TrackMeasurement(self.last_center, reg.ncc, reg.response, reg.ratio,
                                    None, None, False, reg.reason or 'weak match')
        # Same settings => brightness ratio ~1 (transparency may vary a bit).
        if math.isfinite(reg.ratio) and not (0.5 < reg.ratio < 2.0):
            return TrackMeasurement(self.last_center, reg.ncc, reg.response, reg.ratio,
                                    None, None, False, 'brightness changed: settings or clouds')
        c = (self.template_center[0] + reg.shift[0], self.template_center[1] + reg.shift[1])
        independent, ic = None, None
        if check_limb:
            ic, strength = independent_limb_center(frame, self.radius, c)
            if strength:
                # The referee catches GROSS errors (ghost lock, lost Moon);
                # both estimators carry ~1-2 px of independent error.
                agree = math.dist(ic, c) <= REFEREE_TOLERANCE(self.radius)
                # A weak (bloom-limited) referee may confirm, never overrule.
                independent = True if agree else (False if strength == 'strong' else None)
        self.history = [(tt, cc) for tt, cc in self.history if t - tt <= 30.0][-5:]
        self.history.append((t, c))
        if independent is False:
            self.disagreements += 1
            self.certified = False
        elif independent is True:
            self.disagreements = 0
            self.certified = True
        consistent = self._smooth_motion()
        verified = bool(self.disagreements == 0 and
                        (independent is True or
                         (independent is None and self.certified and consistent
                          and reg.ncc >= 0.75)))
        reason = ('independent limb agrees' if independent else
                  'independent limb DISAGREES - hold' if independent is False else
                  'consistent template registration' if verified else
                  'confirming on more frames')
        if not verified and independent is None and not self.certified:
            reason = 'template not certified by a limb fit yet'
        if verified:
            self.last_center = c
            self._maybe_refresh(frame, c, t)
        self.last = TrackMeasurement(c, reg.ncc, reg.response, reg.ratio, independent, ic,
                                     verified, reason)
        return self.last

    def _smooth_motion(self):
        """Last >=3 positions follow a straight drift line (telescope drift
        is smooth); registration glitches are not."""
        if len(self.history) < 3:
            return False
        ts = np.array([h[0] for h in self.history[-4:]])
        xy = np.array([h[1] for h in self.history[-4:]])
        if np.ptp(ts) <= 0:
            return False
        A = np.column_stack((ts - ts.mean(), np.ones_like(ts)))
        res = []
        for k in range(2):
            coef, *_ = np.linalg.lstsq(A, xy[:, k], rcond=None)
            res.append(xy[:, k] - A @ coef)
        rms = float(np.sqrt(np.mean(np.square(res))))
        return rms <= max(0.6, 0.003 * self.radius)

    def _maybe_refresh(self, frame, center, t):
        moved = math.dist(center, self.template_center) > self.refresh_after_frac * self.radius
        old = (t - self.template_time) > self.refresh_after_s
        if moved or old:
            self.template = frame.copy()
            self.template_center = center
            self.template_time = t
            self.refreshes += 1
            self.history.clear()
