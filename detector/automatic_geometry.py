# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Camera-setting search and robust multi-frame Moon geometry acquisition.

This module has no Qt/SDK dependency so it can be unit tested on saved lunar
frames without a camera.  It intentionally does *not* alter the real-time
flash detector or the mount calibration algorithms.
"""
from __future__ import annotations

import math
import numpy as np
import cv2

from moon_detection import detect_moon, validate_search_boundary
from illumination_shape import fit_shape_boundary
from phase_geometry import (approximate_illumination_fraction,
                            fit_phase_constrained_boundary)


def exposure_schedule(min_us: int, max_us: int, cap_us: int = 120000):
    """Increasing exposure trials, covering short exposures for bright crescents."""
    low = max(1, int(min_us))
    high = min(int(max_us), int(cap_us))
    if high < low:
        high = low
    trial = [low]
    us = float(max(low, 125))
    while us <= high and len(trial) < 18:
        trial.append(int(round(us)))
        us *= 1.85
    trial.append(high)
    return sorted(set(max(low, min(high, x)) for x in trial))


def gain_schedule(min_gain: int, max_gain: int):
    """Use minimum gain first; introduce higher gains only if needed."""
    low, high = int(min_gain), int(max_gain)
    values = [low]
    # For ZWO cameras with a high-conversion-gain transition near 100, a second
    # level there may help underexposed images.  Non-ZWO implementations may
    # change this plan later; this remains a *camera unit*, not an e-/ADU gain.
    if high > low:
        values.extend([min(high, low + 100), min(high, low + 200)])
    return sorted(set(values))


def frame_brightness(frame):
    """Estimate lit-region saturation without needing prior lunar geometry.

    Use a sparse image sample and a robust threshold against the sky/glow. The
    fraction is relative to illuminated pixels, not the entire ROI, important
    for thin crescents.  This is a *heuristic*, not a physical saturation test.
    """
    if frame is None or frame.ndim != 2 or frame.size == 0:
        return dict(valid=False, saturated_fraction=0., illuminated_fraction=0.,
                    illuminated_p95=0., background=0.)
    h, w = frame.shape
    stride = max(1, int(math.ceil(max(h, w) / 750)))
    sample = np.asarray(frame[::stride, ::stride], dtype=np.uint8)
    sky = float(np.percentile(sample, 15))
    lit_threshold = min(210., max(45., sky + 45.))
    lit = sample > lit_threshold
    count = int(np.count_nonzero(lit))
    if count < max(32, int(sample.size * 0.002)):
        return dict(valid=False, saturated_fraction=0.,
                    illuminated_fraction=count / sample.size,
                    illuminated_p95=float(np.percentile(sample, 95)), background=sky)
    pix = sample[lit]
    return dict(valid=True,
                saturated_fraction=float(np.count_nonzero(pix >= 251) / count),
                illuminated_fraction=float(count / sample.size),
                illuminated_p95=float(np.percentile(pix, 95)), background=sky)



def validate_deep_boundary(circle, terminator):
    """Require the *automatic* terminator to span a substantial lunar chord.

    The ordinary boundary validator deliberately allows hand-edited curves and
    narrow crescents; it cannot rule out a crater rim or mare border. For a
    physical lunar terminator the two horns lie roughly opposite one another
    on the projected outer limb. A small closed-ish arc is not a terminator.
    This stricter test is used for DEEP acquisition, not manual editing.
    """
    if not validate_search_boundary(circle, terminator):
        return False
    pts = np.asarray(terminator, dtype=float)
    r = float(circle[2])
    chord = float(np.linalg.norm(pts[0] - pts[-1]))
    # Allow imperfect horn identification but reject localized crater arcs.
    if chord < 1.55 * r:
        return False
    relative = pts - np.asarray(circle[:2], dtype=float)
    # The polyline must occupy a substantial field of view, not merely have
    # endpoints artificially snapped to the limb.  v3.28: measured along the
    # chord direction; the former max(ptp(x), ptp(y)) test was rotation
    # dependent and rejected every terminator whose chord ran near 45 deg
    # (extent 2R/sqrt(2) = 1.41R < 1.55R) regardless of fit quality.
    axis = (pts[-1] - pts[0]) / max(chord, 1e-9)
    if np.ptp(relative @ axis) < 1.55*r:
        return False
    lengths = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    if float(np.sum(lengths)) < 1.60 * r:
        return False
    return True


def manual_boundary_template(circle, count=161):
    """A visible, editable *placeholder*, not a measured terminator.

    Its existence must NEVER imply that flash-search geometry is approved.
    The operator should drag the cyan control points and explicitly confirm.
    """
    cx, cy, r = map(float, circle)
    x = np.linspace(-r, r, count)
    return np.column_stack((cx + x, np.full_like(x,cy))).tolist()


def manual_seed_geometry(circle, reason='manual starter geometry'):
    """Build a safe-to-display provisional geometry from a circle alone."""
    cx,cy,r=map(float,circle)
    if not np.isfinite((cx,cy,r)).all() or r < 25:
        return None
    geometry = dict(circle=(cx,cy,r),
                    terminator=manual_boundary_template((cx,cy,r)),
                    provisional=True, stale=True, quality=0,
                    method='unverified_manual_template',
                    effective_margin_frac=0.0,
                    note=reason)
    return geometry if validate_search_boundary(geometry['circle'], geometry['terminator']) else None


def fit_disk_scale_terminator(frame, circle, dark_margin_frac=.03):
    """Fallback for gibbous/half-Moon frames with broad, real illumination.

    Models a projected lunar great-circle terminator, with two antipodal
    intersections with the red limb and one adjustable curvature parameter.
    Selects orientation/curvature from a *disk-scale* smoothed light gradient,
    preventing small bright craters from being mistaken for the full terminator.
    It is a proposal to inspect, not a physically calibrated ephemeris fit.
    """
    if frame is None or frame.ndim != 2:
        return None
    h0,w0=frame.shape
    scale=min(1.,800./max(h0,w0))
    if scale < 1.:
        img=cv2.resize(frame,(max(1,round(w0*scale)),max(1,round(h0*scale))),
                       interpolation=cv2.INTER_AREA)
    else:
        img=frame
    cx,cy,r=np.asarray(circle,float)*scale
    h,w=img.shape
    if not np.isfinite((cx,cy,r)).all() or r < 35.:
        return None
    blur=cv2.GaussianBlur(np.asarray(img,np.float32),(0,0),max(3.,.045*r))
    yy,xx=np.ogrid[:h,:w]
    disk=(xx-cx)**2+(yy-cy)**2 < (.85*r)**2
    if np.count_nonzero(disk)<200:
        return None
    vals=blur[disk]
    level=float(np.percentile(vals,20))
    weights=np.maximum(blur-level,0)**1.2*disk
    weight=float(weights.sum())
    if weight < 1.e-2 or np.percentile(vals,85)-np.percentile(vals,15) < 10:
        return None
    mx=float((weights*xx).sum()/weight)
    my=float((weights*yy).sum()/weight)
    direction=np.arctan2(my-cy,mx-cx)
    if np.hypot(mx-cx,my-cy) < .04*r:
        return None
    vs=np.linspace(-.78*r,.78*r,96).astype(np.float32)
    gap=.060*r
    best=None
    angles=direction + np.deg2rad(np.linspace(-45,45,15))
    curvature=np.linspace(-.86*r,.86*r,59)
    for angle in angles:
        n=np.array([np.cos(angle),np.sin(angle)],dtype=float)
        tangent=np.array([-n[1],n[0]],dtype=float)
        for k in curvature:
            u=k*np.sqrt(np.maximum(0.,1.-(vs/r)**2))
            points=np.asarray([cx,cy])[:,None]+n[:,None]*u[None,:]+tangent[:,None]*vs[None,:]
            inner=points+n[:,None]*gap
            outer=points-n[:,None]*gap
            valid=(np.hypot(inner[0]-cx,inner[1]-cy)<.94*r) & (
                   np.hypot(outer[0]-cx,outer[1]-cy)<.94*r)
            if np.count_nonzero(valid)<60:
                continue
            def sample(pts):
                return cv2.remap(blur,pts[0].reshape(1,-1).astype(np.float32),
                                 pts[1].reshape(1,-1).astype(np.float32),
                                 cv2.INTER_LINEAR)[0]
            diff=(sample(inner)-sample(outer))[valid]
            fraction=float(np.mean(diff > 2.5))
            median=float(np.median(diff))
            if fraction < .75 or median < 4.0:
                continue
            score=float(np.percentile(diff,25)+.15*median+2.*fraction)
            if best is None or score>best[0]:
                best=(score,float(angle),float(k),fraction,median)
    if best is None:
        return None
    _, angle,k,agree,contrast=best
    n=np.array([np.cos(angle),np.sin(angle)],dtype=float)
    tangent=np.array([-n[1],n[0]],dtype=float)
    vs=np.linspace(-r,r,max(160,round(2*r/3.)))
    # Push toward the dark hemisphere without bending endpoints out of the Moon.
    margin=max(0.,min(.08,float(dark_margin_frac)))*r
    u=(k-margin)*np.sqrt(np.maximum(0.,1.-(vs/r)**2))
    poly=(np.asarray([cx,cy])[:,None]+n[:,None]*u[None,:]+
          tangent[:,None]*vs[None,:]).T/scale
    poly[0]=(np.asarray([cx,cy])-tangent*r)/scale
    poly[-1]=(np.asarray([cx,cy])+tangent*r)/scale
    if not validate_deep_boundary(circle,poly):
        return None
    return dict(terminator=poly.tolist(),
                method='disk_scale_illumination_gradient',
                median_gradient=contrast, gradient_agreement=agree)

def fit_robust_reference(frame, illuminated_fraction, dark_margin_frac=0.03):
    """v3.28 single-frame reference fit (see robust_geometry).

    ``valid`` means: limb circle confident, photometric terminator consistent
    with the image and with the phase prior, and a geometrically valid
    search boundary.  It is still only a *proposal* for operator review.
    """
    from robust_geometry import detect_lunar_geometry
    from moon_detection import validate_search_boundary
    res = detect_lunar_geometry(frame, illuminated_fraction=illuminated_fraction,
                                margin_frac=float(dark_margin_frac))
    if res is None or res.get('circle') is None:
        return dict(circle=None, terminator=[], status=(res or {}).get('status', 'no_lunar_limb'),
                    circle_valid=False, valid=False)
    h, w = np.asarray(frame).shape[:2]
    cx, cy, r = res['circle']
    plausible = (np.isfinite((cx, cy, r)).all() and 0.08 * min(h, w) < r < 1.6 * max(h, w)
                 and -0.6 * w < cx < 1.6 * w and -0.6 * h < cy < 1.6 * h)
    circle_valid = bool(res.get('circle_ok') and plausible)
    term = res.get('terminator') or []
    line_ok = bool(term) and validate_deep_boundary(res['circle'], term)
    valid = bool(circle_valid and res.get('boundary_ok') and line_ok)
    fitted = res.get('fitted_fraction')
    phase_consistent = bool(illuminated_fraction is None or
                            (fitted is not None and abs(fitted - illuminated_fraction) <= 0.07))
    out = dict(res)
    out.update(circle_valid=circle_valid, valid=valid,
               terminator=list(term) if line_ok else [],
               method='robust_v328',
               boundary_method='photometric_phase_model_with_last_light_v328',
               phase_illumination_estimate=illuminated_fraction,
               phase_fitted_illumination=fitted,
               phase_consistent=phase_consistent,
               shape_agreement=float(res.get('photometric_agreement', 0.0) or 0.0),
               circle_score=float(res.get('circle_confidence', 0.0)),
               needs_operator_review=True, autonomous_approval=False)
    if not valid and res.get('status') == 'ok':
        out['status'] = 'boundary_failed_deep_validation'
    return out


def examine_frame(frame, roi, exposure_us, gain, timestamp=None, dark_margin_frac=0.03,
                  captured_utc=None, phase_fraction=None, fitter='legacy'):
    """Full-quality single-frame geometry fit; runs OUTSIDE the camera thread."""
    brightness = frame_brightness(frame)
    if fitter == 'robust_v328':
        phase_prior = (float(phase_fraction) if phase_fraction is not None else
                       approximate_illumination_fraction(captured_utc)
                       if captured_utc else None)
        result = None
        error = None
        if brightness['valid']:
            try:
                result = fit_robust_reference(frame, phase_prior, dark_margin_frac)
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
        circle_valid = bool(result and result.get('circle_valid'))
        return dict(roi=tuple(roi), exposure_us=int(exposure_us), gain=int(gain),
                    timestamp=timestamp, brightness=brightness,
                    fit=result if circle_valid else None,
                    circle_valid=circle_valid,
                    valid=bool(result and result.get('valid')),
                    error=error, captured_utc=captured_utc,
                    phase_illumination_estimate=phase_prior,
                    fit_status=(result.get('status') if result else 'no_bright_lunar_region'),
                    fitter='robust_v328')
    if fitter == 'reviewed_v05':
        from reviewed_geometry import fit_reviewed_reference
        phase_prior = (float(phase_fraction) if phase_fraction is not None else
                       approximate_illumination_fraction(captured_utc))
        try:
            result = fit_reviewed_reference(
                frame, phase_prior, dark_margin_frac=dark_margin_frac,
                saturated_fraction=brightness['saturated_fraction']) if brightness['valid'] else None
            error = None
        except Exception as exc:
            result = None
            error = f'{type(exc).__name__}: {exc}'
        circle_valid = bool(result and result.get('circle_valid'))
        return dict(roi=tuple(roi), exposure_us=int(exposure_us), gain=int(gain),
                    timestamp=timestamp, brightness=brightness,
                    fit=result if circle_valid else None,
                    circle_valid=circle_valid,
                    valid=bool(result and result.get('valid')),
                    error=error, captured_utc=captured_utc,
                    phase_illumination_estimate=phase_prior,
                    fit_status=(result.get('status') if result else 'no_bright_lunar_region'),
                    fitter='reviewed_v05')
    result = None
    error = None
    if brightness['valid']:
        try:
            result = detect_moon(frame, dark_margin_frac=float(dark_margin_frac), illuminated_limb_only=True)
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
    circle_valid = False
    if result is not None and result.get('circle') is not None:
        x,y,r = np.asarray(result['circle'], dtype=float)
        h,w=frame.shape
        circle_valid = bool(np.isfinite((x,y,r)).all() and
                            0 <= x < w and 0 <= y < h and
                            0.10 * min(w,h) < r < 1.3 * max(w,h))
        if circle_valid and result.get('terminator') and not validate_deep_boundary(
                result['circle'], result['terminator']):
            # A crater, mare, or isolated bright island can produce an arc that
            # is geometrically inside the Moon but is NOT its terminator.
            result = dict(result)
            result['terminator'] = []
            result['boundary_rejected_reason'] = 'does not span opposite lunar horns'
    phase_prior = approximate_illumination_fraction(captured_utc)
    if circle_valid and phase_prior is not None:
        # The old geometric check can accept a straight chord across a visibly
        # gibbous disk. Even a good gradient fit is insufficient: the measured
        # curve must satisfy an independent lunar-phase curvature constraint.
        constrained = fit_shape_boundary(
            frame, result['circle'], captured_utc, margin_fraction=dark_margin_frac)
        result = dict(result)
        if constrained is None or not validate_deep_boundary(
                result['circle'], constrained['terminator'] if constrained else []):
            result['terminator'] = []
            result['boundary_rejected_reason'] = (
                'No sufficiently coherent terminator consistent with the UTC lunar phase')
            result['boundary_method'] = 'phase_constrained_fit_failed'
        else:
            result['terminator'] = constrained['terminator']
            result['boundary_method'] = constrained['method']
            result['phase_illumination_estimate'] = constrained['expected_illuminated_fraction']
            result['phase_fitted_illumination'] = constrained['fitted_illuminated_fraction']
            result['phase_curvature_offset'] = constrained['phase_curvature_offset']
            result['gradient_agreement'] = constrained['gradient_agreement']
            result['gradient_lower_decile'] = constrained['lower_gradient_decile']
            result.pop('boundary_rejected_reason', None)
    elif circle_valid:
        # Missing/invalid UTC means there is no independent physical
        # constraint. We can propose a circle for manual editing, but should
        # not certify an automatic orange boundary for unattended use.
        result = dict(result)
        result['terminator'] = []
        result['boundary_rejected_reason'] = (
            'Camera timestamp missing or invalid; cannot validate lunar phase')
        result['boundary_method'] = 'missing_utc_phase_prior'
    valid = bool(circle_valid and result.get('terminator'))
    return dict(roi=tuple(roi), exposure_us=int(exposure_us), gain=int(gain),
                timestamp=timestamp, brightness=brightness,
                fit=result if circle_valid else None,
                circle_valid=circle_valid, valid=valid, error=error,
                captured_utc=captured_utc, phase_illumination_estimate=phase_prior)


def resample_boundary(terminator, count=160):
    """Normalize a fitted terminator to a consistent arc parameterization."""
    p = np.asarray(terminator, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or not np.isfinite(p).all():
        return None
    distances = np.linalg.norm(np.diff(p, axis=0), axis=1)
    t = np.concatenate([[0.], np.cumsum(distances)])
    if t[-1] < 5.:
        return None
    t /= t[-1]
    target = np.linspace(0, 1, count)
    return np.column_stack((np.interp(target, t, p[:, 0]),
                            np.interp(target, t, p[:, 1])))


def consensus_geometry(observations, required=3, allow_circle_only=False):
    """Build a conservative multi-frame consensus, or reject inconsistent fits.

    Frames are acquired at *identical* exposure/gain, ROI and binning. An
    accepted geometry must have repeatable radius and center and a valid
    terminator. No stale geometry is ever counted as a valid observation.
    """
    good_full = [o for o in observations if o.get('valid') and o.get('fit') is not None]
    if len(good_full) >= required:
        good = good_full
        provisional = False
    elif allow_circle_only:
        good = [o for o in observations if o.get('circle_valid') and o.get('fit') is not None]
        provisional = True
    else:
        return None
    if len(good) < required:
        return None
    roi = tuple(good[0]['roi'])
    good = [o for o in good if tuple(o['roi']) == roi]
    if len(good) < required:
        return None
    c = np.asarray([o['fit']['circle'] for o in good], dtype=np.float64)
    if not np.isfinite(c).all() or (c[:, 2] <= 0).any():
        return None
    median = np.median(c, axis=0)
    r = float(median[2])
    radial = np.abs(c[:, 2] - r)
    offsets = np.linalg.norm(c[:, :2] - median[:2], axis=1)
    inliers = ((radial <= max(4., .016 * r)) &
               (offsets <= max(7., .025 * r)))
    if int(np.count_nonzero(inliers)) < required:
        return None
    stable = [o for o, keep in zip(good, inliers) if keep]
    circles = np.array([o['fit']['circle'] for o in stable], dtype=float)
    center = np.median(circles, axis=0)
    radius = float(center[2])
    boundaries = []
    if not provisional:
        for o, circ in zip(stable, circles):
            line = resample_boundary(o['fit']['terminator'])
            if line is not None and validate_deep_boundary(o['fit']['circle'], line):
                boundaries.append(line - circ[:2])
        if len(boundaries) < required:
            if not allow_circle_only:
                return None
            provisional = True
        else:
            # Agreement in center/radius is NOT proof of correct boundary.
            # Reject if independently fitted terminators disagree by more
            # than 5% of the lunar radius after removing measured center drift.
            arr = np.asarray(boundaries, dtype=np.float64)
            med = np.median(arr, axis=0)
            per_frame_error = np.median(np.linalg.norm(arr-med, axis=2), axis=1)
            if int(np.count_nonzero(per_frame_error < .05*radius)) < required:
                if not allow_circle_only:
                    return None
                provisional = True
    circle = tuple(float(v) for v in center)
    provisional_phase_preview = False
    if provisional:
        # v3.19: Preserve a repeatable, physically phase-constrained candidate
        # for manual editing even when independent image evidence is weak.
        # This is NOT a full auto fit and must never enable flash-search or
        # telescope guiding until the operator explicitly approves it.
        # The older engine continues to use a deliberately plain placeholder.
        source_curves = []
        for o, circ in zip(stable, circles):
            fit = o.get('fit', {})
            if (fit.get('method') not in ('lunar_geometry_lab_v0.5', 'robust_v328') or
                    not fit.get('phase_consistent') or
                    float(fit.get('shape_agreement',0)) < .72):
                continue
            curve = resample_boundary(fit.get('terminator'))
            if curve is not None and validate_deep_boundary(fit['circle'], curve):
                source_curves.append(curve - circ[:2])
        if len(source_curves) >= required:
            arr = np.asarray(source_curves)
            median_curve = np.median(arr,axis=0)
            errors = np.median(np.linalg.norm(arr-median_curve,axis=2),axis=1)
            if int(np.count_nonzero(errors < .04*radius)) >= required:
                proposed_line = median_curve + center[:2]
                if validate_deep_boundary(circle, proposed_line):
                    terminator = proposed_line
                    provisional_phase_preview = True
        if not provisional_phase_preview:
            # If the evidence disagrees, do not make an attractive-looking
            # guess: show an editable starter only.
            terminator = np.asarray(manual_boundary_template(circle),dtype=float)
    else:
        median_offsets = np.median(np.asarray(boundaries), axis=0)
        terminator = median_offsets + center[:2]
        if not validate_deep_boundary(circle, terminator):
            best = min(stable, key=lambda o: np.linalg.norm(
                np.asarray(o['fit']['circle'], dtype=float) - center))
            terminator = np.asarray(best['fit']['terminator'], dtype=float) + (
                center[:2] - np.asarray(best['fit']['circle'][:2], dtype=float))
            if not validate_deep_boundary(circle, terminator):
                if not allow_circle_only:
                    return None
                provisional = True
                terminator = np.asarray(manual_boundary_template(circle),dtype=float)
    center_sigma = float(np.median(np.linalg.norm(circles[:, :2] - center[:2], axis=1)))
    radius_sigma = float(np.median(np.abs(circles[:, 2] - radius)))
    # A diagnostic stability score, not a calibrated scientific probability.
    consistency = max(0.0, 1.0 - center_sigma / max(3.0, .025 * radius)
                      - radius_sigma / max(2.0, .015 * radius))
    quality = min(100, int(round(50 + 30 * consistency +
                                 20 * min(1., len(stable) / max(5., required)))))
    sat = float(np.median([o['brightness']['saturated_fraction'] for o in stable]))
    return dict(circle=circle, terminator=terminator.tolist(),
                provisional=bool(provisional),
                quality=quality,
                method=('automatic_phase_preview_needs_manual_approval'
                        if provisional_phase_preview else
                        'automatic_circle_only_needs_manual_boundary' if provisional
                        else 'automatic_multiframe_bright_limb'),
                provisional_phase_preview=bool(provisional_phase_preview),
                effective_margin_frac=float(np.median([o['fit'].get('effective_margin_frac', .03) for o in stable])),
                adaptive_darkward_shift_frac=float(np.median([
                    float(o['fit']['adaptive_darkward_shift_frac'])
                    for o in stable if o['fit'].get('adaptive_darkward_shift_frac') is not None
                ])) if any(o['fit'].get('adaptive_darkward_shift_frac') is not None for o in stable) else None,
                stale=False,
                fit_frames=int(len(stable)), attempted_frames=int(len(observations)),
                center_mad_px=center_sigma, radius_mad_px=radius_sigma,
                saturated_fraction=sat,
                phase_illumination_estimate=(None if provisional else
                    next((float(o['fit']['phase_illumination_estimate'])
                          for o in stable if 'phase_illumination_estimate' in o['fit']), None)),
                boundary_method=('reviewed_v05_unverified_phase_preview' if provisional_phase_preview else
                    'manual_provisional' if provisional else
                    stable[0]['fit'].get('boundary_method','unknown')),
                settings=dict(exposure_us=int(stable[0]['exposure_us']),
                              gain=int(stable[0]['gain'])))


def candidate_score(observations):
    """Rank exposure/gain combinations, strongly penalizing bright-side clipping."""
    bright = [o['brightness'] for o in observations if o['brightness']['valid']]
    if not bright:
        return -1e6
    sat = float(np.median([x['saturated_fraction'] for x in bright]))
    valid = sum(bool(o.get('valid')) for o in observations)
    # Near 0.5-2% saturation is preferred, but a low-clipping fit is still
    # useful. Strong clipping is a hard negative even with a valid ellipse.
    sat_penalty = 120 * max(0., sat - .025) + 18 * abs(math.log10(max(sat, .001) / .008))
    well_lit = float(np.median([x['illuminated_p95'] for x in bright]))
    return 28 * valid + .10 * well_lit - sat_penalty


def choose_best_candidate(candidates):
    """Candidates are {exposure_us,gain,observations}; return the best *fitted* one."""
    full = [c for c in candidates if sum(o.get('valid', False) for o in c['observations']) >= 2]
    if full:
        return max(full, key=lambda c: candidate_score(c['observations']))
    # The terminator may be unrecoverable even when the illuminated outer limb
    # gives a stable circle. Retain the option to review that circle manually.
    partial = [c for c in candidates if sum(o.get('circle_valid', False) for o in c['observations']) >= 2]
    if not partial:
        return None
    return max(partial, key=lambda c: (sum(o.get('circle_valid', False) for o in c['observations']),
                                       candidate_score(c['observations'])))
