# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Image-supported, phase-constrained terminator preview (v3.24).

Acquisition produces an editable, *unverified* curve. It must not authorize
flash searching or mount movements. In particular, do not mistake a model
brightness threshold for a calibrated solar illumination edge: lunar albedo,
earthshine, seeing, camera gamma and exposure all change that threshold.

v3.22's safety routine could translate the phase ellipse by >0.12 lunar radii
while trying to classify 87% of the probes as almost black. That criterion
produced a visibly over-darkward line on real camera images. This module
instead (1) measures bright-side orientation around the outer limb, avoiding
maria in the interior, (2) locates the *local* broad light transition close to
the geometric phase ellipse, (3) fits only a smooth, bounded correction, and
(4) applies the requested modest darkward margin. If the image does not
support a fit, it shows a phase-only starter requiring manual adjustment.
"""
from __future__ import annotations

import math
import cv2
import numpy as np

from geometry import fit_terminator
from moon_detection import validate_search_boundary
from phase_geometry import phase_model_curve


def _angle_between(a, b):
    return float(np.arctan2(np.sin(a - b), np.cos(a - b)))


def _rim_bright_direction(img, circle):
    """Find the bright hemisphere from an annulus INSIDE the lunar limb.

    For a spherical lunar disk the terminator's two horns lie 180 degrees
    apart on the rim, at any non-extreme phase. A rim-based estimate is much
    less sensitive to the asymmetric lunar maria than a whole-disk centroid.
    """
    cx, cy, r = [float(x) for x in circle]
    if r < 30:
        return None
    sm = cv2.GaussianBlur(img.astype(np.float32), (0, 0),
                          max(1.2, 0.012*r))
    angles = np.linspace(-math.pi, math.pi, 720, endpoint=False)
    directions = []
    confidences = []
    for frac in (0.93, 0.945, 0.96):
        xs = (cx + r*frac*np.cos(angles)).astype(np.float32).reshape(1, -1)
        ys = (cy + r*frac*np.sin(angles)).astype(np.float32).reshape(1, -1)
        inside = ((xs[0] > 2) & (xs[0] < img.shape[1]-3) &
                  (ys[0] > 2) & (ys[0] < img.shape[0]-3))
        if np.count_nonzero(inside) < .96*len(angles):
            continue
        samples = cv2.remap(sm, xs, ys, cv2.INTER_LINEAR)[0]
        p10, p90 = np.percentile(samples, [10, 90])
        if p90-p10 < 16:
            continue
        weights = np.maximum(0., samples - (p10 + .2*(p90-p10)))
        if weights.sum() <= 0:
            continue
        moment = np.sum(weights * np.exp(1j*angles)) / weights.sum()
        if not (.30 < abs(moment) < .93):
            continue
        directions.append(float(np.angle(moment)))
        confidences.append(float(abs(moment)))
    if len(directions) < 2:
        return None
    z = np.sum(np.asarray(confidences)*np.exp(1j*np.asarray(directions)))
    direction = float(np.angle(z))
    if max(abs(_angle_between(x, direction)) for x in directions) > math.radians(17):
        return None
    return direction


def _sample_transition(img, circle, bright_angle, illuminated_fraction,
                       margin_fraction):
    """Robustly fit a low-order correction to local brightness transitions.

    Probe narrow cross-sections around the projected *phase* ellipse. Each
    profile uses its own dark/bright reference levels, rather than a global
    threshold (which would interpret dark lunar maria as lunar night). The
    returned curve is a display-only estimate. It is NEVER a safety proof.
    """
    cx, cy, r = [float(x) for x in circle]
    k = 1. - 2.*float(illuminated_fraction)
    n = np.array([math.cos(bright_angle), math.sin(bright_angle)])
    t = np.array([-n[1], n[0]])
    sm = cv2.GaussianBlur(img.astype(np.float32), (0, 0),
                          max(1.5, 0.024*r))
    vs = np.linspace(-.75, .75, 91)
    envelope = np.sqrt(1. - vs*vs)
    shifts = np.linspace(-.12, .18, 71)
    positions = (np.asarray([cx,cy])[None,None,:] +
                 r*vs[:,None,None]*t[None,None,:] +
                 r*(k*envelope[:,None]+shifts[None,:])[:,:,None]*n[None,None,:])
    xx = positions[:,:,0].astype(np.float32)
    yy = positions[:,:,1].astype(np.float32)
    valid = ((xx >= 3) & (xx < img.shape[1]-3) &
             (yy >= 3) & (yy < img.shape[0]-3) &
             ((xx-cx)**2+(yy-cy)**2 < (.965*r)**2))
    values = cv2.remap(sm, xx, yy, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    # Only trust profiles that have BOTH a genuine dark and bright reference.
    # Avoid empty-slice warnings on narrow/cropped lunar limbs.
    signed_shifts=[]
    keep_vs=[]
    amps=[]
    for j, v in enumerate(vs):
        if np.count_nonzero(valid[j]) < .85*len(shifts):
            continue
        dark_ref = values[j,:6][valid[j,:6]]
        bright_ref = values[j,-6:][valid[j,-6:]]
        if min(len(dark_ref),len(bright_ref)) < 3:
            continue
        dark = float(np.median(dark_ref))
        bright = float(np.median(bright_ref))
        amp = bright-dark
        if amp < 12:
            continue
        threshold=dark+max(3.,.17*amp)
        candidates=np.flatnonzero((values[j,:-1]<threshold)&
                                  (values[j,1:]>=threshold)&
                                  valid[j,:-1]&valid[j,1:])
        if not len(candidates):
            continue
        # If several terrain edges cross the threshold, stay closest to the
        # physically constrained terminator, not to a remote lunar mare.
        ix=int(candidates[np.argmin(abs(shifts[candidates]))])
        d=max(.01,float(values[j,ix+1]-values[j,ix]))
        alpha=np.clip((threshold-float(values[j,ix]))/d,0.,1.)
        shift=float(shifts[ix]+alpha*(shifts[ix+1]-shifts[ix]))
        signed_shifts.append(shift)
        keep_vs.append(v)
        amps.append(amp)
    count=len(signed_shifts)
    if count < 48 or np.ptp(keep_vs) < 1.10:
        return None, dict(reason='insufficient_spatially_distributed_light_transition',
                          profile_count=count)
    x=np.asarray(keep_vs,dtype=float)
    y=np.asarray(signed_shifts,dtype=float)
    median=float(np.median(y))
    inliers=abs(y-median)<.06
    if inliers.sum() < 46 or inliers.mean() < .64:
        return None, dict(reason='inconsistent_cross_section_transitions',
                          profile_count=count, inlier_fraction=round(float(inliers.mean()),3))
    for _ in range(3):
        coeff=np.polyfit(x[inliers],y[inliers],deg=2)
        residual=y-np.polyval(coeff,x)
        inliers=(abs(residual)<.045)&(abs(y-median)<.09)
        if inliers.sum()<46 or inliers.mean()<.64:
            return None, dict(reason='transition_varies_too_much_across_disk',
                              profile_count=count)
    coeff=np.polyfit(x[inliers],y[inliers],deg=2)
    rms=float(np.sqrt(np.mean((y[inliers]-np.polyval(coeff,x[inliers]))**2)))
    if rms>.03:
        return None, dict(reason='large_profile_fit_residual',
                          residual_fraction=round(rms,4))
    # A continuous, smooth projected curve. The correction and the small
    # darkward buffer taper to zero at the horns (which lie on the red circle).
    theta=np.linspace(math.pi, 0., 201)
    v=np.cos(theta)
    env=np.sin(theta)
    correction=np.clip(np.polyval(coeff,v),-.095,.095)
    offset=np.clip(k+correction-margin_fraction,-.975,.975)
    curve=(np.asarray([cx,cy])[None,:]+
           (r*v)[:,None]*t[None,:]+
           (r*env*offset)[:,None]*n[None,:])
    curve[0]=np.asarray([cx,cy])-r*t
    curve[-1]=np.asarray([cx,cy])+r*t
    return curve, dict(reason='image_based_smooth_transition', profile_count=count,
                       inlier_fraction=round(float(inliers.mean()),3),
                       transition_rms_fraction=round(rms,4),
                       median_signed_offset_fraction=round(median,4),
                       applied_margin_fraction=round(float(margin_fraction),4))


def _local_darkward_guard(img, circle, curve, bright_angle,
                          margin_fraction, max_extra_fraction=.045):
    """Conservatively correct residual lit-side overlap of a *preview* curve.

    The phase-constrained fit is deliberately smooth, so a local offset error
    can remain on just one side of the Moon.  Measure where the faint rising
    shoulder of the light appears in each of many cross-sections, then require
    the selected line to be at least ``margin_fraction * radius`` to its dark
    side.  Only DARKWARD corrections are allowed, and they are bounded and
    smoothed across many sections; crater gradients must not create hooks.

    The result is STILL provisional.  Saturated reference images cannot
    guarantee a glare-free live detection mask after exposure is increased.
    """
    cx, cy, r = (float(x) for x in circle)
    points = np.asarray(curve, dtype=float)
    if len(points) < 30 or r < 30:
        return points, dict(applied=False, reason='invalid_curve_or_radius')
    n = np.asarray([math.cos(bright_angle), math.sin(bright_angle)], dtype=float)
    t = np.asarray([-n[1], n[0]], dtype=float)
    v_all = np.clip((points-np.array([cx, cy]))@t/r, -1, 1)
    # Uniqueness is necessary for interp; the ellipse parametrization is
    # ascending in chord position regardless of the displayed orientation.
    order = np.argsort(v_all)
    # Extend samples closer to each horn. The v3.24 +/-0.76 limit
    # could leave a narrow unguarded bright crescent near |v|=0.8-0.9.
    # Invalid/incomplete radial profiles are still rejected below.
    vs = np.linspace(-.89, .89, 119)
    mids = np.column_stack([np.interp(vs, v_all[order], points[order, 0]),
                            np.interp(vs, v_all[order], points[order, 1])])
    shifts = np.linspace(-.085, .085, 87)
    loc = mids[:, None, :] + (r*shifts[None, :, None])*n
    x, y = loc[:,:,0].astype(np.float32), loc[:,:,1].astype(np.float32)
    height, width = img.shape
    valid = ((x>=3)&(y>=3)&(x<width-3)&(y<height-3)&
             ((x-cx)**2+(y-cy)**2 < (.986*r)**2))
    blurred = cv2.GaussianBlur(np.asarray(img, dtype=np.float32),
                               (0, 0), max(1.3, .012*r))
    sampled = cv2.remap(blurred,x,y,cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    measured_v, required_extra = [], []
    for j, v in enumerate(vs):
        dark_slice = valid[j] & (shifts >= -.08) & (shifts <= -.055)
        lit_slice = valid[j] & (shifts >= .055) & (shifts <= .08)
        if min(np.count_nonzero(dark_slice),
               np.count_nonzero(lit_slice)) < 6:
            continue
        dark = float(np.median(sampled[j, dark_slice]))
        lit = float(np.median(sampled[j, lit_slice]))
        amp = lit - dark
        if amp < 15:
            continue
        # A low fraction avoids treating dim-but-illuminated mare as night.
        threshold = dark + max(3.5, .07*amp)
        profile = np.convolve(sampled[j],np.array([1,2,3,2,1])/9.,'same')
        crossings = np.flatnonzero(
            valid[j,:-1]&valid[j,1:] &
            (profile[:-1] < threshold) & (profile[1:] >= threshold))
        if not len(crossings):
            continue
        # Require rising brightness for a few adjacent samples so texture
        # spikes don't shift the entire contour.
        crossings = [k for k in crossings if k+4 < len(shifts) and
                     np.count_nonzero(profile[k+1:k+5] > threshold)>=3]
        if not crossings:
            continue
        k = int(min(crossings, key=lambda idx: abs(shifts[idx])))
        slope = max(0.05, float(profile[k+1]-profile[k]))
        position = float(shifts[k] + np.clip(
            (threshold-profile[k])/slope, 0., 1.)*(shifts[k+1]-shifts[k]))
        # If the image sees the first glow too close to the orange line,
        # the requested margin does not yet exist.  An existing line that
        # already has the margin stays where it is.
        correction = float(np.clip(margin_fraction-position, 0., max_extra_fraction))
        measured_v.append(v)
        required_extra.append(correction)
    if len(required_extra) < 38 or np.ptp(measured_v) < 1.0:
        return points, dict(applied=False,reason='insufficient_local_profiles',
                            profile_count=len(required_extra))
    sampled_v = np.asarray(measured_v)
    sampled_extra = np.asarray(required_extra)
    # Local robust smoothing, not a global polynomial that can leave the
    # left-hand segment behind as orientation and exposure vary.
    raw = np.empty_like(v_all)
    for i, v in enumerate(v_all):
        weights = np.exp(-.5*((sampled_v-v)/.115)**2)
        raw[i] = float(np.sum(weights*sampled_extra)/max(np.sum(weights),1e-10))
    # The physical horns are fixed on the measured lunar limb.
    taper = np.sqrt(np.maximum(0.,1.-v_all**2))
    out = points - (r*raw*taper)[:,None]*n[None,:]
    out[0], out[-1] = points[0], points[-1]
    return out, dict(applied=bool(np.max(raw) > .003),
                     reason='bounded_local_glow_guard',
                     profile_count=len(required_extra),
                     max_extra_darkward_fraction=round(float(np.max(raw)),4),
                     median_extra_darkward_fraction=round(float(np.median(raw)),4),
                     requested_margin_fraction=float(margin_fraction))

def propose_phase_preview(frame, circle, illuminated_fraction,
                          margin_fraction=0.03):
    """Provide an editable image-supported Moon terminator without auto-approval."""
    if frame is None or np.asarray(frame).ndim != 2:
        return None
    try:
        f=float(illuminated_fraction)
        c=tuple(float(v) for v in circle)
        margin=float(margin_fraction)
    except (ValueError,TypeError):
        return None
    if (not math.isfinite(f) or not .04<f<.96 or
            not np.isfinite(c).all() or c[2]<25 or not math.isfinite(margin)):
        return None
    margin=float(np.clip(margin,0.,.08))
    frame=np.asarray(frame,dtype=np.uint8)
    h,w=frame.shape
    if not (-.05*w<c[0]<1.05*w and -.05*h<c[1]<1.05*h):
        return None
    scale=min(1.,750./max(h,w))
    if scale<1.:
        scaled=cv2.resize(frame,(round(w*scale),round(h*scale)),
                          interpolation=cv2.INTER_AREA)
    else:
        scaled=frame
    cs=tuple(float(v)*scale for v in c)
    fit=fit_terminator(scaled,cs,prior_fraction=f)
    disk_angle=fit.get('bright_direction_deg')
    score=float(fit.get('shape_agreement') or 0.)
    if (disk_angle is None or not math.isfinite(float(disk_angle)) or score<.58):
        return None
    yy,xx=np.ogrid[:scaled.shape[0],:scaled.shape[1]]
    disk=(xx-cs[0])**2+(yy-cs[1])**2<(.88*cs[2])**2
    if np.count_nonzero(disk)<300:
        return None
    vals=cv2.GaussianBlur(scaled.astype(np.float32),(0,0),
                          max(1.5,.028*cs[2]))[disk]
    if np.percentile(vals,90)-np.percentile(vals,10)<12:
        return None
    disk_rad=math.radians(float(disk_angle))
    rim_rad=_rim_bright_direction(scaled,cs)
    # Reject rim estimates that conflict grossly with the whole-disk evidence.
    # A real moon can have albedo variation, but the two should broadly agree.
    rim_used=(rim_rad is not None and
              abs(_angle_between(rim_rad,disk_rad))<math.radians(38))
    a=rim_rad if rim_used else disk_rad
    # First construct a phase-only starting boundary. Never replace it with an
    # arbitrarily large 'safe' translation if image verification is uncertain.
    preview=phase_model_curve(c,a,f,margin_fraction=margin,count=201)
    refined, detail=_sample_transition(scaled,cs,a,f,margin)
    if refined is not None:
        candidate=np.asarray(refined,dtype=float)/scale
        if validate_search_boundary(c,candidate):
            preview=candidate
        else:
            detail=dict(reason='image_refinement_failed_geometric_validation')
    # Preview-only, one-sided correction for locally visible lunar light.
    # Apply only to a real image-supported transition, never to an
    # arbitrary phase-only starter whose orientation may be less reliable.
    local_guard = dict(applied=False, reason='no_image_supported_transition')
    if refined is not None and detail.get('reason')=='image_based_smooth_transition':
        guarded, local_guard = _local_darkward_guard(
            scaled, cs, np.asarray(preview)*scale, a, margin)
        guarded=np.asarray(guarded,dtype=float)/scale
        if validate_search_boundary(c,guarded):
            preview=guarded
        else:
            local_guard = dict(applied=False,reason='geometric_validation_failed')
    if not validate_search_boundary(c,preview):
        return None
    return dict(
        terminator=np.asarray(preview,dtype=float).tolist(),
        provisional=True, provisional_phase_preview=True,
        preview_source=('rim_orientation_local_transition_glow_guard_v325' if refined is not None
                        else 'rim_orientation_phase_only_v325'),
        bright_direction_deg=float(math.degrees(a)%360),
        disk_bright_direction_deg=float(disk_angle),
        rim_bright_direction_deg=(float(math.degrees(rim_rad)%360)
                                   if rim_rad is not None else None),
        rim_orientation_used=bool(rim_used),
        shape_agreement=score,
        phase_illumination_estimate=f,
        photometric_transition=detail,
        residual_glow_guard=local_guard,
        dark_boundary_safety=dict(verified=False,
            reason='photo_transition_preview_requires_operator_verification',
            requested_margin_fraction=margin),
        autonomous_approval=False,
        needs_operator_review=True,
        note='Image-supported phase preview only: inspect/edit and approve manually. '
             'Brightness and phase alone do not certify a safe flash-search mask.')
