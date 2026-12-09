# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Adapts Lunar Geometry Lab v0.5 to camera frames for DEEP acquisition only.

The offline fitter is deliberately not called from the live flash worker or
from the 2 Hz locked-center tracker. Camera image geometry is used only at a
short, minimally saturated reference exposure. All results remain operator-
reviewable proposals, never independent permission to pulse the mount.
"""
from __future__ import annotations

import math
import numpy as np
import cv2
from geometry import detect_geometry, prepare, fit_circle
from moon_detection import validate_search_boundary
from terminator_safety import safe_dark_boundary

SATURATION_REJECT_FRACTION = 0.065


def overexposed_circle_only(frame, illuminated_fraction, saturated_fraction):
    """Return an explicitly untrusted circle preview when the terminator is erased.

    A clipped image cannot constrain the physical terminator, but it can still
    contain enough outer-limb arc to fit a useful *manual* red circle. The
    result is forbidden from enabling the flash mask or autonomous guiding.
    """
    image = np.asarray(frame, dtype=np.uint8)
    if image.ndim != 2 or min(image.shape) < 100:
        return dict(circle=None, terminator=[], status='overexposed_frame_no_disk',
                    circle_valid=False, valid=False)
    gray, meta = prepare(image, crop_ui=False, max_dim=700)
    fit = fit_circle(gray)
    if fit is None:
        # On a nearly uniform saturated disk, an outer-edge gradient may be
        # constant enough to defeat the ordinary circle fitter's strict
        # percentile comparison. A strongly circular component is sufficient
        # for a *provisional circle only*, never for terminator certification.
        sky, high = np.percentile(gray,[10,99])
        threshold = int(max(sky+40.,sky+.72*(high-sky)))
        binary = np.uint8(gray >= threshold)
        contours,_=cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            contour=max(contours,key=cv2.contourArea)
            (xx,yy),rr=cv2.minEnclosingCircle(contour)
            compactness=float(cv2.contourArea(contour)/(np.pi*rr*rr)) if rr>0 else 0.
            if (len(contour)>=10 and .73<=compactness<=1.03 and rr>25 and
                    cv2.contourArea(contour)>.03*gray.size):
                fit=dict(circle=(xx,yy,rr), score=.62,
                         outer_limb_coverage_sectors=25)
        if fit is None:
            return dict(circle=None, terminator=[], status='overexposed_outer_limb_unavailable',
                        circle_valid=False, valid=False)
    scale = float(meta['scale'])
    center = np.asarray(fit['circle'], dtype=float)/scale
    cx,cy,r = center
    h,w = image.shape
    plausible = bool(np.isfinite(center).all() and r > .10*min(h,w) and
                     r < 1.25*max(h,w) and
                     -.05*w < cx < 1.05*w and -.05*h < cy < 1.05*h)
    score = float(fit.get('score', 0.))
    sectors = int(fit.get('outer_limb_coverage_sectors',0))
    if not plausible or score < .60 or sectors < 17:
        return dict(circle=None, terminator=[], status='overexposed_outer_limb_unreliable',
                    circle_valid=False, valid=False)
    return dict(circle=tuple(float(x) for x in center), terminator=[],
                status='overexposed_circle_only_manual_boundary_required',
                circle_valid=True, valid=False, provisional=True,
                method='outer_limb_circle_only_overexposed',
                circle_score=score, outer_limb_sectors=sectors,
                phase_illumination_estimate=float(illuminated_fraction),
                clipped_reference_fraction=float(saturated_fraction),
                needs_operator_review=True, autonomous_approval=False,
                dark_boundary_safety=dict(verified=False,
                    reason='terminator_indeterminate_due_to_saturation'))


def fit_reviewed_reference(frame, illuminated_fraction, dark_margin_frac=0.03,
                           saturated_fraction=0.0):
    """Return a geometry-lab candidate in raw frame coordinates, or a refusal.

    The review algorithm downsamples large images; `fit['meta']['scale']`
    maps the model's output back to the actual camera ROI.  The image is NEVER
    UI-cropped, because input comes directly from the ZWO camera.
    """
    if frame is None or np.asarray(frame).ndim != 2:
        return dict(circle=None, terminator=[], status='no_camera_frame',
                    circle_valid=False, valid=False)
    f = float(illuminated_fraction) if illuminated_fraction is not None else math.nan
    if not math.isfinite(f) or not (0.025 < f < 0.975):
        return dict(circle=None, terminator=[], status='phase_unavailable_or_extreme',
                    circle_valid=False, valid=False)
    saturation = float(saturated_fraction)
    if not math.isfinite(saturation):
        return dict(circle=None, terminator=[], status='invalid_saturation_measurement',
                    circle_valid=False, valid=False)
    if saturation >= SATURATION_REJECT_FRACTION:
        # Never invent a terminator from an erased transition. Retain only a
        # clearly provisional *measured outer circle* for operator review.
        return overexposed_circle_only(frame, f, saturation)

    lab, _ = detect_geometry(np.asarray(frame, dtype=np.uint8),
                             crop_ui=False, prior_fraction=f)
    if lab.get('circle') is None:
        return dict(circle=None, terminator=[], status=lab.get('status','circle_not_found'),
                    circle_valid=False, valid=False)
    meta = lab.get('meta') or {}
    scale = float(meta.get('scale') or 1.)
    if scale <= 0 or not math.isfinite(scale):
        return dict(circle=None, terminator=[], status='invalid_preprocessing_scale',
                    circle_valid=False, valid=False)
    circle_arr = np.asarray(lab['circle'],float) / scale
    circle = tuple(float(v) for v in circle_arr)
    h,w = frame.shape
    cx,cy,r = circle
    physically_plausible = (np.isfinite(circle_arr).all() and
                            -0.05*w < cx < 1.05*w and -0.05*h < cy < 1.05*h and
                            0.10*min(h,w) < r < 1.25*max(h,w))
    if not physically_plausible:
        return dict(circle=None, terminator=[], status='implausible_lunar_circle',
                    circle_valid=False, valid=False)

    score = float(lab.get('score',0.))
    method = lab.get('circle_method','bright_outer_limb')
    # A dark-Earthshine circle can rescue an image, but requires user review.
    circle_confident = score >= .60 and method != 'earthshine_dark_outer_limb'
    term = lab.get('terminator')
    if term is not None:
        term = np.asarray(term,float) / scale
    # Avoid a false sense of confidence when the fit differs too far from the
    # UTC/manual Moon age; local refinement must never imply a new phase.
    fitted_fraction = lab.get('illuminated_fraction_estimate')
    phase_consistent = (fitted_fraction is not None and
                        abs(float(fitted_fraction)-f) <= .055)
    line_ok = (term is not None and term.ndim == 2 and term.shape[1] == 2 and
               len(term) >= 8 and np.isfinite(term).all() and
               validate_search_boundary(circle,term))
    fit_status = str(lab.get('status','unknown'))
    fitted_status_ok = fit_status == 'provisional_fit_requires_review'
    shape_score = float(lab.get('shape_agreement',0) or 0.)
    strong_fit = bool(circle_confident and line_ok and phase_consistent and
                      fitted_status_ok and shape_score >= .76)

    # Critical correction: the v3.19 fixed 3% margin was applied relative to
    # the *model*, not to the illuminated area in the actual image.  Local
    # refinement and exposed lunar topography could still leave the orange
    # line on sunlit pixels. Test the reference image and move the boundary
    # darkward as much as required (within a conservative global bound).
    safety = dict(verified=False, reason='no_valid_phase_boundary')
    if line_ok:
        safe_curve, safety = safe_dark_boundary(
            frame, circle, term, lab['bright_direction_deg'],
            margin_fraction=dark_margin_frac)
        if safe_curve is not None:
            term = safe_curve
            line_ok = validate_search_boundary(circle,term)
        else:
            # Keep a clearly labeled provisional line for manual editing, but
            # NEVER certify it for unattended flash search or mount control.
            ang = math.radians(float(lab['bright_direction_deg']))
            bright = np.array([math.cos(ang),math.sin(ang)],float)
            u = np.linspace(0.,1.,len(term))
            term = term - min(.08,max(0.,float(dark_margin_frac)))*r * (
                   np.sin(np.pi*u)**2)[:,None]*bright[None,:]
            line_ok = validate_search_boundary(circle,term)
        strong_fit = bool(strong_fit and line_ok and safety['verified'])

    return dict(circle=circle,
                terminator=term.tolist() if line_ok else [],
                status=('reviewed_v05_provisional_fit' if strong_fit else
                        'reviewed_v05_requires_manual_verification_'+
                        (safety.get('reason',fit_status) if line_ok else fit_status)),
                circle_valid=True, valid=bool(strong_fit),
                method='lunar_geometry_lab_v0.5',
                boundary_method='phase_prior_global_illumination_and_local_refinement',
                phase_illumination_estimate=f,
                phase_fitted_illumination=fitted_fraction,
                phase_source='selected_utc_or_manual_moon_age',
                bright_direction_deg=lab.get('bright_direction_deg'),
                circle_score=score,
                circle_method=method,
                shape_agreement=shape_score,
                standalone_fit_status=fit_status,
                effective_margin_frac=float(dark_margin_frac),
                adaptive_darkward_shift_frac=safety.get('total_darkward_shift_fraction'),
                dark_boundary_safety=safety,
                needs_operator_review=True,
                autonomous_approval=False,
                segmentation_unstable=lab.get('segmentation_unstable',False),
                local_terminator_support=lab.get('local_terminator_support'),
                circle_confident=circle_confident,
                phase_consistent=bool(phase_consistent),
                clipped_reference_fraction=saturation)
