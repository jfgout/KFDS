# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Reference-image verification of the *search* boundary against lunar light.

The phase model supplies the Moon's physical terminator.  A fixed percentage
of lunar radius is NOT sufficient to ensure that the flash-search boundary is
outside visibly illuminated terrain.  This module moves a smooth curve toward
the actual dark side until its *brightward safety probe* is also dark.

The result remains a proposal requiring the view/review workflow.  If the
reference exposure cannot verify the dark side, it explicitly refuses to
certify the curve instead of trusting a visually persuasive phase ellipse.
"""
from __future__ import annotations

import math
import cv2
import numpy as np


def safe_dark_boundary(frame, circle, physical_curve, bright_angle_deg,
                       margin_fraction=0.03, max_shift_fraction=0.19):
    """Return (new_curve, diagnostics).  The returned curve is ALWAYS provisional.

    For each candidate translation along the *dark*-side normal, test a nearby
    curve that is ``margin_fraction * lunar_radius`` closer to the illuminated
    hemisphere.  Its brightness must be at the local dark-side level over the
    large majority of sampled cross sections.  Thus the requested buffer is
    beyond the observed bright edge, not merely beyond an uncertain model.

    All points use camera ROI coordinates. The projected-ellipse envelope pins
    the horns exactly and keeps one globally smooth arc. The correction is
    intentionally bounded; an inconsistent phase/limb fit requires manual
    review rather than an arbitrary search boundary.
    """
    points = np.asarray(physical_curve, dtype=np.float64)
    if (frame is None or np.asarray(frame).ndim != 2 or points.ndim != 2 or
            points.shape[1] != 2 or len(points) < 30):
        return None, dict(verified=False, reason='invalid_reference_or_curve')
    cx, cy, r = map(float, circle)
    if r <= 25 or not np.isfinite(points).all() or not np.isfinite([cx,cy,r,bright_angle_deg]).all():
        return None, dict(verified=False, reason='invalid_lunar_geometry')
    margin = float(np.clip(margin_fraction, 0., .08))
    max_shift = float(np.clip(max_shift_fraction, margin, .23))
    bright = np.array([math.cos(math.radians(bright_angle_deg)),
                       math.sin(math.radians(bright_angle_deg))], np.float64)
    chord = points[-1] - points[0]
    chord_length = np.linalg.norm(chord)
    if chord_length < 1.5 * r:
        return None, dict(verified=False, reason='short_horn_chord')
    tangent = chord / chord_length
    v = (points - [cx,cy]) @ tangent / r
    envelope = np.sqrt(np.maximum(0., 1. - np.clip(v,-1,1)**2))
    envelope[0] = envelope[-1] = 0.

    # Evenly spaced chord profiles (rather than uniformly spaced ellipse angle)
    # keep the score from overweighting the poorly constrained lunar horns.
    indices = np.array([int(np.argmin(abs(v-v0)))
                        for v0 in np.linspace(-.78,.78,85)],dtype=int)
    indices = np.unique(indices)
    p = points[indices]
    e = envelope[indices]
    h,w = frame.shape
    sm = cv2.GaussianBlur(np.asarray(frame,np.float32), (0,0), max(1.2,.010*r))

    def values(q):
        q = np.asarray(q,float)
        inside = ((q[:,0] > 3)&(q[:,0] < w-4)&
                  (q[:,1] > 3)&(q[:,1] < h-4)&
                  (np.sum((q-[cx,cy])**2,axis=1) < (.975*r)**2))
        val = cv2.remap(sm,q[:,0].astype(np.float32).reshape(1,-1),
                        q[:,1].astype(np.float32).reshape(1,-1),
                        cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,
                        borderValue=0).ravel().astype(float)
        val[~inside] = np.nan
        return val

    # Near a very thin crescent or a near-full Moon, one hemisphere's
    # available chord width is narrow. Keep reference probes INSIDE the
    # physical disk instead of reading black sky across the lunar limb.
    center_subset = np.abs(v)<.18
    k = float(np.median(((points[center_subset]-[cx,cy])@bright)/r))
    dark_gap = min(.22,max(.025,.64*(1.+k)))
    lit_gap = min(.19,max(.025,.64*(1.-k)))
    dark_sample = values(p - dark_gap*r*e[:,None]*bright)
    lit_sample = values(p + lit_gap*r*e[:,None]*bright)
    good = np.isfinite(dark_sample)&np.isfinite(lit_sample)
    if good.sum() < 33:
        return None, dict(verified=False, reason='insufficient_internal_dark_and_lit_probes')
    dark_level = float(np.median(dark_sample[good]))
    lit_level = float(np.median(lit_sample[good]))
    contrast = lit_level - dark_level
    if contrast < 20.:
        return None, dict(verified=False, reason='cannot_verify_which_side_is_bright',
                          reference_contrast_adu=round(contrast,1))
    # A low brightness threshold excludes the twilight/glare area as well as
    # saturated surface features.  The 10% transition level is intentionally
    # nearer the dark floor than the bright plateau.
    threshold = float(dark_level + max(8.,.10*contrast))
    threshold = min(threshold, dark_level+30.)
    min_valid = max(31,int(.70*len(indices)))
    selected = None
    measured_dark_fraction = None
    # The test probe sits 'margin' closer to bright than the proposed boundary.
    # A successful test therefore includes the requested dark-side buffer.
    for shift in np.arange(margin,max_shift+0.002,0.004):
        proposed = points - shift*r*envelope[:,None]*bright
        proposed[0],proposed[-1] = points[0],points[-1]
        if np.any(np.linalg.norm(proposed[1:-1]-[cx,cy],axis=1)>r*(1+1e-5)):
            continue
        verification = values(p - (shift-margin)*r*e[:,None]*bright)
        valid = np.isfinite(verification)&good
        if valid.sum()<min_valid:
            continue
        fraction = float(np.mean(verification[valid] <= threshold))
        if fraction >= .87:
            selected = (proposed,float(shift))
            measured_dark_fraction=fraction
            break
    diagnostic = dict(verified=bool(selected),
                      reference_contrast_adu=round(contrast,1),
                      reference_dark_adu=round(dark_level,1),
                      reference_lit_adu=round(lit_level,1),
                      dark_threshold_adu=round(threshold,1),
                      requested_margin_fraction=margin,
                      max_shift_fraction=max_shift)
    if selected is None:
        diagnostic['reason']='illuminated_pixels_reach_boundary_even_after_maximum_darkward_shift'
        return None, diagnostic
    new, shift = selected
    diagnostic.update(reason='image_verified_darkward_buffer',
                      dark_fraction=round(measured_dark_fraction,3),
                      total_darkward_shift_fraction=round(shift,4))
    return new, diagnostic
