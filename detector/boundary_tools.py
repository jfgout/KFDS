# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Conservative global offset helpers for manually approved lunar boundaries.

All coordinates are expressed in camera ROI pixels.  These functions are
independent of Qt and camera SDKs and can be tested with synthetic images.
"""
from __future__ import annotations

import math
import numpy as np


def _curve_chord_normal(curve):
    pts = np.asarray(curve, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 8:
        return None
    chord = pts[-1] - pts[0]
    length = np.linalg.norm(chord)
    if not np.isfinite(length) or length < 1:
        return None
    return np.array([-chord[1], chord[0]], dtype=np.float64) / length


def infer_dark_normal(circle, curve, sample, image_shape):
    """Infer which side of a terminator is dark using live camera pixels.

    ``sample(x, y)`` returns grayscale brightness at a pixel, or None.  A
    verified sign matters: without image evidence we MUST NOT guess which
    way the user's 'toward dark' control should move.
    """
    cx, cy, r = map(float, circle)
    normal = _curve_chord_normal(curve)
    if normal is None or r <= 0:
        return None
    height, width = image_shape
    pts = np.asarray(curve, dtype=np.float64)
    differences = []
    for u in np.linspace(.17, .83, 13):
        i = int(round(u * (len(pts)-1)))
        for gap in (.10*r, .16*r, .22*r):
            p = pts[i]
            left, right = p - normal*gap, p + normal*gap
            if any((q[0] < 1 or q[0] >= width-1 or q[1] < 1 or q[1] >= height-1
                    or np.linalg.norm(q - [cx, cy]) > .95*r) for q in (left, right)):
                continue
            a = sample(int(round(left[0])), int(round(left[1])))
            b = sample(int(round(right[0])), int(round(right[1])))
            if a is not None and b is not None:
                differences.append(float(b)-float(a))
    if len(differences) >= 7:
        difference = float(np.median(differences))
        if abs(difference) >= 5:
            return normal if difference < 0 else -normal

    # When the boundary is already far inside the dark hemisphere, direct
    # two-sided samples can be similarly faint. The overall illuminated-side
    # centroid provides a second, independent estimate.
    yy, xx = np.mgrid[-.80:.801:17j, -.80:.801:17j]
    offsets = np.column_stack((xx.ravel(), yy.ravel())) * r
    offsets = offsets[np.sum(offsets**2, axis=1) <= (.79*r)**2]
    weights = []
    valid_positions = []
    for d in offsets:
        x, y = cx+d[0], cy+d[1]
        if 0 <= x < width and 0 <= y < height:
            value = sample(int(round(x)), int(round(y)))
            if value is not None:
                valid_positions.append(d)
                weights.append(float(value))
    if len(weights) < 65:
        return None
    val = np.asarray(weights, float)
    w = np.clip(val-np.percentile(val, 20), 0, None)
    if w.sum() < 1e-6:
        return None
    direction = np.average(valid_positions, weights=w, axis=0)
    projection = float(np.dot(direction, normal))
    if abs(projection) < .035*r:
        return None
    return -normal if projection > 0 else normal


def shift_curve(circle, curve, dark_normal, delta_radius_fraction):
    """Move an entire boundary into/out of darkness, pinning both horns.

    Use the same square-root profile as a projected lunar terminator,
    so shifting a conic produces ANOTHER smooth conic, rather than a curve
    with an artificial short, sharp return to the horns. Endpoints remain
    pinned to the physical limb. Existing small manual point edits persist.
    """
    cx, cy, r = map(float, circle)
    pts = np.asarray(curve, dtype=np.float64)
    normal = _curve_chord_normal(pts)
    direction = np.asarray(dark_normal, dtype=float)
    if (normal is None or direction.shape != (2,) or not np.isfinite(direction).all()
            or not np.isfinite([cx,cy,r,delta_radius_fraction]).all() or r <= 10):
        return None
    if abs(float(delta_radius_fraction)) > .15:
        return None
    # Reproject to the normal of the *current* chord to avoid unintentional
    # shearing after manually dragging endpoints.
    sign = np.sign(float(np.dot(normal, direction)))
    if sign == 0:
        return None
    n = normal*sign
    tangent = (pts[-1]-pts[0])/np.linalg.norm(pts[-1]-pts[0])
    half_chord = .5*np.linalg.norm(pts[-1]-pts[0])
    midpoint = (pts[0]+pts[-1])*.5
    v = (pts-midpoint)@tangent/half_chord
    envelope = np.sqrt(np.maximum(0.0, 1.0-np.clip(v,-1.,1.)**2))
    proposal = pts + (float(delta_radius_fraction)*r*envelope)[:,None]*n
    proposal[0], proposal[-1] = pts[0], pts[-1]
    if np.any(np.linalg.norm(proposal[1:-1] - [cx, cy],axis=1) > r * (1. + 1.e-4)):
        return None
    return proposal


def regularize_automatic_boundary(circle, curve, count=201):
    """Replace an automatic, possibly hooked terminator with one smooth conic.

    The frozen/manual geometry is never passed through this function: user
    control points remain intact. In automatic mode the illuminated horns
    establish the chord orientation; the interior curve determines a single
    curvature parameter. This is deliberately a *loose smooth fit*, as
    preferred to local crater-fitting hooks or a narrow false arc.
    """
    c = np.asarray(circle[:2],float)
    r = float(circle[2])
    p = np.asarray(curve,float)
    if (r <= 10 or p.ndim != 2 or p.shape[1] != 2 or len(p)<12
            or not np.isfinite(p).all()):
        return None
    end_diff=p[-1]-p[0]
    length=float(np.linalg.norm(end_diff))
    if length<1.50*r:
        return None
    tangent=end_diff/length
    # phase_model_curve constructs tangent as (-ny,nx), so choose the
    # normal whose derived tangent matches the supplied endpoint ordering.
    normal=np.array([tangent[1],-tangent[0]])
    rel=p-c
    v=rel@tangent
    u=rel@normal
    good=(np.abs(v)<.78*r)
    if np.count_nonzero(good)<max(10,int(.27*len(p))):
        return None
    shape=np.sqrt(np.maximum(.05,1-(v[good]/r)**2))
    ratios=(u[good]/shape)/r
    k=float(np.median(ratios))
    # A wildly distorted local curve should not be turned into trusted lunar
    # geometry by smoothing; better to display a provisional circle only.
    if not np.isfinite(k) or abs(k)>.965:
        return None
    # A phase model ellipse is the smoothest physically sensible model.
    from phase_geometry import phase_model_curve
    theta=float(np.arctan2(normal[1],normal[0]))
    result=phase_model_curve((float(c[0]),float(c[1]),r),theta,
                             (1.-k)/2.,margin_fraction=0.0,count=count)
    from moon_detection import validate_search_boundary
    return result if validate_search_boundary(circle,result) else None
