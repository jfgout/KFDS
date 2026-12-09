# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Phase-aware physical priors for initial (slow) lunar geometry acquisition.

This is intentionally separate from the real-time detector. The estimates use
low-order solar/lunar longitudes, adequate as a *broad consistency prior* but
not accurate high-precision lunar ephemerides. Camera orientation still comes
from the image. If evidence is weak, fail closed: circle-only manual approval.
"""
from __future__ import annotations

from datetime import datetime, timezone
import math
import numpy as np
import cv2


def approximate_illumination_fraction(captured_utc):
    """Estimate the illuminated fraction without network or ephemeris files.

    Uses compact low-order lunar and solar ecliptic-longitude expansions. This
    is deliberately a *prior* with generous angular/curvature tolerance, not
    an authoritative ephemeris or a solution for the camera's orientation.
    """
    if isinstance(captured_utc, str):
        when = datetime.fromisoformat(captured_utc.replace('Z', '+00:00'))
    elif isinstance(captured_utc, datetime):
        when = captured_utc
    else:
        return None
    if when.tzinfo is None:
        return None
    when = when.astimezone(timezone.utc)
    d = when.timestamp() / 86400. + 2440587.5 - 2451545.
    g = math.radians((357.528 + .9856003*d) % 360.)
    mean_sun = (280.460 + .9856474*d) % 360.
    sun = mean_sun + 1.915*math.sin(g) + .020*math.sin(2*g)
    lm = (218.316 + 13.176396*d) % 360.
    mm = math.radians((134.963 + 13.064993*d) % 360.)
    dd = math.radians((297.850 + 12.190749*d) % 360.)
    moon = (lm + 6.289*math.sin(mm) + 1.274*math.sin(2*dd-mm)
            + .658*math.sin(2*dd) + .214*math.sin(2*mm)
            - .186*math.sin(g))
    # Earth-Moon-Sun phase angle differs slightly from geocentric elongation.
    elongation = math.radians((moon - sun) % 360.)
    return float(np.clip((1. - math.cos(elongation)) * .5, 0., 1.))


def phase_model_curve(circle, bright_angle, illumination, margin_fraction=0.03, count=181):
    """Projected elliptical lunar terminator with curvature set by phase.

    If f=0.5, curvature=0 (half-Moon). For gibbous f>0.5, it bulges
    toward the dark side. The safety margin also shifts toward the dark side.
    """
    cx, cy, r = map(float, circle)
    n = np.array([math.cos(bright_angle), math.sin(bright_angle)])
    t = np.array([-n[1], n[0]])
    # Parametrize the projected ellipse uniformly in angle, NOT linearly
    # across its chord. Uniform chord spacing makes enormous geometric jumps
    # close to each horn, which appear as hooks after polyline processing.
    theta = np.linspace(np.pi, 0.0, int(count))
    v = r * np.cos(theta)
    k = (1. - 2.*float(illumination) - float(margin_fraction))*r
    u = k * np.sin(theta)
    points = np.array([cx,cy])[:,None] + n[:,None]*u + t[:,None]*v
    return points.T


def phase_curvature_error(circle, terminator, bright_angle,
                          illumination, margin_fraction=0.03):
    """Dimensionless difference between a drawn arc and expected phase.

    Untrusted curves can have arbitrary shape. Compare their central 60% to
    the phase-predicted ellipse along a bright-side normal. The endpoints are
    excluded because their small cos factor amplifies noise enormously.
    """
    pts = np.asarray(terminator, float)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts)<10:
        return float('inf')
    cx,cy,r=map(float,circle)
    if r<=1 or not np.isfinite(pts).all():
        return float('inf')
    n = np.array([math.cos(bright_angle),math.sin(bright_angle)])
    t = np.array([-n[1],n[0]])
    offsets=pts-[cx,cy]
    v=offsets@t
    keep=np.abs(v)<.63*r
    if np.count_nonzero(keep)<max(7,int(.18*len(pts))):
        return float('inf')
    denom=np.sqrt(np.maximum(.1,1.-(v[keep]/r)**2))
    measured=np.median((offsets[keep]@n)/denom)/r
    expected=1.-2.*illumination-float(margin_fraction)
    return float(abs(measured-expected))


def _refine_phase_boundary_locally(frame, circle, angle, physical_curve):
    """Try a bounded, smooth refinement of the physical terminator.

    The phase model sets the global shape. We only refine it when a majority
    of sampled sections show a coherent transition from dark to bright near
    the predicted curve. Individual craters/maria are rejected as outliers.

    Returns a per-vertex displacement along the bright-side normal in camera
    pixels, or None when the image does not support refinement. The result is
    tapered to zero at both horns.
    """
    if frame is None or frame.ndim != 2:
        return None
    cx,cy,r=map(float,circle)
    h0,w0=frame.shape
    scale=min(1., 760./max(h0,w0))
    if scale<1.:
        im=cv2.resize(frame,(int(round(w0*scale)),int(round(h0*scale))),
                      interpolation=cv2.INTER_AREA)
    else:
        im=frame
    img=cv2.GaussianBlur(np.asarray(im,dtype=np.float32),(0,0),2.2)
    h,w=img.shape
    c=np.asarray([cx,cy],float)*scale
    rs=r*scale
    if rs<35.:
        return None
    curve=np.asarray(physical_curve,float)*scale
    n=np.array([math.cos(angle),math.sin(angle)],dtype=np.float32)
    indices=np.linspace(.14*(len(curve)-1),.86*(len(curve)-1),93).astype(int)
    pts=curve[indices].astype(np.float32)
    steps=np.linspace(-.085*rs,.085*rs,23,dtype=np.float32)
    gap=max(2.,min(5.,.014*rs))
    scan=pts[:,None,:]+steps[None,:,None]*n
    def sample(arr):
        return cv2.remap(img,arr[:,:,0].astype(np.float32),
                         arr[:,:,1].astype(np.float32),cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    bright=scan+n*(gap)
    dark=scan-n*(gap)
    valid=((bright[:,:,0]>3)&(bright[:,:,0]<w-4)&
           (bright[:,:,1]>3)&(bright[:,:,1]<h-4)&
           (dark[:,:,0]>3)&(dark[:,:,0]<w-4)&
           (dark[:,:,1]>3)&(dark[:,:,1]<h-4)&
           (np.sum((bright-c)**2,axis=2)<(.95*rs)**2)&
           (np.sum((dark-c)**2,axis=2)<(.95*rs)**2))
    grad=sample(bright)-sample(dark)
    # A narrow, predicted-region prior reduces the chance of snapping onto a
    # distant mare or crater wall. The weighting does not invent an edge.
    penalty=2.5*(np.abs(steps)/max(rs,.1)/.085)**2
    value=np.where(valid,grad-penalty[None,:],-1.e5)
    best_index=np.argmax(value,axis=1)
    peak=grad[np.arange(len(indices)),best_index]
    optimum=steps[best_index]
    evidence=(peak>=6.0)&valid[np.arange(len(indices)),best_index]
    if np.count_nonzero(evidence)<.57*len(indices):
        return None
    selected=optimum[evidence]
    # Strong local features can produce scatter or incoherent shifts; in that
    # case the reliable phase model is preferable to a misleading 'refinement'.
    if np.std(selected)> .043*rs or np.abs(np.median(selected))>.065*rs:
        return None
    x=(indices/(len(curve)-1)).astype(float)
    y=optimum.astype(float)
    weights=evidence.astype(float)
    try:
        coeff=np.polyfit(x[evidence]-.5,y[evidence],deg=2)
        for _ in range(2):
            fitted=np.polyval(coeff,x-.5)
            inlier=evidence & (np.abs(y-fitted)<.037*rs)
            if np.count_nonzero(inlier)<.49*len(indices):
                return None
            coeff=np.polyfit(x[inlier]-.5,y[inlier],deg=2)
        all_u=np.linspace(0,1,len(curve))
        smooth=np.polyval(coeff,all_u-.5)
        smooth=np.clip(smooth,-.055*rs,.055*rs)
        # The endpoints physically intersect the limb; no local brightness
        # feature should be allowed to move them off the lunar circumference.
        # Zero first derivative at both horns: avoid end hooks when the
        # locally refined curve rejoins the rigid lunar circumference.
        smooth*=np.sin(np.pi*all_u)**2
        if np.median(peak[inlier])<7.:
            return None
        return smooth/scale
    except (np.linalg.LinAlgError,ValueError):
        return None


def fit_phase_constrained_boundary(frame, circle, captured_utc, margin_fraction=.03):
    """Fit orientation of a lunar-phase constrained ellipse against actual data.

    The expected curvature comes from time, not local image gradients. We
    restrict curvature to +/-0.11 lunar radii, then score *broad* contrast
    on both sides of that physical curve. This avoids bright-crater edges and
    the near-straight-chord bias of the old unconstrained gradient search.
    Reject low-contrast frames rather than inventing an unattended fit.
    """
    f=approximate_illumination_fraction(captured_utc)
    if f is None or f < .065 or f > .935:
        return None
    if frame is None or frame.ndim != 2:
        return None
    H,W=frame.shape
    scale=min(1., 780./max(H,W))
    im=(cv2.resize(frame,(max(1,round(W*scale)), max(1,round(H*scale))),
                   interpolation=cv2.INTER_AREA) if scale<1. else frame)
    cx,cy,r=np.asarray(circle,dtype=float)*scale
    h,w=im.shape
    if not np.isfinite([cx,cy,r]).all() or r<36:
        return None
    blur=cv2.GaussianBlur(np.asarray(im,np.float32),(0,0),max(2.5,.055*r))
    yy,xx=np.ogrid[:h,:w]
    disk=(xx-cx)**2+(yy-cy)**2 < (.83*r)**2
    if np.count_nonzero(disk)<400:
        return None
    vals=blur[disk]
    dyn=float(np.percentile(vals,88)-np.percentile(vals,12))
    if dyn < 12.:
        return None
    low=float(np.percentile(vals,15))
    weights=np.maximum(blur-low,0)**1.2 * disk
    tot=float(weights.sum())
    if tot<=0:
        return None
    mx=float((weights*xx).sum()/tot)
    my=float((weights*yy).sum()/tot)
    dx,dy=mx-cx,my-cy
    if np.hypot(dx,dy)<.045*r:
        return None
    direction=math.atan2(dy,dx)
    v=np.linspace(-.78*r,.78*r,86,dtype=np.float32)
    shp=np.sqrt(np.maximum(0.,1.-(v/r)**2))
    gap=.095*r
    expected_k=1.-2.*f
    candidates=[]
    for angle_off in np.deg2rad(np.linspace(-42.,42.,25)):
        a=direction+float(angle_off)
        n=np.array([math.cos(a),math.sin(a)],dtype=np.float32)
        t=np.array([-n[1],n[0]],dtype=np.float32)
        for delta in np.linspace(-.105,.105,15):
            k=(expected_k+float(delta))*r
            u=k*shp
            points=np.asarray([cx,cy],np.float32)[:,None] + n[:,None]*u + t[:,None]*v
            p_lit=points+n[:,None]*gap
            p_dark=points-n[:,None]*gap
            valid=(np.hypot(p_lit[0]-cx,p_lit[1]-cy)<.92*r)&(
                   np.hypot(p_dark[0]-cx,p_dark[1]-cy)<.92*r)&(
                   p_lit[0]>2)&(p_lit[0]<w-3)&(p_lit[1]>2)&(p_lit[1]<h-3)&(
                   p_dark[0]>2)&(p_dark[0]<w-3)&(p_dark[1]>2)&(p_dark[1]<h-3)
            if int(np.count_nonzero(valid))<54:
                continue
            def sample(points):
                return cv2.remap(blur,points[0].reshape(1,-1).astype(np.float32),points[1].reshape(1,-1).astype(np.float32),
                                 cv2.INTER_LINEAR)[0]
            d=(sample(p_lit)-sample(p_dark))[valid]
            if len(d)<54:
                continue
            agreement=float(np.mean(d>max(2., .018*dyn)))
            q10=float(np.percentile(d,10))
            median=float(np.median(d))
            if agreement<.83 or q10 < max(2.5,.015*dyn) or median < max(5.,.035*dyn):
                continue
            # The low quantile rewards coherent edges instead of bright mare
            # boundaries visible over only a short section of the candidate.
            score=q10+.12*median-6.5*(delta/.105)**2
            candidates.append((score,a,float(delta),agreement,median,q10))
    if not candidates:
        return None
    best=max(candidates,key=lambda x:x[0])
    _,angle,delta,agreement,median,q10=best
    k_observed=expected_k+delta
    # The phase model defines global curvature. Refine only the local boundary
    # position using broad, mutually consistent actual image evidence. When
    # confidence is weak, retain the phase-only model.
    physical=phase_model_curve((cx,cy,r),angle,(1.-k_observed)/2.,0.) / scale
    correction=_refine_phase_boundary_locally(frame,circle,angle,physical)
    line=phase_model_curve((cx,cy,r),angle,(1.-k_observed)/2.,margin_fraction) / scale
    if correction is not None:
        n=np.array([math.cos(angle),math.sin(angle)],dtype=float)
        trial=line+correction[:,None]*n[None,:]
        # Reject local corrections that could push the search mask beyond the
        # actual lunar disk.
        from moon_detection import validate_search_boundary
        if validate_search_boundary(circle, trial):
            line=trial
        else:
            correction=None
    # Return diagnostics rather than a false probability of correctness.
    return dict(terminator=line.tolist(),method=(
                    'phase_constrained_local_refinement' if correction is not None
                    else 'phase_constrained_terminator'),
                local_refinement_applied=bool(correction is not None),
                expected_illuminated_fraction=float(f),
                fitted_illuminated_fraction=float((1.-k_observed)/2.),
                phase_curvature_offset=float(delta),
                bright_direction_deg=float(np.degrees(angle)%360.),
                median_gradient=float(median),lower_gradient_decile=float(q10),
                gradient_agreement=float(agreement))
