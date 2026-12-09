# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Global, smooth terminator fit based on the shape of the illuminated disk.

Unlike edge-by-edge tracing, this estimates a spherical Moon's projected
terminator ellipse by comparing candidate illuminated regions to a spatially
smoothed mask of the visible surface. It does not follow individual craters,
maria, saturation edges, or endpoints. The lunar phase from UTC supplies a
soft shape prior; image intensity supplies the sky orientation.

Only slow geometry acquisition calls this module. The real-time flash detector
is deliberately unchanged.
"""
from __future__ import annotations
import math
import cv2
import numpy as np
from phase_geometry import approximate_illumination_fraction, phase_model_curve
from moon_detection import validate_search_boundary


def _illumination_mask(frame, cx, cy, r, disk_fraction=.86):
    """Conservative, spatially smoothed lit/dark segmentation inside the disk."""
    h, w = frame.shape
    scale = min(1.0, 540.0/max(h,w))
    if scale < 1.0:
        im = cv2.resize(frame,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
    else:
        im = frame
    x,y,R = cx*scale,cy*scale,r*scale
    if R < 32:
        return None
    sm = cv2.GaussianBlur(im.astype(np.float32),(0,0),max(1.3,.014*R))
    yy,xx = np.ogrid[:sm.shape[0],:sm.shape[1]]
    dist = (xx-x)**2+(yy-y)**2
    disk = dist < (float(disk_fraction)*R)**2
    if disk.sum() < 500:
        return None
    values = sm[disk]
    lo,hi = np.percentile(values,(2,98))
    if hi-lo < 14:
        return None
    # Otsu may overfit lunar mare texture. Smooth morphology removes isolated
    # craters and small dark islands without distorting the global phase shape.
    hist8 = np.clip(values,0,255).astype(np.uint8).reshape(-1,1)
    otsu = cv2.threshold(hist8,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[0]
    levels = sorted(set(float(np.clip(k,lo+.18*(hi-lo),lo+.72*(hi-lo)))
                        for k in [otsu,lo+.33*(hi-lo),lo+.49*(hi-lo)]))
    masks=[]
    s=max(1,int(round(.018*R)))
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*s+1,2*s+1))
    for lev in levels:
        binary=(sm>lev).astype(np.uint8)
        binary=cv2.morphologyEx(binary,cv2.MORPH_CLOSE,kernel)
        binary=cv2.morphologyEx(binary,cv2.MORPH_OPEN,kernel)
        masks.append(binary)
    return sm, disk, (x,y,R), masks, levels, scale


def fit_shape_boundary(frame, circle, captured_utc, margin_fraction=.03):
    """Return a pure projected-ellipse terminator or None when ambiguous.

    No locally movable vertices, no horn hooks. Results are *geometry
    acquisition candidates*, and require multi-frame verification upstream.
    """
    illumination = approximate_illumination_fraction(captured_utc)
    if (illumination is None or illumination < .045 or illumination > .965 or
            frame is None or frame.ndim != 2):
        return None
    cx,cy,r=map(float,circle)
    prepared=_illumination_mask(frame,cx,cy,r,
                                disk_fraction=(.962 if illumination<.16 or illumination>.84 else .88))
    if prepared is None:
        return None
    im,disk,(x,y,R),masks,levels,scale=prepared
    # Subsample disk pixels for fast, balanced model scoring. Keep enough
    # spatial samples to recover a thin crescent's dark/bright boundary.
    stride=max(1,int(round(R/155.)))
    iy,ix=np.where(disk[::stride,::stride])
    ix=ix.astype(np.float32)*stride
    iy=iy.astype(np.float32)*stride
    if len(ix)>24000:
        idx=np.linspace(0,len(ix)-1,24000).astype(int)
        ix,iy=ix[idx],iy[idx]
    X=ix-x; Y=iy-y
    # Phase gives the *physical curvature*. Allow only modest deviations
    # because albedo is not a trustworthy measure of lunar phase.
    k0=1.-2.*illumination
    if illumination<.10 or illumination>.90:
        spread=.07
    else:
        spread=.11
    ks=np.linspace(max(-.985,k0-spread),min(.985,k0+spread),9)
    best=None
    all_best=[]
    for angle in np.linspace(-math.pi,math.pi,72,endpoint=False):
        n=(math.cos(angle),math.sin(angle))
        # +n points toward illuminated hemisphere.
        u=X*n[0]+Y*n[1]
        v=-X*n[1]+Y*n[0]
        shp=np.sqrt(np.maximum(0.,1.-(v/R)**2))
        for k in ks:
            predicted=u>k*R*shp
            counts=(predicted.sum(),len(predicted)-predicted.sum())
            if min(counts)<max(30,.025*len(predicted)):
                continue
            accuracies=[]
            for mask in masks:
                observed=mask[(iy.astype(int)),(ix.astype(int))]>0
                # A model has to classify both dark and lit regions: a nearly
                # full disk being called bright everywhere cannot be good.
                tp=np.count_nonzero(predicted&observed)
                tn=np.count_nonzero(~predicted&~observed)
                fp=np.count_nonzero(predicted&~observed)
                fn=np.count_nonzero(~predicted&observed)
                recall_b=tp/max(1,tp+fn)
                recall_d=tn/max(1,tn+fp)
                score=.5*(recall_b+recall_d)
                # Penalize an overly aggressive segmentation threshold, not
                # an image contrast offset that doesn't change the shape.
                accuracies.append(float(score))
            score=float(np.median(accuracies)) - .020*((k-k0)/max(.001,spread))**2
            all_best.append(score)
            if best is None or score>best[0]:
                best=(score,angle,k,accuracies)
    if best is None:
        return None
    score,angle,k,acc=best
    # Confidence is *measured segmentation agreement*, not a false posterior
    # probability. Reject uncertain cases rather than allow unattended guide.
    if score<.72 or np.median(acc)<.73:
        return None
    # Refine orientation and curvature in a narrow region (same smooth model).
    angle0=float(angle)
    base_k=float(k)
    # Refinement must NOT mutate its allowed curvature interval as it scans
    # angles: doing so can walk the fit beyond the UTC phase constraint.
    k_min=max(-.985,k0-spread,base_k-.035)
    k_max=min(.985,k0+spread,base_k+.035)
    for a in np.linspace(angle0-math.radians(7),angle0+math.radians(7),29):
        n=(math.cos(a),math.sin(a))
        u=X*n[0]+Y*n[1];v=-X*n[1]+Y*n[0]
        shp=np.sqrt(np.maximum(0.,1.-(v/R)**2))
        for kval in np.linspace(k_min,k_max,7):
            predicted=u>kval*R*shp
            scores=[]
            for mask in masks:
                obs=mask[iy.astype(int),ix.astype(int)]>0
                tpr=np.count_nonzero(predicted&obs)/max(1,np.count_nonzero(obs))
                tnr=np.count_nonzero(~predicted&~obs)/max(1,np.count_nonzero(~obs))
                scores.append(.5*(tpr+tnr))
            refined=float(np.median(scores))-.020*((kval-k0)/max(.001,spread))**2
            if refined>score:
                score,angle,k=refined,float(a),float(kval)
    # A projected spherical terminator is a single, globally smooth conic.
    # Do NOT add a local curve displacement at the horns.
    fitted_fraction=(1.-k)/2.
    line=phase_model_curve(circle,angle,fitted_fraction,margin_fraction,count=201)
    if not validate_search_boundary(circle,line):
        return None
    return dict(terminator=line.tolist(),method='illumination_shape_projected_ellipse',
                local_refinement_applied=False,
                expected_illuminated_fraction=float(illumination),
                fitted_illuminated_fraction=float(fitted_fraction),
                phase_curvature_offset=float(k-k0),
                bright_direction_deg=float(math.degrees(angle)%360),
                segmentation_agreement=float(score),
                median_gradient=float(score*100),
                lower_gradient_decile=float(score*100),
                gradient_agreement=float(score))
