# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Conservative local lunar-terminator refinement (offline research prototype).

The physical model is a single projected ellipse. Local residuals are permitted
only when supported by a coherent bright-to-dark edge across many positions.
A low-degree smooth correction, multiplied by a vanishing horn envelope,
prevents arbitrary hooks or noise-following near the horns.
"""
from __future__ import annotations
import numpy as np
import cv2
from scipy.optimize import least_squares


def _sample(sm: np.ndarray, xx, yy):
    x=np.asarray(xx,np.float32).reshape(1,-1)
    y=np.asarray(yy,np.float32).reshape(1,-1)
    return cv2.remap(sm,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT101).reshape(-1)


def _profile_data(gray, circle, bright_angle, k, *, nprofiles=37):
    cx,cy,r=map(float,circle)
    h,w=gray.shape[:2]
    # Broad smoothing reduces terrain/crater edges but retains the low-frequency
    # illumination falloff on either side of the projected terminator.
    sigma=max(1.4,min(8.,.014*r))
    sm=cv2.GaussianBlur(gray.astype(np.float32),(0,0),sigma)
    n=np.array([np.cos(bright_angle),np.sin(bright_angle)],np.float32)
    t=np.array([-n[1],n[0]],np.float32)
    v=np.linspace(-.88,.88,nprofiles).astype(np.float32)
    base=np.array([cx,cy],np.float32)[None,:]+(r*k*np.sqrt(1-v*v))[:,None]*n[None,:]+(r*v)[:,None]*t[None,:]
    # Do not fit a local curve when the original line is off the image.
    keep=((base[:,0]>4)&(base[:,0]<w-5)&(base[:,1]>4)&(base[:,1]<h-5))
    delta=np.linspace(-.145*r,.145*r,55,dtype=np.float32)
    gap=float(max(1.5,min(10.,.020*r)))
    x=base[:,0,None]+n[0]*delta[None,:]
    y=base[:,1,None]+n[1]*delta[None,:]
    # Positive gradient from dark->lit along the estimated bright-side axis.
    inside=_sample(sm,x+n[0]*gap,y+n[1]*gap).reshape(x.shape)
    outside=_sample(sm,x-n[0]*gap,y-n[1]*gap).reshape(x.shape)
    grad=inside-outside
    valid=((x>6)&(x<w-7)&(y>6)&(y<h-7))&keep[:,None]
    grad[~valid]=np.nan
    return v,delta,grad,base,keep


def refine(gray, circle, bright_angle_deg, illuminated_fraction, base_curve=None):
    """Return (curve, diagnostics); always refuses large or locally spiky edits.

    The refinement may be *skipped*. Lack of measurable image contrast should
    not be 'fixed' by inventing a terminator from clipped pixels.
    """
    from geometry import smooth_terminator
    if illuminated_fraction is None:
        return base_curve,dict(applied=False,reason='no_illumination_fraction')
    if bright_angle_deg is None:
        return base_curve,dict(applied=False,reason='no_bright_direction')
    a=float(np.deg2rad(bright_angle_deg))
    k=float(1-2*illuminated_fraction)
    curve=np.asarray(smooth_terminator(circle,a,k),float)
    r=float(circle[2]); n=np.array([np.cos(a),np.sin(a)])
    if r<35 or k>=.97 or k<=-.97:
        return curve.tolist(),dict(applied=False,reason='extreme_phase')
    x,delta,grad,base,keep=_profile_data(gray,circle,a,k)
    if np.count_nonzero(keep)<22:
        return curve.tolist(),dict(applied=False,reason='insufficient_visible_curve')
    # Select candidate transitions close to physical model; large offsets and
    # weak single-point gradients are heavily penalized.
    max_grad=np.nanmax(np.where(np.isfinite(grad),grad,-1e8),axis=1)
    median_grad=np.nanmedian(np.where(np.isfinite(grad),grad,np.nan),axis=1)
    # Relative contrast significance rather than a fixed intensity threshold.
    residual=grad-np.nanmedian(grad,axis=1,keepdims=True)
    noise=np.nanmedian(np.abs(residual),axis=1)*1.4826
    noise=np.maximum(noise,2.0)
    # Penalize far-away peaks, especially at an endpoint.
    penalty=(np.abs(delta)[None,:]/max(1,r))**2*80.0
    penalized=np.where(np.isfinite(grad),grad-penalty,-1e8)
    # 2D index search; ignore profiles whose peak is not markedly different
    # from the other candidate gradients.
    peaks=np.argmax(penalized,axis=1)
    peakval=grad[np.arange(len(x)),peaks]
    proposed=delta[peaks]
    significance=(peakval-median_grad)/noise
    strong=keep & (peakval>=7.0) & (significance>=1.35) & (np.abs(proposed)<=.12*r)
    # Reject isolated peaks via a 5-point, low-amplitude smooth trend.
    if strong.sum()<int(len(x)*.50):
        return curve.tolist(),dict(applied=False,reason='too_few_supported_profiles',n_profiles=int(strong.sum()))
    from scipy.ndimage import median_filter
    # This isn't a segmentation of the whole Moon: only a smooth residual.
    proposal=proposed.copy()
    proposal[~strong]=np.nan
    if strong.sum():
        interpolated=np.interp(np.arange(len(x)),np.flatnonzero(strong),proposal[strong])
        trend=median_filter(interpolated,size=5,mode='nearest')
        consistent=strong & (np.abs(proposal-trend) < .048*r)
    else: consistent=strong
    if consistent.sum()<int(len(x)*.50):
        return curve.tolist(),dict(applied=False,reason='incoherent_local_edges',n_profiles=int(consistent.sum()))
    # A smooth, low-degree deformation anchored to the original lunar horns:
    # t in [-1,1], envelope (1-t^2)^2 ensures zero displacement and zero
    # first derivative at each horn, unlike piecewise tapers.
    B=np.stack([np.ones_like(x),x,(2*x*x-.66)],axis=1)*((1-x*x)**2)[:,None]
    p=B[consistent]; yy=proposal[consistent]
    weights=np.clip((significance[consistent]/3),.4,1.5)
    lam=max(1.2, .48*np.sqrt(int(consistent.sum())))  # physical prior without suppressing all corrections
    fun=lambda c: np.r_[((p@c-yy)*weights),c*np.array([lam*.70,lam*1.1,lam*1.4])]
    sol=least_squares(fun,[0.,0.,0.],bounds=(-.17*r,.17*r),max_nfev=80)
    coeff=sol.x
    # Base ellipse is parameterized by angle, not uniform chord distance.
    v=np.sin(np.linspace(-np.pi/2,np.pi/2,len(curve)))
    shift=(np.stack([np.ones_like(v),v,(2*v*v-.66)],axis=1)@coeff)*((1-v*v)**2)
    if np.max(np.abs(shift))>.085*r:
        return curve.tolist(),dict(applied=False,reason='suggested_displacement_too_large',peak=float(np.max(np.abs(shift))))
    newcurve=curve+shift[:,None]*n[None,:]
    # Cross-check that the shift improves contrast in the sampled profiles,
    # not just LSQ error from spurious local albedo features.
    predicted=(B@coeff)
    old_err=np.median(np.abs(yy))
    new_err=np.median(np.abs((p@coeff)-yy))
    improvement=(old_err-new_err)/max(1.,old_err)
    if improvement<.13 or max(abs(shift))<.0035*r:
        return curve.tolist(),dict(applied=False,reason='no_significant_support',n_profiles=int(consistent.sum()),relative_improvement=float(improvement))
    return newcurve.tolist(),dict(applied=True,reason='supported_smooth_adjustment',
                                n_profiles=int(consistent.sum()),n_total=len(x),
                                relative_improvement=float(improvement),
                                max_shift_px=float(np.max(np.abs(shift))),
                                coefficients_px=coeff.tolist(),
                                profile_offsets_px=proposed.tolist(),
                                profile_support=consistent.tolist())
