# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Offline lunar geometry lab. Does not control a telescope or assume a fit is safe for guiding.

Uses real uploaded images; avoids the colored guide overlays in screenshots. The circle is
estimated from the outside silhouette of the illuminated disk. Terminator is fitted as a
single physical projected conic using *disk-wide* illumination evidence, not local vertices.
"""
from __future__ import annotations
import cv2, numpy as np, math
from scipy.optimize import least_squares


def prepare(bgr, crop_ui=True, max_dim=850):
    """Prepare an original screenshot or grayscale camera frame for fitting."""
    if bgr.ndim == 2:
        rgb=cv2.cvtColor(bgr,cv2.COLOR_GRAY2BGR)
    else: rgb=bgr.copy()
    ox=0; oy=0
    # Screenshots (not raw ZWO frames) may contain Qt controls on the left.
    if crop_ui and rgb.shape[1]>=1450 and rgb.shape[0]>=850:
        ox=320
        rgb=rgb[:,ox:]
    if crop_ui and rgb.shape[1]>=900 and rgb.shape[0]>=750 and rgb.shape[1]/rgb.shape[0]>1.5:
        rgb=rgb[:max(10,rgb.shape[0]-25)]
    # Remove prior red-circle/orange-boundary annotations. Never use their
    # coordinates as training labels or as a fitting prior.
    b,g,r=[rgb[:,:,j].astype(np.int16) for j in range(3)]
    red=(r>110)&(r>g*1.5)&(r>b*1.5)&(g<155)
    orange=(r>130)&(g>55)&(b<120)&(r>g*1.05)&(g>b*1.45)
    cyan=(g>110)&(b>75)&(r<125)&(g>r*1.5)
    annotated=(red|orange|cyan).astype('uint8')*255
    if annotated.any():
        annotated=cv2.dilate(annotated,np.ones((3,3),np.uint8))
        rgb=cv2.inpaint(rgb,annotated,3,cv2.INPAINT_TELEA)
    gray=cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY)
    h,w=gray.shape
    scale=min(1.,max_dim/max(h,w))
    if scale<1:
        gray=cv2.resize(gray,(int(w*scale),int(h*scale)),interpolation=cv2.INTER_AREA)
    return gray,dict(offset_x=ox,offset_y=oy,scale=scale,size=(w,h))


def _circle3(a,b,c):
    A=np.array([2*(b-a),2*(c-a)],float)
    B=np.array([b@b-a@a,c@c-a@a],float)
    try: center=np.linalg.solve(A,B)
    except np.linalg.LinAlgError:return None
    r=float(np.linalg.norm(a-center))
    if not np.isfinite(center).all() or not np.isfinite(r):return None
    return float(center[0]),float(center[1]),r


def _hull_candidates(gray):
    h,w=gray.shape
    sample=gray[::7,::7]
    sky=float(np.percentile(sample,5))
    bright=float(np.percentile(sample,99.5))
    thresholds=sorted(set(int(round(v)) for v in [sky+.17*(bright-sky),sky+.28*(bright-sky),sky+.46*(bright-sky),sky+.65*(bright-sky),sky+.82*(bright-sky),110,160,205,242] if v>sky+12 and v<bright+10))
    retval=[]
    for lev in thresholds:
        mask=(gray>lev).astype('uint8')
        n,ids,stats,centroids=cv2.connectedComponentsWithStats(mask,8)
        if n<2:continue
        areas=stats[1:,cv2.CC_STAT_AREA]
        j=1+int(np.argmax(areas))
        if areas[j-1] < .006*gray.size:continue
        component=(ids==j).astype('uint8')
        contours,_=cv2.findContours(component,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        if not contours:continue
        cnt=max(contours,key=cv2.contourArea)
        hull=cv2.convexHull(cnt)[:,0,:].astype(float)
        if len(hull)<10:continue
        # approximate polygon to avoid dense near-duplicates and to retain broad angular span
        retval.append((lev,hull,component,centroids[j],float(areas[j-1])))
    return retval


def fit_circle(gray, prior=None, seed=7, expected_radius=None):
    """Robust outside-limb circle; does not infer an invisible limb from saturation alone."""
    h,w=gray.shape
    masks=_hull_candidates(gray)
    if not masks:return None
    candidates=[]
    rng=np.random.default_rng(seed)
    lo=max(24.,.21*min(h,w));hi=1.12*max(h,w)
    for lev,hull,mask,cen,area in masks:
        # Random geometric triples from the *convex hull*, not the terminator edge.
        N=len(hull)
        trials=min(1500, max(180, N*12))
        pts=hull
        if N>160:pts=pts[np.linspace(0,N-1,160).astype(int)];N=len(pts)
        # center derived from min enclosing circle is an additional candidate.
        (xc,yc),rr=cv2.minEnclosingCircle(hull.astype('float32').reshape(-1,1,2))
        triples=[(float(xc),float(yc),float(rr))]
        for j in range(trials):
            ind=rng.choice(N,3,replace=False)
            fit=_circle3(*pts[ind])
            if fit is not None:triples.append(fit)
        # Score against hull, rewarding broad inlier arc and high accuracy.
        P=hull
        for cx,cy,r in triples:
            if r<lo or r>hi or (expected_radius is not None and abs(r-expected_radius)>0.20*expected_radius) or cx<-.25*w or cx>1.25*w or cy<-.25*h or cy>1.25*h: continue
            rad=np.hypot(P[:,0]-cx,P[:,1]-cy)
            tol=max(2.2,.012*r)
            fitmask=np.abs(rad-r)<tol
            if np.sum(fitmask)<7:continue
            theta=np.arctan2(P[fitmask,1]-cy,P[fitmask,0]-cx)
            b=np.floor((theta+np.pi)/(2*np.pi)*48).astype('int')%48
            coverage=len(np.unique(b))
            # A real fitted arc should be broad and not just a circle around a crater.
            if coverage<11:continue
            # Penalize distance/score strongly but don't reward candidates purely for size.
            median=float(np.median(np.abs(rad[fitmask]-r)))
            score=coverage-2.5*median/tol + .4*min(1.,area/(np.pi*r*r))*48
            if expected_radius is not None:
                score-=65*abs(r-expected_radius)/max(1,expected_radius)
            if prior is not None:
                px,py,pr=prior
                score-=25*abs(pr-r)/max(1,pr) + 15*np.hypot(cx-px,cy-py)/max(1,pr)
            candidates.append((score,cx,cy,r,lev,coverage,len(P)))
    if not candidates:return None
    candidates.sort(reverse=True)
    # NMS of similar estimates (diverse thresholds) then refine using inlier hull points
    top=candidates[:25]
    best=None
    for score,x,y,r,lev,cov,n in top:
        # gradient evidence must be strongest at an *outer limb*, on available angles.
        angles=np.linspace(-np.pi,np.pi,240,endpoint=False)
        steps=max(2.0,.014*r)
        xi=(x+(r-steps)*np.cos(angles)).astype('float32')
        yi=(y+(r-steps)*np.sin(angles)).astype('float32')
        xo=(x+(r+steps)*np.cos(angles)).astype('float32')
        yo=(y+(r+steps)*np.sin(angles)).astype('float32')
        valid=(xi>2)&(xi<w-3)&(yi>2)&(yi<h-3)&(xo>2)&(xo<w-3)&(yo>2)&(yo<h-3)
        if valid.sum()<20:continue
        sm=cv2.GaussianBlur(gray,(5,5),1).astype('float32')
        inn=cv2.remap(sm,xi.reshape(1,-1),yi.reshape(1,-1),cv2.INTER_LINEAR)[0]
        out=cv2.remap(sm,xo.reshape(1,-1),yo.reshape(1,-1),cv2.INTER_LINEAR)[0]
        diff=inn-out
        good=valid & (diff>max(5.,np.percentile(diff[valid],40)))
        n_good=int(good.sum())
        if n_good<16: continue
        edge_score=float(np.mean(np.clip(diff[good],0,120)))
        combined=score+.12*edge_score
        if best is None or combined>best[0]:best=(combined,x,y,r,lev,cov,n_good,edge_score)
    if best is None:return None
    _,cx,cy,r,lev,cov,ng,edge_score=best
    # refine a circle on selected convex hull edge points from the strongest threshold
    matches=min(masks,key=lambda z:abs(z[0]-lev))
    pts=matches[1]
    d=np.hypot(pts[:,0]-cx,pts[:,1]-cy)
    keep=np.abs(d-r)<max(2.5,.017*r)
    if keep.sum()>=12:
        pts=pts[keep]
        fun=lambda p: np.hypot(pts[:,0]-p[0],pts[:,1]-p[1])-p[2]
        opt=least_squares(fun,[cx,cy,r],loss='soft_l1',f_scale=2,max_nfev=50)
        if opt.success and np.linalg.norm(opt.x[:2]-[cx,cy])<.04*r and abs(opt.x[2]-r)<.04*r:
            cx,cy,r=map(float,opt.x)
    # score confidence on angular coverage; cannot treat as scientifically proven.
    confidence=min(1.,cov/34.) * min(1.,ng/60.)
    return dict(circle=(cx,cy,r),score=float(confidence),outer_limb_coverage_sectors=cov,edge_strength=edge_score,threshold=lev)


def _earthshine_circle(gray, seeds):
    """Independent dark-limb check for saturated crescents with visible Earthshine.

    Search outward from several plausible bright-rim circles, use the dark-side
    radial contrast maxima and reject candidates that do not agree on a long,
    approximately circular arc.  This deliberately does not trust the convex
    hull of the saturated bright region to locate the Moon center.

    Returns an alternative circle with diagnostics, or None. Never approves
    geometry for mount tracking on its own.
    """
    if np.mean(gray >= 245) < .008:
        return None
    h,w=gray.shape
    smooth=cv2.GaussianBlur(gray,(5,5),1.3).astype(np.float32)
    ys,xs=np.where(gray >= 245)
    if len(xs)<150:
        return None
    bright_x,bright_y=float(np.mean(xs)),float(np.mean(ys))
    found=[]
    for cx,cy,r in seeds:
        cx,cy,r=map(float,(cx,cy,r))
        if r < 40 or r > max(h,w):continue
        dark_angle=np.arctan2(bright_y-cy,bright_x-cx)+np.pi
        phi=dark_angle+np.linspace(-1.08,1.08,101)
        radii=np.arange(.78*r,1.23*r,1.5,dtype=np.float32)
        if len(radii)<30:continue
        cs=np.cos(phi).astype(np.float32)[:,None]
        sn=np.sin(phi).astype(np.float32)[:,None]
        xx=(cx+cs*radii[None,:]).astype(np.float32)
        yy=(cy+sn*radii[None,:]).astype(np.float32)
        gap=np.float32(max(4.,min(10.,.022*r)))
        valid=(xx>gap+3)&(xx<w-gap-3)&(yy>gap+3)&(yy<h-gap-3)
        inside=cv2.remap(smooth,xx-gap*cs,yy-gap*sn,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        outside=cv2.remap(smooth,xx+gap*cs,yy+gap*sn,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        contrast=inside-outside
        contrast[~valid]=-1.e6
        ind=np.argmax(contrast,axis=1)
        strength=contrast[np.arange(len(phi)),ind]
        good=strength>8.
        if np.sum(good)<43 or np.median(strength[good])<10.:
            continue
        rr=radii[ind[good]].astype(float)
        P=np.column_stack((cx+rr*np.cos(phi[good]),cy+rr*np.sin(phi[good])))
        # Soft-L1 stops isolated craters and overexposed points pulling the circle.
        def residual(z):return np.hypot(P[:,0]-z[0],P[:,1]-z[1])-z[2]
        fit=least_squares(residual,np.array([cx,cy,r]),bounds=([-w,-h,.5*r],[2*w,2*h,1.5*r]),
                          loss='soft_l1',f_scale=2.5,max_nfev=65)
        cxx,cyy,R=map(float,fit.x)
        res=np.abs(residual(fit.x))
        med=float(np.median(res))
        inlier=float(np.mean(res<max(4.,.025*R)))
        if med>max(2.5,.015*R) or inlier<.73:
            continue
        if abs(R-r)>.23*r or np.hypot(cxx-cx,cyy-cy)>.32*r:
            continue
        # Ensure the measured point cloud actually spans a substantial dark arc.
        angles=np.arctan2(P[:,1]-cyy,P[:,0]-cxx)
        sectors=len(np.unique(np.floor((angles+np.pi)/(2*np.pi)*48).astype(int)%48))
        if sectors<13:continue
        found.append(dict(circle=(cxx,cyy,R),median_residual=med, inlier_fraction=inlier,
                          n_edges=int(good.sum()),sectors=sectors,seed=(cx,cy,r)))
    if not found:return None
    # Rank by radial consistency and independently measured coverage.
    found.sort(key=lambda x:(x['sectors']+0.16*x['n_edges']-1.5*x['median_residual']),reverse=True)
    return found[0]


def _bright_rim_seeds(gray, prior_circle=None):
    """Find candidate bright-rim enclosing circles without trusting their center."""
    seeds=[]
    if prior_circle is not None:seeds.append(tuple(prior_circle))
    for lev in (150,200,225,243):
        mask=np.uint8(gray>=lev)
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        if not contours:continue
        cnt=max(contours,key=cv2.contourArea)
        if cv2.contourArea(cnt)<.02*gray.size:continue
        (cx,cy),r=cv2.minEnclosingCircle(cnt)
        seeds.append((cx,cy,r))
    return seeds

def smooth_terminator(circle, bright_angle, k, n=241):
    """Projected terminator ellipse: k=1-2*f, f illuminated fraction. Exact smooth horns."""
    cx,cy,r=map(float,circle)
    nvec=np.array((np.cos(bright_angle),np.sin(bright_angle)))
    tvec=np.array((-nvec[1],nvec[0]))
    phase=np.linspace(-np.pi/2,np.pi/2,n)
    # Curve endpoints at the actual lunar circle; no endpoint padding/tapers.
    return (np.array([cx,cy])[None,:]+r*k*np.cos(phase)[:,None]*nvec[None,:]
           +r*np.sin(phase)[:,None]*tvec[None,:])


def _shape_masks(gray,circle):
    cx,cy,r=map(float,circle)
    h,w=gray.shape
    if r<35:return None
    sigma=max(1.5,.029*r)
    sm=cv2.GaussianBlur(gray.astype(np.float32),(0,0),sigma)
    yy,xx=np.ogrid[:h,:w]
    disk=(xx-cx)**2+(yy-cy)**2 < (.94*r)**2
    if np.count_nonzero(disk)<250:return None
    vals=sm[disk]
    if np.percentile(vals,90)-np.percentile(vals,10)<8:return None
    p10,p90=np.percentile(vals,[10,90]);p99=np.percentile(vals,99)
    otsu=cv2.threshold(vals.astype('uint8').reshape(-1,1),0,255,cv2.THRESH_OTSU+cv2.THRESH_BINARY)[0]
    levels=sorted(set(float(np.clip(t,p10+.16*(p90-p10),p10+.75*(p90-p10)))
                      for t in [otsu,p10+.29*(p90-p10),p10+.44*(p90-p10),p10+.59*(p90-p10)]))
    data=[]
    # sample in an even spatial pattern
    stride=max(1,int(round(r/140)))
    sy,sx=np.where(disk[::stride,::stride]);sx=sx*stride;sy=sy*stride
    if len(sx)>22000:
        step=np.linspace(0,len(sx)-1,22000,dtype=int)
        sx=sx[step];sy=sy[step]
    X=sx.astype(np.float32)-cx;Y=sy.astype(np.float32)-cy
    values=sm[sy,sx]
    for level in levels:
        mask=np.asarray(values>=level,dtype=bool)
        p=float(mask.mean())
        if .045 <=p<=.955:
            data.append((level,mask,p))
    return (X,Y,data,levels,sm) if len(data)>=2 else None


def fit_terminator(gray,circle, prior_fraction=None, prior_bright_angle=None):
    """Fits a single smooth Moon terminator from the overall lit shape.

    Returns diagnostics including segmentation agreement, disagreement across
    brightness thresholds and a confidence label, never local horn kinks.
    It does NOT guess from featureless, fully saturated data.
    """
    prep=_shape_masks(gray,circle)
    if prep is None:return dict(status='insufficient_contrast',terminator=None)
    X,Y,data,levels,sm=prep
    cx,cy,r=map(float,circle)
    # Analyze mask agreement across independent brightness thresholds.
    thresholds=[d[0] for d in data]
    if max(d[2] for d in data)-min(d[2] for d in data)>.38:
        # Segmentation is dominated by albedo/glare, so no reliable boundary.
        unstable=True
    else: unstable=False
    # Estimate bright direction from robust smoothed disk luminosity, not from a crater.
    z=np.mean(np.stack([m for _,m,_ in data],axis=0),axis=0)
    W=z-np.mean(z)
    # Signed centered illumination works even if >75% of the disk is lit.
    # The old positive-only weighting collapsed to zero on gibbous images.
    if np.sum(np.abs(W)) < 1.e-6:
        return dict(status="uniform_lunar_disk",terminator=None)
    angle0=float(np.arctan2(np.dot(Y,W),np.dot(X,W)))
    angles=np.linspace(angle0-1.35,angle0+1.35,73)
    if prior_bright_angle is not None:
        delta=np.arctan2(np.sin(prior_bright_angle-angle0),np.cos(prior_bright_angle-angle0))
        if abs(delta)<1.4: angles=np.linspace(prior_bright_angle-.95,prior_bright_angle+.95,65)
    # k from phase: +1 thin crescent, 0 half, -1 full.
    if prior_fraction is not None:
        kc=1-2*float(prior_fraction)
        ks=np.linspace(max(-.99,kc-.08),min(.99,kc+.08),61)
    else:
        ks=np.linspace(-.98,.98,101)
    all_candidates=[]
    for a in angles:
        na=np.cos(a);nb=np.sin(a)
        u=X*na+Y*nb
        v=-X*nb+Y*na
        with np.errstate(divide='ignore',invalid='ignore'):
            normalized=u/np.maximum(.07*r,np.sqrt(np.maximum(.0,r*r-v*v)))
        # precompute sufficient statistics for the threshold sweep
        pred=np.asarray(normalized[None,:]>ks[:,None],dtype=bool)
        scores=[]
        for level,observed,p in data:
            tpr=np.mean(pred[:,observed],axis=1) if np.any(observed) else np.zeros(len(ks))
            tnr=np.mean(~pred[:,~observed],axis=1) if np.any(~observed) else np.zeros(len(ks))
            scores.append(.5*(tpr+tnr))
        scores=np.stack(scores)
        med=np.median(scores,axis=0)
        std=np.std(scores,axis=0)
        objective=med-.38*std
        if prior_fraction is not None:
            objective-=.012*((ks-kc)/.08)**2
        j=int(np.argmax(objective))
        all_candidates.append((float(objective[j]),float(a),float(ks[j]),float(med[j]),float(std[j])))
    all_candidates.sort(reverse=True)
    score,a,k,med,std=all_candidates[0]
    # Angular alternative is a useful ambiguity warning (not a probability).
    runnerup=max([s for s,ang,_,_,_ in all_candidates if abs(np.arctan2(np.sin(ang-a),np.cos(ang-a)))>np.deg2rad(20)],default=-1)
    contrast=float(np.percentile(sm,95)-np.percentile(sm,5))
    reason='ok'
    if med<.76: reason='poor_illumination_match'
    elif unstable and std>.04: reason='threshold_instability'
    elif score-runnerup<.012: reason='ambiguous_orientation'
    # Terminator may be computed for inspection but should not be approved if low confidence.
    curve=smooth_terminator(circle,a,k).tolist()
    local_support=_terminator_local_contrast(gray,circle,a,curve)
    if reason=='ok' and local_support is not None and local_support['uneven_support']:
        reason='weak_local_terminator_support'
    # Model extrapolation near a full Moon is intrinsically poorly conditioned.
    if abs(k)>.965:reason='nearly_full_or_new_ambiguous'
    return dict(status=reason,terminator=curve,bright_direction_deg=float(np.rad2deg(a)%360),
                local_terminator_support=local_support,
                illuminated_fraction_estimate=float((1-k)/2),shape_agreement=float(med),
                threshold_disagreement=float(std),orientation_separation=float(score-runnerup),
                segmentation_unstable=bool(unstable),levels=thresholds)




def _terminator_local_contrast(gray, circle, bright_angle, curve):
    """Diagnostic only: contrast on both sides in five successive arc sections.

    On real gibbous images the brightness difference can disappear along one
    part of a wrong curve. This is evidence against unattended approval, not a
    physically accurate measurement of the topographic terminator.
    """
    pts=np.asarray(curve,np.float32)
    if len(pts)<30:return None
    r=float(circle[2])
    step=max(2.,.04*r)
    n=np.array([np.cos(bright_angle),np.sin(bright_angle)],np.float32)
    sm=cv2.GaussianBlur(gray,(0,0),max(1.5,.012*r)).astype(np.float32)
    p=pts[12:-12]  # horns are geometrically ill-conditioned
    if len(p)<20:return None
    vals=[]
    for sign in (1.,-1.):
        q=p+sign*step*n
        vals.append(cv2.remap(sm,q[:,0].reshape(1,-1),q[:,1].reshape(1,-1),
                              cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT101)[0])
    contrasts=np.array([float(np.median(v)) for v in np.array_split(vals[0]-vals[1],5)])
    positive=np.maximum(contrasts,0.)
    weak_ratio=float(np.min(positive)/max(1.,np.max(positive)))
    return dict(segment_contrast_adu=[round(float(x),2) for x in contrasts],
                min_max_contrast_ratio=round(weak_ratio,3),
                uneven_support=bool(weak_ratio<.35 and np.max(positive)>15))

def detect_geometry(image, crop_ui=True, prior_circle=None, prior_fraction=None, expected_radius=None):
    gray,meta=prepare(image,crop_ui)
    fit=fit_circle(gray,prior_circle,expected_radius=expected_radius)
    if fit is None:return dict(status='circle_not_found',circle=None,terminator=None),gray
    # A thin saturated crescent can cause the convex hull to fit the bright
    # crescent instead of the actual lunar disk. If Earthshine is visible,
    # compare an INDEPENDENT dark outer-limb fit before using that circle.
    # Keep this provisional: even a good dark arc is not a full-disk truth label.
    if fit.get('score',0)<.60 and np.mean(gray>=245)>.008:
        dark=_earthshine_circle(gray,_bright_rim_seeds(gray,prior_circle))
        # The independent Earthshine rim needs a long, coherent arc. The
        # previous .46 gate excluded two grossly wrong primary fits (both
        # score .47-.53) even though their dark-limb recovery was excellent.
        # Relax only the score gate; strengthen independent rim QA.
        if (dark is not None and dark['median_residual']<3.5
                and dark['inlier_fraction']>.80 and dark['sectors']>=19
                and dark['n_edges']>=75):
            dc=dark['circle']
            if expected_radius is None or abs(dc[2]-expected_radius)<.16*expected_radius:
                fit=dict(fit, circle=dc, score=min(.41, max(fit['score'], .38)),
                         circle_method='earthshine_dark_outer_limb',
                         dark_limb_diagnostics=dark,
                         original_bright_circle=fit['circle'])
    term=fit_terminator(gray,fit['circle'],prior_fraction=prior_fraction)
    fit.update(term)
    # Conservative physically anchored local residual; never changes the disk
    # and never forces a local adjustment without coherent measured support.
    if fit.get('terminator') is not None and fit.get('bright_direction_deg') is not None:
        from refinement import refine
        refined, detail = refine(gray,fit['circle'],fit['bright_direction_deg'],
                                 fit.get('illuminated_fraction_estimate'),fit['terminator'])
        if refined is not None:fit['terminator']=refined
        fit['local_refinement']=detail
    if fit.get('circle_method')=='earthshine_dark_outer_limb':
        fit['status']='circle_dark_limb_provisional_needs_verification'
    elif fit['score']<.60:
        fit['status']='circle_low_confidence_requires_review'
    elif term['status']!='ok':
        fit['status']='terminator_'+term['status']
    else:
        fit['status']='provisional_fit_requires_review'
    fit['meta']=meta
    return fit,gray


def annotate(gray,fit):
    im=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
    if fit.get('circle') is not None:
        x,y,r=fit['circle']
        cv2.circle(im,(round(x),round(y)),round(r),(0,0,255),2,cv2.LINE_AA)
    if fit.get('terminator') is not None:
        pts=np.array(fit['terminator'],np.int32)
        cv2.polylines(im,[pts],False,(0,170,255),2,cv2.LINE_AA)
    status=fit.get('status','unknown')
    cv2.rectangle(im,(0,0),(min(im.shape[1],650),36),(16,16,16),-1)
    cv2.putText(im,status,(10,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
    return im


def consensus_geometry(frames, *, illuminated_fraction=None, min_frames=4):
    """Slow multiple-frame acquisition on already selected short-exposure frames.

    Only returns a *proposed* geometry; it is not an authorization to guide.
    Frames are assumed to have the same ROI/binning. Manual validation or an
    independent absolute position reference is still required for mount motion.
    """
    candidates=[]
    for frame in frames:
        cand,gray=detect_geometry(frame,prior_fraction=illuminated_fraction)
        if cand.get('circle') is None:continue
        if cand['score']<.42 or cand.get('shape_agreement',0)<.74:continue
        if cand.get('terminator') is None:continue
        candidates.append(cand)
    if len(candidates)<min_frames:
        return dict(valid=False,reason='too_few_measurable_frames',measurable=len(candidates))
    cs=np.array([c['circle'] for c in candidates],float)
    center=np.median(cs,axis=0)
    R=center[2]
    residuals=np.linalg.norm((cs[:,:2]-center[:2]),axis=1)/max(1,R)
    radius_resid=np.abs(cs[:,2]-R)/max(1,R)
    good=(residuals<.035)&(radius_resid<.035)
    if np.count_nonzero(good)<min_frames:
        return dict(valid=False,reason='inconsistent_circle_across_frames',measurable=len(candidates))
    filtered=[c for i,c in enumerate(candidates) if good[i]]
    # Reject orientation disagreement rather than silently averaging conflicting fits.
    angles=np.deg2rad([c['bright_direction_deg'] for c in filtered])
    unit=np.array([np.cos(angles).mean(),np.sin(angles).mean()])
    norm=np.linalg.norm(unit)
    if norm<.96:
        return dict(valid=False,reason='inconsistent_terminator_orientation',measurable=len(filtered))
    direction=float(np.arctan2(unit[1],unit[0]))
    kappas=1-2*np.array([c['illuminated_fraction_estimate'] for c in filtered])
    if np.ptp(kappas)>.11:
        return dict(valid=False,reason='inconsistent_terminator_curvature',measurable=len(filtered))
    k=float(np.median(kappas))
    return dict(valid=True,reason='consistent_provisional_geometry',n=len(filtered),
                circle=[float(v) for v in center],
                terminator=smooth_terminator(center,direction,k).tolist(),
                bright_direction_deg=float(np.rad2deg(direction)%360),
                illuminated_fraction=float((1-k)/2),
                center_scatter_fraction=float(np.median(residuals)),
                radius_scatter_fraction=float(np.median(radius_resid)),
                approved_for_mount=False)
