# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Regression tests for v3.17 stability and geometry controls.

Pure Python tests; camera, GUI and mount are deliberately not required.
"""
import math
import numpy as np
from boundary_tools import shift_curve
from trusted_center import TrustedCenterGuard
from moon_detection import validate_search_boundary
from lunar_registration import LunarTranslationTracker


def _arc():
    cx, cy, r = 190., 175., 130.
    x = np.linspace(-r, r, 181)
    y = cy - .14*r*np.sqrt(np.maximum(0, 1 - (x/r)**2))
    return (cx,cy,r), np.column_stack((cx+x,y))


def test_manual_offset_remains_one_smooth_projected_ellipse():
    # v3.18: shifting a projected lunar terminator should change its conic
    # curvature, not abruptly bend inward/outward near either horn.
    circle, curve = _arc()
    changed = shift_curve(circle,curve,np.array([0.,-1.]),.075)
    assert changed is not None
    d = changed-curve
    assert np.allclose(d[0],0.,atol=1e-9)
    assert np.allclose(d[-1],0.,atol=1e-9)
    cx,cy,r=circle
    xs=(curve[:,0]-cx)/r
    expected=-.075*r*np.sqrt(np.maximum(0,1-xs**2))
    assert np.max(np.abs(d[:,1]-expected))<1e-7
    assert validate_search_boundary(circle,changed)


def test_registration_cannot_slowly_walk_beyond_trusted_center():
    center=(380.,360.)
    guard=TrustedCenterGuard(center)
    # A bright halo that shifts its apparent center by 0.35px every frame.
    decisions=[]
    for idx in range(1,140):
        pos=(center[0]+.35*idx,center[1])
        decisions.append(guard.measure(pos,'registered',float(idx),325.))
    assert math.dist(guard.center,center) <= 13.0
    assert not decisions[-1].accepted
    assert guard.anchor == center


def test_confirmed_mount_pulse_can_legitimately_move_center():
    guard=TrustedCenterGuard((380,360))
    guard.set_calibration_mode(True)
    guard.mount_pulse(now=5.,duration_s=10.)
    assert not guard.measure((408,374),'registered',6.,325).accepted
    approved=guard.measure((408,374),'registered',7.,325)
    assert approved.accepted
    assert guard.anchor == (380,360)
    guard.verify_mount_response()
    assert guard.anchor == guard.center


def test_registration_still_follows_same_exposure_translations():
    import cv2
    h,w=550,630
    y,x=np.mgrid[:h,:w]
    cx,cy,r=300,260,180
    d=np.hypot(x-cx,y-cy)
    # Strong saturated hemisphere and a geometrically coherent bright limb.
    im=np.where(d<=r,240,0).astype(np.uint8)
    im=np.where((d<=r)&(y>cy-20),255,im).astype(np.uint8)
    # Some textured narrow unsaturated terrain near the terminator.
    texture=((x*7+y*11)%23).astype(np.uint8)
    im=np.where((d<r)&(y<cy-20),np.minimum(240,im+texture),im).astype(np.uint8)
    circle=(float(cx),float(cy),float(r));roi=(0,0,w,h)
    tr=LunarTranslationTracker()
    assert tr.measure(im,circle,roi,1.) is None
    assert tr.measure(im,circle,roi,2.) is not None
    moved=cv2.warpAffine(im,np.float32([[1,0,6],[0,1,-4]]),(w,h),borderValue=0)
    result=tr.measure(moved,circle,roi,3.)
    assert result is not None
    assert math.dist((result[0],result[1]),(cx+6,cy-4)) < 2.5
