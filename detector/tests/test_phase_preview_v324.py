# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""v3.24: local dark-side buffer on one hemisphere and safe fallback."""
import sys
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from phase_preview import _local_darkward_guard, propose_phase_preview
from phase_geometry import phase_model_curve
from moon_detection import validate_search_boundary


def test_local_darkward_guard_handles_left_side_diffuse_light_without_hooks():
    size=500; r=175.; cx=cy=250.
    angle=np.deg2rad(63.)
    n=np.array([np.cos(angle),np.sin(angle)])
    t=np.array([-n[1],n[0]])
    y,x=np.indices((size,size),dtype=float)
    dx=x-cx; dy=y-cy
    u=dx*n[0]+dy*n[1]; v=dx*t[0]+dy*t[1]
    disk=dx*dx+dy*dy<r*r
    edge=(1.-2.*848/1000)*r*np.sqrt(np.clip(1.-(v/r)**2,0,1))
    d=u-edge
    base=np.where(d>0.,172.,8.)
    # Optical scattering on the left limb; illumination extends into the
    # shadow even though the physical terminator is unchanged.
    left_gate=.5*(1.+np.tanh((v-.16*r)/(.06*r)))
    glow=(d<0.)*65.*np.exp(-np.maximum(0.,-d)/(.037*r))*left_gate
    texture=6*np.cos(x*.065)*np.sin(y*.043)
    frame=np.zeros((size,size),np.uint8)
    frame[disk]=np.clip((base+glow+texture)[disk],0,255).astype(np.uint8)
    base_curve=phase_model_curve((cx,cy,r),angle,.848,.03,201)
    new, diag=_local_darkward_guard(frame,(cx,cy,r),base_curve,angle,.03)
    assert diag['profile_count']>=40
    assert diag['applied']
    assert validate_search_boundary((cx,cy,r),new)
    assert np.allclose(new[[0,-1]],base_curve[[0,-1]])
    projection=np.sum((base_curve-new)*n,axis=1)/r
    # The scattered-light half receives a larger correction than the other.
    v_curve=((base_curve-np.array([cx,cy]))@t)/r
    left=np.median(projection[(v_curve>.25)&(v_curve<.65)])
    right=np.median(projection[(v_curve<-.25)&(v_curve>-.65)])
    assert left>right+.007,(left,right,diag)
    # No oscillating or jagged correction through adjacent vertices.
    assert np.max(abs(np.diff(projection)))<.006
    assert np.max(projection)<.05


def test_preview_keeps_manual_approval_requirement_with_local_guard():
    from test_phase_preview_v323 import synthetic_moon
    frame,c=synthetic_moon()
    out=propose_phase_preview(frame,c,.848,.03)
    assert out is not None
    assert out['provisional'] and out['needs_operator_review']
    assert out['autonomous_approval'] is False
    assert out['dark_boundary_safety']['verified'] is False
    assert 'residual_glow_guard' in out
