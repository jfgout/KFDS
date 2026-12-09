# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""The circle-only fallback must no longer draw a misleading diameter."""
import sys
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from phase_preview import propose_phase_preview
from moon_detection import validate_search_boundary


def _lunar_gibbous(angle_deg=48., f=.848, r=150, size=440):
    yy,xx=np.indices((size,size))
    c=(size/2,size/2,float(r))
    a=np.deg2rad(angle_deg);n=np.array([np.cos(a),np.sin(a)])
    t=np.array([-n[1],n[0]])
    x=xx-c[0];y=yy-c[1]
    u=n[0]*x+n[1]*y;v=t[0]*x+t[1]*y
    disk=(x*x+y*y)<r*r
    lit=u>((1-2*f)*r*np.sqrt(np.maximum(0,1-(v/r)**2)))
    # Include both earthshine and broad albedo texture, rather than a binary
    # geometry mask at a single threshold.
    im=np.zeros((size,size),np.uint8)
    texture=16*np.sin(xx*.03)*np.cos(yy*.026)
    im[disk]=np.clip((25+np.where(lit,150,0)+texture)[disk],0,245).astype(np.uint8)
    return im,c


def test_rejected_geometry_can_still_produce_curved_manual_preview():
    img,c=_lunar_gibbous()
    p=propose_phase_preview(img,c,.848,.03)
    assert p is not None
    assert p['provisional'] and p['provisional_phase_preview']
    assert p['autonomous_approval'] is False and p['needs_operator_review']
    pts=np.asarray(p['terminator'])
    assert validate_search_boundary(c,pts)
    assert len(pts)>=160
    # No horizontal/straight diameter: an 84.8%-lit terminator is strongly curved.
    a=pts[-1]-pts[0];a=a/np.linalg.norm(a)
    n=np.array([-a[1],a[0]])
    center_offset=np.max(np.abs((pts-(np.array(c[:2])))@n))
    assert center_offset > .30*c[2]


def test_no_direction_from_uniform_image_means_no_fake_preview():
    frame=np.zeros((400,400),np.uint8)
    assert propose_phase_preview(frame,(200,200,150),.848) is None
    assert propose_phase_preview(np.full((400,400),255,np.uint8),(200,200,150),.848) is None


def test_phase_preview_obeys_selected_moon_fraction():
    img,c=_lunar_gibbous(f=.70)
    a=propose_phase_preview(img,c,.70,.03)
    assert a is not None and abs(a['phase_illumination_estimate']-.7)<1e-8
