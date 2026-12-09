# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""v3.23 regressions for a false huge safety shift and mare-biased orientation."""
import sys,math
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from phase_preview import propose_phase_preview
from moon_detection import validate_search_boundary


def synthetic_moon(angle_deg=63., fraction=.848, r=160, size=490, dark_mare=True):
    y,x=np.indices((size,size),dtype=float)
    cx=cy=size*.5
    theta=np.deg2rad(angle_deg)
    n=np.array([np.cos(theta),np.sin(theta)])
    tangent=np.array([-n[1],n[0]])
    dx=x-cx;dy=y-cy
    u=dx*n[0]+dy*n[1]
    v=dx*tangent[0]+dy*tangent[1]
    disk=dx*dx+dy*dy<=r*r
    lit=u>r*(1-2*fraction)*np.sqrt(np.clip(1.-(v/r)**2,0.,1.))
    texture=10*np.sin(.035*x)*np.cos(.04*y)
    values=np.zeros((size,size),np.uint8)
    br=np.where(lit,165.,20.)+texture
    if dark_mare:
        # Large dark patch restricted to interior of illuminated hemisphere:
        # intentionally biases whole-disk brightness but not the limb ring.
        patch=(((x-(cx+35))/.30/r)**2 + ((y-(cy+10))/.40/r)**2)<1
        patch &= (dx*dx+dy*dy)<(.78*r)**2
        br=np.where(patch&lit,br-110.,br)
    values[disk]=np.clip(br[disk],0.,240).astype(np.uint8)
    return values, (cx,cy,float(r))


def angle_distance(a,b):
    return abs((a-b+180.)%360.-180.)


def test_orientation_from_rim_not_biased_by_mare():
    frame,c=synthetic_moon()
    p=propose_phase_preview(frame,c,.848,.03)
    assert p is not None
    assert p['rim_orientation_used']
    assert angle_distance(p['bright_direction_deg'],63.)<10.
    assert p['photometric_transition']['profile_count']>=48
    assert p['photometric_transition']['reason']=='image_based_smooth_transition'
    assert validate_search_boundary(c,p['terminator'])
    assert not p['dark_boundary_safety']['verified']
    assert p['autonomous_approval'] is False


def test_detection_boundary_stays_near_measured_transition_not_far_into_dark():
    frame,c=synthetic_moon(angle_deg=48.,dark_mare=False)
    p=propose_phase_preview(frame,c,.848,.03)
    assert p is not None
    pts=np.asarray(p['terminator'],float)
    n=np.array([math.cos(math.radians(48)),math.sin(math.radians(48))])
    displacement=float(np.dot(pts[len(pts)//2]-np.asarray(c[:2]),n)/c[2])
    # An actual physical k=-.696 plus small .03 dark buffer, not a .2 radius
    # safety translation that had left the v3.22 curve floating in the dark.
    assert -.81<displacement<-.63,displacement


def test_uniform_bright_disk_still_fails_closed():
    blank=np.full((490,490),255,np.uint8)
    assert propose_phase_preview(blank,(245.,245.,160.),.848,.03) is None
