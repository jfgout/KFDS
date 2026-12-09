# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""v3.20: actual lunar brightness must constrain both boundary and search mask.

Tests deliberately require no GUI, camera SDK, or physical telescope.
"""
import ast
from pathlib import Path
import sys
import numpy as np
import cv2

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from geometry import smooth_terminator
from moon_detection import validate_search_boundary
from terminator_safety import safe_dark_boundary


def _mock_lunar_frame(fraction, leakage=-.08, lit_level=180, dark_level=15):
    cx,cy,r=310.,300.,220.
    h,w=625,635
    yy,xx=np.ogrid[:h,:w]
    bright_angle=np.deg2rad(215.)
    n=np.array([np.cos(bright_angle),np.sin(bright_angle)])
    t=np.array([-n[1],n[0]])
    u=(xx-cx)*n[0]+(yy-cy)*n[1]
    v=(xx-cx)*t[0]+(yy-cy)*t[1]
    k=1-2*fraction
    edge=(k+leakage)*r*np.sqrt(np.maximum(0,1-(v/r)**2))
    disk=(xx-cx)**2+(yy-cy)**2<r*r
    frame=np.where(disk,np.where(u>edge,lit_level,dark_level),0).astype('uint8')
    model=smooth_terminator((cx,cy,r),bright_angle,k)
    return frame,(cx,cy,r),model,np.rad2deg(bright_angle)


def test_automatic_darkward_adjustment_goes_beyond_visible_illuminated_edge():
    img,circle,model,angle=_mock_lunar_frame(.78, leakage=-.09)
    new,diagnostic=safe_dark_boundary(img,circle,model,angle,margin_fraction=.03)
    assert diagnostic['verified']
    assert .12 <= diagnostic['total_darkward_shift_fraction'] <= .16
    assert diagnostic['dark_fraction'] >= .87
    assert validate_search_boundary(circle,new)
    assert np.allclose(new[[0,-1]],model[[0,-1]])


def test_uncertain_dark_side_does_not_authorize_a_pleasant_looking_ellipse():
    blank,circle,model,angle=_mock_lunar_frame(.78,leakage=-.08,lit_level=30,dark_level=30)
    proposed,meta=safe_dark_boundary(blank,circle,model,angle)
    assert proposed is None and not meta['verified']
    img,circle,model,angle=_mock_lunar_frame(.78)
    proposed,meta=safe_dark_boundary(img,circle,model,angle+180)
    assert proposed is None and not meta['verified']


def test_works_for_crescent_and_high_gibbous_reference_frames():
    for f in [.15,.32,.83,.91]:
        img,circle,model,angle=_mock_lunar_frame(f,leakage=-.04)
        proposed,meta=safe_dark_boundary(img,circle,model,angle)
        assert meta['verified'], (f,meta)
        assert validate_search_boundary(circle,proposed)


def _mask_function_without_qt():
    """The actual function source, excluding only the app's PySide6 import."""
    path=Path(__file__).resolve().parents[1]/'flash_detection.py'
    tree=ast.parse(path.read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='search_mask')
    module=ast.Module(body=[fn],type_ignores=[])
    ns={'np':np,'cv2':cv2,'validate_search_boundary':validate_search_boundary}
    exec(compile(module,str(path),'exec'),ns)
    return ns['search_mask']


def test_flash_mask_rejects_unsaturated_sunlit_terrain_not_only_white_pixels():
    search_mask=_mask_function_without_qt()
    h=w=650;cx=cy=325.;r=245.
    yy,xx=np.ogrid[:h,:w]
    disk=(xx-cx)**2+(yy-cy)**2<r*r
    v=cx-xx
    edge=-.56*r*np.sqrt(np.maximum(0.,1-(v/r)**2))
    # No pixels >145: v3.19's fixed threshold (205) cannot guard this region.
    gray=np.where(disk,np.where(yy-cy>edge,145,13),0).astype(np.uint8)
    # Deliberately place proposed orange line 7% of radius into BRIGHT terrain.
    curve=smooth_terminator((cx,cy,r),np.pi/2,-.56+.07)
    mask=search_mask(gray.shape,dict(circle=(cx,cy,r),terminator=curve.tolist()),gray)
    assert mask is not None
    assert np.count_nonzero((mask>0)&(gray>=145))==0
    assert np.count_nonzero((mask>0)&(gray==13))>10000
