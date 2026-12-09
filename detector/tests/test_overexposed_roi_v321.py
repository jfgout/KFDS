# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Failure-mode regression tests from v3.20: saturated tight ROI.

These checks do not imply we can recover a physical terminator from clipped data.
"""
from pathlib import Path
import sys
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from automatic_geometry import examine_frame, consensus_geometry
from reviewed_geometry import fit_reviewed_reference

def make_clipped_gibbous(h=590,w=640):
    yy,xx=np.ogrid[:h,:w]
    cx,cy,r=320.,287.,260.
    disk=(xx-cx)**2+(yy-cy)**2 <= r*r
    # Do not fabricate a dark-to-bright edge: the optical glare makes the
    # image unsuitable for deriving a physical terminator.
    img=np.full((h,w),65,np.uint8)
    img[disk]=255
    return img

def test_highly_clipped_roi_returns_circle_only_not_false_terminator():
    img=make_clipped_gibbous()
    fit=fit_reviewed_reference(img,.74,saturated_fraction=.92)
    assert fit['circle_valid'],fit['status']
    assert not fit['valid'] and fit['provisional']
    assert not fit['terminator']
    assert 'overexposed_circle_only' in fit['status']

def test_no_flash_search_from_overexposed_frame():
    img=make_clipped_gibbous()
    obs=examine_frame(img,(200,100,img.shape[1],img.shape[0]),200,0,
                      phase_fraction=.74,fitter='reviewed_v05')
    assert obs['circle_valid'] and not obs['valid']
    assert not obs['fit']['terminator']

def test_circle_only_is_manual_consensus_not_verified_line():
    img=make_clipped_gibbous()
    obs=examine_frame(img,(200,100,img.shape[1],img.shape[0]),200,0,
                      phase_fraction=.74,fitter='reviewed_v05')
    proposed=consensus_geometry([obs]*6,required=4,allow_circle_only=True)
    assert proposed and proposed['provisional']
    assert not proposed['provisional_phase_preview']
