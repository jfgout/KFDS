# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Regression tests for global smooth terminator and relative bright-rim tracker."""
import math
import numpy as np
import cv2
import pytest
from illumination_shape import fit_shape_boundary
from phase_geometry import phase_model_curve
from boundary_tools import shift_curve, regularize_automatic_boundary
from moon_detection import validate_search_boundary, measure_locked_bright_limb
from rim_relative_tracking import RelativeBrightRim


def moon_frame(fraction, saturation=False, seed=3):
    rng=np.random.default_rng(seed)
    h=w=560;cx=286.;cy=274.;r=215.
    y,x=np.mgrid[:h,:w]
    X=(x-cx)/r;Y=(y-cy)/r
    angle=math.radians(-52)
    u=X*math.cos(angle)+Y*math.sin(angle)
    v=-X*math.sin(angle)+Y*math.cos(angle)
    signed=u-(1.-2.*fraction)*np.sqrt(np.maximum(0.,1.-v*v))
    lit=np.clip((signed+.012)/.024,0.,1.)
    albedo=cv2.GaussianBlur(rng.normal(0.,1.,(h,w)).astype('float32'),
                            (0,0),19.)
    albedo=albedo/(albedo.std()+1e-6)
    moon=(np.hypot(X,Y)<=1.)
    image=np.clip((moon*(18.+lit*(140.+15.*albedo))+
                   rng.normal(0.,1.8,(h,w))),0,255).astype('uint8')
    if saturation:
        image=np.clip(image.astype('float32')*2.7,0,255).astype('uint8')
    return image,(cx,cy,r),angle


@pytest.mark.parametrize('fraction', [.07,.19,.50,.77,.92])
@pytest.mark.parametrize('saturated',[False,True])
def test_global_terminator_across_phases(monkeypatch,fraction,saturated):
    import illumination_shape
    monkeypatch.setattr(illumination_shape,'approximate_illumination_fraction',lambda _t:fraction)
    frame,circle,angle=moon_frame(fraction,saturated)
    result=fit_shape_boundary(frame,circle,'2026-11-20T00:00:00Z',margin_fraction=.03)
    assert result is not None, (fraction,saturated)
    assert result['method']=='illumination_shape_projected_ellipse'
    assert abs(result['fitted_illuminated_fraction']-fraction)<.07
    out=np.asarray(result['terminator'])
    assert validate_search_boundary(circle,out)
    assert np.linalg.norm(out[0]-out[-1])>1.9*circle[2]
    # The curve must remain a single global ellipse with no horn-local wiggles.
    direction=math.radians(result['bright_direction_deg'])
    reconstructed=phase_model_curve(circle,direction,
                       result['fitted_illuminated_fraction'],.03,count=len(out))
    assert np.max(np.linalg.norm(out-reconstructed,axis=1))<1e-6


def test_uninformative_or_nearly_full_frame_fails_closed(monkeypatch):
    import illumination_shape
    monkeypatch.setattr(illumination_shape,'approximate_illumination_fraction',lambda _t:.999)
    frame,circle,_=moon_frame(.99)
    assert fit_shape_boundary(frame,circle,'2026-11-20T00:00:00Z') is None
    monkeypatch.setattr(illumination_shape,'approximate_illumination_fraction',lambda _t:.56)
    assert fit_shape_boundary(np.zeros((560,560),dtype='uint8'),circle,
                              '2026-11-20T00:00:00Z') is None


def test_bright_rim_never_adopts_exposure_halo_offset_as_moon_motion():
    tracker=RelativeBrightRim()
    roi=(0,0,600,600);center=(280.,260.);radius=190.
    # Halo-derived estimator consistently sees a +7,-5 offset.
    assert tracker.measure((287.,255.,90,None),center,roi,1.,radius) is None
    assert tracker.measure((287.2,255.1,90,None),center,roi,2.,radius)==center
    result=tracker.measure((292.1,252.0,90,None),center,roi,3.,radius)
    assert result is not None
    assert math.dist(result,(284.0,257.0))<1.2
    # Cannot leap a large distance or secretly carry its reference to a new ROI.
    assert tracker.measure((352.,252.,90,None),center,roi,4.,radius) is None
    assert tracker.measure((287.,255.,90,None),center,(10,0,600,600),5.,radius) is None


def test_bright_rim_does_not_confirm_blank_frame():
    frame=np.zeros((480,480),dtype=np.uint8)
    assert measure_locked_bright_limb(frame,(240.,240.,175.)) is None


def test_ordinary_fitter_can_be_regularized_without_horn_hooks():
    circle=(220.,205.,145.)
    clean=phase_model_curve(circle,math.radians(90),.69,0.,count=161)
    # Inject an unrealistic short bend near a horn.
    broken=clean.copy()
    broken[2:15,1]+=np.sin(np.linspace(0,np.pi,13))*8
    repaired=regularize_automatic_boundary(circle,broken)
    assert repaired is not None
    assert validate_search_boundary(circle,repaired)
    reference=phase_model_curve(circle,math.radians(90),.69,0.,count=len(repaired))
    assert np.max(np.abs(repaired-reference))<3.0
    pushed=shift_curve(circle,repaired,np.array([0,-1]),.03)
    assert pushed is not None
    assert validate_search_boundary(circle,pushed)
