# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Regression tests for the offline-reviewed geometry engine in actual viewer.

No camera, mount, SDK, Qt, or network required to run these tests.
"""
import sys
from pathlib import Path
from unittest import mock
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from automatic_geometry import examine_frame
from reviewed_geometry import fit_reviewed_reference, SATURATION_REJECT_FRACTION
from moon_detection import validate_search_boundary
from phase import illumination_from_moon_age, lunar_phase_info


def test_manual_phase_and_utc_phase_values():
    assert abs(illumination_from_moon_age(0)) < 1e-8
    assert illumination_from_moon_age(14.7) > .999
    info = lunar_phase_info('2026-11-20T00:00:00Z')
    assert .67 < info['illuminated_fraction'] < .83
    assert 0 < info['age_days'] < 29.53


def test_no_phase_no_automatically_fabricated_geometry():
    im = np.full((500, 600), 180, np.uint8)
    for f in [None, 0., 1.]:
        out = fit_reviewed_reference(im, f)
        assert not out['valid'] and not out['circle_valid']


def test_saturated_reference_rejected_before_expensive_fitting():
    im = np.full((640, 640), 255, np.uint8)
    with mock.patch('reviewed_geometry.detect_geometry') as detector:
        out = fit_reviewed_reference(im, 0.73, saturated_fraction=SATURATION_REJECT_FRACTION + 1e-3)
        assert not out['valid']
        assert out['status'] == 'overexposed_outer_limb_unavailable'
        detector.assert_not_called()


def _stub_model(score=.85, status='provisional_fit_requires_review', scale=.5,
                with_curve=True, method='bright_outer_limb'):
    # prepared center (260,250), radius 165 -> raw (520,500), radius 330
    t = np.linspace(-np.pi/2, np.pi/2, 241)
    a = np.deg2rad(238.)
    n = np.array([np.cos(a), np.sin(a)])
    tangent = np.array([-n[1], n[0]])
    center = np.array([260.,250.])
    r = 165.
    curve = center + r*(-.44)*np.cos(t)[:,None]*n + r*np.sin(t)[:,None]*tangent
    return {'circle': (260.,250.,r),
            'terminator': curve.tolist() if with_curve else None,
            'meta': {'scale': scale, 'offset_x':0,'offset_y':0},
            'score': score, 'status': status,
            'circle_method': method,
            'bright_direction_deg':238.,
            'illuminated_fraction_estimate':.72,
            'shape_agreement':.87,
            'segmentation_unstable':False}


def test_approved_candidate_transform_to_original_pixels_and_dark_margin():
    # The new v3.20 safeguard *requires actual bright and dark lunar pixels*;
    # the old v3.19 test used an all-black frame and incorrectly approved it.
    yy,xx = np.ogrid[:1000,:1200]
    cx,cy,r=520.,500.,330.
    a=np.deg2rad(238.)
    n=np.array([np.cos(a),np.sin(a)])
    t=np.array([-n[1],n[0]])
    u=(xx-cx)*n[0]+(yy-cy)*n[1]
    v=(xx-cx)*t[0]+(yy-cy)*t[1]
    disk=(xx-cx)**2+(yy-cy)**2 <= r*r
    # Visible sunlit region reaches 8% of lunar radius into the dark side
    # of the phase-model curve, recreating the user's screenshot problem.
    visible_k=-.44-.08
    illuminated=u>visible_k*r*np.sqrt(np.maximum(0.,1-(v/r)**2))
    im=np.where(disk,np.where(illuminated,185,15),0).astype(np.uint8)
    with mock.patch('reviewed_geometry.detect_geometry',return_value=(_stub_model(),None)):
        out=fit_reviewed_reference(im, .72, saturated_fraction=0.012,dark_margin_frac=.03)
    assert out['circle_valid'] and out['valid']
    assert np.allclose(out['circle'],[520,500,330])
    assert validate_search_boundary(out['circle'],out['terminator'])
    assert out['dark_boundary_safety']['verified']
    assert .10 < out['dark_boundary_safety']['total_darkward_shift_fraction'] < .18
    # Physical projected curve plus an image-measured dark buffer pins horns.
    c=np.asarray(out['circle'][:2]);pts=np.asarray(out['terminator'])
    assert np.isclose(np.linalg.norm(pts[0]-c),330)
    assert np.isclose(np.linalg.norm(pts[-1]-c),330)


def test_low_confidence_circle_requires_manual_operator_approval():
    im = np.zeros((1000, 1200), np.uint8)
    with mock.patch('reviewed_geometry.detect_geometry',return_value=(_stub_model(score=.40,method='earthshine_dark_outer_limb'),None)):
        out=fit_reviewed_reference(im,.72,saturated_fraction=0.01)
    assert out['circle_valid'] and not out['valid']
    assert out['circle_method']=='earthshine_dark_outer_limb'
    assert out['needs_operator_review']


def test_worker_uses_selected_manual_phase_and_new_fitter():
    im = np.full((650, 650), 160,np.uint8)
    im[:100] = 0
    with mock.patch('automatic_geometry.frame_brightness',return_value={
        'valid':True,'saturated_fraction':0.012,'illuminated_fraction':.5,'illuminated_p95':220.
    }), mock.patch('reviewed_geometry.fit_reviewed_reference',return_value=_stub_model()) as fit:
        obs=examine_frame(im,(0,0,650,650),2000,0,captured_utc='2026-11-20T00:00:00Z',
                          phase_fraction=.2,fitter='reviewed_v05')
    fit.assert_called_once()
    assert abs(fit.call_args.args[1]-.2)<1e-8
    assert obs['fitter']=='reviewed_v05'
    assert obs['phase_illumination_estimate']==.2


def test_multi_frame_provisional_phase_curve_retained_but_not_approved():
    from automatic_geometry import consensus_geometry
    demo = _stub_model(score=.4, status='terminator_ambiguous_orientation',
                       method='earthshine_dark_outer_limb')
    curve=(np.asarray(demo['terminator'])/.5).tolist()
    circle=(520.,500.,330.)
    assert validate_search_boundary(circle,curve)
    observations=[]
    for j in range(6):
        shift = np.array([j%2*.4,(j%3)*.25])
        c=(circle[0]+shift[0],circle[1]+shift[1],circle[2])
        t=(np.asarray(curve)+shift).tolist()
        observations.append(dict(
            roi=(0,0,1200,1000),exposure_us=1000,gain=0,
            circle_valid=True,valid=False,
            brightness={'valid':True,'saturated_fraction':.01},
            fit={'circle':c,'terminator':t,
                 'method':'lunar_geometry_lab_v0.5',
                 'phase_consistent':True,
                 'shape_agreement':.82,
                 'effective_margin_frac':.03}
        ))
    proposed=consensus_geometry(observations,required=4,allow_circle_only=True)
    assert proposed is not None
    assert proposed['provisional']
    assert proposed['provisional_phase_preview']
    assert proposed['method']=='automatic_phase_preview_needs_manual_approval'
    assert validate_search_boundary(proposed['circle'],proposed['terminator'])


def test_blank_reference_can_no_longer_authorize_search_boundary():
    # A model-only orange line is a MANUAL-REVIEW proposal, never trusted
    # when the reference pixels cannot verify which hemisphere is illuminated.
    im=np.zeros((1000,1200),np.uint8)
    with mock.patch('reviewed_geometry.detect_geometry',return_value=(_stub_model(),None)):
        out=fit_reviewed_reference(im,.72,saturated_fraction=.01)
    assert out['circle_valid'] and not out['valid']
    assert not out['dark_boundary_safety']['verified']
    assert out['terminator']
    assert 'requires_manual_verification' in out['status']
