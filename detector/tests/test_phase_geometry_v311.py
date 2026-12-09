# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""UTC lunar-phase prior must prevent bright mare/terrain artifacts
from being certified as a full-disk terminator."""
import sys
import unittest
from pathlib import Path
from datetime import datetime, timezone

import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from phase_geometry import (approximate_illumination_fraction,
    phase_model_curve, phase_curvature_error, fit_phase_constrained_boundary)
from automatic_geometry import validate_deep_boundary

UTC = '2026-11-20T00:28:59Z'


def synthetic_gibbous(f=0.745, angle=np.deg2rad(238), radius=250, size=680):
    cx=cy=size/2.
    yy,xx=np.mgrid[:size,:size]
    a=(xx-cx); b=(yy-cy)
    n=np.array([np.cos(angle),np.sin(angle)])
    t=np.array([-n[1],n[0]])
    u=n[0]*a+n[1]*b
    v=t[0]*a+t[1]*b
    rr=np.hypot(a,b)
    rim=np.sqrt(np.maximum(0.,1.-(v/radius)**2))
    boundary=(1.-2*f)*radius*rim
    # Strong real-albedo texture: a dark mare on the illuminated half, plus
    # a local bright crater. A disk-scale model should ignore both.
    mare=np.exp(-((xx-(cx-55))**2+(yy-(cy-55))**2)/(2.*43.**2))
    crater=np.exp(-((xx-(cx+160))**2+(yy-(cy-80))**2)/(2.*17.**2))
    bright=145. - 85.*mare + 55.*crater
    shade = 4.+bright/(1.+np.exp(-.12*(u-boundary)))
    shade=np.where(rr <radius,shade,3.)
    return np.clip(shade,0,255).astype(np.uint8), (cx,cy,float(radius))

class PhaseGeometryTests(unittest.TestCase):
    def test_expected_gibbous_phase_in_november_2026(self):
        f=approximate_illumination_fraction(UTC)
        self.assertGreater(f,.68)
        self.assertLess(f,.82)
        self.assertIsNone(approximate_illumination_fraction(None))
        self.assertIsNone(approximate_illumination_fraction(datetime(2026,11,20)))

    def test_straight_chord_rejected_as_gibbous(self):
        f=approximate_illumination_fraction(UTC)
        circle=(340.,340.,250.)
        angle=np.deg2rad(238)
        straight=phase_model_curve(circle,angle,.5,margin_fraction=.03)
        self.assertTrue(validate_deep_boundary(circle,straight))
        self.assertGreater(phase_curvature_error(circle,straight,angle,f),.35)
        correct=phase_model_curve(circle,angle,f,margin_fraction=.03)
        self.assertTrue(validate_deep_boundary(circle,correct))
        self.assertLess(phase_curvature_error(circle,correct,angle,f),.01)

    def test_phase_fit_with_dark_mare_and_bright_crater(self):
        image,circle=synthetic_gibbous()
        result=fit_phase_constrained_boundary(image,circle,UTC)
        self.assertIsNotNone(result)
        self.assertGreater(result['gradient_agreement'],.83)
        self.assertTrue(validate_deep_boundary(circle,result['terminator']))
        self.assertLess(abs(result['fitted_illuminated_fraction']-.745),.07)
        self.assertLess(abs(result['bright_direction_deg']-238),20)

    def test_no_fabricated_fit_on_blank_frame(self):
        self.assertIsNone(fit_phase_constrained_boundary(
            np.zeros((680,680),np.uint8),(340,340,250),UTC))

    def test_phase_prior_requires_actual_utc(self):
        image,circle=synthetic_gibbous()
        self.assertIsNone(fit_phase_constrained_boundary(image,circle,None))

if __name__=='__main__':
    unittest.main()
