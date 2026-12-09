# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Offline tests; run: python -m unittest discover -s tests -v"""
import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from automatic_geometry import (exposure_schedule, gain_schedule, frame_brightness,
    examine_frame, consensus_geometry, choose_best_candidate)
from moon_detection import validate_search_boundary


def observation(cx=400, cy=400, r=300, exposure=7000, gain=0, sat=.007):
    xs = np.linspace(-.8*r, .8*r, 160)
    ys = (-.6 + .16*(1-(xs/(.8*r))**2))*r
    line = np.column_stack((xs+cx, ys+cy)).tolist()
    circle = (float(cx), float(cy), float(r))
    assert validate_search_boundary(circle, line)
    return dict(roi=(0,0,800,800), exposure_us=exposure, gain=gain,
                valid=True, brightness=dict(valid=True,saturated_fraction=sat,
                                            illuminated_p95=240.),
                fit=dict(circle=circle, terminator=line, method='illuminated_outer_limb'),
                error=None)


class AutomaticGeometryTests(unittest.TestCase):
    def test_exposure_plan_respects_sdk_bounds(self):
        x = exposure_schedule(32, 1000000)
        self.assertEqual(x[0], 32)
        self.assertEqual(x[-1], 120000)
        self.assertEqual(x, sorted(set(x)))
        self.assertGreater(len(x), 8)
        self.assertEqual(exposure_schedule(550,550), [550])
        self.assertEqual(gain_schedule(0,600), [0,100,200])
        self.assertEqual(gain_schedule(50,110), [50,110])

    def test_bright_clipping_fraction_uses_lit_area(self):
        image = np.full((400,500), 12, np.uint8)
        image[100:300,100:300] = 224
        image[120:132,120:140] = 255
        info = frame_brightness(image)
        self.assertTrue(info['valid'])
        self.assertLess(info['illuminated_fraction'], .3)
        self.assertGreater(info['saturated_fraction'], .003)
        self.assertLess(info['saturated_fraction'], .02)

    def test_blank_not_valid(self):
        blank = np.full((512,512),12,np.uint8)
        info = frame_brightness(blank)
        self.assertFalse(info['valid'])
        fitted = examine_frame(blank,(0,0,512,512),1000,0)
        self.assertFalse(fitted['valid'])

    def test_multiframe_consensus_is_stable(self):
        samples = [observation(cx=400+delta,cy=400-delta/2,r=300+rad)
                   for delta,rad in [(0,0),(1,.3),(-1,-.4),(.5,.7),(-.5,-.5),(1.2,.5)]]
        fit = consensus_geometry(samples, required=4)
        self.assertIsNotNone(fit)
        self.assertTrue(validate_search_boundary(fit['circle'],fit['terminator']))
        self.assertEqual(fit['fit_frames'],6)
        self.assertLess(abs(fit['circle'][2]-300),1.)
        self.assertGreaterEqual(fit['quality'],75)
        self.assertEqual(fit['settings'],dict(exposure_us=7000,gain=0))

    def test_inconsistent_centers_fail_closed(self):
        samples=[observation(cx=350+30*k, cy=360+11*k) for k in range(6)]
        self.assertIsNone(consensus_geometry(samples, required=4))
        self.assertIsNone(consensus_geometry(samples[:2], required=3))

    def test_clipping_penalty_and_validity(self):
        okay=dict(exposure_us=1000,gain=0,observations=[observation(), observation()])
        over=dict(exposure_us=40000,gain=0,
                  observations=[observation(sat=.65), observation(sat=.65)])
        self.assertIs(choose_best_candidate([over, okay]), okay)
        self.assertIsNone(choose_best_candidate([dict(exposure_us=100,gain=0,
                                       observations=[observation()])]))


if __name__ == '__main__':
    unittest.main()
