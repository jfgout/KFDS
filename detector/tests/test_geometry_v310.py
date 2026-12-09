# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Deep geometry cannot confuse local craters with the Moon terminator."""
import unittest
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from automatic_geometry import (
    validate_deep_boundary, manual_seed_geometry, consensus_geometry,
    choose_best_candidate, fit_disk_scale_terminator)
from moon_detection import validate_search_boundary

class TestDeepGeometryV310(unittest.TestCase):
    def test_short_crater_arc_not_terminator(self):
        c=(400.,400.,300.)
        # Tiny arc near the outer lunar limb; the old validator accepts it.
        a=np.linspace(-2.4,-2.,120)
        rad=290.*np.ones(len(a)); rad[0]=rad[-1]=300.
        short=np.column_stack((400+rad*np.cos(a),400+rad*np.sin(a)))
        self.assertTrue(validate_search_boundary(c,short))
        self.assertFalse(validate_deep_boundary(c,short))

    def test_manual_seed_is_provisional_and_editable(self):
        seed=manual_seed_geometry((320,300,250))
        self.assertIsNotNone(seed)
        self.assertTrue(seed['provisional'])
        self.assertTrue(seed['stale'])
        self.assertTrue(validate_search_boundary(seed['circle'],seed['terminator']))
        self.assertTrue(validate_deep_boundary(seed['circle'],seed['terminator']))
        self.assertEqual(len(seed['terminator']),161)

    def test_consensus_circle_only_not_science_approved(self):
        obs=[]
        for offset in (0,1,-1,2,-2,0.5):
            obs.append(dict(roi=(0,0,1000,1000),\
                            exposure_us=9000,gain=0,valid=False,circle_valid=True,\
                            brightness=dict(valid=True,saturated_fraction=.005,illuminated_p95=120.),\
                            fit=dict(circle=(500+offset,490-offset,360+.2*offset), terminator=[])))
        self.assertIsNone(consensus_geometry(obs,required=4))
        fit=consensus_geometry(obs,required=4,allow_circle_only=True)
        self.assertIsNotNone(fit)
        self.assertTrue(fit['provisional'])
        self.assertIn('circle_only',fit['method'])
        self.assertTrue(validate_search_boundary(fit['circle'],fit['terminator']))
        self.assertIsNotNone(choose_best_candidate([dict(exposure_us=9000,gain=0,observations=obs[:2])]))

    def test_global_model_prefers_disk_scale_gradient(self):
        h=w=560;cx=cy=280.;r=222.
        yy,xx=np.mgrid[:h,:w]
        rr=np.hypot(xx-cx,yy-cy)
        # Smoothly illuminated gibbous hemisphere; the other side is dark.
        u=(cx-xx)/r
        brightness=10+170/(1+np.exp(-16*(u+.20)))
        moon=(rr<=r)
        image=np.clip(brightness*moon,0,255).astype(np.uint8)
        globalfit=fit_disk_scale_terminator(image,(cx,cy,r),.03)
        self.assertIsNotNone(globalfit)
        self.assertTrue(validate_deep_boundary((cx,cy,r),globalfit['terminator']))
        self.assertGreater(globalfit['gradient_agreement'],.75)

if __name__=='__main__':
    unittest.main()
