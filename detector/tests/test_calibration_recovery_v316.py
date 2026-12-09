# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Regression tests for mount-calibration reacquisition in saturated frames."""
from __future__ import annotations
import math
import sys
from pathlib import Path
import unittest
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lunar_registration import LunarTranslationTracker
from trusted_center import TrustedCenterGuard
from test_locked_limb_v312 import synthetic_lunar_frame


class CalibrationReacquisitionTests(unittest.TestCase):
    def setUp(self):
        self.center = (440., 400.)
        self.r = 290.
        self.roi = (0,0,920,850)
        self.frame = synthetic_lunar_frame(x=440, y=400, radius=290,
                                         size=(850,920),
                                         dark_visible=False, saturated=True)

    def moved(self, dx, dy):
        return cv2.warpAffine(self.frame,
                np.float32([[1,0,dx],[0,1,dy]]),
                (920,850), flags=cv2.INTER_LINEAR, borderValue=12)

    def test_rebase_after_each_of_twelve_calibration_pulses(self):
        """Cumulative displacement must NOT be measured from the first image."""
        tracker = LunarTranslationTracker()
        tracker.set_calibration_mode(True)
        self.assertIsNone(tracker.measure(self.frame, (*self.center,self.r), self.roi, 1.))
        self.assertIsNotNone(tracker.measure(self.frame,(*self.center,self.r),self.roi,2.))
        current_center = self.center
        for i in range(1,13):
            current_center = (self.center[0] + 10*i, self.center[1] - 3*i)
            frame = self.moved(10*i, -3*i)
            measured = tracker.measure(frame, (*current_center,self.r),self.roi, i+2.)
            self.assertIsNotNone(measured, f'lost after calibration step {i}')
            self.assertLess(math.hypot(measured[0]-current_center[0],
                                       measured[1]-current_center[1]), 3)
            self.assertTrue(tracker.verify_rim(frame,(*measured[:2],self.r)))
            self.assertTrue(tracker.rebase_after_verified_pulse(measured[:2],self.r))
        self.assertGreater(math.dist(current_center,self.center), 0.075*self.r)

    def test_rebase_rejects_bad_center_and_does_not_change_reference(self):
        tracker=LunarTranslationTracker()
        tracker.measure(self.frame,(*self.center,self.r),self.roi,1.)
        tracker.measure(self.frame,(*self.center,self.r),self.roi,2.)
        before=tracker.reference_circle
        self.assertFalse(tracker.rebase_after_verified_pulse((self.center[0]+100,
                                                               self.center[1]),self.r))
        self.assertEqual(before,tracker.reference_circle)

    def test_large_unexpected_jump_is_not_accepted_even_during_calibration(self):
        tracker=LunarTranslationTracker()
        tracker.set_calibration_mode(True)
        tracker.measure(self.frame,(*self.center,self.r),self.roi,1.)
        self.assertIsNone(tracker.measure(self.moved(140,10),
                             (*self.center,self.r),self.roi,2.))

    def test_wide_recovery_can_seed_a_new_saturated_reference(self):
        tracker=LunarTranslationTracker()
        tracker.set_calibration_mode(True)
        self.assertTrue(tracker.seed_from_confirmed_frame(
            self.frame,(*self.center,self.r),self.roi,1.))
        measured=tracker.measure(self.moved(8,5),(*self.center,self.r),self.roi,2.)
        self.assertIsNotNone(measured)
        self.assertLess(math.hypot(measured[0]-448,measured[1]-405),3.)
        blank=np.full_like(self.frame,12)
        self.assertFalse(tracker.seed_from_confirmed_frame(
            blank,(*self.center,self.r),self.roi,3.))

    def test_unverified_center_cannot_reanchor(self):
        guard=TrustedCenterGuard(self.center)
        guard.set_calibration_mode(True)
        guard.mount_pulse(1.)
        self.assertFalse(guard.measure((453,405),'registered',2.,self.r).accepted)
        self.assertTrue(guard.measure((453,405),'registered',3.,self.r).accepted)
        self.assertEqual(guard.anchor,self.center)
        guard.verify_mount_response()
        self.assertEqual(guard.anchor,guard.center)


if __name__ == '__main__':
    unittest.main()
