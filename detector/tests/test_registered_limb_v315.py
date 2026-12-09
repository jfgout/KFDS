# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Locked geometry tests: saturated-image registration and fail-closed safety."""
from __future__ import annotations
import math
import sys
from pathlib import Path
import unittest

import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lunar_registration import LunarTranslationTracker
from trusted_center import TrustedCenterGuard
from test_locked_limb_v312 import synthetic_lunar_frame


class RegistrationTests(unittest.TestCase):
    def setUp(self):
        self.base=synthetic_lunar_frame(x=440,y=400,radius=290,size=(850,920),
                                       dark_visible=False,saturated=True)
        self.circle=(440.,400.,290.)
        self.roi=(0,0,920,850)

    def shifted(self, dx,dy):
        return cv2.warpAffine(self.base,np.float32([[1,0,dx],[0,1,dy]]),
                              (920,850),flags=cv2.INTER_LINEAR,borderValue=12)

    def test_bright_saturated_no_dark_limb_registration(self):
        tracker=LunarTranslationTracker()
        self.assertIsNone(tracker.measure(self.base,self.circle,self.roi,1.0))
        zero=tracker.measure(self.base,self.circle,self.roi,2.0)
        self.assertIsNotNone(zero)
        self.assertTrue(tracker.verify_rim(self.base,(*zero[:2],290)))
        for dx,dy in ((3,0),(5,5),(11,9)):
            image=self.shifted(dx,dy)
            found=tracker.measure(image,self.circle,self.roi,3+dx)
            self.assertIsNotNone(found)
            self.assertLess(math.hypot(found[0]-440-dx,found[1]-400-dy),3)
            self.assertTrue(tracker.verify_rim(image,(*found[:2],290)))

    def test_blank_image_never_certifies_limb(self):
        tracker=LunarTranslationTracker()
        blank=np.full_like(self.base,12)
        for t in (1.,2.,3.):
            self.assertIsNone(tracker.measure(blank,self.circle,self.roi,t))
        self.assertFalse(tracker.verify_rim(blank,self.circle))

    def test_camera_change_reanchors_not_rediscovering_physical_center(self):
        tracker=LunarTranslationTracker()
        tracker.measure(self.base,self.circle,self.roi,1.)
        old=tracker.measure(self.base,self.circle,self.roi,2.)
        self.assertIsNotNone(old)
        # New exposure changes brightness/halo, but the trusted physical
        # center must be retained rather than adopting a new threshold fit.
        higher=np.where(self.base>70,255,self.base).astype(np.uint8)
        tracker.reset()
        self.assertIsNone(tracker.measure(higher,self.circle,self.roi,3.))
        p=tracker.measure(higher,self.circle,self.roi,4.)
        self.assertIsNotNone(p)
        self.assertLess(math.hypot(p[0]-440,p[1]-400),2)

    def test_roi_change_reanchors_coordinates(self):
        tracker=LunarTranslationTracker()
        tracker.measure(self.base,self.circle,self.roi,1.)
        tracker.measure(self.base,self.circle,self.roi,2.)
        shifted_roi=(100,50,820,800)
        cut=self.base[50:,100:]
        shifted_circle=(340.,350.,290.)
        self.assertIsNone(tracker.measure(cut,shifted_circle,shifted_roi,3.))
        p=tracker.measure(cut,shifted_circle,shifted_roi,4.)
        self.assertIsNotNone(p)
        self.assertLess(math.hypot(p[0]-340,p[1]-350),2)

    def test_registered_source_allows_consistent_real_motion_but_not_jumps(self):
        guard=TrustedCenterGuard((440,400))
        guard.camera_settings_changed()
        results=[]
        for t in (1.,2.,3.):
            results.append(guard.measure((449,405),'registered',t,290))
        self.assertTrue(results[-1].accepted)
        self.assertFalse(guard.measure((495,450),'registered',4.,290).accepted)

    def test_registered_setting_change_requires_fresh_confirmation(self):
        guard=TrustedCenterGuard((440,400))
        guard.camera_settings_changed()
        self.assertFalse(guard.measure((440,400),'registered',1.,290).accepted)
        self.assertFalse(guard.measure((440,400),'registered',2.,290).accepted)
        self.assertTrue(guard.measure((440,400),'registered',3.,290).accepted)


if __name__=='__main__':
    unittest.main()
