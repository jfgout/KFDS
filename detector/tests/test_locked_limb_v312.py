# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Offline regression tests for v3.12 dark/bright fallback and hysteresis."""
import math
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from locked_limb_tracking import LockedLimbSelector
from moon_detection import measure_locked_bright_limb


def synthetic_lunar_frame(x=440, y=400, radius=290, dark_visible=False,
                          saturated=True, size=(850,920)):
    """No camera required. A clipped illuminated hemisphere with optional Earthshine."""
    h,w=size
    yy,xx=np.indices((h,w),np.float32)
    dist=np.hypot(xx-x,yy-y)
    nx=(xx-x)/radius
    ny=(yy-y)/radius
    disk=dist<=radius
    # Bright half toward upper left; dark side is lower right.
    direction=(-.8,-.6)
    proj=direction[0]*nx + direction[1]*ny
    bright=disk & (proj > -.15+0.08*(nx*nx-ny*ny))
    rng=np.random.default_rng(13)
    im=np.full((h,w),12.0,np.float32)
    # Faint dark limb only when Earthshine is present.
    if dark_visible:
        im[disk]+=18.0
    if saturated:
        im[bright]=255.0
    else:
        im[bright]=185.0
    # Atmospheric glow around saturated portion, wide enough to be misleading.
    halo=np.exp(-np.maximum(0.,dist-radius)/32.)
    angular=np.clip((proj+.12)*3.,0.,1.)
    im+=50*angular*halo*(dist>radius)
    im+=rng.normal(0,1.0,im.shape).astype(np.float32)
    return np.clip(im,0,255).astype(np.uint8)


class TestBrightLimb(unittest.TestCase):
    def test_bright_fallback_detects_shifted_saturated_disk(self):
        frame=synthetic_lunar_frame()
        got=measure_locked_bright_limb(frame,(437,404,290),search_radius=18)
        self.assertIsNotNone(got)
        self.assertLess(math.hypot(got[0]-440, got[1]-400),10)

    def test_bright_limb_rejects_blank_frame(self):
        frame=np.full((850,920),11,dtype=np.uint8)
        self.assertIsNone(measure_locked_bright_limb(frame,(440,400,290)))

    def test_bright_limb_requires_external_rim(self):
        frame=np.full((850,920),255,dtype=np.uint8)
        self.assertIsNone(measure_locked_bright_limb(frame,(440,400,290)))


class TestSwitching(unittest.TestCase):
    @staticmethod
    def sample(source, circle):
        x,y,_=circle
        return (float(x)+1,float(y)-1,12.0,None)

    def test_bright_requires_two_separate_frames(self):
        def no_dark(*a,**k): return None
        s=LockedLimbSelector(dark_measure=no_dark,
                             bright_measure=lambda f,c,**k:self.sample('bright',c))
        self.assertIsNone(s.measure('f1',(400,400,300),1.0))
        self.assertIsNone(s.mode)
        out=s.measure('f2',(400,400,300),2.0)
        self.assertEqual(out[-1],'bright')
        self.assertEqual(s.mode,'bright')

    def test_return_to_dark_requires_repeated_agreeing_probes(self):
        flag={'dark':False}
        def dark(*a,**k):
            return (401.,399.,6.,None) if flag['dark'] else None
        def bright(f,c,**k): return (401.,399.,40.,None)
        s=LockedLimbSelector(dark_measure=dark,bright_measure=bright,
                             dark_retry_seconds=2.0)
        s.measure('a',(400,400,300),1.)
        s.measure('b',(400,400,300),2.)
        self.assertEqual(s.mode,'bright')
        flag['dark']=True
        out=s.measure('c',(400,400,300),4.5)
        self.assertEqual(out[-1],'bright')
        out=s.measure('d',(400,400,300),5.2)
        self.assertEqual(out[-1],'dark')
        self.assertEqual(s.mode,'dark')

    def test_reject_disagreement_between_sources(self):
        flag={'dark':False}
        def dark(*a,**k): return (440.,430.,9.,None) if flag['dark'] else None
        def bright(*a,**k): return (400.,400.,22.,None)
        s=LockedLimbSelector(dark_measure=dark,bright_measure=bright)
        s.measure('a',(400,400,300),1.)
        s.measure('b',(400,400,300),2.)
        flag['dark']=True
        self.assertEqual(s.measure('c',(400,400,300),5.)[-1],'bright')
        self.assertEqual(s.measure('d',(400,400,300),6.)[-1],'bright')

    def test_no_guiding_from_missing_evidence(self):
        s=LockedLimbSelector(dark_measure=lambda *a,**k:None,
                             bright_measure=lambda *a,**k:None)
        for t in range(8):
            self.assertIsNone(s.measure(None,(400,400,300),float(t)))

    def test_exposure_change_forces_dark_retry(self):
        calls={'n':0}
        def dark(*a,**k):
            calls['n']+=1
            return None
        def bright(*a,**k): return (400.,400.,30.,None)
        s=LockedLimbSelector(dark_measure=dark,bright_measure=bright,
                             dark_retry_seconds=50.0)
        s.measure('a',(400,400,300),1.)
        s.measure('b',(400,400,300),2.)
        n=calls['n']
        s.measure('c',(400,400,300),3.)
        self.assertEqual(calls['n'],n)
        s.force_dark_retry()
        s.measure('d',(400,400,300),4.)
        self.assertEqual(calls['n'],n+1)


if __name__=='__main__':
    unittest.main()
