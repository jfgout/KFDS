# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Regression tests: a locked circle must not chase saturation-dependent edges."""
import math
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trusted_center import TrustedCenterGuard

class TestTrustedCenter(unittest.TestCase):
    def confirm(self, guard, center, source='dark', start=1, count=4, r=600):
        return [guard.measure(center, source, start + i, r) for i in range(count)]

    def test_initial_center_requires_second_frame(self):
        g=TrustedCenterGuard((500,500))
        a,b=self.confirm(g,(501,500),count=2)
        self.assertFalse(a.accepted)
        self.assertTrue(b.accepted)
        self.assertAlmostEqual(g.center[0],501)

    def test_stable_frames_do_not_interrupt_monitoring(self):
        g=TrustedCenterGuard((500,500))
        self.confirm(g,(501,500),count=2)
        for t in [3,4,5]:
            d=g.measure((502,500),'dark',t,600)
            self.assertTrue(d.accepted)
        self.assertEqual(g.anchor,(500,500))

    def test_saturated_bias_does_not_accumulate(self):
        g=TrustedCenterGuard((500,500))
        self.confirm(g,(501,500),count=2)
        results=[]
        # A tempting strong edge shifts systematically one pixel each frame.
        for t in range(3,90):
            candidate=(501 + 0.8*(t-2),500)
            results.append(g.measure(candidate,'dark',t,600))
        self.assertLessEqual(math.dist(g.center,(500,500)),12.00001)
        self.assertFalse(results[-1].accepted)
        self.assertEqual(g.anchor,(500,500))

    def test_bright_limb_source_switch_with_halo_offset_is_rejected(self):
        g=TrustedCenterGuard((500,500))
        self.confirm(g,(501,500),count=2)
        for t in range(3,9):
            d=g.measure((515,501),'bright',t,600)
            self.assertFalse(d.accepted)
        self.assertEqual(g.source,'dark')
        self.assertEqual(g.anchor,(500,500))

    def test_small_source_switch_requires_three_consecutive_frames(self):
        g=TrustedCenterGuard((500,500))
        self.confirm(g,(501,500),count=2)
        decisions=self.confirm(g,(504,500),'bright',start=3,count=3)
        self.assertFalse(decisions[0].accepted)
        self.assertFalse(decisions[1].accepted)
        self.assertTrue(decisions[2].accepted)
        self.assertEqual(g.source,'bright')

    def test_camera_change_requires_three_new_frames_and_no_reanchor(self):
        g=TrustedCenterGuard((500,500))
        self.confirm(g,(500,500),count=2)
        g.camera_settings_changed()
        decisions=self.confirm(g,(501,500),'dark',start=5,count=3)
        self.assertFalse(decisions[0].accepted)
        self.assertFalse(decisions[1].accepted)
        self.assertTrue(decisions[2].accepted)
        self.assertEqual(g.anchor,(500,500))

    def test_manual_reanchor_is_explicit_and_resets_history(self):
        g=TrustedCenterGuard((500,500))
        self.confirm(g,(500,500),count=2)
        g.reanchor((600,550))
        self.assertEqual(g.anchor,(600,550))
        self.assertFalse(g.measure((601,550),'dark',4,600).accepted)
        self.assertTrue(g.measure((601,550),'dark',5,600).accepted)

    def test_deliberate_mount_pulse_allows_confirmed_position(self):
        g=TrustedCenterGuard((500,500))
        self.confirm(g,(500,500),count=2)
        g.mount_pulse(now=3.0)
        a=g.measure((530,504),'dark',4,600)
        b=g.measure((530,504),'dark',5,600)
        self.assertFalse(a.accepted)
        self.assertTrue(b.accepted)
        # A guide pulse is not enough to re-anchor until the mount response
        # direction has been independently validated by the tracking GUI.
        self.assertEqual(g.anchor,(500,500))
        g.verify_mount_response()
        self.assertEqual(g.anchor,(530,504))

    def test_mount_pulse_timeout_restores_strict_leash(self):
        g=TrustedCenterGuard((500,500))
        self.confirm(g,(500,500),count=2)
        g.mount_pulse(now=3.0,duration_s=2.0)
        d=g.measure((530,500),'dark',6,600)
        self.assertFalse(d.accepted)
        self.assertFalse(g.motion_pending)
        self.assertEqual(g.anchor,(500,500))

    def test_no_mount_pulse_cannot_automatically_reanchor(self):
        g=TrustedCenterGuard((500,500))
        self.confirm(g,(501,500),count=2)
        for t in range(3,30):
            g.measure((509,500),'dark',t,600)
        self.assertEqual(g.anchor,(500,500))

    def test_invalid_and_duplicate_timestamp_not_accepted(self):
        g=TrustedCenterGuard((500,500))
        self.assertFalse(g.measure((500,500),'dark',1,600).accepted)
        self.assertFalse(g.measure((500,500),'dark',1,600).accepted)
        self.assertFalse(g.measure((float('nan'),500),'dark',2,600).accepted)

if __name__=='__main__': unittest.main()
