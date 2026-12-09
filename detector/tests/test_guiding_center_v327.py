# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""v3.27 regression tests: false CENTER HELD at a 12px guide deadband."""
from __future__ import annotations

import ast
from pathlib import Path

from trusted_center import TrustedCenterGuard
from rim_relative_tracking import RelativeBrightRim


def _confirmed(g, x, t, source='registered', r=344):
    first = g.measure((x,400),source,t,r)
    second = g.measure((x,400),source,t+0.5,r)
    return first,second


def test_center_18_5px_drift_can_be_verified_while_guiding():
    guard = TrustedCenterGuard((500.,400.))
    assert _confirmed(guard,500,1)[1].accepted
    guard.set_guiding_deadband(12)
    # Incremental camera registration of actual slow drift, before the
    # mount reaches its 12px correction deadband.
    assert _confirmed(guard,508,2)[1].accepted
    a,b=_confirmed(guard,518.5,4)
    assert not a.accepted
    assert b.accepted
    assert abs(guard.center[0]-518.5)<0.01
    # This center is NOT silently anchored just because it was measured.
    assert guard.anchor == (500.,400.)


def test_big_jump_and_limit_exceeded_still_stop_motion():
    guard=TrustedCenterGuard((500,400))
    assert _confirmed(guard,500,1,'bright')[1].accepted
    guard.set_guiding_deadband(12)
    assert not guard.measure((540,400),'bright',3,344).accepted
    assert not guard.measure((540,400),'bright',4,344).accepted
    assert guard.center == (500.,400.)


def test_strict_limit_returns_when_guiding_is_turned_off():
    guard=TrustedCenterGuard((500.,400.))
    assert _confirmed(guard,500,1)[1].accepted
    guard.set_guiding_deadband(12)
    assert _confirmed(guard,508,2)[1].accepted
    guard.set_guiding_deadband(None)
    assert not guard.measure((518.5,400),'registered',4,344).accepted


def test_guiding_references_rebase_only_after_verified_pulse():
    guard=TrustedCenterGuard((500.,400.))
    assert _confirmed(guard,500,1)[1].accepted
    assert guard.verify_mount_response() is False
    guard.mount_pulse(now=3)
    assert _confirmed(guard,518,4)[1].accepted
    assert guard.anchor == (500.,400.)
    assert guard.verify_mount_response() is True
    assert guard.anchor == guard.center
    assert guard.verify_mount_response() is False


def test_bright_fallback_can_cross_12px_deadband_and_rebase():
    tracker=RelativeBrightRim()
    anchor=(500.,400.); roi=(0,0,950,850); r=344
    # Apparent saturated-halo position is 5px from physical circle.
    assert tracker.measure((505,400,1,True),anchor,roi,1.,r) is None
    assert tracker.measure((505,400,1,True),anchor,roi,2.,r)==anchor
    tracker.set_guiding_deadband(12)
    assert tracker.measure((523.5,400,1,True),anchor,roi,3.,r)==(518.5,400.)
    # GUI independently confirms measured displacement and response first.
    assert not tracker.rebase_after_verified_pulse((580,400),r)
    assert tracker.rebase_after_verified_pulse((518.5,400),r)
    assert tracker.measure((528.5,400,1,True),(518.5,400.),roi,4.,r)==(523.5,400.)
    tracker.set_guiding_deadband(None)
    assert tracker.measure((569,400,1,True),(523.5,400.),roi,5.,r) is None


def test_detector_no_longer_limits_rebase_to_calibration_only():
    path=Path(__file__).resolve().parents[1]/'lunar_viewer.py'
    source=path.read_text()
    tree=ast.parse(source)
    detector=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='MoonDetectionThread')
    confirm=next(x for x in detector.body if isinstance(x,ast.FunctionDef) and x.name=='confirm_mount_motion')
    body=ast.get_source_segment(source,confirm)
    assert 'pending_verified_rebase = True' in body
    assert 'self.calibration_active and' not in body
    assert 'self.center_guard.verify_mount_response()' in body
    assert 'rel.rebase_after_verified_pulse' in source
    main=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='MainWindow')
    tracking=next(x for x in main.body if isinstance(x,ast.FunctionDef) and x.name=='_verify_tracking_response')
    assert 'self.detector.confirm_mount_motion()' in ast.get_source_segment(source,tracking)
