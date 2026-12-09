# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""v3.25 mount center: provisional terminator does not block verified center."""
from pathlib import Path
import sys,ast
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from calibration_gate import usable_lunar_center


def test_provisional_preview_does_not_authorize_calibration_without_fresh_limb():
    r={'circle':(150,160,80), 'terminator':[(50,100),(200,200)], 'provisional':True}
    assert not usable_lunar_center(r, geometry_locked=True, preflight_active=True)
    assert not usable_lunar_center({**r,'mount_verified':True},geometry_locked=True)
    assert not usable_lunar_center({**r,'mount_verified':True},geometry_locked=False,preflight_active=True)
    assert not usable_lunar_center({**r,'mount_verified':True,'stale':True},geometry_locked=True,preflight_active=True)
    assert usable_lunar_center({**r,'mount_verified':True},geometry_locked=True,preflight_active=True)
    assert usable_lunar_center({**r,'mount_verified':True},geometry_locked=True,calibration_active=True)


def test_regular_mount_center_policy_unchanged():
    r={'circle':(150,160,80)}
    assert usable_lunar_center(r)
    assert not usable_lunar_center(r,geometry_locked=True,calibration_active=True)
    assert usable_lunar_center({**r,'mount_verified':True},geometry_locked=True,calibration_active=True)


def test_preflight_must_come_before_mount_pulse():
    tree=ast.parse((Path(__file__).resolve().parents[1]/'lunar_viewer.py').read_text())
    main=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='MainWindow')
    start=next(n for n in main.body if isinstance(n,ast.FunctionDef) and n.name=='start_calibration')
    text=ast.get_source_segment((Path(__file__).resolve().parents[1]/'lunar_viewer.py').read_text(),start)
    assert 'calibration_preflight_until = time.monotonic() + 10.0' in text
    assert 'self.advance_calibration(time.monotonic())' in text
    assert text.index('calibration_preflight_until = time.monotonic() + 10.0') < text.index('self.advance_calibration(time.monotonic())')


def test_provisional_boundary_cannot_enable_autonomous_guiding():
    source=(Path(__file__).resolve().parents[1]/'lunar_viewer.py').read_text()
    tree=ast.parse(source)
    main=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='MainWindow')
    track=next(n for n in main.body if isinstance(n,ast.FunctionDef) and n.name=='on_auto_track')
    body=ast.get_source_segment(source,track)
    assert "self.detector.locked_geometry.get('provisional')" in body
    assert 'Drift correction blocked' in body
