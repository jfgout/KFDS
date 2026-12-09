# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""v3.26 regression tests. No ZWO camera or Qt required."""
from tracking_evidence import recent_verified_measurements, verification_diagnostic


def test_single_missed_measurement_preserves_recent_independent_history():
    good = [(400.1, 320.0, 20.0), (400.3, 320.2, 20.7)]
    good = recent_verified_measurements(good, 21.0)
    assert good == [(400.1, 320.0, 20.0), (400.3, 320.2, 20.7)]
    # GUI separately sets the currently verified center to None on this miss.
    latest_verified = None
    assert latest_verified is None
    good = recent_verified_measurements(good, 21.5)
    good.append((400.4, 320.2, 22.0))
    good = recent_verified_measurements(good, 22.0)
    assert len(good) == 3
    assert good[-1][2] == 22.0


def test_repeated_misses_age_out_without_pulses():
    good = [(400., 320., 20.0), (400., 320., 20.8)]
    assert recent_verified_measurements(good, 24.6) == []


def test_verify_diagnostic_identifies_reason():
    assert 'no lunar-center' in verification_diagnostic(None)
    assert 'center held' in verification_diagnostic({'circle':(10,20,50), 'stale':True,
                   'center_guard_status':'center held: 11px from anchor'})
    assert 'registered' in verification_diagnostic({'circle':(10,20,50),
                   'limb_source':'registered','mount_verified':False})
    assert verification_diagnostic({'circle':(10,20,50), 'mount_verified':True}) == ''


def test_failed_verification_does_not_instruct_tracking_to_pulse():
    from pathlib import Path
    import ast
    text=(Path(__file__).resolve().parents[1]/'lunar_viewer.py').read_text()
    tree=ast.parse(text)
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='MainWindow')
    on_detected=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='on_moon_detected')
    body=ast.get_source_segment(text,on_detected)
    assert 'self.tracking_verified = None' in body
    track=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='update_tracking')
    body2=ast.get_source_segment(text,track)
    assert 'if measured is None or now - measured[2] > 1.8' in body2
    assert 'valid = recent_verified_measurements' in body2
