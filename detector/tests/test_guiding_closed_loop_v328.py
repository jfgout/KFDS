# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""v3.28: closed-loop guiding through the REAL MainWindow calibration and
tracking methods + MoonDetectionThread, with a simulated mount and clock
(tools/simulate_guiding.py)."""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

import simulate_guiding as sg   # noqa: E402


def test_guide_pulses_calibrate_and_hold_the_moon():
    sim = sg.Sim('guide', seconds=110, step=0.3, seed=3)
    r = sim.run()
    assert 'Calibration OK (guide pulses' in r['calibration']
    assert r['guided_s'] > 50
    assert r['p95'] < 10.0, r
    assert r['stops'] == [], r
    assert r['flash_restarts'] == 0          # guide corrections keep the flash baseline
    assert r['max_speed'] < 10.0             # never a fast jump of the image
    assert r['pulses'] >= 10


def test_slow_guide_rate_calibration_lengthens_its_step():
    sim = sg.Sim('guide', seconds=95, step=0.3, seed=5, guide_px_s=1.0)
    r = sim.run()
    assert 'Calibration OK (guide pulses' in r['calibration'], r['calibration']
    assert 'slow guide response' in r['calibration']
    # 2000 ms gave ~2 px (< 3 px): the step was doubled to 4000 ms.
    assert any(c[3] == 4000 for c in sim.commands_log)
