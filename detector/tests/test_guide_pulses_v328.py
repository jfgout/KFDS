# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""v3.28: INDI timed guide pulses on the Ekos backend + shared guiding policy."""
import pathlib
import sys
import time

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

import ekos_tracking as et
from fake_kstars_dbus import FakeKStars


def connected(monkeypatch, **kw):
    fake = FakeKStars(**kw).install(monkeypatch)
    bridge = et.EkosPulseBridge()
    message = bridge.connect('', 2, prefer_guide=kw.pop('prefer_guide', True)).result(5)
    bridge.connected = True
    return fake, bridge, message


def test_connect_finds_mount_not_st4_camera_and_prefers_guide(monkeypatch):
    fake, bridge, message = connected(monkeypatch)
    assert bridge.mount_name == 'iOptron CEM70'          # camera ST-4 ignored
    assert bridge.guide_available and bridge.mode == 'guide'
    assert bridge.guide_rate == pytest.approx(0.5)
    assert bridge.backend == 'mount'                      # 8x path kept for manual moves
    assert 'guide pulses' in message and '0.5x' in message
    assert fake.slew_index == 2                           # 8x still applied for manual moves
    assert set(bridge.available_modes()) == {'guide', 'motion'}


def test_guide_pulse_is_firmware_timed_and_waits_for_completion(monkeypatch):
    fake, bridge, _ = connected(monkeypatch)
    before = len(fake.motion_events)
    t0 = time.monotonic()
    result = bridge.pulse('N', 300).result(5)
    bridge.busy = False
    elapsed = time.monotonic() - t0
    assert result[:2] == ('N', 300)
    assert elapsed >= 0.29
    assert fake.guide_pulses[-1][:2] == ('N', 300.0)
    # Opposite element explicitly zeroed; no slewing switches or rate change.
    assert fake.numbers[('TELESCOPE_TIMED_GUIDE_NS', 'TIMED_GUIDE_S')] == 0.0
    assert len(fake.motion_events) == before
    assert fake.slew_index == 2
    bridge.pulse('W', 40).result(5)
    bridge.busy = False
    assert fake.guide_pulses[-1][:2] == ('W', 40.0)
    assert fake.numbers[('TELESCOPE_TIMED_GUIDE_WE', 'TIMED_GUIDE_E')] == 0.0


def test_explicit_motion_pulse_still_uses_slew_motion(monkeypatch):
    fake, bridge, _ = connected(monkeypatch)
    n = len(fake.guide_pulses)
    bridge.pulse('E', 60, mode='motion').result(5)
    bridge.busy = False
    assert len(fake.guide_pulses) == n
    starts = [e for e, _ in fake.motion_events]
    assert len(starts) >= 2                     # start + stop via Ekos motionCommand


def test_pulse_limits_per_mode(monkeypatch):
    _, bridge, _ = connected(monkeypatch)
    with pytest.raises(ValueError):
        bridge.pulse('N', 5)                    # below guide minimum
    with pytest.raises(ValueError):
        bridge.pulse('N', 7000)                 # above guide maximum
    with pytest.raises(ValueError):
        bridge.pulse('N', 1500, mode='motion')  # 1.5 s at 8x would be ~100 px
    bridge.pulse('S', 1500).result(5)           # fine as a guide pulse
    bridge.busy = False


def test_mount_without_timed_guide_falls_back_to_motion(monkeypatch):
    fake, bridge, message = connected(monkeypatch, timed_guide=False)
    assert not bridge.guide_available and bridge.mode == 'motion'
    assert '8x' in message or 'slew' in message
    with pytest.raises(RuntimeError):
        bridge.set_mode('guide')
    bridge.pulse('N', 60).result(5)            # default mode is motion
    bridge.busy = False
    assert fake.guide_pulses == []


def test_prefer_motion_and_switching(monkeypatch):
    fake = FakeKStars().install(monkeypatch)
    bridge = et.EkosPulseBridge()
    bridge.connect('', 2, prefer_guide=False).result(5)
    bridge.connected = True
    assert bridge.mode == 'motion'
    bridge.set_mode('guide')
    bridge.pulse('E', 50).result(5)
    bridge.busy = False
    assert fake.guide_pulses[-1][:2] == ('E', 50.0)


def test_guide_only_connection_when_slew_speed_cannot_be_set(monkeypatch):
    """No Ekos Mount object and no INDI switch methods: guide pulses only."""
    fake = FakeKStars(ekos_mount=False)
    fake._indi_introspection = lambda: ('method getDevices\nmethod getProperties\n'
                                        'method sendProperty\nmethod setNumber\n'
                                        'method getPropertyState')
    fake.install(monkeypatch)
    bridge = et.EkosPulseBridge()
    message = bridge.connect('', 2).result(5)
    bridge.connected = True
    assert bridge.mode == 'guide' and bridge.backend is None
    assert 'unavailable' in message
    with pytest.raises(RuntimeError):
        bridge.pulse('N', 100, mode='motion')
    assert bridge.stop().result(5) == 'Guide pulses cleared'


def test_alert_state_is_reported(monkeypatch):
    _, bridge, _ = connected(monkeypatch, alert=True)
    with pytest.raises(RuntimeError, match='Alert'):
        bridge.pulse('N', 20).result(5)


def test_without_state_query_pulse_still_waits_full_duration(monkeypatch):
    fake, bridge, _ = connected(monkeypatch, state_query=False)
    t0 = time.monotonic()
    bridge.pulse('N', 200).result(5)
    assert time.monotonic() - t0 >= 0.19


def test_abort_zeroes_timed_guides(monkeypatch):
    fake, bridge, _ = connected(monkeypatch)
    fake.numbers[('TELESCOPE_TIMED_GUIDE_NS', 'TIMED_GUIDE_N')] = 900.0
    bridge.stop().result(5)
    assert all(v == 0.0 for (p, _), v in fake.numbers.items() if p.startswith('TELESCOPE_TIMED'))


# ---------------------------------------------------------------- policy
G = et.profile_for('guide')
M_ = et.profile_for('motion')
# ~4 px/s guide response, axes rotated by ~10 deg
GUIDE_M = np.array([[0.0007, 0.0040], [-0.0040, 0.0007]])


def test_guide_choice_prefers_larger_axis_no_starvation():
    # Mostly an E/W error with a small N/S residue: v3.27 always pulsed N/S first.
    error = (12.0, -1.5)
    d, ms, axis = et.choose_correction(GUIDE_M, error, G, 0.5)
    assert axis == 'EW'
    moved = et.direction_vector(GUIDE_M, d) * ms
    assert np.dot(moved, error) > 0
    assert 20 <= ms <= G.max_pulse_ms


def test_guide_choice_small_errors_still_corrected():
    # 4 px error at 50 %: ~500 ms guide pulse, ~2 px move; no dead zone.
    d, ms, _ = et.choose_correction(GUIDE_M, (0.0, -4.0), G, 0.5)
    assert d in 'NS' and 400 <= ms <= 600


def test_guide_choice_skips_negligible_axis_moves():
    assert et.choose_correction(GUIDE_M, (0.2, 0.2), G, 0.5) is None


def test_reversal_slack_bounded_per_profile():
    prev = {'NS': 'S', 'EW': None}
    d, ms, _ = et.choose_correction(GUIDE_M, (0.0, -4.0), G, 0.5, prev, {'N': 5000})
    assert d == 'N' and ms <= G.reversal_total_cap_ms
    plain = et.choose_correction(GUIDE_M, (0.0, -4.0), G, 0.5)[1]
    assert ms - plain == G.reversal_extra_cap_ms
    # motion profile keeps the v3.27 rule min(140, ms + min(40, slack))
    MM = GUIDE_M * 16
    d, ms, _ = et.choose_correction(MM, (0.0, -20.0), M_, 0.5, prev, {'N': 100})
    plain = et.choose_correction(MM, (0.0, -20.0), M_, 0.5)[1]
    assert ms == min(140, plain + 40)


def test_progress_verdict_ignores_sub_noise_pulses():
    assert et.progress_verdict(G, 6.0, 6.2, 1.0) == 'unjudged'
    assert et.progress_verdict(G, 8.0, 7.9, 3.0) == 'none'
    assert et.progress_verdict(G, 8.0, 6.0, 3.0) == 'progress'
    assert et.progress_verdict(M_, 20.0, 19.0, 10.0) == 'none'
    assert G.no_progress_strikes > M_.no_progress_strikes


def test_ascom_accepts_guide_length_pulses():
    from mount_backends import ASCOMPulseBridge
    b = ASCOMPulseBridge('alpaca', 'http://x:1/0')
    assert b.available_modes() == ('guide',)
    b.connected = True
    calls = []
    b._request = lambda method, field, params=None: calls.append((field, params)) or False
    b.pulse('N', 1500).result(5)
    assert calls[0][0] == 'pulseguide' and calls[0][1]['Duration'] == 1500
    with pytest.raises(ValueError):
        ASCOMPulseBridge.pulse(b, 'N', 9000)


def test_guide_pulse_limit_is_a_distance():
    # 4 px/s -> 1500 ms; 0.6 px/s -> 6000 ms cap (6 px would need 10000 ms)
    assert et.max_pulse_ms(GUIDE_M, G) == pytest.approx(1500, abs=30)
    assert et.max_pulse_ms(GUIDE_M * 0.15, G) == G.max_pulse_cap_ms
    assert et.max_pulse_ms(GUIDE_M * 2, G) == pytest.approx(750, abs=20)
    assert et.max_pulse_ms(GUIDE_M * 16, M_) == M_.max_pulse_ms
    d, ms, _ = et.choose_correction(GUIDE_M * 0.15, (0.0, -30.0), G, 0.5)
    assert ms == G.max_pulse_cap_ms
    # A large offset allows longer pulses at the normal guide rate (60 % of it)
    assert et.max_pulse_ms(GUIDE_M, G, 40.0) == pytest.approx(5910, abs=60)   # 24 px
    assert et.max_pulse_ms(GUIDE_M, G, 80.0) == G.max_pulse_cap_ms
    assert et.max_pulse_ms(GUIDE_M, G, 5.0) == pytest.approx(1500, abs=30)


def test_progress_along_commanded_axis():
    # Total error barely changed (other-axis drift) but the Moon moved as commanded.
    assert et.progress_verdict(G, 9.0, 8.9, 2.5, along_px=2.0) == 'progress'
    # Did not move, but still within 2x deadband: harmless, not a strike.
    assert et.progress_verdict(G, 6.0, 6.1, 2.5, along_px=0.1, deadband_px=5) == 'unjudged'
    # Did not move and the error is large: a strike.
    assert et.progress_verdict(G, 14.0, 14.2, 3.0, along_px=0.1, deadband_px=5) == 'none'
