# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""In-process stand-in for the KStars session D-Bus used by ekos_tracking.

Install with ``FakeKStars(...).install(monkeypatch_or_module)``: it replaces
``ekos_tracking._run`` (the single gdbus entry point) and records every
command, so tests can check exactly what would be sent to the mount.

The fake models: the Ekos Mount object (motionCommand, slewRate property),
the KStars INDI object (getDevices, getProperties, setSwitch, setNumber,
getNumber, sendProperty, getPropertyState) and INDI timed guide pulses that
stay Busy for their duration.  A camera with an ST-4 port is present by
default, because it also advertises TELESCOPE_TIMED_GUIDE_NS/WE.
"""
import re
import threading
import time

import ekos_tracking as et


class FakeKStars:
    def __init__(self, mount='iOptron CEM70', timed_guide=True, guide_rate=0.5,
                 ekos_mount=True, state_query=True, camera_st4=True, alert=False):
        self.mount = mount
        self.timed_guide = timed_guide
        self.guide_rate = guide_rate
        self.ekos_mount = ekos_mount
        self.state_query = state_query
        self.camera = 'ZWO CCD ASI2600MM Duo' if camera_st4 else None
        self.alert = alert
        self.slew_index = 0
        self.numbers = {}
        self.switches = {}
        self.busy_until = {}
        self.log = []               # (method, args)
        self.guide_pulses = []      # (direction, ms, t_send)
        self.motion_events = []     # (element, state, t)
        self.lock = threading.Lock()

    # -- helpers ----------------------------------------------------------
    def _props(self, device):
        if device == self.mount:
            names = ['TELESCOPE_MOTION_NS.MOTION_NORTH', 'TELESCOPE_MOTION_NS.MOTION_SOUTH',
                     'TELESCOPE_MOTION_WE.MOTION_WEST', 'TELESCOPE_MOTION_WE.MOTION_EAST',
                     'TELESCOPE_SLEW_RATE.1x', 'TELESCOPE_SLEW_RATE.2x', 'TELESCOPE_SLEW_RATE.8x']
            if self.timed_guide:
                names += ['TELESCOPE_TIMED_GUIDE_NS.TIMED_GUIDE_N', 'TELESCOPE_TIMED_GUIDE_NS.TIMED_GUIDE_S',
                          'TELESCOPE_TIMED_GUIDE_WE.TIMED_GUIDE_W', 'TELESCOPE_TIMED_GUIDE_WE.TIMED_GUIDE_E',
                          'GUIDE_RATE.GUIDE_RATE_WE', 'GUIDE_RATE.GUIDE_RATE_NS']
            return [device + '.' + n for n in names]
        if device == self.camera:
            return [device + '.' + n for n in (
                'CCD_EXPOSURE.CCD_EXPOSURE_VALUE',
                'TELESCOPE_TIMED_GUIDE_NS.TIMED_GUIDE_N', 'TELESCOPE_TIMED_GUIDE_NS.TIMED_GUIDE_S',
                'TELESCOPE_TIMED_GUIDE_WE.TIMED_GUIDE_W', 'TELESCOPE_TIMED_GUIDE_WE.TIMED_GUIDE_E')]
        raise RuntimeError('No such device ' + device)

    def _indi_introspection(self):
        methods = ['getDevices', 'getProperties', 'setSwitch', 'getSwitch', 'sendProperty',
                   'setNumber', 'getNumber']
        if self.state_query:
            methods.append('getPropertyState')
        return 'interface org.kde.kstars.INDI {\n' + '\n'.join(
            f'  method {m}' for m in methods) + '\n}'

    # -- the replacement for ekos_tracking._run ----------------------------
    def run(self, args, timeout=4):
        with self.lock:
            return self._run(list(args))

    def _run(self, args):
        assert args[0] == 'gdbus'
        if args[1] == 'introspect':
            path = args[args.index('--object-path') + 1]
            if path == et.PATH:
                if not self.ekos_mount:
                    raise RuntimeError('No such object path')
                return ('interface org.kde.kstars.Ekos.Mount {\n method motionCommand\n'
                        ' method abort\n property slewRate\n}')
            if path == et.INDI_PATH:
                return self._indi_introspection()
            raise RuntimeError('No such object path ' + path)
        method = args[args.index('--method') + 1]
        rest = args[args.index('--method') + 2:]
        name = method.rsplit('.', 1)[1]
        self.log.append((name, tuple(rest)))
        now = time.monotonic()
        if method.startswith('org.freedesktop.DBus.Properties'):
            if name == 'Get':
                return f'(<int32 {self.slew_index}>,)'
            if name == 'Set':
                self.slew_index = int(re.search(r'(-?\d+)>', rest[2]).group(1))
                return '()'
        if name == 'motionCommand':
            self.motion_events.append((rest, now))
            return '(true,)'
        if name == 'abort':
            return '(true,)'
        if name == 'getDevices':
            devices = [self.mount] + ([self.camera] if self.camera else [])
            return '([' + ', '.join(repr(d) for d in devices) + '],)'
        if name == 'getProperties':
            return '([' + ', '.join(repr(p) for p in self._props(rest[0])) + '],)'
        if name == 'setSwitch':
            device, prop, element, state = rest
            self.switches[(prop, element)] = state
            self.motion_events.append(((prop, element, state), now))
            return '(true,)'
        if name == 'setNumber':
            device, prop, element, value = rest
            assert device == self.mount, 'guide pulse sent to a non-mount device'
            self.numbers[(prop, element)] = float(value)
            return '(true,)'
        if name == 'getNumber':
            device, prop, element = rest
            if prop == 'GUIDE_RATE' and self.guide_rate is not None and element != 'GUIDE_RATE':
                return f'({self.guide_rate},)'
            return '(-1.0,)'
        if name == 'sendProperty':
            device, prop = rest
            if prop.startswith('TELESCOPE_TIMED_GUIDE_'):
                axis = prop[-2:]
                elements = ('N', 'S') if axis == 'NS' else ('W', 'E')
                for d in elements:
                    ms = self.numbers.get((prop, 'TIMED_GUIDE_' + d), 0.0)
                    if ms > 0:
                        self.guide_pulses.append((d, ms, now))
                        self.busy_until[prop] = now + ms / 1000.0
                if all(self.numbers.get((prop, 'TIMED_GUIDE_' + d), 0.0) == 0 for d in elements):
                    self.busy_until[prop] = now      # zero = stop
            return '(true,)'
        if name == 'getPropertyState':
            device, prop = rest
            if self.alert:
                return "('Alert',)"
            return "('Busy',)" if now < self.busy_until.get(prop, 0.0) else "('Ok',)"
        raise RuntimeError('Unhandled fake D-Bus call ' + method)

    def install(self, monkeypatch=None):
        if monkeypatch is not None:
            monkeypatch.setattr(et, '_run', self.run)
        else:
            et._run = self.run
        return self
