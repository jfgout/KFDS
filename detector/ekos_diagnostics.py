#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Read-only probe of the live KStars D-Bus interfaces; never sends motion."""
import subprocess
import ast

BASE = ['gdbus', 'call', '--session', '--dest', 'org.kde.kstars']

def run(args):
    print('COMMAND:', ' '.join(args), flush=True)
    try:
        p = subprocess.run(args, text=True, capture_output=True, timeout=8)
        print('EXIT:', p.returncode)
        print('STDOUT:', p.stdout.strip()[:8000])
        print('STDERR:', p.stderr.strip()[:3000])
        return p.stdout if p.returncode == 0 else ''
    except Exception as e:
        print('ERROR:', str(e))
        return ''


def main():
    print('READ-ONLY Ekos diagnostic. No slew or movement commands are sent.')
    run(['gdbus', 'introspect', '--session', '--dest', 'org.kde.kstars',
         '--object-path', '/KStars/Ekos/Mount'])
    run(['gdbus', 'introspect', '--session', '--dest', 'org.kde.kstars',
         '--object-path', '/KStars/INDI'])
    devices = run(BASE + ['--object-path', '/KStars/INDI',
          '--method', 'org.kde.kstars.INDI.getDevices'])
    try:
        parsed = ast.literal_eval(devices.strip())
        names = parsed[0] if isinstance(parsed, tuple) else parsed
    except (ValueError, SyntaxError, TypeError, IndexError):
        names = []
    for device in names:
        print('DEVICE:', repr(device))
        props = run(BASE + ['--object-path', '/KStars/INDI',
                    '--method', 'org.kde.kstars.INDI.getProperties', device])
        # v3.28: report what the guide-pulse correction method needs (read-only).
        is_mount = 'TELESCOPE_MOTION_NS' in props and 'TELESCOPE_MOTION_WE' in props
        timed = 'TELESCOPE_TIMED_GUIDE_NS' in props and 'TELESCOPE_TIMED_GUIDE_WE' in props
        print(f'SUMMARY {device!r}: mount={is_mount} timed_guide_pulses={timed}'
              + ('' if is_mount or not timed else ' (ST-4 guide port, not used: not the mount)'))
        if is_mount and 'GUIDE_RATE' in props:
            for element in ('GUIDE_RATE_WE', 'GUIDE_RATE_NS'):
                run(BASE + ['--object-path', '/KStars/INDI',
                     '--method', 'org.kde.kstars.INDI.getNumber', device, 'GUIDE_RATE', element])
        if is_mount and timed:
            run(BASE + ['--object-path', '/KStars/INDI', '--method',
                        'org.kde.kstars.INDI.getPropertyState', device, 'TELESCOPE_TIMED_GUIDE_NS'])

if __name__ == '__main__':
    main()
