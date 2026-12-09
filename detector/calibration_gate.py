# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""A fresh, independently verified lunar center is distinct from a terminator.

The phase-preview/terminator may be provisional. Flash monitoring must still
exclude it; mount calibration can only use it after independent, live limb
verification AND a user-initiated calibration preflight.
"""


def usable_lunar_center(result, *, geometry_locked=False,
                        calibration_active=False, preflight_active=False):
    if not result or 'circle' not in result or result.get('stale', False):
        return False
    if result.get('provisional', False):
        # An image-drawn candidate circle by itself NEVER authorizes pulses.
        return bool(geometry_locked and result.get('mount_verified', False) and
                    (calibration_active or preflight_active))
    # When sending calibration pulses with a frozen geometry, independently
    # verify the physical rim; ordinary unlocked center observations may be
    # accepted without the special frozen-circle check as before.
    if calibration_active and geometry_locked and not result.get('mount_verified', False):
        return False
    return True
