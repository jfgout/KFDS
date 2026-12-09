# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Short, fail-closed memory of independently verified lunar-center frames.

An unsuccessful fit does not erase earlier independent observations, but it
invalidates the CURRENT center so those observations cannot initiate a pulse.
Only a new verified frame and a recent second verified frame re-enable a pulse.
Every mount pulse or camera/ROI change must clear the history completely.
"""


def recent_verified_measurements(history, now, seconds=3.5, limit=4):
    recent = []
    for sample in history:
        if sample is None or len(sample) < 3:
            continue
        age = float(now) - float(sample[2])
        if 0 <= age <= seconds:
            recent.append(sample)
    return recent[-limit:]


def verification_diagnostic(result):
    if result is None:
        return 'no lunar-center measurement returned'
    method = str(result.get('method') or 'unknown')
    source = str(result.get('limb_source') or 'unknown')
    if result.get('stale'):
        reason = str(result.get('center_guard_status') or '')
        if reason:
            return 'limb center rejected: ' + reason[:125]
        return 'limb measurement stale (' + method + ')'
    if result.get('provisional'):
        return 'geometry still provisional'
    if not result.get('mount_verified'):
        detail = str(result.get('mount_verify_reason') or '')
        if detail:
            return detail[:145]
        return 'independent outer-limb check failed (' + source + ')'
    return ''
