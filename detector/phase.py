# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Low-order offline lunar illuminated fraction estimate; a prior, not an ephemeris."""
from datetime import datetime,timezone
import math

def approximate_illumination_fraction(when):
    if isinstance(when,str):when=datetime.fromisoformat(when.replace('Z','+00:00'))
    if when.tzinfo is None:raise ValueError('Capture UTC must be timezone aware')
    when=when.astimezone(timezone.utc)
    d=when.timestamp()/86400.+2440587.5-2451545.
    g=math.radians((357.528+.9856003*d)%360.)
    mean_sun=(280.460+.9856474*d)%360.
    sun=mean_sun+1.915*math.sin(g)+.020*math.sin(2*g)
    lm=(218.316+13.176396*d)%360.
    mm=math.radians((134.963+13.064993*d)%360.)
    dd=math.radians((297.850+12.190749*d)%360.)
    moon=lm+6.289*math.sin(mm)+1.274*math.sin(2*dd-mm)+.658*math.sin(2*dd)+.214*math.sin(2*mm)-.186*math.sin(g)
    return float(max(0.,min(1.,(1.-math.cos(math.radians((moon-sun)%360.)))*.5)))

SYNODIC_MONTH_DAYS = 29.530588853


def illumination_from_moon_age(age_days):
    """Illuminated fraction from lunar age, a simplified synodic approximation.

    Zero means new Moon; half a lunation means full Moon. Real lunar orbital
    speed varies; a true UTC ephemeris should take precedence when available.
    """
    age=float(age_days)
    if not math.isfinite(age) or age<0 or age>=SYNODIC_MONTH_DAYS:
        raise ValueError(f'Moon age must be within 0 to {SYNODIC_MONTH_DAYS:.5f} days')
    return float((1.-math.cos(2.*math.pi*age/SYNODIC_MONTH_DAYS))*.5)


def lunar_phase_info(when):
    """Approximate UTC lunar age, illuminated fraction, waxing flag.

    Uses a compact solar/lunar longitude series rather than a downloaded JPL
    ephemeris. Age is an *approximate phase-equivalent age*, not exact time
    elapsed since conjunction. No network requirement.
    """
    if isinstance(when,str):when=datetime.fromisoformat(when.replace('Z','+00:00'))
    if when.tzinfo is None:raise ValueError('UTC datetime must have timezone')
    dt=when.astimezone(timezone.utc)
    d=dt.timestamp()/86400.+2440587.5-2451545.
    g=math.radians((357.528+.9856003*d)%360.)
    sun=(280.460+.9856474*d)+1.915*math.sin(g)+.020*math.sin(2*g)
    mm=math.radians((134.963+13.064993*d)%360.)
    dd=math.radians((297.850+12.190749*d)%360.)
    moon=(218.316+13.176396*d)+6.289*math.sin(mm)+1.274*math.sin(2*dd-mm)+.658*math.sin(2*dd)+.214*math.sin(2*mm)-.186*math.sin(g)
    elongation=(moon-sun)%360.
    f=approximate_illumination_fraction(dt)
    return dict(age_days=float(elongation/360.*SYNODIC_MONTH_DAYS),
                illuminated_fraction=f,waxing=bool(elongation<180),
                elongation_degrees=float(elongation),
                source='approximate_solar_lunar_longitudes')
