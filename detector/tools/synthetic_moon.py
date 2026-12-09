# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Physically motivated synthetic lunar frames with exact ground truth.

Used by ``tools/benchmark_geometry.py`` and by regression tests.  Nothing in
the live program imports this module.

Model
-----
* Visible hemisphere with surface normal N = (x, y, z), z toward observer.
* Sun vector S = (sin(a) n, cos(a)) where ``a`` is the phase angle and ``n`` the
  in-image unit vector toward the sunlit limb.  Lit where N.S > 0.
* Lommel-Seeliger reflectance mu0/(mu0+mu) times a smooth albedo map with
  maria and small craters; earthshine is a small constant times albedo.
* Rough terrain near the terminator: isolated sunlit peaks on the night side
  and shadowed pits on the day side.
* Seeing PSF (Gaussian) + a weak wide scattered-light halo, linear gain,
  8-bit clipping, shot + read noise, optional stars/hot pixels/sky gradient.

The illuminated fraction is f = (1 + cos a)/2 and the projected terminator is
the half-ellipse  u = k * sqrt(r^2 - v^2),  k = 1 - 2 f  (u along n).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class MoonTruth:
    circle: tuple            # (cx, cy, r) in frame pixels
    bright_angle: float      # radians, direction of the sunlit limb midpoint
    fraction: float          # illuminated fraction f
    lit_mask: np.ndarray     # bool, physically sunlit pixels (incl. peaks)
    sun_adu: np.ndarray = None  # noise-free sunlit signal (ADU, after seeing)
    params: dict = field(default_factory=dict)

    @property
    def k(self):
        return 1.0 - 2.0 * self.fraction


def _smooth_noise(rng, shape, scale, octaves=3):
    h, w = shape
    out = np.zeros(shape, np.float32)
    amp = 1.0
    for o in range(octaves):
        s = max(2, int(scale / (2 ** o)))
        small = rng.standard_normal((h // s + 3, w // s + 3)).astype(np.float32)
        big = cv2.resize(small, (w + 3 * s, h + 3 * s), interpolation=cv2.INTER_CUBIC)
        out += amp * big[s:s + h, s:s + w]
        amp *= 0.5
    out -= out.mean()
    out /= max(1e-6, out.std())
    return out


def render(width=900, height=900, cx=None, cy=None, r=330.0, fraction=0.35,
           bright_angle_deg=30.0, peak_adu=180.0, earthshine=0.035,
           sky=6.0, sky_gradient=4.0, seeing_sigma=1.4, halo_fraction=0.02,
           halo_sigma_frac=0.08, read_noise=1.6, shot=True, stars=6,
           hot_pixels=20, peaks=60, maria=0.35, cloud=0.0, seed=0,
           supersample=1, return_radiance=False):
    """Return (uint8 frame, MoonTruth).

    With ``return_radiance=True`` return (float32 radiance before optics,
    MoonTruth) instead: sunlit + earthshine surface brightness, peak ~1.0.
    """
    rng = np.random.default_rng(seed)
    if cx is None:
        cx = width / 2.0 + rng.uniform(-0.05, 0.05) * width
    if cy is None:
        cy = height / 2.0 + rng.uniform(-0.05, 0.05) * height
    a = math.acos(max(-1.0, min(1.0, 2.0 * fraction - 1.0)))  # phase angle
    th = math.radians(bright_angle_deg)
    n = np.array([math.cos(th), math.sin(th)])
    sun = np.array([math.sin(a) * n[0], math.sin(a) * n[1], math.cos(a)])

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    X = (xx - cx) / r   # pixel centers at integer coordinates
    Y = (yy - cy) / r
    rho2 = X * X + Y * Y
    # Antialiased disk coverage (sub-pixel edge) for an unbiased limb.
    dist = (np.sqrt(rho2) * r) - r
    coverage = np.clip(0.5 - dist, 0.0, 1.0)
    inside = rho2 < 1.0
    Z = np.sqrt(np.clip(1.0 - rho2, 0.0, 1.0))
    mu = np.maximum(Z, 1e-3)
    mu0 = X * sun[0] + Y * sun[1] + Z * sun[2]

    # Albedo: highlands ~1.0, maria ~0.55, plus craters.
    field_ = _smooth_noise(rng, (height, width), max(8, r * 0.35))
    mare = (field_ > 0.55 - maria).astype(np.float32)
    mare = cv2.GaussianBlur(mare, (0, 0), max(1.0, r * 0.02))
    albedo = 1.0 - 0.45 * mare
    albedo *= 1.0 + 0.06 * _smooth_noise(rng, (height, width), max(4, r * 0.04))
    for _ in range(int(25 + r / 12)):
        ang = rng.uniform(0, 2 * np.pi)
        rad = math.sqrt(rng.uniform(0, 0.9)) * r
        px, py = cx + rad * math.cos(ang), cy + rad * math.sin(ang)
        cr = rng.uniform(0.006, 0.03) * r
        cv2.circle(albedo, (int(px), int(py)), max(1, int(cr)),
                   float(rng.uniform(1.05, 1.35)), max(1, int(cr * 0.35)))
    albedo = np.clip(albedo, 0.25, 1.6)

    # Terrain roughness near terminator: lit peaks on the night side.
    lit = (mu0 > 0) & inside
    radiance = np.where(lit, albedo * mu0 / (mu0 + mu), 0.0).astype(np.float32)
    # Normalise so that the brightest part ~1.0 before gain.
    norm = float(np.percentile(radiance[lit], 99.5)) if lit.any() else 1.0
    radiance /= max(norm, 1e-6)
    peak_mask = np.zeros_like(lit)
    if peaks and 0.02 < fraction < 0.98:
        for _ in range(int(peaks)):
            v = rng.uniform(-0.97, 0.97)
            k = 1.0 - 2.0 * fraction
            half = math.sqrt(max(0.0, 1.0 - v * v))
            # Night side is u < k*half; place peaks within 0-4% R beyond.
            u = k * half - rng.uniform(0.003, 0.045)
            if u * u + v * v >= 0.97:
                continue
            t = np.array([-n[1], n[0]])
            p = np.array([cx, cy]) + r * (u * n + v * t)
            pr = max(1, int(rng.uniform(0.5, 2.2)))
            cv2.circle(radiance, (int(p[0]), int(p[1])), pr,
                       float(rng.uniform(0.12, 0.6)), -1)
            cv2.circle(peak_mask.view(np.uint8), (int(p[0]), int(p[1])), pr, 1, -1)
    lit_mask = lit | (peak_mask.astype(bool) & inside)
    sun_only = radiance.copy()
    # Earthshine on the whole disk (dominant on the night side).
    radiance += earthshine * albedo * inside
    radiance *= coverage
    if cloud > 0:
        transmission = 1.0 - cloud * (0.5 + 0.5 * np.clip(
            _smooth_noise(rng, (height, width), width * 0.3, 2), -1, 1))
        radiance *= transmission.astype(np.float32)

    if return_radiance:
        truth = MoonTruth(circle=(float(cx), float(cy), float(r)), bright_angle=th,
                          fraction=float(fraction), lit_mask=lit_mask,
                          sun_adu=sun_only * coverage, params=dict(seed=seed))
        return radiance.astype(np.float32), truth
    # Optics: seeing then a wide scattered-light halo.
    img = cv2.GaussianBlur(radiance, (0, 0), seeing_sigma) if seeing_sigma > 0 else radiance
    if halo_fraction > 0:
        hs = max(3.0, halo_sigma_frac * r)
        small = cv2.resize(img, (max(8, width // 4), max(8, height // 4)), interpolation=cv2.INTER_AREA)
        halo = cv2.GaussianBlur(small, (0, 0), hs / 4)
        halo = cv2.resize(halo, (width, height), interpolation=cv2.INTER_LINEAR)
        img = (1 - halo_fraction) * img + halo_fraction * 2.5 * halo
    signal = img * peak_adu
    sun_adu = (cv2.GaussianBlur(sun_only * coverage, (0, 0), seeing_sigma)
               if seeing_sigma > 0 else sun_only * coverage) * peak_adu
    # Sky background with a gradient.
    gx = rng.uniform(-1, 1)
    gy = rng.uniform(-1, 1)
    background = sky + sky_gradient * (gx * (xx / width - 0.5) + gy * (yy / height - 0.5))
    signal = signal + background
    for _ in range(int(stars)):
        sx, sy = rng.uniform(0, width), rng.uniform(0, height)
        if (sx - cx) ** 2 + (sy - cy) ** 2 < (1.08 * r) ** 2:
            continue
        cv2.circle(signal, (int(sx), int(sy)), 1, float(rng.uniform(30, 200)), -1)
    if shot:
        # ~1 ADU^2 variance per ADU of signal at this nominal gain.
        signal = signal + rng.standard_normal(signal.shape).astype(np.float32) * np.sqrt(
            np.maximum(signal, 0) * 0.25)
    signal = signal + rng.standard_normal(signal.shape).astype(np.float32) * read_noise
    for _ in range(int(hot_pixels)):
        signal[rng.integers(0, height), rng.integers(0, width)] = rng.uniform(80, 255)
    frame = np.clip(np.rint(signal), 0, 255).astype(np.uint8)
    truth = MoonTruth(circle=(float(cx), float(cy), float(r)),
                      bright_angle=th, fraction=float(fraction), lit_mask=lit_mask,
                      sun_adu=sun_adu.astype(np.float32),
                      params=dict(width=width, height=height, peak_adu=peak_adu,
                                  earthshine=earthshine, seeing_sigma=seeing_sigma,
                                  halo_fraction=halo_fraction, seed=seed, cloud=cloud,
                                  saturated_fraction=float(np.mean(frame[lit_mask] >= 250))
                                  if lit_mask.any() else 0.0))
    return frame, truth


def scenario_grid(seed=0, count=60, size=(900, 900)):
    """Diverse, reproducible scenarios (dict kwargs for render)."""
    rng = np.random.default_rng(seed)
    out = []
    w, h = size
    for i in range(count):
        r = float(rng.uniform(0.27, 0.45) * min(w, h))
        # Occasionally let the Moon run off the ROI edge.
        crop = rng.random() < 0.25
        if crop:
            cx = float(rng.choice([rng.uniform(-0.1 * r, 0.35 * r), rng.uniform(w - 0.35 * r, w + 0.1 * r)]))
            cy = float(rng.uniform(0.35 * h, 0.65 * h))
        else:
            cx = float(rng.uniform(r * 1.05, w - r * 1.05))
            cy = float(rng.uniform(r * 1.05, h - r * 1.05))
        exposure_class = rng.choice(['low', 'normal', 'clipped', 'heavy'], p=[.2, .35, .3, .15])
        peak = dict(low=70.0, normal=190.0, clipped=420.0, heavy=1500.0)[exposure_class]
        peak *= float(rng.uniform(0.8, 1.25))
        out.append(dict(
            width=w, height=h, cx=cx, cy=cy, r=r,
            fraction=float(rng.uniform(0.08, 0.9)),
            bright_angle_deg=float(rng.uniform(0, 360)),
            peak_adu=peak,
            earthshine=float(rng.choice([0.0, rng.uniform(0.01, 0.06)], p=[.3, .7])),
            sky=float(rng.uniform(2, 14)), sky_gradient=float(rng.uniform(0, 10)),
            seeing_sigma=float(rng.uniform(0.8, 3.0)),
            halo_fraction=float(rng.uniform(0.005, 0.05)),
            read_noise=float(rng.uniform(0.8, 3.0)),
            stars=int(rng.integers(0, 12)), hot_pixels=int(rng.integers(0, 40)),
            peaks=int(rng.integers(0, 90)), maria=float(rng.uniform(0.1, 0.6)),
            cloud=float(rng.choice([0.0, rng.uniform(0.1, 0.5)], p=[.8, .2])),
            seed=int(seed * 1000 + i), _class=str(exposure_class), _crop=bool(crop)))
    return out
