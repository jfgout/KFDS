# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Moon-fixed scene for exposure-ladder / tracking simulations.

The lunar radiance is computed once (Moon-fixed); each frame applies a
sub-pixel telescope drift, seeing, a WIDE scattered-light glare (linear in
exposure, moves with the Moon), static optical artefacts (sky gradient, a
fixed ghost, black-level offset) and a linear 8-bit sensor with clipping.

    scene = MoonScene(...)
    frame, (cx, cy) = scene.frame(t_seconds, exposure_multiplier)
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from synthetic_moon import render


class MoonScene:
    def __init__(self, width=900, height=800, cx=450.0, cy=400.0, r=300.0, fraction=0.3,
                 bright_angle_deg=250.0, earthshine=0.004, peak_adu=150.0, seed=1,
                 glare_fraction=0.12, glare_core_frac=0.06, glare_wing_frac=0.45,
                 seeing_sigma=1.6, sky=3.0, sky_gradient=6.0, black=6.0, read_noise=1.4,
                 ghost=0.002, drift_px_per_s=(0.06, -0.035), periodic_px=3.0,
                 periodic_s=480.0, jitter_px=0.25, peaks=40,
                 mirror_ghost=0.0, ghost_defocus_frac=0.12, field_glare=0.0,
                 axis=None):
        self.w, self.h, self.r = width, height, float(r)
        self.c0 = np.array([cx, cy], float)
        self.pad = int(0.6 * r) + 40
        W, H = width + 2 * self.pad, height + 2 * self.pad
        self.radiance, self.truth = render(
            width=W, height=H, cx=cx + self.pad, cy=cy + self.pad, r=r, fraction=fraction,
            bright_angle_deg=bright_angle_deg, earthshine=earthshine, seed=seed,
            peaks=peaks, return_radiance=True)
        self.fraction = fraction
        self.bright_angle = math.radians(bright_angle_deg)
        self.peak_adu = float(peak_adu)
        self.glare_fraction = float(glare_fraction)
        self.glare_sigmas = (glare_core_frac * r, glare_wing_frac * r)
        self.seeing = float(seeing_sigma)
        self.black = float(black)
        self.read_noise = float(read_noise)
        self.drift = np.array(drift_px_per_s, float)
        self.periodic_px = float(periodic_px)
        self.periodic_s = float(periodic_s)
        self.jitter = float(jitter_px)
        self.rng = np.random.default_rng(seed + 1000)
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        g = np.random.default_rng(seed).uniform(-1, 1, 2)
        self.sky = (sky + sky_gradient * (g[0] * (xx / width - .5) + g[1] * (yy / height - .5))).astype(np.float32)
        # Static ghost (internal reflection) - does NOT move with the Moon.
        self.ghost = (ghost * np.exp(-((xx - 0.2 * width) ** 2 + (yy - 0.75 * height) ** 2)
                                     / (2 * (0.12 * min(width, height)) ** 2))).astype(np.float32)
        self.total_flux = float(self.radiance.sum())
        # Hyperstar-like artefacts:
        #  * mirror_ghost: defocused reflection of the Moon through the optical
        #    axis (it moves OPPOSITE to the Moon when the telescope drifts);
        #  * field_glare: scattered-light strength grows with the Moon's
        #    distance from the axis (not shift-invariant).
        self.mirror_ghost = float(mirror_ghost)
        self.ghost_defocus = float(ghost_defocus_frac) * r
        self.field_glare = float(field_glare)
        self.axis = np.array(axis if axis is not None else (width / 2.0, height / 2.0), float)

    def center(self, t):
        per = self.periodic_px * math.sin(2 * math.pi * t / self.periodic_s)
        d = self.drift * t + np.array([per, 0.3 * per])
        return self.c0 + d

    def _optics(self, shifted):
        img = cv2.GaussianBlur(shifted, (0, 0), self.seeing) if self.seeing > 0 else shifted
        if self.glare_fraction > 0:
            small = cv2.resize(shifted, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
            core = cv2.GaussianBlur(small, (0, 0), self.glare_sigmas[0] / 4)
            wing = cv2.GaussianBlur(small, (0, 0), self.glare_sigmas[1] / 4)
            glare = cv2.resize(0.6 * core + 0.4 * wing, (shifted.shape[1], shifted.shape[0]),
                               interpolation=cv2.INTER_LINEAR)
            img = (1 - self.glare_fraction) * img + self.glare_fraction * glare
        return img

    def frame(self, t, exposure=1.0, jitter=True):
        c = self.center(t)
        if jitter and self.jitter > 0:
            c = c + self.rng.normal(0, self.jitter, 2)
        d = c - self.c0
        M = np.float32([[1, 0, d[0] - self.pad], [0, 1, d[1] - self.pad]])
        shifted = cv2.warpAffine(self.radiance, M, (self.w, self.h), flags=cv2.INTER_LINEAR,
                                 borderValue=0)
        lin = self._optics(shifted)
        if self.field_glare:
            off = np.hypot(*(c - self.axis)) / (0.5 * min(self.w, self.h))
            extra = self.field_glare * off
            small = cv2.resize(shifted, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
            wide = cv2.resize(cv2.GaussianBlur(small, (0, 0), 0.6 * self.r / 4),
                              (self.w, self.h), interpolation=cv2.INTER_LINEAR)
            lin = lin + extra * wide
        if self.mirror_ghost:
            # point reflection through the optical axis
            Mg = np.float32([[-1, 0, 2 * self.axis[0]], [0, -1, 2 * self.axis[1]]])
            mirrored = cv2.warpAffine(shifted, Mg, (self.w, self.h), flags=cv2.INTER_LINEAR)
            k = int(2 * round(self.ghost_defocus) + 1)
            disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)).astype(np.float32)
            disk /= disk.sum()
            small = cv2.resize(mirrored, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
            ks = max(3, k // 4 | 1)
            dsmall = cv2.resize(disk, (ks, ks), interpolation=cv2.INTER_AREA)
            dsmall /= dsmall.sum()
            ghost = cv2.resize(cv2.filter2D(small, -1, dsmall), (self.w, self.h),
                               interpolation=cv2.INTER_LINEAR)
            lin = lin + self.mirror_ghost * ghost
        signal = exposure * (self.peak_adu * lin + self.sky + self.peak_adu * self.ghost * 6.0)
        signal = signal + self.rng.normal(0, 1, signal.shape).astype(np.float32) * np.sqrt(
            self.read_noise ** 2 + 0.25 * np.maximum(signal, 0))
        signal += self.black
        return np.clip(np.rint(signal), 0, 255).astype(np.uint8), (float(c[0]), float(c[1]))
