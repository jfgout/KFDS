# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Robust lunar limb and terminator geometry (v3.28).

Two physical facts make this much more robust than threshold contours:

1.  **The sunlit limb is always a semicircle** (cusp to cusp, for every phase)
    and at every limb point the brightness gradient points *toward the disk
    centre*.  Edge points carrying gradient direction let a RANSAC circle fit
    reject terminator edges, crater rims, stars, hot pixels and the image
    border.  A clipped (saturated) limb is pushed outward by blooming; such
    points get their own radius offset so the centre stays unbiased, and the
    unsaturated limb (Earthshine side, dim horns) fixes the true radius when
    it is visible.

2.  **The projected terminator is a half-ellipse** sharing the cusps with the
    limb: u = k * sqrt(R^2 - v^2), k = 1 - 2 f.  Given the circle it has only
    two unknowns: the bright-limb direction and the illuminated fraction.
    These are fitted *photometrically* to every pixel of the disk with a
    clipped Lommel-Seeliger model, so the answer does not depend on an ADU
    threshold, on exposure, on maria, or on saturation.

The search boundary handed to the flash mask is that model terminator moved
darkward by the user margin, and additionally beyond the observed "last
light" of the connected sunlit region in the reference frame.  Isolated
sunlit peaks beyond the terminator are left to the live search mask, which
removes compact bright spots separately.

Everything here is pure NumPy/OpenCV/SciPy (no Qt), so it can be tested and
replayed offline.  Results are *proposals*; approval/locking/guiding gates in
the GUI are unchanged.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

try:  # SciPy is in requirements.txt; keep a fallback for the photometric refine
    from scipy.optimize import least_squares
except Exception:  # pragma: no cover
    least_squares = None

SATURATION_LEVEL = 250


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _to_uint8(frame):
    img = np.asarray(frame)
    if img.ndim != 2:
        raise ValueError('grayscale frame required')
    if img.dtype == np.uint8:
        return img
    if img.dtype == np.uint16:
        top = max(255, int(img.max()))
        bits = max(8, int(math.ceil(math.log2(top + 1))))
        return cv2.convertScaleAbs(img, alpha=255.0 / ((1 << bits) - 1))
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def _downsample(img, max_dim):
    h, w = img.shape
    scale = min(1.0, float(max_dim) / max(h, w))
    if scale < 1.0:
        small = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))),
                           interpolation=cv2.INTER_AREA)
        # actual per-axis scale after rounding
        sx = small.shape[1] / w
        sy = small.shape[0] / h
        return small, (sx, sy)
    return img, (1.0, 1.0)


def _to_full(x, y, sc):
    """Map pixel-centre coordinates of a resized image back to the original."""
    sx, sy = sc
    return (x + 0.5) / sx - 0.5, (y + 0.5) / sy - 0.5


def _to_small(x, y, sc):
    sx, sy = sc
    return (x + 0.5) * sx - 0.5, (y + 0.5) * sy - 0.5


def _noise_and_sky(img):
    """Robust dark level and per-pixel noise from the darkest part of the frame."""
    step = max(1, int(max(img.shape) // 400))
    sub = img[::step, ::step].astype(np.float32)
    sky = float(np.percentile(sub, 10))
    dark = img.astype(np.float32)
    dx = dark[:, 1:] - dark[:, :-1]
    sel = (img[:, 1:] <= np.percentile(sub, 35)) & (img[:, :-1] <= np.percentile(sub, 35))
    vals = dx[sel]
    if vals.size < 100:
        vals = dx.ravel()
    mad = float(np.median(np.abs(vals - np.median(vals))))
    noise = max(0.5, 1.4826 * mad / math.sqrt(2.0))
    return sky, noise


def _bins_covered(angles, nbins=72):
    b = np.floor((np.mod(angles, 2 * np.pi)) / (2 * np.pi) * nbins).astype(int) % nbins
    return np.unique(b)


# ---------------------------------------------------------------------------
# 1. limb circle
# ---------------------------------------------------------------------------
def _content_bounds(img, max_band=0.3):
    """(x0, y0, x1, y1) of real image content, excluding uniform border bands.

    Saved frames / screenshots can carry black letterbox bands, a constant
    separator line or a UI strip at the border. Such bands have (almost) no
    pixel-to-pixel variation; their inner edge is a strong straight edge that
    must not feed the limb fit.
    """
    h, w = img.shape
    f = img.astype(np.float32)
    col_var = f.std(axis=0)
    row_var = f.std(axis=1)
    lo, hi = np.percentile(f[::4, ::4], [5, 99.5])
    flat = max(0.8, 0.012 * float(hi - lo))

    def scan(v, limit):
        n = 0
        while n < limit and v[n] < flat:
            n += 1
        return n
    x0 = scan(col_var, int(max_band * w))
    x1 = w - scan(col_var[::-1], int(max_band * w))
    y0 = scan(row_var, int(max_band * h))
    y1 = h - scan(row_var[::-1], int(max_band * h))
    return x0, y0, x1, y1


def _edge_points(img, noise, sigma=1.0, max_points=6000):
    f = img.astype(np.float32)
    blur = cv2.GaussianBlur(f, (0, 0), sigma)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    # Sobel(ksize=3) of white noise blurred by sigma: std ~ 8*noise*0.16/sigma
    g_noise = max(0.4, noise * 1.35 / max(0.6, sigma))
    scale = 4.0
    dx = np.clip(gx * scale, -32767, 32767).astype(np.int16)
    dy = np.clip(gy * scale, -32767, 32767).astype(np.int16)
    # Thresholds from the noise AND from the frame's brightness range: on
    # very smooth data (heavy downsampling, compression, zero-clipped
    # padding) the noise estimate collapses and texture would swamp the fit.
    step = max(1, int(max(img.shape) // 300))
    lo_hi = np.percentile(img[::step, ::step], [10, 99.5])
    rng_floor = 0.035 * 1.6 * float(lo_hi[1] - lo_hi[0])
    high = scale * max(5.5 * g_noise, 2.0, rng_floor)
    low = scale * max(2.8 * g_noise, 1.0, 0.5 * rng_floor)
    edges = cv2.Canny(dx, dy, low, high, L2gradient=True)
    h, w = img.shape
    bx0, by0, bx1, by1 = _content_bounds(img)
    edges[:by0 + 4, :] = 0
    edges[max(0, by1 - 4):, :] = 0
    edges[:, :bx0 + 4] = 0
    edges[:, max(0, bx1 - 4):] = 0
    ys, xs = np.nonzero(edges)
    gxv = gx[ys, xs]
    gyv = gy[ys, xs]
    mag = np.hypot(gxv, gyv)
    good = mag > 1e-6
    ys, xs, gxv, gyv, mag = ys[good], xs[good], gxv[good], gyv[good], mag[good]
    if len(mag) > max_points:
        # keep the strongest edges (the limb is the strongest long edge).
        # v3.29: identical on every computer. np.argpartition's order depends
        # on the CPU (numpy picks SIMD kernels at run time) and the RANSAC
        # below draws points by index, so the fit differed between computers.
        # The ranking uses the integer gradients that Canny saw (exact integer
        # arithmetic; the float Sobel output differs in its last bits between
        # OpenCV builds), a stable sort (ties by image position), and keeps
        # the chosen points in image order.
        qx = dx[ys, xs].astype(np.int64)
        qy = dy[ys, xs].astype(np.int64)
        keep = np.sort(np.argsort(-(qx * qx + qy * qy), kind='stable')[:max_points])
        ys, xs, gxv, gyv, mag = ys[keep], xs[keep], gxv[keep], gyv[keep], mag[keep]
    return (np.column_stack((xs, ys)).astype(np.float64),
            np.column_stack((gxv / mag, gyv / mag)).astype(np.float64),
            (mag / g_noise).astype(np.float64), blur)


def _circles_from_triples(P, idx):
    A = P[idx[:, 0]]
    B = P[idx[:, 1]]
    C = P[idx[:, 2]]
    ax, ay = A[:, 0], A[:, 1]
    bx, by = B[:, 0], B[:, 1]
    cx, cy = C[:, 0], C[:, 1]
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    with np.errstate(divide='ignore', invalid='ignore'):
        a2 = ax * ax + ay * ay
        b2 = bx * bx + by * by
        c2 = cx * cx + cy * cy
        ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
        uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
        r = np.hypot(ax - ux, ay - uy)
    return ux, uy, r


def _bright_points(img, noise, rng, max_points=5000):
    """Coordinates of clearly sunlit pixels (well above sky and most glare)."""
    step = max(1, int(max(img.shape) // 320))
    bx0, by0, bx1, by1 = _content_bounds(img)
    content = np.zeros(img.shape, bool)
    content[by0 + 2:max(by0 + 2, by1 - 2), bx0 + 2:max(bx0 + 2, bx1 - 2)] = True
    content = content[::step, ::step]
    sub = img[::step, ::step]
    sky = float(np.percentile(sub, 10))
    top = float(np.percentile(sub, 99.5))
    if top - sky < max(12.0, 6 * noise):
        return None
    blur = cv2.GaussianBlur(sub, (0, 0), 1.0)
    ys, xs = np.nonzero((blur > sky + 0.6 * (top - sky)) & content)
    if xs.size < 50:
        return None
    if xs.size > max_points:
        pick = rng.choice(xs.size, max_points, replace=False)
        xs, ys = xs[pick], ys[pick]
    return np.column_stack((xs * step + (step - 1) / 2.0, ys * step + (step - 1) / 2.0)).astype(np.float64)


def _outside_fraction(B, hx, hy, hr, slack=1.07):
    out = np.empty(len(hx))
    for i in range(len(hx)):
        d2 = (B[:, 0] - hx[i]) ** 2 + (B[:, 1] - hy[i]) ** 2
        out[i] = np.mean(d2 > (slack * hr[i] + 2.0) ** 2)
    return out


def _score_hypotheses(P, G, W, hx, hy, hr, tol_frac=0.006, min_tol=1.2, cos_min=0.9):
    """Weighted inlier score for many circle hypotheses (vectorised)."""
    scores = np.zeros(len(hx))
    for s in range(0, len(hx), 64):
        cx = hx[s:s + 64, None]
        cy = hy[s:s + 64, None]
        r = hr[s:s + 64, None]
        vx = cx - P[None, :, 0]
        vy = cy - P[None, :, 1]
        d = np.hypot(vx, vy)
        res = np.abs(d - r)
        tol = np.maximum(min_tol, tol_frac * r)
        cosang = (vx * G[None, :, 0] + vy * G[None, :, 1]) / np.maximum(d, 1e-9)
        inl = (res < tol) & (cosang > cos_min)
        scores[s:s + 64] = np.sum(inl * W[None, :] * (1 - (res / tol) ** 2), axis=1)
    return scores


def _fit_circle_saturation_aware(P, sat, w, init, iters=12):
    """Huber-weighted geometric circle fit with a separate radius offset for
    points whose bright side is clipped (blooming moves them outward)."""
    cx, cy, r = map(float, init)
    use_delta = (np.count_nonzero(sat) >= 15 and np.count_nonzero(~sat) >= 15)
    if use_delta:
        # both classes must span real arc, not one clump
        a_s = np.arctan2(P[sat, 1] - cy, P[sat, 0] - cx)
        a_u = np.arctan2(P[~sat, 1] - cy, P[~sat, 0] - cx)
        use_delta = len(_bins_covered(a_s, 36)) >= 4 and len(_bins_covered(a_u, 36)) >= 4
    delta = 0.0
    s = sat.astype(np.float64)
    for _ in range(iters):
        vx = P[:, 0] - cx
        vy = P[:, 1] - cy
        d = np.maximum(np.hypot(vx, vy), 1e-9)
        res = d - r - delta * s
        mad = float(np.median(np.abs(res))) * 1.4826 + 0.3
        k = 1.5 * mad
        hub = np.where(np.abs(res) <= k, 1.0, k / np.maximum(np.abs(res), 1e-9))
        ww = w * hub
        # Jacobian of res wrt (cx, cy, r, delta)
        J = np.column_stack((-vx / d, -vy / d, -np.ones_like(d), -s))
        if not use_delta:
            J = J[:, :3]
        JW = J * ww[:, None]
        try:
            step = np.linalg.solve(JW.T @ J + 1e-9 * np.eye(J.shape[1]), -(JW.T @ res))
        except np.linalg.LinAlgError:
            break
        cx += step[0]
        cy += step[1]
        r += step[2]
        if use_delta:
            delta = float(np.clip(delta + step[3], 0.0, 0.06 * r))
        if np.max(np.abs(step[:3])) < 1e-3:
            break
    vx = P[:, 0] - cx
    vy = P[:, 1] - cy
    res = np.hypot(vx, vy) - r - delta * s
    return (cx, cy, r), delta, res, use_delta


def fit_limb_circle(img, noise=None, prior=None, expected_radius=None, seed=7,
                    hypotheses=1800, check_containment=True):
    """Robust outer-limb circle in ``img`` pixel coordinates (8-bit input).

    Returns a dict with circle, diagnostics and ``ok``; or None if no limb.
    """
    img = _to_uint8(img)
    h, w = img.shape
    if noise is None:
        _, noise = _noise_and_sky(img)
    P, G, M, blur = _edge_points(img, noise)
    if len(P) < 25:
        return None
    rng = np.random.default_rng(seed)
    W = np.sqrt(np.minimum(M, 400.0))
    # Keep the scoring cost bounded on cluttered frames.
    if len(P) > 6000:
        keep = rng.choice(len(P), 6000, replace=False, p=W / W.sum())
        P, G, M, W = P[keep], G[keep], M[keep], W[keep]
    n = len(P)
    rmin = max(12.0, 0.05 * min(h, w))
    rmax = 1.6 * max(h, w)
    prob = W / W.sum()
    idx = rng.choice(n, size=(hypotheses, 3), replace=True, p=prob)
    ok = (idx[:, 0] != idx[:, 1]) & (idx[:, 1] != idx[:, 2]) & (idx[:, 0] != idx[:, 2])
    idx = idx[ok]
    hx, hy, hr = _circles_from_triples(P, idx)
    valid = np.isfinite(hx) & np.isfinite(hy) & (hr > rmin) & (hr < rmax)
    valid &= (hx > -0.8 * w) & (hx < 1.8 * w) & (hy > -0.8 * h) & (hy < 1.8 * h)
    if expected_radius is not None:
        valid &= np.abs(hr - expected_radius) < 0.25 * expected_radius
    # gradient at each of the three points must point toward the centre
    for j in range(3):
        p = P[idx[:, j]]
        g = G[idx[:, j]]
        vx = hx - p[:, 0]
        vy = hy - p[:, 1]
        d = np.maximum(np.hypot(vx, vy), 1e-9)
        with np.errstate(invalid="ignore"):
            valid &= (vx * g[:, 0] + vy * g[:, 1]) / d > 0.85
    hx, hy, hr = hx[valid], hy[valid], hr[valid]
    if prior is not None:
        hx = np.append(hx, prior[0])
        hy = np.append(hy, prior[1])
        hr = np.append(hr, prior[2])
    if len(hx) == 0:
        return None
    # cheap pre-score on a subset, full score on the best few
    sub = rng.choice(n, size=min(n, 700), replace=False)
    pre = _score_hypotheses(P[sub], G[sub], W[sub], hx, hy, hr)
    top = np.argsort(-pre, kind='stable')[:40]       # v3.29: same order on every CPU
    full = _score_hypotheses(P, G, W, hx[top], hy[top], hr[top])
    # Silhouette containment: the sunlit Moon lies entirely INSIDE its limb.
    # A circle fitted to a (polarity-consistent) gibbous terminator arc leaves
    # clearly lit pixels outside it - reject such hypotheses.
    bright_pts = _bright_points(img, noise, rng) if check_containment else None
    if bright_pts is not None:
        outside = _outside_fraction(bright_pts, hx[top], hy[top], hr[top])
        full = np.where(outside > 0.05, -np.inf, full * (1 - 6 * outside))
    if expected_radius is not None:
        full = full * (1 - np.clip(np.abs(hr[top] - expected_radius) / expected_radius, 0, 1))
    if not np.isfinite(full).any():
        return None
    best = top[int(np.argmax(full))]
    c0 = (float(hx[best]), float(hy[best]), float(hr[best]))
    if not np.isfinite(c0).all():
        return None

    # --- refinement -------------------------------------------------------
    circle = c0
    sat_all = None
    for it in range(3):
        cx, cy, r = circle
        vx = cx - P[:, 0]
        vy = cy - P[:, 1]
        d = np.maximum(np.hypot(vx, vy), 1e-9)
        cosang = (vx * G[:, 0] + vy * G[:, 1]) / d
        tol = max(2.0, (0.02 if it == 0 else 0.010) * r)
        inl = (np.abs(d - r) < tol) & (cosang > 0.85)
        if np.count_nonzero(inl) < 20:
            return None
        Pi = P[inl]
        Gi = G[inl]
        # Is the bright side of this edge point clipped?
        probe = np.rint(Pi + 2.5 * Gi).astype(int)
        probe[:, 0] = np.clip(probe[:, 0], 0, w - 1)
        probe[:, 1] = np.clip(probe[:, 1], 0, h - 1)
        sat = img[probe[:, 1], probe[:, 0]] >= SATURATION_LEVEL
        circle, delta, res, used_delta = _fit_circle_saturation_aware(
            Pi, sat, W[inl], circle)
    cx, cy, r = circle
    if not (rmin * 0.8 < r < rmax and np.isfinite(circle).all()):
        return None
    # --- diagnostics ------------------------------------------------------
    ang = np.arctan2(Pi[:, 1] - cy, Pi[:, 0] - cx)
    covered = _bins_covered(ang)
    # which 5-degree bins of the limb are actually inside the frame?
    t = (np.arange(72) + 0.5) / 72 * 2 * np.pi
    lx = cx + r * np.cos(t)
    ly = cy + r * np.sin(t)
    bx0, by0, bx1, by1 = _content_bounds(img)
    visible = (lx > bx0 + 3) & (lx < bx1 - 4) & (ly > by0 + 3) & (ly < by1 - 4)
    n_visible = int(np.count_nonzero(visible))
    rms = float(np.sqrt(np.mean(np.minimum(res, 3 * max(1.0, 0.01 * r)) ** 2)))
    inner = np.rint(Pi + 3.0 * Gi).astype(int)
    outer = np.rint(Pi - 3.0 * Gi).astype(int)
    for q in (inner, outer):
        q[:, 0] = np.clip(q[:, 0], 0, w - 1)
        q[:, 1] = np.clip(q[:, 1], 0, h - 1)
    contrast = float(np.median(blur[inner[:, 1], inner[:, 0]] - blur[outer[:, 1], outer[:, 0]]))
    sat_frac = float(np.mean(sat)) if len(sat) else 0.0
    coverage_deg = 5.0 * len(covered)
    outside_lit = (float(_outside_fraction(bright_pts, np.array([cx]), np.array([cy]), np.array([r]))[0])
                   if bright_pts is not None else 0.0)
    ok = (len(Pi) >= 30 and coverage_deg >= 70 and rms <= max(1.6, 0.012 * r)
          and contrast > 4 * noise and outside_lit <= 0.05)
    confidence = float(np.clip(coverage_deg / 180.0, 0, 1) *
                       np.clip(1.5 - rms / max(1.0, 0.01 * r), 0, 1) *
                       np.clip(len(Pi) / (0.5 * math.pi * r), 0, 1))
    return dict(circle=(float(cx), float(cy), float(r)), ok=bool(ok),
                inliers=int(len(Pi)), coverage_deg=float(coverage_deg),
                visible_limb_deg=5.0 * n_visible, rms_px=rms,
                limb_contrast=contrast, saturated_limb_fraction=sat_frac,
                bloom_offset_px=float(delta) if used_delta else None,
                radius_saturation_biased=bool(sat_frac > 0.85 and not used_delta),
                lit_outside_fraction=outside_lit,
                confidence=confidence, noise=float(noise),
                _points=Pi, _grads=Gi, _sat=sat)


# ---------------------------------------------------------------------------
# 2. physical terminator
# ---------------------------------------------------------------------------
def _disk_samples(img, circle, max_samples=9000, rho_max=0.97, blur_sigma=None):
    h, w = img.shape
    cx, cy, r = circle
    sig = blur_sigma if blur_sigma is not None else max(1.0, 0.006 * r)
    sm = cv2.GaussianBlur(img.astype(np.float32), (0, 0), sig)
    x0, x1 = max(0, int(cx - r)), min(w, int(cx + r) + 1)
    y0, y1 = max(0, int(cy - r)), min(h, int(cy + r) + 1)
    if x1 - x0 < 5 or y1 - y0 < 5:
        return None
    area = (x1 - x0) * (y1 - y0)
    stride = max(1, int(math.sqrt(area / (max_samples / 0.7))))
    ys, xs = np.mgrid[y0:y1:stride, x0:x1:stride]
    xs = xs.ravel().astype(np.float64)
    ys = ys.ravel().astype(np.float64)
    X = (xs - cx) / r
    Y = (ys - cy) / r
    rho2 = X * X + Y * Y
    keep = rho2 < rho_max ** 2
    if np.count_nonzero(keep) < 200:
        return None
    xs, ys, X, Y = xs[keep], ys[keep], X[keep], Y[keep]
    vals = sm[ys.astype(int), xs.astype(int)].astype(np.float64)
    Z = np.sqrt(np.clip(1 - X * X - Y * Y, 0, 1))
    return dict(x=xs, y=ys, X=X, Y=Y, Z=Z, v=vals, smooth=sm, stride=stride)


def _ls(theta, a, X, Y, Z):
    sa, ca = math.sin(a), math.cos(a)
    mu0 = sa * (X * math.cos(theta) + Y * math.sin(theta)) + ca * Z
    mu0 = np.maximum(mu0, 0.0)
    return mu0 / (mu0 + np.maximum(Z, 0.05))


def _robust_linear(L, v, sat_level, iters=3):
    """Fit v ~ min(A*L + E, sat) robustly for fixed geometry."""
    dark = L <= 0
    vd = v[dark]
    E = float(np.partition(vd, len(vd) // 2)[len(vd) // 2]) if len(vd) > 20 else float(np.percentile(v, 5))
    lit = (L > 0.15) & (v < sat_level - 3)
    if np.count_nonzero(lit) > 30:
        ratio = (v[lit] - E) / L[lit]
        A = float(np.partition(ratio, len(ratio) // 2)[len(ratio) // 2])
    else:
        litL = L[L > 0.05]
        A = (sat_level - E) / max(0.05, float(np.percentile(litL, 10)) if litL.size else 0.3)
    return max(A, 1.0), E


def fit_terminator(img, circle, noise, illuminated_fraction=None, theta0=None,
                   sat_level=255.0):
    """Fit bright-limb direction and illuminated fraction to the whole disk.

    Returns dict(theta, fraction, k, A, E, agreement, ...) or None.
    """
    S = _disk_samples(img, circle)
    if S is None:
        return None
    X, Y, Z, v = S['X'], S['Y'], S['Z'], S['v']
    vmin, vmax = np.percentile(v, [5, 99])
    if vmax - vmin < max(10.0, 6 * noise):
        return None   # no lit/unlit contrast on the disk
    # orientation guess: brightness-weighted centroid direction
    wgt = np.clip(v - np.percentile(v, 30), 0, None)
    if wgt.sum() <= 0:
        return None
    centroid = math.atan2(float(np.sum(wgt * Y)), float(np.sum(wgt * X)))
    if illuminated_fraction is not None:
        f0 = float(np.clip(illuminated_fraction, 0.02, 0.98))
        fs = np.clip(f0 + np.linspace(-0.12, 0.12, 5), 0.02, 0.98)
    else:
        fs = np.linspace(0.04, 0.96, 18)
    grid_a = np.arccos(np.clip(2 * fs - 1, -1, 1))
    rng = np.random.default_rng(3)

    # One FIXED robust scale for every hypothesis; a per-hypothesis scale lets
    # a "nothing is lit" model look artificially cheap.
    fixed_scale = max(3 * noise, 0.12 * float(vmax - vmin))

    def grid_search(thetas, alphas, nsub):
        sub = rng.choice(len(v), size=min(len(v), nsub), replace=False)
        Xs, Ys, Zs, vs = X[sub], Y[sub], Z[sub], v[sub]
        best = None
        for t in thetas:
            for a in alphas:
                L = _ls(t, a, Xs, Ys, Zs)
                A, E = _robust_linear(L, vs, sat_level)
                pred = np.minimum(A * L + E, sat_level)
                cost = float(np.sum(np.minimum(np.abs(pred - vs), 3 * fixed_scale)))
                if best is None or cost < best[0]:
                    best = (cost, float(t), float(a), A, E)
        return best
    # Full-circle coarse orientation search: a brightness centroid is biased
    # when part of the disk lies outside the ROI.
    coarse_t = np.deg2rad(np.arange(0, 360, 12))
    if theta0 is not None:
        coarse_t = np.append(coarse_t, theta0)
    coarse_t = np.append(coarse_t, centroid)
    best = grid_search(coarse_t, grid_a, 800)
    t1 = best[1]
    fine_t = t1 + np.deg2rad(np.arange(-9, 9.1, 3.0))
    fine_a = np.clip(best[2] + np.linspace(-0.24, 0.24, 7), 0.03, math.pi - 0.03)
    best = grid_search(fine_t, fine_a, 1500)
    _, t, a, A, E = best
    global_t, global_a = float(t), float(a)
    # ---- stage 2: local band fit around the terminator ------------------
    # The disk-wide fit is pulled by maria and by non-Lommel-Seeliger
    # photometry.  Only the light/dark TRANSITION fixes the terminator, so
    # refit (theta, a) in a band around it, with an independent brightness
    # amplitude per chord segment (absorbs albedo) and a common dark level.
    band = _band_fit(X, Y, Z, v, t, a, A, E, noise, sat_level, illuminated_fraction)
    if band is not None:
        t, a, E, A_band = band
        A = max(A_band, 1.0) if A_band is not None else A
    fraction = (1 + math.cos(a)) / 2
    # agreement of thresholded image with the model on all samples
    L = _ls(t, a, X, Y, Z)
    pred_lit = L > 0
    thr = E + max(5 * noise, 0.25 * min(A * 0.3, sat_level - E))
    obs_lit = v > thr
    tpr = float(np.mean(obs_lit[pred_lit])) if pred_lit.any() else 0.0
    # Lommel-Seeliger near terminator is dim; only judge lit pixels that the
    # model predicts to be clearly above threshold.
    strong = pred_lit & (np.minimum(A * L + E, sat_level) > thr + 3 * noise)
    tpr_strong = float(np.mean(obs_lit[strong])) if strong.any() else 0.0
    tnr = float(np.mean(~obs_lit[~pred_lit])) if (~pred_lit).any() else 1.0
    # "Any visible light" level for the last-light scan: just above the dark
    # side, independent of how bright the day side is.
    light_thr = E + max(5 * noise, 0.035 * min(A, sat_level - E), 4.0)
    return dict(theta=float(t), phase_angle=float(a), fraction=float(fraction),
                k=float(1 - 2 * fraction), A=float(A), E=float(E),
                agreement=0.5 * (tpr_strong + tnr), tpr=tpr, tpr_strong=tpr_strong, tnr=tnr,
                lit_threshold=float(thr), light_threshold=float(light_thr),
                global_fraction=float((1 + math.cos(global_a)) / 2),
                global_theta=float(global_t), band_fit=band is not None, samples=S)


def _band_fit(X, Y, Z, v, t, a, A, E, noise, sat_level, prior_f, nseg=12):
    if least_squares is None:
        return None
    for _pass in range(3):
        sa, ca = math.sin(a), math.cos(a)
        mu0 = sa * (X * math.cos(t) + Y * math.sin(t)) + ca * Z
        sel = np.abs(mu0) < 0.30
        if np.count_nonzero(sel) < 300:
            return None
        Xb, Yb, Zb, vb = X[sel], Y[sel], Z[sel], v[sel]
        if len(vb) > 3500:
            pick = np.random.default_rng(5).choice(len(vb), 3500, replace=False)
            Xb, Yb, Zb, vb = Xb[pick], Yb[pick], Zb[pick], vb[pick]
        # chord coordinate (perpendicular to the bright direction)
        vv = -Xb * math.sin(t) + Yb * math.cos(t)
        seg = np.clip(((vv + 1) / 2 * nseg).astype(int), 0, nseg - 1)
        counts = np.bincount(seg, minlength=nseg)
        present = counts >= 15
        if np.count_nonzero(present) < 3:
            return None
        # initial per-segment amplitudes from unclipped lit samples
        L0 = _ls(t, a, Xb, Yb, Zb)
        la0 = np.full(nseg, math.log(max(A, 2.0)))
        for j in range(nseg):
            m = (seg == j) & (L0 > 0.08) & (vb < sat_level - 3)
            if np.count_nonzero(m) > 8:
                la0[j] = math.log(max(2.0, float(np.median((vb[m] - E) / L0[m]))))
        scale = max(2.5 * noise, 2.0)
        prior_w = 0.0 if prior_f is None else 0.15 * math.sqrt(len(vb))

        npar = 3 + nseg
        rows = np.arange(len(vb))

        def model(p):
            tt, aa, ee = p[:3]
            la = p[3:]
            st, ct = math.sin(tt), math.cos(tt)
            sa, ca = math.sin(aa), math.cos(aa)
            proj = Xb * ct + Yb * st
            mu0 = sa * proj + ca * Zb
            m = np.maximum(mu0, 0.0)
            zz = np.maximum(Zb, 0.05)
            L = m / (m + zz)
            amp = np.exp(la[seg])
            raw = amp * L + ee
            return raw, L, amp, m, zz, st, ct, sa, ca, proj

        def resid(p):
            raw = model(p)[0]
            r = (np.minimum(raw, sat_level) - vb) / scale
            if prior_w:
                f = (1 + math.cos(p[1])) / 2
                r = np.append(r, prior_w * (f - prior_f) / 0.08)
            return r

        def jac(p):
            raw, L, amp, m, zz, st, ct, sa, ca, proj = model(p)
            free = raw < sat_level
            dL_dm = np.where(m > 0, zz / (m + zz) ** 2, 0.0)
            dmu_dt = sa * (-Xb * st + Yb * ct)
            dmu_da = ca * proj - sa * Zb
            J = np.zeros((len(vb) + (1 if prior_w else 0), npar))
            g = free * amp * dL_dm / scale
            J[rows, 0] = g * dmu_dt
            J[rows, 1] = g * dmu_da
            J[rows, 2] = free / scale
            J[rows, 3 + seg] = free * amp * L / scale
            if prior_w:
                J[-1, 1] = prior_w * (-math.sin(p[1]) / 2) / 0.08
            return J
        p0 = np.concatenate(([t, a, E], la0))
        lo = np.concatenate(([t - 0.6, 0.03, E - 40], np.full(nseg, 0.0)))
        hi = np.concatenate(([t + 0.6, math.pi - 0.03, E + 40], np.full(nseg, 13.0)))
        p0 = np.clip(p0, lo + 1e-6, hi - 1e-6)
        try:
            sol = least_squares(resid, p0, jac=jac, loss='soft_l1', f_scale=1.0, bounds=(lo, hi),
                                x_scale=np.concatenate(([0.02, 0.02, max(1.0, noise)], np.full(nseg, 0.2))),
                                max_nfev=40)
        except Exception:
            return None
        t, a, E = map(float, sol.x[:3])
        amps = np.exp(sol.x[3:][present])
    return t, a, E, float(np.median(amps))


def _terminator_frame(circle, theta):
    cx, cy, r = circle
    n = np.array([math.cos(theta), math.sin(theta)])
    t = np.array([-n[1], n[0]])
    return np.array([cx, cy]), r, n, t


def model_curve(circle, theta, k_of_v, count=181):
    """Polyline u = s(v) * sqrt(1 - v^2) from cusp to cusp (image coords)."""
    c, r, n, t = _terminator_frame(circle, theta)
    phi = np.linspace(-np.pi / 2, np.pi / 2, count)
    v = np.sin(phi)
    s = k_of_v(v) if callable(k_of_v) else np.full_like(v, float(k_of_v))
    u = s * np.cos(phi)
    pts = c[None, :] + r * (u[:, None] * n[None, :] + v[:, None] * t[None, :])
    return pts


def last_light_profile(img, circle, term, noise, nbins=28, vmax=0.93):
    """Darkward-most extent of the *connected* sunlit region, per chord bin.

    Returns array s_last(v_bin) in normalized terminator coordinates (NaN where
    unknown) and the bin centres.
    """
    S = term['samples']
    sm = S['smooth']
    h, w = sm.shape
    cx, cy, r = circle
    thr = term['light_threshold']
    bright = (sm > thr).astype(np.uint8)
    disk = np.zeros_like(bright)
    cv2.circle(disk, (int(round(cx)), int(round(cy))), max(1, int(round(0.985 * r))), 1, -1)
    bright &= disk
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bright, 8)
    edges = np.linspace(-vmax, vmax, nbins + 1)
    centres = 0.5 * (edges[1:] + edges[:-1])
    out = np.full(nbins, np.nan)
    if count <= 1:
        return out, centres
    # main body = component overlapping the model's lit side the most
    X, Y = S['X'], S['Y']
    L = _ls(term['theta'], term['phase_angle'], X, Y, S['Z'])
    lab = labels[S['y'].astype(int), S['x'].astype(int)]
    overlap = np.bincount(lab[L > 0], minlength=count)
    overlap[0] = 0
    main = int(np.argmax(overlap))
    if overlap[main] == 0:
        return out, centres
    x0 = stats[main, cv2.CC_STAT_LEFT]
    y0 = stats[main, cv2.CC_STAT_TOP]
    bw = stats[main, cv2.CC_STAT_WIDTH]
    bh = stats[main, cv2.CC_STAT_HEIGHT]
    ys, xs = np.nonzero(labels[y0:y0 + bh, x0:x0 + bw] == main)
    xs = xs + x0
    ys = ys + y0
    c, rr, n, t = _terminator_frame(circle, term['theta'])
    u = ((xs - c[0]) * n[0] + (ys - c[1]) * n[1]) / rr
    v = ((xs - c[0]) * t[0] + (ys - c[1]) * t[1]) / rr
    sel = np.abs(v) < vmax
    u, v = u[sel], v[sel]
    s = u / np.sqrt(np.clip(1 - v * v, 1e-4, 1))
    b = np.clip(np.digitize(v, edges) - 1, 0, nbins - 1)
    order = np.lexsort((s, b))
    b_sorted = b[order]
    s_sorted = s[order]
    starts = np.searchsorted(b_sorted, np.arange(nbins), 'left')
    ends = np.searchsorted(b_sorted, np.arange(nbins), 'right')
    for j in range(nbins):
        m = ends[j] - starts[j]
        if m >= 6:
            # ignore the very last 1% (noise / a single hot pixel)
            out[j] = s_sorted[starts[j] + min(m - 1, int(0.01 * m))]
    return out, centres


HORN_FLOOR_SHARE = 0.4   # share of the margin kept as a constant shift up to the cusps
ROTATION_GUARD = 0.02    # extra darkward shift * |v| (~1.2 deg of orientation error)


def shifted_curve(circle, theta, s_of_v, margin, count=241):
    """u(v) = s(v) sqrt(1-v^2) - margin * [(1-h) sqrt(1-v^2) + h], clipped to the disk.

    With h = HORN_FLOOR_SHARE the clearance is exactly ``margin`` R on the
    central chord and never smaller than h*margin R anywhere, including at the
    cusps (a pure sqrt taper would give zero clearance there, where a small
    orientation error matters most).  An orientation error moves the curve in
    proportion to |v|, so ROTATION_GUARD*|v| is added as well.  End points
    are the exact intersections with the limb circle.
    """
    c, r, n, t = _terminator_frame(circle, theta)
    h = HORN_FLOOR_SHARE
    phi = np.linspace(-np.pi / 2, np.pi / 2, count)
    v = np.sin(phi)
    cosp = np.cos(phi)
    s = s_of_v(v)
    g = ROTATION_GUARD if margin > 0 else 0.0
    u = s * cosp - margin * ((1 - h) * cosp + h) - g * np.abs(v)
    rho2 = u * u + v * v
    inside = rho2 <= 1.0
    if np.count_nonzero(inside) < 8:
        return None
    idx = np.flatnonzero(inside)
    i0, i1 = idx[0], idx[-1]
    if np.any(~inside[i0:i1 + 1]):
        return None   # curve leaves and re-enters the disk: malformed
    pts_uv = [np.array([u[i], v[i]]) for i in range(i0, i1 + 1)]

    def crossing(ia, ib):
        # bisection on phi between an outside and an inside sample
        pa, pb = phi[ia], phi[ib]
        for _ in range(40):
            pm = 0.5 * (pa + pb)
            vm = math.sin(pm)
            cm = math.cos(pm)
            um = float(s_of_v(np.array([vm]))[0]) * cm - margin * ((1 - h) * cm + h) - g * abs(vm)
            if um * um + vm * vm > 1.0:
                pa = pm
            else:
                pb = pm
        vm = math.sin(pb)
        cm = math.cos(pb)
        um = float(s_of_v(np.array([vm]))[0]) * cm - margin * ((1 - h) * cm + h) - g * abs(vm)
        q = np.array([um, vm])
        return q / max(1e-12, float(np.hypot(*q)))
    if i0 > 0:
        pts_uv.insert(0, crossing(i0 - 1, i0))
    if i1 < count - 1:
        pts_uv.append(crossing(i1 + 1, i1))
    uv = np.asarray(pts_uv)
    return c[None, :] + r * (uv[:, :1] * n[None, :] + uv[:, 1:2] * t[None, :])


def search_boundary(circle, term, margin_frac, last_light=None, centres=None,
                    max_extra=0.12):
    """Darkward-shifted terminator: min(model, observed last light) - margin."""
    k = term['k']
    margin = max(0.0, float(margin_frac))
    if last_light is None or centres is None or not np.isfinite(last_light).any():
        def s_of_v(v):
            return np.full_like(v, k)
        return shifted_curve(circle, term['theta'], s_of_v, margin), 0.0
    ll = np.where(np.isfinite(last_light), last_light, k)
    local = np.minimum(k, ll) - k            # <= 0, darkward correction
    local = np.maximum(local, -max_extra)
    # Spread each local correction to neighbouring bins (minimum filter),
    # then smooth.  Only darkward corrections are possible.
    pad = np.pad(local, 2, mode='edge')
    spread = np.min(np.stack([pad[i:i + len(local)] for i in range(5)]), axis=0)
    kern = np.array([1, 2, 3, 2, 1], float)
    kern /= kern.sum()
    smooth = np.convolve(np.pad(spread, 2, mode='edge'), kern, mode='valid')
    corr = np.minimum(smooth, 0.0)

    def s_of_v(v):
        return k + np.interp(v, centres, corr, left=corr[0], right=corr[-1])
    shift = float(-np.min(corr)) if len(corr) else 0.0
    return shifted_curve(circle, term['theta'], s_of_v, margin), shift


def _disk_visible_fraction(circle, shape, n=64):
    """Fraction of the lunar disk AREA inside the frame (grid estimate)."""
    cx, cy, r = circle
    h, w = shape
    g = (np.arange(n) + 0.5) / n * 2 - 1
    xx, yy = np.meshgrid(g, g)
    inside = xx * xx + yy * yy < 1
    px, py = cx + r * xx[inside], cy + r * yy[inside]
    return float(np.mean((px >= 0) & (px < w) & (py >= 0) & (py < h)))


def _lit_limb_visible_fraction(circle, theta, shape, count=90):
    """Fraction of the sunlit limb semicircle (theta +/- 90 deg) inside the frame."""
    cx, cy, r = circle
    h, w = shape
    a = theta + np.linspace(-np.pi / 2, np.pi / 2, count)
    x = cx + r * np.cos(a)
    y = cy + r * np.sin(a)
    return float(np.mean((x >= 2) & (x <= w - 3) & (y >= 2) & (y <= h - 3)))


# ---------------------------------------------------------------------------
# 3. public entry point
# ---------------------------------------------------------------------------
def detect_lunar_geometry(frame, illuminated_fraction=None, margin_frac=0.03,
                          prior_circle=None, expected_radius=None, max_dim=640,
                          phase_tolerance=0.07, fit_terminator_model=True,
                          check_containment=True):
    """Full robust geometry for one 8-bit frame (coordinates = frame pixels).

    Returned keys (all coordinates in the input frame):
      circle, circle_ok, circle_confidence, limb diagnostics,
      terminator (search boundary polyline, or []), physical_terminator,
      bright_direction_deg, fitted_fraction, boundary_ok, status, method.
    """
    img_full = _to_uint8(frame)
    if min(img_full.shape) < 64:
        return None
    img, sc = _downsample(img_full, max_dim)
    sky, noise = _noise_and_sky(img)
    quick = img[::4, ::4]
    if np.percentile(quick, 99.5) - sky < max(12.0, 6 * noise):
        return dict(circle=None, status='no_bright_object', circle_ok=False, boundary_ok=False)
    prior_s = None
    if prior_circle is not None:
        px, py = _to_small(prior_circle[0], prior_circle[1], sc)
        prior_s = (px, py, prior_circle[2] * 0.5 * (sc[0] + sc[1]))
    exp_s = None if expected_radius is None else expected_radius * 0.5 * (sc[0] + sc[1])
    limb = fit_limb_circle(img, noise, prior=prior_s, expected_radius=exp_s,
                           check_containment=check_containment)
    if limb is None:
        return dict(circle=None, status='limb_not_found', circle_ok=False, boundary_ok=False)
    cs = limb['circle']
    fx, fy = _to_full(cs[0], cs[1], sc)
    scale_mean = 0.5 * (sc[0] + sc[1])
    circle_full = (float(fx), float(fy), float(cs[2] / scale_mean))
    out = dict(circle=circle_full, circle_ok=limb['ok'],
               circle_confidence=limb['confidence'],
               limb_coverage_deg=limb['coverage_deg'], limb_rms_px=limb['rms_px'] / scale_mean,
               limb_inliers=limb['inliers'], limb_contrast=limb['limb_contrast'],
               saturated_limb_fraction=limb['saturated_limb_fraction'],
               bloom_offset_px=(None if limb['bloom_offset_px'] is None
                                else limb['bloom_offset_px'] / scale_mean),
               radius_saturation_biased=limb['radius_saturation_biased'],
               terminator=[], physical_terminator=[], boundary_ok=False,
               method='robust_limb_v328', noise_adu=noise, sky_adu=sky,
               analysis_scale=scale_mean)
    if not limb['ok']:
        out['status'] = 'limb_low_confidence'
        return out
    if not fit_terminator_model:
        out['status'] = 'circle_only'
        return out
    term = fit_terminator(img, cs, noise, illuminated_fraction)
    if term is None:
        out['status'] = 'terminator_no_contrast'
        return out
    ll, centres = last_light_profile(img, cs, term, noise)
    # v3.28 (partial Moon): with part of the disk outside the frame the
    # photometric phase is less constrained; a slightly too-thin fit moves the
    # whole boundary sunward by 2*df R.  Build the search boundary from the
    # FULLER of fitted and prior phase, which can only move it darkward.
    boundary_term = term
    disk_visible = _disk_visible_fraction(circle_full, img_full.shape)
    if (illuminated_fraction is not None and disk_visible < 0.995 and
            float(illuminated_fraction) > term['fraction'] and
            float(illuminated_fraction) - term['fraction'] <= phase_tolerance):
        boundary_term = dict(term, k=float(1.0 - 2.0 * float(illuminated_fraction)))
        out['boundary_phase'] = float(illuminated_fraction)
    boundary_s, extra = search_boundary(cs, boundary_term, margin_frac, ll, centres)
    physical_s = model_curve(cs, term['theta'], term['k'])
    if boundary_s is None:
        out.update(status='terminator_boundary_malformed',
                   fitted_fraction=float(term['fraction']),
                   bright_direction_deg=float(math.degrees(term['theta']) % 360.0))
        return out

    def full(pts):
        x, y = _to_full(pts[:, 0], pts[:, 1], sc)
        return np.column_stack((x, y))
    boundary = full(boundary_s)
    physical = full(physical_s)
    # snap endpoints exactly onto the full-resolution circle
    cxf, cyf, rf = circle_full
    for idx in (0, -1):
        a = math.atan2(boundary[idx, 1] - cyf, boundary[idx, 0] - cxf)
        boundary[idx] = (cxf + rf * math.cos(a), cyf + rf * math.sin(a))
    fraction = term['fraction']
    phase_ok = (illuminated_fraction is None or
                abs(fraction - float(illuminated_fraction)) <= phase_tolerance)
    contrast_ok = min(term['A'], 255 - term['E']) > max(15.0, 8 * noise)
    agreement_ok = term['agreement'] >= 0.86
    extreme = not (0.03 <= fraction <= 0.97)
    # Orientation/phase are only constrained by what is inside the ROI: a
    # terminator that runs mostly outside the frame cannot be certified.
    hh, ww = img_full.shape
    inside = ((physical[:, 0] >= 2) & (physical[:, 0] <= ww - 3) &
              (physical[:, 1] >= 2) & (physical[:, 1] <= hh - 3))
    visible_frac = float(np.mean(inside))
    lit_limb_visible = _lit_limb_visible_fraction(circle_full, term['theta'], img_full.shape)
    coverage_ok = visible_frac >= 0.8 and lit_limb_visible >= 0.5
    # v3.28 (partial Moon): when ~10 % of the disk is outside the field, the
    # frame edge often crosses the horns or the sunlit limb.  The boundary
    # only has to be right where it is visible (the search mask is clipped to
    # the frame), and the photometric agreement is measured there.  With an
    # independent phase prior that the fit matches, and a strong agreement,
    # half of the terminator and a third of the sunlit limb in view suffice.
    if (not coverage_ok and illuminated_fraction is not None and disk_visible >= 0.8 and
            abs(fraction - float(illuminated_fraction)) <= phase_tolerance and
            term['agreement'] >= 0.9 and limb['coverage_deg'] >= 80):
        coverage_ok = visible_frac >= 0.5 and lit_limb_visible >= 0.3
    from moon_detection import validate_search_boundary
    geometric_ok = validate_search_boundary(circle_full, boundary.tolist())
    reasons = []
    if not phase_ok:
        reasons.append(f'fitted illumination {fraction:.2f} disagrees with phase prior {float(illuminated_fraction):.2f}')
    if not contrast_ok:
        reasons.append('weak lit/unlit contrast')
    if not agreement_ok:
        reasons.append(f'image/model agreement {term["agreement"]:.2f} < 0.86')
    if extreme:
        reasons.append('phase too close to new/full Moon')
    if not geometric_ok:
        reasons.append('boundary failed geometric validation')
    if not coverage_ok:
        reasons.append(f'only {100*visible_frac:.0f}% of terminator / {100*lit_limb_visible:.0f}% of sunlit limb inside ROI')
    ok = phase_ok and contrast_ok and agreement_ok and not extreme and geometric_ok and coverage_ok
    # On a heavily cropped gibbous Moon a polarity-consistent terminator arc
    # can masquerade as the limb. If the photometric model then disagrees
    # with the image/phase AND little sunlit limb is in view, the circle
    # itself is not trustworthy either.
    if ((not phase_ok or not agreement_ok) and
            (lit_limb_visible < 0.5 or limb['coverage_deg'] < 120)):
        out['circle_ok'] = False
        reasons.append('limb ambiguous: sunlit limb largely outside ROI')
    out.update(terminator=boundary.tolist() if geometric_ok else [],
               physical_terminator=physical.tolist(),
               bright_direction_deg=float(math.degrees(term['theta']) % 360.0),
               fitted_fraction=float(fraction), k=float(term['k']),
               photometric_agreement=float(term['agreement']),
               lit_level_adu=float(term['A']), dark_level_adu=float(term['E']),
               terminator_visible_fraction=visible_frac,
               lit_limb_visible_fraction=lit_limb_visible,
               disk_visible_fraction=disk_visible,
               effective_margin_frac=float(margin_frac),
               adaptive_darkward_shift_frac=float(extra),
               boundary_ok=bool(ok),
               boundary_reasons=reasons,
               status='ok' if ok else 'boundary_needs_review: ' + '; '.join(reasons))
    return out
