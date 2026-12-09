# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Moon limb and terminator/search-boundary detection for grayscale ZWO ASI preview frames.

The output coordinates are in the original (unscaled) camera ROI.
This is an image-based heuristic, not a lunar ephemeris solution.
"""
from __future__ import annotations

import cv2
import numpy as np


def _circle_fit(points: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Fit a circle to contour points using linear least squares and outlier rejection."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 12:
        return None
    original = pts.copy()
    for _ in range(3):
        origin = pts.mean(axis=0)
        centered = pts - origin
        matrix = np.column_stack((2.0 * centered, np.ones(len(pts))))
        try:
            coeff, _, rank, _ = np.linalg.lstsq(matrix,
                  np.sum(centered * centered, axis=1), rcond=None)
        except np.linalg.LinAlgError:
            return None
        if rank < 3:
            return None
        center = origin + coeff[:2]
        r2 = coeff[2] + float(np.dot(coeff[:2], coeff[:2]))
        if r2 <= 0:
            return None
        radius = float(np.sqrt(r2))
        residuals = np.abs(np.linalg.norm(original - center, axis=1) - radius)
        cutoff = max(2.5, float(np.quantile(residuals, 0.75)) * 1.7)
        selected = original[residuals <= cutoff]
        if len(selected) < 12:
            break
        pts = selected
    return center, radius




def _saturated_bright_dark_angles(img: np.ndarray, cx: float, cy: float):
    """Return (bright_angle, dark_angle) from the centroid of saturated pixels.

    When the sunlit crescent is strongly overexposed, the bright side can bleed
    out and become unreliable for geometry.  Its rough direction is still easy
    to infer from the centroid of clipped pixels, and the opposite hemisphere
    then identifies the physically useful dark limb.
    """
    ys, xs = np.where(img >= 245)
    if len(xs) < max(20, int(0.0015 * img.size)):
        return None
    bright_angle = float(np.arctan2(float(ys.mean()) - cy, float(xs.mean()) - cx))
    dark_angle = bright_angle + np.pi
    return bright_angle, dark_angle


def _fixed_radius_dark_center_fit(img: np.ndarray, approximate,
                                  search_radius_px: float | None = None):
    """Estimate only the Moon center from the faint dark outer limb.

    The radius is taken from ``approximate`` and held fixed. This is the most
    robust strategy when the illuminated crescent is badly saturated: the dark
    outer limb still constrains the *center* well, while the bright side and
    its halo can shift the fit.
    """
    cx, cy, radius = map(float, approximate)
    h, w = img.shape
    if radius < 35:
        return None
    angles = _saturated_bright_dark_angles(img, cx, cy)
    if angles is None:
        return None
    _, dark_angle = angles
    # Restrict to the opposite hemisphere where the dark limb is visible.
    theta = dark_angle + np.linspace(-1.10, 1.10, 121, dtype=np.float32)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    smooth = cv2.GaussianBlur(img, (5, 5), 1.2).astype(np.float32)
    gap = max(4.0, min(10.0, 0.022 * radius))
    search = search_radius_px if search_radius_px is not None else max(10.0, 0.16 * radius)

    # Evaluate all trial centers in NumPy batches. The previous implementation
    # called cv2.remap twice for EACH center (~hundreds of calls per detection),
    # periodically monopolizing CPU time used by the acquisition/flash workers.
    # Nearest-pixel sampling of an already Gaussian-smoothed image is sufficient
    # for coarse scoring; the final 1-pixel refinement uses the same samples.
    inner_x = (radius - gap) * cos_t
    inner_y = (radius - gap) * sin_t
    outer_x = (radius + gap) * cos_t
    outer_y = (radius + gap) * sin_t
    min_good = 22

    def evaluate_centers(centers):
        centers = np.asarray(centers, dtype=np.float32).reshape(-1, 2)
        if not len(centers):
            return None
        best = None
        for chunk in np.array_split(centers, max(1, int(np.ceil(len(centers) / 256)))):
            xc, yc = chunk[:, 0:1], chunk[:, 1:2]
            xi = np.rint(xc + inner_x).astype(np.int32)
            yi = np.rint(yc + inner_y).astype(np.int32)
            xo = np.rint(xc + outer_x).astype(np.int32)
            yo = np.rint(yc + outer_y).astype(np.int32)
            valid = ((xi > 2) & (xi < w - 3) & (yi > 2) & (yi < h - 3) &
                     (xo > 2) & (xo < w - 3) & (yo > 2) & (yo < h - 3))
            nvalid = valid.sum(axis=1)
            # Clip only for addressing; never award confidence to invalid pixels.
            contrast = (smooth[np.clip(yi, 0, h-1), np.clip(xi, 0, w-1)] -
                        smooth[np.clip(yo, 0, h-1), np.clip(xo, 0, w-1)])
            good = valid & (contrast > 4.0)
            ngood = good.sum(axis=1)
            required = np.maximum(min_good, np.ceil(.42 * nvalid).astype(np.int32))
            eligible = (nvalid >= 28) & (ngood >= required)
            if not eligible.any():
                continue
            clipped = np.clip(contrast, 0, 80)
            scores = (clipped * good).sum(axis=1) / np.maximum(1, ngood) + .15 * ngood
            scores[~eligible] = -np.inf
            # Preserve the previous algorithm's score-first selection.
            idx = int(np.argmax(scores))
            if not np.isfinite(scores[idx]):
                continue
            median = float(np.median(contrast[idx, valid[idx]]))
            candidate = (float(scores[idx]), median, int(ngood[idx]),
                         float(chunk[idx, 0]), float(chunk[idx, 1]))
            if best is None or candidate[0] > best[0]:
                best = candidate
        return best

    search_int = int(round(search))
    delta = np.arange(-search_int, search_int + 1, 3, dtype=np.float32)
    dx, dy = np.meshgrid(delta, delta)
    coarse_centers = np.column_stack((cx + dx.ravel(), cy + dy.ravel()))
    best = evaluate_centers(coarse_centers)
    if best is None:
        return None
    _, _, _, bx, by = best
    fine_dx, fine_dy = np.meshgrid(np.arange(-2., 2.1, 1.), np.arange(-2., 2.1, 1.))
    fine_centers = np.column_stack((bx + fine_dx.ravel(), by + fine_dy.ravel()))
    fine = evaluate_centers(fine_centers)
    if fine is not None and fine[0] > best[0]:
        best = fine
    if best[1] < 8.5 or best[2] < 26:
        return None
    return best[3], best[4], float(radius)


def _circle_intersections(c0: np.ndarray, r0: float,
                          c1: np.ndarray, r1: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Analytic intersections between lunar disk and fitted terminator circle."""
    dv = c1 - c0
    d = float(np.linalg.norm(dv))
    if d < 1e-8 or d > r0 + r1 or d < abs(r0 - r1):
        return None
    a = (r0*r0 - r1*r1 + d*d) / (2*d)
    h2 = max(0., r0*r0 - a*a)
    base = c0 + (a/d) * dv
    perp = np.array([-dv[1], dv[0]]) / d
    delta = np.sqrt(h2) * perp
    return base + delta, base - delta


def _extract_longest_segment(mask: np.ndarray, cx: float, cy: float,
                             r: float) -> np.ndarray | None:
    """Find the longest part of the bright island perimeter inside the disk."""
    borders, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not borders:
        return None
    border = max(borders, key=cv2.contourArea)[:, 0, :].astype(np.float64)
    if len(border) < 24:
        return None
    distances = np.hypot(border[:, 0] - cx, border[:, 1] - cy)
    inside = distances < 0.93 * r
    outside_indices = np.flatnonzero(~inside)
    if not len(outside_indices):
        return None   # Cannot distinguish true terminator from an internal bright patch.
    border = np.roll(border, -int(outside_indices[0])-1, axis=0)
    inside = np.roll(inside, -int(outside_indices[0])-1)
    changes = np.diff(np.r_[False, inside, False].astype(int))
    starts, ends = np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)
    if not len(starts):
        return None
    best = int(np.argmax(ends-starts))
    points = border[starts[best]:ends[best]]
    if len(points) < 24 or cv2.arcLength(points.astype(np.float32).reshape(-1, 1, 2), False) < 0.35 * r:
        return None
    # Subsample rather than fitting every pixel; makes the circle fit inexpensive.
    return points[::max(1, len(points)//200)]


def _sample_image(img: np.ndarray, points: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    xy = np.rint(points).astype(int)
    in_frame = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    values = np.full(len(points), np.nan, dtype=np.float64)
    values[in_frame] = img[xy[in_frame, 1], xy[in_frame, 0]]
    return values


def _fit_search_arc(mask: np.ndarray, brightness: np.ndarray,
                    cx: float, cy: float, r: float,
                    scale: float, margin_fraction: float) -> tuple[list[tuple[int, int]], float]:
    """Construct an exact circular arc extending to the lunar limb at both ends.

    Fit a circle to the inner bright/dark boundary, choose the dark-side radial
    direction by measured brightness, then intersect the offset circle with the
    outer lunar disk. Offset is increased until confident sunlit pixels do not
    intrude into the selected dark region. Only that circular arc is returned.
    """
    pts = _extract_longest_segment(mask, cx, cy, r)
    if pts is None:
        return [], 0.0
    fit = _circle_fit(pts)
    if fit is None:
        return [], 0.0
    center, arc_r = fit
    if not (0.12*r < arc_r < 15*r):
        return [], 0.0
    residual = np.abs(np.linalg.norm(pts - center, axis=1)-arc_r)
    if np.median(residual) > max(3, 0.035*r):
        return [], 0.0

    directions = pts - center
    norms = np.linalg.norm(directions, axis=1)
    good = norms > 1e-6
    directions = directions[good] / norms[good, None]
    pts_good = pts[good]
    if len(pts_good) < 12:
        return [], 0.0
    sample_step = max(3.0, r*0.025)
    outer_brightness = _sample_image(brightness, pts_good + directions * sample_step)
    inner_brightness = _sample_image(brightness, pts_good - directions * sample_step)
    delta = outer_brightness - inner_brightness
    valid = delta[np.isfinite(delta)]
    if len(valid) < len(pts_good) * 0.5 or abs(float(np.median(valid))) < 3:
        return [], 0.0
    # Bigger radius moves toward the outside of the fitted circle.
    dark_sign = 1. if np.median(valid) < 0 else -1.
    # Least-squares fits are not inherently conservative. At the ends of a
    # crescent, the fitted arc may cross sunlit terrain even when the center is
    # well fitted. Test each circular candidate against the actual *bright*
    # lunar pixels, adding a small guard zone around them. A bad detection
    # should fail closed (no search region), never silently allow sunlight.
    disk_center = np.array([cx, cy], dtype=np.float64)
    yy, xx = np.ogrid[:brightness.shape[0], :brightness.shape[1]]
    inside_disk = (xx-cx)**2 + (yy-cy)**2 <= (0.997*r)**2
    # Use the connected illuminated island to exclude distant stars.
    # threshold of its bright core is relative to the dynamic range.
    core_threshold = max(65., min(115., float(np.percentile(brightness[mask > 0], 65)) * 0.55))
    # The mask used to fit the terminator was trimmed at 95% disk radius.
    # For *safety checking* recover the entire connected illuminated region,
    # including the sunlit horns very close to the lunar limb.
    full_bright = np.uint8(brightness >= max(35., core_threshold * 0.75))
    count, component_labels = cv2.connectedComponents(full_bright, connectivity=8)
    if count <= 1:
        return [], 0.0
    overlap = np.bincount(component_labels[mask > 0].ravel(), minlength=count)
    overlap[0] = 0
    lunar_component = int(np.argmax(overlap))
    bright_core = np.uint8((brightness >= core_threshold) &
                           (component_labels == lunar_component))
    guard_pixels = max(5, 2 * int(round(0.012*r)) + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                        (guard_pixels, guard_pixels))
    exclusion = cv2.dilate(bright_core, kernel).astype(bool) & inside_disk
    if not np.any(exclusion):
        return [], 0.0
    protected_radii = np.hypot(xx - center[0], yy - center[1])[exclusion]

    # The slider is a minimum radius margin. Check the candidate against the
    # illuminated pixels and increase in 0.5%-of-disk-radius increments.
    start_margin = max(0.0, float(margin_fraction))
    used_margin = None
    intersections = None
    new_radius = None
    for fraction in np.arange(start_margin, max(0.301, start_margin + 0.001), 0.005):
        trial_radius = arc_r + dark_sign * fraction*r
        if trial_radius <= 1:
            break
        crossing = _circle_intersections(center, trial_radius, disk_center, r)
        if crossing is None:
            continue
        # If dark is outside the circle, all bright lunar pixels must be
        # within it. If dark is inside, all bright pixels must be outside.
        intrusion = (protected_radii > trial_radius) if dark_sign > 0 else (protected_radii < trial_radius)
        if not np.any(intrusion):
            used_margin = float(fraction)
            new_radius = trial_radius
            intersections = crossing
            break
    if intersections is None or used_margin is None:
        return [], 0.0
    p0, p1 = intersections
    angle0 = float(np.arctan2(p0[1]-center[1], p0[0]-center[0]))
    angle1 = float(np.arctan2(p1[1]-center[1], p1[0]-center[0]))
    ccw_sweep = (angle1 - angle0) % (2*np.pi)
    # Score which arc is closest to actual measured contour points, using
    # their polar angles. The other arc lies on the opposite side of the circle.
    point_angles = np.mod(np.arctan2(pts[:, 1]-center[1], pts[:, 0]-center[0]), 2*np.pi)
    relative = (point_angles - angle0) % (2*np.pi)
    ccw_hits = np.count_nonzero(relative <= ccw_sweep)
    if ccw_hits >= len(relative)/2:
        start, sweep = angle0, ccw_sweep
    else:
        start, sweep = angle1, (angle0-angle1) % (2*np.pi)
    if sweep <= 0.02 or sweep >= 2*np.pi-0.02:
        return [], 0.0
    n = max(60, int(new_radius * sweep / 2.0))
    angles = start + np.linspace(0, sweep, n)
    curve = center + new_radius * np.column_stack((np.cos(angles), np.sin(angles)))
    # Make the two polyline endpoints meet the disk exactly in float precision.
    if start == angle0:
        curve[0], curve[-1] = p0, p1
    else:
        curve[0], curve[-1] = p1, p0
    return [(round(float(x / scale)), round(float(y / scale))) for x, y in curve], used_margin



def _fit_exposure_tolerant_arc(brightness: np.ndarray, cx: float, cy: float,
                               r: float, scale: float, min_margin: float,
                               saturation_fraction: float):
    """Fit a circular terminator to a confident brightness contour.

    Unlike the old global 'exclude every bright pixel' rule, this uses a
    bounded margin from the measured high-contrast isophote. Scattered-light
    halos can cover half the disk and must not push the curve arbitrarily far
    into Earthshine. The output is display geometry, NOT a certified safe mask.
    """
    h, w = brightness.shape
    disk_c = np.array([cx, cy], dtype=np.float64)
    yy, xx = np.ogrid[:h, :w]
    interior = (xx-cx)**2 + (yy-cy)**2 < (0.95*r)**2
    # Very saturated images have a shallower, washed-out gradient. Fit the
    # high-confidence bright plateau's edge rather than the diffuse halo.
    thresholds = ((245, 252, 235, 225, 200, 175) if saturation_fraction > 0.245
                  else (200, 225, 245, 175, 150, 125))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for threshold in thresholds:
        mask = np.uint8((brightness >= threshold) & interior) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        if count < 2:
            continue
        main = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        island = np.uint8(labels == main) * 255
        pts = _extract_longest_segment(island, cx, cy, r)
        if pts is None:
            continue
        fit = _circle_fit(pts)
        if fit is None:
            continue
        arc_c, arc_r = fit
        residuals = np.abs(np.linalg.norm(pts - arc_c, axis=1) - arc_r)
        if not (0.1*r < arc_r < 16*r) or np.median(residuals) > max(3.0, .022*r):
            continue
        # Which side of this isophote is dark? Measure across its normal.
        vectors = pts - arc_c
        norms = np.linalg.norm(vectors, axis=1)
        valid = norms > 1e-6
        if valid.sum() < 15:
            continue
        normals = vectors[valid] / norms[valid, None]
        contour_pts = pts[valid]
        delta = max(4., r*.025)
        outward = _sample_image(brightness, contour_pts + delta*normals)
        inward = _sample_image(brightness, contour_pts - delta*normals)
        brightness_difference = outward - inward
        brightness_difference = brightness_difference[np.isfinite(brightness_difference)]
        if len(brightness_difference) < 15 or abs(np.median(brightness_difference)) < 4:
            continue
        dark_sign = 1. if np.median(brightness_difference) < 0 else -1.
        # Margin is a MINIMUM user-controlled offset. Do not grow it to 30%
        # of the disk in response to blooming; use only the local isophote.
        offset = max(0., min(.08, float(min_margin)))
        radius = arc_r + dark_sign*offset*r
        if radius <= 2:
            continue
        crossing = _circle_intersections(arc_c, radius, disk_c, r)
        if crossing is None:
            continue
        p0,p1 = crossing
        a0 = float(np.arctan2(p0[1]-arc_c[1], p0[0]-arc_c[0]))
        a1 = float(np.arctan2(p1[1]-arc_c[1], p1[0]-arc_c[0]))
        sweep0=(a1-a0)%(2*np.pi)
        angles_pts=np.mod(np.arctan2(pts[:,1]-arc_c[1],pts[:,0]-arc_c[0]),2*np.pi)
        hits=np.count_nonzero((angles_pts-a0)%(2*np.pi) <= sweep0)
        if hits >= len(angles_pts)/2:
            start,sweep=a0,sweep0
            first,last=p0,p1
        else:
            start,sweep=a1,(a0-a1)%(2*np.pi)
            first,last=p1,p0
        if sweep < .08 or sweep > np.pi*1.85:
            continue
        n=max(70,int(radius*sweep/2))
        angles=start+np.linspace(0,sweep,n)
        poly=arc_c + radius*np.column_stack((np.cos(angles),np.sin(angles)))
        poly[0],poly[-1]=first,last
        return ([(round(x/scale), round(y/scale)) for x,y in poly],
                offset, threshold)
    return [], 0.0, None




def validate_search_boundary(circle, terminator, endpoint_tolerance=0.025,
                             interior_tolerance=0.012):
    """Reject invalid terminator polylines, including ellipses going outside Moon.

    Geometry is in current image pixel coordinates. This is deliberately
    independent of image brightness and can safely validate both ellipse and
    circular fallbacks.
    """
    if circle is None or terminator is None:
        return False
    cx, cy, radius = map(float, circle)
    pts = np.asarray(terminator, dtype=np.float64)
    if (pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 8 or
            not np.all(np.isfinite(pts)) or not np.isfinite(radius) or radius <= 10):
        return False
    d = np.linalg.norm(pts - np.array([cx, cy]), axis=1)
    if np.any(d > radius * (1. + interior_tolerance)):
        return False
    if (abs(d[0]-radius) > radius*endpoint_tolerance or
            abs(d[-1]-radius) > radius*endpoint_tolerance):
        return False
    # Reject loops, tiny pieces, and huge jumps caused by the ellipse parameter
    # unwrapper or by projecting faraway endpoints onto the lunar limb.
    lengths = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    if np.any(lengths > max(7., .08*radius)):
        return False
    if np.linalg.norm(pts[-1]-pts[0]) < .23*radius:
        return False
    if np.sum(lengths) > 4.2*radius:
        return False
    return True


def _fit_exposure_tolerant_ellipse_arc(brightness: np.ndarray, cx: float, cy: float,
                                       r: float, scale: float, min_margin: float,
                                       saturation_fraction: float):
    """Fit an ellipse to the bright/dark boundary and offset it into darkness.

    A true lunar terminator projected onto the image plane is often better
    approximated by an ellipse than by a circle. This especially helps near the
    crescent horns, where a circular fit can let thin illuminated wedges leak
    into the nominal search region.
    """
    h, w = brightness.shape
    interior = (np.ogrid[:h, :w][1]-cx)**2 + (np.ogrid[:h, :w][0]-cy)**2 < (0.95*r)**2
    thresholds = ((245, 252, 235, 225, 200, 175) if saturation_fraction > 0.245
                  else (200, 225, 245, 175, 150, 125))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    disk_center = np.array([cx, cy], dtype=np.float64)

    def ellipse_geometry(pts, ellipse):
        (ex, ey), (d1, d2), angle_deg = ellipse
        a = max(1e-3, d1 / 2.0)
        b = max(1e-3, d2 / 2.0)
        phi = np.deg2rad(angle_deg)
        c, s = np.cos(phi), np.sin(phi)
        rel = pts - np.array([ex, ey], dtype=np.float64)
        x_local = c * rel[:, 0] + s * rel[:, 1]
        y_local = -s * rel[:, 0] + c * rel[:, 1]
        t = np.arctan2(y_local / b, x_local / a)
        xe = a * np.cos(t)
        ye = b * np.sin(t)
        fitted = np.column_stack((c * xe - s * ye + ex, s * xe + c * ye + ey))
        normal_local = np.column_stack((np.cos(t) / a, np.sin(t) / b))
        normals = np.column_stack((c * normal_local[:, 0] - s * normal_local[:, 1],
                                   s * normal_local[:, 0] + c * normal_local[:, 1]))
        nn = np.linalg.norm(normals, axis=1)
        good = nn > 1e-6
        normals[good] /= nn[good, None]
        residual = np.abs((x_local / a) ** 2 + (y_local / b) ** 2 - 1.0)
        return a, b, phi, t, fitted, normals, residual

    for threshold in thresholds:
        mask = np.uint8((brightness >= threshold) & interior) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        if count < 2:
            continue
        main = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        island = np.uint8(labels == main) * 255
        pts = _extract_longest_segment(island, cx, cy, r)
        if pts is None or len(pts) < 12:
            continue
        try:
            ellipse = cv2.fitEllipse(pts.astype(np.float32).reshape(-1, 1, 2))
        except cv2.error:
            continue
        (ex, ey), (d1, d2), _ = ellipse
        a, b, phi, t, fitted, normals, residual = ellipse_geometry(pts, ellipse)
        if max(a, b) > 16 * r or min(a, b) < 0.08 * r:
            continue
        if np.median(residual) > 0.05:
            continue

        # Determine which normal direction points into the dark hemisphere.
        delta = max(4.0, r * 0.025)
        outward = _sample_image(brightness, fitted + delta * normals)
        inward = _sample_image(brightness, fitted - delta * normals)
        diff = outward - inward
        diff = diff[np.isfinite(diff)]
        if len(diff) < 15 or abs(np.median(diff)) < 4:
            continue
        dark_sign = 1.0 if np.median(diff) < 0 else -1.0

        # Use the ordered contour to define the ellipse arc span.
        t_unwrapped = np.unwrap(t)
        if abs(t_unwrapped[-1] - t_unwrapped[0]) < 0.35:
            continue
        # IMPORTANT: preserve sign of parameterization. Negating the angles
        # moves the ellipse to a different arc rather than reversing traversal.
        t0 = float(np.median(t_unwrapped[:max(4, len(t_unwrapped)//12)]))
        t1 = float(np.median(t_unwrapped[-max(4, len(t_unwrapped)//12):]))
        if abs(t1 - t0) <= 0.08 or abs(t1-t0) > np.pi*1.85:
            continue

        n = max(80, int(max(a, b) * abs(t1 - t0) / 1.8))
        ts = np.linspace(t0, t1, n)
        u = np.linspace(0.0, 1.0, n)

        # Try progressively stronger horn taper until the ellipse arc no longer
        # rides over illuminated wedges at the ends.
        for horn_extra in (0.012, 0.018, 0.026):
            base_offset = max(0.0, min(0.08, float(min_margin)))
            taper = np.abs(2.0 * u - 1.0) ** 1.6
            offsets = (base_offset + horn_extra * taper) * r
            xe = a * np.cos(ts)
            ye = b * np.sin(ts)
            x = np.cos(phi) * xe - np.sin(phi) * ye + ex
            y = np.sin(phi) * xe + np.cos(phi) * ye + ey
            nloc_x = np.cos(ts) / a
            nloc_y = np.sin(ts) / b
            nx = np.cos(phi) * nloc_x - np.sin(phi) * nloc_y
            ny = np.sin(phi) * nloc_x + np.cos(phi) * nloc_y
            norm = np.hypot(nx, ny)
            nx /= np.maximum(norm, 1e-6)
            ny /= np.maximum(norm, 1e-6)
            x_off = x + dark_sign * offsets * nx
            y_off = y + dark_sign * offsets * ny
            poly = np.column_stack((x_off, y_off))
            # Only allow a short endpoint projection; a faraway ellipse cannot
            # be made valid by snapping its endpoints to the lunar disk.
            end_distances = np.linalg.norm(poly[[0, -1]] - disk_center, axis=1)
            if np.any(np.abs(end_distances-r) > .085*r):
                continue
            for idx in (0, -1):
                ang = np.arctan2(poly[idx, 1] - cy, poly[idx, 0] - cx)
                poly[idx] = disk_center + r * np.array([np.cos(ang), np.sin(ang)])
            if not validate_search_boundary((cx,cy,r), poly,
                                            endpoint_tolerance=0.001,
                                            interior_tolerance=0.006):
                continue
            # Endpoints are the most problematic. Evaluate only the first/last
            # 12%% of the arc and accept when they sit clearly on the dark side.
            samples = _sample_image(brightness, poly)
            edge = max(5, int(0.12 * len(poly)))
            edge_level = max(np.nanmedian(samples[:edge]), np.nanmedian(samples[-edge:]))
            if np.isfinite(edge_level) and edge_level > max(55.0, threshold * 0.72) and horn_extra < 0.026:
                continue
            return ([(round(float(px / scale)), round(float(py / scale))) for px, py in poly],
                    base_offset, threshold)
    return [], 0.0, None

def _saturated_limb_fit(img: np.ndarray, prior_circle=None):
    """Fit the convex illuminated *outer silhouette*, not internal lunar texture.

    A clipped crescent still has a meaningful outside limb. Its convex hull
    is dominated by that circular outside edge; the concave terminator is
    omitted. Try several high thresholds to suppress bloom/stray light and
    avoid trusting a single exposure-dependent isophote.
    """
    h, w = img.shape
    fits = []
    for level in (180, 225, 248):
        mask = np.uint8(img >= level) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(contour)
        if area < 0.004 * h * w or area > 0.88 * h * w:
            continue
        hull = cv2.convexHull(contour)[:, 0, :].astype(np.float64)
        if len(hull) < 18:
            continue
        fit = _circle_fit(hull)
        if fit is None:
            continue
        center, radius = fit
        if not (0.11 * min(h, w) < radius < 1.2 * max(h, w)):
            continue
        residual = np.abs(np.linalg.norm(hull - center, axis=1) - radius)
        error = float(np.median(residual)) / radius
        if error > 0.045:
            continue
        fits.append((center, float(radius), level, error, len(hull)))
    if not fits:
        return None
    # Across thresholds, center/radius stability helps distinguish a real
    # hard lunar limb from an artificial circle formed by diffuse bloom.
    if len(fits) >= 2:
        centers = np.stack([f[0] for f in fits])
        radii = np.array([f[1] for f in fits])
        consistency = np.median(np.linalg.norm(centers - np.median(centers, axis=0), axis=1)) / np.median(radii)
        consistency += np.std(radii) / np.median(radii)
    else:
        consistency = 0.08
    # High thresholds isolate the solid lunar surface, while low thresholds
    # can include the atmospheric glow of an overexposed illuminated disk.
    preferred = max(fits, key=lambda f: (f[2], -f[3]))
    center, radius, level, error, count = preferred
    if prior_circle is not None:
        pc = np.asarray(prior_circle, dtype=float)
        # A prior radius is physically stable throughout an observing run;
        # allow center to move, but do not reacquire a wildly different disk.
        radius_delta = abs(radius - pc[2]) / max(pc[2], 1)
        if radius_delta > 0.16:
            return None
    return (float(center[0]), float(center[1]), float(radius)), float(consistency), float(error)


def _earthshine_limb_fit(img: np.ndarray, approximate: tuple[float, float, float]):
    """Measure weak, unsaturated outer limb opposite the bright crescent.

    When present, earthshine lets us directly observe the dark lunar edge;
    this is usually more accurate than extending the clipped bright crescent.
    Gradient sampling is constrained to the hemisphere opposite the crescent.
    """
    h, w = img.shape
    cx, cy, r = map(float, approximate)
    if r < 35:
        return None
    bright = np.asarray(img > 230)
    ys, xs = np.where(bright)
    if len(xs) < 0.006 * h * w:
        return None
    direction = np.arctan2(float(ys.mean()) - cy, float(xs.mean()) - cx) + np.pi
    angles = direction + np.linspace(-np.deg2rad(67), np.deg2rad(67), 53)
    distances = np.arange(max(20, 0.76*r), min(1.26*r, 1.8*max(h, w)), 1.5, dtype=np.float32)
    if len(distances) < 30:
        return None
    image = np.ascontiguousarray(img, np.float32)
    pts = []
    for a in angles:
        x = cx + distances * np.cos(a)
        y = cy + distances * np.sin(a)
        valid = (x > 1) & (x < w-2) & (y > 1) & (y < h-2)
        if valid.sum() < 25:
            continue
        sampled = cv2.remap(image, x.reshape(1, -1).astype(np.float32),
                            y.reshape(1, -1).astype(np.float32),
                            cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
        smooth = cv2.GaussianBlur(sampled.reshape(1, -1), (0, 1), 3.0)[0]
        edge_strength = smooth[:-16] - smooth[16:]
        edge_strength[:8] = 0
        edge_strength[-8:] = 0
        edge_strength[~(valid[:-16] & valid[16:])] = 0
        i = int(np.argmax(edge_strength)) + 8
        if edge_strength[i-8] < 9.0:
            continue
        pts.append((float(x[i]), float(y[i])))
    if len(pts) < 25:
        return None
    fit = _circle_fit(np.array(pts))
    if fit is None:
        return None
    center, radius = fit
    residual = np.linalg.norm(np.asarray(pts)-center, axis=1)-radius
    if (np.median(np.abs(residual)) > max(4, 0.018*r)
            or abs(radius-r) / r > .18
            or np.linalg.norm(center - np.array([cx, cy])) > .28*r):
        return None
    return float(center[0]), float(center[1]), float(radius)


def _dark_limb_only_fit(img: np.ndarray, approximate):
    """Fit faint dark-side limb, rejecting inner Earthshine isophotes and glare.

    In an overexposed image the dark outer limb is often visible at a MUCH
    lower threshold than the edge at 70+ ADU. Search thresholds adaptively,
    only in the hemisphere opposite the saturated crescent. We demand a long,
    smooth, geometrically plausible outer arc and a measurable image gradient.
    """
    cx, cy, radius = map(float, approximate)
    h, w = img.shape
    ys, xs = np.where(img >= 248)
    if len(xs) < 0.003 * h * w or radius < 35:
        return None
    dark_angle = np.arctan2(float(ys.mean()) - cy, float(xs.mean()) - cx) + np.pi
    direction = np.array([np.cos(dark_angle), np.sin(dark_angle)])
    best = None
    # Low thresholds are crucial for an overexposed image with faint Earthshine.
    for threshold in (30, 33, 35, 38, 40, 42, 45, 48, 50, 55, 60, 65, 70, 75, 80, 90):
        mask = (img >= threshold).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)[:, 0, :].astype(np.float64)
        if len(contour) < 100:
            continue
        radial = np.linalg.norm(contour - (cx, cy), axis=1)
        theta = np.arctan2(contour[:, 1]-cy, contour[:, 0]-cx)
        delta = np.arctan2(np.sin(theta-dark_angle), np.cos(theta-dark_angle))
        keep = ((np.abs(delta) < 1.05) &
                (radial > 0.78*radius) & (radial < 1.26*radius) &
                (contour[:, 0] > 2) & (contour[:, 0] < w-3) &
                (contour[:, 1] > 2) & (contour[:, 1] < h-3))
        pts = contour[keep]
        if len(pts) < 85:
            continue
        fit = _circle_fit(pts[::max(1, len(pts)//230)])
        if fit is None:
            continue
        center, r = fit
        residual = float(np.median(np.abs(np.linalg.norm(pts-center, axis=1)-r)))
        if (residual > max(1.4, 0.008*radius) or
            abs(r-radius)/radius > 0.12 or
            np.linalg.norm(center - np.array([cx,cy]))/radius > 0.16):
            continue
        phi = np.unwrap(np.arctan2(pts[:,1]-center[1], pts[:,0]-center[0]))
        if np.ptp(phi) < 0.8:
            continue
        # Ensure the limb is visible, not merely a dim background contour.
        # Sample inward/outward 2% of radius around the candidate dark arc.
        radial_norm = (pts-center)/np.linalg.norm(pts-center,axis=1)[:,None]
        inward = _sample_image(img, pts - 0.025*r*radial_norm)
        outward = _sample_image(img, pts + 0.025*r*radial_norm)
        contrast = float(np.nanmedian(inward-outward))
        if not np.isfinite(contrast) or contrast < 6:
            continue
        # Among reliable outer-limb isophotes, prefer the outermost dark-side
        # contour. An inner isophote (e.g. threshold 70) shifts the disk inward.
        dark_extent = float(np.dot(center-[cx,cy], direction) + r-radius)
        score = dark_extent - 2.0*residual
        if best is None or score > best[0]:
            best = (score, float(center[0]),float(center[1]),float(r))
    return None if best is None else best[1:]



def _radial_dark_limb_fit(img: np.ndarray, approximate):
    """Find the physical Earthshine limb by radial *contrast*, not a fixed ADU threshold.

    Spatially varying sky brightness makes threshold contours unreliable.
    Across the hemisphere opposite the saturated crescent, compare inward and
    outward patches at each candidate radius. Only use strong, mutually
    consistent positive edges, so an invisible dark limb cannot be invented.
    """
    cx, cy, r = map(float, approximate)
    h, w = img.shape
    if r < 35:
        return None
    ys, xs = np.where(img >= 245)
    if len(xs) < 0.004 * img.size:
        return None
    dark_direction = np.arctan2(float(ys.mean()) - cy, float(xs.mean()) - cx) + np.pi
    angles = dark_direction + np.linspace(-1.08, 1.08, 91)
    distances = np.arange(max(15., .82*r), 1.20*r, 1.5, dtype=np.float32)
    if len(distances) < 20:
        return None
    smooth = cv2.GaussianBlur(img, (5, 5), 1.3).astype(np.float32)
    sampling_gap = max(4., min(10., .022*r))
    points = []
    strengths = []
    for angle in angles:
        dx, dy = float(np.cos(angle)), float(np.sin(angle))
        x = (cx + distances*dx).astype(np.float32)
        y = (cy + distances*dy).astype(np.float32)
        valid = ((x > sampling_gap + 2) & (x < w-sampling_gap-2) &
                 (y > sampling_gap + 2) & (y < h-sampling_gap-2))
        if np.count_nonzero(valid) < 20:
            continue
        inside = cv2.remap(smooth, (x - sampling_gap*dx).reshape(1,-1).astype(np.float32),
                           (y - sampling_gap*dy).reshape(1,-1).astype(np.float32),
                           cv2.INTER_LINEAR)[0]
        outside = cv2.remap(smooth, (x + sampling_gap*dx).reshape(1,-1).astype(np.float32),
                            (y + sampling_gap*dy).reshape(1,-1).astype(np.float32),
                            cv2.INTER_LINEAR)[0]
        contrast = inside - outside
        contrast[~valid] = -1e4
        j = int(np.argmax(contrast))
        if contrast[j] < 8.0:
            continue
        points.append((float(x[j]),float(y[j])))
        strengths.append(float(contrast[j]))
    if len(points) < 38 or np.median(strengths) < 10.:
        return None
    points = np.asarray(points, np.float64)
    fit = _circle_fit(points)
    if fit is None:
        return None
    center, radius = fit
    residual = np.abs(np.linalg.norm(points-center, axis=1)-radius)
    if (np.median(residual) > max(2.5, .014*r) or
            abs(radius-r)/r > .19 or
            np.linalg.norm(center-np.array([cx,cy])) > .30*r):
        return None
    # Make sure a significant portion of the arc agrees with the fit.
    if np.mean(residual < max(4.,.025*r)) < .70:
        return None
    return float(center[0]),float(center[1]),float(radius)


def detect_moon_legacy(frame: np.ndarray, dark_margin_frac: float = 0.018, prior_circle=None, *, illuminated_limb_only=False) -> dict | None:
    """Return {'circle':(x,y,r), 'terminator':[(x,y),...], 'quality':...}.

    The circle is inferred from the visible *illuminated* lunar limb. The
    unilluminated limb cannot generally be observed against black sky.
    Consequently full-disk geometry is uncertain for thin crescents, heavily
    cropped lunar images, and saturated images.

    The returned ``terminator`` polyline is intentionally conservative: it is
    fitted as a circular arc and shifted toward the dark side so that the region considered searchable
    for impact flashes should not include obviously sunlit terrain.
    """
    if frame.ndim != 2 or min(frame.shape) < 80:
        return None
    # Uniform/near-white data contain no reliable lunar geometry and can
    # trigger costly false Hough fits. Report loss rather than guessing.
    quick = frame[::max(1, frame.shape[0]//256), ::max(1, frame.shape[1]//256)]
    if (np.mean(quick >= 250) > 0.975 or
            np.percentile(quick, 99) - np.percentile(quick, 1) < 8):
        return None
    h0, w0 = frame.shape
    scale = min(1.0, 700.0 / max(w0, h0))
    if scale < 1:
        frame = cv2.resize(frame, (round(w0 * scale), round(h0 * scale)),
                           interpolation=cv2.INTER_AREA)
    img = np.ascontiguousarray(frame, dtype=np.uint8)
    height, width = img.shape
    blur = cv2.GaussianBlur(img, (7, 7), 1.6)
    p10, p99 = np.percentile(blur[::4, ::4], (10, 99))
    if p99 - p10 < 18 or p99 < 25:
        return None

    saturated_fraction = float(np.mean(img >= 250))
    # For clipped illuminated terrain, convex-silhouette fitting is more
    # trustworthy than intensity gradients/Hough circles through bloom.
    prior_scaled = tuple(np.asarray(prior_circle, dtype=float) * scale) if prior_circle is not None else None
    limb_fit = _saturated_limb_fit(img, prior_scaled) if saturated_fraction > 0.006 else None

    threshold = max(18, int(p10 + 0.28 * (p99 - p10)))
    _, bright = cv2.threshold(blur, threshold, 255, cv2.THRESH_BINARY)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    largest = contours[0]
    area = cv2.contourArea(largest)
    if area < 0.008 * width * height or len(largest) < 80:
        return None

    min_radius = max(14, int(min(width, height) * 0.10))
    max_radius = min(int(max(width, height) * 1.5), 2 * max(width, height))
    # Saturation turns the illuminated part into a nearly uniform white patch.
    # Detect the silhouette, not the texture: on the thresholded mask, the outer
    # edge remains visible even when all illuminated pixels are clipped.
    candidates = cv2.HoughCircles(
        blur, cv2.HOUGH_GRADIENT, dp=1.5,
        minDist=max(35, min(width, height) // 3),
        param1=95, param2=28, minRadius=min_radius, maxRadius=max_radius,
    )
    candidate_list = [] if candidates is None else list(candidates[0])
    # A stable previous geometry is a valuable additional candidate, especially
    # in saturated, thin-crescent or low-contrast frames.
    if prior_circle is not None:
        px, py, pr = prior_circle
        candidate_list.append(np.array([px * scale, py * scale, pr * scale]))
    # Independent silhouette-based circle candidates for saturated data.
    # Hough on a clean binary edge works when gradients in clipped data vanish.
    if len(candidate_list) == 0 or (img >= 250).mean() > 0.02:
        edge_mask = cv2.Canny(bright, 40, 100)
        silhouette = cv2.HoughCircles(edge_mask, cv2.HOUGH_GRADIENT,
                                     dp=1.5, minDist=max(35, min(width, height)//3),
                                     param1=85, param2=19, minRadius=min_radius,
                                     maxRadius=max_radius)
        if silhouette is not None:
            candidate_list.extend(list(silhouette[0]))
    if not candidate_list and limb_fit is None:
        return None
    points = largest[:, 0, :].astype(np.float32)
    best = None
    for x, y, r in candidate_list:
        if r <= 0:
            continue
        distances = np.hypot(points[:, 0] - x, points[:, 1] - y)
        on_limb = np.abs(distances - r) < max(3., r * .035)
        angular_coverage = 0
        if np.any(on_limb):
            theta = np.arctan2(points[on_limb, 1] - y, points[on_limb, 0] - x)
            angular_coverage = len(np.unique(np.floor((theta + np.pi) / (2 * np.pi) * 36).astype(int)))
        if angular_coverage < 5:
            continue
        disk_area = np.pi * r * r
        if area > disk_area * 1.2 or area < disk_area * 0.025:
            continue
        coverage = min(1., angular_coverage / 36.)
        score = angular_coverage + 8. * (area / disk_area) + 2 * coverage
        if prior_circle is not None:
            px, py, pr = np.asarray(prior_circle, float) * scale
            # Favor the tracked radius/center without forbidding genuine drift.
            score -= 8.0 * abs(r-pr) / max(1.0, pr)
            score -= 2.5 * np.hypot(x-px, y-py) / max(1.0, pr)
        if best is None or score > best[0]:
            best = (score, float(x), float(y), float(r), angular_coverage)
    # Prefer the bright crescent's convex *outside* edge when the Moon is
    # saturated. Score it independently of the low-threshold component,
    # which may contain a large halo and therefore be a poor circle fit.
    if limb_fit is not None:
        (lx, ly, lr), threshold_spread, fit_error = limb_fit
        if threshold_spread < 0.12 and fit_error < 0.045:
            # Minimum confidence still depends on the outside edge rather
            # than the falsely circular edge of atmospheric bloom.
            limb_score = 35.0 - 20.0 * threshold_spread - 90.0 * fit_error
            if prior_scaled is not None:
                pcx, pcy, pr = prior_scaled
                limb_score -= 10 * abs(lr-pr) / max(1, pr)
            if best is None or limb_score > best[0]:
                best = (limb_score, lx, ly, lr, 18)
    if best is None:
        return None
    _, cx, cy, r, sectors = best
    # In saturated frames prefer a measured *dark* (earthshine) limb, when
    # its contrast permits a reliable fit.  A completely invisible dark limb
    # cannot be measured!  In that case, use the high-threshold *outer*
    # silhouette of the crescent, never the low-threshold bloom/Hough fit.
    # Requiring the dark limb unconditionally caused v1.2 to lose otherwise
    # clean crescent images.
    detection_method = 'ordinary'
    if illuminated_limb_only:
        # Geometry-acquisition exposures are deliberately chosen to avoid
        # strong clipping. Use *only* the outer illuminated silhouette for
        # the initial red circle; the faint dark limb is reserved for fast
        # center-only tracking after geometry is validated and exposure rises.
        # Under heavy clipping reject the geometry-acquisition frame rather
        # than guessing from a halo or the dark-limb fallback.
        if saturated_fraction > .12:
            return None
        if limb_fit is not None:
            (lx, ly, lr), spread, error = limb_fit
            if spread < .09 and error < .035:
                cx, cy, r = lx, ly, lr
                detection_method = 'illuminated_outer_limb'
        if detection_method == 'ordinary':
            detection_method = 'illuminated_silhouette'
    elif saturated_fraction > 0.006:
        dark_reference = prior_scaled if prior_scaled is not None else (
            limb_fit[0] if limb_fit is not None else (cx, cy, r))
        # Under severe saturation, trust the *dark* outer limb for center
        # placement and keep the radius close to the already plausible value.
        # This directly addresses the common failure mode where the radius is
        # nearly right but the center is pulled toward the saturated crescent.
        dark_fit = _fixed_radius_dark_center_fit(img, dark_reference)
        if dark_fit is None:
            dark_fit = _radial_dark_limb_fit(img, dark_reference)
        if dark_fit is None:
            dark_fit = _dark_limb_only_fit(img, dark_reference)
        if dark_fit is not None:
            cx, cy, r = dark_fit
            sectors = max(sectors, 20)
            detection_method = 'dark_limb_fixed_radius' if abs(r-dark_reference[2]) < 1e-6 else 'dark_limb'
        elif limb_fit is not None:
            (lx, ly, lr), threshold_spread, fit_error = limb_fit
            # Threshold-stable geometry is required: widespread glow or a
            # broken/obscured crescent must not be used for mount control.
            if threshold_spread > 0.065 or fit_error > 0.025:
                return None
            if prior_scaled is not None:
                prior = np.asarray(prior_scaled, dtype=float)
                if abs(lr-prior[2])/max(1.,prior[2]) > 0.14:
                    return None
            cx, cy, r = lx, ly, lr
            detection_method = 'crescent_silhouette'
        else:
            return None

    # The safety margin now applies only to the measured high-contrast
    # circular isophote. A glow-based global exclusion can push the boundary
    # far into the Earthshine, or reject a usable ultra-saturated crescent.
    term, effective_margin, used_term_threshold = _fit_exposure_tolerant_ellipse_arc(
        blur, cx, cy, r, scale, dark_margin_frac, saturated_fraction)
    if term and not validate_search_boundary((cx/scale,cy/scale,r/scale), term):
        term = []
    if not term:
        term, effective_margin, used_term_threshold = _fit_exposure_tolerant_arc(
            blur, cx, cy, r, scale, dark_margin_frac, saturated_fraction)
        if term and not validate_search_boundary((cx/scale,cy/scale,r/scale), term):
            term = []
    if not term:
        effective_margin, used_term_threshold = 0.0, None

    return {
        'circle': (cx / scale, cy / scale, r / scale),
        'terminator': term,
        'quality': sectors,
        'effective_margin_frac': effective_margin,
        'method': detection_method,
        'terminator_threshold': used_term_threshold,
    }


def detect_moon(frame: np.ndarray, dark_margin_frac: float = 0.018, prior_circle=None, *,
                illuminated_limb_only=False, illuminated_fraction=None,
                max_dim=640) -> dict | None:
    """Return {'circle':(x,y,r), 'terminator':[(x,y),...], 'quality':...} or None.

    v3.28: uses :mod:`robust_geometry` (edge-polarity RANSAC limb circle and a
    photometric, phase-model terminator).  The pre-3.28 threshold/Hough
    implementation is kept as :func:`detect_moon_legacy` for comparison.

    ``terminator`` is the conservative SEARCH boundary (darkward of the
    fitted terminator by ``dark_margin_frac`` and beyond any observed light
    connected to the day side).  It is empty when the fit is not trustworthy;
    the circle may still be returned for display.
    """
    if frame is None or frame.ndim != 2 or min(frame.shape) < 80:
        return None
    from robust_geometry import detect_lunar_geometry
    res = detect_lunar_geometry(frame, illuminated_fraction=illuminated_fraction,
                                margin_frac=float(dark_margin_frac),
                                prior_circle=prior_circle, max_dim=max_dim,
                                fit_terminator_model=not illuminated_limb_only)
    if res is None or res.get('circle') is None or not res.get('circle_ok'):
        return None
    ok = bool(res.get('boundary_ok')) and bool(res.get('terminator'))
    out = dict(res)
    out['terminator'] = list(res['terminator']) if ok else []
    if not ok and res.get('terminator'):
        out['proposed_terminator'] = res['terminator']
    out['quality'] = int(round(36 * float(res.get('circle_confidence', 0.0))))
    out['effective_margin_frac'] = float(res.get('effective_margin_frac', dark_margin_frac)) if ok else 0.0
    out['terminator_threshold'] = None
    out['method'] = 'robust_limb_v328'
    if illuminated_limb_only:
        out['method'] = 'robust_limb_v328_circle_only'
    return out


# --- Fixed geometry mode --------------------------------------------------
def measure_fixed_limb(frame, circle, search_radius=16, reference_angles=None):
    """Locate a *fixed-radius* lunar limb by searching only for center translation.

    The contrast of pixels just inside and outside the frozen limb is measured
    along uniformly spaced radial directions.  The brighter, reliably measured
    arc is selected at lock time and reused during tracking. The outer-limb
    contrast is what provides motion evidence; a remembered position alone
    never counts as a successful measurement.

    Returns (x, y, confidence, good_angles) or None. Input is an 8-bit ROI
    image; coordinates refer to that ROI, and radius NEVER changes.
    """
    if frame is None or frame.ndim != 2:
        return None
    height, width = frame.shape
    cx, cy, radius = map(float, circle)
    if not np.isfinite([cx,cy,radius]).all() or radius < 25:
        return None
    # Avoid rescanning full resolution: this is a search along a narrow ring.
    scale = min(1., 900. / max(height, width))
    if scale < 1.:
        img = cv2.resize(frame, (max(1,round(width*scale)), max(1,round(height*scale))),
                         interpolation=cv2.INTER_AREA)
    else:
        img = frame
    h,w=img.shape
    x0,y0,r=cx*scale,cy*scale,radius*scale
    step = max(1.5, min(4., r*.012))
    theta=np.linspace(0,2*np.pi,240,endpoint=False,dtype=np.float32)
    cos=np.cos(theta); sin=np.sin(theta)
    # Use only high-confidence illuminated outer-limb samples. Fixed relative
    # angle mask prevents bright interior terrain from redirecting the fit.
    selected=np.ones(len(theta),dtype=bool) if reference_angles is None else np.asarray(reference_angles,dtype=bool)
    if len(selected)!=len(theta) or np.count_nonzero(selected)<15:
        return None
    def contrast(x,y):
        xi=np.rint(x+(r-step)*cos).astype(np.int32)
        yi=np.rint(y+(r-step)*sin).astype(np.int32)
        xo=np.rint(x+(r+step)*cos).astype(np.int32)
        yo=np.rint(y+(r+step)*sin).astype(np.int32)
        valid=(xi>=0)&(xi<w)&(yi>=0)&(yi<h)&(xo>=0)&(xo<w)&(yo>=0)&(yo<h)&selected
        v=np.zeros(len(theta),np.float32)
        good=np.flatnonzero(valid)
        if good.size:
            v[good]=img[yi[good],xi[good]].astype(np.float32)-img[yo[good],xo[good]].astype(np.float32)
        return v,valid
    # On first acquisition, if the crescent is strongly saturated, select the
    # faint *dark* outer limb rather than the saturated bright edge.
    if reference_angles is None:
        values,valid=contrast(x0,y0)
        bright_dark = _saturated_bright_dark_angles(img, x0, y0)
        if bright_dark is not None:
            _, dark_angle = bright_dark
            delta = np.arctan2(np.sin(theta - dark_angle), np.cos(theta - dark_angle))
            hemisphere = np.abs(delta) < 1.10
            selected = valid & hemisphere & (values >= max(5.0, np.percentile(values[valid & hemisphere], 45) if np.any(valid & hemisphere) else 5.0))
            if np.count_nonzero(selected) < 22:
                selected = valid & (values >= max(14., np.percentile(values[valid], 65) if valid.any() else 14.))
        else:
            selected = valid & (values >= max(14., np.percentile(values[valid], 65) if valid.any() else 14.))
        if np.count_nonzero(selected) < 22:
            return None
    offsets=[0] if search_radius <= 0 else range(-int(max(1,search_radius*scale)),int(max(1,search_radius*scale))+1,3)
    best=None
    # Near the predicted position, reward a strong dark-to-bright transition
    # on a *large part* of the outer lunar limb.
    for dy in offsets:
        for dx in offsets:
            v,valid=contrast(x0+dx,y0+dy)
            n=int(np.count_nonzero(valid))
            if n < max(15,int(np.count_nonzero(selected)*.25)):
                continue
            positive=np.maximum(0.,v[valid])
            score=float(np.mean(np.minimum(positive,180.)))
            if best is None or score>best[0]:
                best=(score,float(dx),float(dy),n)
    if best is None:
        return None
    for dy in np.arange(best[2]-2,best[2]+2.1,1):
        for dx in np.arange(best[1]-2,best[1]+2.1,1):
            v,valid=contrast(x0+dx,y0+dy)
            n=int(np.count_nonzero(valid))
            if n < max(15,int(np.count_nonzero(selected)*.25)):
                continue
            score=float(np.mean(np.minimum(np.maximum(0.,v[valid]),180.)))
            if score>best[0]: best=(score,float(dx),float(dy),n)
    # If the contrast is gone (cloud, off-field, bad saturation), freeze the
    # display but NEVER publish a tracking-valid or flash-valid detection.
    if best[0]<12.:
        return None
    return ((x0+best[1])/scale,(y0+best[2])/scale,best[0],selected)


def _adaptive_locked_dark_limb(frame, circle, search_radius=16):
    """Noise-adaptive center measurement from the DARK external limb only.

    A manually approved circle provides a strong prior for the radius/center.
    For severely overexposed crescents, an absolute 5-9 ADU dark-limb
    threshold loses genuine faint Earthshine.  Instead look for a coherent
    dark-limb step, compare it with nearby radial *control* rings, and score
    candidate translations using contrast normalized by robust local noise.
    Never use the saturated half for this measurement. If there is no
    independently measured edge, return None (do not certify the prior).
    """
    if frame is None or frame.ndim != 2:
        return None
    cy0, cx0 = frame.shape[0], frame.shape[1]
    x0, y0, radius = map(float, circle)
    if not np.isfinite([x0,y0,radius]).all() or radius < 30:
        return None
    scale = min(1.0, 900.0 / max(frame.shape))
    if scale < 1:
        im = cv2.resize(frame, (round(frame.shape[1]*scale), round(frame.shape[0]*scale)),
                        interpolation=cv2.INTER_AREA)
    else:
        im = frame
    h, w = im.shape
    x0 *= scale; y0 *= scale; radius *= scale
    directions = _saturated_bright_dark_angles(im, x0, y0)
    if directions is None:
        return None
    _, dark_direction = directions
    # Smooth spatial noise, not the limb itself; the dark edge is tens to
    # hundreds of pixels long but can be just a few ADU high.
    smooth = cv2.GaussianBlur(im, (5,5), 1.0).astype(np.float32)
    theta = (dark_direction + np.linspace(-1.12,1.12,105)).astype(np.float32)
    ct = np.cos(theta); st = np.sin(theta)
    # Sample well inside/outside to overcome halo gradient, but not so far that
    # a shifted crescent could become the detected dark edge.
    gap = max(2.0, min(6.0, radius*.013))
    radius_offsets = (0.0, -max(10., .035*radius), max(10., .035*radius))
    # Estimate noise by the local variation in adjacent sky pixels, independent
    # of shot noise in the saturated half (which we never use).
    sky_r = radius+2.5*gap
    skyx = np.rint(x0 + sky_r*ct).astype(np.int32)
    skyy = np.rint(y0 + sky_r*st).astype(np.int32)
    good = (skyx>1)&(skyx<w-2)&(skyy>1)&(skyy<h-2)
    if int(good.sum()) < 27:
        return None
    sky_values = smooth[skyy[good], skyx[good]]
    diff_sky = np.diff(sky_values)
    noise = max(0.65, 1.4826*float(np.median(np.abs(diff_sky-np.median(diff_sky)))))
    signal_min = max(0.85, 1.1*noise)

    def values(centers, offset=0.0):
        center = np.asarray(centers,np.float32).reshape(-1,2)
        xx,yy = center[:,0,None],center[:,1,None]
        xi=np.rint(xx+(radius-gap+offset)*ct).astype(np.int32)
        yi=np.rint(yy+(radius-gap+offset)*st).astype(np.int32)
        xo=np.rint(xx+(radius+gap+offset)*ct).astype(np.int32)
        yo=np.rint(yy+(radius+gap+offset)*st).astype(np.int32)
        valid=(xi>=2)&(xo>=2)&(yi>=2)&(yo>=2)&(xi<w-2)&(xo<w-2)&(yi<h-2)&(yo<h-2)
        edge=(smooth[np.clip(yi,0,h-1),np.clip(xi,0,w-1)]-
              smooth[np.clip(yo,0,h-1),np.clip(xo,0,w-1)])
        edge[~valid] = np.nan
        return edge,valid

    def rank(centers):
        centers=np.asarray(centers,np.float32).reshape(-1,2)
        best=None
        for chunk in np.array_split(centers,max(1,int(np.ceil(len(centers)/180)))):
            e, valid=values(chunk)
            valid_count=valid.sum(axis=1)
            signal=(e>signal_min)&valid
            nsig=signal.sum(axis=1)
            # Genuine dark limb: coherent support over the arc; not 3 isolated
            # bright pixels or a small illuminated horn.
            ok=(valid_count>=28)&(nsig>=np.maximum(20,np.ceil(valid_count*.29)))
            if not ok.any():
                continue
            clipped=np.nan_to_num(np.clip(e,0,35),nan=0.0)
            # Positive contrast must cover a substantial fraction of arc,
            # but avoid an arbitrary absolute 8.5-ADU cutoff.
            score=clipped.sum(axis=1)/np.maximum(1,valid_count)+0.045*nsig
            score[~ok]=-np.inf
            idx=int(np.argmax(score))
            if not np.isfinite(score[idx]): continue
            candidate=(float(score[idx]),float(chunk[idx,0]),float(chunk[idx,1]),int(nsig[idx]))
            if best is None or candidate[0]>best[0]: best=candidate
        return best

    distance=max(0,int(round(search_radius*scale)))
    step=3 if distance>7 else 2
    g=np.arange(-distance,distance+1,step,dtype=np.float32)
    if not len(g): g=np.array([0],np.float32)
    dx,dy=np.meshgrid(g,g)
    centers=np.column_stack((x0+dx.ravel(),y0+dy.ravel()))
    best=rank(centers)
    if best is None:
        return None
    _score,bx,by,_n=best
    gx,gy=np.meshgrid(np.arange(-2,3,dtype=np.float32),np.arange(-2,3,dtype=np.float32))
    refine=rank(np.column_stack((bx+gx.ravel(),by+gy.ravel())))
    if refine is not None and refine[0]>best[0]: best=refine
    score,bx,by,n=best
    measured,valid=values([(bx,by)])
    e=measured[0]; v=valid[0]
    if n<20: return None
    positive=e[v&(e>signal_min)]
    if len(positive)<20: return None
    # Reject a gentle background gradient by requiring the true edge to be
    # distinctly stronger than neighboring control rings at +/- 3.5% radius.
    side_levels=[]
    for off in radius_offsets[1:]:
        control,cvalid=values([(bx,by)],off)
        vv=cvalid[0]
        if vv.sum()>20:
            side_levels.append(float(np.nanmedian(np.abs(control[0,vv]))))
    strength=float(np.median(positive))
    if strength < signal_min or (len(side_levels)==2 and strength < 1.12*min(side_levels)):
        return None
    sel=np.zeros(240,dtype=bool)
    # Keep same expected 240-angle mask for existing tracking code.
    a240=np.linspace(0,2*np.pi,240,endpoint=False)
    delta=np.arctan2(np.sin(a240-dark_direction),np.cos(a240-dark_direction))
    sel[np.abs(delta)<1.10]=True
    return bx/scale, by/scale, float(strength/noise), sel


def measure_locked_dark_limb(frame, circle, reference_angles=None, search_radius=16):
    """Measure a fresh lunar center with frozen radius, prioritizing dark limb.

    v3.0's angular-reference initialization can fail even when the full fit is
    valid, causing the calibration GUI to reject the Moon as stale.  If its
    fast ring matcher fails, retry a radial dark-limb contrast fit at the same
    *fixed radius*. Never report an unmeasured previous position as valid.
    """
    if frame is None or frame.ndim != 2:
        return None
    # Saturation can make the contrast-based ring tracker latch onto the
    # bright halo rather than the physical lunar limb.  In that case, use
    # the *independent dark-limb-only* tracker first and do NOT fall back to
    # bright-halo tracking if the dark edge cannot be verified.
    sample = frame[::max(1, frame.shape[0]//200), ::max(1, frame.shape[1]//200)]
    severe_saturation = float(np.mean(sample >= 250)) > 0.015
    if not severe_saturation:
        measurement = measure_fixed_limb(frame, circle, search_radius=search_radius,
                                         reference_angles=reference_angles)
        if measurement is not None:
            return measurement
    else:
        # The manually validated circle is a spatial prior, not proof of
        # detection. Try a low-contrast, dark-hemisphere-only arc matcher first.
        measurement = _adaptive_locked_dark_limb(frame, circle, search_radius=search_radius)
        if measurement is not None:
            return measurement
    cx, cy, radius = map(float, circle)
    height, width = frame.shape
    # Scale fallback consistently with the fast matcher; avoid a costly
    # full-resolution search when a large ROI is used.
    scale = min(1., 900. / max(height, width))
    if scale < 1.:
        img = cv2.resize(frame, (max(1,round(width*scale)),max(1,round(height*scale))),
                         interpolation=cv2.INTER_AREA)
    else:
        img = frame
    predicted = (cx*scale, cy*scale, radius*scale)
    fallback = _fixed_radius_dark_center_fit(img, predicted,
                                             search_radius_px=max(6.,search_radius*scale))
    if fallback is None:
        return None
    fx, fy, fr = fallback
    # Independently validate that a sufficiently extensive stretch of the
    # measured DARK limb actually has an inward-brighter-than-outward edge.
    angles = _saturated_bright_dark_angles(img, fx, fy)
    if angles is None:
        return None
    _, dark_dir = angles
    theta = np.linspace(0, 2*np.pi, 240, endpoint=False, dtype=np.float32)
    delta = np.arctan2(np.sin(theta-dark_dir),np.cos(theta-dark_dir))
    candidates = np.abs(delta)<1.08
    h,w=img.shape
    offset=max(3.,min(8.,fr*.018))
    ci=np.cos(theta);si=np.sin(theta)
    xi=np.rint(fx+(fr-offset)*ci).astype(int)
    yi=np.rint(fy+(fr-offset)*si).astype(int)
    xo=np.rint(fx+(fr+offset)*ci).astype(int)
    yo=np.rint(fy+(fr+offset)*si).astype(int)
    valid=(candidates & (xi>=0)&(yi>=0)&(xo>=0)&(yo>=0)&
           (xi<w)&(xo<w)&(yi<h)&(yo<h))
    if np.count_nonzero(valid)<25:
        return None
    contrast=np.zeros(len(theta),dtype=np.float32)
    contrast[valid]=(img[yi[valid],xi[valid]].astype(np.float32)-
                     img[yo[valid],xo[valid]].astype(np.float32))
    selected=valid & (contrast>5.0)
    if np.count_nonzero(selected)<22:
        return None
    confidence=float(np.median(contrast[selected]))
    if confidence<8.5:
        return None
    return fx/scale, fy/scale, confidence, selected


def measure_locked_bright_limb(frame, circle, search_radius=16):
    """Fixed-radius center estimate from the *outer* illuminated lunar limb.

    Fallback for an approved/locked geometry when a dark Earthshine limb is
    invisible. The bright arc is determined using clipped or near-bright pixels,
    then measured in a narrow radial band at the known locked radius. This is
    NOT a full circle or terminator re-fit, and the saturated interior is never
    used as a contour. Return None instead of a guessed center if no coherent
    outer-rim transition is present.

    Returns (x, y, confidence, 240-angle mask), matching the dark-limb API.
    """
    if frame is None or frame.ndim != 2:
        return None
    x, y, r0 = map(float, circle)
    if not np.isfinite([x, y, r0]).all() or r0 < 30:
        return None
    h0, w0 = frame.shape
    scale = min(1.0, 900.0 / max(h0, w0))
    if scale < 1:
        im = cv2.resize(frame, (max(1, round(w0*scale)), max(1, round(h0*scale))),
                        interpolation=cv2.INTER_AREA)
    else:
        im = frame
    h, w = im.shape
    x0, y0, r = x*scale, y*scale, r0*scale
    if r < 20:
        return None
    # Direction is inferred from the bright half, but it cannot determine the
    # center itself. Non-saturated frames can still use a high-quantile mask.
    bright_dark = _saturated_bright_dark_angles(im, x0, y0)
    if bright_dark is not None:
        bright_dir = bright_dark[0]
    else:
        stride = max(1, max(im.shape)//300)
        sub = im[::stride, ::stride]
        high = max(25.0, float(np.percentile(sub, 93)))
        yy, xx = np.where(sub >= high)
        if len(xx) < max(30, int(0.002*sub.size)):
            return None
        bright_dir = float(np.arctan2(float(yy.mean()*stride)-y0,
                                      float(xx.mean()*stride)-x0))

    theta = (bright_dir + np.linspace(-1.06, 1.06, 101)).astype(np.float32)
    ct, st = np.cos(theta), np.sin(theta)
    smooth = cv2.GaussianBlur(im, (5, 5), 1.0).astype(np.float32)
    # Samples straddle the known lunar radius, leaving the saturated center
    # untouched and limiting the influence of the broad scattered-light halo.
    gap = max(4.5, min(15.0, .023*r))
    control_offset = max(12.0, .055*r)

    def sample(centers, radial_offset=0.0):
        centers = np.asarray(centers, np.float32).reshape(-1, 2)
        xx = centers[:, 0, None]
        yy = centers[:, 1, None]
        ri = r-gap+radial_offset
        ro = r+gap+radial_offset
        xi = np.rint(xx+ri*ct).astype(np.int32)
        yi = np.rint(yy+ri*st).astype(np.int32)
        xo = np.rint(xx+ro*ct).astype(np.int32)
        yo = np.rint(yy+ro*st).astype(np.int32)
        valid = ((xi>=2)&(xo>=2)&(yi>=2)&(yo>=2)&
                 (xi<w-2)&(xo<w-2)&(yi<h-2)&(yo<h-2))
        edge = (smooth[np.clip(yi,0,h-1),np.clip(xi,0,w-1)] -
                smooth[np.clip(yo,0,h-1),np.clip(xo,0,w-1)])
        edge[~valid] = 0.0
        return edge, valid

    def rank(centers):
        best = None
        for chunk in np.array_split(np.asarray(centers,np.float32).reshape(-1,2),
                                    max(1, int(np.ceil(len(centers)/160)))):
            e, valid = sample(chunk)
            nv = valid.sum(axis=1)
            positive = (e>max(8.0, .035*255)) & valid
            ns = positive.sum(axis=1)
            # Require a coherent illuminated arc, not just a few dazzling
            # peaks or a single horn. All scores are computed from the rim.
            ok = (nv>=42) & (ns>=np.maximum(30, np.ceil(.48*nv)))
            if not np.any(ok):
                continue
            clipped = np.clip(e, 0, 150)
            score = clipped.sum(axis=1)/np.maximum(nv,1) + .11*ns
            # The position is a refinement of a manually validated circle,
            # never a search for an unrelated bright feature.
            score -= .10*np.hypot(chunk[:,0]-x0, chunk[:,1]-y0)
            score[~ok] = -np.inf
            i = int(np.argmax(score))
            if np.isfinite(score[i]):
                candidate = (float(score[i]),float(chunk[i,0]),float(chunk[i,1]))
                if best is None or candidate[0]>best[0]:
                    best = candidate
        return best

    extent = int(round(search_radius*scale))
    stride = 3 if extent >= 9 else 2
    g = np.arange(-extent, extent+1, stride, dtype=np.float32)
    if len(g) == 0: g = np.array([0.0], dtype=np.float32)
    gx, gy = np.meshgrid(g, g)
    best = rank(np.column_stack((x0+gx.ravel(),y0+gy.ravel())))
    if best is None:
        return None
    _, bx, by = best
    fx, fy = np.meshgrid(np.arange(-2,3,dtype=np.float32),
                         np.arange(-2,3,dtype=np.float32))
    refinement = rank(np.column_stack((bx+fx.ravel(), by+fy.ravel())))
    if refinement is not None and refinement[0] > best[0]:
        best = refinement
    _, bx, by = best
    e, valid = sample([(bx, by)])
    edge = e[0]; v = valid[0]
    if v.sum()<42:
        return None
    supporting = v & (edge>9.0)
    if supporting.sum()<max(30,int(.48*v.sum())):
        return None
    # Contrast must be centered near the *expected rim*. An outward bloom
    # gradient alone is not sufficient evidence of the physical limb.
    controls = []
    for offset in (-control_offset, control_offset):
        ce, cv = sample([(bx,by)], radial_offset=offset)
        if cv[0].sum()>30:
            controls.append(float(np.median(np.maximum(ce[0,cv[0]],0))))
    limb_strength = float(np.median(edge[supporting]))
    if limb_strength < 10.0 or (len(controls)==2 and
                                 limb_strength < 1.12*min(controls)):
        return None
    # Arc support must extend across much of the bright hemisphere.
    locations = np.flatnonzero(supporting)
    if len(locations)<30 or theta[locations[-1]]-theta[locations[0]] < .85:
        return None
    mask_theta = np.linspace(0,2*np.pi,240,endpoint=False)
    delta = np.arctan2(np.sin(mask_theta-bright_dir),np.cos(mask_theta-bright_dir))
    mask = np.abs(delta)<1.06
    return bx/scale, by/scale, limb_strength, mask
