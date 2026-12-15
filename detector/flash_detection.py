# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Conservative, experimental lunar flash event monitoring.

Frame acquisition never waits for this worker. This is a candidate generator, not
validated impact confirmation. Events contain the raw native-depth pixel frames.
"""
from __future__ import annotations

import collections
import concurrent.futures
import datetime as dt
import json
import math
import pathlib
import queue
import threading
import time
import uuid

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal
from moon_detection import validate_search_boundary


def search_mask(shape, detection, gray=None, horn_guard=0.085, limb_guard=0.018,
                spot_guard=True):
    """Build a conservative *cached* lunar flash region with OpenCV raster ops.

    Avoid full-image arctan2/hypot fields; use filled polygons and bounded horn
    sectors. The geometry is validated before any mask becomes usable.
    """
    def _exclude_compact_spots(region, gray, r):
        """Remove small, static bright spots from the search region (in place).

        Sunlit peaks beyond the terminator, hot pixels and stars behind thin
        cloud are not connected to the day side, so the footprint guard above
        keeps them.  Under seeing they twinkle and are a classic source of false
        triggers.  A white top-hat isolates features smaller than ~2.5% R; each
        is excluded with a small guard ring.  If spots would remove a large part
        of the region the image is treated as texture/noise and left alone.
        """
        ys, xs = np.nonzero(region)
        if xs.size < 150:
            return
        x0, x1 = max(0, xs.min() - 8), min(gray.shape[1], xs.max() + 9)
        y0, y1 = max(0, ys.min() - 8), min(gray.shape[0], ys.max() + 9)
        sub = gray[y0:y1, x0:x1]
        size = int(np.clip(2 * round(0.0125 * r) + 1, 5, 21))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        tophat = cv2.morphologyEx(sub, cv2.MORPH_TOPHAT, kernel)
        inside = region[y0:y1, x0:x1] > 0
        vals = tophat[inside]
        if vals.size < 100:
            return
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals.astype(np.float32) - med))) * 1.4826 + 0.5
        level = max(10.0, med + 6.0 * mad)
        spots = np.uint8((tophat > level) & inside) * 255
        if cv2.countNonZero(spots) == 0 or cv2.countNonZero(spots) > 0.02 * vals.size:
            return
        ring = max(3, 2 * int(round(0.006 * r)) + 1)
        spots = cv2.dilate(spots, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring, ring)))
        sub_region = region[y0:y1, x0:x1]
        sub_region[spots > 0] = 0

    h, w = shape
    if (not detection or detection.get('stale') or
            len(detection.get('terminator', [])) < 8 or gray is None):
        return None
    if not validate_search_boundary(detection['circle'], detection['terminator']):
        return None
    cx, cy, r = map(float, detection['circle'])
    arc = np.asarray(detection['terminator'], np.float32)
    if r <= 15 or len(arc) < 8:
        return None
    ends = arc[[0, -1]]
    a0, a1 = np.arctan2(ends[:, 1]-cy, ends[:, 0]-cx)
    disk = np.zeros((h, w), np.uint8)
    cv2.circle(disk, (round(cx), round(cy)), max(1,round(r*(1-limb_guard))), 255, -1)
    candidates = []
    for sweep in ((a1-a0) % (2*np.pi), -((a0-a1) % (2*np.pi))):
        angles = a0 + np.linspace(0., sweep, max(90, int(r*abs(sweep)/3)))
        outer = np.column_stack((cx + r*np.cos(angles), cy + r*np.sin(angles)))
        poly = np.vstack((arc, outer[::-1])).round().astype(np.int32)
        region = np.zeros((h, w), np.uint8)
        cv2.fillPoly(region, [poly], 255)
        cv2.bitwise_and(region, disk, dst=region)
        candidates.append(region)
    # Median selection is sampled to avoid sorting ~million pixels.
    samples = gray[::5, ::5]
    medians = []
    for region in candidates:
        vals = samples[region[::5, ::5] > 0]
        medians.append(float(np.median(vals)) if vals.size else float('inf'))
    region = candidates[int(np.argmin(medians))]
    if not np.any(region):
        return None
    # Mask guard independently follows the ACTUAL illuminated footprint at
    # monitoring exposure. v3.19 only considered pixels >=205, which missed
    # moderate-brightness lunar terrain and scattered light on the dark side.
    # This conservative, image-adaptive low threshold excludes the CONNECTED
    # lit region, including a few pixels of blooming/seeing around its edge.
    # v3.28: statistics from a sparse sample of the disk bounding box instead
    # of a full-frame distance field + percentile over every disk pixel.
    bx0, by0 = max(0, int(cx - r)), max(0, int(cy - r))
    bx1, by1 = min(w, int(cx + r) + 1), min(h, int(cy + r) + 1)
    if bx1 - bx0 < 4 or by1 - by0 < 4:
        return None
    step = max(1, int(round(r / 160)))
    sy, sx = np.mgrid[by0:by1:step, bx0:bx1:step]
    inside = (sx - cx) ** 2 + (sy - cy) ** 2 < (.97 * r) ** 2
    samples = gray[sy[inside], sx[inside]]
    if samples.size < 100:
        return None
    low, high = np.percentile(samples, [5, 95])
    if high-low < 18:
        # No reliably discernible dark-side/bright-side contrast.
        return None
    bright_cut = int(np.clip(low+max(12.,.12*(high-low)),15,150))
    bright = cv2.compare(gray, bright_cut, cv2.CMP_GE)
    ncomp, labels, stats, _ = cv2.connectedComponentsWithStats(bright, 8)
    if ncomp > 1:
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[k,cv2.CC_STAT_AREA] > 0.005 * (np.pi*r*r):
            connected = np.uint8(labels == k) * 255
            guard = max(3, 2*int(round(0.023*r))+1)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(guard,guard))
            expanded = cv2.dilate(connected,kernel)
            cv2.bitwise_and(region, cv2.bitwise_not(expanded), dst=region)
    if spot_guard:
        _exclude_compact_spots(region, gray, r)
    # Horn exclusion, using simple vector polygons; no full-frame trigonometry.
    horn_radius = max(4, int(r*horn_guard))
    for x, y in ends:
        angle = float(np.arctan2(y-cy, x-cx))
        t = np.linspace(angle-0.14, angle+0.14, 16)
        poly = np.vstack((
            [cx+0.68*r*np.cos(t[0]), cy+0.68*r*np.sin(t[0])],
            np.column_stack((cx + 1.03*r*np.cos(t), cy + 1.03*r*np.sin(t))),
            [cx+0.68*r*np.cos(t[-1]), cy+0.68*r*np.sin(t[-1])]
        )).round().astype(np.int32)
        cv2.fillPoly(region, [poly], 0)
        cv2.circle(region,(round(float(x)),round(float(y))),horn_radius,0,-1)
    if cv2.countNonZero(region) < 150:
        return None
    return region  # uint8, 0/255: valid OpenCV mask


def make_packet(data, width, height, raw16, adc_depth, stamp, sequence, snapshot, frame_meta=None):
    """Full-rate camera packet (see DEVELOPER_GUIDE, 'packet contract').

    ``data`` may be ``bytes``/``bytearray`` or a 1-D uint8 NumPy buffer that
    the producer will never write to again (v3.28 avoids one full-frame copy
    per frame by handing over the freshly filled SDK buffer itself).
    ``frame_meta`` (item 8, optional): this frame's own camera data, such as
    ``{'gps': {...}}`` from a QHY174M-GPS; ``snapshot`` is shared between frames.
    """
    return (data, int(width), int(height), bool(raw16), int(adc_depth),
            float(stamp), int(sequence), snapshot, frame_meta)


def _packet_nbytes(packet):
    data = packet[0]
    return int(data.nbytes) if hasattr(data, 'nbytes') else len(data)


def _pool(image, factor):
    """Exact factor x factor block maximum (keeps compact flashes)."""
    if factor <= 1:
        return image
    pooled = cv2.dilate(image, np.ones((factor, factor), np.uint8), anchor=(0, 0),
                        borderType=cv2.BORDER_REPLICATE)
    return np.ascontiguousarray(pooled[::factor, ::factor])


def raw16_full_scale(pixels, adc_depth):
    """Full-scale value of a RAW16 frame: 2**adc-1 (right-aligned) or 65535.

    Some SDKs store an N-bit ADC value in the TOP bits of the 16-bit word
    (low bits always zero); others right-align it.  Earlier versions assumed
    right-alignment, which saturates almost every pixel if the data are
    MSB-aligned.  Decide from the data: noisy right-aligned values cannot
    have all low bits zero over thousands of pixels.  Returns None when the
    sample is undecidable (e.g. an all-zero frame).
    """
    adc = min(16, max(8, int(adc_depth)))
    if adc >= 16:
        return 65535
    flat = np.asarray(pixels).reshape(-1)
    sample = flat[::max(1, flat.size // 20000)]
    nonzero = sample[sample > 0]
    if nonzero.size < 200:
        return None
    low = (1 << (16 - adc)) - 1
    if not np.any(nonzero & low):
        # Low bits never set: MSB-aligned, but only certain once values
        # exceed the right-aligned range; otherwise keep deciding later.
        return 65535 if int(sample.max()) > (1 << adc) - 1 else None
    return (1 << adc) - 1


def _preview_for_analysis(image, factor, raw16, adc_depth, full_scale=None):
    """Max-filter then subsample to retain compact flashes at modest CPU cost."""
    gray = _pool(image, factor)
    if raw16:
        scale = full_scale if full_scale else max(255, 2**int(adc_depth)-1)
        return cv2.convertScaleAbs(gray, alpha=255.0/scale)
    return gray


def _sample_noise(gray, baseline_u8, mask, step=6):
    """Fast robust estimate from sparse in-mask signed residuals."""
    current = gray[::step, ::step].astype(np.int16)
    old = baseline_u8[::step, ::step].astype(np.int16)
    valid = mask[::step, ::step] > 0
    residual = (current - old)[valid]
    if residual.size < 20:
        return 2.0, 0.0
    offset = float(np.median(residual))
    noise = float(np.median(np.abs(residual-offset))*1.4826+1.0)
    return noise, offset


def _measure_streak(diff, x, y, noise, min_length=6.0):
    """Orientation and length of an elongated transient at (x, y) in ``diff``
    (frame minus clean background, float).  Returns (angle_rad, length_px)
    or None when the footprint is compact (point-like)."""
    h, w = diff.shape
    xi, yi = int(round(x)), int(round(y))
    if not (0 <= xi < w and 0 <= yi < h):
        return None
    sm = cv2.GaussianBlur(diff, (0, 0), 1.0)
    y0, y1 = max(0, yi - 4), min(h, yi + 5)
    x0, x1 = max(0, xi - 4), min(w, xi + 5)
    peak = float(sm[y0:y1, x0:x1].max())
    if peak <= 3 * noise:
        return None
    binary = (sm > max(3.0 * noise, 0.35 * peak)).astype(np.uint8)
    count, labels = cv2.connectedComponents(binary, connectivity=8)
    py, px = np.unravel_index(np.argmax(sm[y0:y1, x0:x1]), (y1 - y0, x1 - x0))
    label = labels[y0 + py, x0 + px]
    if label == 0:
        return None
    ys, xs = np.nonzero(labels == label)
    if len(xs) < 4:
        return None
    cov = np.cov(np.vstack((xs, ys)).astype(float))
    evals, evecs = np.linalg.eigh(cov)
    length = math.sqrt(12.0 * max(evals[-1], 0.0))     # uniform segment: var = L^2 / 12
    width = math.sqrt(12.0 * max(evals[0], 0.0))
    if length < min_length or length < 2.5 * max(width, 1.0):
        return None
    vx, vy = evecs[:, -1]
    return math.atan2(vy, vx), length


def streak_track_evidence(images, trigger_index, xy, search_frames=4, snr=5.0, min_matches=3):
    """Is an elongated single-frame transient really a fast satellite?

    A satellite that crosses many pixels during one exposure is a streak in
    EVERY frame, displaced along its own axis by a constant step per frame.
    A cosmic-ray or hot-pixel hit is a single frame.  Works on native
    frames, independent of the dark-side search mask (the satellite is
    usually in the sky before it crosses the limb), with a line-matched
    filter so that faint streaks are found in the neighbouring frames.

    ``images`` are 2-D native frames, ``trigger_index`` the trigger frame and
    ``xy`` the native trigger position.  Returns None when the transient is not
    an elongated streak, else a dict with ``satellite`` (bool), velocity
    (native px/frame), streak angle/length and the matched detections.
    """
    if not (0 <= trigger_index < len(images)) or len(images) < 3:
        return None
    h, w = images[trigger_index].shape
    x, y = float(xy[0]), float(xy[1])
    # stage 1: streak shape in the trigger frame against a local background
    r0 = 48
    ax0, ax1 = max(0, int(x) - r0), min(w, int(x) + r0 + 1)
    ay0, ay1 = max(0, int(y) - r0), min(h, int(y) + r0 + 1)
    stack = np.stack([im[ay0:ay1, ax0:ax1] for im in images]).astype(np.float32)
    bg = np.median(stack, axis=0)
    d0 = stack[trigger_index] - bg
    noise0 = 1.4826 * float(np.median(np.abs(d0 - np.median(d0)))) + 0.5
    shape = _measure_streak(d0, x - ax0, y - ay0, noise0)
    if shape is None:
        return None
    angle, length = shape
    ux, uy = math.cos(angle), math.sin(angle)
    # stage 2: matched search in neighbouring frames along the streak axis
    half = int(min(600, max(100, 7 * length + 40)))
    bx0, bx1 = max(0, int(x) - half), min(w, int(x) + half + 1)
    by0, by1 = max(0, int(y) - half), min(h, int(y) + half + 1)
    stack = np.stack([im[by0:by1, bx0:bx1] for im in images]).astype(np.float32)
    bg = np.median(stack, axis=0)
    L = max(5, int(round(length)))
    kernel = np.zeros((L + 2, L + 2), np.float32)
    c = (L + 1) / 2.0
    cv2.line(kernel, (int(round(c - ux * (L - 1) / 2)), int(round(c - uy * (L - 1) / 2))),
             (int(round(c + ux * (L - 1) / 2)), int(round(c + uy * (L - 1) / 2))), 1.0, 1)
    kernel /= max(kernel.sum(), 1.0)
    tx, ty = x - bx0, y - by0
    perp_tol = max(4.0, 0.25 * length)
    detections = []
    for j in range(max(0, trigger_index - search_frames),
                   min(len(images), trigger_index + search_frames + 1)):
        if j == trigger_index:
            continue
        d = cv2.GaussianBlur(stack[j] - bg, (0, 0), 1.0)
        f = cv2.filter2D(d, -1, kernel)
        noise = 1.4826 * float(np.median(np.abs(f - np.median(f)))) + 0.05
        binary = (f > snr * noise).astype(np.uint8)
        count, labels, stats, cents = cv2.connectedComponentsWithStats(binary, 8)
        best = None
        for k in range(1, count):
            cx, cy = cents[k]
            dx, dy = cx - tx, cy - ty
            along = dx * ux + dy * uy
            perp = abs(-dx * uy + dy * ux)
            if perp > perp_tol or abs(along) < max(3.0, 0.5 * length):
                continue
            response = float(f[labels == k].max()) / noise
            if best is None or response > best[3]:
                best = (j - trigger_index, along, perp, response, float(cx + bx0), float(cy + by0))
        if best is not None:
            detections.append(best)
    result = dict(satellite=False, streak_angle_deg=round(math.degrees(angle) % 180.0, 1),
                  streak_length_px=round(length, 1),
                  detections=[dict(frame_offset=d[0], along_px=round(d[1], 1),
                                   snr=round(d[3], 1)) for d in detections])
    if len(detections) < 2:
        return result
    steps = np.array([d[1] / d[0] for d in detections])
    step = float(np.median(steps))
    consistent = [d for d, st in zip(detections, steps)
                  if abs(st - step) <= max(3.0, 0.2 * abs(step))]
    # A streak cannot be much longer than the motion during one frame
    # interval (exposure <= frame interval), allowing for the PSF.
    plausible = abs(step) >= 3.0 and length <= 1.3 * abs(step) + 8.0
    if len(consistent) >= min_matches and plausible:
        result.update(satellite=True, velocity_native=(round(step * ux, 2), round(step * uy, 2)),
                      speed_native_px_per_frame=round(abs(step), 1),
                      matched_frames=len(consistent))
    return result


def _decode(packet):
    data, width, height, raw16, adc_depth, stamp, seq = packet[:7]
    dtype = np.uint16 if raw16 else np.uint8
    return np.frombuffer(data, dtype=dtype).reshape(height, width)


def _frame_gps(packet):
    """The GPS block of a packet's per-frame camera data, or None."""
    meta = packet[8] if len(packet) > 8 else None
    gps = meta.get('gps') if isinstance(meta, dict) else None
    return gps if isinstance(gps, dict) else None


def _write_event(outdir, frames, category, details, roi, adc_depth):
    trigger_seq = details.get('trigger_sequence')
    trigger_index = next((i for i, fr in enumerate(frames) if fr[6] == trigger_seq), len(frames)//2)
    when = dt.datetime.fromtimestamp(frames[trigger_index][5], tz=dt.timezone.utc)
    name = when.strftime('%Y%m%dT%H%M%S_%fZ') + '_' + uuid.uuid4().hex[:6]
    folder = pathlib.Path(outdir) / category / name
    folder.mkdir(parents=True, exist_ok=False)
    # Camera metadata comes from the actual trigger frame, not from the last
    # frame of the event or the camera's current state at save time.
    trigger_packet = frames[trigger_index]
    camera_settings = dict(trigger_packet[7]) if len(trigger_packet) > 7 and trigger_packet[7] is not None else {}
    meta = dict(category=category, **details,
                roi=list(roi), camera_adc_depth=adc_depth,
                camera_at_trigger=camera_settings,
                trigger_host_utc=when.isoformat(),
                frame_count=len(frames),
                timestamp_note='Host arrival timestamps, NOT guaranteed camera exposure UTC',
                temperature_note='Sensor temperature is the most recent SDK telemetry sample, not an exact trigger-instant measurement.',
                frames=[])
    trigger_gps = _frame_gps(trigger_packet)
    if trigger_gps is not None:
        # Camera GPS time stamps (QHY174M-GPS): exposure start/end latched by the
        # camera's GPS, per frame in frames[].gps. Trust them only when locked.
        meta['trigger_gps'] = {k: trigger_gps.get(k) for k in
                               ('start_utc', 'end_utc', 'exposure_us', 'state', 'locked', 'sequence')}
        meta['timestamp_note'] = ('frames[].utc: host arrival times, NOT camera exposure UTC. '
                                  'frames[].gps: exposure start/end from the camera GPS '
                                  '(use only when gps.locked is true).')
    for i, packet in enumerate(frames):
        pixels = _decode(packet)
        filename = f'{i:03d}_frame_{packet[6]:09d}.png'
        if not cv2.imwrite(str(folder/filename), pixels, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise IOError(f'Could not save {filename}')
        entry = dict(file=filename, utc=dt.datetime.fromtimestamp(
            packet[5], tz=dt.timezone.utc).isoformat(), seq=packet[6])
        gps = _frame_gps(packet)
        if gps is not None:
            entry['gps'] = {k: v for k, v in gps.items() if not k.endswith('_unix')}
        meta['frames'].append(entry)
    # A separate 8-bit RGB quick-look PNG, leaving all native-depth frames intact.
    # Store trigger location in full camera-ROI pixel coordinates.
    trigger = _decode(frames[trigger_index])
    if trigger.dtype == np.uint16:
        maximum = raw16_full_scale(trigger, adc_depth) or max(255, (1 << min(16,max(8,int(adc_depth)))) - 1)
        display = np.clip(trigger.astype(np.float32) * (255. / maximum),0,255).astype(np.uint8)
    else:
        display = trigger
    quicklook = cv2.cvtColor(display, cv2.COLOR_GRAY2BGR)
    x, y = map(int, map(round, details['trigger_xy_native']))
    height, width = display.shape
    x = max(0,min(width-1,x))
    y = max(0,min(height-1,y))
    # Visible ring + crosshair. Keep the central few pixels unobscured.
    radius = max(12, int(round(min(width,height)*.018)))
    cv2.circle(quicklook, (x,y), radius, (0,255,255), max(2,round(radius/12)))
    cv2.line(quicklook, (max(0,x-2*radius),y), (max(0,x-radius-4),y), (0,255,255),2)
    cv2.line(quicklook, (min(width-1,x+radius+4),y), (min(width-1,x+2*radius),y), (0,255,255),2)
    cv2.line(quicklook, (x,max(0,y-2*radius)), (x,max(0,y-radius-4)), (0,255,255),2)
    cv2.line(quicklook, (x,min(height-1,y+radius+4)), (x,min(height-1,y+2*radius)), (0,255,255),2)
    caption = f"{category}  x={x} y={y}  frame={frames[trigger_index][6]}"
    cv2.putText(quicklook, caption, (10, max(28, min(height-12,35))),
                cv2.FONT_HERSHEY_SIMPLEX, .65, (0,0,0), 4, cv2.LINE_AA)
    cv2.putText(quicklook, caption, (10, max(28, min(height-12,35))),
                cv2.FONT_HERSHEY_SIMPLEX, .65, (0,255,255), 2, cv2.LINE_AA)
    marker_name = 'TRIGGER_MARKED.png'
    if not cv2.imwrite(str(folder/marker_name), quicklook, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise IOError('Could not save annotated trigger frame')
    meta['marked_trigger_png'] = marker_name
    meta['trigger_frame_index'] = trigger_index
    (folder/'event.json').write_text(json.dumps(meta, indent=2))
    return str(folder)


class FlashWorker(QThread):
    event_saved = Signal(str, str)
    message = Signal(str)
    counters = Signal(int, int, int, int, int, float, int)  # events, processed, evaluated, drops, queued, analysis fps, received

    def __init__(self):
        super().__init__()
        self.q = queue.Queue(maxsize=12)
        self.lock = threading.Lock()
        self.enabled = False
        self.roi = None
        self.detection = None
        self.after_before = 10
        self.threshold = 8.0
        self.output = 'lunar_events'
        self.dropped = 0
        self.received = 0
        self.processed = 0
        self.evaluated = 0
        self.events = 0
        self.max_buffer_bytes = 900_000_000
        self.save_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix='event-png')
        self.pending_saves = []
        # v3.28: several events may wait for the (sequential) PNG writer as
        # long as the frames they pin stay within this RAM budget. v3.27
        # dropped ANY event that completed while one save was still running.
        self.max_pending_save_bytes = 400_000_000
        self._pending_bytes = {}
        self.session_id = 0

    def configure(self, enabled=None, n=None, threshold=None, outdir=None, roi=None, detection='unchanged', restart=False):
        with self.lock:
            if enabled is not None:
                self.enabled = bool(enabled)
            if n is not None:
                self.after_before = max(1, min(100, int(n)))
            if threshold is not None:
                self.threshold = float(threshold)
            if outdir is not None:
                self.output = str(outdir)
            if roi is not None and tuple(roi) != self.roi:
                self.roi = tuple(roi)
                self.session_id += 1
            if detection != 'unchanged':
                self.detection = detection
            if restart:
                self.session_id += 1

    def submit(self, packet, roi):
        if not self.enabled:
            return
        # Received includes both accepted and rejected incoming frames.
        # Queue-full means an analysis drop, not necessarily an ASI SDK drop.
        with self.lock:
            self.received += 1
        try:
            self.q.put_nowait((packet, tuple(roi)))
        except queue.Full:
            with self.lock:
                self.dropped += 1

    # ------------------------------------------------------------------
    # v3.28 analysis loop
    #
    # Per-frame work is restricted to a padded bounding box ("window") of the
    # validated search mask, so the cost scales with the searched dark-side
    # area instead of the full ROI.  Without a valid mask no pixel work is
    # done at all (history/counters only).  The mask is reused by integer
    # translation while only the locked Moon centre moves.
    # ------------------------------------------------------------------
    MASK_MAX_AGE_S = 20.0

    @staticmethod
    def _geometry_keys(detection, factor, session):
        """(shape_key, centre) or (None, None) for unusable geometry."""
        if not (detection and detection.get('terminator') and not detection.get('stale')):
            return None, None
        cx, cy, r = map(float, detection['circle'])
        term = detection['terminator']
        sub = term[::max(1, len(term) // 12)]
        shape = (round(r / (2 * factor)),
                 tuple((round((x - cx) / (3 * factor)), round((y - cy) / (3 * factor))) for x, y in sub),
                 factor, session)
        return shape, (cx / factor, cy / factor)

    def run(self):
        history = collections.deque()
        baseline = None
        warmup = 0
        active = None
        last_trigger = -100000
        cached_mask = None          # full analysis-frame mask (uint8 0/255)
        mask_shape_key = None
        mask_centre = None          # analysis coords of the circle centre used
        mask_built_at = 0.0
        window = None               # (x0, y0, x1, y1) analysis coords
        window_mask = None          # cached_mask cropped to window (contiguous)
        current_session = None
        frame_counter = 0
        last_seq = None
        raw16_scale = None          # decided once per session from the data
        recent_tracks = collections.deque(maxlen=8)   # moving objects seen recently
        fps_tick = time.monotonic()
        fps_processed = 0
        measured_fps = 0.0

        def report(force=False):
            nonlocal fps_tick, fps_processed, measured_fps
            now = time.monotonic()
            elapsed = now-fps_tick
            if elapsed >= 1.0:
                measured_fps = fps_processed/elapsed
                fps_tick, fps_processed = now, 0
                force = True
            if force:
                with self.lock:
                    received, dropped, processed, evaluated = (
                        self.received, self.dropped, self.processed, self.evaluated)
                self.counters.emit(self.events, processed, evaluated,
                                   dropped, self.q.qsize(), measured_fps, received)

        def set_window(mask, pad):
            nonlocal window, window_mask, baseline, warmup
            x, y, ww, hh = cv2.boundingRect(mask)
            mh, mw = mask.shape
            if window is None or not (x >= window[0] and y >= window[1] and
                                      x + ww <= window[2] and y + hh <= window[3]):
                # The baseline only exists inside the window: a new window
                # needs a fresh (short) warm-up.  The padding lets small
                # locked-centre drifts reuse the current window.
                window = (max(0, x - pad), max(0, y - pad),
                          min(mw, x + ww + pad), min(mh, y + hh + pad))
                baseline = None
                warmup = 0
            window_mask = np.ascontiguousarray(mask[window[1]:window[3], window[0]:window[2]])

        try:
            while not self.isInterruptionRequested():
                try:
                    packet, packet_roi = self.q.get(timeout=.15)
                except queue.Empty:
                    report()
                    continue
                with self.lock:
                    enabled, roi, detection = self.enabled, self.roi, self.detection
                    n, sigma, outdir, session = (self.after_before, self.threshold,
                                                 self.output, self.session_id)
                if not enabled or roi != packet_roi:
                    report()
                    continue
                if current_session != session:
                    current_session = session
                    history.clear(); baseline = None; warmup = 0; active = None
                    cached_mask = None; mask_shape_key = None; mask_centre = None
                    window = None; window_mask = None; raw16_scale = None
                    recent_tracks.clear()
                    last_trigger = -100000; frame_counter = 0; last_seq = None
                frame_counter += 1
                image = _decode(packet)
                h, w = image.shape
                if packet[3] and raw16_scale is None:
                    raw16_scale = raw16_full_scale(image, packet[4])
                # 1050px max analysis dimension; native frames stay in history.
                factor = max(1, math.ceil(max(w, h)/1050))
                ah, aw = -(-h // factor), -(-w // factor)
                now = time.monotonic()
                # ---- geometry / mask maintenance (deferred during an event)
                if active is None:
                    shape_key, centre = self._geometry_keys(detection, factor, session)
                    if shape_key is None:
                        cached_mask = None; mask_shape_key = None; window = None; window_mask = None
                    else:
                        r_a = float(detection['circle'][2]) / factor
                        rebuild = (cached_mask is None or shape_key != mask_shape_key or
                                   now - mask_built_at > self.MASK_MAX_AGE_S)
                        if not rebuild:
                            dx = int(round(centre[0] - mask_centre[0]))
                            dy = int(round(centre[1] - mask_centre[1]))
                            if abs(dx) + abs(dy) > 0.10 * r_a:
                                rebuild = True
                            elif dx or dy:
                                # Locked geometry moves rigidly with the Moon.
                                M = np.float32([[1, 0, dx], [0, 1, dy]])
                                cached_mask = cv2.warpAffine(cached_mask, M, (aw, ah),
                                                             flags=cv2.INTER_NEAREST,
                                                             borderValue=0)
                                mask_centre = (mask_centre[0] + dx, mask_centre[1] + dy)
                                if cv2.countNonZero(cached_mask) < 150:
                                    cached_mask = None; window = None; window_mask = None
                                else:
                                    set_window(cached_mask, max(8, int(0.04 * r_a)))
                        if rebuild:
                            full_gray = _preview_for_analysis(image, factor, packet[3], packet[4], raw16_scale)
                            ds = dict(detection)
                            ds['circle'] = tuple(v/factor for v in detection['circle'])
                            ds['terminator'] = [(x/factor, y/factor) for x, y in detection['terminator']]
                            cached_mask = search_mask(full_gray.shape, ds, full_gray)
                            mask_shape_key = shape_key
                            mask_centre = centre
                            mask_built_at = now
                            if cached_mask is None:
                                window = None; window_mask = None
                            else:
                                set_window(cached_mask, max(8, int(0.04 * r_a)))
                last_seq = packet[6]
                if active is not None:
                    active['frames'].append(packet)
                    active['post'] += 1
                if window is not None and window_mask is not None:
                    x0, y0, x1, y1 = window
                    crop = image[y0*factor:min(h, y1*factor), x0*factor:min(w, x1*factor)]
                    gray = _preview_for_analysis(crop, factor, packet[3], packet[4], raw16_scale)
                    if gray.shape != window_mask.shape:   # defensive: frame/ROI mismatch
                        gray = gray[:window_mask.shape[0], :window_mask.shape[1]]
                    if baseline is None or baseline.shape != gray.shape:
                        baseline = gray.astype(np.float32)
                        warmup = 0
                    base_u8 = cv2.convertScaleAbs(baseline)
                    if warmup >= 4:
                        with self.lock:
                            self.evaluated += 1
                        noise, offset = _sample_noise(gray, base_u8, window_mask)
                        threshold = max(15.0, sigma*noise)
                        difference = cv2.subtract(gray, base_u8)
                        threshold_u8 = max(0, min(255, int(round(threshold+max(0., offset)))))
                        candidate_binary = cv2.compare(difference, threshold_u8, cv2.CMP_GT)
                        cv2.bitwise_and(candidate_binary, window_mask, dst=candidate_binary)
                        if (active is None and frame_counter-last_trigger > n+3 and
                                cv2.countNonZero(candidate_binary) > 0):
                            count, lab, stats, centroids = cv2.connectedComponentsWithStats(candidate_binary, 8)
                            if count > 1:
                                choices = sorted(range(1, count), key=lambda k: stats[k, cv2.CC_STAT_AREA], reverse=True)
                                k = next((k for k in choices if 1 <= stats[k, cv2.CC_STAT_AREA] <= 90), None)
                                if k is not None:
                                    xw, yw = map(float, centroids[k]); area = int(stats[k, cv2.CC_STAT_AREA])
                                    x, y = xw + x0, yw + y0       # full analysis coordinates
                                    before = list(history)[-n:]
                                    contiguous = (len(before) == n and
                                        [p[6] for p in before] == list(range(packet[6]-n, packet[6])))
                                    if contiguous:
                                        # native centre of the pooled block
                                        xf = int(round(x*factor + (factor-1)/2))
                                        yf = int(round(y*factor + (factor-1)/2))
                                        rad = max(5, factor*3)
                                        px0, px1 = max(0, xf-rad), min(w, xf+rad+1)
                                        py0, py1 = max(0, yf-rad), min(h, yf+rad+1)
                                        patch = image[py0:py1, px0:px1].astype(np.float32)
                                        older = np.median(np.stack([_decode(pp)[py0:py1, px0:px1]
                                             for pp in before[-min(4, len(before)):]]), axis=0)
                                        peak_diff = np.maximum(0, patch-older)
                                        native_binary = peak_diff > max(14, 0.33*peak_diff.max())
                                        native_area = int(np.count_nonzero(native_binary))
                                        yc, xc = np.where(native_binary)
                                        if native_area >= 3:
                                            cov = np.cov(np.vstack((xc, yc)).astype(float))
                                            eigen = np.linalg.eigvalsh(cov)
                                            aspect = float(np.sqrt(max(eigen[-1], 0.01)/max(eigen[0], 0.01)))
                                        else:
                                            aspect = float('inf')
                                        # Does this lie on the extrapolated path of a
                                        # recently classified moving object?
                                        continuation = False
                                        for tr in recent_tracks:
                                            dt_f = frame_counter - tr['frame']
                                            if 0 < dt_f <= 3*n + 6:
                                                pxp = tr['pos'][0] + tr['vel'][0]*dt_f
                                                pyp = tr['pos'][1] + tr['vel'][1]*dt_f
                                                speed = math.hypot(*tr['vel'])
                                                if math.hypot(x-pxp, y-pyp) <= max(6.0, 1.5*speed):
                                                    continuation = True
                                        active = dict(frames=before+[packet], post=0,
                                            continuation=continuation, trigger_frame=frame_counter,
                                            native_area=native_area, native_aspect=aspect,
                                            loc=(x, y), area=area, factor=factor,
                                            native_xy=(x*factor + (factor-1)/2, y*factor + (factor-1)/2),
                                            snr=round(float(difference[lab == k].max()/max(1, noise)), 1),
                                            window=window, mask=window_mask.copy(),
                                            baseline=base_u8.copy(), following=[])
                                        last_trigger = frame_counter
                    if active is not None and active['post'] > 0 and active['window'] == window:
                        # Classify motion in a *local neighborhood*, not on the
                        # entire frame every post-trigger exposure.
                        px, py = active['loc']
                        lx, ly = px - x0, py - y0
                        radius = max(30, round(20/factor))
                        xa, xb = max(0, int(lx)-radius), min(gray.shape[1], int(lx)+radius+1)
                        ya, yb = max(0, int(ly)-radius), min(gray.shape[0], int(ly)+radius+1)
                        if xb > xa and yb > ya:
                            local_diff = cv2.subtract(gray[ya:yb, xa:xb], active['baseline'][ya:yb, xa:xb])
                            local = np.uint8(local_diff > max(15, sigma*2))*255
                            cv2.bitwise_and(local, active['mask'][ya:yb, xa:xb], dst=local)
                            count, labels, sts, centers = cv2.connectedComponentsWithStats(local, 8)
                            if count > 1:
                                options = [(math.hypot(centers[k][0]+xa-lx, centers[k][1]+ya-ly), k)
                                           for k in range(1, count) if sts[k, cv2.CC_STAT_AREA] < 90]
                                if options:
                                    dist, k = min(options)
                                    if dist < max(30, 20/factor):
                                        active['following'].append((float(centers[k][0]+xa+x0),
                                                                    float(centers[k][1]+ya+y0)))
                                        active.setdefault('following_frames', []).append(frame_counter)
                    # Limit upward baseline changes to suppress lasting single-frame
                    # transients; normal background/seeing shifts adapt over time.
                    capped = cv2.min(gray, cv2.add(base_u8, 12))
                    cv2.accumulateWeighted(capped, baseline, 0.20)
                    warmup += 1
                if active is not None and active['post'] >= n:
                    px, py = active['loc']
                    coords = active['following']
                    displacement = max((math.hypot(x-px, y-py) for x, y in coords), default=0.)
                    # v3.28: an elongated transient may be a FAST satellite
                    # (a streak in every frame).  Check the native event frames
                    # along the streak axis, independent of the search mask.
                    streak = None
                    if (not (len(coords) >= 2 and displacement > 3) and
                            not active.get('continuation') and
                            active['native_area'] >= 3 and active['native_aspect'] > 2.0):
                        try:
                            tidx = len(active['frames']) - active['post'] - 1
                            streak = streak_track_evidence(
                                [_decode(pp) for pp in active['frames']], tidx, active['native_xy'])
                        except Exception:
                            streak = None
                    if len(coords) >= 2 and displacement > 3:
                        category = 'likely_satellite'
                        frames_f = np.asarray([active['trigger_frame']] + active.get('following_frames', [])[:len(coords)], float)
                        pts = np.asarray([(px, py)] + coords[:len(frames_f)-1], float)
                        if len(frames_f) >= 2 and np.ptp(frames_f) > 0:
                            vx = float(np.polyfit(frames_f, pts[:, 0], 1)[0])
                            vy = float(np.polyfit(frames_f, pts[:, 1], 1)[0])
                            recent_tracks.append(dict(pos=tuple(pts[-1]), vel=(vx, vy),
                                                      frame=int(frames_f[-1])))
                    elif active.get('continuation'):
                        category = 'likely_satellite'
                    elif streak is not None and streak.get('satellite'):
                        category = 'likely_satellite'
                        f_a = float(active['factor'])
                        vx, vy = (v / f_a for v in streak['velocity_native'])
                        steps = active['post']
                        recent_tracks.append(dict(pos=(px + vx * steps, py + vy * steps),
                                                  vel=(vx, vy),
                                                  frame=int(active['trigger_frame'] + steps)))
                    elif active['native_area'] < 3 or active['native_aspect'] > 2.7:
                        category = 'likely_pixel_error'
                    else:
                        category = 'strong_candidate'
                    details = dict(peak_snr=active['snr'],
                        trigger_sequence=active['frames'][len(active['frames'])-n-1][6],
                        trigger_xy_native=[round(v, 2) for v in active['native_xy']],
                        trigger_xy_analysis=list(active['loc']), downsample_factor=active['factor'],
                        detected_area_analysis_px=active['area'],
                        detected_area_native_px=active['native_area'],
                        native_aspect_ratio=round(active['native_aspect'], 2) if math.isfinite(active['native_aspect']) else None,
                        motion_analysis_px=round(displacement, 2),
                        continues_recent_moving_track=bool(active.get('continuation')),
                        classification_note='Heuristic: requires human review; not confirmed impact')
                    if streak is not None:
                        details['streak'] = dict(
                            satellite=bool(streak.get('satellite')),
                            angle_deg=float(streak['streak_angle_deg']),
                            length_native_px=float(streak['streak_length_px']),
                            matched_neighbour_frames=int(streak.get('matched_frames', 0)),
                            velocity_native_px_per_frame=([float(v) for v in streak['velocity_native']]
                                                          if streak.get('velocity_native') else None))
                        if not streak.get('satellite'):
                            details['classification_note'] += (
                                '; single-frame streak (cosmic ray or meteor), not a moving satellite')
                    seqs = [pp[6] for pp in active['frames']]
                    details['consecutive_frames'] = (seqs == list(range(seqs[0], seqs[0]+len(seqs))))
                    details['analysis_frames_dropped_total'] = self.dropped
                    event_bytes = sum(_packet_nbytes(pp) for pp in active['frames'])
                    pending_bytes = sum(self._pending_bytes.get(id(fu), 0) for fu in self.pending_saves)
                    if self.pending_saves and pending_bytes + event_bytes > self.max_pending_save_bytes:
                        self.message.emit('Save backlog: event skipped to prevent RAM growth')
                    else:
                        future = self.save_pool.submit(_write_event, outdir, list(active['frames']),
                            category, details, roi, packet[4])
                        self.pending_saves.append(future)
                        self._pending_bytes[id(future)] = event_bytes
                        self.events += 1
                        report(force=True)
                    active = None
                # Build a bounded native frame history without repeatedly
                # scanning/summing all stored byte buffers.
                history.append(packet)
                while len(history) > n:
                    history.popleft()
                if len(history)*_packet_nbytes(packet) > self.max_buffer_bytes:
                    history.clear()  # do not silently produce incomplete pre-roll
                with self.lock:
                    self.processed += 1
                fps_processed += 1
                report()
                for future in self.pending_saves[:]:
                    if future.done():
                        self.pending_saves.remove(future)
                        self._pending_bytes.pop(id(future), None)
                        try:
                            self.event_saved.emit('Saved event', future.result())
                        except Exception as exc:
                            self.message.emit(f'Event save error: {exc}')
        finally:
            self.save_pool.shutdown(wait=False, cancel_futures=False)
