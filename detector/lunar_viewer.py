#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Lunar Flash Viewer: ZWO ASI or QHYCCD preview, camera ROI, RAW8/RAW16 and Moon overlay.

Requires: pip install numpy PySide6 zwoasi
ZWO: set ZWO_ASI_LIB=/path/to/libASICamera2.so if the SDK is not found.
QHY: set QHYCCD_LIB=/path/to/libqhyccd.so if the SDK is not found (qhy_camera.py).
"""
import argparse
import math
import os
import sys
import threading
import traceback
import time
import pathlib
import platform
import json
import datetime as dt
from flash_detection import FlashWorker, make_packet, raw16_full_scale

from moon_detection import (detect_moon, validate_search_boundary,
                            measure_locked_dark_limb, measure_locked_bright_limb)
from locked_limb_tracking import LockedLimbSelector
from lunar_registration import LunarTranslationTracker
from rim_relative_tracking import RelativeBrightRim
from trusted_center import TrustedCenterGuard
from boundary_tools import infer_dark_normal, shift_curve, regularize_automatic_boundary
from mount_backends import (EkosPulseBridge, ASCOMPulseBridge, calibrate_vectors, corrections,
                            estimate_backlash_ms, profile_for, choose_correction, progress_verdict,
                            direction_vector)
from calibration_gate import usable_lunar_center
from tracking_evidence import recent_verified_measurements, verification_diagnostic
from camera_discovery import (load_asi_sdk, list_zwo_cameras, find_cameras, select_camera,
                              sdks_for_spec, camera_factory)
from qhy_camera import QhyError
from automatic_geometry import (exposure_schedule, gain_schedule, examine_frame,
                                consensus_geometry, choose_best_candidate, candidate_score,
                                manual_seed_geometry, validate_deep_boundary)

import numpy as np
import cv2
from PySide6.QtCore import Qt, QThread, QTimer, Signal, QRect, QPoint
from PySide6.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QPolygon
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
    QPushButton, QScrollArea, QSlider, QVBoxLayout, QWidget, QGroupBox, QSpinBox, QDoubleSpinBox, QGridLayout, QLineEdit, QInputDialog, QSplitter,
)
import zwoasi as asi


APP_VERSION = '3.29'

# Auto-find reference fitter: 'robust_v328' (default since v3.28) or the
# previous 'reviewed_v05' Lunar Geometry Lab path.
GEOMETRY_FITTER = 'robust_v328'


def load_sdk():
    """Compatibility wrapper; camera SDK discovery is platform-aware."""
    return load_asi_sdk()


def exposure_to_position(microseconds):
    return round(1000 * math.log10(max(microseconds, 1)))


def position_to_exposure(pos):
    return round(10 ** (pos / 1000))


def aligned_roi(x, y, w, h, sensor_w, sensor_h):
    """Align dimensions to ASI width/height constraints, retaining the selected area."""
    x0 = max(0, min(sensor_w - 8, int(x)))
    y0 = max(0, min(sensor_h - 2, int(y)))
    x1 = max(x0 + 1, min(sensor_w, int(x + w)))
    y1 = max(y0 + 1, min(sensor_h, int(y + h)))
    max_width = (sensor_w // 8) * 8
    max_height = (sensor_h // 2) * 2
    width = max(8, min(max_width, ((x1 - x0 + 7) // 8) * 8))
    height = max(2, min(max_height, ((y1 - y0 + 1) // 2) * 2))
    start_x = max(0, min(x0, sensor_w - width))
    start_y = max(0, min(y0, sensor_h - height))
    return start_x, start_y, width, height


class ImageCanvas(QLabel):
    """Displays pre-scaled image; dragging draws a rectangle in camera-image pixels."""
    roi_selected = Signal(int, int, int, int)
    boundary_edited = Signal(object)  # new ROI-local polyline, validated by detector
    boundary_edit_started = Signal()
    circle_drag_started = Signal()
    circle_center_previewed = Signal(object)  # center in ROI-local coordinates

    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet('background: #111; color: #ddd;')
        self.setText('Connecting to ASI camera…')
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.image_width = 0
        self.image_height = 0
        self.drag_origin = None
        self.drag_end = None
        self.selection_enabled = False
        self.moon_detection = None
        self.show_moon_circle = True
        self.show_terminator = True
        self.target_position = None
        self.edit_boundary = False
        self.dragging_handle = None
        self.drag_original_curve = None
        self.handle_indices = None
        self.edit_preview_active = False
        self.edit_circle = False
        self.drag_circle_origin = None
        self.drag_circle_center = None
        self.circle_preview_active = False

    def _control_indices(self):
        if not self.moon_detection or not self.moon_detection.get('terminator'):
            return []
        n = len(self.moon_detection['terminator'])
        return sorted(set(np.linspace(0, n - 1, 9, dtype=int).tolist())) if n >= 9 else []

    def _display_to_source(self, point):
        sx, sy = self.source_size
        return np.array([point.x() * sx / max(1, self.width()),
                         point.y() * sy / max(1, self.height())], dtype=float)

    def _find_handle(self, point):
        if not self.moon_detection or not hasattr(self, 'source_size'):
            return None
        curve = np.asarray(self.moon_detection.get('terminator', []), float)
        if len(curve) < 9:
            return None
        target = self._display_to_source(point)
        scale = max(self.source_size[0] / max(1, self.width()),
                    self.source_size[1] / max(1, self.height()))
        threshold = 13. * scale
        closest = min(self._control_indices(), key=lambda j: np.linalg.norm(curve[j] - target))
        return closest if np.linalg.norm(curve[closest] - target) <= threshold else None

    def _preview_curve_drag(self, point):
        if self.dragging_handle is None or self.drag_original_curve is None:
            return
        old = self.drag_original_curve
        idx = self.dragging_handle
        cursor = self._display_to_source(self._clamp(point))
        cx, cy, r = self.moon_detection['circle']
        center = np.array([cx, cy])
        # Dragged endpoints always remain on the red limb circle.
        if idx in (0, len(old) - 1):
            direction = cursor - center
            length = np.linalg.norm(direction)
            if length > 1e-6:
                cursor = center + direction / length * r
        # Smooth deformation of the current curve, localized to the selected
        # control point, with other handles staying close to their positions.
        delta = cursor - old[idx]
        positions = np.arange(len(old), dtype=float)
        spacing = max(2., len(old) / 8.)
        weights = np.exp(-0.5 * ((positions - idx) / (spacing * .47)) ** 2)
        candidate = old + weights[:, None] * delta[None, :]
        for endpoint in (0, len(old) - 1):
            direction = candidate[endpoint] - center
            norm = np.linalg.norm(direction)
            if norm > 1e-6:
                candidate[endpoint] = center + direction / norm * r
        # Keep interior curve points inside the disk. The worker performs
        # final geometry validation before accepting edits.
        vector = candidate - center
        distance = np.linalg.norm(vector, axis=1)
        too_far = (distance > r * .999) & (positions != 0) & (positions != len(old) - 1)
        candidate[too_far] = center + vector[too_far] * ((r * .999) / distance[too_far])[:, None]
        self.moon_detection['terminator'] = candidate.tolist()
        self.update()

    def set_image(self, image, width, height):
        self.image_width, self.image_height = width, height
        self.setPixmap(QPixmap.fromImage(image))
        self.setFixedSize(width, height)

    def mousePressEvent(self, event):
        if (self.edit_circle and event.button() == Qt.MouseButton.LeftButton
                and self.moon_detection is not None and hasattr(self, 'source_size')):
            cursor = self._display_to_source(event.position().toPoint())
            center = np.asarray(self.moon_detection['circle'][:2], dtype=float)
            radius = float(self.moon_detection['circle'][2])
            # The entire interior of the red circle is draggable, including
            # the faint dark hemisphere. A drag never changes the radius.
            if np.linalg.norm(cursor - center) <= radius:
                self.drag_circle_origin = cursor
                self.drag_circle_center = center
                self.circle_preview_active = True
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                self.circle_drag_started.emit()
                return
        if self.edit_boundary and event.button() == Qt.MouseButton.LeftButton:
            idx = self._find_handle(event.position().toPoint())
            if idx is not None:
                self.dragging_handle = idx
                self.drag_original_curve = np.asarray(self.moon_detection['terminator'], float).copy()
                self.edit_preview_active = True
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                self.boundary_edit_started.emit()
                return
        if self.selection_enabled and self.pixmap() and event.button() == Qt.MouseButton.LeftButton:
            self.drag_origin = self._clamp(event.position().toPoint())
            self.drag_end = self.drag_origin
            self.update()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.drag_circle_origin is not None:
            cursor = self._display_to_source(self._clamp(event.position().toPoint()))
            new_center = self.drag_circle_center + cursor - self.drag_circle_origin
            old_center = np.asarray(self.moon_detection['circle'][:2], dtype=float)
            delta = new_center - old_center
            circle = list(self.moon_detection['circle'])
            circle[:2] = new_center.tolist()
            self.moon_detection['circle'] = tuple(circle)
            if self.moon_detection.get('terminator'):
                self.moon_detection['terminator'] = (
                    np.asarray(self.moon_detection['terminator'],float)+delta).tolist()
            self.update()
            return
        if self.dragging_handle is not None:
            self._preview_curve_drag(event.position().toPoint())
            return
        if self.edit_boundary:
            self.setCursor(Qt.CursorShape.OpenHandCursor if self._find_handle(event.position().toPoint()) is not None else Qt.CursorShape.CrossCursor)
        if self.drag_origin is not None:
            self.drag_end = self._clamp(event.position().toPoint())
            self.update()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.drag_circle_origin is not None and event.button() == Qt.MouseButton.LeftButton:
            self.mouseMoveEvent(event)
            self.drag_circle_origin = None
            self.drag_circle_center = None
            self.setCursor(Qt.CursorShape.CrossCursor)
            self.circle_center_previewed.emit(tuple(self.moon_detection['circle'][:2]))
            return
        if self.dragging_handle is not None and event.button() == Qt.MouseButton.LeftButton:
            self._preview_curve_drag(event.position().toPoint())
            result = np.asarray(self.moon_detection['terminator'], dtype=float).copy()
            self.dragging_handle = None
            self.drag_original_curve = None
            self.edit_preview_active = False
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            self.boundary_edited.emit(result.tolist())
            return
        if self.drag_origin is None or event.button() != Qt.MouseButton.LeftButton:
            return
        self.drag_end = self._clamp(event.position().toPoint())
        rect = QRect(self.drag_origin, self.drag_end).normalized()
        self.drag_origin = self.drag_end = None
        self.update()
        if rect.width() < 5 or rect.height() < 5:
            return
        # Here displayed-image coordinates map to the current camera ROI.
        src_width, src_height = self.source_size
        x = int(rect.left() * src_width / self.width())
        y = int(rect.top() * src_height / self.height())
        x_end = int((rect.right() + 1) * src_width / self.width())
        y_end = int((rect.bottom() + 1) * src_height / self.height())
        self.roi_selected.emit(x, y, max(1, x_end - x), max(1, y_end - y))

    def _clamp(self, pt):
        return QPoint(max(0, min(self.width() - 1, pt.x())),
                      max(0, min(self.height() - 1, pt.y())))

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        if self.moon_detection and hasattr(self, 'source_size'):
            sx = self.width() / max(1, self.source_size[0])
            sy = self.height() / max(1, self.source_size[1])
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            if self.show_moon_circle:
                x, y, r = self.moon_detection['circle']
                painter.setPen(QPen(QColor('#ff3030'), 2))
                painter.drawEllipse(QPoint(round(x * sx), round(y * sy)),
                                    round(r * sx), round(r * sy))
            if self.show_terminator and len(self.moon_detection['terminator']) >= 2:
                painter.setPen(QPen(QColor('#ffb000'), 2))
                polygon = QPolygon([QPoint(round(x * sx), round(y * sy))
                                    for x, y in self.moon_detection['terminator']])
                painter.drawPolyline(polygon)
                if self.edit_boundary:
                    painter.setPen(QPen(QColor('#00f5ff'), 2))
                    painter.setBrush(QColor('#003e46'))
                    for index in self._control_indices():
                        hx, hy = self.moon_detection['terminator'][index]
                        painter.drawEllipse(QPoint(round(hx * sx), round(hy * sy)), 6, 6)
                    painter.setBrush(Qt.BrushStyle.NoBrush)
        if self.target_position is not None and hasattr(self, 'source_size'):
            tx, ty = self.target_position
            px = round(tx * self.width() / max(1, self.source_size[0]))
            py = round(ty * self.height() / max(1, self.source_size[1]))
            painter.setPen(QPen(QColor('#00d5a2'), 1))
            painter.drawLine(px - 13, py, px + 13, py)
            painter.drawLine(px, py - 13, px, py + 13)
        if self.drag_origin is not None and self.drag_end is not None:
            painter.setPen(QPen(QColor('#00ff80'), 2))
            painter.drawRect(QRect(self.drag_origin, self.drag_end).normalized())
        painter.end()


class CameraThread(QThread):
    geometry_frame = Signal(object, object, object)  # grayscale, ROI, applied settings snapshot
    frame_ready = Signal(QImage, int, int)
    detection_frame = Signal(object, object, float)
    stats = Signal(float, int)
    temperature = Signal(object)
    ready = Signal(dict)
    configuration = Signal(dict)
    high_speed_status = Signal(bool, bool, str)  # supported, actual enabled, note
    gps_status = Signal(object)                   # GPS cameras: summary dict, every ~2 s
    failed = Signal(str)

    def __init__(self, camera_id=0, width=None, height=None, initial_bin=1, camera_factory=None):
        super().__init__()
        self.camera_id = camera_id
        # callable(camera_id) -> camera with python-zwoasi's Camera API
        # (zwoasi.Camera by default; qhy_camera.QhyCamera for QHY cameras).
        self.camera_factory = camera_factory
        self.target_width, self.target_height = width, height
        self.initial_bin = int(initial_bin)
        self.lock = threading.Lock()
        self.auto_geometry_capture = False
        self.requested_exposure = None
        self.requested_gain = None
        self.requested_roi = None
        self.requested_format = None
        self.requested_bin = None
        self.requested_high_speed = None
        self.requested_cooler = None
        self.requested_target_temp = None
        self.flash_worker = None
        self.frame_sequence = 0
        self.session_settings = {}
        self.settings_history = []
        self.sdk_drops_final = None
        self.gps_summary = None    # GPS cameras (QHY174M-GPS): see _gps_update
        self.max_live_exposure_us = 2_000_000  # avoid multi-minute SDK waits in live video
        self.preview_interval = 1.0 / 12.0     # GUI preview rate (science rate is unaffected)

    def set_geometry_capture(self, enabled):
        with self.lock:
            self.auto_geometry_capture = bool(enabled)

    def change_exposure(self, us):
        with self.lock:
            self.requested_exposure = int(us)

    def change_gain(self, value):
        with self.lock:
            self.requested_gain = int(value)

    def change_roi(self, roi):
        with self.lock:
            self.requested_roi = roi

    def change_bin(self, bin_factor):
        with self.lock:
            self.requested_bin = int(bin_factor)

    def change_high_speed(self, enabled):
        with self.lock:
            self.requested_high_speed = bool(enabled)

    def change_format(self, image_type):
        with self.lock:
            self.requested_format = image_type

    def change_cooler(self, enabled):
        with self.lock:
            self.requested_cooler = bool(enabled)

    def change_target_temp(self, degrees):
        with self.lock:
            self.requested_target_temp = int(degrees)

    def _gps_update(self, gps, arrival):
        """Running GPS summary for the window and the session report: state, the
        last fix, and how long frames take to reach the PC after the exposure
        ends (host arrival minus GPS exposure end; median of recent frames)."""
        g = self.gps_summary
        if g is None:
            g = self.gps_summary = dict(frames=0, frames_locked=0, header_errors=0, state=None,
                                        latitude=None, longitude=None, last_start_utc=None,
                                        first_locked_utc=None, arrival_delay_ms_median=None,
                                        arrival_delay_ms_min=None, arrival_delay_ms_max=None,
                                        _delays=[])
        g['frames'] += 1
        if 'error' in gps:
            g['header_errors'] += 1
            return
        g['state'] = gps.get('state')
        g['last_start_utc'] = gps.get('start_utc')
        if gps.get('locked'):
            g['frames_locked'] += 1
            g['first_locked_utc'] = g['first_locked_utc'] or gps.get('start_utc')
            g['latitude'], g['longitude'] = gps.get('latitude'), gps.get('longitude')
            delays = g['_delays']
            delays.append((arrival - gps['end_unix']) * 1000.0)
            if len(delays) > 500:
                del delays[:len(delays) - 500]
            if len(delays) % 25 == 1 or len(delays) < 25:
                ordered = sorted(delays)
                g['arrival_delay_ms_median'] = round(ordered[len(ordered) // 2], 2)
                g['arrival_delay_ms_min'] = round(ordered[0], 2)
                g['arrival_delay_ms_max'] = round(ordered[-1], 2)

    def gps_report(self):
        """The GPS summary without internal fields (None for cameras without GPS)."""
        if self.gps_summary is None:
            return None
        return {k: v for k, v in self.gps_summary.items() if not k.startswith('_')}

    def run(self):
        camera = None
        running = False
        try:
            camera = (self.camera_factory or asi.Camera)(self.camera_id)
            info = camera.get_camera_property()
            # The QHY SDK has no dropped-frame counter: report "unknown", not 0.
            drop_counter = bool(getattr(camera, 'counts_dropped_frames', True))
            controls = camera.get_controls()
            exposure, gain = controls['Exposure'], controls['Gain']
            cooler_controls = ('CoolerOn' in controls and 'TargetTemp' in controls)
            high_speed_caps = next((cap for cap in controls.values()
                                    if cap.get('ControlType') == asi.ASI_HIGH_SPEED_MODE), None)
            high_speed_supported = bool(high_speed_caps is not None and
                                        high_speed_caps.get('IsWritable', True) and
                                        int(high_speed_caps.get('MaxValue', 0)) >= 1)
            high_speed_enabled = False
            if high_speed_supported:
                # Read the actual camera state; do not assume FireCapture's last
                # setting persisted after the camera was reopened.
                try:
                    high_speed_enabled = bool(camera.get_control_value(asi.ASI_HIGH_SPEED_MODE)[0])
                except Exception as exc:
                    high_speed_supported = False
                    self.high_speed_status.emit(False, False,
                        f'High-speed readback unavailable: {exc}')
            initial_target = int(controls['TargetTemp']['DefaultValue']) if cooler_controls else None
            target_min = int(controls['TargetTemp']['MinValue']) if cooler_controls else None
            target_max = int(controls['TargetTemp']['MaxValue']) if cooler_controls else None
            min_exp, max_exp = int(exposure['MinValue']), min(int(exposure['MaxValue']), self.max_live_exposure_us)
            min_gain, max_gain = int(gain['MinValue']), int(gain['MaxValue'])
            current_exp = max(min_exp, min(max_exp, 10000))
            current_gain = max(min_gain, min(max_gain, int(gain['DefaultValue'])))
            sensor_w, sensor_h = int(info['MaxWidth']), int(info['MaxHeight'])
            bit_depth = int(info.get('BitDepth', 16))
            supported = info.get('SupportedVideoFormat', [])
            raw16_supported = asi.ASI_IMG_RAW16 in supported
            image_type = asi.ASI_IMG_RAW8
            supported_bins = [int(b) for b in info.get('SupportedBins', []) if int(b) in (1, 2)]
            if 1 not in supported_bins:
                supported_bins.insert(0, 1)
            supported_bins = sorted(set(supported_bins))
            if self.initial_bin not in supported_bins:
                raise RuntimeError(f'Bin{self.initial_bin} is not supported: {supported_bins}')
            current_bin = self.initial_bin
            current_cooler = None
            current_target_temp = initial_target

            def record_camera_settings(reason):
                """Record settings only after the SDK accepted them."""
                state = dict(exposure_us=int(current_exp), gain=int(current_gain),
                             roi=list(roi), binning=int(current_bin),
                             pixel_format=('RAW16' if image_type == asi.ASI_IMG_RAW16 else 'RAW8'),
                             high_speed=bool(high_speed_enabled),
                             cooler_on=current_cooler, target_temperature_c=current_target_temp)
                self.session_settings = state
                if not self.settings_history or state != self.settings_history[-1]['settings']:
                    self.settings_history.append(dict(utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                                                      reason=reason, settings=state.copy()))

            def binned_sensor_size(bin_factor):
                return sensor_w // bin_factor, sensor_h // bin_factor

            def full_roi(bin_factor):
                sw, sh = binned_sensor_size(bin_factor)
                # SDK ROI width is a multiple of 8, height a multiple of 2.
                width = (sw // 8) * 8
                height = (sh // 2) * 2
                return ((sw - width) // 2, (sh - height) // 2, width, height)

            if self.target_width is None or self.target_height is None:
                roi = full_roi(current_bin)
            else:
                sw, sh = binned_sensor_size(current_bin)
                # CLI width/height describe OUTPUT pixels at the selected bin.
                roi = aligned_roi((sw - self.target_width) // 2,
                                  (sh - self.target_height) // 2,
                                  self.target_width, self.target_height, sw, sh)

            def apply_configuration(new_roi, new_type, new_bin):
                nonlocal roi, image_type, running, current_bin, high_speed_enabled
                if running:
                    camera.stop_video_capture()
                    running = False
                camera.set_roi(start_x=new_roi[0], start_y=new_roi[1],
                               width=new_roi[2], height=new_roi[3], bins=new_bin,
                               image_type=new_type)
                roi = tuple(camera.get_roi())
                current_bin = int(camera.get_bin())
                image_type = new_type
                camera.start_video_capture()
                running = True
                if high_speed_supported:
                    try:
                        high_speed_enabled = bool(camera.get_control_value(
                            asi.ASI_HIGH_SPEED_MODE)[0])
                    except Exception as exc:
                        self.high_speed_status.emit(True, high_speed_enabled,
                                                    f'Post-restart verification failed: {exc}')
                sw, sh = binned_sensor_size(current_bin)
                self.configuration.emit(dict(roi=roi, sensor_width=sw,
                                             sensor_height=sh, bin_factor=current_bin,
                                             physical_sensor_width=sensor_w,
                                             physical_sensor_height=sensor_h,
                                             format='RAW16' if image_type == asi.ASI_IMG_RAW16 else 'RAW8',
                                             bit_depth=bit_depth, cooled_camera=cooler_controls,
                                             target_temp=initial_target, target_min=target_min,
                                             target_max=target_max,
                                             high_speed_supported=high_speed_supported,
                                             high_speed_enabled=high_speed_enabled))

            camera.set_control_value(asi.ASI_EXPOSURE, current_exp, auto=False)
            camera.set_control_value(asi.ASI_GAIN, current_gain, auto=False)
            apply_configuration(roi, image_type, current_bin)
            self.session_camera_info = dict(camera_name=info['Name'],
                                            sensor_width=sensor_w, sensor_height=sensor_h,
                                            adc_bit_depth=bit_depth,
                                            camera_sdk=info.get('Sdk', 'ZWO'),
                                            gps_timestamps=bool(info.get('GPSHeader', False)))
            record_camera_settings('capture started')
            self.ready.emit(dict(name=info['Name'], min_exp=min_exp, max_exp=max_exp,
                                 exp=current_exp, min_gain=min_gain, max_gain=max_gain,
                                 gain=current_gain, raw16_supported=raw16_supported,
                                 supported_bins=supported_bins, current_bin=current_bin,
                                 bit_depth=bit_depth, cooled_camera=cooler_controls,
                                 target_temp=initial_target, target_min=target_min,
                                 target_max=target_max,
                                 high_speed_supported=high_speed_supported,
                                 high_speed_enabled=high_speed_enabled))
            frames, tick, last_preview, last_detection = 0, time.monotonic(), 0.0, 0.0
            buffer_api = True
            snapshot_cache = None   # shared, read-only per-frame camera metadata
            last_temperature = 0.0
            last_auto_geometry = 0.0
            last_geometry_settings_change = time.monotonic()
            latest_sensor_temperature = None
            latest_cooler_power = None
            latest_cooler_on = None
            latest_temperature_utc = None
            while not self.isInterruptionRequested():
                with self.lock:
                    auto_geometry_capture = self.auto_geometry_capture
                    new_exp, self.requested_exposure = self.requested_exposure, None
                    new_gain, self.requested_gain = self.requested_gain, None
                    new_roi, self.requested_roi = self.requested_roi, None
                    new_type, self.requested_format = self.requested_format, None
                    new_bin, self.requested_bin = self.requested_bin, None
                    new_high_speed, self.requested_high_speed = self.requested_high_speed, None
                    new_cooler, self.requested_cooler = self.requested_cooler, None
                    new_target, self.requested_target_temp = self.requested_target_temp, None
                settings_reason = []
                if new_exp is not None:
                    current_exp = max(min_exp, min(max_exp, new_exp))
                    camera.set_control_value(asi.ASI_EXPOSURE, current_exp, auto=False)
                    settings_reason.append('exposure')
                if new_gain is not None:
                    current_gain = max(min_gain, min(max_gain, new_gain))
                    camera.set_control_value(asi.ASI_GAIN, current_gain, auto=False)
                    settings_reason.append('gain')
                if cooler_controls:
                    if new_target is not None:
                        current_target_temp = max(target_min, min(target_max, new_target))
                        camera.set_control_value(asi.ASI_TARGET_TEMP,
                                                 current_target_temp, auto=False)
                        settings_reason.append('target temperature')
                    if new_cooler is not None:
                        camera.set_control_value(asi.ASI_COOLER_ON, int(new_cooler), auto=False)
                        current_cooler = bool(new_cooler)
                        settings_reason.append('cooler')
                # High-speed ADC configuration is safest with video capture
                # stopped. Preserve the exact existing ROI/binning/format.
                # Failed writes are handled locally, so the capture thread
                # does not terminate on an unsupported SDK/firmware combination.
                changed_high_speed = False
                if new_high_speed is not None:
                    if not high_speed_supported:
                        self.high_speed_status.emit(False, high_speed_enabled,
                                                    'High-speed mode not supported')
                    elif bool(new_high_speed) != high_speed_enabled:
                        previous_state = high_speed_enabled
                        if running:
                            camera.stop_video_capture()
                            running = False
                        try:
                            camera.set_control_value(asi.ASI_HIGH_SPEED_MODE,
                                                     int(new_high_speed), auto=False)
                            readback = bool(camera.get_control_value(asi.ASI_HIGH_SPEED_MODE)[0])
                            if readback != bool(new_high_speed):
                                raise RuntimeError(f'SDK readback is {int(readback)}, not {int(new_high_speed)}')
                            high_speed_enabled = readback
                            changed_high_speed = True
                            self.high_speed_status.emit(True, high_speed_enabled,
                                                        'High-speed mode confirmed by SDK')
                        except Exception as exc:
                            # Read back the true camera state, which may have
                            # changed despite a reported write error.
                            try:
                                high_speed_enabled = bool(camera.get_control_value(
                                    asi.ASI_HIGH_SPEED_MODE)[0])
                            except Exception:
                                high_speed_enabled = previous_state
                            self.high_speed_status.emit(True, high_speed_enabled,
                                                        f'High-speed change failed: {exc}')
                        # Even failed writes must resume capture. Handle this
                        # via the shared configuration/restart path below.
                        changed_high_speed = True
                    else:
                        self.high_speed_status.emit(True, high_speed_enabled,
                                                    'High-speed state unchanged')
                if new_type == asi.ASI_IMG_RAW16 and not raw16_supported:
                    new_type = None
                if new_bin is not None and new_bin not in supported_bins:
                    new_bin = None
                if (new_roi is not None or new_type is not None or
                        (new_bin is not None and new_bin != current_bin) or changed_high_speed):
                    target_bin = current_bin if new_bin is None else new_bin
                    sw, sh = binned_sensor_size(target_bin)
                    # Changing bin invalidates the old ROI coordinate system.
                    # Reset to the maximum binned field for predictable framing.
                    if target_bin != current_bin or new_roi == 'full':
                        new_roi = full_roi(target_bin)
                    elif new_roi is not None:
                        new_roi = aligned_roi(*new_roi, sw, sh)
                    apply_configuration(new_roi if new_roi is not None else roi,
                                        new_type if new_type is not None else image_type,
                                        target_bin)
                    frames, tick, last_preview, last_detection = 0, time.monotonic(), 0.0, 0.0
                    settings_reason.append('readout configuration')
                if settings_reason:
                    last_geometry_settings_change = time.monotonic()
                    record_camera_settings(', '.join(settings_reason))
                    snapshot_cache = None   # metadata must describe the NEW settings
                timeout_ms = min(5500, max(1000, int(current_exp / 1000) * 2 + 500))
                try:
                    if buffer_api:
                        # v3.28: the SDK fills a fresh buffer that is handed to
                        # the analysis thread as-is (v3.27 copied every frame
                        # once more with bytes()). Supplying the buffer also
                        # skips zwoasi's per-frame ROI-format query. Buffers
                        # are never reused or written again, so queued and
                        # history packets stay immutable. python-zwoasi
                        # requires a bytearray here.
                        nbytes = roi[2] * roi[3] * (2 if image_type == asi.ASI_IMG_RAW16 else 1)
                        data = bytearray(nbytes)
                        try:
                            camera.get_video_data(timeout=timeout_ms, buffer_=data)
                        except TypeError:
                            buffer_api = False
                            data = camera.get_video_data(timeout=timeout_ms)
                    else:
                        data = camera.get_video_data(timeout=timeout_ms)
                except (asi.ZWO_Error, QhyError) as exc:
                    # A timeout can occur while changing settings or under USB load.
                    if 'timeout' in str(exc).lower():
                        continue
                    raise
                frames += 1
                self.frame_sequence += 1
                arrival = time.time()
                frame_meta = getattr(camera, 'last_frame_metadata', None)
                if frame_meta and frame_meta.get('gps'):
                    self._gps_update(frame_meta['gps'], arrival)
                now = time.monotonic()
                if now - last_temperature >= 2.0:
                    sensor_temp = None
                    cooler_power = None
                    cooler_on = None
                    try:
                        if 'Temperature' in controls:
                            sensor_temp = camera.get_control_value(asi.ASI_TEMPERATURE)[0] / 10.0
                        if 'CoolerPowerPerc' in controls:
                            cooler_power = camera.get_control_value(asi.ASI_COOLER_POWER_PERC)[0]
                        if cooler_controls:
                            cooler_on = bool(camera.get_control_value(asi.ASI_COOLER_ON)[0])
                    except Exception:
                        pass
                    latest_sensor_temperature = sensor_temp
                    latest_cooler_power = cooler_power
                    latest_cooler_on = cooler_on
                    latest_temperature_utc = dt.datetime.now(dt.timezone.utc).isoformat() if sensor_temp is not None else None
                    self.temperature.emit((sensor_temp, cooler_power, cooler_on))
                    if self.gps_summary is not None:
                        self.gps_status.emit(dict(self.gps_summary))
                    last_temperature = now
                if self.flash_worker is not None and self.flash_worker.enabled:
                    # Snapshot the settings for THIS acquired frame. This is
                    # crucial if settings change while post-trigger frames are
                    # being buffered or written asynchronously. v3.28: the
                    # snapshot is rebuilt only when settings or telemetry
                    # change and shared (read-only) between frames.
                    if (snapshot_cache is None or
                            snapshot_cache.get('sensor_temperature_c') != latest_sensor_temperature or
                            snapshot_cache.get('sensor_temperature_sample_utc') != latest_temperature_utc or
                            snapshot_cache.get('cooler_power_percent') != latest_cooler_power or
                            snapshot_cache.get('cooler_on') != (latest_cooler_on if latest_cooler_on is not None
                                                                else current_cooler)):
                        snapshot_cache = dict(self.session_settings)
                        snapshot_cache.update(
                            sensor_temperature_c=latest_sensor_temperature,
                            sensor_temperature_sample_utc=latest_temperature_utc,
                            cooler_power_percent=latest_cooler_power,
                            cooler_on=(latest_cooler_on if latest_cooler_on is not None else current_cooler),
                            camera_name=info['Name'],
                            sensor_adc_bit_depth=int(bit_depth),
                        )
                    # Native RAW data retained; the final tuple item is the
                    # per-frame camera snapshot for event metadata.
                    self.flash_worker.submit(
                        make_packet(data, roi[2], roi[3], image_type == asi.ASI_IMG_RAW16,
                                    bit_depth, arrival, self.frame_sequence, snapshot_cache,
                                    frame_meta), roi)
                if now - last_preview >= self.preview_interval:
                    width, height = roi[2], roi[3]
                    if image_type == asi.ASI_IMG_RAW16:
                        pixels = np.frombuffer(data, dtype=np.uint16).reshape(height, width)
                        # RAW16 carries the camera's ADC precision in a 16-bit
                        # container; v3.28 detects whether the ADC bits are
                        # right- or MSB-aligned instead of assuming the former,
                        # and converts in one saturating OpenCV pass.
                        adc_max = (raw16_full_scale(pixels, bit_depth) or
                                   (1 << min(16, max(8, bit_depth))) - 1)
                        preview = cv2.convertScaleAbs(pixels, alpha=255.0 / adc_max)
                    else:
                        preview = np.frombuffer(data, dtype=np.uint8).reshape(height, width)
                    # Reduce very large frames *before* transfer to the GUI thread.
                    # The camera always acquires at the native selected ROI resolution.
                    if max(width, height) > 1600:
                        factor = min(1600.0 / width, 1200.0 / height)
                        display = cv2.resize(preview, (max(1, int(width * factor)),
                                                       max(1, int(height * factor))),
                                             interpolation=cv2.INTER_AREA)
                    else:
                        display = preview
                    dh, dw = display.shape
                    image = QImage(display.data, dw, dh, display.strides[0],
                                   QImage.Format.Format_Grayscale8).copy()
                    self.frame_ready.emit(image, width, height)
                    # The automatic geometry worker receives a limited stream
                    # of real preview pixels, never full-rate science frames.
                    # Wait after setting changes to avoid reporting an exposure
                    # from a camera frame already buffered before the change.
                    if (auto_geometry_capture and now-last_auto_geometry >= .32
                            and now-last_geometry_settings_change >= .30):
                        self.geometry_frame.emit(preview.copy(), tuple(roi),
                            dict(exposure_us=int(current_exp), gain=int(current_gain),
                                 frame_sequence=int(self.frame_sequence),
                                 captured_monotonic=float(now),
                                 captured_utc=dt.datetime.now(dt.timezone.utc).isoformat()))
                        last_auto_geometry = now
                    if not auto_geometry_capture and now - last_detection >= 0.7:
                        # Uniform saturated/featureless fields must not enter the
                        # expensive Hough/contour fitting path.
                        sample = preview[::max(1, height//256), ::max(1, width//256)]
                        if sample.size and (np.count_nonzero(sample >= 250) > 0.975*sample.size or
                                            np.percentile(sample, 99)-np.percentile(sample, 1) < 8):
                            self.detection_frame.emit(None, roi, now)
                        else:
                            self.detection_frame.emit(preview.copy(), roi, now)
                        last_detection = now
                    last_preview = now
                if now - tick >= 1.0:
                    self.stats.emit(frames / (now - tick),
                                    camera.get_dropped_frames() if drop_counter else -1)
                    frames, tick = 0, now
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.failed.emit(f'{type(exc).__name__}: {exc}')
        finally:
            if camera is not None:
                try:
                    if getattr(camera, 'counts_dropped_frames', True):
                        self.sdk_drops_final = int(camera.get_dropped_frames())
                except Exception:
                    pass
                try:
                    if running:
                        camera.stop_video_capture()
                    camera.close()
                except Exception:
                    pass


class MoonDetectionThread(QThread):
    """Analyze only the newest preview in a separate thread, at most ~2 Hz."""
    result_ready = Signal(object, object, float)

    def __init__(self):
        super().__init__()
        self.lock = threading.Lock()
        self.wakeup = threading.Event()
        self.pending = None
        self.enabled = True
        self.margin_frac = 0.02
        self.stable_circle = None
        self.last_good_circle_at = 0.0
        self.last_good_geometry = None
        self.last_good_geometry_at = 0.0
        self.previous_roi = None
        self.locked_geometry = None  # absolute sensor-coordinate circle + relative arc
        self.locked_center_absolute = None
        self.locked_angles = None
        self.locked_misses = 0
        # A wide search is used only after local tracking fails. Its candidate
        # is NOT trusted until a separate subsequent frame confirms the limb.
        self.recovery_candidate_absolute = None
        self.recovery_candidate_mode = None
        self.limb_selector = LockedLimbSelector()
        self.lunar_registration = LunarTranslationTracker()
        self.bright_rim_relative = RelativeBrightRim()
        self.registration_active = False
        self.registration_ready_after = 0.0
        self.limb_recheck_requested = False
        self.last_recovery_attempt = -1e10
        self.original_locked_offsets = None
        self.original_locked_radius = None
        self.mount_verify_enabled = False
        self.calibration_active = False
        self.pending_verified_rebase = False
        self.guiding_deadband = None
        self.manual_center_pending = False
        self.manual_center_set_at = 0.0
        self.center_guard = None  # Never promote a bright-halo match to a trusted prior.
        self.phase_fraction = None  # optional lunar-phase prior for unlocked fitting
        # v3.28 exposure ladder: position at science exposure against a fixed
        # template whose true centre was carried up from a low exposure.
        self.science_tracker = None
        self.last_template = None
        # Last frame whose centre the guard accepted (start of a new ladder).
        self.last_confirmed = None
        # v3.28 lost-lock re-acquisition (lunar_reacquire.py).
        from lunar_reacquire import MoonReacquirer
        self.reacquirer = MoonReacquirer()
        self.hold_started = None
        self.reacquisitions = 0
        self.reacquire_after_s = 2.0

    def note_deliberate_mount_pulse(self, manual=False):
        """Temporarily allow genuine Moon movement after a commanded mount pulse."""
        with self.lock:
            if self.center_guard is not None:
                self.center_guard.mount_pulse(time.monotonic(), manual=manual)
            self.locked_angles = None
            self.recovery_candidate_absolute = None
            self.recovery_candidate_mode = None

    def confirm_mount_motion(self):
        """Rebase camera image references after ANY verified mount pulse.

        Both calibration AND regular guiding can accumulate enough displacement
        to exhaust a fixed-reference image correlation. The detector thread
        performs the rebase using the LAST already-confirmed camera image;
        the GUI never mutates OpenCV arrays during an active measurement.
        """
        with self.lock:
            if (self.center_guard is not None and self.locked_geometry is not None
                    and self.center_guard.verify_mount_response()):
                self.pending_verified_rebase = True

    def set_guiding_deadband(self, pixels=None):
        """Tell both physical center trackers the active guiding deadband."""
        with self.lock:
            self.guiding_deadband = None if pixels is None else float(pixels)
            if self.center_guard is not None:
                self.center_guard.set_guiding_deadband(self.guiding_deadband)
            self.bright_rim_relative.set_guiding_deadband(self.guiding_deadband)

    def set_calibration_active(self, enabled):
        with self.lock:
            self.calibration_active = bool(enabled)
            self.lunar_registration.set_calibration_mode(enabled)
            if self.center_guard is not None:
                self.center_guard.set_calibration_mode(enabled)
            if not enabled:
                # A preceding VERIFIED last calibration pulse may still need
                # an image-reference rebase. Do not discard that evidence.
                self.recovery_candidate_absolute = None
                self.recovery_candidate_mode = None

    def cancel_mount_motion(self):
        """Never retain relaxed center tracking after a mount-control error."""
        with self.lock:
            if self.center_guard is not None:
                self.center_guard.cancel_mount_motion()

    def request_limb_recheck(self):
        """Discard pre-setting-change evidence while preserving approved geometry."""
        with self.lock:
            self.limb_recheck_requested = True
            # A science template is valid for ONE exposure/gain only.
            self.science_tracker = None
            self.last_template = None
            self.last_confirmed = None
            # A new exposure/gain changes the apparent saturated outline.
            # Never register this altered halo against a previous image.
            self.lunar_registration = LunarTranslationTracker()
            self.bright_rim_relative.reset()
            self.lunar_registration.set_calibration_mode(self.calibration_active)
            self.registration_active = False
            # Let async camera-setting updates and the outstanding old-format
            # exposure drain before choosing the new reference image.
            self.registration_ready_after = time.monotonic() + 0.6
            self.recovery_candidate_absolute = None
            self.recovery_candidate_mode = None
            self.locked_angles = None
            if self.center_guard is not None:
                self.center_guard.camera_settings_changed()
            if self.locked_geometry is not None:
                # A camera-settings change is not proof that the previously
                # measured limb remains valid at the new exposure/gain.
                self.manual_center_pending = True
                self.manual_center_set_at = time.monotonic()

    def install_science_tracker(self, tracker, center_local, roi):
        """Adopt the exposure-ladder result: centre + science-exposure template.

        Called by the GUI after a completed ramp.  The centre is a chained
        image measurement (not a manual guess), but it still has to be
        re-verified on fresh frames by the tracker before anything uses it.
        """
        x, y = map(float, center_local)
        with self.lock:
            frozen = self.locked_geometry
            if (frozen is None or tracker is None or not tracker.matches(roi) or
                    abs(float(frozen['radius']) - tracker.radius) > 0.5):
                return False
            self.locked_center_absolute = (x + roi[0], y + roi[1])
            self.center_guard = TrustedCenterGuard(self.locked_center_absolute)
            self.center_guard.set_guiding_deadband(self.guiding_deadband)
            self.science_tracker = tracker
            self.last_template = None
            self.last_confirmed = None
            self.locked_angles = None
            self.locked_misses = 0
            self.recovery_candidate_absolute = None
            self.recovery_candidate_mode = None
            self.limb_selector = LockedLimbSelector()
            self.lunar_registration = LunarTranslationTracker()
            self.bright_rim_relative.reset()
            self.lunar_registration.set_calibration_mode(self.calibration_active)
            self.registration_active = False
            self.registration_ready_after = 0.0
            self.limb_recheck_requested = False
            # Ignore frames queued before the hand-over.
            self.manual_center_pending = True
            self.manual_center_set_at = time.monotonic()
            self.pending = None
        return True

    def get_last_confirmed(self):
        with self.lock:
            return None if self.last_confirmed is None else dict(self.last_confirmed)

    def set_mount_verification(self, enabled):
        # Does not modify flash detection or the manually edited boundary.
        with self.lock:
            self.mount_verify_enabled = bool(enabled)

    def _verify_limb_center(self, frame, circle, source='dark'):
        """Independent, more exhaustive center fit at frozen radius.

        This searches a wider area and chooses fresh limb samples rather than
        reusing the angle mask from the fast center tracker. If it cannot
        confirm the center, mount guiding is paused (fail closed).
        """
        if frame is None or 'circle' not in circle or circle.get('stale'):
            return False
        cx, cy, r = circle['circle']
        if source == 'template':
            m = self.last_template
            return bool(m is not None and m.verified and m.independent is not False and
                        math.hypot(m.center[0]-cx, m.center[1]-cy) <= 1.0)
        if source == 'registered':
            # The tracking center is derived from a prior sensor frame via
            # whole-limb translation, not from a new absolute halo threshold.
            # Verify independent rim support at the approved physical circle.
            return self.lunar_registration.verify_rim(frame, (cx, cy, r))
        try:
            if source == 'bright':
                independent = measure_locked_bright_limb(
                    frame, (cx, cy, r), search_radius=22)
                # When saturated registration has fallen back to relative
                # bright-rim tracking, the *apparent* halo rim is allowed to
                # sit a few pixels away from the approved physical circle.
                # Do not mistakenly classify that fixed optical halo offset
                # as loss of the Moon. Verify the entire illuminated rim with
                # a separate full-arc contrast check, and require its apparent
                # location to agree with the frozen offset reference.
                rel = self.bright_rim_relative
                if (rel.baseline_apparent is not None and
                        rel.baseline_physical is not None):
                    expected = (rel.baseline_apparent[0] +
                                cx-rel.baseline_physical[0],
                                rel.baseline_apparent[1] +
                                cy-rel.baseline_physical[1])
                    if (independent is None or
                            math.hypot(independent[0]-expected[0],
                                       independent[1]-expected[1]) > max(6.,.02*r) or
                            self.lunar_registration._illumination_arc(
                                frame,(cx,cy,r)) < .29):
                        return False
                    return True
            else:
                independent = measure_locked_dark_limb(
                    frame, (cx, cy, r), search_radius=28, reference_angles=None)
        except Exception:
            traceback.print_exc()
            return False
        if independent is None:
            return False
        mx, my = independent[:2]
        return math.hypot(mx-cx, my-cy) <= max(7.0, 0.025*r)

    def lock_geometry(self, detection, roi, allow_provisional=False):
        """Freeze the geometry; manual provisional boundaries cannot guide/detect."""
        if detection is None or not detection.get('terminator'):
            return False
        provisional = bool(detection.get('provisional', False))
        if (detection.get('stale') and not provisional) or (provisional and not allow_provisional):
            return False
        if not validate_search_boundary(detection['circle'], detection['terminator']):
            return False
        cx,cy,r=map(float,detection['circle'])
        term=np.asarray(detection['terminator'],dtype=float)
        if not np.isfinite([cx,cy,r]).all() or r<25:
            return False
        with self.lock:
            self.locked_center_absolute = (cx+roi[0],cy+roi[1])
            self.center_guard = TrustedCenterGuard(self.locked_center_absolute)
            self.center_guard.set_guiding_deadband(self.guiding_deadband)
            self.locked_geometry = dict(detection)
            self.locked_geometry['terminator_offsets'] = term - [cx,cy]
            self.locked_geometry['radius'] = r
            self.original_locked_offsets = (term - [cx,cy]).copy()
            self.original_locked_radius = float(r)
            self.science_tracker = None
            self.last_template = None
            self.last_confirmed = None
            self.locked_angles = None
            self.locked_misses = 0
            self.recovery_candidate_absolute = None
            self.recovery_candidate_mode = None
            self.limb_selector = LockedLimbSelector()
            self.lunar_registration = LunarTranslationTracker()
            self.bright_rim_relative.reset()
            self.lunar_registration.set_calibration_mode(self.calibration_active)
            self.registration_active = False
            self.limb_recheck_requested = True
            self.manual_center_pending = bool(provisional)
            self.manual_center_set_at = time.monotonic() if provisional else 0.0
        return True

    def confirm_provisional_geometry(self):
        """Operator approval is NOT a live limb measurement or mount authorization."""
        with self.lock:
            if self.locked_geometry is None or not self.locked_geometry.get('provisional'):
                return False
            frozen = dict(self.locked_geometry)
            frozen['provisional'] = False
            frozen['stale'] = True
            frozen['method'] = 'manually_approved_geometry'
            self.locked_geometry = frozen
            self.locked_angles = None
            self.manual_center_pending = True
            self.manual_center_set_at = time.monotonic()
            self.recovery_candidate_absolute = None
            self.recovery_candidate_mode = None
            self.limb_selector = LockedLimbSelector()
            self.lunar_registration = LunarTranslationTracker()
            self.bright_rim_relative.reset()
            self.lunar_registration.set_calibration_mode(self.calibration_active)
            self.registration_active = False
            if self.center_guard is not None:
                self.center_guard.camera_settings_changed()
        return True

    def set_locked_center_manual(self, roi_center, roi):
        """Re-anchor at a user-validated location (NOT a fresh measurement).

        The next frame must independently measure the dark limb before mount
        guiding or flash detection may treat this center as reliable.
        """
        x, y = map(float, roi_center)
        if not np.isfinite((x, y)).all() or not (0 <= x < roi[2] and 0 <= y < roi[3]):
            return False
        with self.lock:
            if self.locked_geometry is None:
                return False
            self.locked_center_absolute = (x + roi[0], y + roi[1])
            # Only explicit manual validation replaces the trusted reference.
            self.science_tracker = None
            self.last_template = None
            self.last_confirmed = None
            self.center_guard = TrustedCenterGuard(self.locked_center_absolute)
            self.center_guard.set_guiding_deadband(self.guiding_deadband)
            self.locked_angles = None
            self.locked_misses = 0
            self.recovery_candidate_absolute = None
            self.recovery_candidate_mode = None
            self.limb_selector = LockedLimbSelector()
            self.lunar_registration = LunarTranslationTracker()
            self.bright_rim_relative.reset()
            self.lunar_registration.set_calibration_mode(self.calibration_active)
            self.registration_active = False
            self.manual_center_pending = True
            self.manual_center_set_at = time.monotonic()
            self.stable_circle = None
            self.pending = None
        return True

    def unlock_geometry(self):
        with self.lock:
            self.locked_geometry = None
            self.original_locked_offsets = None
            self.science_tracker = None
            self.last_template = None
            self.last_confirmed = None
            self.original_locked_radius = None
            self.locked_center_absolute = None
            self.center_guard = None
            self.locked_angles = None
            self.locked_misses = 0
            self.recovery_candidate_absolute = None
            self.recovery_candidate_mode = None
            self.limb_selector = LockedLimbSelector()
            self.lunar_registration = LunarTranslationTracker()
            self.bright_rim_relative.reset()
            self.lunar_registration.set_calibration_mode(self.calibration_active)
            self.registration_active = False
            self.limb_recheck_requested = False
            self.manual_center_pending = False
            self.stable_circle = None
            self.last_good_geometry = None
            self.previous_roi = None

    def is_geometry_locked(self):
        with self.lock:
            return self.locked_geometry is not None

    def locked_radius(self):
        with self.lock:
            return float(self.locked_geometry['radius']) if self.locked_geometry is not None else None

    def resize_locked_radius(self, new_radius):
        """Resize circle and relative search boundary together; keep lock center."""
        with self.lock:
            frozen = self.locked_geometry
            if frozen is None or float(new_radius) < 25:
                return False
            r0 = float(frozen['radius'])
            r1 = float(new_radius)
            # Avoid a wildly incorrect change that could invalidate tracking.
            if frozen.get('provisional'):
                # Initial manual circle may be only an ROI-centered guess.
                # Allow broader resizing until the operator approves it.
                if r1 < .25*self.original_locked_radius or r1 > 2.5*self.original_locked_radius:
                    return False
            elif r1 < .65 * self.original_locked_radius or r1 > 1.35 * self.original_locked_radius:
                return False
            offsets = np.asarray(frozen['terminator_offsets'], float) * (r1/r0)
            if not validate_search_boundary((0,0,r1), offsets):
                return False
            new = dict(frozen)
            new['radius'] = r1
            new['terminator_offsets'] = offsets
            self.science_tracker = None
            self.last_template = None
            self.last_confirmed = None
            self.locked_geometry = new
            self.locked_angles = None
            if self.center_guard is not None:
                self.center_guard.camera_settings_changed()
            self.limb_selector = LockedLimbSelector()
            self.lunar_registration = LunarTranslationTracker()
            self.bright_rim_relative.reset()
            self.lunar_registration.set_calibration_mode(self.calibration_active)
            self.registration_active = False
            self.recovery_candidate_absolute = None
            self.recovery_candidate_mode = None
        return True

    def edit_locked_boundary(self, curve, roi):
        """Apply ROI-local manually shaped curve to persistent locked geometry."""
        with self.lock:
            frozen = self.locked_geometry
            absolute_center = self.locked_center_absolute
            if frozen is None or absolute_center is None:
                return False
            cx, cy = absolute_center[0]-roi[0], absolute_center[1]-roi[1]
            r = float(frozen['radius'])
            curve = np.asarray(curve, dtype=float)
            if not validate_search_boundary((cx,cy,r),curve):
                return False
            new = dict(frozen)
            new['terminator_offsets'] = curve - (cx,cy)
            self.locked_geometry = new
        return True

    def push_locked_boundary(self, delta_radius_fraction, dark_normal):
        """Shift only the approved orange boundary; no geometry reacquisition.

        Keep the manually validated circle radius/center, the locked geometry,
        and the tracker history untouched.  The endpoints stay on the limb.
        """
        with self.lock:
            frozen = self.locked_geometry
            if frozen is None:
                return False
            r = float(frozen['radius'])
            offsets = np.asarray(frozen['terminator_offsets'], float)
            proposed = shift_curve((0.,0.,r), offsets, dark_normal, delta_radius_fraction)
            if proposed is None or not validate_search_boundary((0.,0.,r), proposed):
                return False
            new = dict(frozen)
            new['terminator_offsets'] = proposed
            self.locked_geometry = new
        return True

    def reset_locked_edits(self):
        with self.lock:
            frozen = self.locked_geometry
            if frozen is None or self.original_locked_offsets is None:
                return False
            new = dict(frozen)
            new['radius'] = self.original_locked_radius
            self.science_tracker = None
            self.last_template = None
            self.last_confirmed = None
            new['terminator_offsets'] = self.original_locked_offsets.copy()
            self.locked_geometry = new
            self.locked_angles = None
            if self.center_guard is not None:
                self.center_guard.camera_settings_changed()
            self.limb_selector = LockedLimbSelector()
            self.lunar_registration = LunarTranslationTracker()
            self.bright_rim_relative.reset()
            self.lunar_registration.set_calibration_mode(self.calibration_active)
            self.registration_active = False
            self.recovery_candidate_absolute = None
            self.recovery_candidate_mode = None
        return True

    def submit(self, frame, roi, frame_time):
        with self.lock:
            if self.enabled:
                self.pending = (frame, tuple(roi), frame_time)
                self.wakeup.set()

    def set_enabled(self, enabled):
        with self.lock:
            self.enabled = enabled
            if not enabled:
                self.pending = None

    def set_margin(self, margin_frac):
        with self.lock:
            self.margin_frac = float(margin_frac)

    def set_phase_fraction(self, fraction):
        """Optional illuminated-fraction prior (consistency check only)."""
        with self.lock:
            self.phase_fraction = (None if fraction is None or not (0.0 <= float(fraction) <= 1.0)
                                   else float(fraction))

    def run(self):
        while not self.isInterruptionRequested():
            self.wakeup.wait(0.2)
            self.wakeup.clear()
            if self.isInterruptionRequested():
                break
            with self.lock:
                job, self.pending = self.pending, None
                enabled = self.enabled
                frozen = self.locked_geometry
                frozen_center = self.locked_center_absolute
                frozen_angles = self.locked_angles
                verify_for_mount = self.mount_verify_enabled
                selector = self.limb_selector
                registration = self.lunar_registration
                registration_was_active = self.registration_active
                registration_ready_after = self.registration_ready_after
                recheck = self.limb_recheck_requested
                self.limb_recheck_requested = False
                rebase = self.pending_verified_rebase
                self.pending_verified_rebase = False
                tracker = self.science_tracker
            if job is None or not enabled:
                continue
            frame, roi, frame_time = job
            if rebase and frozen is not None and self.center_guard is not None:
                # Performed by the detector thread, after independently verified
                # calibration OR guiding pulses. Neither registration reference
                # nor bright-halo offset should stay at an old mount position.
                cx, cy = self.center_guard.center
                rad = float(frozen['radius'])
                if registration.reference_roi is not None:
                    ox, oy = registration.reference_roi[:2]
                    registration.rebase_after_verified_pulse((cx-ox,cy-oy),rad)
                rel = self.bright_rim_relative
                if rel.roi is not None:
                    ox, oy = rel.roi[:2]
                    rel.rebase_after_verified_pulse((cx-ox,cy-oy),rad)
            # A manually placed center is a *prior*, never a measurement.
            # Do not inadvertently certify a queued pre-edit camera frame.
            if frozen is not None and self.manual_center_pending and frame_time <= self.manual_center_set_at:
                continue
            if frozen is not None and frame_time < registration_ready_after:
                # The last pre-change frame is not evidence for geometry at
                # the new exposure. Display the approved outline as stale.
                cx=frozen_center[0]-roi[0]
                cy=frozen_center[1]-roi[1]
                stale=dict(frozen)
                stale['circle']=(cx,cy,float(frozen['radius']))
                stale['terminator']=(frozen['terminator_offsets']+[cx,cy]).tolist()
                stale['stale']=True
                stale['method']='fixed_geometry_waiting_for_camera_settings'
                self.result_ready.emit(stale,roi,frame_time)
                continue
            if frozen is not None:
                # ROI origins are sensor-relative at the unchanged bin scale.
                # No geometry is ever re-fitted in this mode.
                x,y=frozen_center[0]-roi[0],frozen_center[1]-roi[1]
                r=float(frozen['radius'])
                if recheck:
                    selector.force_dark_retry()
                with self.lock:
                    recovery_candidate = self.recovery_candidate_absolute
                    recovery_mode = self.recovery_candidate_mode
                    prior_misses = self.locked_misses
                    may_recover = (prior_misses >= 1 and
                                   selector.pending is None and
                                   frame_time - self.last_recovery_attempt >= 1.8)
                measured = None
                recovering = recovery_candidate is not None
                source = None
                template_measurement = None
                use_template = (tracker is not None and tracker.matches(roi) and
                                abs(tracker.radius - r) <= 0.5)
                # Severely overexposed science images have a measurable outer
                # silhouette, but its absolute threshold position moves when
                # exposure/gain change. Register successive frames instead:
                # this preserves the operator-approved center and measures
                # only true movement of the observed lunar outline.
                sample = frame[::max(1, frame.shape[0]//180),
                               ::max(1, frame.shape[1]//180)]
                saturation = float(np.mean(sample >= 250))
                # Hysteresis avoids alternating between registration and the
                # dark/bright absolute limb estimators near the threshold.
                # Thin crescents can still have just 2% clipped ROI pixels.
                use_registration = (saturation >= 0.022 or
                                    (registration_was_active and saturation >= 0.010))
                try:
                    if recovering:
                        # Independent confirmation of a wider-area candidate
                        # from a DIFFERENT camera frame, using the same edge.
                        rx = recovery_candidate[0]-roi[0]
                        ry = recovery_candidate[1]-roi[1]
                        if recovery_mode == 'bright':
                            candidate = measure_locked_bright_limb(
                                frame, (rx,ry,r), search_radius=12)
                        else:
                            candidate = measure_locked_dark_limb(
                                frame, (rx,ry,r), search_radius=12,
                                reference_angles=None)
                        if (candidate is not None and
                            math.hypot(candidate[0]-rx,candidate[1]-ry)
                                <= max(9.0,0.025*r)):
                            measured = candidate
                            source = recovery_mode or 'dark'
                    elif use_template:
                        # v3.28: fixed science template from the exposure
                        # ladder; holds (stale) whenever it cannot verify.
                        template_measurement = tracker.measure(frame, frame_time)
                        if template_measurement is not None and template_measurement.verified:
                            tx, ty = template_measurement.center
                            measured = (tx, ty, float(template_measurement.ncc), None)
                            source = 'template'
                    elif use_registration:
                        candidate = registration.measure(frame, (x,y,r), roi, frame_time)
                        if candidate is not None:
                            mx, my, quality, _ = candidate
                            measured = (mx, my, quality, None)
                            source = 'registered'
                        else:
                            # A strongly saturated Moon still has a broad
                            # illuminated *outer* limb, even when the phase
                            # correlator cannot initialize (or loses its
                            # reference following an exposure change). Do not
                            # remain stuck indefinitely in "acquiring rim".
                            # Try a tight, FIXED-RADIUS physical rim fit. The
                            # center guard independently confirms agreement on
                            # later frames and constrains displacement from
                            # the operator-approved position. Never refit the
                            # radius/terminator from the saturated outline.
                            bright = measure_locked_bright_limb(
                                frame,(x,y,r),search_radius=12)
                            relative = self.bright_rim_relative.measure(
                                bright,(x,y),roi,frame_time,r)
                            if relative is not None:
                                # The physical center is anchored to the
                                # manually approved geometry; the halo's
                                # fixed positional bias is SUBTRACTED, not
                                # accumulated as apparent Moon movement.
                                measured=(relative[0],relative[1],
                                          float(bright[2]),bright[3])
                                source = 'bright'
                    else:
                        matched = selector.measure(
                            frame, (x,y,r), frame_time,
                            reference_angles=(frozen_angles if selector.mode == 'dark'
                                              else None),
                            search_radius=12 if self.manual_center_pending else 16)
                        if matched is not None:
                            measured, source = matched[:4], matched[4]
                except Exception:
                    traceback.print_exc()
                    measured = None
                recovery_found = None
                recovery_source = None
                if (measured is None and not recovering and may_recover and not use_template and
                        (not use_registration or self.calibration_active)):
                    # Try the DARK limb first, but a missing dark limb must
                    # never permanently prevent a bright-limb recovery.
                    # This expensive wider search runs only after lost frames.
                    try:
                        wide = (min(130, max(60, int(0.24*r))) if self.calibration_active
                                else min(72, max(40, int(0.17*r))))
                        recovery_found = measure_locked_dark_limb(
                            frame, (x,y,r), search_radius=wide,
                            reference_angles=None)
                        if recovery_found is not None:
                            recovery_source = 'dark'
                        else:
                            recovery_found = measure_locked_bright_limb(
                                frame, (x,y,r), search_radius=wide)
                            if recovery_found is not None:
                                recovery_source = 'bright'
                    except Exception:
                        traceback.print_exc()
                with self.lock:
                    if (self.locked_geometry is not frozen or
                            self.limb_selector is not selector or
                            self.lunar_registration is not registration or
                            self.science_tracker is not tracker):
                        continue  # User changed the lock while measurement ran.
                    self.registration_active = use_registration
                    self.last_template = template_measurement
                    if measured is None:
                        self.locked_misses += 1
                        if may_recover:
                            self.last_recovery_attempt = frame_time
                        if recovering and self.locked_misses > 4:
                            self.recovery_candidate_absolute = None
                            self.recovery_candidate_mode = None
                        elif recovery_found is not None:
                            self.recovery_candidate_absolute = (
                                float(recovery_found[0]+roi[0]),
                                float(recovery_found[1]+roi[1]))
                            self.recovery_candidate_mode = recovery_source
                        answer = dict(frozen)
                        answer['circle']=(x,y,r)
                        answer['terminator']=(frozen['terminator_offsets']+[x,y]).tolist()
                        answer['stale']=True
                        if template_measurement is not None:
                            answer['center_guard_status'] = template_measurement.reason
                        answer['method']=('fixed_geometry_template_unverified'
                                         if use_template else
                                         'fixed_geometry_registering_saturated_rim'
                                         if use_registration else
                                         'fixed_geometry_recovery_pending'
                                         if self.recovery_candidate_absolute is not None
                                         else 'fixed_geometry_limb_lost')
                    else:
                        mx,my,confidence,angles=measured
                        # The optical detector reports a candidate. It is NOT
                        # authorized to move a user-approved circle on its own:
                        # confirm across separate images and enforce a spatial
                        # leash relative to the saved physical-limb reference.
                        decision = (self.center_guard.measure(
                            (mx+roi[0], my+roi[1]), source, frame_time, r)
                            if self.center_guard is not None else None)
                        if decision is None or not decision.accepted:
                            self.locked_misses += 1
                            answer=dict(frozen)
                            answer['circle']=(x,y,r)
                            answer['terminator']=(frozen['terminator_offsets']+[x,y]).tolist()
                            answer['stale']=True
                            answer['method']='fixed_geometry_center_unconfirmed'
                            answer['center_guard_status']=(decision.reason if decision else 'no trusted anchor')
                            answer['limb_source']=source
                            # Do not push the next search toward this untrusted
                            # candidate or let it update the angle reference.
                            self.recovery_candidate_absolute=None
                            self.recovery_candidate_mode=None
                        else:
                            approved_x, approved_y = decision.center
                            mx, my = approved_x-roi[0], approved_y-roi[1]
                            if recovering:
                                selector.mode = source
                                selector.pending = None
                            self.manual_center_pending = False
                            self.locked_center_absolute=(approved_x,approved_y)
                            self.last_confirmed = dict(frame=frame, center=(mx, my),
                                                       roi=tuple(roi), time=frame_time)
                            if self.calibration_active and use_registration and source != 'registered':
                                # A separately confirmed dark/bright recovery
                                # restored a center lost by registration. Seed a
                                # *new* saturated-rim reference from that image
                                # instead of continuing to use the stale one.
                                if not registration.seed_from_confirmed_frame(
                                        frame, (mx,my,r), roi, frame_time):
                                    registration.reset()
                            self.locked_angles=angles
                            self.locked_misses=0
                            self.recovery_candidate_absolute=None
                            self.recovery_candidate_mode=None
                            answer={k:v for k,v in frozen.items()
                                    if k not in ('terminator_offsets','radius')}
                            answer['circle']=(mx,my,r)
                            answer['terminator']=(frozen['terminator_offsets']+[mx,my]).tolist()
                            answer['quality']=confidence
                            answer['method']=('fixed_geometry_science_template'
                                              if source == 'template' else
                                              'fixed_geometry_registered_outer_limb'
                                              if source == 'registered' else
                                              'fixed_geometry_bright_limb_fallback'
                                              if source == 'bright' else
                                              'fixed_geometry_dark_limb')
                            answer['limb_source']=source
                            answer['center_guard_status']=decision.reason
                            answer['stale']=False
                # v3.28: a held/lost centre must not be permanent.  After a
                # short hold, search the whole frame (known radius) with two
                # independent methods and re-anchor the trusted centre when
                # they agree; the locked trackers then confirm it as usual.
                if answer.get('stale'):
                    with self.lock:
                        if self.hold_started is None:
                            self.hold_started = frame_time
                        held = frame_time - self.hold_started
                        reference = self.last_confirmed
                        allowed = (not self.manual_center_pending and
                                   self.locked_geometry is frozen and
                                   held >= self.reacquire_after_s)
                    if allowed:
                        try:
                            if (reference is not None and
                                    tuple(reference['roi']) != tuple(roi)):
                                reference = None
                            ref_local = (None if reference is None else
                                         dict(frame=reference['frame'],
                                              center=reference['center']))
                            found, note = self.reacquirer.attempt(frame, r, frame_time, ref_local)
                        except Exception:
                            traceback.print_exc()
                            found, note = None, 're-acquisition error'
                        with self.lock:
                            if self.locked_geometry is not frozen:
                                continue
                            if found is not None:
                                fx, fy = found
                                self.locked_center_absolute = (fx + roi[0], fy + roi[1])
                                self.center_guard = TrustedCenterGuard(self.locked_center_absolute)
                                self.center_guard.set_guiding_deadband(self.guiding_deadband)
                                self.center_guard.set_calibration_mode(self.calibration_active)
                                self.limb_selector = LockedLimbSelector()
                                self.lunar_registration = LunarTranslationTracker()
                                self.lunar_registration.set_calibration_mode(self.calibration_active)
                                self.bright_rim_relative.reset()
                                self.locked_angles = None
                                self.locked_misses = 0
                                self.recovery_candidate_absolute = None
                                self.recovery_candidate_mode = None
                                self.hold_started = None
                                self.reacquisitions += 1
                                if self.science_tracker is not None:
                                    self.science_tracker.last_center = (fx, fy)
                                    self.science_tracker.history.clear()
                                answer = dict(frozen)
                                answer.pop('terminator_offsets', None)
                                answer.pop('radius', None)
                                answer['circle'] = (fx, fy, r)
                                answer['terminator'] = (frozen['terminator_offsets'] + [fx, fy]).tolist()
                                answer['stale'] = True
                                answer['method'] = 'fixed_geometry_reacquired'
                                answer['center_guard_status'] = (
                                    'Moon ' + note + '; confirming on the next frames')
                            else:
                                answer['center_guard_status'] = (
                                    str(answer.get('center_guard_status', '')) + '; ' + note)
                else:
                    with self.lock:
                        self.hold_started = None
                    self.reacquirer.reset()
                if verify_for_mount:
                    # An independently verified physical limb center may be used for
                    # mount calibration even when the ORANGE terminator is
                    # provisional. This does not approve flash monitoring.
                    verified = (not answer.get('stale', False) and
                                self._verify_limb_center(frame, answer, source or 'dark'))
                    answer['mount_verified'] = bool(verified)
                    if not verified:
                        answer['mount_verify_reason'] = (
                            'physical limb has not been confirmed (' +
                            str(answer.get('method', 'unknown')) + ')'
                            if answer.get('stale') else
                            'independent ' + str(source or 'dark') + ' rim check failed')
                with self.lock:
                    if self.locked_geometry is not frozen:
                        continue  # Never emit a pre-edit/pre-unlock guide measurement.
                self.result_ready.emit(answer,roi,frame_time)
                continue
            if roi != self.previous_roi:
                self.stable_circle = None
                self.last_good_circle_at = 0.0
                self.last_good_geometry = None
                self.last_good_geometry_at = 0.0
                self.previous_roi = roi
            try:
                answer = None if frame is None else detect_moon(frame, dark_margin_frac=self.margin_frac,
                                     prior_circle=self.stable_circle,
                                     illuminated_fraction=self.phase_fraction)
            except Exception:
                traceback.print_exc()  # Do not silently conceal detector regressions.
                answer = None
            # Without a locked/approved reference there is no trusted phase
            # boundary, even if a provisional circle already exists.
            # Extremely clipped images cannot locate the terminator even if
            # the bright silhouette yields a credible circle. Show the red
            # circle only, explicitly provisional, not an invented orange line.
            robust_answer = answer is not None and str(answer.get('method', '')).startswith('robust_limb_v328')
            if (answer is not None and frame is not None and frame.ndim == 2
                    and not robust_answer):
                # The v3.28 fitter models clipping explicitly and reports its
                # own boundary validity; this blanket rule is for legacy fits.
                from automatic_geometry import frame_brightness
                exposure = frame_brightness(frame)
                if exposure['valid'] and exposure['saturated_fraction'] > .55:
                    answer = dict(answer, terminator=[], provisional=True,
                                  method='overexposed_circle_only_unverified',
                                  note='Reduce gain/exposure for terminator acquisition')
            # Never publish geometry that extends beyond the lunar limb, even
            # if a future fitting routine accidentally returns it.
            if answer is not None and answer.get('terminator'):
                if not validate_search_boundary(answer['circle'], answer['terminator']):
                    answer['terminator'] = []
                elif robust_answer:
                    # Already a single physical conic plus darkward-only local
                    # corrections; re-smoothing would discard horn clearance.
                    pass
                else:
                    # The ordinary fast fitter sometimes bends a curve back
                    # toward the horns. Project its broad shape onto ONE
                    # physically smooth conic. Never modify the manually
                    # edited geometry; this branch is unlocked fitting only.
                    smooth = regularize_automatic_boundary(
                        answer['circle'], answer['terminator'])
                    answer['terminator'] = ([] if smooth is None else smooth.tolist())
            if answer is not None:
                new = np.asarray(answer['circle'], dtype=float)
                if self.stable_circle is None:
                    self.stable_circle = tuple(new)
                else:
                    old = np.asarray(self.stable_circle)
                    radius_change = abs(new[2] - old[2]) / max(1., old[2])
                    center_jump = np.linalg.norm(new[:2] - old[:2]) / max(1., old[2])
                    # Reject implausible geometry jumps, but allow real drift.
                    if radius_change < 0.13 and center_jump < 0.18:
                        # Center tracks drift, radius is nearly constant.
                        updated = old + (new-old) * np.array([0.48, 0.48, 0.015])
                        self.stable_circle = tuple(updated)
                    else:
                        answer = None
                if answer is not None:
                    answer['circle'] = self.stable_circle
                    self.last_good_circle_at = frame_time
                    if answer.get('terminator') and validate_search_boundary(
                            answer['circle'], answer['terminator']):
                        self.last_good_geometry = dict(answer)
                        self.last_good_geometry_at = frame_time
            # A weak/overexposed frame can temporarily lose the ellipse fit.
            # Continue drawing the LAST VERIFIED arc, but flag it stale: neither
            # flash detection nor mount tracking may consume this holdover.
            hold_seconds = 4.0
            if (self.last_good_geometry is not None and
                    frame_time - self.last_good_geometry_at < hold_seconds and
                    (answer is None or not answer.get('terminator'))):
                answer = dict(self.last_good_geometry)
                answer['stale'] = True
                answer['stale_age_s'] = max(0., frame_time - self.last_good_geometry_at)
                answer['circle'] = self.stable_circle
            elif answer is None and self.stable_circle is not None and frame_time - self.last_good_circle_at < hold_seconds:
                answer = dict(circle=self.stable_circle, terminator=[],
                              quality=0, effective_margin_frac=0., stale=True)
            if verify_for_mount and answer is not None:
                answer['mount_verified'] = (not answer.get('provisional', False) and
                                                self._verify_limb_center(frame, answer))
            self.result_ready.emit(answer, roi, frame_time)


class GeometryProbeWorker(QThread):
    """Serial background geometry fitting; never blocks camera or GUI threads."""
    probe_ready = Signal(object, int)

    def __init__(self):
        super().__init__()
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._pending = None

    def submit(self, frame, roi, settings, token):
        with self._lock:
            # Latest-only queue: never accumulate full-ROI buffers when the
            # first fit takes longer than the sample interval.
            self._pending = (frame, tuple(roi), dict(settings), int(token))
            self._wake.set()

    def run(self):
        while not self.isInterruptionRequested():
            self._wake.wait(.20)
            self._wake.clear()
            with self._lock:
                item, self._pending = self._pending, None
            if item is None or self.isInterruptionRequested():
                continue
            frame, roi, settings, token = item
            try:
                observation = examine_frame(
                    frame, roi, settings['exposure_us'], settings['gain'],
                    settings.get('captured_monotonic'),
                    dark_margin_frac=settings.get('dark_margin_frac', .03),
                    captured_utc=settings.get('captured_utc'),
                    phase_fraction=settings.get('phase_fraction'),
                    fitter=settings.get('geometry_fitter','legacy'))
            except Exception as exc:
                observation = dict(roi=roi, exposure_us=settings['exposure_us'],
                                   gain=settings['gain'], timestamp=settings.get('captured_monotonic'),
                                   brightness=dict(valid=False, saturated_fraction=0.),
                                   fit=None, valid=False, error=str(exc))
            observation['captured_utc'] = settings.get('captured_utc')
            self.probe_ready.emit(observation, token)

    def stop(self):
        self.requestInterruption()
        self._wake.set()


class MainWindow(QMainWindow):
    def __init__(self, camera_id, width, height, initial_bin=1, camera_factory=None):
        super().__init__()
        self.setWindowTitle(f'Lunar Flash Viewer v{APP_VERSION} — robust Moon geometry')
        self.resize(1350, 850)
        self.session_start_utc = dt.datetime.now(dt.timezone.utc)
        # Low-volume audit trail of locked-center decisions, useful if an
        # apparent lunar center drifts after minutes of otherwise stable data.
        # No full frames are retained and logging runs only at state changes
        # or every five seconds. Written to the session JSON on clean exit.
        self.geometry_tracking_log = []
        self._last_geometry_audit = None
        self.latest_image = None
        self.latest_source_size = None
        self.roi = (0, 0, width or 0, height or 0)
        self.sensor_width = width or 0
        self.sensor_height = height or 0
        self.camera_name = 'Camera'
        self.format_name = 'RAW8'
        self.bin_factor = int(initial_bin)
        self.high_speed_enabled = False
        self.high_speed_supported = False  # Always defined, even if auto-geometry finishes early.
        self.fps = 0.0
        self.dropped = 0
        self.analysis_dropped = 0
        self.analysis_processed = 0
        self.analysis_evaluated = 0
        self.analysis_received = 0
        self.analysis_queued = 0
        self.analysis_fps = 0.0
        self.saved_event_counts = {'likely_pixel_error': 0, 'likely_satellite': 0, 'strong_candidate': 0}
        self.mount_speed_ready = False
        self.detected_roi = None
        self.exp_min, self.exp_max = 32, 1000000
        self.gain_min, self.gain_max = 0, 600
        self.dark_margin_frac = 0.03
        self.auto_geom = None
        self.auto_geom_token = 0
        self.auto_geom_history = []
        self.exposure_ramp = None          # v3.28 exposure ladder in progress
        self.exposure_ramp_history = []
        self.auto_geom_accepted = None
        self.auto_geom_probe_busy = False
        self.auto_geom_ready = False
        self.flash_worker = FlashWorker()
        self.flash_worker.event_saved.connect(self.on_event_saved)
        self.flash_worker.message.connect(self.on_flash_message)
        self.flash_worker.counters.connect(self.on_flash_counters)
        # Start worker threads only after GUI and mount backend setup succeed.
        # An exception during window construction must not leave a live
        # QThread behind (which can abort Python on Qt teardown).

        self.canvas = ImageCanvas()
        self.canvas.roi_selected.connect(self.on_roi_selected)
        self.scroll = QScrollArea()
        self.scroll.setWidget(self.canvas)
        self.scroll.setWidgetResizable(False)
        self.scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.scroll.setStyleSheet('QScrollArea { background: #111; }')

        self.select_roi_button = QPushButton('Select ROI (drag)')
        self.select_roi_button.setCheckable(True)
        self.select_roi_button.toggled.connect(self.on_select_toggled)
        self.reset_roi_button = QPushButton('Full sensor / Reset ROI')
        self.reset_roi_button.clicked.connect(self.reset_roi_to_full_sensor)
        self.zoom_label = QLabel('Zoom: Fit (100%)')
        self.zoom_slider = QSlider(Qt.Orientation.Horizontal)
        self.zoom_slider.setRange(25, 400)
        self.zoom_slider.setValue(100)
        self.zoom_slider.setTickInterval(25)
        self.zoom_slider.valueChanged.connect(self.update_zoom)
        self.zoom_reset = QPushButton('Fit')
        self.zoom_reset.clicked.connect(lambda: self.zoom_slider.setValue(100))

        self.detect_checkbox = QCheckBox('Auto-detect Moon')
        self.detect_checkbox.setChecked(True)
        self.detect_checkbox.toggled.connect(self.on_detection_toggled)
        self.circle_checkbox = QCheckBox('Red lunar limb')
        self.circle_checkbox.setChecked(True)
        self.circle_checkbox.toggled.connect(self.toggle_overlays)
        self.term_checkbox = QCheckBox('Orange search boundary')
        self.term_checkbox.setChecked(True)
        self.term_checkbox.toggled.connect(self.toggle_overlays)
        self.detect_status = QLabel('Moon: searching…')
        self.detect_status.setWordWrap(True)
        self.geometry_lock = QCheckBox('Lock Moon geometry (radius + orange boundary)')
        self.geometry_lock.setToolTip('First adjust the automatic fit until satisfied, then lock it. '
                                      'Only the Moon center moves; the radius and terminator shape remain fixed. '
                                      'A geometry lock survives an ROI crop but is cleared by binning changes.')
        self.geometry_lock.toggled.connect(self.on_geometry_lock_toggled)
        self.geometry_lock.setEnabled(False)
        self.geometry_lock.setToolTip(
            'Lock whenever a camera preview is available, even after a failed deep fit. '
            'If no verified boundary exists, a provisional full-width editable line is used. '
            'Manual geometry requires separate approval before detecting flashes or guiding.')
        self.approve_manual_geometry = QPushButton('Approve manually adjusted boundary')
        self.approve_manual_geometry.setToolTip(
            'Confirm the radius and editable orange line. This does NOT authorize mount '
            'motion until a fresh dark-limb measurement succeeds.')
        self.approve_manual_geometry.setEnabled(False)
        self.approve_manual_geometry.clicked.connect(self.on_approve_manual_geometry)
        self.radius_label = QLabel('Locked circle radius (ROI pixels)')
        self.radius_spin = QSpinBox()
        self.radius_spin.setRange(25, 12000)
        self.radius_spin.setSingleStep(1)
        self.radius_spin.setSuffix(' px')
        self.radius_spin.setEnabled(False)
        self.radius_spin.valueChanged.connect(self.on_locked_radius_changed)
        self.boundary_edit = QCheckBox('Edit orange boundary (drag cyan points)')
        self.boundary_edit.setEnabled(False)
        self.boundary_edit.toggled.connect(self.on_boundary_edit_toggled)
        self.boundary_shift = QDoubleSpinBox()
        self.boundary_shift.setRange(-20.0, 20.0)
        self.boundary_shift.setDecimals(1)
        self.boundary_shift.setSingleStep(0.5)
        self.boundary_shift.setSuffix(' % radius')
        self.boundary_shift.setToolTip('Positive pushes the whole orange search boundary toward the dark hemisphere; negative moves it toward the lit side. Endpoints stay on the red circle. Available only after geometry lock.')
        self.boundary_shift.setEnabled(False)
        self.boundary_shift.valueChanged.connect(self.on_boundary_shift_changed)
        self.boundary_shift_label = QLabel('Push entire orange line (− bright / + dark):')
        self.boundary_shift_label.setWordWrap(True)
        self.boundary_dark_normal = None
        self.boundary_shift_previous = 0.0
        self.canvas.boundary_edited.connect(self.on_boundary_edited)
        self.canvas.boundary_edit_started.connect(self.on_boundary_edit_started)
        self.edit_circle = QCheckBox('Move locked red circle (drag inside circle)')
        self.edit_circle.setEnabled(False)
        self.edit_circle.toggled.connect(self.on_edit_circle_toggled)
        self.canvas.circle_drag_started.connect(self.on_circle_drag_started)
        self.canvas.circle_center_previewed.connect(self.on_circle_center_previewed)
        self.accept_circle = QPushButton('Validate manually positioned circle')
        self.accept_circle.setEnabled(False)
        self.accept_circle.clicked.connect(self.on_accept_circle)
        self.cancel_circle = QPushButton('Cancel manual circle move')
        self.cancel_circle.setEnabled(False)
        self.cancel_circle.clicked.connect(self.on_cancel_circle)
        self.pending_circle_center = None
        self.reset_manual_edits = QPushButton('Reset circle / orange edits')
        self.reset_manual_edits.setEnabled(False)
        self.reset_manual_edits.clicked.connect(self.on_reset_manual_edits)

        self.margin_label = QLabel('Minimum dark-side margin: 3.0% radius')
        self.margin_slider = QSlider(Qt.Orientation.Horizontal)
        self.margin_slider.setRange(0, 80)
        self.margin_slider.setValue(30)
        self.margin_slider.setTickInterval(10)
        self.margin_slider.valueChanged.connect(self.margin_changed)
        # Automatic geometry acquisition runs only on demand, *before* survey
        # monitoring. Its multi-frame fit is offered for inspection and manual
        # correction; no unattended mount pulses are sent in this first stage.
        # Moon phase is precomputed from UTC (default), or from an explicit
        # operator-specified lunar age. It is fixed throughout each acquisition.
        self.moon_phase_mode = QComboBox()
        self.moon_phase_mode.addItem('Automatic from capture UTC', 'utc')
        self.moon_phase_mode.addItem('Manual Moon age (days)', 'age')
        self.moon_age_spin = QDoubleSpinBox()
        self.moon_age_spin.setRange(0.00, 29.52)
        self.moon_age_spin.setDecimals(2)
        self.moon_age_spin.setSingleStep(0.25)
        self.moon_age_spin.setValue(5.00)
        self.moon_age_spin.setSuffix(' days')
        self.moon_age_spin.setEnabled(False)
        self.moon_phase_label = QLabel('Moon phase: computing from UTC…')
        self.moon_phase_label.setWordWrap(True)
        self.moon_phase_picture = QLabel()
        self.moon_phase_picture.setFixedSize(104, 104)
        self.moon_phase_picture.setToolTip('Illustrative Moon phase only. Camera rotation/mirroring is inferred from the image.')
        self.moon_phase_mode.currentIndexChanged.connect(self.update_moon_phase_ui)
        self.moon_age_spin.valueChanged.connect(self.update_moon_phase_ui)
        self.update_moon_phase_ui()

        self.auto_geom_start = QPushButton('Auto-find Moon geometry')
        self.auto_geom_start.setEnabled(False)
        self.auto_geom_start.clicked.connect(self.start_auto_geometry)
        self.auto_geom_cancel = QPushButton('Cancel geometry acquisition')
        self.auto_geom_cancel.setEnabled(False)
        self.auto_geom_cancel.clicked.connect(lambda _checked=False: self.cancel_auto_geometry())
        self.auto_geom_accept = QPushButton('Accept proposed geometry and lock')
        self.auto_geom_accept.setEnabled(False)
        self.auto_geom_accept.clicked.connect(self.accept_auto_geometry)
        self.auto_geom_status = QLabel('Automatic setup: ready when camera connects')
        self.auto_geom_status.setWordWrap(True)
        self.ramp_checkbox = QCheckBox('Exposure ladder: carry locked geometry to new exposure/gain')
        self.ramp_checkbox.setChecked(True)
        self.ramp_checkbox.setToolTip(
            'With locked geometry, exposure/gain changes are applied in steps of at most 1.8x '
            'brightness. Each step is registered against the previous frame scaled by the '
            'measured brightness ratio, so the true lunar centre measured at low exposure '
            'is carried into saturation and glare. Afterwards the Moon is tracked against '
            'a science-exposure template, checked by an earthshine-limb fit when visible.')

        self.format_label = QLabel('Camera bit depth:')
        self.format_combo = QComboBox()
        self.format_combo.addItem('8-bit (RAW8)', asi.ASI_IMG_RAW8)
        self.format_combo.addItem('Maximum (RAW16)', asi.ASI_IMG_RAW16)
        self.format_combo.setEnabled(False)
        self.format_combo.currentIndexChanged.connect(self.format_changed)
        self.bin_label = QLabel('Sensor binning:')
        self.bin_combo = QComboBox()
        self.bin_combo.addItem('Bin1 — full resolution', 1)
        self.bin_combo.addItem('Bin2 — 2×2 sensor binning', 2)
        self.bin_combo.setCurrentIndex(1 if initial_bin == 2 else 0)
        self.bin_combo.setEnabled(False)
        self.bin_combo.currentIndexChanged.connect(self.bin_changed)
        self.high_speed_checkbox = QCheckBox('High-speed sensor readout')
        self.high_speed_checkbox.setEnabled(False)
        self.high_speed_checkbox.setToolTip(
            'Use the ASI SDK high-speed ADC mode (ZWO cameras only). May reduce ADC precision '
            'and increase noise.')
        self.high_speed_checkbox.toggled.connect(self.high_speed_changed)
        self.high_speed_label = QLabel('High-speed: checking camera support…')
        self.high_speed_label.setWordWrap(True)

        self.exp_label = QLabel('Exposure: —')
        self.exp_slider = QSlider(Qt.Orientation.Horizontal)
        self.exp_slider.setEnabled(False)
        self.exp_slider.valueChanged.connect(self.exposure_changed)
        self.gain_label = QLabel('Gain: —')
        self.gain_slider = QSlider(Qt.Orientation.Horizontal)
        self.gain_slider.setEnabled(False)
        self.gain_slider.valueChanged.connect(self.gain_changed)
        self.fps_label = QLabel('Camera FPS: —')
        self.gps_label = QLabel('GPS: —')
        self.gps_label.setWordWrap(True)
        self.gps_label.setToolTip('QHY174M-GPS: exposure start/end times from the camera GPS, saved per '
                                  'frame in event files. "Delay" is how long frames take to reach the '
                                  'PC after the exposure ends (host clock minus GPS).')
        self.gps_label.setVisible(False)
        self.fps_label.setStyleSheet('font-weight: bold; font-size: 17px;')
        self.camera_temp_label = QLabel('Sensor: — °C')
        self.cooler_power_label = QLabel('Cooler power: —')
        self.cooler_checkbox = QCheckBox('Enable camera cooler')
        self.cooler_checkbox.setEnabled(False)
        self.target_temp = QSpinBox()
        self.target_temp.setSuffix(' °C target')
        self.target_temp.setRange(-40, 30)
        self.target_temp.setValue(-10)
        self.target_temp.setEnabled(False)
        self.cooler_checkbox.toggled.connect(self.cooler_changed)
        self.target_temp.valueChanged.connect(self.target_temp_changed)
        self.status_label = QLabel('Starting camera…')
        self.stop_button = QPushButton('Stop and exit')
        self.stop_button.clicked.connect(self.close)

        # A narrow, scrollable FireCapture-style left column keeps the video large.
        self.ekos = EkosPulseBridge()  # Default Linux backend retained.
        self.mount_backend_name = 'Ekos D-Bus' if sys.platform.startswith('linux') else 'No mount (camera only)'
        self.ekos_future = None
        self.ekos_kind = None
        self.calibration_step = None
        self.calibration_preflight_until = None  # Verified center BEFORE any pulse.
        self.calibration_samples = {}
        self.calibration_matrix = None
        self.calibration_mode = None      # v3.28: 'guide' or 'motion' used to calibrate
        self.calibration_guide_ms = 2000
        self.latest_moon = None  # (x, y, timestamp), in current camera ROI coordinates
        self.tracking_target = None
        self.last_correction = 0.0
        self.settle_until = 0.0
        self.calibration_baseline = None
        self.calibration_direction = None
        self.calibration_started = 0.0
        self.calibration_step_started = 0.0
        self.calibration_recovering = False
        self.calibration_last_position = None
        self.tracking_pulse_queue = []
        self.tracking_error_count = 0
        self.tracking_verified = None  # verified center + capture time
        self.tracking_failure_reason = 'awaiting fresh independent lunar-limb measurement'
        self.tracking_post_pulse = None  # expected response, pre-pulse error, pulse end
        self.tracking_measurements = []
        self.tracking_last_checked = None
        self.tracking_pulses_without_progress = 0
        # v3.28: after a sudden jump guiding pauses (no pulses) until the Moon
        # is reliably found again, then recentres automatically.
        self.tracking_reconfirm = None     # dict(since, reason) while paused
        self.tracking_jump_times = []      # monotonic times of jump pauses
        self.tracking_recoveries = 0
        self.tracking_history = []         # verified (x, y, t) of the last ~5 s
        self.backlash_ms = {'N':0., 'S':0., 'E':0., 'W':0.}
        self.previous_track_direction = {'NS': None, 'EW': None}
        self.calibration_responses = {}
        self.calibration_sequence = ['N','N','S','S','N','N','E','E','W','W','E','E']

        sidebar_widget = QWidget()
        sidebar = QVBoxLayout(sidebar_widget)
        sidebar.setContentsMargins(9, 9, 9, 9)
        sidebar.setSpacing(9)
        sidebar_widget.setMinimumWidth(315)

        def group(title, widgets):
            container = QGroupBox(title)
            group_layout = QVBoxLayout(container)
            group_layout.setSpacing(5)
            for widget in widgets:
                group_layout.addWidget(widget)
            sidebar.addWidget(container)
            return container

        group('CAMERA', [self.fps_label, self.gps_label, self.format_label, self.format_combo,
                         self.bin_label, self.bin_combo,
                         self.high_speed_checkbox, self.high_speed_label,
                         self.exp_label, self.exp_slider, self.gain_label, self.gain_slider])
        group('CAMERA COOLING', [self.camera_temp_label, self.cooler_power_label,
                                 self.cooler_checkbox, self.target_temp])
        group('VIEW / ROI', [self.zoom_label, self.zoom_slider, self.zoom_reset,
                             self.select_roi_button, self.reset_roi_button])
        group('MOON DETECTION', [self.detect_checkbox, self.circle_checkbox,
                                 self.term_checkbox, self.margin_label, self.margin_slider,
                                 QLabel('Phase source for automatic geometry'),
                                 self.moon_phase_mode, self.moon_age_spin,
                                 self.moon_phase_label, self.moon_phase_picture,
                                 self.auto_geom_start, self.auto_geom_cancel,
                                 self.auto_geom_accept, self.auto_geom_status, self.ramp_checkbox,
                                 self.geometry_lock, self.approve_manual_geometry, self.radius_label, self.radius_spin,
                                 self.edit_circle, self.accept_circle, self.cancel_circle,
                                 self.boundary_edit, self.boundary_shift_label, self.boundary_shift, self.reset_manual_edits, self.detect_status])

        self.mount_backend_combo = QComboBox()
        if sys.platform.startswith('linux'):
            self.mount_backend_combo.addItem('Ekos D-Bus')
        self.mount_backend_combo.addItem('ASCOM Alpaca (network / all platforms)')
        if sys.platform == 'win32':
            self.mount_backend_combo.addItem('ASCOM COM (Windows)')
        self.mount_backend_combo.addItem('No mount (camera only)')
        if sys.platform != 'linux':
            self.mount_backend_combo.setCurrentText('No mount (camera only)')
        self.mount_backend_combo.currentTextChanged.connect(self.mount_backend_changed)
        self.mount_device = QComboBox()
        self.mount_device.setEditable(True)
        self.mount_device.addItem('')
        self.mount_device.lineEdit().setPlaceholderText('Ekos device name (optional)')
        self.mount_address = QLineEdit()
        self.mount_address.setPlaceholderText('Alpaca: http://HOST:11111/0 | COM: driver ProgID')
        self.connect_ekos_button = QPushButton('Connect mount')
        self.connect_ekos_button.clicked.connect(self.connect_ekos)
        self.ekos_status = QLabel('Mount: disconnected')
        self.ekos_status.setWordWrap(True)
        self.mount_slew_label = QLabel('CEM70 slew speed: 8× (applied on connection)')
        self.mount_slew_slider = QSlider(Qt.Orientation.Horizontal)
        self.mount_slew_slider.setRange(0, 8)
        self.mount_slew_slider.setValue(2)
        self.mount_slew_slider.setTickInterval(1)
        self.mount_slew_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.mount_slew_slider.valueChanged.connect(self.mount_speed_preview)
        self.mount_slew_slider.sliderReleased.connect(self.mount_speed_commit)
        self.pulse_duration = QSpinBox()
        self.pulse_duration.setRange(50, 200)
        self.pulse_duration.setValue(50)
        self.pulse_duration.setSuffix(' ms')
        self.pulse_duration.setToolTip('Length of manual N/S/E/W moves and of calibration steps '
                                       'when corrections use 8x slew motion.')
        # v3.28: firmware-timed guide pulses at the mount guide rate are the
        # default correction method; 8x timed slews remain available.
        self.correction_mode = QComboBox()
        self.correction_mode.addItem('Guide pulses (mount guide rate)', 'guide')
        self.correction_mode.addItem('8× slew motion (v3.27 method)', 'motion')
        self.correction_mode.setToolTip(
            'Guide pulses are timed by the mount itself at its guide rate '
            '(typically 0.5× sidereal): small, repeatable moves every ~2 s that '
            'never make the Moon jump.  8× slew motion is timed by this PC and '
            'moves ~15× faster.  Changing the method requires a new calibration.')
        self.correction_mode.currentIndexChanged.connect(self.on_correction_mode_changed)
        self.guide_cal_pulse = QSpinBox()
        self.guide_cal_pulse.setRange(100, 6000)
        self.guide_cal_pulse.setSingleStep(250)
        self.guide_cal_pulse.setValue(2000)
        self.guide_cal_pulse.setSuffix(' ms guide calibration step')
        self.guide_cal_pulse.setToolTip(
            'Guide-pulse calibration step.  Aim for 5-12 px of movement.  After a '
            'reversal the step is repeated until backlash is taken up; it is '
            'lengthened (up to 6 s) only if the engaged mount moves the Moon '
            'less than 3 px, and halved (down to 100 ms) if one pulse moves it too far.')
        self.manual_panel = QWidget()
        manual_grid = QGridLayout(self.manual_panel)
        self.motion_buttons = {}
        for direction, row, column in [('N', 0, 1), ('W', 1, 0), ('E', 1, 2), ('S', 2, 1)]:
            button = QPushButton(direction)
            button.setEnabled(False)
            button.clicked.connect(lambda _checked=False, d=direction: self.manual_pulse(d))
            self.motion_buttons[direction] = button
            manual_grid.addWidget(button, row, column)
        self.stop_tracking_button = QPushButton('STOP TRACKING / MOUNT')
        self.stop_tracking_button.clicked.connect(self.emergency_stop)
        self.stop_tracking_button.setStyleSheet('font-weight:bold; color:#d64242;')
        self.calibrate_button = QPushButton('Calibrate N / S / E / W')
        self.calibrate_button.setEnabled(False)
        self.calibrate_button.clicked.connect(self.start_calibration)
        self.lock_button = QPushButton('Lock current Moon position')
        self.lock_button.clicked.connect(self.lock_current_position)
        self.lock_button.setEnabled(False)
        self.auto_track = QCheckBox('Enable drift correction')
        self.auto_track.setEnabled(False)
        self.auto_track.toggled.connect(self.on_auto_track)
        self.guide_aggressiveness = QSpinBox()
        self.guide_aggressiveness.setRange(10, 90)
        self.guide_aggressiveness.setValue(50)
        self.guide_aggressiveness.setSuffix(' % of error per correction')
        self.guide_aggressiveness.setToolTip(
            'Share of the measured centering error removed by one correction pulse '
            '(guide pulses: max 1.5 s every ~2 s; 8× motion: max 250 ms every 5 s). '
            'v3.27 used 12 %, which could not keep up with typical lunar tracking '
            'drift. Each pulse is still verified before the next.')
        self.deadband_spinner = QSpinBox()
        self.deadband_spinner.setRange(3, 100)
        self.deadband_spinner.setValue(profile_for('guide').recommended_deadband_px)
        self.deadband_spinner.setSuffix(' px deadband')
        self.deadband_spinner.valueChanged.connect(self.on_guiding_deadband_changed)
        self.track_status = QLabel('Tracking: not calibrated (gentle correction: 18%)')
        self.track_status.setWordWrap(True)
        group('MOUNT / TRACKING', [self.mount_backend_combo, self.mount_device, self.mount_address, self.connect_ekos_button, self.ekos_status,
                                       QLabel('Correction pulses'), self.correction_mode,
                                       self.guide_cal_pulse,
                                       self.mount_slew_label, self.mount_slew_slider,
                                       QLabel('Manual move / 8× calibration step'),
                                       self.pulse_duration, self.manual_panel,
                                       self.calibrate_button, self.lock_button,
                                       self.auto_track, self.deadband_spinner, self.guide_aggressiveness,
                                       self.track_status, self.stop_tracking_button])
        self.flash_enable = QCheckBox('Enable flash detection / event recording')
        self.flash_enable.toggled.connect(self.set_flash_enabled)
        self.flash_n = QSpinBox()
        self.flash_n.setRange(1, 100)
        self.flash_n.setValue(10)
        self.flash_n.setSuffix(' frames before + after')
        self.flash_n.valueChanged.connect(lambda value: self.flash_worker.configure(n=value))
        self.flash_threshold = QSpinBox()
        self.flash_threshold.setRange(5, 30)
        self.flash_threshold.setValue(8)
        self.flash_threshold.setSuffix(' sigma')
        self.flash_threshold.valueChanged.connect(lambda value: self.flash_worker.configure(threshold=value))
        self.event_directory = QLineEdit(str(pathlib.Path.home()/'lunar_flash_events'))
        self.event_directory.editingFinished.connect(lambda: self.flash_worker.configure(outdir=self.event_directory.text()))
        self.flash_status = QLabel('Flash detection off (requires Moon + terminator)')
        self.flash_status.setWordWrap(True)
        group('FLASH DETECTION', [self.flash_enable, self.flash_n, self.flash_threshold,
                                  QLabel('Event output folder'), self.event_directory, self.flash_status])
        # Long diagnostic/status messages must be readable and copyable. Using
        # labels with word wrap also adapts to changes in splitter width.
        for diagnostic in (self.detect_status, self.auto_geom_status,
                           self.track_status, self.ekos_status, self.flash_status):
            diagnostic.setWordWrap(True)
            diagnostic.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse)
            diagnostic.setStyleSheet('QLabel { padding: 5px; border: 1px solid palette(mid); }')
        self.status_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.status_label.setWordWrap(True)

        self.flash_worker.configure(n=10, threshold=8, outdir=self.event_directory.text())
        # Mount selection is finalized after constructing the detector;
        # mount_backend_changed() resets detector calibration state.
        sidebar.addStretch(1)
        sidebar.addWidget(self.stop_button)
        sidebar_scroll = QScrollArea()
        sidebar_scroll.setWidget(sidebar_widget)
        sidebar_scroll.setWidgetResizable(True)
        sidebar_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        sidebar_scroll.setMinimumWidth(330)
        sidebar_scroll.setStyleSheet('QScrollArea { border: none; }')

        # Resizable sidebar: 325px previously clipped the important tracking
        # and Moon-status messages. Observers can widen it without obscuring
        # the live preview or scrolling sideways through a warning.
        main_area = QVBoxLayout()
        main_area.addWidget(self.scroll, stretch=1)
        main_area.addWidget(self.status_label)
        main_widget = QWidget()
        main_widget.setLayout(main_area)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(sidebar_scroll)
        split.addWidget(main_widget)
        split.setChildrenCollapsible(False)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([390, 1100])
        self.sidebar_splitter = split
        root_layout = QHBoxLayout()
        root_layout.setContentsMargins(2, 2, 2, 2)
        root_layout.addWidget(split)
        root = QWidget()
        root.setLayout(root_layout)
        self.setCentralWidget(root)

        self.ekos_poll_timer = QTimer(self)
        self.ekos_poll_timer.timeout.connect(self.poll_ekos)
        self.ekos_poll_timer.start(80)
        self.detector = MoonDetectionThread()
        self.detector.set_margin(self.dark_margin_frac)
        try:
            self.detector.set_phase_fraction(self.selected_moon_phase()['fraction'])
        except Exception:
            self.detector.set_phase_fraction(None)
        self.detector.result_ready.connect(self.on_moon_detected)
        # The old v3.16 code called mount_backend_changed before
        # self.detector existed, crashing before the window opened.
        # Keep this synchronous initialization before any worker starts.
        self.mount_backend_changed(self.mount_backend_combo.currentText())
        self.flash_worker.start()
        self.detector.start()
        self.geometry_probe = GeometryProbeWorker()
        self.geometry_probe.probe_ready.connect(self.on_auto_geom_observation)
        self.geometry_probe.start()
        self.auto_geom_watchdog = QTimer(self)
        self.auto_geom_watchdog.timeout.connect(self.check_auto_geom_watchdog)
        self.auto_geom_watchdog.start(600)
        self.ramp_debounce = QTimer(self)
        self.ramp_debounce.setSingleShot(True)
        self.ramp_debounce.timeout.connect(self._start_manual_ramp)
        self.moon_phase_refresh = QTimer(self)
        self.moon_phase_refresh.timeout.connect(self.update_moon_phase_ui)
        self.moon_phase_refresh.start(120000)
        self.camera_thread = CameraThread(camera_id, width, height, initial_bin=initial_bin,
                                          camera_factory=camera_factory)
        self.camera_thread.flash_worker = self.flash_worker
        self.camera_thread.detection_frame.connect(self.detector.submit)
        self.camera_thread.geometry_frame.connect(self.on_auto_geom_frame)
        self.camera_thread.ready.connect(self.on_ready)
        self.camera_thread.configuration.connect(self.on_configuration)
        self.camera_thread.high_speed_status.connect(self.on_high_speed_status)
        self.camera_thread.frame_ready.connect(self.on_frame)
        self.camera_thread.stats.connect(self.on_stats)
        self.camera_thread.temperature.connect(self.on_temperature)
        self.camera_thread.gps_status.connect(self.on_gps_status)
        self.camera_thread.failed.connect(self.on_error)
        self.camera_thread.start()

    def on_ready(self, details):
        self.camera_name = details['name']
        self.exp_min = max(1, details['min_exp'])
        self.exp_max = max(self.exp_min, details['max_exp'])
        self.gain_min, self.gain_max = details['min_gain'], details['max_gain']
        self.exp_slider.blockSignals(True)
        self.exp_slider.setRange(exposure_to_position(self.exp_min),
                                 exposure_to_position(self.exp_max))
        self.exp_slider.setValue(exposure_to_position(details['exp']))
        self.exp_slider.blockSignals(False)
        self.gain_slider.blockSignals(True)
        self.gain_slider.setRange(self.gain_min, self.gain_max)
        self.gain_slider.setValue(details['gain'])
        self.gain_slider.blockSignals(False)
        self.exp_slider.setEnabled(True)
        self.gain_slider.setEnabled(True)
        self.auto_geom_ready = True
        self.auto_geom_start.setEnabled(True)
        self.auto_geom_status.setText('Automatic setup available: searches for minimally saturated bright-limb geometry')
        self.format_combo.setItemText(1, f"Maximum ({details['bit_depth']}-bit ADC; RAW16)")
        if not details['raw16_supported']:
            self.format_combo.model().item(1).setEnabled(False)
        self.format_combo.setEnabled(True)
        allowed_bins = set(details.get('supported_bins', [1]))
        self.bin_combo.model().item(1).setEnabled(2 in allowed_bins)
        selected = self.bin_combo.findData(details.get('current_bin', 1))
        self.bin_combo.blockSignals(True)
        self.bin_combo.setCurrentIndex(max(0, selected))
        self.bin_combo.blockSignals(False)
        self.bin_combo.setEnabled(True)
        self.on_high_speed_status(details.get('high_speed_supported', False),
                                  details.get('high_speed_enabled', False),
                                  'Camera state read from SDK')
        self.exposure_changed(self.exp_slider.value())
        self.gain_changed(self.gain_slider.value())
        if details.get('cooled_camera', False):
            self.cooler_checkbox.setEnabled(True)
            self.target_temp.setEnabled(True)
            self.target_temp.blockSignals(True)
            self.target_temp.setRange(details['target_min'], details['target_max'])
            self.target_temp.setValue(details['target_temp'])
            self.target_temp.blockSignals(False)
            self.cooler_power_label.setText('Cooler power: waiting for telemetry…')
        else:
            self.cooler_power_label.setText('Cooling not supported by this camera')
        self.update_status()

    def on_configuration(self, details):
        if self.auto_geom is not None and self.auto_geom.get('phase') in ('sweep', 'verify'):
            if (tuple(details['roi']) != self.roi or
                    int(details.get('bin_factor', 1)) != self.bin_factor):
                self.cancel_auto_geometry('Camera ROI or binning changed during acquisition')
        # ROI coordinates are local to the current camera readout. Cropping or
        # moving the ROI only shifts their origin; it does NOT alter mount
        # pixels-per-millisecond calibration. Changing binning DOES alter the
        # pixel scale and must invalidate that calibration.
        old_roi = self.roi
        old_bin = self.bin_factor
        new_roi = tuple(details['roi'])
        new_bin = int(details.get('bin_factor', 1))
        same_pixel_scale = old_bin == new_bin
        previously_calibrated = self.calibration_matrix is not None
        was_tracking = self.auto_track.isChecked()

        self.roi = new_roi
        self.bin_factor = new_bin
        # Configuration may be emitted before on_ready; both paths use
        # signal blocking so the widget never loops an SDK setting back.
        self.on_high_speed_status(details.get('high_speed_supported', False),
                                  details.get('high_speed_enabled', False),
                                  'Camera state read from SDK')
        self.bin_combo.blockSignals(True)
        selected = self.bin_combo.findData(self.bin_factor)
        if selected >= 0:
            self.bin_combo.setCurrentIndex(selected)
        self.bin_combo.blockSignals(False)
        # Geometry and flash baselines are ROI-local and MUST be restarted,
        # even when the underlying mount calibration remains valid.
        self.flash_worker.configure(roi=self.roi, detection=None, restart=True)
        self.sensor_width = details['sensor_width']
        self.sensor_height = details['sensor_height']
        self.format_name = details['format']
        self.latest_image = None
        self.latest_source_size = None
        self.latest_moon = None
        if self.calibration_preflight_until is not None:
            self.calibration_preflight_until = None
            self.detector.set_mount_verification(False)
            self.track_status.setText('Calibration preflight cancelled: camera settings or ROI changed')
        self.tracking_verified = None
        self.tracking_post_pulse = None
        self.tracking_measurements.clear()
        self.tracking_pulse_queue = []
        # Do not send corrections until the detector has measured a new Moon
        # center in the new ROI; update_tracking checks this timestamp.
        self.settle_until = max(self.settle_until, time.monotonic() + 1.0)

        if not same_pixel_scale:
            if self.geometry_lock.isChecked():
                self.geometry_lock.setChecked(False)
            # Bin1/Bin2 changes the mapping between sky motion and pixels.
            self.auto_track.setChecked(False)
            self.calibration_matrix = None
            self.calibration_step = None
            self.calibration_direction = None
            self.detector.set_calibration_active(False)
            self.detector.set_mount_verification(False)
            self.tracking_target = None
            self.canvas.target_position = None
            self.auto_track.setEnabled(False)
            self.track_status.setText('Binning changed: calibrate mount again')
        elif self.calibration_step is not None:
            # An ROI change during an incomplete calibration invalidates the
            # ongoing measurement, but retains no incomplete solution.
            self.calibration_step = None
            self.calibration_direction = None
            self.detector.set_calibration_active(False)
            self.detector.set_mount_verification(False)
            self.auto_track.setChecked(False)
            self.calibration_matrix = None
            self.auto_track.setEnabled(False)
            self.track_status.setText('ROI changed during calibration; recalibrate')
        elif previously_calibrated and (self.ekos is not None and self.ekos.connected):
            if self.tracking_target is not None:
                # Old local -> absolute sensor -> new local, at the same bin.
                target_x = self.tracking_target[0] + old_roi[0] - new_roi[0]
                target_y = self.tracking_target[1] + old_roi[1] - new_roi[1]
                if 0 <= target_x < new_roi[2] and 0 <= target_y < new_roi[3]:
                    self.tracking_target = (target_x, target_y)
                    self.canvas.target_position = self.tracking_target
                    self.track_status.setText(
                        'ROI changed: calibration retained; awaiting fresh Moon detection')
                else:
                    # The chosen ROI excluded the locked point. Retain the
                    # calibration, but do not drive toward an off-screen target.
                    self.tracking_target = None
                    self.canvas.target_position = None
                    self.auto_track.setChecked(False)
                    self.track_status.setText(
                        'ROI excludes locked position; calibration retained, lock again')
            else:
                self.track_status.setText('ROI changed: calibration retained; lock Moon position')
            self.auto_track.setEnabled(True)
        else:
            # No calibration yet. Preserve no invalid lock between ROIs.
            self.tracking_target = None
            self.canvas.target_position = None
            if not previously_calibrated:
                self.auto_track.setEnabled(False)

        # Changing the camera readout may briefly lose detection; the previous
        # fitted circle/search boundary must not be reused at the new origin.
        self.canvas.moon_detection = None
        self.canvas.dragging_handle = None
        self.canvas.edit_preview_active = False
        if self.pending_circle_center is not None or self.edit_circle.isChecked():
            self.edit_circle.setChecked(False)
            self.on_cancel_circle()
        self.detected_roi = None
        self.detect_status.setText('Moon: reacquiring fixed geometry…' if self.geometry_lock.isChecked()
                                   else 'Moon: ROI changed; fitting fresh pixels (reduce exposure if clipped)…')
        self.select_roi_button.setChecked(False)
        self.canvas.setText('Updating camera preview…')
        self.canvas.update()
        self.update_status()

    def on_moon_detected(self, result, roi, frame_time):
        if self.auto_geom is not None:
            # A delayed normal-fit signal must never overwrite a provisional
            # multi-frame geometry or certify it as a fresh tracking position.
            return
        # Discard detections calculated for an earlier camera readout ROI.
        if tuple(roi) != self.roi or not self.detect_checkbox.isChecked():
            return
        self.detected_roi = roi
        if result is not None and self.geometry_lock.isChecked() and result.get('circle'):
            try:
                c = result['circle']
                absolute_xy = (float(c[0]+roi[0]), float(c[1]+roi[1]))
                kind = str(result.get('method','unknown'))
                reason = str(result.get('center_guard_status',''))
                source = str(result.get('limb_source',''))
                stale = bool(result.get('stale',False))
                mount_verified = bool(result.get('mount_verified',False))
                verify_reason = str(result.get('mount_verify_reason', ''))
                prior = self._last_geometry_audit
                changed = (prior is None or prior['method'] != kind or
                           prior['source'] != source or prior['stale'] != stale or
                           prior['reason'] != reason or
                           prior.get('mount_verified') != mount_verified or
                           prior.get('verify_reason') != verify_reason or
                           math.hypot(absolute_xy[0]-prior['xy'][0],
                                      absolute_xy[1]-prior['xy'][1]) >= 2.0 or
                           frame_time-prior['time'] >= 5.0)
                if changed:
                    entry=dict(utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                               monotonic_s=round(float(frame_time),3),
                               center_sensor_px=[round(v,2) for v in absolute_xy],
                               radius_px=round(float(c[2]),2),
                               method=kind, source=source, stale=stale,
                               guard_reason=reason, mount_verified=mount_verified,
                               mount_verify_reason=verify_reason,
                               calibration_active=bool(self.calibration_step is not None),
                               guiding_enabled=bool(self.auto_track.isChecked()))
                    self.geometry_tracking_log.append(entry)
                    if len(self.geometry_tracking_log) > 400:
                        self.geometry_tracking_log.pop(0)
                    self._last_geometry_audit = dict(time=float(frame_time), xy=absolute_xy,
                                                     method=kind, source=source,
                                                     stale=stale, reason=reason,
                                                     mount_verified=mount_verified,
                                                     verify_reason=verify_reason)
            except Exception:
                # Diagnostics must never interrupt science processing or guiding.
                traceback.print_exc()
        if not self.canvas.edit_preview_active and not self.canvas.circle_preview_active:
            self.canvas.moon_detection = result
        if result is not None and self.geometry_lock.isChecked():
            new_radius = int(round(result['circle'][2]))
            if self.radius_spin.value() != new_radius:
                self.radius_spin.blockSignals(True)
                self.radius_spin.setValue(new_radius)
                self.radius_spin.blockSignals(False)
        self.geometry_lock.setEnabled(bool(self.detect_checkbox.isChecked() and
                                           (self.geometry_lock.isChecked() or
                                            self.auto_geom_ready or self.latest_image is not None)))
        # Keep analysis disabled throughout an active manual boundary drag.
        # New Moon detections may arrive while the user holds the mouse.
        if not self.canvas.edit_preview_active and not self.canvas.circle_preview_active:
            self.flash_worker.configure(
                detection=(result if result is not None and not result.get('provisional')
                           else None))
        if result is None:
            self.detect_status.setText('Moon: not detected')
        else:
            term = 'boundary found' if result['terminator'] else 'boundary not found'
            if result.get('stale'):
                term = 'holding last disk estimate; tracking paused'
            effective = result.get('effective_margin_frac', 0.0)
            extra = f'; safe offset {effective * 100:.1f}% R' if result['terminator'] else ''
            shift = result.get('adaptive_darkward_shift_frac')
            if shift is not None and result.get('terminator'):
                extra += f'; image-fitted darkward shift {100.*float(shift):.1f}% R' 
            if self.geometry_lock.isChecked():
                if result.get('stale'):
                    if result.get('method') == 'fixed_geometry_center_unconfirmed':
                        term = 'geometry locked, CENTER HELD; ' + result.get('center_guard_status', 'awaiting verification')
                    elif result.get('method') == 'fixed_geometry_waiting_for_camera_settings':
                        term = 'geometry locked, camera settings settling; guiding paused'
                    elif result.get('method') == 'fixed_geometry_reacquired':
                        term = 'geometry locked, ' + str(result.get('center_guard_status', 'Moon re-acquired'))
                    elif result.get('method') == 'fixed_geometry_template_unverified':
                        term = ('geometry locked, template position not verified (' +
                                str(result.get('center_guard_status', '')) + '); guiding paused')
                    elif result.get('method') == 'fixed_geometry_registering_saturated_rim':
                        term = 'geometry locked, acquiring SATURATED rim reference; guiding paused'
                    else:
                        term = ('geometry locked, reacquiring limb; tracking paused'
                                if result.get('method') == 'fixed_geometry_recovery_pending'
                                else 'geometry locked, limb uncertain; corrections paused')
                elif result.get('limb_source') == 'template':
                    term = 'geometry locked, science-exposure template (exposure ladder)'
                elif result.get('limb_source') == 'registered':
                    term = 'geometry locked, SATURATED outer-limb registration'
                elif result.get('limb_source') == 'bright':
                    term = 'geometry locked, BRIGHT outer-limb fallback'
                else:
                    term = 'geometry locked, dark outer limb tracked'
            if result.get('provisional'):
                term = ('OVEREXPOSED — circle only; lower exposure/gain for a terminator fit'
                        if 'overexposed' in str(result.get('method','')) else
                        'PROVISIONAL manual geometry; edit/approve before monitoring')
            self.detect_status.setText(f'Moon: disk found; {term}{extra}')
        if usable_lunar_center(
                result,
                geometry_locked=self.geometry_lock.isChecked(),
                calibration_active=self.calibration_step is not None,
                preflight_active=self.calibration_preflight_until is not None):
            cx, cy, radius = result['circle']
            # Reject grossly cropped disks for calibration and drift control.
            if (radius > 30 and 0 <= cx < self.roi[2] and 0 <= cy < self.roi[3]):
                self.latest_moon = (float(cx), float(cy), frame_time)
                if self.auto_track.isChecked() and result.get('mount_verified', False):
                    self.tracking_verified = (float(cx), float(cy), frame_time)
                    self.tracking_measurements.append(self.tracking_verified)
                    self.tracking_history = [v for v in self.tracking_history
                                             if frame_time - v[2] <= 5.0] + [self.tracking_verified]
                    self.tracking_measurements = recent_verified_measurements(
                        self.tracking_measurements, frame_time)
                    self.tracking_failure_reason = ''
                elif self.auto_track.isChecked():
                    # A single failed independent check does NOT destroy the
                    # previous verified frames. It DOES invalidate the current
                    # center, so no pulse can be issued on this frame. A new
                    # verified frame is required before guiding resumes.
                    self.tracking_verified = None
                    self.tracking_measurements = recent_verified_measurements(
                        self.tracking_measurements, frame_time)
                    self.tracking_failure_reason = verification_diagnostic(result)
            else:
                self.latest_moon = None
                self.tracking_verified = None
                self.tracking_measurements = recent_verified_measurements(
                    self.tracking_measurements, frame_time)
                self.tracking_failure_reason = 'Moon center outside ROI or radius too small'
        else:
            self.latest_moon = None
            self.tracking_verified = None
            self.tracking_measurements = recent_verified_measurements(
                self.tracking_measurements, frame_time)
            self.tracking_failure_reason = verification_diagnostic(result)
        self.canvas.update()

    def set_flash_enabled(self, enabled):
        if enabled and self.geometry_lock.isChecked():
            with self.detector.lock:
                provisional = bool(self.detector.locked_geometry and
                                   self.detector.locked_geometry.get('provisional'))
            if provisional:
                self.flash_status.setText(
                    'Flash monitoring blocked: approve manually adjusted boundary first')
                self.flash_enable.setChecked(False)
                return
        if enabled:
            bytes_per_pixel = 2 if self.format_name == 'RAW16' else 1
            needed = self.roi[2]*self.roi[3]*bytes_per_pixel*(2*self.flash_n.value()+1)
            if needed > 1_000_000_000:
                QMessageBox.warning(self, 'Event buffer too large',
                    f'One event would require approximately {needed/1e9:.2f} GB of raw frames. '
                    'Choose a smaller sensor ROI, RAW8, or fewer pre/post frames to avoid memory exhaustion.')
                self.flash_enable.setChecked(False)
                return
        if enabled and not self.detect_checkbox.isChecked():
            self.flash_enable.setChecked(False)
            return
        self.flash_worker.configure(enabled=enabled, roi=self.roi,
                                    outdir=self.event_directory.text(), n=self.flash_n.value())
        self.flash_status.setText('Monitoring full-rate RAW frames…' if enabled else 'Flash detection off')

    def on_event_saved(self, message, folder):
        category = pathlib.Path(folder).parent.name
        if category in self.saved_event_counts:
            self.saved_event_counts[category] += 1
        self.flash_status.setText(f'{message}: {folder}')
        self.update_status()

    def on_flash_message(self, message):
        self.flash_status.setText(message)

    def on_flash_counters(self, events, processed, evaluated, dropped, queued, analysis_fps, received):
        self.analysis_processed = processed
        self.analysis_evaluated = evaluated
        self.analysis_received = received
        self.analysis_dropped = dropped
        self.analysis_queued = queued
        self.analysis_fps = analysis_fps
        self.flash_status.setText(
            f'Analysis: {processed:,} processed ({evaluated:,} evaluated), '
            f'{dropped:,} dropped; {queued} queued | {analysis_fps:.1f} FPS | '
            f'{events} event(s) submitted for saving')
        self.update_status()

    # ---- Automated geometry acquisition ---------------------------------
    def _auto_geom_display_settings(self, exposure_us, gain):
        """Reflect SDK-requested values without feeding changes back to the SDK."""
        self.exp_slider.blockSignals(True)
        self.gain_slider.blockSignals(True)
        self.exp_slider.setValue(exposure_to_position(exposure_us))
        self.gain_slider.setValue(int(gain))
        self.exp_slider.blockSignals(False)
        self.gain_slider.blockSignals(False)
        self.exp_label.setText(f'Exposure: {int(exposure_us)/1000:.3f} ms ({int(exposure_us):,} µs)')
        self.gain_label.setText(f'Gain: {int(gain)} (camera units)')

    def selected_moon_phase(self):
        """Return immutable source/age/fraction for one automatic acquisition.

        UTC is evaluated once at the beginning. The angle of the bright side
        in the image is NOT assumed from Moon age because cameras can rotate.
        """
        from phase import lunar_phase_info, illumination_from_moon_age
        if self.moon_phase_mode.currentData() == 'age':
            age=float(self.moon_age_spin.value())
            fraction=float(illumination_from_moon_age(age))
            return dict(source='manual_moon_age',age_days=age,
                        fraction=fraction,selected_utc=None)
        now=dt.datetime.now(dt.timezone.utc).isoformat()
        info=lunar_phase_info(now)
        return dict(source='automatic_utc_approximate_ephemeris',
                    age_days=float(info['age_days']),
                    fraction=float(info['illuminated_fraction']),
                    selected_utc=now)

    def update_moon_phase_ui(self, *_args):
        """Show independent lunar-phase prior, never a measured disk position."""
        self.moon_age_spin.setEnabled(self.moon_phase_mode.currentData()=='age'
                                      and self.auto_geom is None)
        try:
            phase=self.selected_moon_phase()
            f=phase['fraction']
            if hasattr(self, 'detector'):
                self.detector.set_phase_fraction(f)
            self.moon_phase_label.setText(
                f"Estimated Moon age: {phase['age_days']:.2f} d; "
                f"{100*f:.1f}% illuminated "
                f"({'manual' if phase['source']=='manual_moon_age' else 'UTC model'}). "
                'The orientation is fitted from the camera image.')
            # Small canonical silhouette: lit side to the right when waxing,
            # to the left when waning. Camera orientation may be different.
            size=104; radius=42.;center=(size-1.)/2.
            yy,xx=np.mgrid[:size,:size]
            dx=xx-center;dy=yy-center
            disk=dx*dx+dy*dy <= radius**2
            sign=1. if phase['age_days']<=14.7652944 else -1.
            u=sign*dx
            lit=disk & (u>=(1.-2.*f)*np.sqrt(np.maximum(0.,radius*radius-dy*dy)))
            pic=np.zeros((size,size,3),np.uint8)
            pic[:]=[13,16,21]
            pic[disk]=[58,62,69]
            pic[lit]=[234,235,233]
            cv2.circle(pic,(int(round(center)),int(round(center))),int(radius),(231,76,75),1,cv2.LINE_AA)
            pic=np.ascontiguousarray(pic)
            q=QImage(pic.data,size,size,size*3,QImage.Format.Format_RGB888).copy()
            self.moon_phase_picture.setPixmap(QPixmap.fromImage(q))
        except Exception as exc:
            self.moon_phase_label.setText(f'Moon phase unavailable: {exc}. Verify input before fitting.')
            self.moon_phase_picture.clear()

    def start_auto_geometry(self):
        if not self.auto_geom_ready or self.auto_geom is not None:
            return
        if self.calibration_step is not None or self.ekos_future is not None:
            self.auto_geom_status.setText(
                'Cannot start geometry search during a mount pulse/calibration. '
                'Finish or stop mount motion first.')
            return
        try:
            phase_info=self.selected_moon_phase()
            if not (.025 < phase_info['fraction'] < .975):
                self.auto_geom_status.setText(
                    'Near new/full Moon the terminator is ambiguous. Enter a valid phase '
                    'or use a clearer lunar phase for automatic setup.')
                return
        except Exception as exc:
            self.auto_geom_status.setText(f'Invalid lunar phase: {exc}')
            return
        if not self.detect_checkbox.isChecked():
            self.detect_checkbox.setChecked(True)
        # No changes are permitted to science/guide state during this search.
        self.auto_track.setChecked(False)
        self.flash_enable.setChecked(False)
        self.tracking_pulse_queue.clear()
        self.tracking_verified = None
        self.latest_moon = None
        self.calibrate_button.setEnabled(False)
        self.lock_button.setEnabled(False)
        self.manual_panel.setEnabled(False)
        if self.geometry_lock.isChecked():
            self.geometry_lock.setChecked(False)
        self.detector.set_enabled(False)
        self.canvas.moon_detection = None
        self.canvas.update()
        self.camera_thread.set_geometry_capture(True)
        self.flash_worker.configure(enabled=False, detection=None, restart=True)
        initial = dict(exposure_us=int(self.camera_thread.session_settings.get(
                            'exposure_us', position_to_exposure(self.exp_slider.value()))),
                       gain=int(self.camera_thread.session_settings.get('gain', self.gain_slider.value())))
        self.auto_geom_token += 1
        self.auto_geom = dict(phase='sweep', starting_settings=initial,
                              gains=gain_schedule(self.gain_min, self.gain_max),
                              exposures=exposure_schedule(self.exp_min, self.exp_max),
                              gain_idx=0, exp_idx=0, candidates=[], observations=[],
                              expected=None, last_progress=time.monotonic(),
                              token=self.auto_geom_token, started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                              moon_phase=phase_info, geometry_fitter=GEOMETRY_FITTER)
        self.auto_geom_start.setEnabled(False)
        self.auto_geom_cancel.setEnabled(True)
        self.auto_geom_accept.setEnabled(False)
        self.exp_slider.setEnabled(False)
        self.gain_slider.setEnabled(False)
        self.detect_checkbox.setEnabled(False)
        self.format_combo.setEnabled(False)
        self.bin_combo.setEnabled(False)
        self.high_speed_checkbox.setEnabled(False)
        self.select_roi_button.setEnabled(False)
        self.reset_roi_button.setEnabled(False)
        self.geometry_lock.setEnabled(False)
        self.moon_phase_mode.setEnabled(False)
        self.moon_age_spin.setEnabled(False)
        self.auto_geom_status.setText(
            f"Phase-guided reference acquisition ({phase_info['age_days']:.2f} d, "
            f"{100*phase_info['fraction']:.1f}% lit). "
            'Searching minimally saturated exposure/gain; flash monitoring and guiding paused…')
        self._auto_geom_next_step()

    def _auto_geom_set_step(self, exposure_us, gain):
        state = self.auto_geom
        if state is None:
            return
        self.auto_geom_token += 1
        state['token'] = self.auto_geom_token
        state['expected'] = (int(exposure_us), int(gain))
        state['observations'] = []
        state['last_progress'] = time.monotonic()
        state['last_sent_sequence'] = -1
        self._auto_geom_display_settings(exposure_us, gain)
        self.camera_thread.change_exposure(int(exposure_us))
        self.camera_thread.change_gain(int(gain))
        self.auto_geom_probe_busy = False

    def _auto_geom_next_step(self):
        state = self.auto_geom
        if state is None or state['phase'] != 'sweep':
            return
        gi, ei = state['gain_idx'], state['exp_idx']
        if gi >= len(state['gains']):
            self._auto_geom_finish_sweep()
            return
        gain = state['gains'][gi]
        exp = state['exposures'][ei]
        self._auto_geom_set_step(exp, gain)
        self.auto_geom_status.setText(
            f'Exposure search: gain {gain}, {exp/1000:.3f} ms; '
            f'candidate {len(state["candidates"])+1}, collecting two independent frames…')

    def on_auto_geom_frame(self, frame, roi, settings):
        if self.exposure_ramp is not None:
            self._ramp_on_frame(frame, roi, settings)
            return
        state = self.auto_geom
        if (state is None or state['phase'] not in ('sweep', 'verify') or
                tuple(roi) != self.roi or self.auto_geom_probe_busy):
            return
        expected = state.get('expected')
        if expected is None or (settings.get('exposure_us'), settings.get('gain')) != expected:
            return
        seq = int(settings.get('frame_sequence', -1))
        if seq <= state.get('last_sent_sequence', -1):
            return
        state['last_sent_sequence'] = seq
        if state.get('first_reference_frame') is None:
            state['first_reference_frame'] = frame.copy()
            state['first_reference_settings'] = dict(settings)
        if state['phase'] == 'verify':
            # Keep one actual camera preview for reproducible offline tests.
            state['diagnostic_frame'] = frame.copy()
        self.auto_geom_probe_busy = True
        settings = dict(settings)
        settings['dark_margin_frac'] = float(self.dark_margin_frac)
        settings['geometry_fitter'] = state.get('geometry_fitter', GEOMETRY_FITTER)
        settings['phase_fraction'] = state['moon_phase']['fraction']
        self.geometry_probe.submit(frame, roi, settings, state['token'])

    def on_auto_geom_observation(self, observation, token):
        state = self.auto_geom
        if state is None or int(token) != state['token']:
            return
        self.auto_geom_probe_busy = False
        if state['phase'] not in ('sweep', 'verify'):
            return
        if (observation.get('exposure_us'), observation.get('gain')) != state.get('expected'):
            return
        state['last_progress'] = time.monotonic()
        state['observations'].append(observation)
        n = len(state['observations'])
        target = 2 if state['phase'] == 'sweep' else 6
        sat = observation['brightness']['saturated_fraction']
        self.auto_geom_status.setText(
            f'{state["phase"].title()} — {n}/{target} frames; '
            f'{state["expected"][0]/1000:.2f} ms, gain {state["expected"][1]}, '
            f'bright-region clipping ~{sat*100:.2f}%; '
            f'{"fit found" if observation.get("valid") else "fit unavailable"}'
            + (f" ({observation.get('fit_status')})" if not observation.get('valid') else ''))
        if n < target:
            return
        if state['phase'] == 'verify':
            self._auto_geom_finish_verification()
            return
        ex, gain = state['expected']
        state['candidates'].append(dict(exposure_us=ex, gain=gain,
                                        observations=list(state['observations'])))
        saturation = float(np.median([o['brightness']['saturated_fraction']
                                       for o in state['observations']]))
        # Past strong saturation, do not waste time on even longer exposures.
        # If a fitting solution was found, verify it now; otherwise changing
        # gain will not rescue clipping at the minimum gain.
        has_good = choose_best_candidate(state['candidates']) is not None
        if saturation > .14:
            if has_good or state['gain_idx'] == 0:
                self._auto_geom_finish_sweep()
                return
        state['exp_idx'] += 1
        if state['exp_idx'] >= len(state['exposures']):
            if has_good:
                self._auto_geom_finish_sweep()
                return
            state['gain_idx'] += 1
            state['exp_idx'] = 0
        self._auto_geom_next_step()

    def _auto_geom_finish_sweep(self):
        state = self.auto_geom
        if state is None:
            return
        best = choose_best_candidate(state['candidates'])
        if best is None:
            self.cancel_auto_geometry('Unable to fit repeatable bright-limb geometry at tested settings. '
                                      'You may still lock and adjust a provisional circle manually.')
            return
        state['phase'] = 'verify'
        state['selected'] = best
        self._auto_geom_set_step(best['exposure_us'], best['gain'])
        self.auto_geom_status.setText(
            f'Best settings: {best["exposure_us"]/1000:.2f} ms, gain {best["gain"]}. '
            'Checking agreement across six independent frames…')

    def _auto_geom_finish_verification(self):
        state = self.auto_geom
        if state is None:
            return
        consensus = consensus_geometry(state['observations'], required=4, allow_circle_only=True)
        # A confirmed circle is useful even when the terminator is unverified.
        # Recompute the preview from the actual camera reference EVEN IF the
        # multi-frame consensus already supplies a phase-shaped provisional
        # curve: earlier versions' dark-side safety shift could push that
        # prior curve far from the true illumination transition.
        # The new curve stays provisional until manual approval.
        # This never changes `provisional` or grants detector/mount permission.
        robust_confident = (consensus is not None and not consensus.get('provisional')
                            and state.get('geometry_fitter') == 'robust_v328')
        if consensus is not None and not robust_confident:
            try:
                from phase_preview import propose_phase_preview
                tentative = propose_phase_preview(
                    state.get('diagnostic_frame'), consensus['circle'],
                    state['moon_phase']['fraction'], float(self.dark_margin_frac))
                if tentative is not None:
                    replace = bool(consensus.get('provisional'))
                    if not replace:
                        # A highly scored fit can still be over-shifted by the
                        # old conservative brightness test. A *large*
                        # disagreement with independent reference-frame
                        # photometry downgrades it to manual review rather
                        # than silently approving either estimate.
                        from automatic_geometry import resample_boundary
                        old = resample_boundary(consensus['terminator'], count=161)
                        new = resample_boundary(tentative['terminator'], count=161)
                        if old is not None and new is not None:
                            err1 = np.median(np.linalg.norm(old-new, axis=1))
                            err2 = np.median(np.linalg.norm(old-new[::-1], axis=1))
                            replace = min(err1,err2) > .055*consensus['circle'][2]
                    if replace:
                        consensus.update(tentative)
                        consensus['provisional'] = True
                        consensus['method'] = 'automatic_phase_preview_needs_manual_approval'
                        consensus['boundary_method'] = 'image_guided_display_only_v324'
            except Exception as exc:
                print(f'Phase-guided preview unavailable: {exc}', file=sys.stderr)
        if consensus is None:
            self.cancel_auto_geometry('Multi-frame geometry was inconsistent. '
                                      'You may still use Lock Moon geometry to position the circle manually.')
            return
        self.camera_thread.set_geometry_capture(False)
        self.auto_geom_probe_busy = False
        state['phase'] = 'proposed'
        state['proposed'] = consensus
        state['proposed_at'] = time.monotonic()
        self.canvas.moon_detection = consensus
        self.canvas.update()
        self.auto_geom_accept.setEnabled(True)
        self.auto_geom_accept.setText(
            ('Accept provisional phase fit for manual approval'
             if consensus.get('provisional_phase_preview') else
             'Accept proposed circle for manual adjustment' if consensus.get('provisional')
             else 'Accept proposed geometry and lock'))
        self._auto_geom_save_diagnostics(state)
        phase_guess = state['moon_phase']['fraction']
        phase_status = (f"Moon age {state['moon_phase']['age_days']:.2f} days; "
                        f"selected phase {100*phase_guess:.1f}% illuminated; ")
        provisional_note = (
            'UNVERIFIED phase-guided terminator preview. The smooth orange curve '
            'is NOT verified: inspect/edit the circle and orange line, then click '
            'Approve manually adjusted boundary. Guiding and flash detection remain '
            'inhibited until manual approval and fresh center verification. '
            if consensus.get('provisional_phase_preview') else
            'Circle only — NO reliable terminator detected. The starter orange line is '
            'a placeholder. Adjust it manually and approve it separately. Guiding and '
            'flash detection remain inhibited until approval. '
            if consensus.get('provisional') else '')
        self.auto_geom_status.setText(
            provisional_note +
            f'Proposed fit: {consensus["fit_frames"]}/{consensus["attempted_frames"]} frames agree; '
            f'center MAD {consensus["center_mad_px"]:.1f} px, radius MAD '
            f'{consensus["radius_mad_px"]:.1f} px; {phase_status}'
            f'stability score {consensus["quality"]}/100 (heuristic, NOT a confidence probability). '
            'Inspect red circle/orange line, then accept or cancel. '
            'Acceptance does not authorize mount motion.')

    def _auto_geom_save_diagnostics(self, state):
        """Save one raw *preview* and fit overlay; failures never block setup."""
        try:
            output = pathlib.Path(self.event_directory.text()).expanduser()
            output.mkdir(parents=True, exist_ok=True)
            stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
            base = output / ('geometry_' + stamp)
            geometry = state['proposed']
            frame = state.get('diagnostic_frame')
            if frame is not None:
                cv2.imwrite(str(base) + '_preview.png', frame)
                overlay = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                cx, cy, r = geometry['circle']
                cv2.circle(overlay, (int(round(cx)), int(round(cy))),
                           int(round(r)), (0, 0, 255), 2)
                pts = np.asarray(geometry['terminator'], dtype=np.int32)
                if len(pts) > 1:
                    cv2.polylines(overlay, [pts], False, (0, 165, 255), 2)
                cv2.imwrite(str(base) + '_overlay.png', overlay)
            brief = []
            for candidate in state.get('candidates', []):
                probes = candidate['observations']
                brief.append(dict(exposure_us=candidate['exposure_us'],
                                  gain=candidate['gain'],
                                  scores=candidate_score(probes),
                                  valid_frames=sum(int(p.get('valid', False)) for p in probes),
                                  circle_only_frames=sum(int(p.get('circle_valid', False)) for p in probes),
                                  saturated_fractions=[p['brightness']['saturated_fraction']
                                                       for p in probes]))
            report = dict(application='Lunar Flash Viewer', version=APP_VERSION,
                          phase_selection=state.get('moon_phase'),
                          reference_fitter=('Robust limb/photometric terminator v3.28'
                                            if state.get('geometry_fitter') == 'robust_v328'
                                            else 'Lunar Geometry Lab v0.5'),
                          started_utc=state['started_utc'],
                          proposed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                          roi=list(self.roi),
                          diagnostic_preview=str(base) + '_preview.png' if frame is not None else None,
                          note='8-bit camera preview, not a scientific RAW frame',
                          trials=brief, proposed_geometry=geometry)
            (pathlib.Path(str(base) + '.json')).write_text(
                json.dumps(report, indent=2) + '\n', encoding='utf-8')
            state['diagnostic_path'] = str(base) + '.json'
        except Exception as exc:
            print(f'Could not save geometry diagnostics: {exc}', file=sys.stderr)
            state['diagnostic_path'] = None

    def accept_auto_geometry(self):
        state = self.auto_geom
        if state is None or state['phase'] != 'proposed':
            return
        result = state['proposed']
        if not self.detector.lock_geometry(result, self.roi,
                                           allow_provisional=bool(result.get('provisional'))):
            self.auto_geom_status.setText('Proposed geometry failed final validation; cancel and retry.')
            return
        # `on_geometry_lock_toggled` will call lock_geometry once more with
        # the same validated proposal, which is safe and keeps manual edit UX.
        self.canvas.moon_detection = result
        elapsed = time.monotonic()-state['proposed_at']
        accepted = dict(utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                        circle=list(result['circle']),
                        settings=dict(result['settings']),
                        quality=int(result['quality']), fit_frames=int(result['fit_frames']),
                        lunar_phase=state.get('moon_phase'),
                        fitter=state.get('geometry_fitter', GEOMETRY_FITTER))
        self.auto_geom_accepted = accepted
        self.auto_geom_history.append(dict(started_utc=state['started_utc'],
                                           end_utc=accepted['utc'], status='accepted',
                                           exposure_us=state['selected']['exposure_us'],
                                           gain=state['selected']['gain'],
                                           stability_score=int(result['quality'])))
        self._auto_geom_end(restore_settings=False)
        self.geometry_lock.setEnabled(True)
        self.geometry_lock.setChecked(True)
        self.auto_geom_status.setText(
            (('Provisional PHASE-GUIDED line locked for inspection. Edit if needed and '
               'click Approve manually adjusted boundary before monitoring. ')
              if result.get('provisional_phase_preview') else
              ('Circle locked with provisional orange boundary. Edit it and click Approve '
               'manually adjusted boundary; do not start guiding/flash monitoring yet. ')
              if result.get('provisional') else
              'Geometry locked from multi-frame fit. Center-only tracking will ') +
            'revalidate the limb on fresh frames; mount motion remains off. '
            + ('WARNING: approval was delayed; verify the position again.' if elapsed>15 else
               'You can now refine the circle/line manually.'))
        # v3.28: return to the pre-Auto-find (science) settings through the
        # exposure ladder, carrying the measured centre into saturation.
        reference = state.get('diagnostic_frame')
        selected = state.get('selected') or {}
        science = state.get('starting_settings') or {}
        if (self.ramp_checkbox.isChecked() and reference is not None and
                'exposure_us' in selected and 'exposure_us' in science and
                (int(selected['exposure_us']), int(selected['gain'])) !=
                (int(science['exposure_us']), int(science['gain']))):
            self._start_exposure_ramp(
                reference, result['circle'][:2], float(result['circle'][2]),
                dict(exposure_us=int(selected['exposure_us']), gain=int(selected['gain'])),
                dict(exposure_us=int(science['exposure_us']), gain=int(science['gain'])),
                'auto-find')

    def _auto_geom_save_failure(self, state, reason):
        """Preserve the original 8-bit camera ROI, not a screen capture.

        The previous releases only wrote diagnostics after a successful fit,
        leaving the most important failed acquisitions irreproducible.
        """
        try:
            frame = state.get('first_reference_frame')
            if frame is None:
                return
            out = pathlib.Path(self.event_directory.text()).expanduser()
            out.mkdir(parents=True,exist_ok=True)
            tag = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
            base = out / ('geometry_failed_' + tag)
            cv2.imwrite(str(base) + '_raw_roi.png',frame)
            trials=[]
            for c in state.get('candidates',[]):
                trials.append(dict(exposure_us=c['exposure_us'], gain=c['gain'],
                    frame_diagnostics=[dict(fit_status=o.get('fit_status'),
                        valid=o.get('valid'), circle_valid=o.get('circle_valid'),
                        brightness=o.get('brightness'), error=o.get('error'))
                        for o in c['observations']]))
            data=dict(version=APP_VERSION, reason=str(reason),
                roi=list(self.roi), phase=state.get('moon_phase'),
                reference_settings=state.get('first_reference_settings'),
                raw_png=str(base)+'_raw_roi.png', trials=trials)
            (pathlib.Path(str(base)+'.json')).write_text(json.dumps(data,indent=2)+'\n')
            self.auto_geom_failure_path=str(base)+'.json'
        except Exception as exc:
            print(f'Could not save failed geometry acquisition: {exc}', file=sys.stderr)

    def cancel_auto_geometry(self, reason='Cancelled by user'):
        state = self.auto_geom
        if state is None:
            return
        self.auto_geom_history.append(dict(started_utc=state['started_utc'],
                                           end_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                                           status='cancelled', reason=str(reason)))
        initial = dict(state['starting_settings'])
        if str(reason) != 'Cancelled by user':
            self._auto_geom_save_failure(state, reason)
        self.canvas.moon_detection = None
        self.canvas.update()
        self._auto_geom_end(restore_settings=True, initial=initial)
        self.auto_geom_status.setText(str(reason))

    def _auto_geom_end(self, restore_settings, initial=None):
        # A failed geometry sweep MUST NOT strand the ROI controls disabled.
        # This runs for both cancellation/failure and successful acceptance.
        self.select_roi_button.setEnabled(True)
        self.reset_roi_button.setEnabled(True)
        self.auto_geom_token += 1
        self.auto_geom = None
        self.auto_geom_probe_busy = False
        self.camera_thread.set_geometry_capture(False)
        self.detector.set_enabled(bool(self.detect_checkbox.isChecked()))
        self.auto_geom_start.setEnabled(self.auto_geom_ready)
        self.auto_geom_cancel.setEnabled(False)
        self.auto_geom_accept.setEnabled(False)
        if getattr(self, 'moon_phase_mode', None) is not None:
            self.moon_phase_mode.setEnabled(True)
            self.update_moon_phase_ui()
        self.exp_slider.setEnabled(True)
        self.gain_slider.setEnabled(True)
        self.detect_checkbox.setEnabled(True)
        self.format_combo.setEnabled(True)
        self.bin_combo.setEnabled(True)
        self.calibrate_button.setEnabled(bool(self.ekos is not None and self.ekos.connected))
        self.lock_button.setEnabled(bool(self.ekos is not None and self.ekos.connected))
        self.manual_panel.setEnabled(True)
        self.high_speed_checkbox.setEnabled(bool(getattr(self, "high_speed_supported", False)))
        self.select_roi_button.setEnabled(True)
        self.reset_roi_button.setEnabled(True)
        if restore_settings and initial:
            self._auto_geom_display_settings(initial['exposure_us'], initial['gain'])
            self.camera_thread.change_exposure(initial['exposure_us'])
            self.camera_thread.change_gain(initial['gain'])
        self.geometry_lock.setEnabled(bool(self.detect_checkbox.isChecked() and
                    (self.auto_geom_ready or self.latest_image is not None)))

    # ------------------------------------------------------------------
    # v3.28 exposure ladder (see exposure_ladder.py)
    # ------------------------------------------------------------------
    def _slider_target(self):
        us = max(self.exp_min, min(self.exp_max, position_to_exposure(self.exp_slider.value())))
        return dict(exposure_us=int(us), gain=int(self.gain_slider.value()))

    def _divert_to_ramp(self):
        """Route a locked-geometry exposure/gain change through the ladder.

        Returns True when the change is handled by the ladder (the camera is
        then NOT changed directly here)."""
        if self.exposure_ramp is not None:
            # Ladder running: just move its goal; it keeps stepping.
            self.exposure_ramp['ladder'].target = self._slider_target()
            return True
        if (self.ramp_checkbox.isChecked() and self.auto_geom is None and
                self.geometry_lock.isChecked() and self.detector.is_geometry_locked()):
            self.ramp_debounce.start(450)   # wait for the slider to settle
            self.auto_geom_status.setText('Exposure ladder: waiting for the slider to settle…')
            return True
        return False

    def _start_manual_ramp(self):
        target = self._slider_target()
        current = dict(exposure_us=int(self.camera_thread.session_settings.get(
                           'exposure_us', target['exposure_us'])),
                       gain=int(self.camera_thread.session_settings.get('gain', target['gain'])))
        if target == current:
            return
        confirmed = self.detector.get_last_confirmed()
        radius = self.detector.locked_radius()
        fresh = (confirmed is not None and radius is not None and
                 tuple(confirmed['roi']) == tuple(self.roi) and
                 time.monotonic() - float(confirmed['time']) < 6.0)
        if not fresh:
            # No recently verified centre to start from: previous behaviour.
            self.camera_thread.change_exposure(target['exposure_us'])
            self.camera_thread.change_gain(target['gain'])
            self.detector.request_limb_recheck()
            self.latest_moon = None
            self.tracking_verified = None
            self.tracking_measurements.clear()
            self.flash_worker.configure(restart=True)
            self.auto_geom_status.setText(
                'Exposure ladder not used: no recently verified Moon centre. Settings applied '
                'directly; the limb is re-verified with the standard trackers.')
            return
        self._start_exposure_ramp(confirmed['frame'], confirmed['center'], radius,
                                  current, target, 'manual')

    def _start_exposure_ramp(self, reference_frame, center_local, radius, start, target, origin):
        from exposure_ladder import ExposureRamp
        ladder = ExposureRamp(reference_frame, center_local, radius, start, target,
                              exposure_limits=(self.exp_min, self.exp_max),
                              gain_limits=(self.gain_min, self.gain_max))
        self.exposure_ramp = dict(ladder=ladder, roi=tuple(self.roi), origin=origin,
                                  expected=None, min_seq=-1, last_progress=time.monotonic(),
                                  started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                                  start=dict(start))
        # Nothing may act on half-transitioned geometry.
        self.detector.set_enabled(False)
        self.flash_worker.configure(detection=None, restart=True)
        self.latest_moon = None
        self.tracking_verified = None
        self.tracking_measurements.clear()
        self.camera_thread.set_geometry_capture(True)
        self._ramp_apply(ladder.next_settings())

    def _ramp_apply(self, settings):
        state = self.exposure_ramp
        state['expected'] = (int(settings['exposure_us']), int(settings['gain']))
        # only frames captured after this request count
        state['min_seq'] = int(getattr(self.camera_thread, 'frame_sequence', -1))
        state['last_progress'] = time.monotonic()
        self.camera_thread.change_exposure(int(settings['exposure_us']))
        self.camera_thread.change_gain(int(settings['gain']))
        goal = state['ladder'].target
        self.auto_geom_status.setText(
            f"Exposure ladder ({state['origin']}): step {len(state['ladder'].steps)+1} at "
            f"{settings['exposure_us']/1000:.3f} ms, gain {settings['gain']} → target "
            f"{goal['exposure_us']/1000:.3f} ms, gain {goal['gain']}. "
            'Flash monitoring and guiding paused.')

    def _ramp_on_frame(self, frame, roi, settings):
        state = self.exposure_ramp
        if tuple(roi) != state['roi']:
            self._ramp_abort('ROI changed during the exposure ladder')
            return
        if (settings.get('exposure_us'), settings.get('gain')) != state['expected']:
            return
        seq = int(settings.get('frame_sequence', -1))
        if seq <= state['min_seq']:
            return
        state['min_seq'] = seq
        ladder = state['ladder']
        try:
            status = ladder.observe(frame, settings)
        except Exception as exc:
            traceback.print_exc()
            self._ramp_abort(f'exposure ladder error: {exc}')
            return
        state['last_progress'] = time.monotonic()
        if status == 'retry':
            return
        if status == 'failed':
            self._ramp_abort(ladder.reason)
            return
        nxt = ladder.next_settings()
        if nxt is None:
            self._ramp_finish(frame)
        else:
            self._ramp_apply(nxt)

    def _ramp_end(self):
        self.exposure_ramp = None
        self.camera_thread.set_geometry_capture(False)
        self.detector.set_enabled(bool(self.detect_checkbox.isChecked()))

    def _ramp_record(self, state, status, reason=''):
        ladder = state['ladder']
        entry = dict(started_utc=state['started_utc'],
                     end_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                     origin=state['origin'], status=status, reason=str(reason),
                     roi=list(state['roi']), start=state['start'], target=dict(ladder.target),
                     reached=dict(ladder.applied), radius_px=round(ladder.radius, 2),
                     final_center_roi_px=[round(v, 2) for v in ladder.center],
                     certified_by_limb_fit=ladder.certified(), steps=ladder.log())
        self.exposure_ramp_history.append(entry)
        try:
            out = pathlib.Path(self.event_directory.text()).expanduser()
            out.mkdir(parents=True, exist_ok=True)
            tag = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
            (out / f'exposure_ladder_{tag}.json').write_text(json.dumps(entry, indent=2) + '\n')
        except Exception as exc:
            print(f'Could not save exposure-ladder log: {exc}', file=sys.stderr)

    def _ramp_finish(self, frame):
        from exposure_ladder import SciencePositionTracker
        state = self.exposure_ramp
        ladder = state['ladder']
        tracker = SciencePositionTracker(frame, ladder.center, ladder.radius, ladder.applied,
                                         state['roi'], certified=ladder.certified())
        self._ramp_end()
        installed = self.detector.install_science_tracker(tracker, ladder.center, state['roi'])
        self._auto_geom_display_settings(ladder.applied['exposure_us'], ladder.applied['gain'])
        self._ramp_record(state, 'completed' if installed else 'not_installed')
        glare = next((s['glare_outline_beyond_limb_px'] for s in reversed(ladder.log())
                      if s['glare_outline_beyond_limb_px'] is not None), None)
        if installed:
            self.auto_geom_status.setText(
                f'Exposure ladder complete in {len(ladder.steps)} steps. True centre carried to '
                f"{ladder.applied['exposure_us']/1000:.3f} ms, gain {ladder.applied['gain']}"
                + (f'; glare outline {glare:.0f} px beyond the limb' if glare is not None else '')
                + ('. Position checked by limb fit on the ladder.' if ladder.certified() else
                   '. WARNING: no limb fit confirmed the ladder; positions are only used '
                   'when a limb fit confirms them.')
                + ' Re-enable flash monitoring/guiding when ready.')
        else:
            self.detector.request_limb_recheck()
            self.auto_geom_status.setText('Exposure ladder finished but the geometry changed '
                                          'meanwhile; the limb will be re-verified normally.')

    def _ramp_abort(self, reason):
        state = self.exposure_ramp
        if state is None:
            return
        ladder = state['ladder']
        self._ramp_end()
        self.detector.request_limb_recheck()
        applied = ladder.applied
        self.camera_thread.change_exposure(int(applied['exposure_us']))
        self.camera_thread.change_gain(int(applied['gain']))
        self._auto_geom_display_settings(applied['exposure_us'], applied['gain'])
        self._ramp_record(state, 'aborted', reason)
        self.auto_geom_status.setText(
            f'Exposure ladder stopped at {applied["exposure_us"]/1000:.3f} ms, gain '
            f'{applied["gain"]}: {reason}. Geometry is kept; the centre is re-verified with the '
            'standard limb trackers. Retry from here, or re-run Auto-find.')

    def check_auto_geom_watchdog(self):
        ramp = self.exposure_ramp
        if ramp is not None and time.monotonic() - ramp['last_progress'] > 15.0:
            self._ramp_abort('timed out waiting for camera frames at the new settings')
        state = self.auto_geom
        if (state is not None and state['phase'] in ('sweep', 'verify') and
                time.monotonic() - state['last_progress'] > 35.0):
            self.cancel_auto_geometry('Geometry search timed out waiting for camera frames/fits. '
                                      'Check SDK capture and try again.')

    def _manual_geometry_source(self):
        """Use an existing disk estimate or an editable ROI-centered starter.

        This is intentionally independent of deep-geometry success. A starter
        line has *no* automatic scientific significance until user approval.
        """
        previous = self.canvas.moon_detection
        if previous is not None and previous.get('circle') is not None:
            if previous.get('provisional'):
                return previous, True
            if (previous.get('terminator') and not previous.get('stale') and
                    validate_deep_boundary(previous['circle'],previous['terminator'])):
                return previous, False
            circle = previous['circle']
        elif self.detector.stable_circle is not None:
            circle = self.detector.stable_circle
        else:
            w,h = self.roi[2],self.roi[3]
            if min(w,h) < 80:
                return None, False
            circle = (w/2., h/2., 0.40 * min(w,h))
        seed = manual_seed_geometry(circle, reason='Unverified manual starter; adjust red circle and orange line')
        return seed, bool(seed is not None)

    def on_geometry_lock_toggled(self, checked):
        if not checked and self.calibration_preflight_until is not None:
            self.calibration_preflight_until = None
            self.detector.set_mount_verification(False)
            self.track_status.setText('Calibration preflight cancelled: geometry unlocked')
        if checked:
            source, provisional = self._manual_geometry_source()
            if (source is None or not self.detector.lock_geometry(
                    source, self.roi, allow_provisional=provisional)):
                self.geometry_lock.blockSignals(True)
                self.geometry_lock.setChecked(False)
                self.geometry_lock.blockSignals(False)
                self.detect_status.setText('Cannot lock: no usable Moon circle or ROI to edit')
                return
            self.canvas.moon_detection = source
            self.approve_manual_geometry.setEnabled(provisional)
            if provisional:
                self.auto_track.setChecked(False)
                self.flash_enable.setChecked(False)
                self.latest_moon = None
                self.tracking_verified = None
                self.tracking_measurements.clear()
                self.detect_status.setText(
                    'Provisional circle locked: adjust radius/position/orange line, '
                    'then approve manually. No guiding or flash detection yet.')
            else:
                self.detect_status.setText('Moon geometry locked; tracking center only')
            self.radius_spin.blockSignals(True)
            self.radius_spin.setValue(int(round(self.detector.locked_radius())))
            self.radius_spin.blockSignals(False)
            self.radius_spin.setEnabled(True)
            self.edit_circle.setEnabled(True)
            self.boundary_edit.setEnabled(True)
            self.boundary_shift.setEnabled(True)
            self._reset_boundary_shift_control()
            self.boundary_dark_normal = self._infer_boundary_dark_side()
            self.reset_manual_edits.setEnabled(True)
            self.margin_slider.setEnabled(False)
        else:
            self.on_cancel_circle()
            self.edit_circle.setChecked(False)
            self.edit_circle.setEnabled(False)
            self.boundary_edit.setChecked(False)
            self.boundary_edit.setEnabled(False)
            self.boundary_shift.setEnabled(False)
            self._reset_boundary_shift_control()
            self.boundary_dark_normal = None
            self.radius_spin.setEnabled(False)
            self.reset_manual_edits.setEnabled(False)
            self.approve_manual_geometry.setEnabled(False)
            self.detector.unlock_geometry()
            self.margin_slider.setEnabled(True)
            self.detect_status.setText('Moon geometry unlocked; refitting normally')
        self.flash_worker.configure(detection=None, restart=True)
        self.canvas.update()

    def on_approve_manual_geometry(self):
        if not self.geometry_lock.isChecked():
            return
        with self.detector.lock:
            frozen = self.detector.locked_geometry
            center = self.detector.locked_center_absolute
        if frozen is None or center is None:
            return
        cx,cy = center[0]-self.roi[0],center[1]-self.roi[1]
        circle = (cx,cy,float(frozen['radius']))
        line = np.asarray(frozen['terminator_offsets'],float) + [cx,cy]
        if not validate_search_boundary(circle,line):
            self.detect_status.setText('Manual boundary invalid; edit curve before approving')
            return
        self.auto_track.setChecked(False)
        self.flash_enable.setChecked(False)
        if self.detector.confirm_provisional_geometry():
            self.approve_manual_geometry.setEnabled(False)
            if self.calibration_matrix is not None and self.ekos is not None and self.ekos.connected:
                self.auto_track.setEnabled(True)
            self._refresh_edited_geometry()
            self.detect_status.setText(
                'Manual boundary approved. Waiting for a FRESH dark-limb position '
                'measurement before guiding or flash monitoring.')
            self.auto_geom_status.setText('Manual geometry approved; verify Moon detection before monitoring.')

    def on_edit_circle_toggled(self, enabled):
        if enabled:
            if self.calibration_preflight_until is not None:
                self.calibration_preflight_until = None
                self.detector.set_mount_verification(False)
                self.track_status.setText('Calibration preflight cancelled: circle being edited')
            self.boundary_edit.setChecked(False)
            self.select_roi_button.setChecked(False)
            # Manual centering is intentionally a supervised operation.
            self.auto_track.setChecked(False)
            self.tracking_verified = None
            self.tracking_measurements.clear()
            if self.calibration_step is not None:
                self.calibration_step = None
                self.calibration_direction = None
                self.detector.set_calibration_active(False)
                self.detector.set_mount_verification(False)
                self.track_status.setText('Calibration interrupted by manual circle positioning')
            self.tracking_pulse_queue = []
            self.flash_worker.configure(detection=None, restart=True)
            self.canvas.circle_preview_active = True
            self.detect_status.setText('Drag the circle, then validate its position')
        else:
            if self.pending_circle_center is not None:
                self.on_cancel_circle()
            self.canvas.circle_preview_active = False
        self.canvas.edit_circle = bool(enabled and self.geometry_lock.isChecked())
        self.canvas.update()

    def on_circle_drag_started(self):
        self.auto_track.setChecked(False)
        self.tracking_verified = None
        self.tracking_measurements.clear()
        self.flash_worker.configure(detection=None, restart=True)

    def on_circle_center_previewed(self, center):
        self.pending_circle_center = tuple(map(float, center))
        self.accept_circle.setEnabled(True)
        self.cancel_circle.setEnabled(True)
        self.detect_status.setText('Proposed center: click Validate to accept, or Cancel')

    def on_accept_circle(self):
        proposed = self.pending_circle_center
        if proposed is None or not self.detector.set_locked_center_manual(proposed, self.roi):
            self.detect_status.setText('Manual center rejected: unlock/reposition and retry')
            return
        self.pending_circle_center = None
        self.accept_circle.setEnabled(False)
        self.cancel_circle.setEnabled(False)
        self.canvas.circle_preview_active = False
        self.canvas.edit_circle = False
        self.edit_circle.blockSignals(True)
        self.edit_circle.setChecked(False)
        self.edit_circle.blockSignals(False)
        # The user supplies a position, not evidence of a correctly found limb.
        # Reacquisition must succeed in a NEW frame before guiding/analysis.
        self.latest_moon = None
        self.tracking_verified = None
        self.tracking_measurements.clear()
        self.canvas.moon_detection['stale'] = True
        self.flash_worker.configure(detection=None, restart=True)
        self.detect_status.setText('Manual center accepted; verifying dark limb before tracking')
        self.canvas.update()

    def on_cancel_circle(self):
        self.pending_circle_center = None
        self.accept_circle.setEnabled(False)
        self.cancel_circle.setEnabled(False)
        self.canvas.circle_preview_active = False
        self.canvas.drag_circle_origin = None
        self.canvas.drag_circle_center = None
        self._refresh_edited_geometry()
        self.canvas.update()

    def on_locked_radius_changed(self, value):
        if not self.geometry_lock.isChecked():
            return
        if not self.detector.resize_locked_radius(value):
            original = self.detector.locked_radius()
            self.radius_spin.blockSignals(True)
            self.radius_spin.setValue(int(round(original)))
            self.radius_spin.blockSignals(False)
            self.detect_status.setText('Radius edit rejected (invalid geometry or excessive change)')
            return
        self._refresh_edited_geometry()
        self.detect_status.setText(f'Locked Moon radius set to {value} px')

    def _reset_boundary_shift_control(self):
        self.boundary_shift.blockSignals(True)
        self.boundary_shift.setValue(0.0)
        self.boundary_shift.blockSignals(False)
        self.boundary_shift_previous = 0.0

    def _infer_boundary_dark_side(self):
        """Read actual preview brightness to determine the safe slider sign.

        Never infer the bright/dark orientation solely from the fitted curve:
        a gibbous or overexposed crescent can lie on either side.
        """
        image = self.latest_image
        if image is None:
            return None
        with self.detector.lock:
            frozen = self.detector.locked_geometry
            absolute = self.detector.locked_center_absolute
            if frozen is None or absolute is None:
                return None
            cx,cy = absolute[0]-self.roi[0], absolute[1]-self.roi[1]
            r = float(frozen['radius'])
            curve = (np.asarray(frozen['terminator_offsets'],float)+[cx,cy])
        def sample(x,y):
            try:
                return image.pixelColor(int(x),int(y)).red()
            except (ValueError, IndexError, RuntimeError):
                return None
        return infer_dark_normal((cx,cy,r), curve, sample, (image.height(),image.width()))

    def on_boundary_shift_changed(self, value):
        if not self.geometry_lock.isChecked():
            return
        if self.boundary_dark_normal is None:
            self.boundary_dark_normal = self._infer_boundary_dark_side()
        if self.boundary_dark_normal is None:
            self.boundary_shift.blockSignals(True)
            self.boundary_shift.setValue(self.boundary_shift_previous)
            self.boundary_shift.blockSignals(False)
            self.detect_status.setText('Cannot determine dark side from image. Adjust exposure or use cyan edit handles.')
            return
        delta = (float(value)-float(self.boundary_shift_previous))/100.0
        if abs(delta) < 1e-8:
            return
        # The UI and flash mask update from the same locked geometry. Avoid
        # using an old mask during an adjustment.
        self.flash_worker.configure(detection=None, restart=True)
        if not self.detector.push_locked_boundary(delta, self.boundary_dark_normal):
            self.boundary_shift.blockSignals(True)
            self.boundary_shift.setValue(self.boundary_shift_previous)
            self.boundary_shift.blockSignals(False)
            self.detect_status.setText('Orange line shift rejected: outside red Moon circle; use smaller adjustment')
            self._refresh_edited_geometry()
            return
        self.boundary_shift_previous = float(value)
        self._refresh_edited_geometry()
        self.detect_status.setText(f'Orange boundary offset: {value:+.1f}% of lunar radius')

    def on_boundary_edit_toggled(self, enabled):
        self.canvas.edit_boundary = bool(enabled and self.geometry_lock.isChecked())
        if enabled and self.select_roi_button.isChecked():
            self.select_roi_button.setChecked(False)
        self.canvas.update()

    def on_boundary_edit_started(self):
        # Do not evaluate flash candidates using a boundary while it is being
        # interactively reshaped. No mount movements are triggered by editing.
        self.flash_worker.configure(detection=None, restart=True)

    def on_boundary_edited(self, curve):
        if not self.geometry_lock.isChecked():
            return
        if self.detector.edit_locked_boundary(curve, self.roi):
            self.detect_status.setText('Manual orange boundary accepted')
        else:
            self.detect_status.setText('Invalid orange boundary: edit rejected')
        self._refresh_edited_geometry()

    def on_reset_manual_edits(self):
        if self.detector.reset_locked_edits():
            self._reset_boundary_shift_control()
            self.radius_spin.blockSignals(True)
            self.radius_spin.setValue(int(round(self.detector.locked_radius())))
            self.radius_spin.blockSignals(False)
            self._refresh_edited_geometry()
            self.detect_status.setText('Restored original locked geometry')

    def _refresh_edited_geometry(self):
        # The edited geometry is published synchronously to both the GUI and
        # the flash worker. Preserve the last fresh-measurement/stale flag;
        # manual editing itself is never evidence the Moon was detected.
        with self.detector.lock:
            frozen = self.detector.locked_geometry
            center = self.detector.locked_center_absolute
        if frozen is not None and center is not None:
            cx,cy = center[0]-self.roi[0],center[1]-self.roi[1]
            current = self.canvas.moon_detection or {}
            answer = {k:v for k,v in frozen.items() if k not in ('terminator_offsets','radius')}
            answer['circle'] = (cx,cy,float(frozen['radius']))
            answer['terminator'] = (frozen['terminator_offsets'] + [cx,cy]).tolist()
            answer['stale'] = bool(current.get('stale', True))
            if validate_search_boundary(answer['circle'],answer['terminator']):
                self.canvas.moon_detection = answer
                self.flash_worker.configure(
                    detection=(None if answer.get('provisional') else answer), restart=True)
        self.canvas.update()

    def on_detection_toggled(self, checked):
        self.detector.set_enabled(checked)
        if not checked and self.geometry_lock.isChecked():
            self.geometry_lock.setChecked(False)
        if not checked:
            self.flash_enable.setChecked(False)
        if not checked:
            self.auto_track.setChecked(False)
            self.canvas.moon_detection = None
            self.detect_status.setText('Moon detection off')
        else:
            self.detect_status.setText('Moon: searching…')
        self.canvas.update()

    def toggle_overlays(self, _checked):
        self.canvas.show_moon_circle = self.circle_checkbox.isChecked()
        self.canvas.show_terminator = self.term_checkbox.isChecked()
        self.canvas.update()

    def margin_changed(self, value):
        self.dark_margin_frac = value / 1000.0
        self.margin_label.setText(f'Minimum dark-side margin: {self.dark_margin_frac * 100:.1f}% radius')
        self.detector.set_margin(self.dark_margin_frac)
        if self.detect_checkbox.isChecked():
            self.detect_status.setText('Moon: searching…')
            self.canvas.moon_detection = None
            self.canvas.update()


    # ---- Ekos-guided lunar centering -------------------------------------
    def mount_backend_changed(self, name):
        """Select a mount protocol; never reuse calibration across protocols."""
        if self.ekos_future is not None:
            self.ekos_status.setText('Wait for mount operation to finish before switching')
            self.mount_backend_combo.blockSignals(True)
            self.mount_backend_combo.setCurrentText(self.mount_backend_name if self.mount_backend_name != 'No mount' else 'No mount (camera only)')
            self.mount_backend_combo.blockSignals(False)
            return
        self.auto_track.setChecked(False)
        self.calibration_matrix = None
        self.calibration_step = None
        self.calibration_preflight_until = None
        # A mount protocol may change before detector startup (e.g. if
        # a Qt widget emits currentTextChanged during construction).
        # In that case there is no detector calibration to invalidate.
        detector = getattr(self, "detector", None)
        if detector is not None:
            detector.set_calibration_active(False)
            detector.set_mount_verification(False)
        self.tracking_pulse_queue = []
        self.mount_speed_ready = False
        self.auto_track.setEnabled(False)
        self.calibrate_button.setEnabled(False)
        for b in self.motion_buttons.values():
            b.setEnabled(False)
        self.lock_button.setEnabled(False)
        if getattr(self, 'ekos', None) is not None:
            if self.ekos.connected:
                try:
                    self.ekos.stop().result(timeout=5)  # Stop before replacing mount.
                except Exception as exc:
                    self.ekos_status.setText(f'Cannot switch mount safely: {exc}')
                    self.mount_backend_combo.blockSignals(True)
                    self.mount_backend_combo.setCurrentText(self.mount_backend_name)
                    self.mount_backend_combo.blockSignals(False)
                    return
            self.ekos.shutdown()
        self.mount_backend_name = name
        self.ekos = (EkosPulseBridge() if name == 'Ekos D-Bus' else
                     ASCOMPulseBridge('alpaca', self.mount_address.text())
                     if name.startswith('ASCOM Alpaca') else
                     ASCOMPulseBridge('com', self.mount_address.text())
                     if name.startswith('ASCOM COM') else None)
        ekos = name == 'Ekos D-Bus'
        disabled = name.startswith('No mount')
        self.mount_device.setEnabled(ekos)
        self.mount_address.setEnabled(not ekos and not disabled)
        self.mount_slew_slider.setEnabled(False)
        self.correction_mode.setEnabled(ekos)
        if not ekos and not disabled:
            self._sync_correction_mode('guide')     # ASCOM PulseGuide
        self.mount_slew_label.setText('Ekos slew speed: 8×' if ekos else
                                      'ASCOM: driver guide rate (configure in driver)' if not disabled else
                                      'No mount: manual lunar centering')
        self.connect_ekos_button.setEnabled(not disabled)
        self.connect_ekos_button.setText('Connect mount' if not disabled else 'No mount')
        self.ekos_status.setText('Mount: disconnected' if not disabled else 'Camera-only mode')

    def connect_ekos(self):
        if self.ekos_future is not None or self.ekos is None:
            return
        self.connect_ekos_button.setEnabled(False)
        self.ekos_status.setText(f'{self.mount_backend_name}: connecting…')
        self.mount_speed_ready = False
        self.mount_slew_slider.setEnabled(False)
        self.ekos_kind = 'connect'
        if isinstance(self.ekos, ASCOMPulseBridge):
            self.ekos.address = self.mount_address.text().strip()
            self.ekos_future = self.ekos.connect()
        else:
            self.ekos_future = self.ekos.connect(
                self.mount_device.currentText().strip(), self.mount_slew_slider.value(),
                prefer_guide=(self.correction_mode.currentData() == 'guide'))

    def mount_speed_preview(self, index):
        names = ('1×', '2×', '8×', '16×', '64×', '128×', '256×', '512×', 'MAX')
        self.mount_slew_label.setText(f'CEM70 slew speed: {names[index]} (selected)')

    def mount_speed_commit(self):
        if not isinstance(self.ekos, EkosPulseBridge):
            return  # ASCOM controls its own guide rate; not a CEM70 Ekos slew index.
        index = self.mount_slew_slider.value()
        if self.ekos is not None and self.ekos.connected and self.ekos.backend is None:
            self.ekos_status.setText('8× slew motion is not available on this connection')
            return
        if self.active_pulse_mode() == 'guide':
            # Guide-pulse calibration does not depend on the slew speed, which
            # now only affects manual moves.  Keep calibration and guiding.
            if (self.ekos is not None and self.ekos.connected) and self.ekos_future is None \
                    and not self.auto_track.isChecked() and self.calibration_step is None:
                self.mount_slew_slider.setEnabled(False)
                for button in self.motion_buttons.values():
                    button.setEnabled(False)
                self.ekos_kind = 'speed'
                self.ekos_future = self.ekos.set_slew_rate(index)
            else:
                self.ekos_status.setText('Slew speed applies to manual moves; change it while '
                                         'drift correction and calibration are off')
            return
        # Calibrated px/ms response is speed-dependent: never reuse old values.
        self.calibration_matrix = None
        self.calibration_step = None
        self.calibration_direction = None
        self.detector.set_calibration_active(False)
        self.detector.set_mount_verification(False)
        self.tracking_pulse_queue = []
        self.auto_track.setChecked(False)
        self.auto_track.setEnabled(False)
        self.mount_speed_ready = False
        if (self.ekos is not None and self.ekos.connected) and self.ekos_future is None:
            self.mount_slew_slider.setEnabled(False)
            self.calibrate_button.setEnabled(False)
            for button in self.motion_buttons.values():
                button.setEnabled(False)
            self.ekos_kind = 'speed'
            self.ekos_future = self.ekos.set_slew_rate(index)
            self.track_status.setText('Mount speed changed; calibration required')
        elif (self.ekos is not None and self.ekos.connected):
            self.ekos_status.setText('Speed change pending: wait for current command to finish and reconnect')

    # ---- v3.28 correction method helpers ---------------------------------
    def active_pulse_mode(self):
        """'guide' or 'motion' for the connected mount, else None."""
        ekos = getattr(self, 'ekos', None)
        if ekos is None:
            return None
        if isinstance(ekos, ASCOMPulseBridge):
            return 'guide'
        return getattr(ekos, 'mode', None) or self.correction_mode.currentData()

    def guide_profile(self):
        return profile_for(self.active_pulse_mode())

    def _sync_correction_mode(self, mode):
        """Show ``mode`` in the selector without side effects; adapt an
        untouched (recommended) deadband to the new mechanism."""
        previous = self.correction_mode.currentData()
        index = self.correction_mode.findData(mode)
        if index >= 0:
            self.correction_mode.blockSignals(True)
            self.correction_mode.setCurrentIndex(index)
            self.correction_mode.blockSignals(False)
        if previous != mode and \
                self.deadband_spinner.value() == profile_for(previous).recommended_deadband_px:
            self.deadband_spinner.setValue(profile_for(mode).recommended_deadband_px)

    def _invalidate_mount_calibration(self, message):
        self.calibration_matrix = None
        self.calibration_step = None
        self.calibration_direction = None
        self.calibration_preflight_until = None
        detector = getattr(self, 'detector', None)
        if detector is not None:
            detector.set_calibration_active(False)
            detector.set_mount_verification(False)
        self.tracking_pulse_queue = []
        self.auto_track.setChecked(False)
        self.auto_track.setEnabled(False)
        self.track_status.setText(message)

    def on_correction_mode_changed(self, _index):
        mode = self.correction_mode.currentData()
        ekos = self.ekos
        previous = (ekos.mode if isinstance(ekos, EkosPulseBridge) and ekos.connected
                    else ('motion' if mode == 'guide' else 'guide'))
        if isinstance(ekos, EkosPulseBridge) and ekos.connected:
            if self.ekos_future is not None or self.calibration_step is not None:
                self._sync_correction_mode(previous)
                self.ekos_status.setText('Wait for the current mount command or calibration '
                                         'to finish before changing the correction method')
                return
            try:
                ekos.set_mode(mode)
            except Exception as exc:
                self._sync_correction_mode(previous)
                self.ekos_status.setText(f'Cannot use that correction method: {exc}')
                return
        # Keep an untouched deadband at the recommendation for the new method.
        if self.deadband_spinner.value() == profile_for(previous).recommended_deadband_px:
            self.deadband_spinner.setValue(profile_for(mode).recommended_deadband_px)
        if isinstance(ekos, EkosPulseBridge) and ekos.connected:
            self._invalidate_mount_calibration(
                'Correction method changed to ' +
                ('guide pulses' if mode == 'guide' else '8× slew motion') +
                ': calibrate again')

    def manual_pulse(self, direction):
        if self.calibration_step is not None or self.auto_track.isChecked():
            return
        # Manual recentring keeps the fast 8× move when it is available.
        if isinstance(self.ekos, EkosPulseBridge) and self.ekos.backend is not None:
            self.start_pulse(direction, self.pulse_duration.value(), 'manual', mode='motion')
        else:
            self.start_pulse(direction, self.guide_cal_pulse.value(), 'manual', mode='guide')

    def start_pulse(self, direction, duration, kind, mode=None):
        if self.ekos_future is not None or not (self.ekos is not None and self.ekos.connected) or not self.mount_speed_ready:
            return False
        mode = mode or self.active_pulse_mode()
        try:
            # Mount pulses shift fixed lunar features across the sensor.
            # Clear the temporal flash baseline before each deliberate move.
            # v3.28: a guide-rate correction moves the Moon by only ~0.1 px
            # per frame; the flash worker's mask translation absorbs that, so
            # its temporal baseline is kept.
            if not (kind == 'tracking' and mode == 'guide'):
                self.flash_worker.configure(restart=True)
            if isinstance(self.ekos, EkosPulseBridge):
                self.ekos_future = self.ekos.pulse(direction, duration, mode)
            else:
                self.ekos_future = self.ekos.pulse(direction, duration)
            self.detector.note_deliberate_mount_pulse(manual=(kind == 'manual'))
            # Record actual commanded moves alongside image-derived centers.
            # A late drift can now be compared with the exact pulse sequence.
            self.geometry_tracking_log.append(dict(
                utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                event='mount_pulse_command', direction=str(direction),
                duration_ms=int(duration), kind=str(kind), mode=str(mode)))
            if len(self.geometry_tracking_log) > 400:
                self.geometry_tracking_log.pop(0)
            self.mount_slew_slider.setEnabled(False)
            self.ekos_kind = kind
            self.ekos_status.setText(f'Mount: {direction} {"guide pulse" if mode == "guide" else "8× move"} '
                                     f'{duration} ms…')
            return True
        except Exception as exc:
            self.tracking_failed(str(exc))
            return False

    def poll_ekos(self):
        future = self.ekos_future
        if future is not None and future.done():
            kind = self.ekos_kind
            self.ekos_future = None
            self.ekos_kind = None
            self.ekos.busy = False
            try:
                result = future.result()
            except Exception as exc:
                self.detector.cancel_mount_motion()
                self.tracking_failed(str(exc))
                return
            if kind == 'connect':
                self.ekos.connected = True
                self.mount_speed_ready = True
                if isinstance(self.ekos, EkosPulseBridge):
                    wanted = self.correction_mode.currentData()
                    self._sync_correction_mode(self.ekos.mode)
                    if wanted == 'guide' and self.ekos.mode != 'guide':
                        result = (str(result) + ' — this mount offers no INDI timed guide '
                                  'pulses, so corrections use 8× slew motion')
                self.mount_slew_slider.setEnabled(isinstance(self.ekos, EkosPulseBridge)
                                                  and self.ekos.backend is not None)
                self.connect_ekos_button.setText('Mount connected')
                self.ekos_status.setText(str(result))
                self.calibrate_button.setEnabled(True)
                for b in self.motion_buttons.values():
                    b.setEnabled(True)
                self.lock_button.setEnabled(True)
            elif kind == 'speed':
                self.mount_speed_ready = True
                self.mount_slew_slider.setEnabled(True)
                self.calibrate_button.setEnabled(True)
                for button in self.motion_buttons.values():
                    button.setEnabled(True)
                self.ekos_status.setText(str(result))
            elif kind == 'calibration':
                self.calibration_step_started = time.monotonic()
                self.settle_until = time.monotonic() + 1.0
                self.track_status.setText(f'Calibration: measuring {self.calibration_direction}…')
            elif kind == 'tracking':
                self.settle_until = time.monotonic() + self.guide_profile().settle_s
                self.last_correction = time.monotonic()
                if self.tracking_post_pulse is not None:
                    self.tracking_post_pulse['settle_until'] = self.settle_until
                # Measurements gathered during motion are not valid evidence.
                self.tracking_verified = None
                self.tracking_measurements.clear()
                self.ekos_status.setText('Mount: correction complete; verifying displacement')
            elif kind == 'manual':
                self.ekos_status.setText('Mount: pulse complete')
            if kind in ('manual', 'tracking', 'calibration'):
                self.mount_slew_slider.setEnabled(isinstance(self.ekos, EkosPulseBridge) and
                                                  self.calibration_step is None and not self.auto_track.isChecked())

        if self.ekos_future is not None:
            return
        now = time.monotonic()
        if self.calibration_preflight_until is not None:
            if (self.latest_moon is not None and now-self.latest_moon[2] <= 1.8):
                # Only usable_lunar_center() can install a provisional center,
                # requiring independent fresh physical-limb verification.
                self.calibration_preflight_until = None
                self.start_calibration()
            elif (now >= self.calibration_preflight_until or
                  not self.geometry_lock.isChecked() or
                  self.auto_geom is not None):
                self.calibration_preflight_until = None
                self.detector.set_mount_verification(False)
                self.track_status.setText(
                    'Calibration NOT started: no independently verified fresh lunar limb. '
                    'Check locked red circle, ROI and camera exposure; no mount pulses sent.')
            return
        if self.calibration_step is not None:
            self.advance_calibration(now)
        elif self.auto_track.isChecked():
            self.update_tracking(now)

    def start_calibration(self):
        if not (self.ekos is not None and self.ekos.connected) or self.ekos_future is not None:
            return
        if self.latest_moon is None or time.monotonic() - self.latest_moon[2] > 2.0:
            if self.auto_geom is not None:
                self.track_status.setText(
                    'Calibration not started: first accept the proposed lunar geometry.')
                return
            if not self.geometry_lock.isChecked():
                self.track_status.setText(
                    'Calibration not started: no fresh lunar center. '
                    'Accept the proposed red circle and lock geometry first.')
                return
            # The orange terminator may remain provisional: calibration needs
            # only a fresh independent measurement of the physical lunar limb.
            # Preflight does NOT pulse the mount and times out safely.
            self.auto_track.setChecked(False)
            self.calibration_preflight_until = time.monotonic() + 10.0
            self.detector.set_mount_verification(True)
            self.track_status.setText(
                'Calibration preflight: verifying lunar outer limb on fresh frames '
                '(terminator approval is NOT needed for center measurement). '
                'No mount pulses yet.')
            return
        self.calibration_preflight_until = None
        self.auto_track.setChecked(False)
        self.detector.set_calibration_active(True)
        self.detector.set_mount_verification(self.geometry_lock.isChecked())
        self.calibration_matrix = None
        self.auto_track.setEnabled(False)
        self.calibration_samples = {}
        self.calibration_responses = {}
        self.backlash_ms = {d:0. for d in ('N','S','E','W')}
        self.previous_track_direction = {'NS': None, 'EW': None}
        self.calibration_step = 0
        self.calibration_direction = None
        self.calibration_started = time.monotonic()
        self.calibration_step_started = time.monotonic()
        self.calibration_recovering = False
        self.calibration_mode = self.active_pulse_mode()
        self.calibration_guide_ms = int(self.guide_cal_pulse.value())
        self.calibration_run = []
        self.calibration_run_id = 0
        self.calibration_note = ''
        self.settle_until = time.monotonic()
        self.advance_calibration(time.monotonic())

    # ---- guide-pulse calibration with reversal slack (backlash) -----------
    CAL_MIN_GUIDE_MS = 100            # shortest calibration step after halving
    CAL_SLACK_BUDGET_MS = 20000       # pulse time allowed to take up slack per run
    CAL_ENGAGED_PX = 3.0              # a pulse must move at least this much to count

    def _guide_calibration_measure(self, dx, dy, motion, too_far):
        """Evaluate one guide-calibration pulse.  Returns True when the
        caller should go on to issue the next pulse (same or next step),
        False when calibration stopped.

        Each pair in the sequence (N N, S S, ...) is a *run* in one direction.
        After a reversal the first pulses may only take up slack (backlash):
        they barely move the Moon.  v3.28 first doubled the step on any small
        move, so with backlash the step grew while the gears were slack, and
        the first engaged pulse then moved the Moon too far.  Now:

        * the step length is kept while slack is being taken up (until the
          Moon moves at a steady rate, within a 20 s pulse budget per run);
        * it is doubled only when the mount is engaged (two consecutive
          pulses at a similar rate) and still moves less than 3 px;
        * a pulse that moves the Moon too far halves the step and repeats it
          (down to 100 ms) instead of stopping calibration.
        """
        ms = int(self.calibration_pulse_ms)
        direction = self.calibration_direction
        # The Moon moved, whatever we decide: rebase the trusted centre.
        self.detector.confirm_mount_motion()
        self.calibration_direction = None
        if motion > too_far:
            if ms > self.CAL_MIN_GUIDE_MS:
                self.calibration_guide_ms = max(self.CAL_MIN_GUIDE_MS, ms // 2)
                self.guide_cal_pulse.setValue(self.calibration_guide_ms)
                self._calibration_note(
                    f'Calibration: {motion:.0f} px for {ms} ms (too far); repeating with '
                    f'{self.calibration_guide_ms} ms guide pulses')
                return True                  # same step, shorter pulse
            self.calibration_step = None
            self.detector.set_calibration_active(False)
            self.detector.set_mount_verification(False)
            self._calibration_note(
                f'Calibration stopped: {motion:.0f} px for a {ms} ms guide pulse. Lower the '
                'guide rate in the mount driver (or use binning / a smaller image scale).')
            return False
        run = self.calibration_run
        # Once this axis has an engaged response (from the other direction or
        # an earlier run), judge movement ALONG the axis, so that slow drift
        # during slack take-up is not mistaken for a short step.
        unit = self._calibration_axis_unit(direction)

        def moved(r):
            if unit is None:
                return math.hypot(r[0], r[1])
            return max(0.0, r[0] * unit[0] + r[1] * unit[1])
        motion = moved((dx, dy))
        rate = motion / max(ms, 1)
        prev_rate = (moved(run[-1]) / max(run[-1][2], 1)) if run else None
        response = (dx, dy, ms, self.calibration_run_id)
        self.calibration_responses.setdefault(direction, []).append(response)
        run.append(response)
        spent = sum(r[2] for r in run)
        first_of_pair = self.calibration_step % 2 == 0
        engaged = (prev_rate is not None and motion >= self.CAL_ENGAGED_PX and
                   prev_rate >= 0.6 * rate)
        if first_of_pair:
            self.calibration_step += 1       # the pair's second pulse follows
            return True
        if engaged:
            self.calibration_step += 1       # run complete
            self._start_calibration_run()
            return True
        # Still slack: no movement yet, the previous pulse barely moved, or the
        # rate is still climbing (gears engaging part-way through the run).
        still_slack = prev_rate is None or motion < 1.0 or prev_rate * ms < 1.0 or \
            prev_rate < 0.6 * rate
        if still_slack and spent < self.CAL_SLACK_BUDGET_MS:
            tiny = 0
            for r in reversed(run):
                if moved(r) >= 1.0:
                    break
                tiny += 1
            if tiny >= 4 and ms < profile_for('guide').calibration_max_ms:
                # Four pulses without movement: either a lot of slack or a very
                # slow guide rate.  Lengthen the step; if the engaged mount then
                # moves too far, the overshoot rule halves it again.
                self.calibration_guide_ms = min(profile_for('guide').calibration_max_ms, 2 * ms)
                self.guide_cal_pulse.setValue(self.calibration_guide_ms)
                self._calibration_note(
                    f'Calibration: no movement after {tiny} pulses of {ms} ms ({direction}); '
                    f'trying {self.calibration_guide_ms} ms')
                return True
            self._calibration_note(
                f'Calibration: taking up reversal slack ({direction}, {spent / 1000:.1f} s of '
                f'pulses so far, last move {motion:.1f} px)…')
            return True                      # repeat this step, same length
        if motion < self.CAL_ENGAGED_PX and ms < profile_for('guide').calibration_max_ms:
            # Engaged but too little motion per pulse: a genuinely short step.
            self.calibration_guide_ms = min(profile_for('guide').calibration_max_ms, 2 * ms)
            self.guide_cal_pulse.setValue(self.calibration_guide_ms)
            self._calibration_note(
                f'Calibration: {motion:.1f} px for {ms} ms; repeating with '
                f'{self.calibration_guide_ms} ms guide pulses')
            return True
        # Budget used up (or already at the longest step): accept and move on;
        # calibrate_vectors() reports if the result is unusable.
        self.calibration_step += 1
        self._start_calibration_run()
        return True

    def _calibration_note(self, text):
        """Explain the last calibration decision; shown with the next
        'Calibrating …' status (which would otherwise overwrite it)."""
        self.calibration_note = str(text)
        self.track_status.setText(self.calibration_note)

    def _calibration_axis_unit(self, direction):
        """Unit image vector of an ENGAGED move in ``direction``, from an
        earlier completed run of this direction or the opposite one."""
        opposite = {'N': 'S', 'S': 'N', 'E': 'W', 'W': 'E'}[direction]
        for d, sign in ((direction, 1.0), (opposite, -1.0)):
            done = [r for r in self.calibration_responses.get(d, [])
                    if len(r) >= 4 and r[3] < self.calibration_run_id]
            if done:
                v = np.array(done[-1][:2], float) * sign
                n = float(np.linalg.norm(v))
                if n >= self.CAL_ENGAGED_PX:
                    return v / n
        return None

    def _start_calibration_run(self):
        self.calibration_run = []
        self.calibration_run_id += 1

    def advance_calibration(self, now):
        # Guide-rate steps are longer (and may be lengthened automatically).
        limit = 600 if getattr(self, 'calibration_mode', None) == 'guide' else 180
        if now - self.calibration_started > limit:
            self.tracking_failed('Calibration timed out waiting for reliable frames')
            return
        # Never advance to another movement if the target was lost. Allow a
        # short reacquisition window, then stop calibration safely.
        if now > self.settle_until and self.calibration_direction is not None and (
                self.latest_moon is None or now - self.latest_moon[2] > 1.8):
            elapsed = now - self.calibration_step_started
            if elapsed <= 10.0:
                status = (f'Calibration {self.calibration_step+1}/{len(self.calibration_sequence)}: '
                          f'reacquiring Moon after {self.calibration_direction} pulse '
                          f'(wider search; {max(0,10-int(elapsed))} s left).')
                if status != self.track_status.text():
                    self.track_status.setText(status)
            if elapsed > 10.0:
                self.calibration_step = None
                self.calibration_direction = None
                self.detector.set_calibration_active(False)
                self.detector.set_mount_verification(False)
                self.track_status.setText('Calibration stopped: Moon could not be confirmed after the wider search. Check ROI and reduce pulse duration.')
                return
        if now < self.settle_until or self.latest_moon is None:
            return
        if now - self.latest_moon[2] > 1.8:
            return
        directions = self.calibration_sequence
        if self.calibration_direction is not None:
            # Require a fresh image after motion stopped and the mount settled.
            if self.latest_moon[2] <= self.settle_until:
                return
            dx = self.latest_moon[0] - self.calibration_baseline[0]
            dy = self.latest_moon[1] - self.calibration_baseline[1]
            motion = math.hypot(dx, dy)
            too_far = max(20.0, min(self.roi[2], self.roi[3]) * 0.035)
            if self.calibration_mode == 'guide':
                if not self._guide_calibration_measure(dx, dy, motion, too_far):
                    return
            else:
                if motion > too_far:
                    self.calibration_step = None
                    self.calibration_direction = None
                    self.detector.set_calibration_active(False)
                    self.detector.set_mount_verification(False)
                    self.track_status.setText(
                        f'Calibration stopped: {motion:.0f}px in one pulse, lower Ekos slew rate')
                    return
                # Only a fresh, plausible post-pulse measurement may update the
                # persistent trusted center reference.
                self.detector.confirm_mount_motion()
                # Preserve all repeated pulses, including the first pulse after
                # reversing a motor. The second same-direction pulse is taken as
                # the fully engaged response for that direction.
                response = (dx, dy, self.calibration_pulse_ms)
                self.calibration_responses.setdefault(self.calibration_direction, []).append(response)
                self.calibration_direction = None
                self.calibration_step += 1
        if self.calibration_step >= len(directions):
            try:
                # Last repeated pulse for each direction gives the engaged rate.
                samples = {d: self.calibration_responses[d][-1]
                           for d in ('N','S','E','W')}
                self.calibration_matrix = calibrate_vectors(samples)
                self.backlash_ms = estimate_backlash_ms(self.calibration_responses)
                if self.tracking_target is None:
                    self.tracking_target = (self.roi[2]/2, self.roi[3]/2)
                self.canvas.target_position = self.tracking_target
                rates = [1000.0 * float(np.linalg.norm(self.calibration_matrix[:, i]))
                         for i in (0, 1)]
                self.track_status.setText(
                    f'Calibration OK ({"guide pulses" if self.calibration_mode == "guide" else "8× motion"}: '
                    f'N/S {rates[0]:.1f} px/s, E/W {rates[1]:.1f} px/s). Reversal slack estimates: ' +
                    ', '.join(f'{d} {self.backlash_ms[d]:.0f} ms' for d in ('N','S','E','W')) +
                    ('.  NOTE: slow guide response; if drift correction cannot keep up, '
                     'raise the mount guide rate (e.g. 0.5x-0.9x sidereal) and recalibrate.'
                     if self.calibration_mode == 'guide' and min(rates) < 1.5 else ''))
                self.geometry_tracking_log.append(dict(
                    utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                    event='mount_calibration', mode=str(self.calibration_mode),
                    px_per_s_ns=round(rates[0], 3), px_per_s_ew=round(rates[1], 3),
                    matrix_px_per_ms=np.asarray(self.calibration_matrix).round(6).tolist(),
                    backlash_ms={d: round(float(v), 1) for d, v in self.backlash_ms.items()}))
                with self.detector.lock:
                    provisional = bool(self.detector.locked_geometry and
                                       self.detector.locked_geometry.get('provisional'))
                # The mount-to-pixel calibration is valid independently of
                # the orange line, but autonomous drift correction requires
                # separately approved geometry and live verification.
                self.auto_track.setEnabled(not provisional)
                if provisional:
                    self.track_status.setText(
                        'Calibration OK (center only). Drift correction remains OFF '
                        'until the orange boundary is manually approved.')
            except Exception as exc:
                self.track_status.setText(f'Calibration failed: {exc}')
            self.calibration_step = None
            self.detector.set_calibration_active(False)
            self.detector.set_mount_verification(False)
            return
        direction = directions[self.calibration_step]
        self.calibration_baseline = (self.latest_moon[0], self.latest_moon[1])
        self.calibration_pulse_ms = (self.calibration_guide_ms if self.calibration_mode == 'guide'
                                     else self.pulse_duration.value())
        self.calibration_step_started = now
        self.calibration_direction = direction
        note = getattr(self, 'calibration_note', '')
        self.calibration_note = ''
        self.track_status.setText(f'Calibrating {direction} ({self.calibration_step+1}/{len(directions)}, '
                                  f'{self.calibration_pulse_ms} ms '
                                  f'{"guide pulse" if self.calibration_mode == "guide" else "8× move"})…'
                                  + (f'  [{note}]' if note else ''))
        if not self.start_pulse(direction, self.calibration_pulse_ms, 'calibration',
                                mode=self.calibration_mode):
            self.calibration_step = None
            self.calibration_direction = None
            self.detector.set_calibration_active(False)
            self.detector.set_mount_verification(False)

    def lock_current_position(self):
        if self.latest_moon is None or time.monotonic()-self.latest_moon[2] > 2.0:
            self.track_status.setText('No recently detected lunar center')
            return
        self.tracking_target = (self.latest_moon[0], self.latest_moon[1])
        self.canvas.target_position = self.tracking_target
        self.canvas.update()
        self.track_status.setText('Locked current lunar center; corrections will maintain it')

    def on_guiding_deadband_changed(self, value):
        if self.auto_track.isChecked():
            self.detector.set_guiding_deadband(value)

    def on_auto_track(self, enabled):
        if enabled and self.geometry_lock.isChecked():
            with self.detector.lock:
                provisional = bool(self.detector.locked_geometry and
                                   self.detector.locked_geometry.get('provisional'))
            if provisional:
                self.auto_track.blockSignals(True)
                self.auto_track.setChecked(False)
                self.auto_track.blockSignals(False)
                self.detector.set_guiding_deadband(None)
                self.track_status.setText(
                    'Drift correction blocked: approve the orange boundary first.')
                return
        if enabled and (not (self.ekos is not None and self.ekos.connected) or self.calibration_matrix is None):
            self.auto_track.blockSignals(True)
            self.auto_track.setChecked(False)
            self.auto_track.blockSignals(False)
            self.detector.set_guiding_deadband(None)
            return
        self.detector.set_guiding_deadband(self.deadband_spinner.value() if enabled else None)
        self.tracking_pulse_queue = []
        self.tracking_error_count = 0
        self.tracking_verified = None
        self.tracking_post_pulse = None
        self.tracking_measurements.clear()
        self.tracking_pulses_without_progress = 0
        self.tracking_reconfirm = None
        self.tracking_jump_times = []
        self.detector.set_mount_verification(enabled)
        self.last_correction = time.monotonic() if enabled else 0.0
        self.track_status.setText('Tracking active' if enabled else 'Tracking stopped')

    def _stop_unsafe_tracking(self, reason):
        """Latch guiding off; never attempt another pulse automatically."""
        self.tracking_pulse_queue.clear()
        self.tracking_post_pulse = None
        self.tracking_verified = None
        self.tracking_measurements.clear()
        if self.auto_track.isChecked():
            self.auto_track.setChecked(False)
        self.track_status.setText('TRACKING STOPPED — ' + reason +
                                  '. Check the Moon position; re-enable manually.')

    # ---- v3.28: automatic recentring after a sudden jump ------------------
    JUMP_PAUSE_LIMIT = 8            # pauses allowed per ...
    JUMP_PAUSE_WINDOW_S = 900.0     # ... 15 minutes before guiding latches off

    def _pause_for_reconfirmation(self, reason, now=None):
        """Stop sending pulses until the Moon is reliably found again.

        Used for events that indicate the MOON (or its measurement) moved,
        not that the mount misbehaved: a jump larger than any commanded
        correction, successive measurements that disagree, a large offset,
        or a Moon not found after a pulse.  No pulse is sent while paused.
        Mount-response faults (wrong direction, repeated no progress) still
        latch guiding off.
        """
        now = time.monotonic() if now is None else now
        self.tracking_jump_times = [t for t in self.tracking_jump_times
                                    if now - t <= self.JUMP_PAUSE_WINDOW_S] + [now]
        if len(self.tracking_jump_times) > self.JUMP_PAUSE_LIMIT:
            self._stop_unsafe_tracking(
                f'the Moon position jumped {len(self.tracking_jump_times)} times in '
                f'{self.JUMP_PAUSE_WINDOW_S/60:.0f} min ({reason})')
            return
        if self.tracking_post_pulse is not None:
            # The response of the last pulse can no longer be judged; the
            # detector's commanded-motion window expires on its own.
            self.tracking_post_pulse = None
        self.tracking_pulses_without_progress = 0
        self.tracking_measurements.clear()
        self.tracking_verified = None
        self.tracking_reconfirm = dict(since=now, reason=str(reason))
        self.geometry_tracking_log.append(dict(
            utc=dt.datetime.now(dt.timezone.utc).isoformat(),
            event='guiding_paused_for_reconfirmation', reason=str(reason)))
        self.track_status.setText('Tracking paused: ' + str(reason) +
                                  '; waiting until the Moon is reliably found again…')

    def _position_reliable(self, _valid=None):
        """Strict evidence that the CURRENT Moon position is real: at least
        four independently verified centres spanning >= 1 s, all after the
        last mount pulse and within the last 3 s, that agree closely."""
        now = time.monotonic()
        valid = [v for v in self.tracking_history
                 if now - float(v[2]) <= 3.0 and float(v[2]) > self.settle_until]
        if len(valid) < 4:
            return False, f'{len(valid)}/4 confirming frames'
        span = float(valid[-1][2]) - float(valid[0][2])
        if span < 1.0:
            return False, 'confirming over at least 1 s'
        xs = np.array([v[0] for v in valid], float)
        ys = np.array([v[1] for v in valid], float)
        spread = float(np.max(np.hypot(xs - xs.mean(), ys - ys.mean())))
        tol = max(4.0, 0.01 * min(self.roi[2], self.roi[3]))
        if spread > tol:
            return False, f'positions still differ by {spread:.1f} px'
        return True, f'{len(valid)} frames agree within {spread:.1f} px'

    def _direction_calibration_vector(self, direction, milliseconds):
        samples = self.calibration_responses.get(direction, [])
        if not samples:
            return None
        dx, dy, ms = samples[-1][:3]
        if not ms:
            return None
        return dx * milliseconds/ms, dy * milliseconds/ms

    def _verify_tracking_response(self, now):
        pending = self.tracking_post_pulse
        if pending is None:
            return True
        if 'settle_until' not in pending or now < pending['settle_until']:
            return False
        verified = self.tracking_verified
        if verified is None or verified[2] <= pending['settle_until']:
            if now - pending['settle_until'] > 6.0:
                self._pause_for_reconfirmation('Moon not confirmed within 6 s after a pulse', now)
            else:
                self.track_status.setText('Tracking paused: searching for Moon after pulse…')
            return False
        before = pending['before']
        after = verified[:2]
        motion = (after[0] - before[0], after[1] - before[1])
        measured_length = math.hypot(*motion)
        expected = pending['expected']
        exp_length = math.hypot(*expected)
        # v3.28: a calibrated pulse cannot move the Moon much farther than
        # expected.  A far larger move is an outside jump (gust, snag, cable,
        # re-acquired position), not the mount's response: re-confirm the
        # position instead of judging (and latching on) this pulse.
        if measured_length > 3.0 * exp_length + max(10.0, 0.02 * min(self.roi[2], self.roi[3])):
            self._pause_for_reconfirmation(
                f'Moon moved {measured_length:.0f} px, far more than the '
                f'{exp_length:.1f} px correction', now)
            return False
        # A wrong-sign correction is decisive evidence of a mistaken center,
        # calibration, or mount response. Never repeat the same pulse blindly.
        dot = motion[0]*expected[0] + motion[1]*expected[1]
        if exp_length >= 2 and measured_length >= 4 and dot < -0.30*measured_length*exp_length:
            self._stop_unsafe_tracking('Moon moved opposite the calibrated pulse direction')
            return False
        error_before = pending['error_before']
        error_after = math.hypot(self.tracking_target[0]-after[0],
                                 self.tracking_target[1]-after[1])
        if error_after > error_before + max(5.0, 0.35*exp_length):
            self._stop_unsafe_tracking('centering error increased after correction')
            return False
        # v3.28: small guide pulses move the Moon by less than the measurement
        # noise; judge progress only for pulses expected to move enough.
        profile = self.guide_profile()
        along = dot / exp_length if exp_length > 0 else None
        verdict = progress_verdict(profile, error_before, error_after, exp_length,
                                   along_px=along, deadband_px=self.deadband_spinner.value())
        if verdict == 'none':
            self.tracking_pulses_without_progress += 1
            if self.tracking_pulses_without_progress >= profile.no_progress_strikes:
                self._stop_unsafe_tracking(
                    f'{profile.no_progress_strikes} pulses without measurable improvement')
                return False
        elif verdict == 'progress':
            self.tracking_pulses_without_progress = 0
        self.detector.confirm_mount_motion()
        self.tracking_post_pulse = None
        self.tracking_measurements.clear()
        self.tracking_measurements.append(verified)
        return True

    def update_tracking(self, now):
        # First validate the outcome of the *previous* pulse. This check must
        # run even before the normal five-second correction rate limit.
        if not self._verify_tracking_response(now):
            return
        profile = self.guide_profile()
        if now < self.settle_until or now - self.last_correction < profile.interval_s:
            return
        measured = self.tracking_verified
        if measured is None or now - measured[2] > 1.8:
            reason = self.tracking_failure_reason or 'no recent verified outer-limb frame'
            self.track_status.setText('Tracking paused: ' + reason)
            return
        # Require two independent, recent acquisitions that agree. This costs
        # no mount pulses and avoids a single mistaken center driving the mount.
        valid = recent_verified_measurements(self.tracking_measurements, now)
        if len(valid) < 2:
            self.track_status.setText('Tracking: confirming Moon center on another frame…')
            return
        if self.tracking_reconfirm is not None:
            reliable, detail = self._position_reliable(valid)
            if not reliable:
                self.track_status.setText(
                    'Tracking paused: ' + self.tracking_reconfirm['reason'] +
                    f'; confirming the new Moon position ({detail})…')
                return
            self.tracking_recoveries += 1
            self.geometry_tracking_log.append(dict(
                utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                event='guiding_resumed', after_s=round(now - self.tracking_reconfirm['since'], 1),
                detail=detail, reason=self.tracking_reconfirm['reason']))
            self.tracking_reconfirm = None
        first, second = valid[-2:]
        if math.hypot(first[0]-second[0], first[1]-second[1]) > max(5.0, 0.015*min(self.roi[2],self.roi[3])):
            self._pause_for_reconfirmation('successive center measurements disagree', now)
            return
        if self.tracking_target is None:
            self.track_status.setText('Tracking paused: lock current Moon position first')
            return
        error = (self.tracking_target[0] - measured[0],
                 self.tracking_target[1] - measured[1])
        deviation = math.hypot(*error)
        if deviation <= self.deadband_spinner.value():
            self.track_status.setText(f'Tracking: centered ({deviation:.1f} px error)')
            return
        if deviation > 0.2 * min(self.roi[2], self.roi[3]):
            # v3.28: large offsets are corrected only while the position is
            # strictly confirmed on every cycle (four agreeing frames).
            reliable, detail = self._position_reliable(valid)
            if not reliable:
                self.track_status.setText(
                    f'Tracking: large offset {deviation:.0f} px; confirming the Moon '
                    f'position before recentring ({detail})…')
                return
        try:
            # v3.28: the per-cycle pulse limits, cadence and reversal slack
            # come from the correction method's profile (guide pulses: up to
            # 1.5 s every ~2 s; 8x motion: up to 250 ms every 5 s).  The axis
            # with the larger expected movement is corrected first.  Safety
            # checks are unchanged: one pulse, then independent verification.
            choice = choose_correction(self.calibration_matrix, error, profile,
                                       self.guide_aggressiveness.value() / 100.0,
                                       self.previous_track_direction, self.backlash_ms)
            if choice is None:
                self.track_status.setText(f'Tracking error {deviation:.1f}px; below minimum pulse')
                return
            direction, ms, axis = choice
            expected = self._direction_calibration_vector(direction, ms)
            if expected is None:
                self._stop_unsafe_tracking('no measured calibration response for pulse')
                return
            self.tracking_post_pulse = dict(before=measured[:2], expected=expected,
                                            error_before=deviation, direction=direction)
            self.tracking_measurements.clear()
            self.tracking_verified = None
            if self.start_pulse(direction, ms, 'tracking'):
                self.previous_track_direction[axis] = direction
                self.track_status.setText(
                    f'Tracking: {deviation:.1f}px error; {direction} {ms}ms then verify Moon…')
            else:
                self.tracking_post_pulse = None
        except Exception as exc:
            self.tracking_failed(str(exc))

    def tracking_failed(self, reason):
        self.calibration_preflight_until = None
        self.detector.set_calibration_active(False)
        self.detector.set_mount_verification(False)
        self.auto_track.setChecked(False)
        self.calibration_step = None
        self.calibration_direction = None
        self.tracking_pulse_queue = []
        self.tracking_post_pulse = None
        self.tracking_verified = None
        self.tracking_measurements.clear()
        self.detector.set_mount_verification(False)
        self.calibration_matrix = None
        self.auto_track.setEnabled(False)
        self.mount_speed_ready = False
        self.mount_slew_slider.setEnabled(isinstance(self.ekos, EkosPulseBridge))
        self.track_status.setText(f'Mount control halted: {reason}')
        self.ekos_status.setText('Mount: error; reconnect required')
        self.ekos.connected = False
        self.connect_ekos_button.setEnabled(True)
        self.connect_ekos_button.setText('Retry mount connection')

    def _safe_mount_abort(self):
        try:
            if self.ekos is not None:
                self.ekos._abort()
        except Exception as exc:
            print('Warning: mount emergency abort failed:', exc, file=sys.stderr)

    def emergency_stop(self):
        self.calibration_preflight_until = None
        self.detector.set_calibration_active(False)
        self.detector.set_mount_verification(False)
        self.auto_track.setChecked(False)
        self.calibration_step = None
        self.calibration_direction = None
        self.tracking_pulse_queue = []
        # An emergency stop is sent by a separate direct command, not queued
        # behind a possibly stalled pulse executor.
        if (self.ekos is not None and self.ekos.connected):
            threading.Thread(target=self._safe_mount_abort, daemon=True).start()
        self.track_status.setText('STOP requested: check physical mount motion')

    def update_status(self):
        x, y, width, height = self.roi
        self.status_label.setText(f'{self.camera_name} | ROI ({x},{y}) {width}×{height} '
                                  f'of {self.sensor_width}×{self.sensor_height} | '
                                  f'{self.format_name} | Bin{self.bin_factor} | High-speed: {"ON" if self.high_speed_enabled else "OFF"} | {self.fps:.1f} fps | SDK drops: {self.dropped if self.dropped >= 0 else "n/a"} | '
                                  f'Analysis: {self.analysis_processed:,} processed / {self.analysis_evaluated:,} evaluated / 'f'{self.analysis_dropped:,} dropped / {self.analysis_queued} queued 'f'({self.analysis_fps:.1f} FPS) | Saved: '
                                  f'pixel {self.saved_event_counts["likely_pixel_error"]}, '
                                  f'satellite {self.saved_event_counts["likely_satellite"]}, '
                                  f'strong {self.saved_event_counts["strong_candidate"]}')

    def exposure_changed(self, position):
        if self.auto_geom is not None and self.auto_geom.get('phase') in ('sweep', 'verify'):
            self.cancel_auto_geometry('Manual exposure change interrupted automatic acquisition')
        us = max(self.exp_min, min(self.exp_max, position_to_exposure(position)))
        self.exp_label.setText(f'Exposure: {us / 1000:g} ms ({us:,} µs)')
        if self._divert_to_ramp():
            return
        self.camera_thread.change_exposure(us)
        self.detector.request_limb_recheck()
        self.latest_moon = None
        self.tracking_verified = None
        self.tracking_measurements.clear()
        self.flash_worker.configure(restart=True)

    def cooler_changed(self, checked):
        self.camera_thread.change_cooler(checked)

    def target_temp_changed(self, value):
        self.camera_thread.change_target_temp(value)

    def on_gps_status(self, gps):
        self.gps_label.setVisible(True)
        state = gps.get('state') or 'no data'
        text = f"GPS: {state}"
        if gps.get('frames'):
            text += f" ({gps.get('frames_locked', 0) * 100 // gps['frames']}% of frames locked)"
        if gps.get('arrival_delay_ms_median') is not None:
            text += f" | delay to PC {gps['arrival_delay_ms_median']:.1f} ms"
        if gps.get('header_errors'):
            text += f" | {gps['header_errors']} unreadable headers"
        self.gps_label.setText(text)
        colour = '#2a2' if state == 'locked' else '#c80'
        self.gps_label.setStyleSheet(f'color: {colour};')

    def on_temperature(self, telemetry):
        temp, power, cooler = telemetry
        self.camera_temp_label.setText('Sensor: — °C' if temp is None else f'Sensor: {temp:.1f} °C')
        self.cooler_power_label.setText('Cooler power: —' if power is None else f'Cooler power: {power}%')
        if cooler is not None and not self.cooler_checkbox.hasFocus():
            self.cooler_checkbox.blockSignals(True)
            self.cooler_checkbox.setChecked(cooler)
            self.cooler_checkbox.blockSignals(False)

    def gain_changed(self, value):
        if self.auto_geom is not None and self.auto_geom.get('phase') in ('sweep', 'verify'):
            self.cancel_auto_geometry('Manual gain change interrupted automatic acquisition')
        self.gain_label.setText(f'Gain: {value} (camera units)')
        if self._divert_to_ramp():
            return
        self.camera_thread.change_gain(value)
        self.detector.request_limb_recheck()
        self.latest_moon = None
        self.tracking_verified = None
        self.tracking_measurements.clear()
        self.flash_worker.configure(restart=True)

    def format_changed(self, index):
        if index >= 0:
            self.camera_thread.change_format(self.format_combo.itemData(index))
            self.flash_worker.configure(restart=True)

    def on_high_speed_status(self, supported, enabled, note):
        self.high_speed_enabled = bool(enabled)
        self.high_speed_supported = bool(supported)
        self.high_speed_checkbox.blockSignals(True)
        self.high_speed_checkbox.setChecked(self.high_speed_enabled)
        self.high_speed_checkbox.setEnabled(bool(supported))
        self.high_speed_checkbox.blockSignals(False)
        self.high_speed_label.setText(
            ('High-speed ON' if enabled else 'High-speed OFF') +
            (f' — {note}' if note else '') if supported else
            f'High-speed unavailable — {note}')
        self.update_status()

    def high_speed_changed(self, enabled):
        if enabled == self.high_speed_enabled:
            return
        self.high_speed_checkbox.setEnabled(False)
        self.high_speed_label.setText('Applying high-speed mode; restarting capture…')
        self.camera_thread.change_high_speed(enabled)
        self.flash_worker.configure(restart=True)

    def bin_changed(self, index):
        if index < 0:
            return
        desired = int(self.bin_combo.itemData(index))
        if desired == self.bin_factor:
            return
        # Binning changes pixel scale, so release fixed geometry first.
        if self.geometry_lock.isChecked():
            self.geometry_lock.setChecked(False)
        # Detection geometry, analysis buffers, and mount calibration have
        # coordinates in output pixels; all are reset on configuration change.
        self.flash_worker.configure(enabled=False, detection=None, restart=True)
        self.flash_enable.blockSignals(True)
        self.flash_enable.setChecked(False)
        self.flash_enable.blockSignals(False)
        self.flash_status.setText('Binning changed: re-enable flash monitoring after Moon reacquisition')
        self.auto_track.setChecked(False)
        self.camera_thread.change_bin(desired)

    def _prepare_roi_change(self):
        # Invalidate the old ROI-local center immediately. Do not let a pulse
        # from a prior coordinate system slip through during SDK reconfiguration.
        self.latest_moon = None
        self.tracking_pulse_queue = []
        self.settle_until = max(self.settle_until, time.monotonic() + 1.0)
        if self.auto_track.isChecked():
            self.track_status.setText('Tracking paused: changing ROI, awaiting reacquisition')

    def reset_roi_to_full_sensor(self):
        self._prepare_roi_change()
        self.camera_thread.change_roi('full')

    def on_select_toggled(self, checked):
        self.canvas.selection_enabled = checked
        self.select_roi_button.setText('Drag a rectangle on image…' if checked
                                       else 'Select ROI (drag)')

    def on_roi_selected(self, x, y, w, h):
        current_x, current_y, _, _ = self.roi
        self.select_roi_button.setChecked(False)
        self._prepare_roi_change()
        self.camera_thread.change_roi((current_x + x, current_y + y, w, h))

    def on_frame(self, image, sensor_width, sensor_height):
        self.latest_source_size = (sensor_width, sensor_height)
        self.latest_image = image
        self.draw_frame()

    def draw_frame(self):
        if self.latest_image is None:
            return
        image = self.latest_image
        viewport = self.scroll.viewport().size()
        fit = min(viewport.width() / image.width(), viewport.height() / image.height())
        scale = max(0.001, fit * (self.zoom_slider.value() / 100.0))
        scaled_width = max(1, round(image.width() * scale))
        scaled_height = max(1, round(image.height() * scale))
        scaled = image.scaled(scaled_width, scaled_height,
                              Qt.AspectRatioMode.IgnoreAspectRatio,
                              Qt.TransformationMode.FastTransformation)
        self.canvas.source_size = getattr(self, "latest_source_size", (image.width(), image.height()))
        self.canvas.set_image(scaled, scaled_width, scaled_height)

    def update_zoom(self, percent):
        self.zoom_label.setText(f'Zoom: {percent}% of fit')
        self.draw_frame()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.draw_frame()

    def on_stats(self, fps, dropped):
        self.fps, self.dropped = fps, dropped
        drops = dropped if dropped >= 0 else 'n/a (not counted by this SDK)'
        self.fps_label.setText(f'Camera FPS: {fps:.1f}  |  SDK drops: {drops}')
        self.update_status()

    def on_error(self, message):
        self.exp_slider.setEnabled(False)
        self.gain_slider.setEnabled(False)
        self.format_combo.setEnabled(False)
        self.high_speed_checkbox.setEnabled(False)
        self.status_label.setText('Camera error')
        QMessageBox.critical(self, 'Camera error', message)

    def write_session_report(self):
        """Write a human-readable JSON summary on normal GUI shutdown."""
        ended = dt.datetime.now(dt.timezone.utc)
        started = self.session_start_utc
        camera = self.camera_thread
        worker = self.flash_worker
        output = pathlib.Path(self.event_directory.text()).expanduser()
        # Relative event paths follow the application's current working directory.
        output.mkdir(parents=True, exist_ok=True)
        with worker.lock:
            analysis = dict(frames_received=int(worker.received),
                            frames_processed=int(worker.processed),
                            frames_evaluated=int(worker.evaluated),
                            frames_dropped=int(worker.dropped),
                            events_submitted_for_saving=int(worker.events))
        analysis['drop_fraction_of_submitted'] = (round(analysis['frames_dropped'] /
            analysis['frames_received'], 6) if analysis['frames_received'] else None)
        report = dict(application='Lunar Flash Viewer', version=APP_VERSION,
                      session_start_utc=started.isoformat(), session_end_utc=ended.isoformat(),
                      duration_seconds=round((ended-started).total_seconds(), 3),
                      camera=getattr(camera,'session_camera_info', {'name': self.camera_name}),
                      gps=(camera.gps_report() if hasattr(camera, 'gps_report') else None),
                      camera_frames_acquired=int(camera.frame_sequence),
                      sdk_dropped_frames=(camera.sdk_drops_final if camera.sdk_drops_final is not None
                                          else int(self.dropped) if self.dropped >= 0 else None),
                      initial_camera_settings=(camera.settings_history[0]['settings']
                                               if camera.settings_history else None),
                      final_camera_settings=dict(camera.session_settings),
                      camera_settings_changes=list(camera.settings_history),
                      flash_detection=dict(analysis, threshold_sigma=float(self.flash_threshold.value()),
                                           frames_before_and_after=int(self.flash_n.value()),
                                           saved_events_by_category=dict(self.saved_event_counts)),
                      moon_detection=dict(enabled=bool(self.detect_checkbox.isChecked()),
                                          geometry_locked_at_close=bool(self.geometry_lock.isChecked()),
                                          dark_side_margin_fraction=float(self.dark_margin_frac),
                                          last_selected_moon_phase=(self.selected_moon_phase()
                                              if hasattr(self,'moon_phase_mode') else None),
                                          auto_geometry_acquisition_history=list(self.auto_geom_history),
                                          exposure_ladder_history=[{k: v for k, v in e.items() if k != 'steps'}
                                                                   for e in self.exposure_ramp_history],
                                          accepted_automatic_geometry=self.auto_geom_accepted,
                                          locked_center_tracking_audit=list(self.geometry_tracking_log)),
                      mount=dict(backend=self.mount_backend_name,
                                 connected_at_close=bool(getattr(self, 'session_mount_connected_at_close', (self.ekos is not None and self.ekos.connected))),
                                 automatic_tracking_enabled_at_close=bool(getattr(self, 'session_tracking_was_active_at_close', False))),
                      notes=['Frame counts describe frames actually received by the application.',
                             'Analysis received/processed/evaluated counts cover only frames submitted while monitoring was enabled.',
                             'SDK timestamps are not exposure-calibrated UTC.',
                             'Event saving may still be finishing when the application closes.'])
        filename = 'session_' + started.strftime('%Y%m%dT%H%M%S_%fZ') + '.json'
        destination = output / filename
        tmp = output / (filename + '.tmp')
        try:
            tmp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
            tmp.replace(destination)
        finally:
            tmp.unlink(missing_ok=True)
        print('Session report:', destination)
        return destination

    def closeEvent(self, event):
        if self.auto_geom is not None:
            self.cancel_auto_geometry('Application closing')
        self.geometry_probe.stop()
        self.session_tracking_was_active_at_close = self.auto_track.isChecked()
        self.session_mount_connected_at_close = (self.ekos is not None and self.ekos.connected)
        self.auto_track.setChecked(False)
        self.calibration_step = None
        self.detector.set_calibration_active(False)
        self.detector.set_mount_verification(False)
        if (self.ekos is not None and self.ekos.connected):
            threading.Thread(target=self._safe_mount_abort, daemon=True).start()
        if self.ekos is not None:
            self.ekos.shutdown()
        self.flash_worker.configure(enabled=False)
        self.flash_worker.requestInterruption()
        self.camera_thread.requestInterruption()
        self.detector.requestInterruption()
        self.detector.wakeup.set()
        self.geometry_probe.stop()
        if not self.camera_thread.wait(6000):
            event.ignore()
            QMessageBox.warning(self, 'Camera busy', 'Camera thread did not stop yet; try again.')
            return
        self.flash_worker.wait(2000)
        if not self.geometry_probe.wait(6000):
            event.ignore()
            QMessageBox.warning(self, 'Geometry worker busy',
                'Automatic-geometry worker did not stop yet; try again.')
            return
        if not self.detector.wait(6000):
            event.ignore()
            QMessageBox.warning(self, 'Detection busy', 'Moon detection thread did not stop; try again.')
            return
        try:
            self.write_session_report()
        except Exception as exc:
            print(f'Unable to write session summary: {exc}', file=sys.stderr)
            QMessageBox.warning(self, 'Session summary',
                                f'The session ended but the summary could not be saved:\n{exc}')
        event.accept()


def _start_error(parser, args, message):
    """An option error: a message box when started from the start window, else argparse's."""
    if args.start_dialog:
        QMessageBox.critical(None, 'KFDS', message)
        return 2
    parser.error(message)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Live ZWO ASI or QHYCCD preview with sensor ROI and RAW16')
    parser.add_argument('--camera', default=None,
                        help='Camera to use (skip the chooser): a number (all cameras, ZWO first), '
                             'zwo, zwo:N, qhy, qhy:N or qhy:<camera id>')
    parser.add_argument('--bin', type=int, choices=(1, 2), default=1, help='Sensor binning at startup (default 1)')
    parser.add_argument('--width', type=int, default=None, help='Optional initial centered ROI width; default full sensor')
    parser.add_argument('--height', type=int, default=None, help='Optional initial centered ROI height; default full sensor')
    parser.add_argument('--preview-fps', type=float, default=12.0,
                        help='On-screen preview rate (default 12). Lower it (e.g. 5) on slow '
                             'fanless PCs; the camera/analysis rate is not affected.')
    parser.add_argument('--analysis-threads', type=int, default=0,
                        help='OpenCV worker threads (0 = OpenCV default). On 2-4 core PCs, '
                             '1-2 can reduce contention with camera acquisition.')
    qhy = parser.add_argument_group('QHY cameras')
    qhy.add_argument('--qhy-read-mode', type=int, default=None,
                     help='QHY read mode number (default: the camera\'s; see SharpCap or the QHY SDK)')
    qhy.add_argument('--qhy-offset', type=int, default=None,
                     help='QHY offset/black level (default: the camera\'s default offset)')
    qhy.add_argument('--qhy-usb-traffic', type=int, default=None,
                     help='QHY USB traffic (lower = faster frames; default: the camera\'s)')
    qhy.add_argument('--qhy-gps', choices=('auto', 'on', 'off'), default='auto',
                     help='GPS time stamps of the QHY174M-GPS (default: on when the camera has GPS)')
    parser.add_argument('--start-dialog', action='store_true',
                        help='Choose the camera and these options in a start window (remembered)')
    args = parser.parse_args(argv)
    # Several CPU-bound Python threads share the GIL. With the default 5 ms
    # switch interval the camera thread can wait a whole frame period
    # (>200 fps) before it may call the SDK again; 1 ms bounds that wait.
    sys.setswitchinterval(0.001)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    import start_dialog
    start_dialog.apply_saved_sdk_paths()
    choice = None
    if args.start_dialog:
        choice = start_dialog.run(args)
        if choice is None:
            return 0
    if args.analysis_threads > 0:
        cv2.setNumThreads(int(args.analysis_threads))
    if not (0.5 <= args.preview_fps <= 60):
        return _start_error(parser, args, '--preview-fps must be between 0.5 and 60')
    if (args.width is None) != (args.height is None):
        return _start_error(parser, args, 'Specify both --width and --height, or neither for full sensor')
    if args.width is not None and (args.width < 8 or args.height < 2):
        return _start_error(parser, args, 'ROI must be at least 8 × 2 pixels')
    try:
        if choice is not None:
            cameras, problems = [choice], []
        else:
            cameras, problems = find_cameras(sdks_for_spec(args.camera))
        if not cameras:
            raise RuntimeError('No ZWO or QHY camera found. Check the SDK, the USB cable and the camera '
                               'drivers, and close other programs that use the camera.'
                               + ('\n\n' + '\n'.join(problems) if problems else ''))
        if choice is None:
            choice = select_camera(args.camera, cameras)
        if choice is None:
            if len(cameras) > 1:
                choices = [f'{i}: {c.label}' for i, c in enumerate(cameras)]
                picked, accepted = QInputDialog.getItem(None, 'Choose camera',
                                  'Several cameras detected. Select the camera to use:',
                                  choices, 0, False)
                if not accepted:
                    return 0
                choice = cameras[choices.index(picked)]
            else:
                choice = cameras[0]
        print('Cameras:', ', '.join(f'{i}: {c.label}' for i, c in enumerate(cameras)))
        print('Using:', choice.label)
        factory = camera_factory(choice, qhy_read_mode=args.qhy_read_mode, qhy_offset=args.qhy_offset,
                                 qhy_usb_traffic=args.qhy_usb_traffic,
                                 qhy_gps={'auto': None, 'on': True, 'off': False}[args.qhy_gps])
    except Exception as exc:
        QMessageBox.critical(None, 'Camera initialization error', str(exc))
        return 1
    window = MainWindow(choice.ident, args.width, args.height, initial_bin=args.bin, camera_factory=factory)
    window.camera_thread.preview_interval = 1.0 / float(args.preview_fps)
    window.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
