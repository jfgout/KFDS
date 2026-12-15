# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""QHY cameras: qhy_camera.py through ctypes against a stand-in SDK library
(tools/fake_qhyccd.c, compiled here), then the real CameraThread acquisition
loop on it, and the camera choice of the command line (ZWO and QHY together).

Needs a C compiler (cc/gcc); skipped otherwise. No camera is needed.
"""
from __future__ import annotations

import ctypes
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
DETECTOR = HERE.parent
sys.path.insert(0, str(DETECTOR))
sys.path.insert(0, str(DETECTOR / 'tools'))

try:
    import zwoasi  # noqa: F401
except ImportError:                     # only its constants are needed (fake, as the other tests)
    import fake_camera_harness
    sys.modules['zwoasi'] = fake_camera_harness.fake_asi_module()

CC = shutil.which('cc') or shutil.which('gcc') or shutil.which('clang')
LIB = None


def setUpModule():
    global LIB
    if CC is None or sys.platform == 'win32':
        raise unittest.SkipTest('needs a C compiler (Linux/macOS)')
    out = pathlib.Path(tempfile.mkdtemp(prefix='kfds_qhy_')) / ('libqhyccd_fake' + (
        '.dylib' if sys.platform == 'darwin' else '.so'))
    subprocess.run([CC, '-shared', '-fPIC', '-O2', '-o', str(out), str(DETECTOR / 'tools' / 'fake_qhyccd.c')],
                   check=True)
    os.environ['QHYCCD_LIB'] = str(out)
    LIB = ctypes.CDLL(str(out))
    LIB.fake_qhy_log.restype = ctypes.c_char_p
    LIB.fake_qhy_frame_no.restype = ctypes.c_uint32
    LIB.fake_qhy_set.argtypes = [ctypes.c_char_p, ctypes.c_int]


def fresh():
    """A clean fake camera, with the SDK already loaded by qhy_camera."""
    import qhy_camera
    qhy_camera.load_qhy_sdk()
    LIB.fake_qhy_reset()
    LIB.InitQHYCCDResource()
    LIB.ScanQHYCCD()
    return qhy_camera


def calls():
    return LIB.fake_qhy_log().decode().splitlines()


def pixel12(bx, by, n):
    return (bx * 3 + by * 5 + n * 7) % 4096


class QhyCameraTests(unittest.TestCase):
    def setUp(self):
        self.Q = fresh()
        self.cam = None

    def tearDown(self):
        if self.cam is not None:
            self.cam.close()

    def open(self, **kw):
        self.cam = self.Q.QhyCamera('QHY174M-fake0001', **kw)
        return self.cam

    def test_discovery_and_properties(self):
        self.assertEqual(self.Q.list_qhy_cameras(), [('QHY174M-fake0001', 'QHY174M')])
        cam = self.open()
        info = cam.get_camera_property()
        self.assertEqual((info['Name'], info['MaxWidth'], info['MaxHeight']), ('QHY174M', 1920, 1200))
        self.assertEqual(info['BitDepth'], 12)                    # OutputDataActualBits, not the 16-bit container
        self.assertEqual(info['SupportedVideoFormat'], [self.Q.ASI_IMG_RAW8, self.Q.ASI_IMG_RAW16])
        self.assertEqual(info['SupportedBins'], [1, 2])
        self.assertFalse(info['IsColorCam'])
        self.assertEqual(info['Offset'], 30)                      # the camera's default offset, not 0
        c = cam.get_controls()
        self.assertEqual((c['Gain']['MinValue'], c['Gain']['MaxValue'], c['Gain']['DefaultValue']), (0, 511, 120))
        self.assertIn('TargetTemp', c)
        self.assertIn('CoolerPowerPerc', c)
        self.assertNotIn('HighSpeedMode', c)
        log = calls()
        self.assertLess(log.index('SetQHYCCDStreamMode 1'), log.index('InitQHYCCD stream=1'))

    def test_open_options_and_read_mode_before_init(self):
        self.open(read_mode=1, offset=50, usb_traffic=10)
        log = calls()
        self.assertLess(log.index('SetQHYCCDReadMode 1'), log.index('SetQHYCCDStreamMode 1'))
        self.assertIn('SetQHYCCDParam 7 50', log)
        self.assertIn('SetQHYCCDParam 12 10', log)
        self.cam.close()
        self.cam = None
        fresh()
        with self.assertRaises(self.Q.QhyError):
            self.open(read_mode=7)                                 # the fake has 2 read modes

    def test_frames_follow_roi_binning_and_format(self):
        cam = self.open()
        cam.set_control_value(self.Q.ASI_EXPOSURE, 3000)
        for bins, (x, y, w, h), fmt in ((1, (64, 32, 640, 480), self.Q.ASI_IMG_RAW8),
                                        (2, (8, 4, 320, 240), self.Q.ASI_IMG_RAW16)):
            cam.set_roi(x, y, w, h, bins, fmt)
            self.assertEqual((cam.get_roi(), cam.get_bin()), ((x, y, w, h), bins))
            cam.start_video_capture()
            nbytes = w * h * (2 if fmt == self.Q.ASI_IMG_RAW16 else 1)
            buf = bytearray(nbytes)
            self.assertIs(cam.get_video_data(timeout=1000, buffer_=buf), buf)
            n = LIB.fake_qhy_frame_no()                            # the frame just delivered
            rows, cols = np.mgrid[0:h, 0:w]
            expect = pixel12(cols + x, rows + y, n)                # sensor coordinates: ROI offset kept
            if fmt == self.Q.ASI_IMG_RAW16:
                px = np.frombuffer(buf, np.uint16).reshape(h, w)
                self.assertFalse(np.any(px & 0xF))                 # 12-bit, MSB-aligned like real QHYs
                self.assertTrue(np.array_equal(px >> 4, expect))
            else:
                self.assertTrue(np.array_equal(np.frombuffer(buf, np.uint8).reshape(h, w), expect >> 4))
            fresh_copy = cam.get_video_data(timeout=1000)
            self.assertEqual(len(fresh_copy), nbytes)
            cam.stop_video_capture()
        log = calls()
        self.assertTrue(all('live=0' in l for l in log if l.startswith(('SetQHYCCDBitsMode', 'SetQHYCCDBinMode',
                                                                         'SetQHYCCDResolution'))))
        i = log.index('SetQHYCCDBinMode 2 2 live=0')
        self.assertTrue(log[i + 1].startswith('SetQHYCCDResolution 8 4 320 240'))   # binned units, after the bin

    def test_frame_rate_follows_exposure(self):
        cam = self.open()
        cam.set_roi(0, 0, 320, 240, 1, self.Q.ASI_IMG_RAW8)
        cam.set_control_value(self.Q.ASI_EXPOSURE, 20000)          # 20 ms -> ~50 fps
        cam.start_video_capture()
        buf = bytearray(320 * 240)
        t0, n = time.monotonic(), 0
        while time.monotonic() - t0 < 0.5:
            cam.get_video_data(timeout=1000, buffer_=buf)
            n += 1
        self.assertTrue(20 <= n <= 27, n)

    def test_left_over_frames_are_discarded_and_errors(self):
        cam = self.open()
        cam.set_roi(0, 0, 640, 480, 1, self.Q.ASI_IMG_RAW8)
        cam.set_control_value(self.Q.ASI_EXPOSURE, 2000)
        cam.start_video_capture()
        cam.get_video_data(timeout=500)
        cam.stop_video_capture()
        cam.set_roi(0, 0, 320, 240, 1, self.Q.ASI_IMG_RAW8)
        LIB.fake_qhy_set(b'stale_frames', 3)                       # three 640x480 frames still queued
        cam.start_video_capture()
        self.assertEqual(len(cam.get_video_data(timeout=1000)), 320 * 240)
        with self.assertRaises(self.Q.QhyError):                   # reconfiguring while live is refused
            cam.set_roi(0, 0, 160, 120, 1, self.Q.ASI_IMG_RAW8)
        cam.set_control_value(self.Q.ASI_EXPOSURE, 3_000_000)
        with self.assertRaisesRegex(self.Q.QhyError, 'timeout'):
            cam.get_video_data(timeout=200)
        with self.assertRaises(TypeError):
            cam.get_video_data(timeout=10, buffer_=bytes(10))
        with self.assertRaises(self.Q.QhyError):
            cam.set_control_value(self.Q.ASI_HIGH_SPEED_MODE, 1)
        cam.stop_video_capture()
        with self.assertRaises(self.Q.QhyError):
            cam.set_roi(0, 0, 1920, 1200, 2, self.Q.ASI_IMG_RAW8)  # larger than the bin2 sensor

    def test_cooler(self):
        cam = self.open()
        cam.set_control_value(self.Q.ASI_TARGET_TEMP, -10)
        self.assertNotIn('SetQHYCCDParam 18 -10', calls())          # not yet: the cooler is off
        cam.set_control_value(self.Q.ASI_COOLER_ON, 1)
        self.assertIn('SetQHYCCDParam 18 -10', calls())
        t1 = cam.get_control_value(self.Q.ASI_TEMPERATURE)[0]
        t2 = cam.get_control_value(self.Q.ASI_TEMPERATURE)[0]
        self.assertLess(t2, t1)                                     # tenths of °C, cooling down
        self.assertEqual(calls().count('SetQHYCCDParam 18 -10'), 3)  # target re-sent with each reading
        self.assertEqual(cam.get_control_value(self.Q.ASI_COOLER_POWER_PERC)[0], 50)   # PWM 128/255
        self.assertEqual(cam.get_control_value(self.Q.ASI_COOLER_ON)[0], 1)
        cam.set_control_value(self.Q.ASI_COOLER_ON, 0)
        self.assertIn('SetQHYCCDParam 16 0', calls())

    def test_colour_camera_gives_the_raw_mosaic(self):
        LIB.fake_qhy_set(b'color', 4)
        cam = self.open()
        self.assertEqual(cam.get_camera_property()['BayerPattern'], 'RGGB')
        self.assertIn('SetQHYCCDDebayerOnOff 0', calls())

    def test_second_open_is_refused_with_a_clear_message(self):
        self.open()
        with self.assertRaisesRegex(self.Q.QhyError, 'already open'):
            self.Q.QhyCamera('QHY174M-fake0001')


def gps_header(seq=7, start=(951_000_000, 1_234_567), end=(951_000_000, 3_234_567), state=3,
               pps=10_000_123, lat=332702400, lon=1088492180):
    """A QHY174M-GPS header, byte by byte (INDI's layout)."""
    be = lambda v, n: v.to_bytes(n, 'big')
    return (be(seq, 4) + bytes([0]) + be(1920, 2) + be(1200, 2) + be(lat, 4) + be(lon, 4)
            + bytes([1]) + be(start[0], 4) + be(start[1], 3)
            + bytes([2]) + be(end[0], 4) + be(end[1], 3)
            + bytes([state << 4]) + be(end[0], 4) + be(end[1] + 3000, 3)
            + be(pps, 3))


class GpsTests(unittest.TestCase):
    """QHY174M-GPS: header decoding, the camera's GPS mode, and event files."""

    def setUp(self):
        self.Q = fresh()
        self.cam = None

    def tearDown(self):
        if self.cam is not None:
            self.cam.close()

    def test_header_decoding(self):
        import datetime as dt
        g = self.Q.decode_gps_header(gps_header())
        self.assertEqual(len(gps_header()), 44)
        self.assertEqual((g['sequence'], g['width'], g['height']), (7, 1920, 1200))
        self.assertAlmostEqual(g['latitude'], 33.4504, places=6)
        self.assertAlmostEqual(g['longitude'], -88.8203, places=6)
        self.assertTrue(g['locked'])
        self.assertEqual(g['state'], 'locked')
        # seconds count from JD 2450000.5 = 1995-10-10T00:00Z
        epoch = dt.datetime(1995, 10, 10, tzinfo=dt.timezone.utc).timestamp()
        self.assertAlmostEqual(g['start_unix'], epoch + 951_000_000 + 1_234_567 / 10_000_123, places=6)
        # 2,000,000 counts of a clock that ran 10,000,123 times in the last GPS second
        self.assertAlmostEqual(g['exposure_us'], 2_000_000 / 10_000_123 * 1e6, places=0)
        self.assertEqual(g['start_utc'], dt.datetime.fromtimestamp(g['start_unix'], dt.timezone.utc)
                         .isoformat(timespec='microseconds'))
        self.assertTrue(g['start_utc'].startswith('2025-11-'), g['start_utc'])   # 951 Ms after 1995-10-10
        self.assertEqual(self.Q.decode_gps_header(gps_header(state=1))['state'], 'searching')
        self.assertFalse(self.Q.decode_gps_header(gps_header(state=2))['locked'])
        # an implausible PPS count falls back to the nominal 10 MHz
        self.assertAlmostEqual(self.Q.decode_gps_header(gps_header(pps=5))['exposure_us'], 200_000.0, places=3)
        with self.assertRaises(ValueError):
            self.Q.decode_gps_header(b'short')

    def test_camera_with_gps(self):
        LIB.fake_qhy_set(b'gps', 1)
        self.cam = cam = self.Q.QhyCamera('QHY174M-fake0001')
        info = cam.get_camera_property()
        self.assertTrue(info['HasGPS'] and info['GPSHeader'])
        self.assertIn('SetQHYCCDParam 36 1', calls())
        cam.set_control_value(self.Q.ASI_EXPOSURE, 20000)
        x, y, w, h = 16, 10, 320, 240
        cam.set_roi(x, y, w, h, 1, self.Q.ASI_IMG_RAW8)
        cam.start_video_capture()
        data = cam.get_video_data(timeout=1000)
        n = LIB.fake_qhy_frame_no()
        gps = cam.last_frame_metadata['gps']
        self.assertTrue(gps['locked'])
        self.assertEqual(gps['sequence'], n)
        self.assertLess(abs(gps['end_unix'] - time.time()), 2.0)          # the stand-in's GPS = PC clock
        self.assertAlmostEqual(gps['exposure_us'], 20000, delta=1)        # PPS-corrected: exact
        self.assertAlmostEqual(gps['latitude'], 33.4504, places=6)
        # the header bytes are gone: row 0 now holds row 1's pixels there
        px = np.frombuffer(bytes(data), np.uint8).reshape(h, w)
        cols = np.arange(44)
        self.assertTrue(np.array_equal(px[0, :44], pixel12(cols + x, y + 1, n) >> 4))
        self.assertTrue(np.array_equal(px[0, 44:], pixel12(np.arange(44, w) + x, y, n) >> 4))  # rest untouched
        # 16-bit: 44 bytes = 22 pixels
        cam.stop_video_capture()
        cam.set_roi(x, y, w, h, 1, self.Q.ASI_IMG_RAW16)
        cam.start_video_capture()
        buf = bytearray(w * h * 2)
        cam.get_video_data(timeout=1000, buffer_=buf)
        n = LIB.fake_qhy_frame_no()
        px = np.frombuffer(bytes(buf), np.uint16).reshape(h, w) >> 4
        self.assertTrue(np.array_equal(px[0, :22], pixel12(np.arange(22) + x, y + 1, n)))
        self.assertEqual(cam.last_frame_metadata['gps']['sequence'], n)
        # a tiny ROI: the header spans 6 rows of 8 bytes; rows 6-11 replace rows 0-5
        cam.stop_video_capture()
        cam.set_roi(0, 0, 8, 20, 1, self.Q.ASI_IMG_RAW8)
        cam.start_video_capture()
        px = np.frombuffer(bytes(cam.get_video_data(timeout=1000)), np.uint8).reshape(20, 8)
        n = LIB.fake_qhy_frame_no()
        flat = px.reshape(-1)[:44]
        expect = (pixel12(np.arange(8)[None, :], np.arange(6, 12)[:, None], n) >> 4).reshape(-1)[:44]
        self.assertTrue(np.array_equal(flat, expect))

    def test_gps_off_and_cameras_without_gps(self):
        LIB.fake_qhy_set(b'gps', 1)
        self.cam = cam = self.Q.QhyCamera('QHY174M-fake0001', gps=False)
        self.assertFalse(cam.get_camera_property()['GPSHeader'])
        self.assertNotIn('SetQHYCCDParam 36 1', calls())
        cam.set_roi(0, 0, 320, 240, 1, self.Q.ASI_IMG_RAW8)
        cam.start_video_capture()
        cam.get_video_data(timeout=1000)
        self.assertIsNone(cam.last_frame_metadata)
        cam.close()
        self.cam = None
        fresh()                                                     # no GPS on this camera
        with self.assertRaisesRegex(self.Q.QhyError, 'no GPS'):
            self.Q.QhyCamera('QHY174M-fake0001', gps=True)
        self.cam = self.Q.QhyCamera('QHY174M-fake0001')
        self.assertFalse(self.cam.get_camera_property()['HasGPS'])

    def test_not_locked_is_recorded_as_such(self):
        LIB.fake_qhy_set(b'gps', 1)
        LIB.fake_qhy_set(b'gps_state', 1)
        self.cam = cam = self.Q.QhyCamera('QHY174M-fake0001')
        cam.set_roi(0, 0, 320, 240, 1, self.Q.ASI_IMG_RAW8)
        cam.start_video_capture()
        cam.get_video_data(timeout=1000)
        self.assertEqual(cam.last_frame_metadata['gps']['state'], 'searching')
        self.assertFalse(cam.last_frame_metadata['gps']['locked'])

    def test_event_files_carry_the_gps_times(self):
        import flash_detection as fd
        g = self.Q.decode_gps_header(gps_header())
        frames = []
        for i in range(5):
            gi = dict(g, sequence=100 + i)
            frames.append(fd.make_packet(bytes(64 * 48), 64, 48, False, 12, 1_765_000_000.0 + i * 0.02,
                                         100 + i, {'camera_name': 'QHY174M'}, {'gps': gi}))
        old = fd.make_packet(bytes(64 * 48), 64, 48, False, 12, 1_765_000_000.0, 99, None)   # 8-item packet
        self.assertIsNone(old[8])
        out = pathlib.Path(tempfile.mkdtemp())
        details = dict(trigger_sequence=102, trigger_xy_native=(10.0, 10.0))
        folder = fd._write_event(out, frames, 'strong_candidate', details, (0, 0, 64, 48), 12)
        folder = pathlib.Path(folder) if folder else next(out.rglob('event.json')).parent
        meta = json.loads((folder / 'event.json').read_text())
        self.assertEqual(meta['trigger_gps']['start_utc'], g['start_utc'])
        self.assertTrue(meta['trigger_gps']['locked'])
        self.assertIn('frames[].gps', meta['timestamp_note'])
        self.assertEqual([f['gps']['sequence'] for f in meta['frames']], [100, 101, 102, 103, 104])
        self.assertFalse(any(k.endswith('_unix') for f in meta['frames'] for k in f['gps']))
        self.assertIn('raw', meta['frames'][0]['gps'])                 # the header itself, for re-decoding
        # events without GPS keep the old form
        folder2 = fd._write_event(out, [fd.make_packet(bytes(64 * 48), 64, 48, False, 12, 1.0 + i, i, None)
                                        for i in range(5)], 'likely_pixel',
                                  dict(trigger_sequence=2, trigger_xy_native=(5.0, 5.0)), (0, 0, 64, 48), 12)
        metas = [json.loads(p.read_text()) for p in out.rglob('event.json')]
        plain = next(m for m in metas if m['category'] == 'likely_pixel')
        self.assertNotIn('trigger_gps', plain)
        self.assertNotIn('gps', plain['frames'][0])


class CameraThreadOnQhyTests(unittest.TestCase):
    """The viewer's real acquisition loop, unchanged, on a QHY camera, with real Qt
    (tools/qhy_thread_check.py, in its own process)."""

    def run_check(self, *args, env=None):
        r = subprocess.run([sys.executable, str(DETECTOR / 'tools' / 'qhy_thread_check.py'), *args],
                           capture_output=True, text=True, timeout=120,
                           env=dict(os.environ, QT_QPA_PLATFORM='offscreen', **(env or {})))
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])
        return json.loads(r.stdout.strip().splitlines()[-1])

    def test_raw8_then_raw16_then_bin2_and_roi(self):
        out = self.run_check('--seconds', '2.4')
        self.assertEqual(out['errors'], [])
        ready = out['ready']
        self.assertEqual((ready['name'], ready['raw16_supported'], ready['supported_bins'], ready['bit_depth']),
                         ('QHY174M', True, [1, 2], 12))
        self.assertTrue(ready['cooled_camera'])
        self.assertFalse(ready['high_speed_supported'])
        self.assertIn([False, False, 'High-speed mode not supported'], out['high_speed'])
        last = out['configs'][-1]
        self.assertEqual((last['format'], last['bin_factor'], last['roi']), ('RAW16', 2, [100, 50, 304, 200]))
        self.assertTrue({(1920, 1200, False), (1920, 1200, True), (960, 600, True), (304, 200, True)}
                        <= {tuple(s) for s in out['sizes']}, out['sizes'])
        self.assertTrue(out['whole'])                               # every packet is a whole frame
        p = out['last']
        self.assertEqual((p['width'], p['height'], p['raw16'], p['roi']), (304, 200, True, [100, 50, 304, 200]))
        self.assertEqual((p['exposure_us'], p['gain'], p['camera_name'], p['pixel_format'], p['binning']),
                         (4000, 250, 'QHY174M', 'RAW16', 2))
        self.assertTrue(p['cooler_on'])
        self.assertEqual(p['target_temperature_c'], -5)
        self.assertGreater(out['previews'], 5)
        self.assertTrue(any(t[0] is not None for t in out['temps']))
        self.assertIsNone(out['sdk_drops_final'])                  # unknown, not 0
        self.assertEqual(out['session_camera_info']['camera_sdk'], 'QHY')

    def test_camera_options_reach_the_sdk(self):
        out = self.run_check('--seconds', '1.6', '--steps', '', '--offset', '44', '--usb-traffic', '5')
        self.assertEqual(out['errors'], [])
        self.assertGreater(out['packets'], 0)
        self.assertEqual(out['ready']['name'], 'QHY174M')
        # once a second: frame rate, and -1 = "the SDK doesn't count dropped frames"
        self.assertTrue(out['stats'] and all(d == -1 and fps > 0 for fps, d in out['stats']), out['stats'])

    def test_gps_times_reach_the_packets_and_the_summary(self):
        out = self.run_check('--seconds', '2.6', '--steps', '', env={'FAKE_QHY_GPS': '3'})
        self.assertEqual(out['errors'], [])
        self.assertTrue(out['session_camera_info']['gps_timestamps'])
        g = out['gps']
        self.assertEqual((g['state'], g['frames'], g['frames_locked'], g['header_errors']),
                         ('locked', out['packets'], out['packets'], 0))
        self.assertAlmostEqual(g['latitude'], 33.4504, places=6)
        # the stand-in delivers frames 0.5 ms after the exposure ends (plus polling and Python)
        self.assertTrue(0.3 <= g['arrival_delay_ms_median'] < 30, g)
        self.assertTrue(out['gps_status'] and out['gps_status'][-1]['state'] == 'locked')
        last = out['last_gps']
        self.assertTrue(last['locked'])
        import datetime as dt
        start = dt.datetime.fromisoformat(last['start_utc']).timestamp()
        self.assertLess(abs(start - time.time()), 10.0)
        self.assertAlmostEqual(last['exposure_us'], 10000, delta=1)

    def test_a_camera_that_cannot_open_reports_the_error(self):
        out = self.run_check('--seconds', '0.4', '--steps', '', '--hold-camera')
        self.assertEqual(len(out['errors']), 1)
        self.assertIn('already open', out['errors'][0])
        self.assertEqual(out['packets'], 0)


class CameraChoiceTests(unittest.TestCase):
    """Which camera --camera picks, with ZWO and QHY cameras connected together."""

    @classmethod
    def setUpClass(cls):
        import fake_camera_harness
        zwo = fake_camera_harness.fake_asi_module()
        zwo.init = lambda path=None: None
        zwo.list_cameras = lambda: ['ZWO ASI174MM', 'ZWO ASI462MC']
        cls.zwo = zwo

    def setUp(self):
        fresh()
        import camera_discovery
        self.cd = camera_discovery
        self.orig = (camera_discovery.asi, camera_discovery.load_asi_sdk)
        camera_discovery.asi = self.zwo
        camera_discovery.load_asi_sdk = lambda: '/fake/libASICamera2.so'

    def tearDown(self):
        self.cd.asi, self.cd.load_asi_sdk = self.orig

    def test_both_brands_listed_zwo_first(self):
        cams, problems = self.cd.find_cameras()
        self.assertEqual(problems, [])
        self.assertEqual([(c.sdk, c.ident) for c in cams], [('zwo', 0), ('zwo', 1), ('qhy', 'QHY174M-fake0001')])
        self.assertEqual(cams[2].label, 'QHY QHY174M (QHY174M-fake0001)')
        self.assertEqual(cams[0].label, 'ZWO ASI174MM')

    def test_camera_specs(self):
        cams, _ = self.cd.find_cameras()
        pick = lambda spec: self.cd.select_camera(spec, cams)
        self.assertEqual(pick('0').ident, 0)                         # a number: as before, ZWO first
        self.assertEqual(pick('2').sdk, 'qhy')
        self.assertEqual(pick('qhy').ident, 'QHY174M-fake0001')
        self.assertEqual(pick('QHY:0').ident, 'QHY174M-fake0001')
        self.assertEqual(pick('qhy:QHY174M-fake0001').sdk, 'qhy')
        self.assertEqual(pick('zwo:1').ident, 1)
        self.assertIsNone(pick(None))
        for bad in ('3', 'qhy:1', 'zwo:5', 'sbig', 'qhy:QHY600M-xyz'):
            with self.assertRaises(ValueError, msg=bad):
                pick(bad)
        self.assertEqual(self.cd.sdks_for_spec('qhy:0'), ('qhy',))
        self.assertEqual(self.cd.sdks_for_spec('zwo'), ('zwo',))
        self.assertEqual(self.cd.sdks_for_spec('1'), ('zwo', 'qhy'))

    def test_a_missing_sdk_is_a_problem_only_if_nothing_is_found(self):
        self.cd.load_asi_sdk = lambda: (_ for _ in ()).throw(RuntimeError('Unable to load ZWO SDK'))
        cams, problems = self.cd.find_cameras()
        self.assertEqual([c.sdk for c in cams], ['qhy'])
        self.assertEqual(len(problems), 1)
        self.assertIn('ZWO', problems[0])

    def test_factories(self):
        cams, _ = self.cd.find_cameras()
        qhy = self.cd.camera_factory(cams[2], qhy_offset=40)
        cam = qhy(cams[2].ident)
        try:
            self.assertEqual(cam.get_camera_property()['Offset'], 40)
        finally:
            cam.close()
        self.assertEqual(self.cd.camera_factory(cams[0])(0).get_camera_property()['Name'], 'FakeASI')


if __name__ == '__main__':
    unittest.main()
