# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Tests for lunar_flash_photometry.py (the script itself is not modified).

They build synthetic KFDS event folders (event.json + PNG frames) in a
temporary directory and run the real command line.

    cd analysis
    python -m unittest discover -s tests -v      # or: python -m pytest tests
"""
import csv
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / 'lunar_flash_photometry.py'


def make_event(root, name='EVENT_A', category='strong_candidate', n_before=10, n_after=10,
               amps=(120.0, 50.0), xy=(60.3, 58.7), sixteen_bit=False, drop_next=False,
               seed=0, trigger_seq=5000):
    """A dark-sky event: flat background, Gaussian noise, a point flash of
    amplitude amps[0] in the trigger frame and amps[1] in the next frame."""
    rng = np.random.default_rng(seed)
    folder = pathlib.Path(root) / category / name
    folder.mkdir(parents=True)
    h = w = 121
    yy, xx = np.mgrid[0:h, 0:w]
    psf = np.exp(-((xx - xy[0]) ** 2 + (yy - xy[1]) ** 2) / (2 * 1.6 ** 2))
    frames = []
    seqs = list(range(trigger_seq - n_before, trigger_seq + n_after + 1))
    for i, seq in enumerate(seqs):
        img = 20.0 + rng.normal(0, 1.5, (h, w))
        if seq == trigger_seq:
            img += amps[0] * psf
        if seq == trigger_seq + 1:
            img += amps[1] * psf
        if sixteen_bit:
            arr = np.clip(np.rint(img * 16), 0, 65535).astype(np.uint16)
        else:
            arr = np.clip(np.rint(img), 0, 255).astype(np.uint8)
        fname = f'{i:03d}_frame_{seq:09d}.png'
        if not (drop_next and seq == trigger_seq + 1):
            Image.fromarray(arr).save(folder / fname)
        frames.append(dict(file=fname, seq=seq,
                           utc=f'2026-11-19T04:20:{40 + i * 0.025:06.3f}+00:00'))
    meta = dict(category=category, trigger_sequence=trigger_seq,
                trigger_xy_native=list(xy), peak_snr=12.3,
                camera_at_trigger=dict(exposure_us=25000), frames=frames)
    (folder / 'event.json').write_text(json.dumps(meta, indent=2))
    return folder


def run(*args):
    proc = subprocess.run([sys.executable, str(SCRIPT), *map(str, args)],
                          capture_output=True, text=True, timeout=300)
    return proc.returncode, proc.stdout + proc.stderr


class PhotometryCLI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_two_frame_flash_is_a_possible_residual_with_outputs(self):
        folder = make_event(self.root / 'events')
        code, out = run(folder)
        self.assertEqual(code, 0, out)
        self.assertIn('POSSIBLE residual', out)
        phot = folder / 'photometry'
        for f in ('photometry.csv', 'lightcurve.png', 'template_lightcurve.png',
                  'difference_crops.png'):
            self.assertTrue((phot / f).is_file(), f)
        with (phot / 'photometry.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 21)
        trig = next(r for r in rows if r['sequence'] == '5000')
        self.assertAlmostEqual(float(trig['template_amplitude_trigger_1']), 1.0, places=6)

    def test_single_frame_pulse_has_no_next_frame_residual(self):
        folder = make_event(self.root / 'events', amps=(120.0, 0.0))
        code, out = run(folder)
        self.assertEqual(code, 0, out)
        self.assertIn('No jointly significant next-frame residual', out)

    def test_only_consecutive_writes_nothing_for_rejected_events(self):
        make_event(self.root / 'events', name='FLASH2', amps=(120.0, 50.0), seed=1)
        make_event(self.root / 'events', name='PULSE1', amps=(120.0, 0.0), seed=2)
        out_root = self.root / 'results'
        code, out = run(self.root / 'events', '--recursive', '--only-consecutive',
                        '--output', out_root)
        self.assertEqual(code, 0, out)
        self.assertTrue((out_root / 'FLASH2' / 'photometry.csv').is_file())
        self.assertFalse((out_root / 'PULSE1').exists())
        with (out_root / 'lunar_flash_summary.csv').open() as f:
            summary = list(csv.DictReader(f))
        self.assertEqual(len(summary), 1)

    def test_missing_next_frame_disables_the_test(self):
        folder = make_event(self.root / 'events', drop_next=True)
        code, out = run(folder)
        self.assertEqual(code, 0, out)
        self.assertIn('Next-frame test unavailable', out)

    def test_sixteen_bit_frames(self):
        folder = make_event(self.root / 'events', sixteen_bit=True)
        code, out = run(folder)
        self.assertEqual(code, 0, out)
        self.assertIn('POSSIBLE residual', out)

    def test_recursive_discovery_of_category_folders(self):
        make_event(self.root / 'events', name='A', category='strong_candidate', seed=3)
        make_event(self.root / 'events', name='B', category='likely_satellite', seed=4)
        code, out = run(self.root / 'events', '--recursive', '--output', self.root / 'r')
        self.assertEqual(code, 0, out)
        self.assertIn('Found 2 event(s)', out)


if __name__ == '__main__':
    unittest.main()
