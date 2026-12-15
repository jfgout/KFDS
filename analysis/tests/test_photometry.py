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


def gif_info(path):
    with Image.open(path) as g:
        durations = []
        for i in range(g.n_frames):
            g.seek(i)
            durations.append(g.info.get('duration'))
        return g.size, g.n_frames, durations


class GifOptions(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_both_gifs_sizes_frames_and_timing(self):
        folder = make_event(self.root / 'events')
        code, out = run(folder, '--gif', 'both', '--gif-interval', '150', '--gif-hold', '900',
                        '--gif-cutout-size', '240', '--gif-full-width', '100')
        self.assertEqual(code, 0, out)
        cut = folder / 'photometry' / 'cutout.gif'
        full = folder / 'photometry' / 'full.gif'
        (cw, ch), n, durations = gif_info(cut)
        self.assertEqual(n, 21)
        self.assertEqual(cw, 240)
        self.assertGreater(ch, 240)                       # label band above the image
        self.assertEqual(durations[10], 900)              # trigger held
        self.assertEqual(durations[11], 900)              # next frame held
        self.assertEqual(durations[0], 150)
        (fw, fh), n_full, _ = gif_info(full)
        self.assertEqual((fw, fh, n_full), (100, 100, 21))

    def test_frame_range_labels_and_loop(self):
        folder = make_event(self.root / 'events')
        code, out = run(folder, '--gif', 'cutout', '--gif-before', '2', '--gif-after', '1',
                        '--gif-no-labels', '--gif-cutout-size', '120', '--gif-loop', '3')
        self.assertEqual(code, 0, out)
        size, n, _ = gif_info(folder / 'photometry' / 'cutout.gif')
        self.assertEqual(n, 4)                            # 2 before + trigger + 1 after
        self.assertEqual(size, (120, 120))                # no label band
        self.assertFalse((folder / 'photometry' / 'full.gif').exists())

    def test_full_gif_native_size_and_no_upscale(self):
        folder = make_event(self.root / 'events')
        code, out = run(folder, '--gif', 'full', '--gif-full-width', '0')
        self.assertEqual(code, 0, out)
        self.assertEqual(gif_info(folder / 'photometry' / 'full.gif')[0], (121, 121))
        folder2 = make_event(self.root / 'events2')
        code, out = run(folder2, '--gif', 'full', '--gif-full-width', '500')
        self.assertEqual(code, 0, out)
        self.assertEqual(gif_info(folder2 / 'photometry' / 'full.gif')[0], (121, 121))

    def test_difference_mode_sixteen_bit_and_edge_padding(self):
        folder = make_event(self.root / 'events', sixteen_bit=True, xy=(13.2, 60.0))
        code, out = run(folder, '--crop-radius', '12', '--annulus-inner', '6',
                        '--annulus-outer', '11', '--display-radius', '8', '--template-radius', '4',
                        '--gif', 'cutout', '--gif-cutout-mode', 'difference',
                        '--gif-cutout-radius', '20')
        self.assertEqual(code, 0, out)
        self.assertEqual(gif_info(folder / 'photometry' / 'cutout.gif')[1], 21)

    def test_no_gifs_for_events_skipped_by_only_consecutive(self):
        make_event(self.root / 'events', name='PULSE', amps=(120.0, 0.0))
        code, out = run(self.root / 'events', '--recursive', '--only-consecutive',
                        '--gif', 'both', '--output', self.root / 'r')
        self.assertEqual(code, 0, out)
        self.assertFalse((self.root / 'r' / 'PULSE').exists())

    def test_invalid_gif_options_are_rejected(self):
        folder = make_event(self.root / 'events')
        for bad in (['--gif-interval', '5'], ['--gif-cutout-size', '4'],
                    ['--gif-full-levels', '1'], ['--gif-cutout-range', '10', '5']):
            code, out = run(folder, '--gif', 'both', *bad)
            self.assertEqual(code, 2, (bad, out))


if __name__ == '__main__':
    unittest.main()
