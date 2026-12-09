#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Batch photometry of Lunar Flash Viewer event folders.

Requires: numpy, Pillow, matplotlib.  Designed for event.json + numbered PNGs.
Output: terminal summary, per-event photometry.csv, 3 PNG charts, and a batch CSV.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load_crop(path: Path, x: float, y: float, radius: int) -> np.ndarray:
    with Image.open(path) as img:
        w, h = img.size
        cx, cy = int(round(x)), int(round(y))
        left, top = cx-radius, cy-radius
        if left < 0 or top < 0 or cx+radius >= w or cy+radius >= h:
            raise ValueError(f'Photometry position ({x:.1f}, {y:.1f}) too near image edge: {w}x{h}')
        arr = np.asarray(img.crop((left, top, cx+radius+1, cy+radius+1)))
        if arr.ndim == 3:
            if arr.shape[-1] not in (3, 4):
                raise ValueError(f'Unrecognized PNG channels in {path}')
            if not np.array_equal(arr[..., 0], arr[..., 1]) or not np.array_equal(arr[..., 0], arr[..., 2]):
                raise ValueError(f'{path.name} is color, not grayscale: cannot do calibrated photometry')
            arr = arr[..., 0]
        return arr.astype(np.float32)


def robust_std(v):
    v = np.asarray(v, float)
    if len(v) < 2:
        return float('nan')
    return float(np.std(v, ddof=1))


def is_finite(v):
    return v is not None and np.isfinite(v)


def fmt(v, dec=1):
    return f'{v:.{dec}f}' if is_finite(v) else 'n/a'


def event_folders(path: Path, recursive: bool):
    if path.is_file() and path.suffix.lower() == '.json':
        return [(path.parent, path)]
    if not path.is_dir():
        raise ValueError(f'Not a folder: {path}')
    paths = sorted(path.rglob('event.json') if recursive else path.glob('*/event.json'))
    if (path/'event.json').is_file():
        paths.insert(0, path/'event.json')
    return [(p.parent, p) for p in dict.fromkeys(paths)]


def seconds_from_iso(ts: str):
    return datetime.fromisoformat(ts.replace('Z', '+00:00')).timestamp()


def analyze(folder, meta_path, out_root, args):
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    x, y = (float(v) for v in meta['trigger_xy_native'])
    trigger_seq = int(meta['trigger_sequence'])
    records = []
    absent = []
    for item in meta['frames']:
        p = folder/item['file']
        if not p.exists():
            absent.append(p.name)
            continue
        records.append((int(item['seq']), item.get('utc'), p))
    if len(records) < 5:
        raise ValueError(f'Only {len(records)} readable frames; at least 5 needed')
    records.sort(key=lambda r: r[0])
    seq = np.array([r[0] for r in records], dtype=int)
    ids = np.flatnonzero(seq == trigger_seq)
    if len(ids) != 1:
        raise ValueError(f'Trigger frame {trigger_seq} not found')
    ti = int(ids[0]); ni = np.flatnonzero(seq == trigger_seq + 1)
    ni = int(ni[0]) if len(ni) == 1 else None
    if ni is None:
        print(f'  WARNING: next consecutive frame {trigger_seq+1} absent: no next-frame inference')
    if absent:
        print(f'  WARNING: {len(absent)} missing PNG files ({", ".join(absent[:5])})')

    # Use small cutouts, not full sensor frames (fast, low-memory).
    R = args.crop_radius
    data = np.stack([load_crop(r[2], x, y, R) for r in records])
    gy, gx = np.mgrid[-R:R+1, -R:R+1]
    # Position can have sub-pixel coordinates; account for the actual fractional center.
    gx = gx + round(x) - x
    gy = gy + round(y) - y
    dist = np.hypot(gx, gy)
    ann = (dist >= args.annulus_inner) & (dist <= args.annulus_outer)
    if np.count_nonzero(ann) < 30:
        raise ValueError('Background annulus too small or outside image crop')

    # Baseline deliberately excludes both the trigger AND the immediately following
    # exposure, so any afterglow is not artificially subtracted away.
    baseline_ix = np.ones(len(seq), bool)
    baseline_ix[ti] = False
    if ni is not None:
        baseline_ix[ni] = False
    if baseline_ix.sum() < 3:
        raise ValueError('Need at least 3 frames excluding trigger and next frame')
    baseline = np.median(data[baseline_ix], axis=0)
    diffs = data - baseline
    ann_offset = np.median(diffs[:, ann], axis=1)
    diffs -= ann_offset[:, None, None]

    radii = args.apertures
    apertures = {r: np.sum(diffs[:, dist <= r], axis=1, dtype=np.float64) for r in radii}
    # Same template in every frame; this is NOT a calibrated optical PSF fit.
    templ_mask = dist <= args.template_radius
    template = diffs[ti, templ_mask].astype(np.float64)
    denom = float(template @ template)
    if denom <= 0:
        raise ValueError('Trigger has zero template power')
    amp = (diffs[:, templ_mask].astype(np.float64) @ template) / denom
    comparison = np.ones(len(seq), bool)
    comparison[ti] = False
    if ni is not None:
        comparison[ni] = False
    noise_amp = robust_std(amp[comparison]); noise_ap = {r:robust_std(apertures[r][comparison]) for r in radii}
    primary = 3 if 3 in radii else radii[0]
    next_amp = float(amp[ni]) if ni is not None else None
    next_ap = float(apertures[primary][ni]) if ni is not None else None
    z_amp = next_amp/noise_amp if ni is not None and noise_amp > 0 else float('nan')
    z_ap = next_ap/noise_ap[primary] if ni is not None and noise_ap[primary] > 0 else float('nan')

    # Host-arrival times are used only to lay out the x-axis, not as exact exposure times.
    try:
        utc_seconds = np.array([seconds_from_iso(r[1]) for r in records], float)
        t_ms = (utc_seconds-utc_seconds[ti])*1000
        if np.any(~np.isfinite(t_ms)) or np.any(np.diff(t_ms) <= 0):
            raise ValueError('bad time sequence')
        time_label = 'Host arrival time relative to trigger (ms; not exposure time)'
    except (ValueError, TypeError, KeyError):
        t_ms = (seq-trigger_seq)*float(meta.get('camera_at_trigger',{}).get('exposure_us', 40000))/1000
        time_label = 'Approximate time from frame index (ms)'

    # Require agreement between two correlated estimators as a practical
    # screening rule, not a formal independent confirmation of a lunar impact.
    has_consecutive_signal = bool(
        ni is not None and is_finite(z_ap) and is_finite(z_amp)
        and z_ap >= args.threshold and z_amp >= args.threshold
        and next_ap > 0 and next_amp > 0
    )
    if ni is None:
        conclusion = 'Next-frame test unavailable'
    elif has_consecutive_signal:
        conclusion = 'POSSIBLE residual (both estimators exceed threshold; verify independently)'
    else:
        conclusion = 'No jointly significant next-frame residual in these estimators'

    print(f'  Trigger: {trigger_seq}  at ({x:.2f}, {y:.2f})  | reported detection SNR: {meta.get("peak_snr", "n/a")}')
    print(f'  Frames: {len(seq)} available, {len(absent)} missing | PNG crop analysis (not calibrated flux)')
    print(f'  Trigger excess r={primary}px: {apertures[primary][ti]:+.1f} DN')
    if ni is not None:
        print(f'  Next frame {seq[ni]}: aperture r={primary}px {next_ap:+.1f} DN, empirical z={fmt(z_ap,2)}')
        print(f'  Next template: {next_amp*100:+.1f}% of trigger, empirical z={fmt(z_amp,2)}')
    print(f'  Assessment: {conclusion}')

    # In filtered mode, do not create directories or files for rejected events.
    if args.only_consecutive and not has_consecutive_signal:
        print('  Output: SKIPPED (--only-consecutive)\n')
        return None

    foldername = folder.name
    output = (out_root / foldername if out_root else folder/'photometry')
    output.mkdir(parents=True, exist_ok=True)
    with (output/'photometry.csv').open('w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['sequence','host_utc','relative_ms','local_background_offset_DN','template_amplitude_trigger_1'] + [f'aperture_r{r}_excess_DN' for r in radii])
        for i,(s,utc,_) in enumerate(records):
            wr.writerow([s, utc, round(float(t_ms[i]), 4), round(float(ann_offset[i]),5), round(float(amp[i]),6)] + [round(float(apertures[r][i]),4) for r in radii])

    fig,ax=plt.subplots(figsize=(9, 4.6))
    for r in radii:
        ax.plot(t_ms, apertures[r], 'o-', ms=3.8, lw=1.15, label=f'r = {r} px')
    ax.axhline(0, color='gray', lw=0.8, ls='--')
    ax.axvline(0, color='gray', lw=0.8, ls=':')
    if ni is not None: ax.axvline(t_ms[ni], color='gray', lw=0.8, ls=':')
    ax.set(xlabel=time_label, ylabel='Median-image-subtracted aperture sum (PNG DN)', title=f'Event {trigger_seq}: aperture photometry')
    ax.legend(); fig.tight_layout(); fig.savefig(output/'lightcurve.png', dpi=160); plt.close(fig)

    fig,ax=plt.subplots(figsize=(9,4.2))
    ax.plot(t_ms, amp, 'o-', ms=4)
    ax.axhline(0, color='gray', lw=.8, ls='--'); ax.axhline(1,color='gray',lw=.8,ls=':')
    ax.axvline(0,color='gray',lw=.8,ls=':')
    if ni is not None: ax.axvline(t_ms[ni], color='gray', lw=.8, ls=':')
    ax.set(xlabel=time_label,ylabel='Fixed-trigger-template amplitude (trigger = 1)',title=f'Event {trigger_seq}: matched-template photometry')
    fig.tight_layout(); fig.savefig(output/'template_lightcurve.png',dpi=160); plt.close(fig)

    selected = [i for i in (ti-1, ti, ni, (ni+1 if ni is not None else ti+1)) if i is not None and 0 <= i < len(seq)]
    selected = list(dict.fromkeys(selected))
    d = args.display_radius
    fig, axes = plt.subplots(1,len(selected),figsize=(3.2*len(selected),3.6), squeeze=False)
    # Explicitly same scale for all panels; based on trigger contrast.
    core = diffs[ti, R-d:R+d+1, R-d:R+d+1]
    vmax = max(10., float(np.percentile(core, 99.5)))
    for ax, i in zip(axes[0],selected):
        stamp=diffs[i,R-d:R+d+1,R-d:R+d+1]
        ax.imshow(stamp,cmap='gray',origin='upper',vmin=-vmax*.15,vmax=vmax, interpolation='nearest')
        ax.set_title(f'Frame {seq[i]}'); ax.set_xticks([]);ax.set_yticks([])
    fig.suptitle(f'Event {trigger_seq}: temporal-median difference images (fixed stretch)')
    fig.tight_layout(); fig.savefig(output/'difference_crops.png',dpi=160);plt.close(fig)

    result=dict(folder=str(folder),trigger_sequence=trigger_seq,peak_snr_reported=meta.get('peak_snr'),
                frames_analyzed=len(seq),missing_frames=len(absent),trigger_ap3_DN=float(apertures[primary][ti]),
                next_ap3_DN=next_ap,next_ap3_noise_std_DN=noise_ap[primary], next_ap3_z=z_ap,
                next_template_fraction=next_amp, next_template_noise_std=noise_amp, next_template_z=z_amp,
                output=str(output))
    result['assessment'] = conclusion
    print(f'  Figures and CSV: {output}\n')
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('path',type=Path,help='Single event directory, event.json, or parent folder of event subdirectories')
    ap.add_argument('--recursive',action='store_true',help='Also discover events in nested subfolders')
    ap.add_argument('--output',type=Path,help='Output directory (otherwise each event writes to its own photometry/ folder)')
    ap.add_argument('--apertures',type=int,nargs='+',default=[2,3,5],help='Aperture radii in native pixels')
    ap.add_argument('--crop-radius',type=int,default=45,help='Cutout radius for analysis')
    ap.add_argument('--annulus-inner',type=float,default=16,help='Background annulus inner radius')
    ap.add_argument('--annulus-outer',type=float,default=40,help='Background annulus outer radius')
    ap.add_argument('--template-radius',type=float,default=6,help='Matched-template radius')
    ap.add_argument('--display-radius',type=int,default=13,help='Difference-image display radius')
    ap.add_argument('--threshold',type=float,default=3.,help='Minimum z for both next-frame estimators to flag possible residual')
    ap.add_argument('--only-consecutive', action='store_true',
                    help='Write plots and CSV only when the immediately next frame has positive aperture and template excesses, both at or above --threshold; still report all events in terminal')
    args=ap.parse_args()
    if min(args.apertures) <= 0 or max(args.apertures) >= args.annulus_inner or args.annulus_outer >= args.crop_radius or args.display_radius >= args.crop_radius:
        ap.error('Check radii: 0 < aperture < annulus inner < annulus outer < crop radius; display < crop radius')
    events=event_folders(args.path.expanduser().resolve(),args.recursive)
    if not events:
        ap.error('No event.json found. Supply an event folder or a parent of event folders (or --recursive).')
    results=[]
    failures=0
    print(f'Found {len(events)} event(s)\n')
    for index,(folder,metapath) in enumerate(events,1):
        print(f'[{index}/{len(events)}] {folder}')
        try:
            result = analyze(folder,metapath,args.output,args)
            if result is not None:
                results.append(result)
        except Exception as exc:
            failures += 1
            print(f'  ERROR: {type(exc).__name__}: {exc}\n',file=sys.stderr)
    if results:
        root = args.output if args.output else (args.path if args.path.is_dir() else args.path.parent)
        root.mkdir(parents=True,exist_ok=True)
        summary = root/'lunar_flash_summary.csv'
        with summary.open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(results[0]))
            writer.writeheader();writer.writerows(results)
        print(f'Saved {len(results)}/{len(events)} event(s). Batch summary: {summary}')
    else:
        print(f'Saved 0/{len(events)} events; no output files created.')
    if failures: sys.exit(1)


if __name__=='__main__':
    main()
