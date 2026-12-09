#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Rebuild the documentation figures from a KFDS event folder.

    python docs/images/make_example_figures.py /path/to/EVENT_FOLDER [--out docs/images]

Writes (prefix ``real_event_``):
  overview.png       trigger frame, downscaled, with the flash circled and a zoomed inset
  zoom_sequence.png  native-pixel zooms of the frames around the trigger, fixed stretch
  flash.gif          animated zoom over all saved frames (slowed down)

The analysis plots in the docs come from analysis/lunar_flash_photometry.py
run on the same event folder (difference_crops.png, lightcurve.png,
template_lightcurve.png).  Requires numpy, Pillow and matplotlib.
"""
import argparse
import datetime as dt
import json
import pathlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load(event):
    meta = json.loads((event / 'event.json').read_text())
    frames = [np.asarray(Image.open(event / f['file'])).astype(np.float32) for f in meta['frames']]
    t = [dt.datetime.fromisoformat(f['utc']) for f in meta['frames']]
    ti = meta['trigger_frame_index']
    rel_ms = [(x - t[ti]).total_seconds() * 1000 for x in t]
    return meta, frames, t, rel_ms, ti


def crop(img, x, y, r):
    xi, yi = int(round(x)), int(round(y))
    return img[yi - r:yi + r + 1, xi - r:xi + r + 1]


def stretch(meta, frames, ti, x, y, r):
    """Fixed display range for all zooms: background ... a level that shows
    the faint next-frame residual while the trigger saturates."""
    others = [crop(f, x, y, r) for i, f in enumerate(frames) if abs(i - ti) > 1]
    bg = float(np.median(others))
    noise = float(np.median(np.abs(np.array(others) - bg))) * 1.4826 + 0.5
    return bg - 4 * noise, bg + 30 * noise


def overview(meta, frames, ti, out, width_px=1000, inset_r=24):
    """Trigger frame with the flash circled and a native-pixel zoom placed in
    the darkest corner of the frame, joined to the flash by a line."""
    img = frames[ti]
    h, w = img.shape
    x, y = meta['trigger_xy_native']
    lo, hi = np.percentile(img, 1), np.percentile(img, 99.5)
    dpi = 100
    fig = plt.figure(figsize=(width_px / dpi, width_px / dpi * h / w), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img, cmap='gray', vmin=lo, vmax=hi, interpolation='lanczos')
    ax.set_xlim(0, w); ax.set_ylim(h, 0)
    ax.set_axis_off()
    ax.add_patch(Circle((x, y), 0.02 * w, fill=False, ec='#ffd400', lw=1.8))
    # inset in the darker of the two top corners
    size = 0.30                          # fraction of figure width
    left_dark = img[:h // 4, :w // 4].mean() <= img[:h // 4, -w // 4:].mean()
    fx = 0.02 if left_dark else 0.98 - size
    fh = size * w / h
    fy = 0.98 - fh
    axz = fig.add_axes([fx, fy, size, fh])
    zlo, zhi = stretch(meta, frames, ti, x, y, inset_r)
    axz.imshow(crop(img, x, y, inset_r), cmap='gray', vmin=zlo, vmax=zhi, interpolation='nearest')
    axz.set_xticks([]); axz.set_yticks([])
    for sp in axz.spines.values():
        sp.set_color('#ffd400'); sp.set_linewidth(2)
    axz.text(0.03, 0.03, f"{2 * inset_r + 1}×{2 * inset_r + 1} px, frame {meta['trigger_sequence']}",
             transform=axz.transAxes, color='#ffd400', fontsize=10, va='bottom')
    # connector from the inset to the circle (in data coordinates)
    corner_fig = (fx + size / 2, fy)
    corner_data = ax.transData.inverted().transform(fig.transFigure.transform(corner_fig))
    ax.annotate('', xy=(x, y + 0.02 * w), xytext=corner_data,
                arrowprops=dict(arrowstyle='-', color='#ffd400', lw=1.2))
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def zoom_sequence(meta, frames, rel_ms, ti, out, r=16, offsets=(-1, 0, 1, 2)):
    x, y = meta['trigger_xy_native']
    lo, hi = stretch(meta, frames, ti, x, y, r)
    fig, axes = plt.subplots(1, len(offsets), figsize=(2.6 * len(offsets), 3.3), dpi=120)
    for ax, k in zip(axes, offsets):
        i = ti + k
        ax.imshow(crop(frames[i], x, y, r), cmap='gray', vmin=lo, vmax=hi, interpolation='nearest')
        seq = meta['frames'][i]['seq']
        label = 'trigger' if k == 0 else ('next frame' if k == 1 else f'{k:+d} frame' + ('s' if abs(k) > 1 else ''))
        ax.set_title(f'{seq}  ({rel_ms[i]:+.0f} ms)\n{label}', fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f'Raw frames, {2 * r + 1}×{2 * r + 1} native pixels around the flash (same stretch)',
                 fontsize=10, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=120, facecolor='white')
    plt.close(fig)


def flash_gif(meta, frames, t, rel_ms, ti, out, r=20, zoom=6):
    x, y = meta['trigger_xy_native']
    lo, hi = stretch(meta, frames, ti, x, y, r)
    font_path = font_manager.findfont('DejaVu Sans')
    font = ImageFont.truetype(font_path, 15)
    small = ImageFont.truetype(font_path, 12)
    images, durations = [], []
    side = (2 * r + 1) * zoom
    for i, f in enumerate(frames):
        c = np.clip((crop(f, x, y, r) - lo) / (hi - lo), 0, 1)
        tile = Image.fromarray((c * 255).astype(np.uint8)).resize((side, side), Image.NEAREST)
        canvas = Image.new('L', (side, side + 44), 0)
        canvas.paste(tile, (0, 44))
        d = ImageDraw.Draw(canvas)
        seq = meta['frames'][i]['seq']
        d.text((8, 4), f'frame {seq}   {rel_ms[i]:+6.0f} ms', fill=255, font=font)
        d.text((8, 24), t[i].strftime('%Y-%m-%d %H:%M:%S.') + f'{t[i].microsecond // 1000:03d} UTC (host)',
               fill=170, font=small)
        if i == ti:
            d.rectangle([1, 45, side - 2, side + 42], outline=255, width=2)
        images.append(canvas.convert('P'))
        durations.append(1200 if i in (ti, ti + 1) else 250)
    images[0].save(out, save_all=True, append_images=images[1:], duration=durations, loop=0,
                   optimize=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('event', type=pathlib.Path)
    ap.add_argument('--out', type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent)
    ap.add_argument('--prefix', default='real_event_')
    a = ap.parse_args()
    meta, frames, t, rel_ms, ti = load(a.event)
    a.out.mkdir(parents=True, exist_ok=True)
    overview(meta, frames, ti, a.out / f'{a.prefix}overview.png')
    zoom_sequence(meta, frames, rel_ms, ti, a.out / f'{a.prefix}zoom_sequence.png')
    flash_gif(meta, frames, t, rel_ms, ti, a.out / f'{a.prefix}flash.gif')
    print('written to', a.out)


if __name__ == '__main__':
    main()
