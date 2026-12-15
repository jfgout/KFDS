# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Draw kfds.ico (program and installer icon): a crescent Moon with earthshine
and a small impact flash on the dark side. Needs cairocffi and Pillow.

    python packaging/windows/make_icon.py
"""
import io
import math
import pathlib

import cairocffi as cairo
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent


def draw(size):
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, size, size)
    c = cairo.Context(surf)
    s = size / 256.0
    c.scale(s, s)
    # night-sky rounded square
    r, m = 44, 8
    c.new_sub_path()
    for cx, cy, a0 in ((256 - m - r, m + r, -90), (256 - m - r, 256 - m - r, 0), (m + r, 256 - m - r, 90),
                       (m + r, m + r, 180)):
        c.arc(cx, cy, r, math.radians(a0), math.radians(a0 + 90))
    c.close_path()
    g = cairo.LinearGradient(0, 0, 0, 256)
    g.add_color_stop_rgb(0, 0.05, 0.08, 0.20)
    g.add_color_stop_rgb(1, 0.01, 0.02, 0.07)
    c.set_source(g)
    c.fill()
    # the Moon: earthshine disk, then the sunlit crescent (disk minus an offset disk)
    cx, cy, R = 128, 132, 86
    c.arc(cx, cy, R, 0, 2 * math.pi)
    c.set_source_rgb(0.20, 0.23, 0.32)
    c.fill()
    c.push_group()
    c.arc(cx, cy, R, 0, 2 * math.pi)
    c.set_source_rgb(0.98, 0.95, 0.82)
    c.fill()
    c.set_operator(cairo.OPERATOR_CLEAR)
    c.arc(cx - 38, cy - 6, R * 0.98, 0, 2 * math.pi)
    c.fill()
    c.pop_group_to_source()
    c.paint()
    # the flash on the dark side
    fx, fy = 96, 118
    glow = cairo.RadialGradient(fx, fy, 0, fx, fy, 30)
    glow.add_color_stop_rgba(0, 1.0, 0.95, 0.6, 1.0)
    glow.add_color_stop_rgba(0.25, 1.0, 0.75, 0.25, 0.75)
    glow.add_color_stop_rgba(1, 1.0, 0.6, 0.1, 0.0)
    c.set_source(glow)
    c.arc(fx, fy, 30, 0, 2 * math.pi)
    c.fill()
    c.set_source_rgba(1, 1, 0.9, 0.95)
    c.set_line_cap(cairo.LINE_CAP_ROUND)
    for ang, length, width in ((0, 26, 4.5), (90, 26, 4.5), (45, 12, 3), (135, 12, 3)):
        c.save()
        c.translate(fx, fy)
        c.rotate(math.radians(ang))
        c.set_line_width(width)
        c.move_to(-length, 0)
        c.line_to(length, 0)
        c.stroke()
        c.restore()
    c.arc(fx, fy, 5, 0, 2 * math.pi)
    c.fill()
    buf = io.BytesIO()
    surf.write_to_png(buf)
    return Image.open(io.BytesIO(buf.getvalue())).convert('RGBA')


def main():
    sizes = [16, 24, 32, 48, 64, 128, 256]
    big = draw(256)
    big.save(HERE / 'kfds.ico', sizes=[(n, n) for n in sizes],
             append_images=[draw(n) for n in sizes[:-1]])
    big.save(HERE / 'kfds_icon.png')
    print('wrote', HERE / 'kfds.ico')


if __name__ == '__main__':
    main()
