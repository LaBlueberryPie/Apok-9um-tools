#!/usr/bin/env python3
"""fix_label_shift.py: put ink labels drawn on a fine-scan canvas (about 2.4 um) onto a coarse-scan canvas (about 9 um).

The coarse and the fine mesh of a segment were made from one another as images are resized, by cell centres; the surface
volumes are drawn from the first node (node i lies CELL * i pixels from the canvas's edge). Resizing a label by shape
alone, y_coarse = y_fine / r, therefore puts it 10 - 10 / r pixels away from the papyrus it was drawn on: 7.2 to 7.6
px on each axis, about 10.5 px (0.1 mm) in all. The right mapping is

    y_coarse = (y_fine + CELL / 2) / r - CELL / 2          r = fine canvas size / coarse canvas size

(places in pixels from the canvas's edge)

This holds for segments whose coarse mesh was resampled before 28 October 2026. The organisers' code has made no such
shift since; do not move a label that is already right.

Two uses:
  --fine LABEL --shape H W        a label on the fine canvas: resize it with the right mapping
  --coarse LABEL --ratio RY RX    a label already resized by shape alone: move it by the right amount
Output: 8-bit image on the coarse canvas, area averaged for --fine, shifted with linear interpolation for --coarse.
Needs numpy and Pillow.
"""
import argparse

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
CELL = 20


def edges(n_coarse, r, half):
    """where each coarse pixel begins and ends on the fine canvas: the formula above, solved for y_fine"""
    k = np.arange(n_coarse)
    return (k + half) * r - half, (k + 1 + half) * r - half


def average(a, lo, hi):
    """mean of the rows of `a` over [lo, hi), 0 where the interval leaves the array (exact, by a running sum)"""
    c = np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(a, 0, dtype=np.float64)])

    def at(p):
        p = np.clip(p, 0, a.shape[0])
        i = np.minimum(p.astype(int), a.shape[0] - 1)
        return c[i] + a[i] * (p - i)[:, None]
    return (at(hi) - at(lo)) / (hi - lo)[:, None]


def resample(a, down, across, strip=64):
    """mean of `a` over every box (down[k], across[l]), strip by strip, so that a canvas of any size fits in memory"""
    out = np.empty((len(down[0]), len(across[0])), np.float32)
    for i in range(0, len(out), strip):
        lo, hi = (edge[i:i + strip] for edge in down)
        first = min(max(int(lo[0]), 0), len(a) - 1)
        last = max(int(np.ceil(hi[-1])), first + 1)
        out[i:i + strip] = average(average(a[first:last], lo - first, hi - first).T, *across).T
    return out


def from_fine(label, shape, cell=CELL):
    """a label on the fine canvas -> the coarse canvas of size `shape`, float32"""
    a = np.asarray(label)
    return resample(a, *(edges(m, n / m, cell / 2) for n, m in zip(a.shape, shape)))


def from_coarse(label, ratio, cell=CELL):
    """a label already resized by shape alone -> moved to its place; ratio: fine size / coarse size, down and across"""
    a = np.asarray(label)
    start = [np.arange(n) + cell / 2 - cell / 2 / r for n, r in zip(a.shape, ratio)]     # back by 10 - 10 / r pixels
    return resample(a, *((lo, lo + 1) for lo in start))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--fine', metavar='LABEL', help='a label on the fine canvas')
    g.add_argument('--coarse', metavar='LABEL', help='a label already resized by shape alone')
    p.add_argument('--shape', type=int, nargs=2, metavar=('H', 'W'), help='height and width of the coarse canvas')
    p.add_argument('--ratio', type=float, nargs=2, metavar=('RY', 'RX'), help='fine size / coarse size, on each axis')
    p.add_argument('--cell', type=float, default=CELL, help='pixels between two nodes of the mesh (default 20)')
    p.add_argument('-o', '--out', required=True, help='the image to write, such as ink_9um.png')
    q = p.parse_args()
    if q.fine and not q.shape or q.coarse and not q.ratio:
        p.error('--fine needs --shape, --coarse needs --ratio')
    image = Image.open(q.fine or q.coarse)
    if image.mode.startswith(('I', 'F')):
        p.error(f'{image.filename} has more than 8 bits a pixel; save it with 8 bits first')
    a = np.asarray(image.convert('L'))
    b = from_fine(a, q.shape, q.cell) if q.fine else from_coarse(a, q.ratio, q.cell)
    Image.fromarray(np.rint(b).clip(0, 255).astype(np.uint8)).save(q.out)
    print(q.out, b.shape)
