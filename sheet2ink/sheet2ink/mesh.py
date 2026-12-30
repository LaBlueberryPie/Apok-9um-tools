"""A tifxyz mesh as a flat canvas, one canvas pixel a voxel, cut into blocks that can be rendered one by one."""
import json
import os

import numpy as np
import tifffile

from .scan import CHUNK

BLOCK = 512                                                  # canvas pixels a side
STEP = 4                                                     # voxels between places looked at to find the chunks


def _step(q, axis):
    """central differences, one-sided at the rims and beside holes"""
    q = np.moveaxis(q, axis, 0)
    d, f = np.full_like(q, np.nan), q[1:] - q[:-1]
    d[1:-1] = (q[2:] - q[:-2]) / 2
    for part, step in ((d[:-1], f), (d[1:], f)):
        hole = np.isnan(part[..., 0])
        part[hole] = step[hole]
    return np.moveaxis(d, 0, axis)


class Mesh:
    """grid (rows, columns, xyz), ok (is there a node), normal (unit), cell (canvas pixels a mesh step).
    Node 0 lies on the canvas's edge, so the centre of pixel p lies on node (p + 1/2) / cell, as in the organisers'
    published surface volumes: a map lies pixel for pixel on them and on labels drawn on them.
    shape: the pixels that lie between nodes. canvas: the published size, one empty cell more below and to the right"""

    def __init__(self, folder):
        self.name = os.path.basename(folder.rstrip('/'))
        self.grid = np.stack([tifffile.imread(os.path.join(folder, a + '.tif')) for a in 'xyz'], -1).astype(np.float32)
        with open(os.path.join(folder, 'meta.json')) as f:
            scale = json.load(f).get('scale', [.05, .05])
        self.cell = tuple(int(round(1 / s)) for s in scale)
        self.ok = np.isfinite(self.grid).all(-1) & (self.grid > 0).any(-1) & (self.grid[..., 2] > 0)
        p = np.where(self.ok[..., None], self.grid, np.nan)
        with np.errstate(all='ignore'):
            for axis in (0, 1):                              # a step over twice the usual one is a tear, not a sheet
                d = np.linalg.norm(np.diff(p, axis=axis), axis=-1)
                tear = d > 2 * np.nanmedian(d)
                a, b = [np.s_[:-1], np.s_[1:]] if axis == 0 else [np.s_[:, :-1], np.s_[:, 1:]]
                self.ok[a] &= ~tear
                self.ok[b] &= ~tear
            p = np.where(self.ok[..., None], self.grid, np.nan)
            n = np.cross(_step(p, 1), _step(p, 0))
            self.normal = (n / np.linalg.norm(n, axis=-1, keepdims=True)).astype(np.float32)
        self.ok &= np.isfinite(self.normal).all(-1)
        self.quad = self.ok[1:, 1:] & self.ok[:-1, 1:] & self.ok[1:, :-1] & self.ok[:-1, :-1]
        self.shape = tuple(int(q * c) for q, c in zip(self.quad.shape, self.cell))
        self.canvas = tuple(int(n * c) for n, c in zip(self.ok.shape, self.cell))

    def blocks(self):
        """(y, x) of every block with some sheet in it"""
        out = []
        for y in range(0, self.shape[0], BLOCK):
            for x in range(0, self.shape[1], BLOCK):
                r, c = self.window(y, x)[:2]
                if self.quad[r, c].any():
                    out.append((y, x))
        return out

    def window(self, y, x):
        """the mesh cells a block needs, and the block's height and width"""
        h, w = min(BLOCK, self.shape[0] - y), min(BLOCK, self.shape[1] - x)
        r = [int(np.floor((y + .5) / self.cell[0])), int(np.floor((y + h - .5) / self.cell[0])) + 1]
        c = [int(np.floor((x + .5) / self.cell[1])), int(np.floor((x + w - .5) / self.cell[1])) + 1]
        r[1], c[1] = min(r[1], self.quad.shape[0]), min(c[1], self.quad.shape[1])
        return slice(*r), slice(*c), h, w

    def chunks(self, y, x, shape, half_depth):
        """the chunks of the scan that a trilinear read of any layer of the block can touch"""
        r, c = self.window(y, x)[:2]
        q = self.quad[r, c]
        rr, cc = np.nonzero(q)
        rr, cc = rr + r.start, cc + c.start
        p, n = [], []
        for fy in np.linspace(0, 1, -(-self.cell[0] // STEP) + 1):
            for fx in np.linspace(0, 1, -(-self.cell[1] // STEP) + 1):
                w = ((1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx)
                at = ((rr, cc), (rr, cc + 1), (rr + 1, cc), (rr + 1, cc + 1))
                p.append(sum(np.float32(k) * self.grid[i] for k, i in zip(w, at)))
                n.append(sum(np.float32(k) * self.normal[i] for k, i in zip(w, at)))
        p, n = np.concatenate(p), np.concatenate(n)
        n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
        depth = np.r_[np.arange(-half_depth, half_depth, STEP), half_depth]
        at = np.floor(p[None] + depth[:, None, None] * n[None]).astype(np.int64).reshape(-1, 3)[:, ::-1]
        lo, hi = (at - STEP) // CHUNK, (at + STEP + 1) // CHUNK
        code = np.concatenate([(a << 40) | (b << 20) | d
                               for a in (lo[:, 0], hi[:, 0]) for b in (lo[:, 1], hi[:, 1]) for d in (lo[:, 2], hi[:, 2])
                               for a, b, d in [[np.clip(v, 0, 2 ** 20 - 1) for v in (a, b, d)]]])
        code = np.unique(code)
        k = np.stack([code >> 40, (code >> 20) & (2 ** 20 - 1), code & (2 ** 20 - 1)], 1)
        return k[(k < [-(-s // CHUNK) for s in shape]).all(1)]
