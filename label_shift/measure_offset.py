#!/usr/bin/env python3
"""measure_offset.py: how far a segment's fine-scan canvas lies from its 9 um canvas, from the papyrus alone.

    python measure_offset.py COARSE.zarr FINE.zarr --um 9.362 2.403 [--label INK.png] [--windows 4]

COARSE and FINE are the two published surface volumes of one segment (zarr v2, layers x height x width; an https
address or a folder). In a few windows of 256 px the fine layers are averaged onto the coarse grid by shape alone, as a
plain resize does, and compared with the coarse layers by plain correlation over every shift up to 24 px and
depths of up to 5 layers. No ink and no model is used. Printed for each window: the likeness at the best shift and the
shift (down, across). Beside it, what the one-line formula of fix_label_shift.py says: 10 - 10 / r.
Needs numpy, scipy, numcodecs (and Pillow with --label, to look only where a label has ink).
"""
import argparse
import http.client
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numcodecs
import numpy as np
from scipy.ndimage import gaussian_filter

WIN, REACH, DEPTH = 256, 24, 5
TRIES = 5


class Volume:
    """level 0 of a zarr v2 surface volume, read by window"""

    def __init__(self, root):
        self.root = root.rstrip('/') + '/0/'
        meta = self._get('.zarray')
        if meta is None:
            raise SystemExit(f'no zarr v2 volume at {self.root}')
        meta = json.loads(meta)
        self.shape, self.chunks, self.sep = meta['shape'], meta['chunks'], meta.get('dimension_separator', '.')
        self.codec = numcodecs.get_codec(meta['compressor']) if meta['compressor'] else None
        self.dtype = meta['dtype']

    def _get(self, key):
        if not self.root.startswith('http'):
            path = os.path.join(self.root, key)
            return open(path, 'rb').read() if os.path.exists(path) else None
        said = ''
        for t in range(TRIES):
            try:
                with urllib.request.urlopen(self.root + key, timeout=60) as r:
                    return r.read()
            except urllib.error.HTTPError as e:
                if e.code == 404:                           # a piece that was never written: empty ground
                    return None
                said = f'status {e.code}'
            except (OSError, http.client.HTTPException) as e:   # no connection, or an answer cut off on the way
                said = repr(e)
            time.sleep(2 ** t / 4)
        raise RuntimeError(f'not fetched after {TRIES} tries: {self.root + key} ({said[:200]})')

    def read(self, y0, x0, h, w):
        d, (cz, cy, cx) = self.shape[0], self.chunks
        out = np.zeros((d, h, w), np.float32)
        ids = [(a, b, c) for a in range(-(-d // cz))
               for b in range(max(y0, 0) // cy, (min(y0 + h, self.shape[1]) - 1) // cy + 1)
               for c in range(max(x0, 0) // cx, (min(x0 + w, self.shape[2]) - 1) // cx + 1)]
        with ThreadPoolExecutor(8) as pool:
            for (a, b, c), raw in zip(ids, pool.map(lambda i: self._get(self.sep.join(map(str, i))), ids)):
                if raw is None:
                    continue
                v = np.frombuffer(self.codec.decode(raw) if self.codec else raw, self.dtype).reshape(self.chunks)
                src, dst = [], []
                for lo, off, n, m in ((a * cz, 0, d, cz), (b * cy, y0, h, cy), (c * cx, x0, w, cx)):
                    i0, i1 = max(lo, off), min(lo + m, off + n)
                    src.append(slice(i0 - lo, i1 - lo))
                    dst.append(slice(i0 - off, i1 - off))
                out[tuple(dst)] = v[tuple(src)]
        return out


def coverage(start, n, r, lo, m):
    """weights that average m fine samples, the first at lo, onto n coarse ones beginning at `start`"""
    edge = start + np.arange(n + 1) * r - lo
    j = np.arange(m)
    q = np.clip(np.minimum(edge[1:, None], j + 1) - np.maximum(edge[:-1, None], j), 0, None)
    return (q / np.maximum(q.sum(1, keepdims=True), 1e-9)).astype(np.float32)


def offset(coarse, fine, y, x, rz):
    """(likeness, depth, down, across) of the best shift in the window at (y, x), or None on empty ground"""
    (d, h, w), (df, hf, wf) = coarse.shape, fine.shape
    ry, rx, nc = hf / h, wf / w, min(13, d - 2)
    a = coarse.read(y, x, WIN, WIN)
    y0, x0 = int(y * ry), int(x * rx)
    hh, ww = int(np.ceil((y + WIN) * ry)) - y0 + 1, int(np.ceil((x + WIN) * rx)) - x0 + 1
    b, m = fine.read(y0, x0, hh, ww), nc + 2 * DEPTH
    b = np.einsum('zd,dyx->zyx', coverage(df / 2 - m / 2 * rz, m, rz, 0, df), b, optimize=True)
    b = np.einsum('ky,zyx->zkx', coverage(y * ry, WIN, ry, y0, hh), b, optimize=True)
    b = np.einsum('kx,zyx->zyk', coverage(x * rx, WIN, rx, x0, ww), b, optimize=True)
    if (a[d // 2] == 0).mean() > .3 or (b[m // 2] == 0).mean() > .3:
        return None
    window = np.outer(np.hanning(WIN), np.hanning(WIN)).astype(np.float32)

    def prepare(v):
        return np.stack([(gaussian_filter(s, 1) - gaussian_filter(s, 12)) * window for s in v])
    a = prepare(a[d // 2 - nc // 2:d // 2 - nc // 2 + nc])
    b = prepare(b)
    fa, na, best = np.fft.rfft2(a), (a ** 2).sum(), []
    c = slice(WIN // 2 - REACH, WIN // 2 + REACH + 1)
    for s in range(2 * DEPTH + 1):
        k = b[s:s + nc]
        r = np.fft.fftshift(np.fft.irfft2(fa.conj() * np.fft.rfft2(k), s=(WIN, WIN)).sum(0))[c, c]
        i, j = np.unravel_index(r.argmax(), r.shape)
        best.append((float(r.max() / np.sqrt(na * (k ** 2).sum() + 1e-9)), s - DEPTH, int(i) - REACH, int(j) - REACH))
    return max(best)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('coarse')
    p.add_argument('fine')
    p.add_argument('--um', type=float, nargs=2, required=True, metavar=('COARSE', 'FINE'))
    p.add_argument('--windows', type=int, default=4)
    p.add_argument('--label', help='image on the coarse canvas; only windows with over 5 %% ink are used')
    p.add_argument('--seed', type=int, default=5)
    q = p.parse_args()
    A, B = Volume(q.coarse), Volume(q.fine)
    grid = [(y, x) for y in range(0, A.shape[1] - WIN, WIN) for x in range(0, A.shape[2] - WIN, WIN)]
    if q.label:
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        ink = np.asarray(Image.open(q.label).convert('L')) >= 128
        grid = [(y, x) for y, x in grid if ink[y:y + WIN, x:x + WIN].mean() > .05]
    ry, rx = B.shape[1] / A.shape[1], B.shape[2] / A.shape[2]
    print(f'canvases {tuple(A.shape[1:])} and {tuple(B.shape[1:])}, ratio {ry:.3f} {rx:.3f}; '
          f'the formula says ({10 - 10 / ry:.2f}, {10 - 10 / rx:.2f}) px')
    got = []
    for t in np.random.default_rng(q.seed).permutation(len(grid)):
        o = offset(A, B, *grid[t], q.um[0] / q.um[1])
        if o is not None:
            got.append(o)
            print(f'window {grid[t]}: likeness {o[0]:.2f}, shift down {o[2]:+d}, across {o[3]:+d} px, depth {o[1]:+d}')
        if len(got) == q.windows:
            break
    if got:
        down, across = np.median([g[2:] for g in got], 0)
        print(f'median shift down {down:+.1f}, across {across:+.1f} px')
    else:
        print('no window with enough papyrus to compare')
