#!/usr/bin/env python3
"""check_meshes.py: which node of the fine mesh lies at a node of the coarse one? Published meshes only, no image.

    python check_meshes.py PHerc0841/segments/20260221022814-auto_grown_20260220174252405 [more segments]

For each segment the open data holds the finer scan's mesh, <name>.tifxyz, and the coarser mesh carried into the same
space, <name>-t2.tifxyz. If the two were made from one another by cell centres, node i of the coarse mesh lies on node
(i + 1/2) R - 1/2 of the fine one (R = ratio of their sizes); if by corners, on node i R. Printed: the median distance
between the coarse node and that place of the fine mesh, in micrometres, both ways. Needs numpy, scipy, tifffile.
"""
import io
import re
import sys
import urllib.parse
import urllib.request

import numpy as np
import tifffile
from scipy.ndimage import map_coordinates

URL = 'https://vesuvius-challenge-open-data.s3.amazonaws.com/'


def get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def mesh(key):
    return np.stack([tifffile.imread(io.BytesIO(get(f'{URL}{key}/{a}.tif'))) for a in 'xyz'], -1).astype(np.float32)


def compare(coarse, fine, sample=4000):
    ratio = [fine.shape[k] / coarse.shape[k] for k in (0, 1)]
    i, j = np.nonzero((coarse > 0).all(-1))
    pick = np.random.default_rng(0).permutation(len(i))[:sample]
    i, j, there, out = i[pick], j[pick], (fine > 0).all(-1).astype(np.float32), []
    for node in (lambda k, r: (k + .5) * r - .5, lambda k, r: k * r):
        at = np.stack([node(i, ratio[0]), node(j, ratio[1])])
        use = map_coordinates(there, at, order=1, mode='constant') > .999
        place = np.stack([map_coordinates(fine[..., m], at, order=1, mode='nearest') for m in range(3)], -1)
        out.append(float(np.median(np.linalg.norm(place - coarse[i, j], axis=1)[use])))
    return ratio, out


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for segment in sys.argv[1:]:
        base = segment.strip('/') + '/mesh/'
        listing = get(f'{URL}?list-type=2&max-keys=1000&prefix={urllib.parse.quote(base)}').decode()
        names = {k.rsplit('/', 1)[0] for k in re.findall('<Key>([^<]*)', listing) if k.endswith('/x.tif')}
        for name in sorted(n for n in names if '-t2' in n and n.replace('-t2', '') in names):
            ratio, (centres, corners) = compare(mesh(name), mesh(name.replace('-t2', '')))
            um = float(re.search(r'([\d.]+)um', name.rsplit('/', 1)[1]).group(1))
            note = '' if abs(ratio[0] - 1) > .05 else '   (equal density: the two cannot be told apart)'
            print(f'{name.rsplit("/", 1)[1]}: ratio {ratio[0]:.2f}, by cell centres {centres * um:.0f} um, '
                  f'by corners {corners * um:.0f} um{note}')
