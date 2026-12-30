"""From a mesh to an ink map, straight from the public scan.

    python -m sheet2ink \\
        --scan PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr \\
        --mesh segments/w00.tifxyz --weights reader-v3.pth --villa ~/villa --out maps

No surface volume is written and no whole scan is downloaded: only the chunks that the sheet touches are fetched,
decoded and sampled on the graphics card, and the reader runs on the layers there.
"""
import argparse
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice

import tifffile
import torch
from tqdm import tqdm

from .mesh import Mesh
from .reader import DEPTH, Reader
from .render import render
from .scan import Scan

AHEAD = 24                                                   # blocks fetched before they are needed


def arguments():
    p = argparse.ArgumentParser(prog='sheet2ink', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scan', required=True, help='a .vcd3d.zarr scan: its key in the open data, or a full address')
    p.add_argument('--mesh', required=True, nargs='+', help='tifxyz folder(s), in the voxels of that scan')
    p.add_argument('--weights', required=True, nargs='+',
                   help='checkpoint(s) of the ink-detection code (Reader V3 and its family); several: their mean')
    p.add_argument('--villa', required=True,
                   help='a checkout of ScrollPrize/villa at 47a9c37; sheet2ink/example.sh makes one')
    p.add_argument('--out', required=True, help='folder for the maps, one folder in it for each mesh')
    p.add_argument('--face', choices=('front', 'back', 'both'), default='front',
                   help='front: layers in the order of the published surface volumes; back: the sheet seen from behind')
    p.add_argument('--rotations', type=int, default=1, choices=(1, 2, 4),
                   help='rotate the sheet by quarter turns, read each, and average this many maps')
    p.add_argument('--step', type=int, help='pixels between tiles, default half a tile; smaller is slower, smoother')
    p.add_argument('--batch', type=int, default=8, help='tiles read at once; fewer need less memory')
    p.add_argument('--layers', action='store_true', help='also write the 17 layers, as layers.tif')
    p.add_argument('--whole-shards', action='store_true', help='for a whole scroll: keep whole scan files in --cache')
    p.add_argument('--cache', default='scan_cache', help='folder for --whole-shards')
    p.add_argument('--fetch', type=int, default=48, help='downloads side by side')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return p.parse_args()


def in_order(pool, work, items, ahead=AHEAD):
    """work(item) for every item, in their order, with no more than `ahead` of them under way"""
    items = iter(items)
    under_way = deque(pool.submit(work, item) for item in islice(items, ahead))
    while under_way:
        yield under_way.popleft().result()
        under_way.extend(pool.submit(work, item) for item in islice(items, 1))


def flatten(mesh, scan, blocks, fetch, device):
    """the layers along the mesh, uint8 (17, H, W), in the order of the published surface volumes; and where there is
    papyrus, bool (H, W)"""
    layers = torch.zeros((DEPTH,) + mesh.shape, dtype=torch.uint8, device=device)
    mask = torch.zeros(mesh.shape, dtype=torch.bool, device=device)

    def bring(corner):
        keys = mesh.chunks(*corner, scan.shape, DEPTH // 2)
        return *corner, keys, scan.chunks(keys, fetch)

    corners = mesh.blocks()
    done = tqdm(in_order(blocks, bring, corners), 'fetch and render', len(corners), leave=False, disable=None)
    for y, x, keys, chunks in done:
        part, inside = render(mesh, y, x, keys, chunks, DEPTH, device)
        rows, columns = slice(y, y + inside.shape[0]), slice(x, x + inside.shape[1])
        layers[:, rows, columns], mask[rows, columns] = part.flip(0), inside
    return layers, mask & (layers != 0).any(0)


def ink_map(readers, layers, mask, rotations, step):
    """the mean map of all readers over all rotations, float (H, W), 0 to 1"""
    ink = 0
    for k in range(rotations):
        turn = k * 4 // rotations
        view = torch.rot90(layers, turn, (1, 2)), torch.rot90(mask, turn, (0, 1))
        for reader in readers:
            ink = ink + torch.rot90(reader.read(*view, step), -turn, (0, 1)) / rotations / len(readers)
    return ink


def main():
    a = arguments()
    readers = [Reader(weights, a.villa, a.device, a.batch) for weights in a.weights]
    scan = Scan(a.scan, a.cache, a.whole_shards)
    fetch, blocks = ThreadPoolExecutor(a.fetch), ThreadPoolExecutor(6)
    empty = 0
    for folder in a.mesh:
        t0, before, mesh = time.time(), scan.bytes, Mesh(folder)
        layers, mask = flatten(mesh, scan, blocks, fetch, a.device)
        if not mask.any():
            print(f'{mesh.name}: no papyrus on this mesh. Are its coordinates voxels of this scan?', file=sys.stderr)
            empty += 1
            continue
        t1, out = time.time(), os.path.join(a.out, mesh.name)
        os.makedirs(out, exist_ok=True)

        def write(name, image, out=out, canvas=mesh.canvas):
            rim = 0, canvas[1] - image.shape[-1], 0, canvas[0] - image.shape[-2]
            image = torch.nn.functional.pad(image, rim)
            tifffile.imwrite(os.path.join(out, name), image.cpu().numpy(), compression='deflate')

        for face in ('front', 'back') if a.face == 'both' else (a.face,):
            seen = layers if face == 'front' else layers.flip(0)
            write(f'ink_{face}.tif', (ink_map(readers, seen, mask, a.rotations, a.step) * 255).round().byte())
        write('mask.tif', mask.byte().mul(255))
        if a.layers:
            write('layers.tif', layers)
        print(f'{mesh.name}: {mesh.canvas[0]} x {mesh.canvas[1]} px, {int(mask.sum()) / 1e6:.1f} million on the sheet, '
              f'{(scan.bytes - before) / 1e6:.0f} MB fetched, {t1 - t0:.0f} s to the layers, '
              f'{time.time() - t1:.0f} s to read -> {out}', flush=True)
    return bool(empty)


if __name__ == '__main__':
    sys.exit(main())
