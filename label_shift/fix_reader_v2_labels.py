#!/usr/bin/env python3
"""fix_reader_v2_labels.py: put the whole public training set `reader-v2-labels` in its place, with one command.

    hf download domenicor046/reader-v2-labels reader-v2-dense-native-labels.tar --repo-type dataset --local-dir .
    tar -xf reader-v2-dense-native-labels.tar
    pip install numpy pillow zarr
    python fix_reader_v2_labels.py reader-v2-labels reader-v2-labels-fixed

Writes a second folder of the same layout, so a training config picks it up by changing one path. Labels and supervision
masks of the 66 segments whose ink was drawn on a finer scan are moved (by the ratios in `ratios.csv`, see
`fix_label_shift.py`). The four segments of PHerc. 172 were drawn on the scan they are read on and are copied unchanged.
"""
import csv
import multiprocessing
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import zarr
from fix_label_shift import from_coarse

HERE = os.path.dirname(os.path.abspath(__file__))


def fix(job):
    source, target, ratio = job
    shutil.copytree(source, target, dirs_exist_ok=True)
    if ratio is None:
        return target, None
    out = zarr.open(os.path.join(target, '0'), mode='r+')       # one resolution in each file
    layer = out.shape[0] // 2                                  # the set keeps its labels on the middle layer
    before = np.asarray(out[layer])
    after = (from_coarse(before > 127, ratio) >= .5).astype(np.uint8) * 255
    out[layer] = after
    return target, (before > 127).mean(), (after > 127).mean()


def main(source, target):
    with open(os.path.join(HERE, 'ratios.csv')) as f:
        ratios = {(r['scroll'], r['segment']): (float(r['ratio_y']), float(r['ratio_x'])) for r in csv.DictReader(f)}
    jobs = []
    for scroll in sorted(os.listdir(source)):
        for segment in sorted(os.listdir(os.path.join(source, scroll))):
            ratio = ratios.get((scroll.removeprefix('PHerc'), segment.split('-')[0]))
            for name in sorted(os.listdir(os.path.join(source, scroll, segment))):
                jobs.append((os.path.join(source, scroll, segment, name), os.path.join(target, scroll, segment, name),
                             ratio))
    workers = int(os.environ.get('WORKERS', min(os.cpu_count(), 61)))             # Windows allows no more than 61
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for done, *share in pool.map(fix, jobs):
            print(done, 'copied' if share[0] is None else f'moved, marked {share[0]:.4f} -> {share[1]:.4f}', flush=True)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
