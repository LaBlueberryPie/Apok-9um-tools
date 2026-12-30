"""The whole set in one go, on a made-up set of two segments: one that has the shift and one that has not."""
import csv
from pathlib import Path

import fix_reader_v2_labels as V
import numpy as np
import zarr

HERE = Path(V.__file__).parent


def write(folder, label):
    """as in the set: resolution 0 of a zarr, the label on the middle one of its layers"""
    out = zarr.open(str(folder / '0'), mode='w', shape=(3, *label.shape), chunks=(1, 64, 64), dtype=np.uint8)
    out[1] = label


def test_the_shifted_segment_is_moved_and_the_other_copied(tmp_path, monkeypatch):
    monkeypatch.setenv('WORKERS', '2')
    with open(HERE / 'ratios.csv') as f:
        row = next(r for r in csv.DictReader(f) if r['scroll'] == '0139')
    label = np.zeros((160, 200), np.uint8)
    label[60:100, 80:120] = 255
    shifted, right = (tmp_path / 'set' / s for s in (f'PHerc0139/{row["segment"]}-w01', 'PHerc0172/20250926113336-w02'))
    write(shifted / 'ink.zarr', label)
    write(right / 'ink.zarr', label)

    V.main(str(tmp_path / 'set'), str(tmp_path / 'fixed'))

    moved, kept = (zarr.open(str(tmp_path / 'fixed' / p.relative_to(tmp_path / 'set') / 'ink.zarr' / '0'), mode='r')
                   for p in (shifted, right))
    assert np.array_equal(kept[:], zarr.open(str(right / 'ink.zarr' / '0'), mode='r')[:])
    assert set(np.unique(moved[:])) == {0, 255} and not moved[0].any() and not moved[2].any()
    for axis, ratio in ((0, row['ratio_y']), (1, row['ratio_x'])):              # up and to the left, by 10 - 10 / r
        at = [np.nonzero(a.any(1 - axis))[0].mean() for a in (label, moved[1])]
        assert abs(at[0] - at[1] - (10 - 10 / float(ratio))) <= .5
