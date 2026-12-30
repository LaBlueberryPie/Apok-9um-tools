"""What can be checked without a download: a made-up scan whose grey is a known function of place, and a tilted sheet
through it. Run: python -m pytest"""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import tifffile
import torch
from sheet2ink import mesh as mesh_module
from sheet2ink import scan as scan_module
from sheet2ink.__main__ import in_order
from sheet2ink.mesh import Mesh
from sheet2ink.reader import robust_values, starts
from sheet2ink.render import render
from sheet2ink.scan import CHUNK, INDEX, MISSING, PER, Scan

CELL, SHAPE = 20, (320, 320, 320)


def grey(z, y, x):
    """linear, so that trilinear reading is exact; slopes that tell the three axes apart"""
    return .11 * z + .23 * y + .37 * x + 5


@pytest.fixture
def sheet(tmp_path):
    """9 x 12 nodes, 20 voxels apart, on a tilted plane, with one node missing"""
    i, j = np.mgrid[:9, :12].astype(float)
    down, across = np.array([.36, .48, .8]), np.array([.8, -.6, 0.])                 # x, y, z; both of length 1
    p = np.array([30., 180., 60.]) + CELL * (i[..., None] * down + j[..., None] * across)
    p[4, 6] = -1
    for k, a in enumerate('xyz'):
        tifffile.imwrite(tmp_path / f'{a}.tif', p[..., k].astype(np.float32))
    (tmp_path / 'meta.json').write_text(json.dumps({'scale': [1 / CELL, 1 / CELL]}))
    return Mesh(str(tmp_path)), down, across


def cut(keys):
    z, y, x = np.mgrid[:CHUNK, :CHUNK, :CHUNK]
    full = [np.zeros((CHUNK,) * 3)] + [grey(z + a * CHUNK, y + b * CHUNK, x + c * CHUNK) for a, b, c in keys]
    return np.stack(full).round().astype(np.uint8)


def test_every_pixel_lies_where_it_should(sheet):
    m, down, across = sheet
    assert m.shape == (160, 220) and m.canvas == (180, 240) and m.blocks() == [(0, 0)]
    keys = m.chunks(0, 0, SHAPE, 8)
    got, inside = render(m, 0, 0, keys, cut(keys), 17, 'cpu')
    normal = np.cross(across, down)
    y, x = np.mgrid[:160, :220] + .5                                             # node 0 lies on the canvas's edge
    for k in range(17):
        q = np.array([30., 180., 60.]) + y[..., None] * down + x[..., None] * across + (k - 8) * normal
        want = grey(q[..., 2], q[..., 1], q[..., 0])
        off = got[k].numpy()[inside] - want[inside]
        assert np.abs(off).max() < 1.01                                          # scan and layer are both rounded
        assert abs(off.mean()) < .05                                             # half a pixel's slip would give .24
    hole = np.zeros((160, 220), bool)
    hole[60:100, 100:140] = True  # the four cells around the lost node
    assert not inside.numpy()[hole].any()


def test_no_chunk_is_forgotten(sheet):
    m, down, across = sheet
    keys = {tuple(k) for k in m.chunks(0, 0, SHAPE, 8).tolist()}
    y, x = np.mgrid[:160, :220] + .5
    normal = np.cross(across, down)
    for k in range(-8, 9):
        q = np.array([30., 180., 60.]) + y[..., None] * down + x[..., None] * across + k * normal
        whole = m.quad.repeat(CELL, 0).repeat(CELL, 1)
        for corner in (0, 1):
            at = (np.floor(q[whole])[:, ::-1].astype(int) + corner) // CHUNK
            assert {tuple(a) for a in np.unique(at, axis=0).tolist()} <= keys


def test_blocks_fit_together(sheet, monkeypatch):
    m = sheet[0]
    keys = m.chunks(0, 0, SHAPE, 8)
    whole = render(m, 0, 0, keys, cut(keys), 17, 'cpu')
    monkeypatch.setattr(mesh_module, 'BLOCK', 96)
    layers, mask = torch.zeros((17,) + m.shape, dtype=torch.uint8), torch.zeros(m.shape, dtype=torch.bool)
    for y, x in m.blocks():
        keys = m.chunks(y, x, SHAPE, 8)
        part, inside = render(m, y, x, keys, cut(keys), 17, 'cpu')
        layers[:, y:y + inside.shape[0], x:x + inside.shape[1]] = part
        mask[y:y + inside.shape[0], x:x + inside.shape[1]] = inside
    assert torch.equal(mask, whole[1]) and torch.equal(layers, whole[0])


@pytest.mark.parametrize('whole', [False, True])
def test_merged_requests_bring_the_right_chunks(tmp_path, monkeypatch, whole):
    rng = np.random.default_rng(0)
    index, body, piece = np.full((PER ** 3, 2), MISSING, '<u8'), b'', {}
    for n in rng.permutation(PER ** 3)[:40]:                                         # 40 chunks in no order, with gaps
        body += bytes(int(rng.integers(0, 300000)))
        piece[int(n)] = int(rng.integers(1, 256))
        index[n], body = (len(body), 9), body + bytes([piece[int(n)]]) * 9
    data, asked = body + index.tobytes() + b'crc.', []

    def get(url, first=None, last=None):
        asked.append((first, last))
        if url.endswith('zarr.json'):
            shape = {'configuration': {'chunk_shape': [1024] * 3}}
            return json.dumps({'shape': [2048, 1024, 1024], 'chunk_grid': shape,
                               'codecs': [{'configuration': {'chunk_shape': [64] * 3}}]}).encode()
        if '/c/1/' in url:
            return None
        return data if first is None else data[first:] if first < 0 else data[first:last + 1]
    monkeypatch.setattr(scan_module, 'get', get)
    monkeypatch.setattr(scan_module.vc_delta3d, 'decompress', lambda raw, size: raw[:1] * size)
    keys = [(n // 256, n // 16 % 16, n % 16) for n in piece] + [(20, 3, 3)]
    empty = next(n for n in range(PER ** 3) if n not in piece)
    keys.append((empty // 256, empty // 16 % 16, empty % 16))
    with ThreadPoolExecutor(4) as pool:
        got = Scan('any', str(tmp_path / 'cache'), whole).chunks(np.array(keys), pool)
    assert [set(np.unique(g).tolist()) for g in got] == [{0}] + [{v} for v in piece.values()] + [{0}, {0}]
    assert len(data) > INDEX and (whole or len(asked) < 40)


def test_scaling_is_the_organisers_robust_one():
    rng = np.random.default_rng(1)
    for spread in (3, 20, 60):
        tile = np.clip(rng.normal(110, spread, (17, 40, 40)), 0, 255).astype(np.uint8)
        a = tile.astype(np.float32)
        a = np.clip(a, *np.percentile(a, [1, 99]))
        middle = np.median(a)
        want = (a - middle) / (1.4826 * np.median(np.abs(a - middle)))
        assert np.abs(robust_values(np.bincount(tile.ravel(), minlength=256))[tile] - want).max() < 1e-4
    assert np.isfinite(robust_values(np.bincount(np.full(9, 7), minlength=256))).all()


def test_tiles_reach_the_far_edge():
    assert starts(300, 384, 192) == [0]
    assert starts(1000, 384, 192) == [0, 192, 384, 576, 616]


def test_an_answer_cut_off_on_the_way_is_asked_for_again(monkeypatch):
    """older urllib3 hands a cut-off body on without a word; only its length betrays it"""
    whole, asked = b'0123456789', []

    class Answer:
        status_code, headers = 206, {'Content-Length': '10'}

    class Session:
        def get(self, url, headers, timeout):
            asked.append(url)
            answer = Answer()
            answer.content = whole[:4] if len(asked) == 1 else whole
            return answer

    monkeypatch.setattr(scan_module.requests, 'Session', Session)
    monkeypatch.setattr(scan_module, '_mine', scan_module.threading.local())
    monkeypatch.setattr(scan_module.time, 'sleep', lambda s: None)
    assert scan_module.get('https://example.org/c/0/0/0', 0, 9) == whole
    assert len(asked) == 2


def test_blocks_come_in_order_and_a_failed_one_is_not_swallowed():
    begun = []

    def work(item):
        begun.append(item)
        if item == 7:
            raise RuntimeError('not fetched')
        return item
    with ThreadPoolExecutor(3) as pool:
        assert list(in_order(pool, work, range(7), ahead=2)) == list(range(7))
        begun.clear()
        with pytest.raises(RuntimeError, match='not fetched'):
            list(in_order(pool, work, range(100), ahead=2))
    assert len(begun) < 12                                   # and the rest is never asked for
