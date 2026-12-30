"""The organisers' compressed scans (vcd3d: zarr v3, 64-voxel chunks inside 1024-voxel shard files), read by chunk.

Two ways to the same bytes:
  whole=False  one small HTTP range request a chunk. Best for a segment: only the chunks its sheet touches travel.
  whole=True   whole shard files into the cache folder first. Best for a whole scroll, whose sheets touch most chunks.
"""
import json
import mmap
import os
import threading
import time

import numpy as np
import requests
import vc_delta3d

OPEN_DATA = 'https://vesuvius-challenge-open-data.s3.amazonaws.com/'
CHUNK, SHARD = 64, 1024
PER = SHARD // CHUNK
INDEX = PER ** 3 * 16 + 4                                    # (offset, length) of every chunk and a checksum
MISSING = 2 ** 64 - 1
GAP, RUN = 1 << 17, 1 << 22                                  # merge requests over gaps this small, up to this size


_mine = threading.local()


def get(url, first=None, last=None, tries=6):
    """bytes of `url`, or of its range [first, last]; `first` < 0: the last -first bytes. None if it does not exist.
    Each thread keeps its connection open: a new one for every small piece would cost more than the piece"""
    if not hasattr(_mine, 'session'):
        _mine.session = requests.Session()
    head = {}
    if first is not None:
        head['Range'] = f'bytes={first}' if first < 0 else f'bytes={first}-{last}'
    said = ''
    for t in range(tries):
        try:
            r = _mine.session.get(url, headers=head, timeout=60)
            if r.status_code in (200, 206):
                due = r.headers.get('Content-Length')
                if due is None or r.headers.get('Content-Encoding') or len(r.content) == int(due):
                    return r.content
                said = f'cut off: {len(r.content)} of {due} bytes'   # older urllib3 does not tell
            elif r.status_code == 404:                       # a piece that was never written: empty ground
                return None
            else:
                said = f'status {r.status_code}'
        except requests.RequestException as e:
            said = repr(e)
        time.sleep(min(2 ** t, 20) / 4)
    raise RuntimeError(f'not fetched after {tries} tries: {url} ({said[:200]})')


class Scan:
    def __init__(self, path, cache, whole=False):
        self.url = (path if path.startswith('http') else OPEN_DATA + path).rstrip('/') + '/0'
        self.cache, self.whole = cache, whole
        if whole:
            os.makedirs(cache, exist_ok=True)
        meta = get(self.url + '/zarr.json')
        if meta is None:
            raise FileNotFoundError(f'no scan at {self.url}')
        meta = json.loads(meta)
        shard = meta['chunk_grid']['configuration']['chunk_shape']
        inner = meta['codecs'][0]['configuration']['chunk_shape']
        if shard != [SHARD] * 3 or inner != [CHUNK] * 3:
            raise ValueError(f'shards of {shard} with chunks of {inner}: not the layout this reader knows')
        self.shape = tuple(meta['shape'])
        self._index, self._map, self._locks, self._lock = {}, {}, {}, threading.Lock()
        self.bytes = 0

    def _shard(self, s):
        """the shard's index, fetched once however many threads ask for it"""
        with self._lock:
            lock = self._locks.setdefault(s, threading.Lock())
        with lock:
            if s not in self._index:
                url = f'{self.url}/c/{s[0]}/{s[1]}/{s[2]}'
                if self.whole:
                    f = os.path.join(self.cache, '_'.join(map(str, s)))
                    if not os.path.exists(f):
                        data = get(url) or b''
                        with open(f'{f}.{os.getpid()}', 'wb') as h:
                            h.write(data)
                        os.replace(f'{f}.{os.getpid()}', f)
                        self.bytes += len(data)
                    if os.path.getsize(f):
                        with open(f, 'rb') as h:
                            self._map[s] = mmap.mmap(h.fileno(), 0, access=mmap.ACCESS_READ)
                    tail = self._map[s][-INDEX:] if s in self._map else None
                else:
                    tail = get(url, -INDEX)
                self._index[s] = None if tail is None else np.frombuffer(tail[:-4], '<u8').reshape(-1, 2)
        return self._index[s]

    def chunks(self, keys, pool):
        """the chunks at `keys` (n x 3, as z, y, x): uint8 (n + 1, 64, 64, 64), number 0 and every missing one empty.
        Chunks that lie close together in a file travel in one request"""
        out = np.zeros((len(keys) + 1,) + (CHUNK,) * 3, np.uint8)
        group = {}
        for i, k in enumerate(np.asarray(keys).tolist(), 1):
            group.setdefault(tuple(v // PER for v in k), []).append((i, *(v % PER for v in k)))
        runs = []
        for s, index in zip(group, pool.map(self._shard, group)):
            if index is None:
                continue
            at = sorted((*(int(v) for v in index[(z * PER + y) * PER + x]), i) for i, z, y, x in group[s])
            for first, n, i in at:
                if first == MISSING:
                    continue
                run = runs[-1] if runs and runs[-1][0] == s else None
                if run and first - run[2] <= GAP and first + n - run[1] <= RUN:
                    run[2] = max(run[2], first + n)
                    run[3].append((first, n, i))
                else:
                    runs.append([s, first, first + n, [(first, n, i)]])

        def fetch(run):
            s, first, last, inside = run
            if self.whole:
                raw = self._map[s][first:last]
            else:
                raw = get(f'{self.url}/c/{s[0]}/{s[1]}/{s[2]}', first, last - 1)
                self.bytes += last - first
            for at, n, i in inside:
                piece = vc_delta3d.decompress(raw[at - first:at - first + n], CHUNK ** 3)
                out[i] = np.frombuffer(piece, np.uint8).reshape((CHUNK,) * 3)
        list(pool.map(fetch, runs))
        return out
