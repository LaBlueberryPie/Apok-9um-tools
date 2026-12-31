"""A piece of a volume that is not there is empty ground; one that the server refuses must stop the program, because
a measurement on silently missing papyrus would be wrong. Run: python -m pytest"""
import io
import json
import urllib.error

import measure_offset as M
import numpy as np
import pytest

META = {'shape': [2, 4, 8], 'chunks': [2, 4, 4], 'dtype': '|u1', 'compressor': None, 'dimension_separator': '/'}


def serve(monkeypatch, answers):
    """a made-up server: `answers` gives for each address's end the bytes to send or the status to refuse with"""
    asked = []

    def urlopen(url, timeout=None):
        end = url.split('/0/', 1)[1]
        asked.append(end)
        got = answers[end]
        if isinstance(got, int):
            raise urllib.error.HTTPError(url, got, 'refused', None, None)
        return io.BytesIO(got)
    monkeypatch.setattr(M.urllib.request, 'urlopen', urlopen)
    monkeypatch.setattr(M.time, 'sleep', lambda s: None)
    return asked


def test_a_missing_piece_is_empty_ground(monkeypatch):
    serve(monkeypatch, {'.zarray': json.dumps(META).encode(), '0/0/0': bytes([7] * 32), '0/0/1': 404})
    a = M.Volume('https://example.org/v.zarr').read(0, 0, 4, 8)
    assert (a[:, :, :4] == 7).all() and (a[:, :, 4:] == 0).all()


@pytest.mark.parametrize('status', [403, 500])
def test_a_refused_piece_stops_the_program(monkeypatch, status):
    asked = serve(monkeypatch, {'.zarray': json.dumps(META).encode(), '0/0/0': bytes([7] * 32), '0/0/1': status})
    with pytest.raises(RuntimeError, match=str(status)):
        M.Volume('https://example.org/v.zarr').read(0, 0, 4, 8)
    assert asked.count('0/0/1') == M.TRIES


def test_a_window_over_two_pieces_is_put_together(monkeypatch):
    left, right = np.arange(32, dtype=np.uint8), np.arange(32, 64, dtype=np.uint8)
    serve(monkeypatch, {'.zarray': json.dumps(META).encode(), '0/0/0': left.tobytes(), '0/0/1': right.tobytes()})
    a = M.Volume('https://example.org/v.zarr').read(1, 2, 2, 4)
    whole = np.concatenate([left.reshape(2, 4, 4), right.reshape(2, 4, 4)], 2)
    assert (a == whole[:, 1:3, 2:6]).all()
