"""A blob drawn at a known place of the papyrus must come back at its place, by both routes. Run: python -m pytest"""
import fix_label_shift as F
import numpy as np

R, SHAPE = 3.9, (500, 700)
FINE = tuple(round(n * R) for n in SHAPE)
RATIO = tuple(f / c for f, c in zip(FINE, SHAPE))
PLACES = [(120., 300.), (250.3, 610.7), (400., 60.)]


def blob(y, x):
    """a label drawn on the fine canvas, at the place whose papyrus lies at (y, x) of the coarse one"""
    yf, xf = (y + 10) * RATIO[0] - 10, (x + 10) * RATIO[1] - 10
    yy, xx = np.mgrid[:FINE[0], :FINE[1]] + .5
    return (np.exp(-((yy - yf) ** 2 + (xx - xf) ** 2) / 1800) * 255).astype(np.float32)


def centre(a):
    return tuple(float((a.sum(1 - k) * (np.arange(a.shape[k]) + .5)).sum() / a.sum()) for k in (0, 1))


def off(a, place):
    return max(abs(p - q) for p, q in zip(centre(a), place))


def test_a_fine_label_lands_on_its_papyrus():
    assert all(off(F.from_fine(blob(*p), SHAPE), p) < .05 for p in PLACES)


def test_a_label_already_resized_is_put_right():
    assert all(off(F.from_coarse(F.from_fine(blob(*p), SHAPE, cell=0), RATIO), p) < .05 for p in PLACES)


def test_resizing_by_shape_alone_is_the_fault():
    for p in PLACES:
        assert abs(off(F.from_fine(blob(*p), SHAPE, cell=0), p) - (10 - 10 / R)) < .05
