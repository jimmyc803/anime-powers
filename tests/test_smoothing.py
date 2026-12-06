import numpy as np

from utils.smoothing import EMA, OneEuroFilter


def test_one_euro_reduces_jitter_when_still():
    rng = np.random.default_rng(0)
    f = OneEuroFilter(min_cutoff=1.5, beta=0.02)
    raw = 100 + rng.normal(0, 3, size=(200, 2))
    out = np.array([f(p, i / 30) for i, p in enumerate(raw)])
    assert out[50:].std(axis=0).max() < raw[50:].std(axis=0).min() / 2


def test_one_euro_keeps_up_with_fast_motion():
    f = OneEuroFilter(min_cutoff=1.5, beta=0.02)
    # move 30 px per frame (900 px/s): a fast swipe
    out = [f(np.array([i * 30.0, 0.0]), i / 30) for i in range(30)]
    lag = 29 * 30.0 - out[-1][0]
    assert lag < 45  # trails by less than ~1.5 frames of motion


def test_one_euro_scalar_and_reset():
    f = OneEuroFilter()
    assert f(5.0, 0.0) == 5.0
    f(6.0, 0.1)
    f.reset()
    assert f(9.0, 0.2) == 9.0


def test_ema():
    e = EMA(alpha=0.5)
    assert e(10) == 10
    assert e(20) == 15
