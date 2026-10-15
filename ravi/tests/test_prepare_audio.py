import numpy as np
import pyloudnorm as pyln
import pytest

from ravi.data.prepare_audio import normalise, true_peak_dbtp

SR = 44100


def test_normalise_hits_target_when_headroom():
    rng = np.random.default_rng(0)
    x = (0.01 * rng.standard_normal((SR * 5, 2))).astype(np.float32)  # quiet noise, low crest
    y, st = normalise(x, SR, -14.0, -1.0)
    assert not st["peak_limited"]
    assert pyln.Meter(SR).integrated_loudness(y.astype(np.float64)) == pytest.approx(-14.0, abs=0.05)
    assert st["true_peak_dbtp"] <= -1.0


def test_normalise_reduces_gain_to_respect_ceiling():
    rng = np.random.default_rng(1)
    x = (0.05 * rng.standard_normal((SR * 5, 2))).astype(np.float32)
    x[SR, :] = 0.99  # a single near-full-scale spike
    y, st = normalise(x, SR, -14.0, -1.0)
    assert st["peak_limited"]
    assert st["true_peak_dbtp"] == pytest.approx(-1.0, abs=0.05)
    assert st["lufs_out"] < -14.0


def test_true_peak_catches_intersample_overs():
    t = np.arange(SR) / SR
    # fs/4 sine sampled at 45 degrees: sample peak 0.707 of true peak
    x = np.sin(2 * np.pi * (SR / 4) * t + np.pi / 4).astype(np.float32)[:, None].repeat(2, 1)
    assert np.max(np.abs(x)) == pytest.approx(np.sqrt(0.5), abs=1e-3)
    assert true_peak_dbtp(x) == pytest.approx(0.0, abs=0.3)


def test_silence_left_untouched():
    x = np.zeros((SR * 2, 2), np.float32)
    y, st = normalise(x, SR, -14.0, -1.0)
    assert st["silent"] and np.all(y == 0)
