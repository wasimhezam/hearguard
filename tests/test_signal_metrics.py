"""Tests for signal and metric primitives."""

import numpy as np
import pytest

from hearguard import metrics, signal


def test_bandpass_shape_and_finite():
    fs = 256.0
    x = np.random.default_rng(0).standard_normal((4, 4096))
    y = signal.bandpass_filter(x, fs, 1.0, 8.0)
    assert y.shape == x.shape
    assert np.isfinite(y).all()


def test_bandpass_rejects_bad_band():
    with pytest.raises(ValueError):
        signal.bandpass_filter(np.zeros(100), 256.0, 8.0, 1.0)


def test_psr_roundtrip():
    rng = np.random.default_rng(1)
    clean = rng.standard_normal(4096)
    delta = rng.standard_normal(4096)
    for db in (-30, -20, -10, 0):
        scaled = signal.scale_to_psr(delta, clean, db)
        assert signal.psr_db(scaled, clean) == pytest.approx(db, abs=1e-9)


def test_band_limited_budget_preserves_psr():
    rng = np.random.default_rng(2)
    fs = 256.0
    clean = signal.bandpass_filter(rng.standard_normal(4096), fs, 0.5, 8.0)
    delta = rng.standard_normal(4096)
    budget = signal.PerturbationBudget(-10.0, (1.0, 8.0))
    out = budget.apply(delta, clean, fs)
    assert signal.psr_db(out, clean) == pytest.approx(-10.0, abs=1e-8)


def test_matched_noise_same_psr():
    rng = np.random.default_rng(3)
    fs = 256.0
    clean = rng.standard_normal(2048)
    budget = signal.PerturbationBudget(-20.0, (1.0, 8.0))
    noise = signal.matched_random_noise(clean, fs, budget, rng)
    assert signal.psr_db(noise, clean) == pytest.approx(-20.0, abs=1e-8)


def test_window_signal_non_overlapping():
    x = np.arange(100, dtype=float)
    wins, starts = signal.window_signal(x, fs=10, window_s=2.0)
    assert wins.shape == (5, 20)
    assert starts.tolist() == [0, 20, 40, 60, 80]
    assert np.array_equal(wins[0], x[:20])


def test_envelope_shape_and_nonnegative():
    fs = 1000.0
    t = np.arange(0, 2, 1 / fs)
    audio = np.sin(2 * np.pi * 440 * t)
    env = signal.speech_envelope(audio, fs, lowpass_hz=8.0)
    assert env.shape == audio.shape
    assert (env >= 0).all()
    assert np.isfinite(env).all()


def test_metrics_flip_and_excess():
    y = np.array([1, 1, 0, 0])
    clean = np.array([1, 1, 0, 0])
    attack = np.array([0, 1, 1, 0])
    noise = np.array([1, 0, 0, 0])
    mask = metrics.clean_correct_mask(y, clean)
    assert mask.all()
    assert metrics.accuracy(y, attack) == pytest.approx(0.5)
    assert metrics.flip_rate(clean, attack) == pytest.approx(0.5)
    assert metrics.flip_rate(clean, noise) == pytest.approx(0.25)
    assert metrics.excess_flip_rate(attack, noise, clean) == pytest.approx(0.25)


def test_selective_accuracy():
    y = np.array([1, 0, 1, 0])
    pred = np.array([1, 0, 1, 1])
    accepted = np.array([True, True, True, False])
    acc, cov = metrics.selective_accuracy(y, pred, accepted)
    assert acc == pytest.approx(1.0)
    assert cov == pytest.approx(0.75)


def test_bootstrap_ci():
    mean, lo, hi = metrics.bootstrap_ci(np.array([1.0, 2.0, 3.0, 4.0]), n_boot=2000, rng=np.random.default_rng(0))
    assert lo <= mean <= hi
