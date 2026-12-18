"""Tests for trial-level k-fold splits and aligned windowing."""

from __future__ import annotations

import numpy as np
import pytest

from hearguard.data import build_windowed_dataset, windows_for_trial
from hearguard.splits import assert_disjoint, make_kfold_splits, kfold_splits_for_subjects


def test_kfold_covers_each_trial_once_and_is_deterministic():
    folds = make_kfold_splits(60, n_folds=5, seed=11, subject="S1")
    assert len(folds) == 5
    seen = sorted(i for f in folds for i in f.test)
    assert seen == list(range(60))
    for f in folds:
        assert_disjoint(f)
        assert len(f.test) == 12
        assert len(f.val) >= 1 and len(f.train) >= 1
        assert not set(f.train) & set(f.val)
    again = make_kfold_splits(60, n_folds=5, seed=11, subject="S1")
    assert [f.fingerprint() for f in folds] == [f.fingerprint() for f in again]
    other = make_kfold_splits(60, n_folds=5, seed=12, subject="S1")
    assert folds[0].test != other[0].test


def test_kfold_subjects_and_errors():
    allf = kfold_splits_for_subjects({"A": 10, "B": 12}, n_folds=5, seed=0)
    assert len(allf) == 10
    assert {f.subject for f in allf} == {"A", "B"}
    with pytest.raises(ValueError):
        make_kfold_splits(4, n_folds=5)


def test_windows_align_eeg_and_envelopes():
    rng = np.random.default_rng(0)
    fs = 256.0
    t = 1024  # 4 s -> two 2-s windows
    eeg = rng.standard_normal((2, t)).astype(np.float32)
    env = rng.standard_normal((2, t)).astype(np.float32)
    xw, ew, starts = windows_for_trial(eeg, env, label=1, fs=fs, window_s=2.0)
    assert xw.shape == (2, 2, 512)
    assert ew.shape == (2, 2, 512)
    assert starts.tolist() == [0, 512]
    assert np.allclose(xw[0], eeg[:, :512])
    assert np.allclose(ew[1], env[:, 512:1024])


def test_build_windowed_dataset_labels_and_silence_drop():
    rng = np.random.default_rng(1)
    fs = 256.0
    n_trials, c, k, t = 4, 2, 2, 1024
    eeg = rng.standard_normal((n_trials, c, t)).astype(np.float32)
    env = rng.standard_normal((n_trials, k, t)).astype(np.float32)
    labels = np.array([0, 1, 0, 1])
    env[0] = 0.0  # silent candidate audio -> windows must be dropped
    ds = build_windowed_dataset(eeg, env, labels, fs=fs, window_s=2.0)
    assert ds.x.shape == (6, c, 512)
    assert ds.env.shape == (6, k, 512)
    assert set(ds.trial.tolist()) == {1, 2, 3}
    assert (ds.y == labels[ds.trial]).all()
    for i in range(len(ds)):
        s = ds.starts[i]
        assert np.allclose(ds.x[i], eeg[ds.trial[i], :, s : s + 512])
        assert np.allclose(ds.env[i], env[ds.trial[i], :, s : s + 512])
    sub = ds.subset(ds.y == 1)
    assert len(sub) == 4
    with pytest.raises(ValueError):
        build_windowed_dataset(eeg, np.zeros_like(env), labels, fs=fs, window_s=2.0)
