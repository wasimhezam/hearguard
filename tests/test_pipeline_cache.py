"""Synthetic tests for the cache reader and fold-level clean pipeline (mechanics only)."""

from __future__ import annotations

import numpy as np

from hearguard.data.cache import load_trial_cache, load_window_cache
from hearguard.data.windows import build_windowed_dataset
from hearguard.pipeline import evaluate_m1_subject, subject_folds


def _synthetic_dataset(n_trials=6, fs=256.0, seconds=6.0, delay=12, seed=0):
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    envs, eegs = [], []
    for _ in range(n_trials):
        e = rng.standard_normal(n)
        # smooth envelope-like target and delayed coupling
        e = np.convolve(e, np.ones(16) / 16, mode="same")
        e = (e - e.mean()) / e.std()
        other = rng.standard_normal(n)
        other = (other - other.mean()) / other.std()
        x = np.zeros((2, n))
        x[0, delay:] = 0.9 * e[:-delay]
        x[1, delay:] = -0.7 * e[:-delay]
        x += 0.4 * rng.standard_normal((2, n))
        eegs.append(x.astype(np.float32))
        envs.append(np.stack([e, other]).astype(np.float32))
    return np.stack(eegs), np.stack(envs)


def test_cache_roundtrip_and_m1_pipeline(tmp_path):
    fs = 256.0
    eeg, env = _synthetic_dataset(n_trials=6, fs=fs, seconds=6.0, seed=1)
    ws = build_windowed_dataset(
        [eeg[i] for i in range(6)], [env[i] for i in range(6)],
        labels=np.zeros(6, dtype=np.int64), fs=fs, window_s=2.0,
        trial_ids=np.array([1, 2, 3, 4, 5, 6]),
    )
    assert len(ws) == 18
    # write in the shared cache layout
    wdir = tmp_path / "windows" / "win2s"
    tdir = tmp_path / "trials"
    wdir.mkdir(parents=True)
    tdir.mkdir(parents=True)
    np.savez(wdir / "sub-001.npz", x=ws.x, y=ws.y, env=ws.env, trial=ws.trial, starts=ws.starts)
    trials = {}
    for i, tid in enumerate([1, 2, 3, 4, 5, 6]):
        trials[f"eeg_{tid:02d}"] = eeg[i]
        trials[f"env_{tid:02d}"] = env[i]
    np.savez(tdir / "sub-001.npz", **trials)

    ws2 = load_window_cache(tmp_path, 2.0, "sub-001")
    assert ws2.x.shape == ws.x.shape and np.array_equal(ws2.y, ws.y)
    ids, eeg_by, env_by = load_trial_cache(tmp_path, "sub-001")
    assert ids == [1, 2, 3, 4, 5, 6]
    assert eeg_by[1].shape == (2, 1536) and env_by[1].shape == (2, 1536)

    folds = subject_folds("sub-001", 6, n_folds=5, fold_seed=0)
    assert len(folds) == 5

    rows, pooled, pooled_val = evaluate_m1_subject(
        ws2, eeg_by, env_by, fs=fs, subject="sub-001", n_folds=5,
        lags_s=(0.0, 0.2), n_lags=16, alphas=(0.1, 1.0, 10.0),
    )
    assert len(rows) == 5
    assert pooled.n == len(ws2)
    assert pooled_val.n > 0
    # each trial is tested exactly once across folds
    tested = sorted(t for r in rows for t in r["test_trials"])
    assert tested == [1, 2, 3, 4, 5, 6]
    # validation-only mode must not score outer test folds
    rows_v, pooled_v, pooled_val2 = evaluate_m1_subject(
        ws2, eeg_by, env_by, fs=fs, subject="sub-001", n_folds=5,
        lags_s=(0.0, 0.2), n_lags=16, alphas=(0.1, 1.0, 10.0), score_test=False,
    )
    assert pooled_v.n == 0 and pooled_val2.n == pooled_val.n
    assert all(r["test_score"] is None for r in rows_v)
    # synthetic coupling should be learned (sanity of pipeline, not of real EEG)
    assert pooled.conservative_accuracy > 0.7
