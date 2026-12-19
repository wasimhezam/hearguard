"""Tests for guard evaluation helpers (feature matrices, calibration, metrics)."""

from __future__ import annotations

import numpy as np

from hearguard.guard_eval import (
    ALL_PSRS_DB,
    CalibratedGuard,
    calibrate_from_target,
    feature_matrix,
    fit_guard_from_cache,
    guard_summary,
    standardize_with,
)


def _toy_cache(path, n_subj=3, n_win=20, n_feat=12, seed=0):
    rng = np.random.default_rng(seed)
    subjects = np.array([f"S{i}" for i in range(1, n_subj + 1)], dtype=object)
    clean = rng.normal(0.0, 1.0, size=(n_subj * n_win, n_feat))
    noise = rng.normal(0.0, 1.0, size=(n_subj, len(ALL_PSRS_DB), n_win, n_feat))
    # Shift anomalies so a classifier can separate them.
    noise += 1.0
    # Add strong subject offsets to clean features (per-subject z-scoring should remove).
    for j in range(n_subj):
        clean[j * n_win : (j + 1) * n_win] += 10.0 * j
        noise[j] += 10.0 * j
    subj = np.concatenate([np.full(n_win, s, dtype=object) for s in subjects])
    np.savez_compressed(
        path, subjects=subjects, clean=clean, noise=noise,
        scale=noise[:, :2], subj=subj, psrs=np.array(ALL_PSRS_DB),
    )
    return subjects, clean, noise


def test_feature_matrix_shape_and_standardize():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, 4, 64))
    scores = rng.normal(size=(4, 2))
    f = feature_matrix(x, scores, fs=64.0)
    assert f.shape == (4, 12)
    assert np.isfinite(f).all()
    mu = f.mean(0)
    sd = f.std(0) + 1e-12
    z = standardize_with(f, mu, sd)
    assert np.allclose(z.mean(0), 0.0, atol=1e-10)
    varying = f.std(0) > 1e-12
    assert np.allclose(z[:, varying].std(0), 1.0, atol=1e-8)
    assert np.allclose(z[:, ~varying], 0.0)


def test_fit_guard_cache_and_calibrate(tmp_path):
    path = tmp_path / "guard.npz"
    _toy_cache(path)
    guard = fit_guard_from_cache(path, target="S2")
    assert guard.pipeline is not None
    # Target calibration on clean-ish features should abstain at most ~15%.
    rng = np.random.default_rng(1)
    va = rng.normal(0.0, 1.0, size=(200, 12))
    cg = calibrate_from_target(guard, va, max_clean_abstention=0.15)
    assert isinstance(cg, CalibratedGuard)
    assert cg.flags(va).mean() <= 0.15 + 1e-12
    flagged = cg.flags(np.full((5, 12), 5.0))
    assert flagged.shape == (5,)
    assert cg.flags(np.empty((0, 12))).shape == (0,)


def test_guard_summary_reduces_asr_and_counts_abstentions():
    rng = np.random.default_rng(2)
    n = 200
    y = np.r_[np.zeros(n // 2, dtype=int), np.ones(n // 2, dtype=int)]
    clean_pred = y.copy()  # all clean-correct
    y[0] = 1  # make two clean errors (one each class)
    y[n // 2] = 0
    attacked_pred = 1 - clean_pred  # every clean-correct window wrong
    random_pred = clean_pred.copy()
    flag_clean = np.zeros(n, dtype=bool)
    flag_attacked = np.zeros(n, dtype=bool)
    flag_attacked[: n // 2] = True  # guard catches half, abstains
    flag_random = np.zeros(n, dtype=bool)
    s = guard_summary(y, clean_pred, attacked_pred, random_pred,
                      flag_clean, flag_attacked, flag_random)
    assert s["attacked_asr"] > 0.9
    assert s["guarded_asr"] < 0.6
    assert s["relative_asr_reduction"] > 0.4
    assert s["clean_abstention_rate"] == 0.0
    assert s["attacked_abstention_rate"] == 0.5
    assert s["random_wrong_rate_undefended"] == 0.0
    assert s["random_wrong_rate_guarded"] == 0.0
