"""Guard evaluation helpers: feature matrices, per-subject standardisation, calibration.

The runtime guard's features have large subject-specific offsets (electrode impedance,
alpha power, amplitude scale). The pre-registered defense recipe therefore z-scores
each feature within subject using that subject's clean windows (source subjects: their
own clean windows; target subject: the current fold's clean inner-validation windows)
before fitting/calibrating the logistic detector. No target attack data is used for
standardisation or threshold calibration.

Primary guard training anomalies are matched band-limited random perturbations at the
non-primary A1 budgets {-30, -20, -6, 0} dB (leaving out the primary -10 dB budget as
the held-out attack strength), so the confirmatory target PGD attack is never seen by
the detector or its threshold.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hearguard.guard import RuntimeGuard, extract_guard_features, features_to_vector

NON_PRIMARY_PSRS_DB = (-30.0, -20.0, -6.0, 0.0)
ALL_PSRS_DB = (-30.0, -20.0, -10.0, -6.0, 0.0)


def feature_matrix(x: np.ndarray, scores: np.ndarray | None, fs: float) -> np.ndarray:
    """(N, C, T) windows + (N, 2) decoder scores -> (N, 12) guard feature matrix."""
    x = np.asarray(x)
    if x.ndim == 2:
        x = x[None]
    n = x.shape[0]
    rows = []
    for i in range(n):
        s = None if scores is None else np.asarray(scores)[i]
        f = extract_guard_features(x[i], fs, decision_scores=s)
        rows.append(features_to_vector(f))
    return np.stack(rows, axis=0) if rows else np.empty((0, 12), dtype=np.float64)


def standardize_with(features: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return (np.asarray(features, dtype=np.float64) - mu) / np.clip(sd, 1e-8, None)


@dataclass
class CalibratedGuard:
    guard: RuntimeGuard
    mu: np.ndarray
    sd: np.ndarray
    threshold: float

    def anomaly_score(self, features: np.ndarray) -> np.ndarray:
        return self.guard.anomaly_score(standardize_with(features, self.mu, self.sd))

    def flags(self, features: np.ndarray) -> np.ndarray:
        f = np.asarray(features, dtype=np.float64)
        if f.size == 0:
            return np.zeros((0,), dtype=bool)
        return self.guard.flags(standardize_with(f, self.mu, self.sd))


def fit_guard_from_cache(
    cache_path: str | Path,
    target: str,
    psr_indices: tuple[int, ...] | None = None,
    max_anomaly_per_subject: int | None = None,
    seed: int = 0,
) -> RuntimeGuard:
    """Fit the source-subject guard detector excluding `target` (leave-one-subject-out).

    The cache stores per-fitted-window clean features (N,12), matched-noise features at
    ALL_PSRS_DB (N,5,12) and subject ids (N,). Features are z-scored per source subject
    with that subject's clean windows before pooling.
    """
    with np.load(cache_path, allow_pickle=True) as d:
        clean = np.asarray(d["clean"], dtype=np.float64).reshape(-1, 12)
        noise = np.asarray(d["noise"], dtype=np.float64)
        subjects_cache = np.asarray(d["subjects"], dtype=str).ravel()
        psrs = np.asarray(d["psrs"], dtype=np.float64).ravel()
    n_subj = int(subjects_cache.size)
    n_win = int(clean.shape[0] // n_subj)
    n_psr = int(psrs.size)
    if noise.shape == (n_subj * n_psr, n_win, 12):
        noise = noise.reshape(n_subj, n_psr, n_win, 12)
    elif noise.shape != (n_subj, n_psr, n_win, 12):
        raise ValueError(f"unexpected guard cache noise shape {noise.shape}")
    if psr_indices is None:
        psr_indices = tuple(i for i, p in enumerate(psrs.tolist()) if p in NON_PRIMARY_PSRS_DB)
    clean_rows: list[np.ndarray] = []
    anom_rows: list[np.ndarray] = []
    rng = np.random.default_rng(seed)
    for j, s in enumerate(subjects_cache.tolist()):
        if s == target:
            continue
        c = clean[j * n_win : (j + 1) * n_win]
        mu, sd = c.mean(0), c.std(0)
        sd = np.where(sd < 1e-8, 1.0, sd)
        clean_rows.append((c - mu) / sd)
        for idx in psr_indices:
            a = noise[j, idx]
            if max_anomaly_per_subject is not None and a.shape[0] > max_anomaly_per_subject:
                sel = rng.choice(a.shape[0], size=max_anomaly_per_subject, replace=False)
                a = a[sel]
            anom_rows.append((a - mu) / sd)
    if not clean_rows or not anom_rows:
        raise ValueError("not enough source subjects in guard feature cache")
    x = np.concatenate(clean_rows + anom_rows, axis=0)
    y = np.concatenate(
        [np.zeros(sum(len(r) for r in clean_rows), dtype=int),
         np.ones(sum(len(r) for r in anom_rows), dtype=int)]
    )
    return RuntimeGuard(seed=seed).fit(x, y)


def calibrate_from_target(
    guard: RuntimeGuard,
    val_features: np.ndarray,
    max_clean_abstention: float = 0.15,
) -> CalibratedGuard:
    """Standardise with target clean inner-validation features and set the guard threshold."""
    v = np.asarray(val_features, dtype=np.float64)
    mu = v.mean(0)
    sd = v.std(0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    v_std = (v - mu) / sd
    threshold = guard.calibrate(v_std, max_clean_abstention=max_clean_abstention)
    return CalibratedGuard(guard=guard, mu=mu, sd=sd, threshold=float(threshold))


def guard_summary(
    y_true: np.ndarray,
    clean_pred: np.ndarray,
    attacked_pred: np.ndarray,
    random_pred: np.ndarray,
    flagged_clean: np.ndarray,
    flagged_attacked: np.ndarray,
    flagged_random: np.ndarray,
) -> dict:
    """Defense metrics (D2/D4) including matched-random control and clean selective drop."""
    from hearguard.evaluation import apply_guard, defense_summary, wrong_speaker_rate

    y = np.asarray(y_true)
    ds = defense_summary(y, clean_pred, attacked_pred, flagged_clean, flagged_attacked)
    eligible = clean_pred == y
    rnd_g = apply_guard(random_pred, flagged_random)
    rnd_wrong = wrong_speaker_rate(y[eligible], rnd_g[eligible]) if eligible.any() else float("nan")
    rnd_unguarded = wrong_speaker_rate(y[eligible], random_pred[eligible]) if eligible.any() else float("nan")
    out = {
        "attacked_asr": float(ds.attacked_asr),
        "guarded_asr": float(ds.guarded_asr),
        "relative_asr_reduction": float(ds.relative_asr_reduction),
        "clean_accuracy_undefended": float(ds.clean_accuracy_undefended),
        "clean_accuracy_defended": float(ds.clean_accuracy_defended),
        "clean_selective_accuracy": float(ds.clean_selective_accuracy),
        "clean_coverage": float(ds.clean_coverage),
        "clean_abstention_rate": float(ds.clean_abstention_rate),
        "clean_selective_drop_pp": float(
            (ds.clean_accuracy_undefended - ds.clean_selective_accuracy) * 100.0
        ),
        "attacked_abstention_rate": float(ds.attacked_abstention_rate),
        "random_wrong_rate_undefended": float(rnd_unguarded),
        "random_wrong_rate_guarded": float(rnd_wrong),
    }
    return out
