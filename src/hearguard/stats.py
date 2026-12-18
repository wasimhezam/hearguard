"""Subject-level statistics for pre-registered paired analyses.

All tests treat the subject as the unit of inference: per-subject metrics are paired
across conditions, and inference uses bootstrap CIs and sign-flip permutation tests.
"""

from __future__ import annotations

import numpy as np


def paired_differences(a, b) -> np.ndarray:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"paired arrays must have the same shape, got {a.shape} and {b.shape}")
    return a - b


def bootstrap_ci(
    values: np.ndarray, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0
) -> dict[str, float]:
    """Percentile bootstrap CI for the mean of subject-level values."""
    v = np.asarray(values, dtype=np.float64).ravel()
    if v.size == 0 or not np.isfinite(v).all():
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": int(v.size)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    means = v[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(v.mean()), "lo": float(lo), "hi": float(hi), "n": int(v.size)}


def signflip_permutation_test(
    values: np.ndarray, n_perm: int = 10_000, seed: int = 0, chunk: int = 2000
) -> dict[str, float]:
    """Two-sided sign-flip permutation test of mean(values) == 0.

    Under H0 each subject's paired difference is symmetric about zero, so its sign is
    exchangeable. Uses exact enumeration for n <= 12 (2^n sign patterns), Monte Carlo
    otherwise. Phipson-Smyth style correction: (exceedances + 1) / (n_perm + 1).
    """
    v = np.asarray(values, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    n = v.size
    if n == 0:
        return {"mean": float("nan"), "p_value": float("nan"), "n": 0}
    observed = float(v.mean())
    if n <= 12:
        signs = np.array(np.meshgrid(*([[1, -1]] * n))).T.reshape(-1, n)
        stats = (signs * v).mean(axis=1)
        p = float(np.mean(np.abs(stats) >= abs(observed) - 1e-12))
        return {"mean": observed, "p_value": p, "n": int(n), "exact": True}

    rng = np.random.default_rng(seed)
    exceed = 0
    for start in range(0, n_perm, chunk):
        m = min(chunk, n_perm - start)
        signs = rng.choice([-1.0, 1.0], size=(m, n))
        stats = (signs * v).mean(axis=1)
        exceed += int(np.sum(np.abs(stats) >= abs(observed) - 1e-12))
    p = (exceed + 1) / (n_perm + 1)
    return {"mean": observed, "p_value": float(p), "n": int(n), "exact": False}


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Cliff's delta effect size in [-1, 1]; positive means a tends to be larger."""
    a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    if a.size == 0 or b.size == 0:
        return float("nan")
    diff = a[:, None] - b[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / diff.size)


def holm_bonferroni(p_values) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (FWER control), preserving input order."""
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1:
        raise ValueError("p_values must be 1-D")
    m = p.size
    if m == 0:
        return p.copy()
    order = np.argsort(p)
    adjusted = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        candidate = (m - rank) * p[idx]
        running = max(running, candidate)
        adjusted[idx] = min(1.0, running)
    return adjusted


def summarise(values: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> dict[str, float]:
    """Bootstrap CI + sign-flip test + n, for one vector of subject-level values."""
    values = np.asarray(values, dtype=np.float64).ravel()
    ci = bootstrap_ci(values, n_boot=n_boot, seed=seed)
    test = signflip_permutation_test(values, seed=seed)
    return {
        "mean": ci["mean"],
        "ci_lo": ci["lo"],
        "ci_hi": ci["hi"],
        "p_value": test["p_value"],
        "n": ci["n"],
    }
