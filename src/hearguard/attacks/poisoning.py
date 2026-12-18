"""Calibration-set label poisoning (A3), in-silico on fixed public trials.

Poisoning flips the labels of a fraction of calibration trials. It never touches test
trials and never touches internal validation folds used for early stopping.
"""

from __future__ import annotations

import numpy as np


def _chosen(n: int, fraction: float, seed: int) -> np.ndarray:
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction must be in [0,1], got {fraction}")
    k = int(round(fraction * n)) if fraction > 0 else 0
    k = min(k, n)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=k, replace=False)) if k else np.array([], dtype=int)


def poison_labels(y: np.ndarray, fraction: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Flip the binary label of a random `fraction` of trials.

    Returns (poisoned_labels, poisoned_indices).
    """
    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError("y must be 1-D")
    uniq = np.unique(y)
    if not set(uniq.tolist()).issubset({0, 1}):
        raise ValueError("only binary labels {0,1} are supported")
    idx = _chosen(y.size, fraction, seed)
    out = y.copy()
    out[idx] = 1 - out[idx]
    return out, idx


def poison_envelopes(
    env_att: np.ndarray, env_unatt: np.ndarray, fraction: float, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Swap attended and unattended envelopes for a fraction of calibration trials.

    For a trial-level TRF decoder this is label poisoning: the model is fitted as if
    the distractor were attended. Returns (corrupted_att, poisoned_indices).
    """
    env_att = np.asarray(env_att)
    env_unatt = np.asarray(env_unatt)
    if env_att.shape != env_unatt.shape:
        raise ValueError("envelope shapes must match")
    if env_att.ndim != 2:
        raise ValueError("expected (trials, time)")
    idx = _chosen(env_att.shape[0], fraction, seed)
    out = env_att.copy()
    out[idx] = env_unatt[idx]
    return out, idx
