"""Evaluation metrics for AAD accuracy, attack success and defense trade-offs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError("shape mismatch")
    return float(np.mean(y_true == y_pred)) if y_true.size else float("nan")


def clean_correct_mask(y_true: np.ndarray, clean_pred: np.ndarray) -> np.ndarray:
    return np.asarray(y_true) == np.asarray(clean_pred)


def flip_rate(
    clean_pred: np.ndarray, attacked_pred: np.ndarray, mask: np.ndarray | None = None
) -> float:
    """Fraction of decisions that change under attack (optionally only on `mask`)."""
    clean_pred, attacked_pred = np.asarray(clean_pred), np.asarray(attacked_pred)
    changed = clean_pred != attacked_pred
    if mask is not None:
        changed = changed[np.asarray(mask, dtype=bool)]
    return float(np.mean(changed)) if changed.size else float("nan")


def targeted_rate(
    attacked_pred: np.ndarray, target_label: int | np.ndarray, mask: np.ndarray | None = None
) -> float:
    hit = np.asarray(attacked_pred) == target_label
    if mask is not None:
        hit = hit[np.asarray(mask, dtype=bool)]
    return float(np.mean(hit)) if hit.size else float("nan")


def excess_flip_rate(
    attacked_pred: np.ndarray,
    random_pred: np.ndarray,
    clean_pred: np.ndarray,
    mask: np.ndarray | None = None,
) -> float:
    """Attack flip rate minus matched-random-noise flip rate on the same windows."""
    return flip_rate(clean_pred, attacked_pred, mask) - flip_rate(clean_pred, random_pred, mask)


def selective_accuracy(
    y_true: np.ndarray, y_pred: np.ndarray, accepted: np.ndarray
) -> tuple[float, float]:
    """Return (selective accuracy among accepted, coverage). Abstentions excluded."""
    accepted = np.asarray(accepted, dtype=bool)
    if accepted.size != np.asarray(y_true).size:
        raise ValueError("accepted mask shape mismatch")
    coverage = float(np.mean(accepted)) if accepted.size else float("nan")
    if not accepted.any():
        return float("nan"), coverage
    return accuracy(np.asarray(y_true)[accepted], np.asarray(y_pred)[accepted]), coverage


def bootstrap_ci(
    values: np.ndarray,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    rng: np.random.Generator | None = None,
) -> tuple[float, float, float]:
    """Percentile bootstrap CI for the mean of `values` (e.g., per-subject effects)."""
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = rng or np.random.default_rng(0)
    idx = rng.integers(0, values.size, size=(n_boot, values.size))
    means = values[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(values.mean()), float(lo), float(hi)


@dataclass(frozen=True)
class DefenseSummary:
    clean_accuracy: float
    attacked_accuracy: float
    guarded_accuracy: float
    attack_success_rate: float
    guarded_attack_success_rate: float
    clean_abstention_rate: float
    added_latency_ms_median: float

    @property
    def relative_asr_reduction(self) -> float:
        if self.attack_success_rate <= 0:
            return float("nan")
        return 1.0 - self.guarded_attack_success_rate / self.attack_success_rate

    @property
    def clean_accuracy_drop(self) -> float:
        return self.clean_accuracy - self.guarded_accuracy
