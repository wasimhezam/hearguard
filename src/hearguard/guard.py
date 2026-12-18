"""Lightweight runtime guard: cheap signal features + calibrated anomaly detector.

The guard is a second, independent line of defense. It never edits the EEG and never
changes the decoder: it looks at a single window and at the decoder's own output and
decides whether the window is trustworthy. If not, the controller abstains (holds the
last safe gain setting) instead of switching to a possibly hijacked decision.

Detector training uses source-subject clean data plus synthetic perturbations
(leave-one-attack-family-out during evaluation). The operating threshold is calibrated
only on target-subject clean calibration data, so the clean abstention budget is met
by construction and test attacks never touch the threshold.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BANDS_HZ = ((1.0, 4.0), (4.0, 8.0), (8.0, 13.0))
FEATURE_NAMES = (
    "log_band_1_4",
    "log_band_4_8",
    "log_band_8_13",
    "spectral_flatness",
    "log_rms",
    "kurtosis",
    "log_max_abs",
    "logdet_cov",
    "model_disagreement",
    "decision_margin",
    "decision_entropy",
    "temporal_cv",
)


def _binary_entropy(p: float) -> float:
    p = float(np.clip(p, 1e-6, 1 - 1e-6))
    return float(-(p * np.log(p) + (1 - p) * np.log(1 - p)) / np.log(2))


def extract_guard_features(
    eeg: np.ndarray,
    fs: float,
    decision_scores: np.ndarray | None = None,
    second_model_scores: np.ndarray | None = None,
    n_chunks: int = 4,
) -> dict[str, float]:
    """Compute the cheap guard feature vector for one window (channels, time).

    `decision_scores` are two class scores (e.g. correlations or logits) from the
    primary decoder; `second_model_scores` optionally from an independent model.
    Missing decision scores produce neutral feature values (0 / 1 / uniform), which is
    also what happens when a decoder has no competing candidate.
    """
    x = np.asarray(eeg, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"expected (channels, time), got {tuple(x.shape)}")
    n_ch, n_t = x.shape
    if n_t < 8:
        raise ValueError("window too short for guard features")

    nperseg = int(min(n_t, max(32, round(2.0 * fs))))
    freqs, psd = welch(x, fs=fs, nperseg=nperseg, axis=-1)
    psd_mean = psd.mean(axis=0) + 1e-18

    feats: dict[str, float] = {}
    for (lo, hi), name in zip(BANDS_HZ, FEATURE_NAMES[:3]):
        m = (freqs >= lo) & (freqs < hi)
        if not m.any():
            feats[name] = 0.0
        else:
            power = float(np.trapezoid(psd_mean[m], freqs[m]))
            feats[name] = float(np.log1p(max(power, 0.0)))

    feats["spectral_flatness"] = float(
        np.exp(np.mean(np.log(psd_mean))) / np.mean(psd_mean)
    )
    rms = float(np.sqrt(np.mean(x * x)))
    feats["log_rms"] = float(np.log(rms + 1e-12))
    feats["kurtosis"] = float(np.mean(stats.kurtosis(x, axis=-1, fisher=True)))
    feats["log_max_abs"] = float(np.log(np.max(np.abs(x)) + 1e-12))

    cov = np.cov(x) if n_ch > 1 else np.array([[np.var(x)]])
    cov = np.atleast_2d(cov) + 1e-8 * np.eye(n_ch)
    sign, logdet = np.linalg.slogdet(cov)
    feats["logdet_cov"] = float(logdet if sign > 0 else 0.0)

    # Decision-derived features: use whichever scores were supplied.
    if decision_scores is not None:
        s = np.asarray(decision_scores, dtype=np.float64).ravel()
        if s.size >= 2:
            gap = float(s[0] - s[1])
            # Softmax-compatible normalisation; inputs may be correlations or logits.
            z = s - s.max()
            p = np.exp(z)
            p = p / p.sum()
            feats["decision_margin"] = float(abs(gap))
            feats["decision_entropy"] = _binary_entropy(float(p[0]))
        else:
            feats["decision_margin"] = 0.0
            feats["decision_entropy"] = 1.0
    else:
        feats["decision_margin"] = 0.0
        feats["decision_entropy"] = 1.0

    if decision_scores is not None and second_model_scores is not None:
        d1 = int(np.argmax(np.asarray(decision_scores).ravel()))
        d2 = int(np.argmax(np.asarray(second_model_scores).ravel()))
        feats["model_disagreement"] = float(d1 != d2)
    else:
        feats["model_disagreement"] = 0.0

    # Temporal consistency: coefficient of variation of chunk RMS values.
    k = int(min(n_chunks, max(2, n_t // max(8, int(0.25 * fs)))))
    chunks = np.array_split(x, k, axis=-1)
    chunk_rms = np.array([np.sqrt(np.mean(c * c)) for c in chunks])
    feats["temporal_cv"] = float(chunk_rms.std() / (chunk_rms.mean() + 1e-12))

    return feats


def features_to_vector(features: dict[str, float] | list[dict[str, float]]) -> np.ndarray:
    if isinstance(features, dict):
        return np.array([features[k] for k in FEATURE_NAMES], dtype=np.float64)
    return np.stack([features_to_vector(f) for f in features], axis=0)


class RuntimeGuard:
    """Standardised logistic anomaly detector with clean-calibrated threshold."""

    def __init__(self, C: float = 1.0, max_iter: int = 2000, seed: int = 0) -> None:
        self.pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(alpha=1.0 / C, max_iter=max_iter,
                                           class_weight="balanced", random_state=seed)),
            ]
        )
        self.threshold: float | None = None
        self.calibration_abstention: float | None = None

    def fit(self, features: np.ndarray, anomaly: np.ndarray) -> "RuntimeGuard":
        X = np.asarray(features, dtype=np.float64)
        y = np.asarray(anomaly, dtype=int).ravel()
        if X.ndim != 2 or X.shape[0] != y.size:
            raise ValueError("features must be (n, n_features) matching anomaly labels")
        if np.unique(y).size < 2:
            raise ValueError("need both clean and anomalous examples to fit the guard")
        self.pipeline.fit(X, y)
        return self

    def anomaly_score(self, features: np.ndarray) -> np.ndarray:
        X = np.asarray(features, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return self.pipeline.predict_proba(X)[:, 1]

    def calibrate(self, clean_features: np.ndarray, max_clean_abstention: float = 0.15) -> float:
        """Set the flag threshold from target-subject clean features only."""
        if not 0.0 <= max_clean_abstention <= 1.0:
            raise ValueError("max_clean_abstention must be in [0,1]")
        scores = self.anomaly_score(clean_features)
        # Keep at most this fraction of clean windows above the threshold.
        self.threshold = float(np.quantile(scores, 1.0 - max_clean_abstention, method="higher"))
        self.calibration_abstention = float(np.mean(scores > self.threshold))
        return self.threshold

    def flags(self, features: np.ndarray) -> np.ndarray:
        """Boolean mask: True where the guard abstains (flags the window)."""
        if self.threshold is None:
            raise RuntimeError("call calibrate() before flags()")
        return self.anomaly_score(features) > self.threshold

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(
                {"pipeline": self.pipeline, "threshold": self.threshold,
                 "calibration_abstention": self.calibration_abstention},
                f,
            )

    @classmethod
    def load(cls, path: str | Path) -> "RuntimeGuard":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        guard = cls()
        guard.pipeline = obj["pipeline"]
        guard.threshold = obj["threshold"]
        guard.calibration_abstention = obj["calibration_abstention"]
        return guard
