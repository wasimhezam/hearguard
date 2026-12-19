"""Trial-to-window alignment for AAD evaluation.

A window is a slice shared by EEG and each candidate speech envelope, so that a
decoder decision and a guard feature refer to exactly the same time span. Windows are
non-overlapping by default (hop = window).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hearguard.signal import window_signal


@dataclass
class WindowedAAD:
    """Flat window dataset ready for decoders, attacks and guards.

    Attributes
    ----------
    x : (N, C, W) float32 EEG windows (band-passed, analysis units unchanged).
    y : (N,) int64 attended candidate index in {0..K-1}.
    env : (N, K, W) float32 candidate envelopes aligned to each window.
    trial : (N,) int64 source trial id (for trial-level aggregation / clustering).
    starts : (N,) int64 window start sample within its trial.
    """

    x: np.ndarray
    y: np.ndarray
    env: np.ndarray
    trial: np.ndarray
    starts: np.ndarray

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def subset(self, mask_or_idx) -> "WindowedAAD":
        idx = np.asarray(mask_or_idx)
        if idx.dtype == bool:
            idx = np.flatnonzero(idx)
        return WindowedAAD(
            x=self.x[idx], y=self.y[idx], env=self.env[idx],
            trial=self.trial[idx], starts=self.starts[idx],
        )

    def trial_mask(self, trial_ids) -> np.ndarray:
        return np.isin(self.trial, np.asarray(trial_ids))


def windows_for_trial(
    eeg_trial: np.ndarray,
    env_candidates: np.ndarray,
    label: int,
    fs: float,
    window_s: float,
    hop_s: float | None = None,
    min_valid_fraction: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice one trial into aligned EEG/envelope windows.

    eeg_trial: (C, T); env_candidates: (K, T) at the same rate and length.
    Returns (x_windows (n,C,W), env_windows (n,K,W), starts (n,)).
    Windows with NaN/Inf in relevant samples or an all-zero envelope are dropped.
    """
    eeg_trial = np.asarray(eeg_trial, dtype=np.float32)
    env_candidates = np.asarray(env_candidates, dtype=np.float32)
    if eeg_trial.ndim != 2 or env_candidates.ndim != 2:
        raise ValueError("expected eeg (C,T) and envelopes (K,T)")
    if eeg_trial.shape[-1] != env_candidates.shape[-1]:
        raise ValueError(
            f"EEG length {eeg_trial.shape[-1]} != envelope length {env_candidates.shape[-1]}"
        )
    if not (0 <= int(label) < env_candidates.shape[0]):
        raise ValueError("label out of range for candidate envelopes")

    xw, starts = window_signal(eeg_trial, fs, window_s, hop_s)
    if xw.shape[0] == 0:
        return xw.astype(np.float32), np.empty((0, env_candidates.shape[0], xw.shape[-1]), np.float32), starts
    w = xw.shape[-1]
    envw = np.stack(
        [env_candidates[:, s : s + w] for s in starts], axis=0
    )  # (n_win, K, w)

    keep = np.ones(xw.shape[0], dtype=bool)
    if min_valid_fraction < 1.0:
        valid_a = np.isfinite(xw).mean(axis=(1, 2)) >= min_valid_fraction
        valid_e = np.isfinite(envw).mean(axis=(1, 2)) >= min_valid_fraction
        keep = valid_a & valid_e
    else:
        keep = np.isfinite(xw).all(axis=(1, 2)) & np.isfinite(envw).all(axis=(1, 2))
    # A silent attended/distractor window has an undefined correlation decision.
    env_energy = np.abs(envw).mean(axis=(1, 2))
    keep &= env_energy > 1e-8

    return xw[keep].astype(np.float32), envw[keep].astype(np.float32), starts[keep]


def build_windowed_dataset(
    eeg_trials,
    envelopes,
    labels: np.ndarray,
    fs: float,
    window_s: float,
    hop_s: float | None = None,
    trial_ids: np.ndarray | None = None,
) -> WindowedAAD:
    """Build a flat WindowedAAD over all trials.

    eeg_trials: sequence of (C, T_i) arrays (lengths may differ);
    envelopes: sequence of (K, T_i) arrays; labels: (n_trials,).
    """
    labels = np.asarray(labels)
    n_trials = len(labels)
    if len(eeg_trials) != n_trials or len(envelopes) != n_trials:
        raise ValueError("trial counts differ")
    if trial_ids is not None and len(trial_ids) != n_trials:
        raise ValueError("trial_ids length mismatch")

    xs, envs, ys, trials, starts = [], [], [], [], []
    for i in range(n_trials):
        eeg_trial = np.asarray(eeg_trials[i], dtype=np.float32)
        env_trial = np.asarray(envelopes[i], dtype=np.float32)
        if eeg_trial.ndim != 2 or env_trial.ndim != 2:
            raise ValueError("expected each eeg (C,T) and envelope (K,T)")
        xw, ew, sw = windows_for_trial(
            eeg_trial, env_trial, int(labels[i]), fs, window_s, hop_s
        )
        if xw.shape[0] == 0:
            continue
        xs.append(xw)
        envs.append(ew)
        ys.append(np.full(xw.shape[0], int(labels[i]), dtype=np.int64))
        trials.append(
            np.full(xw.shape[0], i if trial_ids is None else int(trial_ids[i]), dtype=np.int64)
        )
        starts.append(sw.astype(np.int64))

    if not xs:
        raise ValueError("no valid windows produced (check signal length and NaNs)")
    return WindowedAAD(
        x=np.concatenate(xs, axis=0),
        y=np.concatenate(ys, axis=0),
        env=np.concatenate(envs, axis=0),
        trial=np.concatenate(trials, axis=0),
        starts=np.concatenate(starts, axis=0),
    )


def build_aligned_windows(
    eeg_trials,
    env_trials,
    fs: float,
    window_s: float,
    hop_s: float | None = None,
    trial_ids: np.ndarray | None = None,
    seed: int = 0,
) -> WindowedAAD:
    """Build windows for a two-candidate AAD task with randomized candidate order.

    `eeg_trials`: sequence of (C, T_i); `env_trials`: sequence of (2, T_i) with candidate 0
    attended and candidate 1 ignored. For each window the two candidates are swapped with
    probability 0.5 using a deterministic RNG seeded with `seed`, and `y` is set to the
    post-swap index of the attended candidate. Decisions are scored against `y`.
    """
    n = len(env_trials)
    if n == 0:
        raise ValueError("no trials given")
    hid = np.zeros(n, dtype=np.int64) if trial_ids is None else np.asarray(trial_ids)
    ds = build_windowed_dataset(
        eeg_trials, env_trials, np.zeros(n, dtype=np.int64),
        fs=fs, window_s=window_s, hop_s=hop_s, trial_ids=hid,
    )
    if ds.env.shape[1] != 2:
        raise ValueError(f"expected 2 candidate envelopes, got {ds.env.shape[1]}")
    rng = np.random.default_rng(seed)
    swapped = rng.random(len(ds)) < 0.5
    env = ds.env.copy()
    env[swapped] = env[swapped][:, ::-1, :]
    y = np.where(swapped, 1, 0).astype(np.int64)
    return WindowedAAD(x=ds.x, y=y, env=env, trial=ds.trial, starts=ds.starts)


def save_windows(ds: WindowedAAD, path: str | Path) -> Path:
    """Save a WindowedAAD archive (x, y, env, trial, starts) as .npz."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, x=ds.x, y=ds.y, env=ds.env, trial=ds.trial, starts=ds.starts)
    return path


def load_windows(path: str | Path) -> WindowedAAD:
    """Load a WindowedAAD archive saved by `save_windows`."""
    with np.load(path) as d:
        return WindowedAAD(
            x=d["x"], y=d["y"], env=d["env"], trial=d["trial"], starts=d["starts"]
        )
