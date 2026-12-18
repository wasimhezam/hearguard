"""Reader for cached dataset arrays produced by the dataset cache builders.

Directory layout (shared by Imperial and Fuglsang builders):

    <processed>/trials/<subject>.npz
        eeg_<tid:02d> : (C, T) float32 filtered EEG for one trial
        env_<tid:02d> : (K, T) float32 envelopes aligned to EEG (candidate 0 attended)
    <processed>/windows/win<window>s/<subject>.npz
        x, y, env, trial, starts  (see hearguard.data.windows.WindowedAAD)

Trial ids in the window archive are the integer ids parsed from the key suffixes.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from hearguard.data.windows import WindowedAAD

_KEY = re.compile(r"^(eeg|env)_(\d+)$")


def available_subjects(processed_root: str | Path, window_s: float) -> list[str]:
    wdir = Path(processed_root) / "windows" / f"win{window_s:g}s"
    return sorted(p.stem for p in wdir.glob("*.npz"))


def window_cache_path(processed_root: str | Path, window_s: float, subject: str) -> Path:
    return Path(processed_root) / "windows" / f"win{window_s:g}s" / f"{subject}.npz"


def trial_cache_path(processed_root: str | Path, subject: str) -> Path:
    return Path(processed_root) / "trials" / f"{subject}.npz"


def load_window_cache(path_or_root, window_s: float | None = None, subject: str | None = None) -> WindowedAAD:
    """Load a WindowedAAD archive.

    Accepts either a direct path to an `.npz` file or (processed_root, window_s, subject).
    """
    if window_s is not None and subject is not None:
        path = window_cache_path(path_or_root, window_s, subject)
    else:
        path = Path(path_or_root)
    with np.load(path) as d:
        return WindowedAAD(
            x=d["x"], y=d["y"], env=d["env"], trial=d["trial"], starts=d["starts"]
        )


def load_trial_cache(processed_root: str | Path, subject: str) -> tuple[list[int], dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Load cached filtered trials.

    Returns (trial_ids, eeg_by_trial, env_by_trial) with eeg (C,T), env (K,T).
    """
    path = trial_cache_path(processed_root, subject)
    eeg: dict[int, np.ndarray] = {}
    env: dict[int, np.ndarray] = {}
    with np.load(path) as d:
        for key in d.files:
            m = _KEY.match(key)
            if not m:
                continue
            kind, tid = m.group(1), int(m.group(2))
            if kind == "eeg":
                eeg[tid] = d[key]
            else:
                env[tid] = d[key]
    ids = sorted(set(eeg) & set(env))
    if not ids:
        raise ValueError(f"no trials found in {path}")
    missing = sorted(set(eeg) ^ set(env))
    if missing:
        raise ValueError(f"mismatched eeg/env trial keys in {path}: {missing}")
    return ids, eeg, env
