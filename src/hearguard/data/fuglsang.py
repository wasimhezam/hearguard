"""Loader for the Fuglsang et al. preprocessed AAD dataset (Zenodo 1199011).

Verified format (inspected 18 Dec 2026 on S10_data_preproc.mat):
- MAT v5 file with top-level `data` struct (1x1 cell wrapping a struct).
- `data.eeg` is a (1, 60) cell array; each trial is float64 (3200, 66):
  columns 0:64 are the 64 BioSemi scalp channels (Fp1 ... O2),
  columns 64:66 are EOG channels (EXG1, EXG2) and are EXCLUDED from EEG.
- `data.wavA` (attended) and `data.wavB` (unattended) are (1, 60) cell arrays of
  (3200, 1) float64 envelopes, aligned to the EEG samples.
- Sampling rate is 64 Hz in every stream (`data.fsample.*` = 64): 3200 samples = 50 s.
- `data.event.eeg` holds per-trial event structs (`value` = 1/2 attended speaker).
- Channel labels are in `data.dim.chan.eeg{1}` (66 labels, last two EXG1/EXG2).
No trial boundary markers are needed because the file is already split into trials.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat

RAW_DIR = Path("data/raw/fuglsang")
EXTRACT_DIR = RAW_DIR / "extracted"
DEFAULT_FS = 64.0


@dataclass
class FuglsangSubject:
    subject: str
    fs: float
    channel_names: tuple[str, ...]
    excluded_eog_columns: tuple[int, ...]
    trial_ids: list[int]
    eeg: dict[int, np.ndarray]        # tid -> (64, T) float32, raw preprocessed (unfiltered)
    env: dict[int, np.ndarray]        # tid -> (2, T) float32, 0=wavA (attended), 1=wavB
    event_value: dict[int, int]       # tid -> 1/2 attended speaker code


def _scalar(x) -> float:
    a = np.asarray(x)
    while a.dtype == object and a.size:
        a = np.asarray(a.ravel()[0])
    return float(a.ravel()[0])


def _labels(d: object) -> list[str]:
    chan = d.dim.ravel()[0].chan.ravel()[0]
    raw = chan.eeg[0, 0].ravel()
    out = []
    for x in raw:
        v = np.asarray(x)
        while v.dtype == object and v.size:
            v = np.asarray(v.ravel()[0])
        out.append(str(v.ravel()[0]) if v.size else "")
    return out


def subject_from_filename(path: str | Path) -> str:
    """'S10_data_preproc.mat' -> 'S10'."""
    return Path(path).name.split("_")[0]


def load_fuglsang_mat(path: str | Path) -> FuglsangSubject:
    """Load one S{n}_data_preproc.mat file into numpy arrays."""
    path = Path(path)
    mat = loadmat(str(path), squeeze_me=False, struct_as_record=False)
    d = mat["data"].ravel()[0]

    fs = _scalar(d.fsample.ravel()[0].eeg)
    labels = _labels(d)
    eog_cols = tuple(i for i, name in enumerate(labels) if name.upper().startswith("EXG"))
    eeg_cols = [i for i, name in enumerate(labels) if i not in eog_cols]
    if len(eeg_cols) != 64:
        raise ValueError(f"{path.name}: expected 64 scalp channels, got {len(eeg_cols)} "
                         f"(labels {labels[:4]}...{labels[-4:]})")

    n_trials = int(d.eeg.shape[1])
    eeg: dict[int, np.ndarray] = {}
    env: dict[int, np.ndarray] = {}
    event_value: dict[int, int] = {}
    ev_cell = d.event.ravel()[0].eeg

    for k in range(n_trials):
        arr = np.asarray(d.eeg[0, k], dtype=np.float64)
        att = np.asarray(d.wavA[0, k], dtype=np.float64).ravel()
        una = np.asarray(d.wavB[0, k], dtype=np.float64).ravel()
        if arr.ndim != 2 or arr.shape[1] != len(labels):
            raise ValueError(f"{path.name} trial {k}: unexpected EEG shape {arr.shape}")
        n = min(arr.shape[0], att.size, una.size)
        eeg_k = arr[:n, eeg_cols].T.astype(np.float32)  # (64, n)
        env_k = np.stack([att[:n], una[:n]], axis=0).astype(np.float32)  # (2, n)
        if not (np.isfinite(eeg_k).all() and np.isfinite(env_k).all()):
            raise ValueError(f"{path.name} trial {k}: non-finite values")
        tid = k + 1
        eeg[tid] = eeg_k
        env[tid] = env_k
        try:
            event_value[tid] = int(_scalar(ev_cell[0, k].value))
        except Exception:
            event_value[tid] = -1

    return FuglsangSubject(
        subject=subject_from_filename(path),
        fs=fs,
        channel_names=tuple(labels[i] for i in eeg_cols),
        excluded_eog_columns=eog_cols,
        trial_ids=list(range(1, n_trials + 1)),
        eeg=eeg,
        env=env,
        event_value=event_value,
    )


def list_mat_files(extract_dir: str | Path = EXTRACT_DIR) -> list[Path]:
    files = list(Path(extract_dir).glob("S*_data_preproc.mat"))
    return sorted(files, key=lambda p: subject_sort_key(subject_from_filename(p)))


def subject_sort_key(subject: str) -> int:
    digits = "".join(ch for ch in subject if ch.isdigit())
    return int(digits) if digits else 0
