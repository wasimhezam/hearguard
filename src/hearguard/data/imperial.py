"""Loader, envelope extraction and windowing for the Imperial ear-EEG dataset.

Verified structure (18 Dec 2026):
- `eeg_data.h5`: /channels = [left_ear, right_ear], /fs = b'256',
  /eeg/sub-XXX/trial_YY float64 (2, n_samples); 19 subjects x 16 trials, one empty
  trial (sub-002/trial_01); values are standardized per trial (arbitrary units).
- `audio/trial_XX_attended.wav` and `trial_XX_ignored.wav`: mono float32 44.1 kHz,
  onset-aligned with EEG. Candidate 0 is the attended stream, candidate 1 ignored;
  evaluation windows randomize candidate order with a fixed seed (labels balanced).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np
from scipy.io import wavfile

from hearguard.data.windows import WindowedAAD, build_windowed_dataset
from hearguard.signal import bandpass_filter, resample_to

DEFAULT_ROOT = Path("data/raw/imperial/extracted")
DEFAULT_CACHE = Path("data/processed/imperial")
TRIAL_IDS = tuple(range(1, 17))
ENVELOPE_BAND_HZ = (0.5, 8.0)
ENVELOPE_POWER = 0.3


@dataclass
class ImperialData:
    fs: float
    channels: tuple[str, ...]
    eeg: dict[str, dict[int, np.ndarray]]   # subject -> trial id -> (2, n) float32
    env: dict[int, np.ndarray]              # trial id -> (2, n) float32; 0=attended,1=ignored

    def subjects(self) -> list[str]:
        return sorted(self.eeg)

    def available_trials(self, subject: str) -> list[int]:
        return sorted(self.eeg[subject])

    def n_empty_slots(self) -> int:
        return 19 * 16 - sum(len(v) for v in self.eeg.values())


def load_hdf5_trials(
    h5_path: str | Path,
) -> tuple[tuple[str, ...], float, dict[str, dict[int, np.ndarray]]]:
    """Read all non-empty trials from eeg_data.h5 into float32 arrays."""
    channels: tuple[str, ...] = ()
    fs = float("nan")
    eeg: dict[str, dict[int, np.ndarray]] = {}
    with h5py.File(h5_path, "r") as f:
        raw_channels = f["channels"][()]
        channels = tuple(
            c.decode() if isinstance(c, (bytes, np.bytes_)) else str(c) for c in raw_channels
        )
        raw_fs = f["fs"][()]
        fs = float(raw_fs.decode() if isinstance(raw_fs, (bytes, np.bytes_)) else raw_fs)
        for subj in sorted(f["eeg"].keys()):
            eeg[subj] = {}
            for tname in sorted(f["eeg"][subj].keys()):
                arr = f["eeg"][subj][tname][()]
                if arr.ndim != 2 or arr.shape[0] != len(channels) or arr.shape[-1] == 0:
                    continue  # empty trial slot (sub-002/trial_01)
                if not np.isfinite(arr).all():
                    raise ValueError(f"non-finite values in {subj}/{tname}")
                trial_id = int(tname.split("_")[-1])
                eeg[subj][trial_id] = arr.astype(np.float32)
    return channels, fs, eeg


def audio_envelope(
    wav_path: str | Path,
    fs_eeg: float = 256.0,
    power: float = ENVELOPE_POWER,
    band_hz: tuple[float, float] = ENVELOPE_BAND_HZ,
) -> np.ndarray:
    """Hilbert envelope, power-law compressed, resampled to EEG rate, band-passed."""
    sr, x = wavfile.read(str(wav_path))
    x = np.asarray(x)
    if x.ndim > 1:
        x = x.mean(axis=1)
    x = x.astype(np.float64)
    if not np.isfinite(x).all():
        raise ValueError(f"non-finite audio in {wav_path}")
    from scipy.signal import hilbert

    env = np.abs(hilbert(x))
    env = np.maximum(env, 0.0) ** power
    env = resample_to(env, float(sr), float(fs_eeg))
    env = bandpass_filter(env, float(fs_eeg), band_hz[0], band_hz[1])
    return env.astype(np.float32)


def load_envelopes(
    audio_dir: str | Path,
    trial_len: dict[int, int],
    fs_eeg: float = 256.0,
    cache_dir: str | Path | None = None,
    power: float = ENVELOPE_POWER,
    band_hz: tuple[float, float] = ENVELOPE_BAND_HZ,
) -> dict[int, np.ndarray]:
    """Load or compute aligned envelope pairs (candidate 0=attended, 1=ignored)."""
    audio_dir = Path(audio_dir)
    cache = Path(cache_dir) if cache_dir is not None else None
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
    out: dict[int, np.ndarray] = {}
    for tid in sorted(trial_len):
        n_eeg = int(trial_len[tid])
        envs = []
        for role in ("attended", "ignored"):
            fname = f"trial_{tid:02d}_{role}.wav"
            cached = (cache / f"trial_{tid:02d}_{role}.npy") if cache is not None else None
            if cached is not None and cached.is_file():
                env = np.load(cached)
            else:
                env = audio_envelope(
                    audio_dir / fname, fs_eeg=fs_eeg, power=power, band_hz=band_hz
                )
                if cached is not None:
                    np.save(cached, env)
            if abs(env.size - n_eeg) > max(16, int(0.005 * n_eeg)):
                raise ValueError(
                    f"envelope/EEG length mismatch for {fname}: {env.size} vs {n_eeg}"
                )
            m = min(env.size, n_eeg)
            envs.append(env[:m])
        out[tid] = np.stack(envs, axis=0).astype(np.float32)
    return out


def load_imperial(
    root: str | Path = DEFAULT_ROOT,
    cache_dir: str | Path | None = DEFAULT_CACHE,
) -> ImperialData:
    """Load the extracted dataset, aligning envelopes to each trial's EEG length."""
    root = Path(root)
    channels, fs, eeg = load_hdf5_trials(root / "eeg_data.h5")
    trial_len: dict[int, int] = {}
    for subj, trials in eeg.items():
        for tid, arr in trials.items():
            if tid in trial_len:
                if trial_len[tid] != arr.shape[-1]:
                    raise ValueError(f"inconsistent EEG length for trial {tid}")
            else:
                trial_len[tid] = arr.shape[-1]
    env = load_envelopes(root / "audio", trial_len, fs_eeg=fs, cache_dir=cache_dir)
    # Trim each trial's envelope to the exact EEG length (differences are <= a few samples).
    for tid, arr in list(env.items()):
        n = trial_len[tid]
        if arr.shape[-1] != n:
            env[tid] = arr[:, :n]
    return ImperialData(fs=fs, channels=channels, eeg=eeg, env=env)


def filter_eeg_trial(
    eeg: np.ndarray, fs: float, band_hz: tuple[float, float] = (0.5, 8.0)
) -> np.ndarray:
    """Zero-phase Butterworth band-pass applied to the continuous trial before windows."""
    return bandpass_filter(eeg, fs, band_hz[0], band_hz[1]).astype(np.float32)


def windows_for_subject(
    data: ImperialData,
    subject: str,
    window_s: float = 2.0,
    hop_s: float | None = None,
    seed: int = 0,
    eeg_band_hz: tuple[float, float] = (0.5, 8.0),
) -> WindowedAAD:
    """Build aligned windows for one subject, with per-window candidate-order randomization.

    Candidate 0 in the loader is always attended, so windows are permuted with a fixed
    seed: each window's two candidate envelopes are swapped with probability 0.5 and
    `y` is set to the index of the attended candidate after the swap.
    """
    trials = data.available_trials(subject)
    eeg_list, env_list = [], []
    for tid in trials:
        arr = filter_eeg_trial(data.eeg[subject][tid], data.fs, eeg_band_hz)
        env = data.env[tid]
        n = min(arr.shape[-1], env.shape[-1])
        eeg_list.append(arr[:, :n])
        env_list.append(env[:, :n])
    ds = build_windowed_dataset(
        eeg_list, env_list, np.zeros(len(trials), dtype=np.int64),
        fs=data.fs, window_s=window_s, hop_s=hop_s, trial_ids=np.array(trials),
    )
    rng = np.random.default_rng(seed)
    swapped = rng.random(len(ds)) < 0.5
    env = ds.env.copy()
    env[swapped] = env[swapped][:, ::-1, :]
    y = np.where(swapped, 1, 0).astype(np.int64)
    return WindowedAAD(x=ds.x, y=y, env=env, trial=ds.trial, starts=ds.starts)


def save_windows(ds: WindowedAAD, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, x=ds.x, y=ds.y, env=ds.env, trial=ds.trial, starts=ds.starts)
    return path


def load_windows(path: str | Path) -> WindowedAAD:
    with np.load(path) as d:
        return WindowedAAD(
            x=d["x"], y=d["y"], env=d["env"], trial=d["trial"], starts=d["starts"]
        )
