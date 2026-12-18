"""Signal-processing primitives used across data, attacks and evaluation.

All functions are deterministic, CPU-only, and operate on numpy arrays. Nothing here
assumes a particular dataset structure. Units are the caller's responsibility; PSR is
scale-free (a ratio), so it is safe across EEG units.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal


def bandpass_filter(
    x: np.ndarray, fs: float, low: float, high: float, order: int = 4, axis: int = -1
) -> np.ndarray:
    """Zero-phase Butterworth band-pass along `axis` (default: time)."""
    x = np.asarray(x, dtype=np.float64)
    if not (0 < low < high < fs / 2):
        raise ValueError(f"need 0 < low < high < fs/2, got low={low}, high={high}, fs={fs}")
    sos = signal.butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x, axis=axis)


def notch_filter(
    x: np.ndarray, fs: float, freq: float, q: float = 30.0, axis: int = -1
) -> np.ndarray:
    """Zero-phase IIR notch along `axis`."""
    x = np.asarray(x, dtype=np.float64)
    b, a = signal.iirnotch(freq, q, fs=fs)
    return signal.filtfilt(b, a, x, axis=axis)


def speech_envelope(
    audio: np.ndarray,
    fs: float,
    method: str = "hilbert",
    power: float = 0.3,
    lowpass_hz: float | None = 8.0,
    order: int = 4,
) -> np.ndarray:
    """Extract a slow speech envelope at the audio sampling rate.

    method="hilbert": |analytic signal|, then optional power-law compression and
    low-pass. method="power": moving RMS-like power envelope. The output has the same
    length as the input (along the last axis).
    """
    a = np.asarray(audio, dtype=np.float64)
    if a.ndim == 2 and a.shape[0] < a.shape[1]:
        # be forgiving: treat (samples, channels) as time-major
        a = a.T
    if method == "hilbert":
        env = np.abs(signal.hilbert(a, axis=-1))
    elif method == "power":
        env = a**2
    else:
        raise ValueError(f"unknown envelope method: {method}")
    if power != 1.0:
        env = np.maximum(env, 0.0) ** power
    if lowpass_hz is not None:
        sos = signal.butter(order, lowpass_hz, btype="lowpass", fs=fs, output="sos")
        env = signal.sosfiltfilt(sos, env, axis=-1)
    return env


def resample_to(x: np.ndarray, fs_in: float, fs_out: float, axis: int = -1) -> np.ndarray:
    """Polyphase resampling with a rational approximation of fs_out/fs_in."""
    if abs(fs_in - fs_out) < 1e-9:
        return np.asarray(x)
    from fractions import Fraction

    frac = Fraction(fs_out / fs_in).limit_denominator(10_000)
    return signal.resample_poly(x, frac.numerator, frac.denominator, axis=axis)


def window_signal(
    x: np.ndarray, fs: float, window_s: float, hop_s: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Split time along the last axis into windows.

    Returns (windows, start_samples) where windows has shape (n_windows, ...,
    window_samples). Non-overlapping by default (hop = window).
    """
    x = np.asarray(x)
    n_win = int(round(window_s * fs))
    hop = int(round((hop_s if hop_s is not None else window_s) * fs))
    if n_win <= 0 or hop <= 0:
        raise ValueError("window_s and hop_s must be positive")
    n = x.shape[-1]
    starts = np.arange(0, max(n - n_win + 1, 0), hop, dtype=int)
    if starts.size == 0:
        return np.empty((0, *x.shape[:-1], n_win), dtype=x.dtype), starts
    wins = np.stack([x[..., s : s + n_win] for s in starts], axis=0)
    return wins, starts


def rms(x: np.ndarray, axis: int | None = None) -> np.ndarray:
    """Root-mean-square."""
    return np.sqrt(np.mean(np.square(np.asarray(x, dtype=np.float64)), axis=axis))


def psr_db(delta: np.ndarray, clean: np.ndarray) -> float:
    """Perturbation-to-signal ratio in dB: 20 log10(RMS(delta)/RMS(clean))."""
    r_d, r_c = float(rms(delta)), float(rms(clean))
    if r_c <= 0:
        raise ValueError("clean signal has zero RMS")
    if r_d == 0:
        return -np.inf
    return 20.0 * np.log10(r_d / r_c)


def scale_to_psr(delta: np.ndarray, clean: np.ndarray, target_db: float) -> np.ndarray:
    """Scale `delta` so that psr_db(scaled, clean) == target_db."""
    r_d, r_c = float(rms(delta)), float(rms(clean))
    if r_d <= 0:
        raise ValueError("delta has zero RMS; cannot scale")
    target_r = r_c * 10.0 ** (target_db / 20.0)
    return np.asarray(delta, dtype=np.float64) * (target_r / r_d)


@dataclass(frozen=True)
class PerturbationBudget:
    """A band-limited PSR budget."""

    psr_db: float
    band_hz: tuple[float, float]

    def apply(
        self, delta: np.ndarray, clean: np.ndarray, fs: float
    ) -> np.ndarray:
        d = bandpass_filter(delta, fs, self.band_hz[0], self.band_hz[1])
        return scale_to_psr(d, clean, self.psr_db)


def matched_random_noise(
    clean: np.ndarray, fs: float, budget: PerturbationBudget, rng: np.random.Generator
) -> np.ndarray:
    """Gaussian noise, band-limited and scaled to the same PSR as a real attack."""
    noise = rng.standard_normal(np.asarray(clean).shape)
    return budget.apply(noise, clean, fs)
