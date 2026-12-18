"""Band-limited PGD evasion, universal perturbations and matched noise controls.

The perturbation is represented in the raw EEG space. After every step it is
band-limited with a fixed linear-phase FIR filter and rescaled per trial so that the
perturbation-to-signal ratio equals the requested budget in dB:

    PSR_dB = 20 log10( RMS(delta) / RMS(clean) ).

Because the projection is exact, "budget" always means the measured PSR, not a step
size. The same FIR operator defines the matched random-noise control so that attack
and control occupy the identical frequency band and budget.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from scipy import signal


@dataclass(frozen=True)
class AttackBudget:
    """Band-limited perturbation budget."""

    psr_db: float
    band_hz: tuple[float, float] = (1.0, 8.0)

    def eps_rms(self, clean: torch.Tensor) -> torch.Tensor:
        """Target perturbation RMS per trial: (N,1,1)."""
        return _rms(clean) * (10.0 ** (self.psr_db / 20.0))


def _rms(x: torch.Tensor, dim=(-2, -1), keepdim: bool = True) -> torch.Tensor:
    return torch.sqrt(torch.mean(x * x, dim=dim, keepdim=keepdim) + 1e-12)


def _taps(fs: float, low: float, high: float, numtaps: int) -> np.ndarray:
    if not (0 < low < high < fs / 2):
        raise ValueError(f"bad band ({low}, {high}) for fs={fs}")
    return signal.firwin(numtaps, [low, high], pass_zero=False, fs=fs).astype(np.float64)


@lru_cache(maxsize=32)
def _kernel(fs: float, low: float, high: float, numtaps: int) -> torch.Tensor:
    return torch.tensor(_taps(fs, low, high, numtaps), dtype=torch.float32).view(1, 1, -1)


def make_band_limiter(fs: float, band_hz: tuple[float, float], numtaps: int | None = None):
    """Return a callable applying a linear-phase FIR band-pass along time.

    Accepts (C, T) or (N, C, T); returns the same shape. Both this operator and the
    matched-noise control use it, so the effective band is identical.
    """
    low, high = band_hz
    taps_n = numtaps or (int(round(fs)) | 1)
    if taps_n > 255:
        taps_n = 255
    kernel = _kernel(float(fs), float(low), float(high), int(taps_n))
    pad = (taps_n - 1) // 2

    def bandlimit(x: torch.Tensor) -> torch.Tensor:
        single = x.ndim == 2
        if single:
            x = x.unsqueeze(0)
        if x.ndim != 3:
            raise ValueError("expected (C,T) or (N,C,T)")
        n, c, t = x.shape
        if t <= pad:
            raise ValueError(f"window too short ({t}) for band-limiter padding ({pad})")
        xp = F.pad(x.reshape(n * c, 1, t), (pad, pad), mode="reflect")
        out = F.conv1d(xp, kernel).reshape(n, c, t)
        return out[0] if single else out

    bandlimit.pad = pad  # type: ignore[attr-defined]
    bandlimit.numtaps = taps_n  # type: ignore[attr-defined]
    return bandlimit


def project(
    delta: torch.Tensor, clean: torch.Tensor, budget: AttackBudget, bandlimit
) -> torch.Tensor:
    """Band-limit `delta` and rescale each trial to exactly the budget PSR."""
    d = bandlimit(delta)
    eps = budget.eps_rms(clean)
    r = _rms(d)
    return d * (eps / r.clamp_min(1e-12))


def initial_delta(
    clean: torch.Tensor, budget: AttackBudget, bandlimit, generator: torch.Generator | None
) -> torch.Tensor:
    noise = torch.randn(clean.shape, generator=generator, dtype=clean.dtype)
    return project(noise, clean, budget, bandlimit)


def pgd_attack(
    objective,
    x: torch.Tensor,
    fs: float,
    budget: AttackBudget,
    steps: int = 40,
    step_scale: float = 2.5,
    random_start: bool = True,
    restarts: int = 1,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict]:
    """Maximise `objective(x_adv)` under the PSR budget.

    `objective` maps a batch (N,C,T) to (N,) scalars to maximise (e.g. the negative
    attended-unattended margin, or the cross-entropy of the wrong class).
    Returns (x_adv, info) where `info` records the exact measured PSR and objective.
    """
    x = x.detach().to(torch.float32)
    if x.ndim != 3:
        raise ValueError("x must be (N,C,T)")
    bandlimit = make_band_limiter(fs, budget.band_hz)
    eps = budget.eps_rms(x)
    step = step_scale * eps / max(steps, 1)

    best_x, best_obj = None, None
    for _ in range(max(1, restarts)):
        if random_start:
            delta = initial_delta(x, budget, bandlimit, generator)
        else:
            delta = torch.zeros_like(x)
        for _step in range(steps):
            delta = delta.detach().requires_grad_(True)
            obj = objective(x + delta)
            if obj.ndim != 1 or obj.shape[0] != x.shape[0]:
                raise ValueError("objective must return (N,) per-trial values")
            (grad,) = torch.autograd.grad(obj.sum(), delta)
            grad_norm = _rms(grad)
            direction = grad / grad_norm.clamp_min(1e-12)
            delta = project(delta.detach() + step * direction, x, budget, bandlimit)
        with torch.no_grad():
            final_obj = objective(x + delta)
        if best_obj is None or float(final_obj.mean()) > float(best_obj.mean()):
            best_x, best_obj = (x + delta).detach(), final_obj.detach()

    assert best_x is not None and best_obj is not None
    measured_psr = 20.0 * torch.log10(_rms(best_x - x) / _rms(x).clamp_min(1e-12))
    info = {
        "objective_mean": float(best_obj.mean()),
        "psr_db_mean": float(measured_psr.mean()),
        "psr_db_min": float(measured_psr.min()),
        "psr_db_max": float(measured_psr.max()),
        "steps": steps,
        "restarts": restarts,
    }
    return best_x, info


def matched_random_noise(
    x: torch.Tensor,
    fs: float,
    budget: AttackBudget,
    seed: int = 0,
) -> torch.Tensor:
    """Gaussian noise through the same band-limiter, scaled to the same PSR."""
    gen = torch.Generator().manual_seed(seed)
    x = x.detach().to(torch.float32)
    bandlimit = make_band_limiter(fs, budget.band_hz)
    noise = torch.randn(x.shape, generator=gen, dtype=x.dtype)
    delta = project(noise, x, budget, bandlimit)
    return x + delta


def universal_perturbation(
    objective,
    x: torch.Tensor,
    fs: float,
    budget: AttackBudget,
    steps: int = 40,
    step_scale: float = 2.5,
    generator: torch.Generator | None = None,
    delta_init: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict]:
    """Craft one perturbation (C,T) shared across all trials in `x`.

    The PSR budget is defined against the dataset-mean RMS of `x`, so the shared delta
    has the same relative energy on average. Returns (delta, info).
    """
    x = x.detach().to(torch.float32)
    if x.ndim != 3:
        raise ValueError("x must be (N,C,T)")
    bandlimit = make_band_limiter(fs, budget.band_hz)
    eps_rms = float(budget.eps_rms(x).mean())
    step = step_scale * eps_rms / max(steps, 1)
    if delta_init is not None:
        delta = delta_init.detach().clone().to(torch.float32)
    else:
        noise = torch.randn(x.shape[1:], generator=generator, dtype=x.dtype)
        delta = bandlimit(noise)

    def project_delta(d: torch.Tensor) -> torch.Tensor:
        d = bandlimit(d)
        r = torch.sqrt(torch.mean(d * d) + 1e-12)
        return d * (eps_rms / r)

    delta = project_delta(delta)
    for _ in range(steps):
        delta = delta.detach().requires_grad_(True)
        obj = objective(x + delta.unsqueeze(0))
        (grad,) = torch.autograd.grad(obj.sum(), delta)
        g = grad / torch.sqrt(torch.mean(grad * grad) + 1e-12)
        delta = project_delta(delta.detach() + step * g)
    with torch.no_grad():
        final_obj = objective(x + delta.unsqueeze(0))
        clean_obj = objective(x)
    rms_delta = float(torch.sqrt(torch.mean(delta * delta)))
    rms_clean = float(_rms(x).mean())
    info = {
        "objective_clean_mean": float(clean_obj.mean()),
        "objective_attacked_mean": float(final_obj.mean()),
        "psr_db": 20.0 * np.log10(max(rms_delta, 1e-12) / max(rms_clean, 1e-12)),
        "steps": steps,
    }
    return delta.detach(), info
