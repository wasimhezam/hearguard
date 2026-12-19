"""Linear stimulus-reconstruction (TRF) decoder for auditory attention.

The decoder is a ridge-regularised backward model: lagged multi-channel EEG is mapped
to the attended speech envelope. At test time the reconstructed envelope is correlated
with each candidate envelope; the higher correlation wins.

Implemented in PyTorch so that the same forward pass is differentiable and can be
attacked with PGD. Fitting is done in float64 for numerical stability; evaluation and
attacks use float32.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch


def _as_tensor(x, dtype=torch.float32) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(dtype)
    return torch.as_tensor(np.asarray(x), dtype=dtype)


def pearson(a: torch.Tensor, b: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    """Pearson correlation along `dim`, numerically guarded."""
    a = a - a.mean(dim=dim, keepdim=True)
    b = b - b.mean(dim=dim, keepdim=True)
    num = (a * b).sum(dim=dim)
    den = a.norm(dim=dim) * b.norm(dim=dim)
    return num / (den + eps)


@dataclass
class TRFDecoder:
    """Ridge TRF with lagged EEG features and envelope-correlation decisions."""

    fs: float
    lags_s: tuple[float, float] = (0.0, 0.25)
    n_lags: int = 32
    alphas: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0)
    alpha: float | None = None
    lags: np.ndarray = field(init=False)
    w: torch.Tensor | None = field(default=None, init=False, repr=False)
    bias: float = field(default=0.0, init=False)
    feat_mean: torch.Tensor | None = field(default=None, init=False, repr=False)
    feat_std: torch.Tensor | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        lo, hi = self.lags_s
        if not (0 <= lo < hi):
            raise ValueError(f"bad lag range {self.lags_s}")
        lags = np.rint(np.linspace(lo, hi, self.n_lags) * self.fs).astype(int)
        self.lags = np.unique(lags)
        if self.lags.size < 2:
            raise ValueError("lag grid collapsed; increase n_lags or fs")
        if self.lags[-1] <= 0:
            raise ValueError("max lag must be positive")

    @property
    def max_lag(self) -> int:
        return int(self.lags[-1])

    @property
    def n_features(self) -> int:
        return int(self.lags.size)

    def _design(self, eeg: torch.Tensor) -> torch.Tensor:
        """Lagged design matrix for one trial: (T - max_lag, C * n_lags)."""
        if eeg.ndim != 2:
            raise ValueError(f"expected (channels, time), got {tuple(eeg.shape)}")
        return self._design_batch(eeg.unsqueeze(0))[0]

    def _design_batch(self, eeg: torch.Tensor) -> torch.Tensor:
        """Vectorized lagged design for a batch (N, C, T) -> (N, T-max_lag, C*n_lags).

        The decoder is a backward (stimulus-reconstruction) model: the speech envelope
        at time t is predicted from post-stimulus EEG at times t + lag, where `lag` in
        `lags` spans the neural-response delay (e.g. 0-250 ms). Columns are lag-major,
        then channel (lags[0] channels 0..C-1, lags[1] channels 0..C-1, ...). Target
        length is T - max_lag (the last max_lag envelope samples have no EEG coverage).
        """
        if eeg.ndim != 3:
            raise ValueError(f"expected (trials, channels, time), got {tuple(eeg.shape)}")
        n, c, t = eeg.shape
        t_out = t - self.max_lag
        if t_out <= 0:
            raise ValueError(f"trial too short: {t} samples for max lag {self.max_lag}")
        device = eeg.device
        lags = torch.as_tensor(self.lags, dtype=torch.long, device=device)
        offsets = lags.unsqueeze(1)  # (K, 1): EEG at t + lag
        cols = torch.arange(t_out, device=device).unsqueeze(0)  # (1, t_out)
        idx = offsets + cols  # (K, t_out)
        gathered = eeg[:, :, idx]  # (N, C, K, t_out)
        return gathered.permute(0, 3, 2, 1).reshape(n, t_out, c * lags.numel())

    def _target(self, env: torch.Tensor) -> torch.Tensor:
        """Envelope samples with full post-stimulus EEG coverage: env[..., :T-max_lag]."""
        t_out = env.shape[-1] - self.max_lag
        if t_out <= 0:
            raise ValueError(f"envelope too short: {env.shape[-1]} samples for max lag {self.max_lag}")
        return env[..., :t_out]

    def _standardize(self, x: torch.Tensor, fit: bool = False) -> torch.Tensor:
        if fit:
            self.feat_mean = x.mean(dim=0)
            self.feat_std = x.std(dim=0).clamp_min(1e-8)
            # safe in-place: x is a freshly stacked local matrix owned by the caller
            return x.sub_(self.feat_mean).div_(self.feat_std)
        if self.feat_mean is None or self.feat_std is None:
            raise RuntimeError("decoder is not fitted")
        return (x - self.feat_mean) / self.feat_std

    def _solve(self, x: torch.Tensor, y: torch.Tensor, alpha: float) -> tuple[torch.Tensor, float]:
        w, b, _ = self._solve_many(x, y, [alpha])[0]
        return w, b

    def _solve_many(
        self, x: torch.Tensor, y: torch.Tensor, alphas
    ) -> list[tuple[torch.Tensor, float, float]]:
        """Solve ridge for several penalties while reusing the Gram matrix.

        x is already standardized, y already z-scored, both float64. The Gram matrix is
        normalised by the number of samples so that `alpha` is on a sample-size-
        independent scale (mean squared error + alpha * ||w||^2). The intercept is not
        penalised and is appended analytically (no augmented copy of x).
        """
        n = float(x.shape[0])
        p = x.shape[1]
        gram = torch.empty((p + 1, p + 1), dtype=x.dtype, device=x.device)
        gram[:p, :p] = (x.T @ x) / n
        mean_x = x.mean(dim=0)
        gram[:p, p] = mean_x
        gram[p, :p] = mean_x
        gram[p, p] = 1.0
        rhs = torch.empty((p + 1,), dtype=x.dtype, device=x.device)
        rhs[:p] = (x.T @ y) / n
        rhs[p] = y.mean()
        reg = torch.zeros((p + 1,), dtype=x.dtype, device=x.device)
        out = []
        for alpha in alphas:
            reg[:p] = float(alpha)
            sol = torch.linalg.solve(gram + torch.diag(reg), rhs)
            out.append((sol[:p], float(sol[p]), float(alpha)))
        return out

    def _stack_trials(self, eeg_trials, env_trials) -> tuple[torch.Tensor, torch.Tensor]:
        """Build concatenated float64 design/target matrices for ragged trials."""
        if len(eeg_trials) != len(env_trials):
            raise ValueError("trial count mismatch")
        lengths: list[int] = []
        n_channels = None
        for e_raw, v_raw in zip(eeg_trials, env_trials):
            e = np.asarray(e_raw)
            v = np.asarray(v_raw)
            if e.ndim != 2:
                raise ValueError("each trial must be (channels, time)")
            if v.ndim == 2:
                if v.shape[0] != 1:
                    raise ValueError("env_trials must be (T,) attended envelopes")
                v = v[0]
            if v.ndim != 1:
                raise ValueError("env_trials must be (T,) attended envelopes")
            if e.shape[-1] != v.shape[-1]:
                raise ValueError("EEG and envelope lengths differ")
            if n_channels is None:
                n_channels = int(e.shape[0])
            elif int(e.shape[0]) != n_channels:
                raise ValueError("channel count differs across trials")
            lengths.append(int(e.shape[-1]) - self.max_lag)
        if any(n <= 0 for n in lengths):
            raise ValueError(f"trial too short for max lag {self.max_lag}")
        total = int(sum(lengths))
        p = int(self.lags.size) * int(n_channels or 0)
        x = torch.empty((total, p), dtype=torch.float64)
        y = torch.empty((total,), dtype=torch.float64)
        pos = 0
        for e_raw, v_raw, n in zip(eeg_trials, env_trials, lengths):
            e = torch.as_tensor(np.asarray(e_raw), dtype=torch.float64)
            v = torch.as_tensor(np.asarray(v_raw), dtype=torch.float64)
            if v.ndim == 2:
                v = v[0]
            x[pos : pos + n] = self._design(e)
            y[pos : pos + n] = self._target(v)
            pos += n
        return x, y

    def fit(
        self,
        eeg: np.ndarray | torch.Tensor,
        env: np.ndarray | torch.Tensor,
        eeg_val: np.ndarray | torch.Tensor | None = None,
        env_val: np.ndarray | torch.Tensor | None = None,
    ) -> "TRFDecoder":
        """Fit on (n_trials, channels, time) EEG and (n_trials, time) attended envelopes.

        If validation arrays are given and `alpha` is None, the ridge penalty is chosen
        by mean reconstruction correlation on the validation trials.
        """
        eeg = _as_tensor(eeg, torch.float64)
        env = _as_tensor(env, torch.float64)
        if eeg.ndim != 3 or env.ndim != 2:
            raise ValueError("expected eeg (N,C,T) and env (N,T)")
        if eeg.shape[0] != env.shape[0]:
            raise ValueError("trial count mismatch")

        x, y = self._stack_trials(
            [eeg[i] for i in range(eeg.shape[0])], [env[i] for i in range(env.shape[0])]
        )
        y = (y - y.mean()) / y.std().clamp_min(1e-8)
        x = self._standardize(x, fit=True)

        if self.alpha is not None:
            alphas = [self.alpha]
        elif eeg_val is not None and env_val is not None:
            alphas = list(self.alphas)
        else:
            alphas = [self.alphas[len(self.alphas) // 2]]

        best = None
        for w, b, alpha in self._solve_many(x, y, alphas):
            self.w, self.bias = w, b
            score = 0.0
            if eeg_val is not None and env_val is not None:
                score = self.score(_as_tensor(eeg_val), _as_tensor(env_val))
            if best is None or score > best[0]:
                best = (score, alpha, w, b)
        _, self.alpha, self.w, self.bias = best
        return self

    def _conv_params(self, dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Fold feature standardization into a (1, C, max_lag+1) convolution kernel."""
        if self.w is None or self.feat_mean is None or self.feat_std is None:
            raise RuntimeError("decoder is not fitted")
        w = self.w.to(device=device, dtype=dtype)
        mu = self.feat_mean.to(device=device, dtype=dtype)
        sd = self.feat_std.to(device=device, dtype=dtype)
        k = int(self.lags.size)
        c = int(w.numel() // k)
        w_eff = (w.reshape(k, c) / sd.reshape(k, c))  # (K, C)
        mu2 = mu.reshape(k, c)
        kernel = torch.zeros((c, self.max_lag + 1), dtype=dtype, device=device)
        pos = torch.as_tensor(self.lags, dtype=torch.long, device=device)
        kernel[:, pos] = w_eff.transpose(0, 1)
        bias = torch.as_tensor(self.bias, dtype=dtype, device=device) - (mu2 * w_eff).sum()
        return kernel.unsqueeze(0), bias

    def reconstruct(self, eeg: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Reconstruct the attended envelope for one trial or a batch.

        Equivalent to applying the standardized lagged design matrix and weights, but
        implemented as a single 1-D convolution with the standardization folded into the
        kernel. This keeps training, attacks and evaluation fast on CPU.
        """
        if self.w is None:
            raise RuntimeError("decoder is not fitted")
        eeg_t = _as_tensor(eeg)
        single = eeg_t.ndim == 2
        if single:
            eeg_t = eeg_t.unsqueeze(0)
        if eeg_t.ndim != 3:
            raise ValueError("expected (channels, time) or (trials, channels, time)")
        if eeg_t.shape[-1] <= self.max_lag:
            raise ValueError(
                f"trial too short: {eeg_t.shape[-1]} samples for max lag {self.max_lag}"
            )
        kernel, bias = self._conv_params(eeg_t.dtype, eeg_t.device)
        out = torch.nn.functional.conv1d(eeg_t.contiguous(), kernel).squeeze(1) + bias
        return out[0] if single else out

    def score(self, eeg: np.ndarray | torch.Tensor, env: np.ndarray | torch.Tensor) -> float:
        """Mean Pearson correlation between reconstruction and attended envelope."""
        rec = self.reconstruct(eeg)
        env_t = _as_tensor(env)
        if rec.ndim == 1:
            rec, env_t = rec.unsqueeze(0), env_t.unsqueeze(0)
        target = self._target(env_t)
        return float(pearson(rec, target, dim=-1).mean())

    def fit_trials(
        self,
        eeg_trials,
        env_trials,
        eeg_val_trials=None,
        env_val_trials=None,
    ) -> "TRFDecoder":
        """Fit on ragged trials: sequences of (C, T_i) EEG and (T_i,) attended envelopes.

        Trials may differ in length. If validation trials are given and `alpha` is None,
        the ridge penalty maximising mean validation correlation is chosen. The model is
        fitted on the union of all training samples in float64.
        """
        if len(eeg_trials) != len(env_trials):
            raise ValueError("trial count mismatch")
        x, y = self._stack_trials(eeg_trials, env_trials)
        y = (y - y.mean()) / y.std().clamp_min(1e-8)
        x = self._standardize(x, fit=True)

        if self.alpha is not None:
            alphas = [self.alpha]
        elif eeg_val_trials is not None and env_val_trials is not None:
            alphas = list(self.alphas)
        else:
            alphas = [self.alphas[len(self.alphas) // 2]]

        best = None
        for w, b, alpha in self._solve_many(x, y, alphas):
            self.w, self.bias = w, b
            score = 0.0
            if eeg_val_trials is not None and env_val_trials is not None:
                scores = []
                for eeg_i, env_i in zip(eeg_val_trials, env_val_trials):
                    v = np.asarray(env_i)
                    if v.ndim == 2:
                        v = v[0]
                    rec = self.reconstruct(np.asarray(eeg_i))
                    tgt = self._target(torch.as_tensor(v, dtype=torch.float32))
                    scores.append(float(pearson(rec.detach(), tgt, dim=-1)))
                score = float(np.mean(scores)) if scores else 0.0
            if best is None or score > best[0]:
                best = (score, alpha, w.clone(), b)
        _, self.alpha, self.w, self.bias = best
        return self

    def decide_batch(
        self, eeg: np.ndarray | torch.Tensor, envelopes: np.ndarray | torch.Tensor
    ) -> torch.Tensor:
        """Candidate scores for a batch: eeg (N,C,T), envelopes (N,K,T) -> (N,K)."""
        eeg_t = _as_tensor(eeg)
        env_t = _as_tensor(envelopes)
        if eeg_t.ndim != 3 or env_t.ndim != 3:
            raise ValueError("expected eeg (N,C,T) and envelopes (N,K,T)")
        if eeg_t.shape[0] != env_t.shape[0]:
            raise ValueError("batch sizes differ")
        rec = self.reconstruct(eeg_t)  # (N, L)
        target = self._target(env_t)  # (N, K, L)
        if target.shape[-1] != rec.shape[-1]:
            raise ValueError("envelope and reconstruction lengths differ")
        return pearson(target, rec.unsqueeze(1), dim=-1)

    def decide(
        self, eeg: np.ndarray | torch.Tensor, envelopes: np.ndarray | torch.Tensor
    ) -> torch.Tensor:
        """Correlation of the reconstruction with each candidate envelope.

        `envelopes` is (n_candidates, time); returns (n_candidates,).
        """
        rec = self.reconstruct(eeg)
        env_t = _as_tensor(envelopes)
        if env_t.ndim == 1:
            env_t = env_t.unsqueeze(0)
        target = self._target(env_t)
        if target.shape[-1] != rec.shape[-1]:
            raise ValueError("envelope and reconstruction lengths differ")
        return pearson(target, rec.unsqueeze(0), dim=-1)

    def margin(
        self,
        eeg: np.ndarray | torch.Tensor,
        env_attended: np.ndarray | torch.Tensor,
        env_unattended: np.ndarray | torch.Tensor,
    ) -> torch.Tensor:
        """corr(attended) - corr(unattended); positive means a correct decision."""
        scores = self.decide(eeg, torch.stack([_as_tensor(env_attended), _as_tensor(env_unattended)]))
        return scores[0] - scores[1]


def margin_objective(
    decoder: TRFDecoder,
    env_attended: torch.Tensor,
    env_unattended: torch.Tensor,
):
    """Attack objective: negative margin, i.e. push the *unattended* envelope to win.

    Operates on a batch (N, C, T) and returns (N,). Maximising it is the attacker's
    goal; clean trials have negative values.
    """

    def objective(x: torch.Tensor) -> torch.Tensor:
        rec = decoder.reconstruct(x)
        att = decoder._target(env_attended)
        una = decoder._target(env_unattended)
        if att.ndim == 1:
            att, una = att.unsqueeze(0), una.unsqueeze(0)
        if att.shape[0] == 1 and rec.shape[0] > 1:
            att = att.expand(rec.shape[0], -1)
            una = una.expand(rec.shape[0], -1)
        c_att = pearson(att, rec, dim=-1)
        c_una = pearson(una, rec, dim=-1)
        return c_una - c_att

    return objective
