"""Compact EEGNet-style binary classifier for attended-speaker decoding (CPU).

Architecture follows the standard compact EEGNet recipe: temporal convolution,
depthwise spatial convolution, separable convolution, and adaptive pooling so the same
model accepts 1 s, 2 s or 5 s windows. Input scaling is fit on training trials only.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _as_tensor(x, dtype=torch.float32) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(dtype)
    return torch.as_tensor(np.asarray(x), dtype=dtype)


class EEGNet(nn.Module):
    def __init__(
        self,
        n_channels: int,
        n_classes: int = 2,
        F1: int = 8,
        D: int = 2,
        F2: int = 16,
        temporal_kernel: int = 64,
        spatial_kernel: int = 16,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        pad_t = temporal_kernel // 2
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, temporal_kernel), padding=(0, pad_t), bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (1, spatial_kernel), groups=F1,
                      padding=(0, spatial_kernel // 2), bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(inplace=True),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, spatial_kernel), groups=F1 * D,
                      padding=(0, spatial_kernel // 2), bias=False),
            nn.Conv2d(F1 * D, F2, (1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(inplace=True),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 4))
        self.fc = nn.Linear(F2 * 4, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.unsqueeze(1)  # (N, 1, C, T)
        elif x.ndim == 4 and x.shape[1] != 1:
            raise ValueError(f"expected (N,C,T) or (N,1,C,T), got {tuple(x.shape)}")
        h = self.block1(x)
        h = self.block2(h)
        h = self.pool(h).flatten(1)
        return self.fc(h)


class EnvelopeEncoder(nn.Module):
    """Small 1-D CNN mapping candidate speech envelopes to an embedding."""

    def __init__(self, emb_dim: int = 64, hidden: int = 16) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 8, kernel_size=33, padding=16),
            nn.ELU(inplace=True),
            nn.AvgPool1d(8, ceil_mode=True),
            nn.Conv1d(8, hidden, kernel_size=15, padding=7),
            nn.ELU(inplace=True),
            nn.AdaptiveAvgPool1d(4),
        )
        self.proj = nn.Linear(hidden * 4, emb_dim)

    def forward(self, env: torch.Tensor) -> torch.Tensor:
        """(N, K, T) candidate envelopes -> (N, K, emb_dim) embeddings."""
        if env.ndim == 2:
            env = env.unsqueeze(1)
        if env.ndim != 3:
            raise ValueError("env must be (N,K,T)")
        n, k, t = env.shape
        h = self.conv(env.reshape(n * k, 1, t)).flatten(1)
        return self.proj(h).reshape(n, k, -1)


class EEGEncoder(nn.Module):
    """EEGNet-style convolutional EEG encoder producing one embedding per window."""

    def __init__(
        self,
        n_channels: int,
        emb_dim: int = 64,
        F1: int = 8,
        D: int = 2,
        F2: int = 16,
        temporal_kernel: int = 64,
        spatial_kernel: int = 16,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, F1, (1, temporal_kernel), padding=(0, temporal_kernel // 2), bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (1, spatial_kernel), groups=F1,
                      padding=(0, spatial_kernel // 2), bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(inplace=True),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
            nn.Conv2d(F1 * D, F1 * D, (1, spatial_kernel), groups=F1 * D,
                      padding=(0, spatial_kernel // 2), bias=False),
            nn.Conv2d(F1 * D, F2, (1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(inplace=True),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 4))
        self.proj = nn.Linear(F2 * 4, emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.unsqueeze(1)
        elif not (x.ndim == 4 and x.shape[1] == 1):
            raise ValueError(f"expected (N,C,T) or (N,1,C,T), got {tuple(x.shape)}")
        h = self.pool(self.features(x)).flatten(1)
        return self.proj(h)


class MatchMismatchEEGNet(nn.Module):
    """Compact match-mismatch AAD model: cosine similarity of EEG and envelope embeddings.

    Designed for datasets where each trial has its own pair of speech streams (e.g. the
    diotic Imperial ear-EEG dataset), where an EEG-only classifier is not identifiable.
    Forward takes EEG windows (N,C,T) and candidate envelopes (N,K,T) and returns one
    score per candidate; softmax over candidates gives the attention decision.
    """

    def __init__(
        self,
        n_channels: int,
        emb_dim: int = 64,
        F1: int = 8,
        D: int = 2,
        F2: int = 16,
        temporal_kernel: int = 64,
        spatial_kernel: int = 16,
        dropout: float = 0.25,
        init_logit_scale: float = 10.0,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.eeg_encoder = EEGEncoder(
            n_channels, emb_dim=emb_dim, F1=F1, D=D, F2=F2,
            temporal_kernel=temporal_kernel, spatial_kernel=spatial_kernel, dropout=dropout,
        )
        self.env_encoder = EnvelopeEncoder(emb_dim=emb_dim)
        self.logit_scale = nn.Parameter(torch.tensor(float(np.log(init_logit_scale))))

    def forward(self, eeg: torch.Tensor, env: torch.Tensor) -> torch.Tensor:
        e = F.normalize(self.eeg_encoder(eeg), dim=-1)
        v = F.normalize(self.env_encoder(env), dim=-1)
        scale = self.logit_scale.exp().clamp(max=100.0)
        return torch.einsum("nd,nkd->nk", e, v) * scale


class AADMatchClassifier:
    """Training wrapper for MatchMismatchEEGNet with input scaling fit on train only."""

    def __init__(
        self,
        n_channels: int,
        emb_dim: int = 64,
        F1: int = 8,
        D: int = 2,
        F2: int = 16,
        temporal_kernel: int = 64,
        spatial_kernel: int = 16,
        dropout: float = 0.25,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 32,
        max_epochs: int = 60,
        patience: int = 10,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        torch.manual_seed(seed)
        self.device = torch.device(device)
        self.net = MatchMismatchEEGNet(
            n_channels, emb_dim=emb_dim, F1=F1, D=D, F2=F2,
            temporal_kernel=temporal_kernel, spatial_kernel=spatial_kernel, dropout=dropout,
        ).to(self.device)
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.seed = seed
        self.mean: torch.Tensor | None = None
        self.std: torch.Tensor | None = None
        self.env_mean: float | None = None
        self.env_std: float | None = None
        self.history: TrainHistory | None = None

    def _scale_eeg(self, x: torch.Tensor, fit: bool = False) -> torch.Tensor:
        if fit:
            self.mean = x.mean(dim=(0, 2), keepdim=True)
            self.std = x.std(dim=(0, 2), keepdim=True).clamp_min(1e-8)
        if self.mean is None or self.std is None:
            raise RuntimeError("classifier is not fitted")
        return (x - self.mean) / self.std

    def _scale_env(self, env: torch.Tensor, fit: bool = False) -> torch.Tensor:
        if fit:
            self.env_mean = float(env.mean())
            self.env_std = max(float(env.std()), 1e-8)
        if self.env_mean is None or self.env_std is None:
            raise RuntimeError("classifier is not fitted")
        return (env - self.env_mean) / self.env_std

    def _batches(self, n: int):
        order = torch.randperm(n)
        for start in range(0, n, self.batch_size):
            yield order[start : start + self.batch_size]

    def fit(
        self,
        x_train: np.ndarray | torch.Tensor,
        env_train: np.ndarray | torch.Tensor,
        y_train: np.ndarray | torch.Tensor,
        x_val: np.ndarray | torch.Tensor,
        env_val: np.ndarray | torch.Tensor,
        y_val: np.ndarray | torch.Tensor,
        verbose: bool = False,
    ) -> TrainHistory:
        started = time.perf_counter()
        x = _as_tensor(x_train).to(self.device)
        env = _as_tensor(env_train).to(self.device)
        y = _as_tensor(y_train, torch.long).to(self.device)
        xv = _as_tensor(x_val).to(self.device)
        envv = _as_tensor(env_val).to(self.device)
        yv = _as_tensor(y_val, torch.long).to(self.device)
        if x.ndim != 3 or env.ndim != 3 or y.ndim != 1:
            raise ValueError("expected x (N,C,T), env (N,K,T), y (N,)")
        if not (x.shape[0] == env.shape[0] == y.shape[0]):
            raise ValueError("batch shapes differ")

        x = self._scale_eeg(x, fit=True)
        env = self._scale_env(env, fit=True)
        xv = self._scale_eeg(xv)
        envv = self._scale_env(envv)

        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        best_state = copy.deepcopy(self.net.state_dict())
        best_val = float("inf")
        best_epoch = 0
        hist = TrainHistory([], [], [], 0, 0.0)

        for epoch in range(self.max_epochs):
            self.net.train()
            total, seen = 0.0, 0
            for idx in self._batches(x.shape[0]):
                opt.zero_grad()
                logits = self.net(x[idx], env[idx])
                loss = F.cross_entropy(logits, y[idx])
                loss.backward()
                opt.step()
                total += float(loss.detach()) * idx.numel()
                seen += idx.numel()
            train_loss = total / max(seen, 1)

            self.net.eval()
            with torch.no_grad():
                val_logits = self.net(xv, envv)
                val_loss = float(F.cross_entropy(val_logits, yv))
                val_acc = float((val_logits.argmax(dim=1) == yv).float().mean())
            hist.train_loss.append(train_loss)
            hist.val_loss.append(val_loss)
            hist.val_acc.append(val_acc)
            if val_loss < best_val - 1e-6:
                best_val, best_epoch = val_loss, epoch
                best_state = copy.deepcopy(self.net.state_dict())
            if verbose and (epoch % 5 == 0 or epoch == self.max_epochs - 1):
                print(f"  epoch {epoch:3d} train={train_loss:.4f} val={val_loss:.4f} acc={val_acc:.3f}")
            if epoch - best_epoch >= self.patience:
                break

        self.net.load_state_dict(best_state)
        self.net.eval()
        hist.best_epoch = best_epoch
        hist.seconds = time.perf_counter() - started
        self.history = hist
        return hist

    def differentiable_logits(
        self, x: np.ndarray | torch.Tensor, env: np.ndarray | torch.Tensor
    ) -> torch.Tensor:
        x_t = self._scale_eeg(_as_tensor(x).to(self.device))
        env_t = self._scale_env(_as_tensor(env).to(self.device))
        return self.net(x_t, env_t)

    def logits(
        self, x: np.ndarray | torch.Tensor, env: np.ndarray | torch.Tensor
    ) -> torch.Tensor:
        with torch.no_grad():
            return self.differentiable_logits(x, env)

    def predict_proba(
        self, x: np.ndarray | torch.Tensor, env: np.ndarray | torch.Tensor
    ) -> torch.Tensor:
        return torch.softmax(self.logits(x, env), dim=1)

    def predict(self, x: np.ndarray | torch.Tensor, env: np.ndarray | torch.Tensor) -> np.ndarray:
        return self.logits(x, env).argmax(dim=1).cpu().numpy()

    def state_dict(self) -> dict:
        return {
            "net": self.net.state_dict(),
            "mean": self.mean, "std": self.std,
            "env_mean": self.env_mean, "env_std": self.env_std,
            "config": {"n_channels": self.net.n_channels},
        }

    @classmethod
    def from_state_dict(cls, state: dict, **kwargs) -> "AADMatchClassifier":
        clf = cls(n_channels=state["config"]["n_channels"], **kwargs)
        clf.net.load_state_dict(state["net"])
        clf.mean, clf.std = state["mean"], state["std"]
        clf.env_mean, clf.env_std = state["env_mean"], state["env_std"]
        return clf


@dataclass
class TrainHistory:
    train_loss: list[float]
    val_loss: list[float]
    val_acc: list[float]
    best_epoch: int
    seconds: float


class EEGNetClassifier:
    """Training wrapper with early stopping and input standardisation."""

    def __init__(
        self,
        n_channels: int,
        F1: int = 8,
        D: int = 2,
        F2: int = 16,
        temporal_kernel: int = 64,
        spatial_kernel: int = 16,
        dropout: float = 0.25,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 32,
        max_epochs: int = 60,
        patience: int = 10,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        torch.manual_seed(seed)
        self.device = torch.device(device)
        self.net = EEGNet(
            n_channels, F1=F1, D=D, F2=F2, temporal_kernel=temporal_kernel,
            spatial_kernel=spatial_kernel, dropout=dropout,
        ).to(self.device)
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.seed = seed
        self.mean: torch.Tensor | None = None
        self.std: torch.Tensor | None = None
        self.history: TrainHistory | None = None

    def _scale(self, x: torch.Tensor, fit: bool = False) -> torch.Tensor:
        if fit:
            # x: (N, C, T) -> per-channel statistics
            self.mean = x.mean(dim=(0, 2), keepdim=True)
            self.std = x.std(dim=(0, 2), keepdim=True).clamp_min(1e-8)
        if self.mean is None or self.std is None:
            raise RuntimeError("classifier is not fitted")
        return (x - self.mean) / self.std

    def _batches(self, n: int):
        order = torch.randperm(n)
        for start in range(0, n, self.batch_size):
            yield order[start : start + self.batch_size]

    def fit(
        self,
        x_train: np.ndarray | torch.Tensor,
        y_train: np.ndarray | torch.Tensor,
        x_val: np.ndarray | torch.Tensor,
        y_val: np.ndarray | torch.Tensor,
        verbose: bool = False,
    ) -> TrainHistory:
        started = time.perf_counter()
        x = _as_tensor(x_train).to(self.device)
        y = _as_tensor(y_train, torch.long).to(self.device)
        xv = _as_tensor(x_val).to(self.device)
        yv = _as_tensor(y_val, torch.long).to(self.device)
        if x.ndim != 3 or y.ndim != 1 or x.shape[0] != y.shape[0]:
            raise ValueError("expected x (N,C,T), y (N,)")

        x = self._scale(x, fit=True)
        xv = self._scale(xv)

        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        best_state = copy.deepcopy(self.net.state_dict())
        best_val = float("inf")
        best_epoch = 0
        hist = TrainHistory([], [], [], 0, 0.0)

        for epoch in range(self.max_epochs):
            self.net.train()
            total, seen = 0.0, 0
            for idx in self._batches(x.shape[0]):
                opt.zero_grad()
                logits = self.net(x[idx])
                loss = F.cross_entropy(logits, y[idx])
                loss.backward()
                opt.step()
                total += float(loss.detach()) * idx.numel()
                seen += idx.numel()
            train_loss = total / max(seen, 1)

            self.net.eval()
            with torch.no_grad():
                val_logits = self.net(xv)
                val_loss = float(F.cross_entropy(val_logits, yv))
                val_acc = float((val_logits.argmax(dim=1) == yv).float().mean())
            hist.train_loss.append(train_loss)
            hist.val_loss.append(val_loss)
            hist.val_acc.append(val_acc)
            if val_loss < best_val - 1e-6:
                best_val, best_epoch = val_loss, epoch
                best_state = copy.deepcopy(self.net.state_dict())
            if verbose and (epoch % 5 == 0 or epoch == self.max_epochs - 1):
                print(f"  epoch {epoch:3d} train={train_loss:.4f} val={val_loss:.4f} acc={val_acc:.3f}")
            if epoch - best_epoch >= self.patience:
                break

        self.net.load_state_dict(best_state)
        self.net.eval()
        hist.best_epoch = best_epoch
        hist.seconds = time.perf_counter() - started
        self.history = hist
        return hist

    def logits(self, x: np.ndarray | torch.Tensor) -> torch.Tensor:
        x_t = self._scale(_as_tensor(x).to(self.device))
        self.net.eval()
        with torch.no_grad():
            return self.net(x_t)

    def differentiable_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Logits with gradients enabled (for white-box PGD)."""
        return self.net(self._scale(_as_tensor(x).to(self.device)))

    def predict_proba(self, x: np.ndarray | torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.logits(x), dim=1)

    def predict(self, x: np.ndarray | torch.Tensor) -> np.ndarray:
        return self.logits(x).argmax(dim=1).cpu().numpy()

    def state_dict(self) -> dict:
        return {
            "net": self.net.state_dict(),
            "mean": self.mean,
            "std": self.std,
            "config": {
                "n_channels": self.net.n_channels,
                "F1": 8, "D": 2, "F2": 16, "dropout": 0.25,
            },
        }

    @classmethod
    def from_state_dict(cls, state: dict, **kwargs) -> "EEGNetClassifier":
        clf = cls(n_channels=state["config"]["n_channels"], **kwargs)
        clf.net.load_state_dict(state["net"])
        clf.mean = state["mean"]
        clf.std = state["std"]
        return clf
