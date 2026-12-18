"""Attack objectives (higher = more successful for the attacker).

These closures hold the candidate envelopes fixed and accept an EEG batch (N,C,T), so
the same PGD loop attacks both model families:
- TRF: push the reconstructed envelope's correlation toward the wrong speaker.
- M2 match-mismatch: push the match score toward the wrong candidate.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from hearguard.models.trf import TRFDecoder, pearson


def classifier_flip_objective(classifier, env: torch.Tensor, y: torch.Tensor):
    """Maximise -cross-entropy of the true candidate (untargeted flip).

    env: (N,K,T) fixed candidate envelopes; y: (N,) true candidate index.
    """
    env = torch.as_tensor(env, dtype=torch.float32)
    y = torch.as_tensor(y, dtype=torch.long)
    if env.ndim != 3 or env.shape[0] != y.shape[0]:
        raise ValueError("env must be (N,K,T) matching y")

    def objective(x: torch.Tensor) -> torch.Tensor:
        logits = classifier.differentiable_logits(x, env)
        return -F.cross_entropy(logits, y, reduction="none")

    return objective


def trf_margin_objective(
    decoder: TRFDecoder, env_attended: torch.Tensor, env_unattended: torch.Tensor
):
    """Maximise corr(wrong envelope, reconstruction) - corr(true envelope, reconstruction).

    env_attended / env_unattended: (N,T) per-window candidate envelopes aligned to the
    EEG windows, or (T,) envelopes shared by the batch.
    """
    env_att = torch.as_tensor(env_attended, dtype=torch.float32)
    env_una = torch.as_tensor(env_unattended, dtype=torch.float32)

    def objective(x: torch.Tensor) -> torch.Tensor:
        rec = decoder.reconstruct(x)  # (N, T - max_lag)
        att = decoder._target(env_att)
        una = decoder._target(env_una)
        if att.ndim == 1:
            att = att.unsqueeze(0).expand(rec.shape[0], -1)
            una = una.unsqueeze(0).expand(rec.shape[0], -1)
        if att.shape[0] != rec.shape[0]:
            raise ValueError("envelope batch does not match EEG batch")
        return pearson(una, rec, dim=-1) - pearson(att, rec, dim=-1)

    return objective
