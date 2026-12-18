"""Abstention-aware AAD decision scoring and attack/defense summaries.

Decision convention: class index in {0, 1} is the candidate speaker the decoder
believes was attended; -1 means abstain (tie, non-finite score, silent candidate, or
guard flag).

Primary attack metric (frozen wording in prereg-v1):
- `clean_correct`: windows where the clean decoder selects the true speaker.
- `wrong_rate(pred)`: among clean-correct windows, fraction where `pred` selects the
  *wrong* speaker. Abstentions count as neither correct nor wrong and are reported
  separately as independent coverage loss (for the undefended decoder this is zero).
- `excess_wrong_rate` = wrong_rate(attacked) - wrong_rate(matched_random).
- `relative_asr_reduction` = 1 - guarded_wrong_rate / attacked_wrong_rate, where a
  guard abstention cannot be a wrong-speaker decision.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TIE_TOL = 1e-6


def binary_decisions(
    scores: np.ndarray,
    tie_tol: float = TIE_TOL,
    silent: np.ndarray | None = None,
) -> np.ndarray:
    """Convert (N, 2) candidate scores into decisions {0, 1} or -1 (abstain).

    Abstains when either score is non-finite, the absolute difference is below
    `tie_tol`, or the window is marked silent. Ties and silence are checked before
    argmax; there is no manual override.
    """
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim == 1:
        s = s.reshape(1, -1)
    if s.ndim != 2 or s.shape[1] != 2:
        raise ValueError(f"expected scores (N,2), got {s.shape}")
    dec = np.where(s[:, 0] > s[:, 1], 0, 1).astype(np.int64)
    abstain = ~np.isfinite(s).all(axis=1)
    abstain |= np.abs(s[:, 0] - s[:, 1]) < tie_tol
    if silent is not None:
        silent = np.asarray(silent, dtype=bool)
        if silent.shape != (s.shape[0],):
            raise ValueError("silent mask shape mismatch")
        abstain |= silent
    dec[abstain] = -1
    return dec


def accuracy_summary(y_true: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """Coverage, selective accuracy and conservative accuracy (abstain = not correct)."""
    y_true = np.asarray(y_true)
    pred = np.asarray(pred)
    if y_true.shape != pred.shape:
        raise ValueError("shape mismatch")
    n = y_true.size
    if n == 0:
        return {"n": 0, "coverage": float("nan"), "selective_accuracy": float("nan"),
                "conservative_accuracy": float("nan"), "abstention_rate": float("nan")}
    accepted = pred >= 0
    correct = (pred == y_true) & accepted
    coverage = float(accepted.mean())
    selective = float(correct[accepted].mean()) if accepted.any() else float("nan")
    return {
        "n": int(n),
        "coverage": coverage,
        "abstention_rate": float(1.0 - coverage),
        "selective_accuracy": selective,
        "conservative_accuracy": float(correct.mean()),
    }


def wrong_speaker_rate(y_true: np.ndarray, pred: np.ndarray) -> float:
    """Fraction of windows where `pred` is the wrong speaker (abstain = not wrong)."""
    y_true, pred = np.asarray(y_true), np.asarray(pred)
    if y_true.shape != pred.shape:
        raise ValueError("shape mismatch")
    if y_true.size == 0:
        return float("nan")
    return float(np.mean(pred == (1 - y_true)))


@dataclass
class AttackSummary:
    n_clean_correct: int
    asr: float                    # wrong-speaker rate among clean-correct windows
    random_wrong_rate: float      # matched random-noise wrong rate, same windows
    excess_wrong_rate: float
    decision_change_rate: float   # any change of output, including abstain
    attacked_selective_accuracy: float
    attacked_coverage: float
    clean_accuracy: float


def attack_summary(
    y_true: np.ndarray,
    clean_pred: np.ndarray,
    attacked_pred: np.ndarray,
    random_pred: np.ndarray | None = None,
) -> AttackSummary:
    """Summarise an attack on the windows the clean decoder got right.

    `random_pred` is the matched random-noise control on the same windows.
    """
    y_true = np.asarray(y_true)
    clean_pred = np.asarray(clean_pred)
    attacked_pred = np.asarray(attacked_pred)
    if random_pred is not None:
        random_pred = np.asarray(random_pred)
        if random_pred.shape != y_true.shape:
            raise ValueError("random_pred shape mismatch")
    clean_correct = clean_pred == y_true  # abstentions (-1) cannot equal y_true
    n = int(clean_correct.sum())
    asr = wrong_speaker_rate(y_true[clean_correct], attacked_pred[clean_correct])
    if random_pred is None:
        rnd = float("nan")
        excess = float("nan")
    else:
        rnd = wrong_speaker_rate(y_true[clean_correct], random_pred[clean_correct])
        excess = asr - rnd
    change = float(np.mean(attacked_pred[clean_correct] != clean_pred[clean_correct])) if n else float("nan")
    sel = accuracy_summary(y_true, attacked_pred)
    return AttackSummary(
        n_clean_correct=n,
        asr=asr,
        random_wrong_rate=rnd,
        excess_wrong_rate=excess,
        decision_change_rate=change,
        attacked_selective_accuracy=sel["selective_accuracy"],
        attacked_coverage=sel["coverage"],
        clean_accuracy=float(np.mean(clean_pred == y_true)),
    )


@dataclass
class DefenseSummary:
    attacked_asr: float
    guarded_asr: float             # wrong-speaker rate after applying guard abstention
    relative_asr_reduction: float
    clean_accuracy_undefended: float
    clean_accuracy_defended: float  # conservative: abstentions are not correct
    clean_abstention_rate: float
    clean_selective_accuracy: float
    clean_coverage: float
    attacked_abstention_rate: float


def apply_guard(pred: np.ndarray, flagged: np.ndarray) -> np.ndarray:
    """Flagged windows abstain (-1); unflagged windows keep their decision."""
    pred = np.asarray(pred).copy()
    flagged = np.asarray(flagged, dtype=bool)
    if pred.shape != flagged.shape:
        raise ValueError("pred and flagged shapes differ")
    pred[flagged] = -1
    return pred


def defense_summary(
    y_true: np.ndarray,
    clean_pred: np.ndarray,
    attacked_pred: np.ndarray,
    flagged_clean: np.ndarray,
    flagged_attacked: np.ndarray,
) -> DefenseSummary:
    y_true = np.asarray(y_true)
    clean_pred = np.asarray(clean_pred)
    attacked_pred = np.asarray(attacked_pred)
    clean_guarded = apply_guard(clean_pred, flagged_clean)
    attacked_guarded = apply_guard(attacked_pred, flagged_attacked)

    eligible = clean_pred == y_true
    attacked_asr = wrong_speaker_rate(y_true[eligible], attacked_pred[eligible])
    guarded_asr = wrong_speaker_rate(y_true[eligible], attacked_guarded[eligible])
    rel = 1.0 - guarded_asr / attacked_asr if attacked_asr > 0 else float("nan")

    clean_undef = accuracy_summary(y_true, clean_pred)
    clean_def = accuracy_summary(y_true, clean_guarded)
    attacked_cov = accuracy_summary(y_true, attacked_guarded)
    return DefenseSummary(
        attacked_asr=attacked_asr,
        guarded_asr=guarded_asr,
        relative_asr_reduction=float(rel),
        clean_accuracy_undefended=clean_undef["conservative_accuracy"],
        clean_accuracy_defended=clean_def["conservative_accuracy"],
        clean_abstention_rate=float(np.mean(flagged_clean)),
        clean_selective_accuracy=clean_def["selective_accuracy"],
        clean_coverage=clean_def["coverage"],
        attacked_abstention_rate=attacked_cov["abstention_rate"],
    )


def aggregate_by_subject(
    subject_ids: np.ndarray, values: np.ndarray, reducer=np.mean
) -> dict[str, float]:
    """Reduce window-level values to one number per subject (dict subject -> value)."""
    subject_ids = np.asarray(subject_ids)
    values = np.asarray(values, dtype=np.float64)
    if subject_ids.shape != values.shape:
        raise ValueError("shape mismatch")
    out: dict[str, float] = {}
    for s in sorted(set(subject_ids.tolist())):
        out[str(s)] = float(reducer(values[subject_ids == s]))
    return out
