"""Trial-level split utilities.

Every split is defined on trial indices *before* any modelling, is deterministic given
a seed, and is serializable so that its fingerprint can be recorded with results.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class SubjectSplit:
    """Indices of train/validation/test trials for one subject."""

    subject: str
    train: tuple[int, ...]
    val: tuple[int, ...]
    test: tuple[int, ...]
    seed: int

    def fingerprint(self) -> str:
        payload = {
            "subject": self.subject,
            "train": list(self.train),
            "val": list(self.val),
            "test": list(self.test),
            "seed": self.seed,
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(blob).hexdigest()[:16]

    def as_dict(self) -> dict:
        return {
            "subject": self.subject,
            "train": list(self.train),
            "val": list(self.val),
            "test": list(self.test),
            "seed": self.seed,
            "fingerprint": self.fingerprint(),
        }


def make_split(
    n_trials: int,
    seed: int,
    fractions: tuple[float, float, float] = (0.6, 0.2, 0.2),
    subject: str = "",
) -> SubjectSplit:
    """Randomly partition `n_trials` into train/val/test.

    Guarantees at least one trial in val and test when n_trials >= 3, and never lets a
    trial appear in more than one split. Fractions are approximate by design; the exact
    counts are derived from them and reported in the split object.
    """
    if n_trials < 3:
        raise ValueError(f"need at least 3 trials for a 3-way split, got {n_trials}")
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError(f"fractions must sum to 1, got {fractions}")
    if any(f < 0 for f in fractions):
        raise ValueError("fractions must be non-negative")

    rng = np.random.default_rng(seed)
    order = rng.permutation(n_trials)

    n_test = max(1, int(round(fractions[2] * n_trials)))
    n_val = max(1, int(round(fractions[1] * n_trials)))
    # Keep at least one training trial.
    while n_val + n_test >= n_trials:
        if n_test > 1:
            n_test -= 1
        elif n_val > 1:
            n_val -= 1
        else:
            break
    n_train = n_trials - n_val - n_test

    train = tuple(sorted(order[:n_train].tolist()))
    val = tuple(sorted(order[n_train : n_train + n_val].tolist()))
    test = tuple(sorted(order[n_train + n_val :].tolist()))
    split = SubjectSplit(subject=subject, train=train, val=val, test=test, seed=seed)
    assert_disjoint(split)
    return split


@dataclass(frozen=True)
class FoldSplit:
    """One outer fold of a trial-level k-fold CV, with a disjoint inner validation set."""

    subject: str
    fold: int
    n_folds: int
    train: tuple[int, ...]
    val: tuple[int, ...]
    test: tuple[int, ...]
    seed: int

    def fingerprint(self) -> str:
        payload = {
            "subject": self.subject,
            "fold": self.fold,
            "n_folds": self.n_folds,
            "train": list(self.train),
            "val": list(self.val),
            "test": list(self.test),
            "seed": self.seed,
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(blob).hexdigest()[:16]

    def as_dict(self) -> dict:
        return {
            "subject": self.subject,
            "fold": self.fold,
            "n_folds": self.n_folds,
            "train": list(self.train),
            "val": list(self.val),
            "test": list(self.test),
            "seed": self.seed,
            "fingerprint": self.fingerprint(),
        }


def make_kfold_splits(
    n_trials: int,
    n_folds: int = 5,
    seed: int = 0,
    subject: str = "",
    inner_val_fraction: float = 0.2,
) -> list[FoldSplit]:
    """Deterministic trial-level k-fold CV with a disjoint inner validation split.

    For each outer fold the test set is one shuffled partition of the trials (never
    touched for model selection or calibration). The remaining trials are split into
    inner train and inner validation, used for early stopping / ridge alpha selection.
    """
    if n_trials < n_folds:
        raise ValueError(f"need at least n_folds={n_folds} trials, got {n_trials}")
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")
    if not 0.0 < inner_val_fraction < 1.0:
        raise ValueError("inner_val_fraction must be in (0,1)")

    rng = np.random.default_rng(seed)
    order = rng.permutation(n_trials)
    partitions = [tuple(sorted(p.tolist())) for p in np.array_split(order, n_folds)]
    folds: list[FoldSplit] = []
    for k, test in enumerate(partitions):
        test_set = set(test)
        pool = np.array([i for i in order if i not in test_set], dtype=int)
        # Deterministic inner validation draw; at least 1 trial, at least 1 train trial.
        n_val = max(1, int(round(inner_val_fraction * pool.size)))
        n_val = min(n_val, max(pool.size - 1, 1))
        val = tuple(sorted(pool[:n_val].tolist()))
        train = tuple(sorted(pool[n_val:].tolist()))
        fs = FoldSplit(
            subject=subject, fold=k, n_folds=n_folds,
            train=train, val=val, test=test, seed=seed,
        )
        assert_disjoint(fs)
        folds.append(fs)
    # Every trial is tested exactly once across the outer folds.
    all_test = sorted(i for f in folds for i in f.test)
    if all_test != list(range(n_trials)):
        raise AssertionError("outer folds do not cover each trial exactly once")
    return folds


def kfold_splits_for_subjects(
    n_trials_by_subject: dict[str, int], n_folds: int = 5, seed: int = 0
) -> list[FoldSplit]:
    out: list[FoldSplit] = []
    for i, (subject, n) in enumerate(sorted(n_trials_by_subject.items())):
        out.extend(make_kfold_splits(n, n_folds=n_folds, seed=seed + i, subject=subject))
    return out


def assert_disjoint(split: SubjectSplit | FoldSplit) -> None:
    sets = [set(split.train), set(split.val), set(split.test)]
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise AssertionError(f"overlapping trial indices in split for {split.subject!r}")
    if not all(sets):
        raise AssertionError(f"empty split component for {split.subject!r}")


def make_splits(
    n_trials_by_subject: dict[str, int],
    seed: int = 0,
    fractions: tuple[float, float, float] = (0.6, 0.2, 0.2),
) -> list[SubjectSplit]:
    """One split per subject, with a subject-specific but deterministic seed."""
    splits = []
    for i, (subject, n) in enumerate(sorted(n_trials_by_subject.items())):
        splits.append(
            make_split(n, seed=seed + i, fractions=fractions, subject=subject)
        )
    return splits


def loso_folds(subjects: Sequence[str]) -> list[tuple[tuple[str, ...], str]]:
    """Leave-one-subject-out folds as (train_subjects, test_subject)."""
    subjects = tuple(sorted(subjects))
    if len(subjects) < 2:
        raise ValueError("LOSO needs at least two subjects")
    return [(tuple(s for s in subjects if s != test), test) for test in subjects]


def split_report(splits: Iterable[SubjectSplit | FoldSplit]) -> list[dict]:
    """JSON-serializable summary for logging and the data sheet."""
    return [s.as_dict() for s in splits]
