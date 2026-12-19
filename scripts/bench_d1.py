"""Benchmark D1 adversarial training for M1 on one subject/fold (development only)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from hearguard.attacks.pgd import AttackBudget, pgd_attack
from hearguard.data.cache import load_trial_cache, load_window_cache
from hearguard.data.datasets import dataset_fs
from hearguard.evaluation import accuracy_summary, binary_decisions
from hearguard.models.trf import TRFDecoder, margin_objective, pearson
from hearguard.pipeline import fit_m1, map_fold_trials, subject_folds, subject_index, trf_scores


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="S1")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--window", type=float, default=2.0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--psr-db", type=float, default=-10.0)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--n-adv-trials", type=int, default=36)
    ap.add_argument("--mix", choices=["full", "half"], default="full")
    args = ap.parse_args()
    torch.set_num_threads(max(1, args.threads))
    fs = dataset_fs("fuglsang")
    proc = Path("data/processed/fuglsang")
    ws = load_window_cache(proc, args.window, args.subject)
    ids, eeg_by, env_by = load_trial_cache(proc, args.subject)
    split = subject_folds(args.subject, len(ids), 5, 0)[args.fold]
    tr, va, te = map_fold_trials(split, ids)

    t0 = time.perf_counter()
    dec = fit_m1(eeg_by, env_by, tr, va, fs=fs)
    print(f"clean fit {time.perf_counter()-t0:.2f}s alpha={dec.alpha}")

    m_te = ws.trial_mask(te)
    x_te, env_te, y_te = ws.x[m_te], ws.env[m_te], ws.y[m_te]
    clean_scores = trf_scores(dec, x_te, env_te)
    clean_pred = binary_decisions(clean_scores)
    print("clean test", accuracy_summary(y_te, clean_pred))

    budget = AttackBudget(args.psr_db, (1.0, 8.0))
    att_te = env_te[np.arange(len(y_te)), y_te]
    una_te = env_te[np.arange(len(y_te)), 1 - y_te]
    obj_te = margin_objective(
        dec,
        torch.as_tensor(att_te, dtype=torch.float32),
        torch.as_tensor(una_te, dtype=torch.float32),
    )
    t0 = time.perf_counter()
    x_adv, info = pgd_attack(
        obj_te, torch.as_tensor(x_te), fs=fs, budget=budget, steps=args.steps,
        step_scale=2.5, generator=torch.Generator().manual_seed(1),
    )
    print(f"clean-model attack test {time.perf_counter()-t0:.2f}s psr={info['psr_db_mean']:.2f}")
    adv_pred = binary_decisions(trf_scores(dec, x_adv.numpy(), env_te))
    print("clean-model attack", accuracy_summary(y_te, adv_pred))

    # Build adversarial training trials from a subset of training trials.
    adv_ids = tr[: args.n_adv_trials]
    eeg_tr = np.stack([eeg_by[t] for t in adv_ids])
    env_tr = np.stack([env_by[t][0] for t in adv_ids])
    una_tr = np.stack([env_by[t][1] for t in adv_ids])
    obj_tr = margin_objective(
        dec,
        torch.as_tensor(env_tr, dtype=torch.float32),
        torch.as_tensor(una_tr, dtype=torch.float32),
    )
    t0 = time.perf_counter()
    x_adv_tr, info_tr = pgd_attack(
        obj_tr, torch.as_tensor(eeg_tr), fs=fs, budget=budget, steps=args.steps,
        step_scale=2.5, generator=torch.Generator().manual_seed(subject_index(args.subject) * 10 + args.fold),
    )
    print(f"attack {len(adv_ids)} train trials {time.perf_counter()-t0:.2f}s psr={info_tr['psr_db_mean']:.2f}")

    aug_eeg = dict(eeg_by)
    aug_env = dict(env_by)
    for i, t in enumerate(adv_ids):
        aug_eeg[10_000 + t] = x_adv_tr[i].numpy()
        aug_env[10_000 + t] = env_by[t]
    aug_tr = list(tr) + [10_000 + t for t in adv_ids]
    if args.mix == "half":
        aug_tr = list(tr[: len(tr) // 2]) + [10_000 + t for t in adv_ids[: len(tr) // 2]]
    t0 = time.perf_counter()
    dec_at = fit_m1(aug_eeg, aug_env, aug_tr, va, fs=fs)
    print(f"D1 fit {time.perf_counter()-t0:.2f}s alpha={dec_at.alpha} n_train={len(aug_tr)}")

    clean_at = binary_decisions(trf_scores(dec_at, x_te, env_te))
    print("D1 clean test", accuracy_summary(y_te, clean_at))
    obj_at = margin_objective(
        dec_at,
        torch.as_tensor(att_te, dtype=torch.float32),
        torch.as_tensor(una_te, dtype=torch.float32),
    )
    t0 = time.perf_counter()
    x_adv_at, info_at = pgd_attack(
        obj_at, torch.as_tensor(x_te), fs=fs, budget=budget, steps=args.steps,
        step_scale=2.5, generator=torch.Generator().manual_seed(2),
    )
    print(f"D1 adaptive attack test {time.perf_counter()-t0:.2f}s psr={info_at['psr_db_mean']:.2f}")
    adv_at = binary_decisions(trf_scores(dec_at, x_adv_at.numpy(), env_te))
    print("D1 adaptive attack", accuracy_summary(y_te, adv_at))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
