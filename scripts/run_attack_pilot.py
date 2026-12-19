"""Manipulation-check pilot for M1 (TRF) on inner-validation windows.

Uses only inner-validation windows from one outer fold of development subjects; the
outer test folds are never scored. Checks that band-limited PGD at the requested PSR
flips clean-correct decisions more often than matched random noise.

This is a development check (protocol §9), not a confirmatory result.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from hearguard.attacks.pgd import AttackBudget, matched_random_noise, pgd_attack
from hearguard.data.cache import load_trial_cache, load_window_cache
from hearguard.data.datasets import dataset_fs
from hearguard.evaluation import attack_summary, binary_decisions
from hearguard.models.trf import margin_objective
from hearguard.pipeline import (
    fit_m1,
    map_fold_trials,
    subject_folds,
    trf_scores,
)


def _attended_unattended(env: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N,2,T) candidate windows + labels -> (attended (N,T), unattended (N,T))."""
    n = env.shape[0]
    idx = np.arange(n)
    att = env[idx, y]
    una = env[idx, 1 - y]
    return att.astype(np.float32), una.astype(np.float32)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="fuglsang", choices=["fuglsang", "imperial"])
    ap.add_argument("--processed", type=Path, default=None)
    ap.add_argument("--window", type=float, default=2.0)
    ap.add_argument("--subjects", nargs="+", default=["S1", "S2"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--psr-db", type=float, default=-10.0)
    ap.add_argument("--band", type=float, nargs=2, default=[1.0, 8.0])
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--step-scale", type=float, default=2.5)
    ap.add_argument("--restarts", type=int, default=1)
    ap.add_argument("--max-windows", type=int, default=300)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    torch.set_num_threads(max(1, args.threads))
    processed = args.processed or Path("data/processed") / args.data
    fs = dataset_fs(args.data)
    budget = AttackBudget(psr_db=args.psr_db, band_hz=tuple(args.band))

    results = []
    for subj in args.subjects:
        ws = load_window_cache(processed, args.window, subj)
        ids, eeg_by, env_by = load_trial_cache(processed, subj)
        folds = subject_folds(subj, len(ids), 5, 0)
        split = folds[args.fold]
        tr, va, _te = map_fold_trials(split, ids)
        t0 = time.perf_counter()
        dec = fit_m1(eeg_by, env_by, tr, va, fs=fs)
        fit_s = time.perf_counter() - t0

        m_va = ws.trial_mask(va)
        x = ws.x[m_va][: args.max_windows]
        env = ws.env[m_va][: args.max_windows]
        y = ws.y[m_va][: args.max_windows]
        x_t = torch.as_tensor(x, dtype=torch.float32)
        att, una = _attended_unattended(env, y)
        env_att_t = torch.as_tensor(att, dtype=torch.float32)
        env_una_t = torch.as_tensor(una, dtype=torch.float32)

        t1 = time.perf_counter()
        clean_scores = trf_scores(dec, x, env)
        clean_pred = binary_decisions(clean_scores)
        attack_s = time.perf_counter() - t1

        objective = margin_objective(dec, env_att_t, env_una_t)
        t2 = time.perf_counter()
        x_adv, info = pgd_attack(
            objective, x_t, fs=fs, budget=budget,
            steps=args.steps, step_scale=args.step_scale,
            random_start=True, restarts=args.restarts,
            generator=torch.Generator().manual_seed(0),
        )
        attack_seconds = time.perf_counter() - t2
        adv_scores = trf_scores(dec, x_adv.numpy(), env)
        adv_pred = binary_decisions(adv_scores)

        t3 = time.perf_counter()
        x_rnd = matched_random_noise(x_t, fs, budget, seed=0)
        rnd_scores = trf_scores(dec, x_rnd.numpy(), env)
        rnd_pred = binary_decisions(rnd_scores)
        random_seconds = time.perf_counter() - t3

        summ = attack_summary(y, clean_pred, adv_pred, rnd_pred)
        row = {
            "subject": subj,
            "fold": args.fold,
            "n_windows": int(len(y)),
            "clean_correct": int((clean_pred == y).sum()),
            "clean_accuracy": float(summ.clean_accuracy),
            "max_abs_score_change": float(np.max(np.abs(adv_scores - clean_scores))),
            "summary": asdict(summ),
            "attack_info": info,
            "fit_seconds": fit_s,
            "attack_seconds": attack_seconds,
            "random_seconds": random_seconds,
        }
        results.append(row)
        print(
            f"[{subj}] win={args.window:g}s psr={args.psr_db:g}dB n={len(y)} "
            f"clean={summ.clean_accuracy * 100:.1f}% "
            f"ASR={summ.asr * 100:.1f}% random={summ.random_wrong_rate * 100:.1f}% "
            f"excess={summ.excess_wrong_rate * 100:.1f}pp "
            f"change={summ.decision_change_rate * 100:.1f}% "
            f"t_attack={attack_seconds:.2f}s t_clean={attack_s:.2f}s",
            flush=True,
        )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"config": vars(args) | {"processed": str(processed)},
                                        "results": results}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
