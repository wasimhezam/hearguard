"""Explore D1 adversarial-training variants on one development fold (S1 fold 0)."""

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
from hearguard.models.trf import TRFDecoder, margin_objective
from hearguard.pipeline import fit_m1, map_fold_trials, subject_folds, trf_scores


def fit_fixed(eeg_by, env_by, tr, va, fs, alpha):
    dec = TRFDecoder(fs=fs, lags_s=(0.0, 0.25), n_lags=int(round(0.25 * fs)) + 1, alpha=alpha)
    dec.fit_trials([eeg_by[t] for t in tr], [env_by[t][0] for t in tr],
                   [eeg_by[t] for t in va], [env_by[t][0] for t in va])
    return dec


def atk(dec, x, env, y, fs, steps, psr, seed):
    att = env[np.arange(len(y)), y]
    una = env[np.arange(len(y)), 1 - y]
    obj = margin_objective(dec, torch.as_tensor(att, dtype=torch.float32),
                           torch.as_tensor(una, dtype=torch.float32))
    xa, _ = pgd_attack(obj, torch.as_tensor(x), fs=fs, budget=AttackBudget(psr, (1.0, 8.0)),
                       steps=steps, step_scale=2.5, generator=torch.Generator().manual_seed(seed))
    return xa.numpy()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--psr-db", type=float, default=-10.0)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    fs = dataset_fs("fuglsang")
    proc = Path("data/processed/fuglsang")
    ws = load_window_cache(proc, 2.0, "S1")
    ids, eeg, env = load_trial_cache(proc, "S1")
    tr, va, te = map_fold_trials(subject_folds("S1", len(ids), 5, 0)[0], ids)
    dec = fit_m1(eeg, env, tr, va, fs=fs)
    m_te = ws.trial_mask(te)
    x_te, e_te, y_te = ws.x[m_te], ws.env[m_te], ws.y[m_te]
    clean_acc = np.mean(binary_decisions(trf_scores(dec, x_te, e_te)) == y_te)
    print(f"clean model test acc={clean_acc*100:.2f}% alpha={dec.alpha}")
    eeg_tr = np.stack([eeg[t] for t in tr]); env_tr = np.stack([env[t][0] for t in tr])
    una_tr = np.stack([env[t][1] for t in tr])
    xadv_tr, info = pgd_attack(
        margin_objective(dec, torch.as_tensor(env_tr), torch.as_tensor(una_tr)),
        torch.as_tensor(eeg_tr), fs=fs, budget=AttackBudget(args.psr_db, (1.0, 8.0)),
        steps=40, step_scale=2.5, generator=torch.Generator().manual_seed(11))
    xadv_tr = xadv_tr.numpy()

    variants = []
    for frac in (1.0, 0.5, 0.25):
        n_adv = int(round(len(tr) * frac))
        for alpha in (0.01, 0.1, 1.0, 10.0):
            variants.append((frac, alpha, n_adv))
    aug_eeg = dict(eeg); aug_env = dict(env)
    for i, t in enumerate(tr):
        aug_eeg[10_000 + t] = xadv_tr[i]; aug_env[10_000 + t] = env[t]
    for frac, alpha, n_adv in variants:
        use_tr = list(tr) + [10_000 + t for t in tr[:n_adv]]
        d = fit_fixed(aug_eeg, aug_env, use_tr, va, fs, alpha)
        clean_pred = binary_decisions(trf_scores(d, x_te, e_te))
        ca = accuracy_summary(y_te, clean_pred)
        xa = atk(d, x_te, e_te, y_te, fs, 40, args.psr_db, 7)
        aa = accuracy_summary(y_te, binary_decisions(trf_scores(d, xa, e_te)))
        # transfer attack from clean model
        xt = atk(dec, x_te, e_te, y_te, fs, 40, args.psr_db, 7)
        ta = accuracy_summary(y_te, binary_decisions(trf_scores(d, xt, e_te)))
        print(f"adv_frac={frac:.2f} alpha={alpha:<5g} clean_AT={ca['conservative_accuracy']*100:5.2f}% "
              f"adaptive_acc={aa['conservative_accuracy']*100:5.2f}% transfer_acc={ta['conservative_accuracy']*100:5.2f}%",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
