"""Quick guard feasibility check on one target subject (development only).

Builds source-subject clean + synthetic-anomaly features (fold-0 inner-validation
windows), trains a logistic guard, calibrates on the target's clean inner-validation
windows, and evaluates on target clean and PGD-attacked test windows. Compares global
vs per-subject feature standardisation.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from hearguard.attacks.pgd import AttackBudget, matched_random_noise, pgd_attack
from hearguard.data.cache import available_subjects, load_trial_cache, load_window_cache
from hearguard.data.datasets import dataset_fs
from hearguard.evaluation import accuracy_summary, apply_guard, binary_decisions
from hearguard.guard import RuntimeGuard, extract_guard_features, features_to_vector
from hearguard.models.trf import margin_objective
from hearguard.pipeline import fit_m1, map_fold_trials, subject_folds, subject_index, trf_scores


def feats(x, scores, fs):
    out = []
    for i in range(len(x)):
        f = extract_guard_features(x[i], fs, decision_scores=scores[i])
        out.append(features_to_vector(f))
    return np.stack(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="S1")
    ap.add_argument("--window", type=float, default=2.0)
    ap.add_argument("--max-windows", type=int, default=150)
    ap.add_argument("--psr-db", type=float, default=-10.0)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(max(1, args.threads))
    fs = dataset_fs("fuglsang")
    proc = Path("data/processed/fuglsang")
    subjects = available_subjects(proc, args.window)
    t0 = time.perf_counter()

    # Source data: fold-0 validation windows for each subject.
    src: list[tuple[str, np.ndarray, np.ndarray]] = []
    for s in subjects:
        ws = load_window_cache(proc, args.window, s)
        ids, eeg, env = load_trial_cache(proc, s)
        split = subject_folds(s, len(ids), 5, 0)[0]
        tr, va, te = map_fold_trials(split, ids)
        dec = fit_m1(eeg, env, tr, va, fs=fs)
        m = ws.trial_mask(va)
        x = ws.x[m][: args.max_windows]
        e = ws.env[m][: args.max_windows]
        y = ws.y[m][: args.max_windows]
        sc = trf_scores(dec, x, e)
        clean = feats(x, sc, fs)
        rng = np.random.default_rng(subject_index(s))
        variants = []
        for psr in (-30.0, -20.0, -10.0, -6.0, 0.0):
            xb = matched_random_noise(torch.as_tensor(x), fs, AttackBudget(psr, (1.0, 8.0)),
                                      seed=int(rng.integers(1 << 30)))
            variants.append(feats(xb.numpy(), trf_scores(dec, xb.numpy(), e), fs))
        for scale in (0.5, 1.5):
            xb = x * scale
            variants.append(feats(xb, trf_scores(dec, xb, e), fs))
        src.append((s, clean, np.concatenate(variants, axis=0)))
        print(f"source {s} done ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Target data: fold 0, test windows.
    ws = load_window_cache(proc, args.window, args.target)
    ids, eeg, env = load_trial_cache(proc, args.target)
    split = subject_folds(args.target, len(ids), 5, 0)[0]
    tr, va, te = map_fold_trials(split, ids)
    dec = fit_m1(eeg, env, tr, va, fs=fs)
    m_va, m_te = ws.trial_mask(va), ws.trial_mask(te)
    x_va = ws.x[m_va][: args.max_windows]
    e_va = ws.env[m_va][: args.max_windows]
    s_va = trf_scores(dec, x_va, e_va)
    x_te = ws.x[m_te][: args.max_windows]
    e_te = ws.env[m_te][: args.max_windows]
    y_te = ws.y[m_te][: args.max_windows]
    s_te = trf_scores(dec, x_te, e_te)
    clean_pred = binary_decisions(s_te)

    att = e_te[np.arange(len(y_te)), y_te]
    una = e_te[np.arange(len(y_te)), 1 - y_te]
    obj = margin_objective(dec, torch.as_tensor(att, dtype=torch.float32),
                           torch.as_tensor(una, dtype=torch.float32))
    x_adv, _ = pgd_attack(obj, torch.as_tensor(x_te), fs=fs,
                          budget=AttackBudget(args.psr_db, (1.0, 8.0)),
                          steps=args.steps, step_scale=2.5,
                          generator=torch.Generator().manual_seed(0))
    x_adv = x_adv.numpy()
    s_adv = trf_scores(dec, x_adv, e_te)
    adv_pred = binary_decisions(s_adv)

    f_va = feats(x_va, s_va, fs)
    f_te = feats(x_te, s_te, fs)
    f_adv = feats(x_adv, s_adv, fs)

    for mode in ("global", "subject"):
        tr_clean, tr_anom = [], []
        for s, clean, anom in src:
            if mode == "subject":
                mu, sd = clean.mean(0), clean.std(0).clip(1e-8)
                clean = (clean - mu) / sd
                anom = (anom - mu) / sd
            tr_clean.append(clean)
            tr_anom.append(anom)
        tr_clean = np.concatenate(tr_clean)
        tr_anom = np.concatenate(tr_anom)
        va_f, te_f, adv_f = f_va.copy(), f_te.copy(), f_adv.copy()
        if mode == "subject":
            mu, sd = f_va.mean(0), f_va.std(0).clip(1e-8)
            va_f = (va_f - mu) / sd
            te_f = (te_f - mu) / sd
            adv_f = (adv_f - mu) / sd
        X = np.concatenate([tr_clean, tr_anom])
        lab = np.concatenate([np.zeros(len(tr_clean)), np.ones(len(tr_anom))])
        guard = RuntimeGuard().fit(X, lab)
        guard.calibrate(va_f, max_clean_abstention=0.15)
        auc_clean_adv = roc_auc_score(np.r_[np.zeros(len(te_f)), np.ones(len(adv_f))],
                                      np.r_[guard.anomaly_score(te_f), guard.anomaly_score(adv_f)])
        flag_clean = guard.flags(te_f)
        flag_adv = guard.flags(adv_f)
        guarded = apply_guard(adv_pred, flag_adv)
        summ = accuracy_summary(y_te, guarded)
        elig = clean_pred == y_te
        guarded_asr = float(np.mean(guarded[elig] == 1 - y_te[elig]))
        print(
            f"[{mode}] AUC={auc_clean_adv:.3f} clean_flag={flag_clean.mean()*100:.1f}% "
            f"adv_flag={flag_adv.mean()*100:.1f}% clean_acc={summ['conservative_accuracy']*100:.1f}% "
            f"coverage={summ['coverage']*100:.1f}% guarded_ASR={guarded_asr*100:.1f}%",
            flush=True,
        )
    print(f"total {time.perf_counter()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
