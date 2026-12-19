"""Cache guard features for source subjects and one target, then compare detectors."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hearguard.attacks.pgd import AttackBudget, matched_random_noise, pgd_attack
from hearguard.data.cache import available_subjects, load_trial_cache, load_window_cache
from hearguard.data.datasets import dataset_fs
from hearguard.evaluation import binary_decisions
from hearguard.guard import extract_guard_features, features_to_vector
from hearguard.models.trf import margin_objective
from hearguard.pipeline import fit_m1, map_fold_trials, subject_folds, subject_index, trf_scores


def feats(x, scores, fs):
    return np.stack([features_to_vector(extract_guard_features(x[i], fs, decision_scores=scores[i]))
                     for i in range(len(x))])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="S1")
    ap.add_argument("--window", type=float, default=2.0)
    ap.add_argument("--max-windows", type=int, default=150)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    fs = dataset_fs("fuglsang")
    proc = Path("data/processed/fuglsang")
    cache_path = Path("/tmp/opencode/guard_feature_cache.npz")
    if cache_path.exists():
        d = np.load(cache_path, allow_pickle=True)
        data = {k: d[k] for k in d.files}
    else:
        data = {"subjects": np.array(available_subjects(proc, args.window), dtype=object)}
        t0 = time.perf_counter()
        clean_by, noise_by, scale_by, subj_by = [], [], [], []
        psrs = [-30.0, -20.0, -10.0, -6.0, 0.0]
        for s in data["subjects"]:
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
            clean_by.append(feats(x, sc, fs))
            rng = np.random.default_rng(subject_index(s))
            nz = []
            for psr in psrs:
                xb = matched_random_noise(torch.as_tensor(x), fs, AttackBudget(psr, (1.0, 8.0)),
                                          seed=int(rng.integers(1 << 30)))
                nz.append(feats(xb.numpy(), trf_scores(dec, xb.numpy(), e), fs))
            noise_by.append(np.stack(nz))  # (5, n, 12)
            scv = []
            for scale in (0.5, 1.5):
                xb = x * scale
                scv.append(feats(xb, trf_scores(dec, xb, e), fs))
            scale_by.append(np.stack(scv))
            subj_by.append(np.full(len(x), s, dtype=object))
            print(f"source {s} ({time.perf_counter()-t0:.1f}s)", flush=True)
        data["clean"] = np.concatenate(clean_by)
        data["noise"] = np.concatenate(noise_by)  # (n_subj, 5, n_win, 12)
        data["scale"] = np.concatenate(scale_by)
        data["subj"] = np.concatenate(subj_by)
        data["psrs"] = np.array(psrs)
        np.savez_compressed(cache_path, **data)
        print("cached", cache_path)

    # Target features for fold 0: clean val, clean test, attacked test, random test.
    ws = load_window_cache(proc, args.window, args.target)
    ids, eeg, env = load_trial_cache(proc, args.target)
    split = subject_folds(args.target, len(ids), 5, 0)[0]
    tr, va, te = map_fold_trials(split, ids)
    dec = fit_m1(eeg, env, tr, va, fs=fs)
    m_va, m_te = ws.trial_mask(va), ws.trial_mask(te)
    x_va=ws.x[m_va][:args.max_windows]; e_va=ws.env[m_va][:args.max_windows]; y_va=ws.y[m_va][:args.max_windows]
    x_te=ws.x[m_te][:args.max_windows]; e_te=ws.env[m_te][:args.max_windows]; y_te=ws.y[m_te][:args.max_windows]
    s_va=trf_scores(dec,x_va,e_va); s_te=trf_scores(dec,x_te,e_te)
    att=e_te[np.arange(len(y_te)),y_te]; una=e_te[np.arange(len(y_te)),1-y_te]
    obj=margin_objective(dec,torch.as_tensor(att,dtype=torch.float32),torch.as_tensor(una,dtype=torch.float32))
    x_adv,info=pgd_attack(obj,torch.as_tensor(x_te),fs=fs,budget=AttackBudget(-10.0,(1.0,8.0)),steps=40,
                          step_scale=2.5,generator=torch.Generator().manual_seed(subject_index(args.target)*100))
    x_adv=x_adv.numpy(); s_adv=trf_scores(dec,x_adv,e_te)
    x_rnd=matched_random_noise(torch.as_tensor(x_te),fs,AttackBudget(-10.0,(1.0,8.0)),seed=subject_index(args.target)*100+1).numpy()
    s_rnd=trf_scores(dec,x_rnd,e_te)
    f_va=feats(x_va,s_va,fs)
    f_te=feats(x_te,s_te,fs)
    f_adv=feats(x_adv,s_adv,fs)
    f_rnd=feats(x_rnd,s_rnd,fs)

    clean = np.asarray(data["clean"]).reshape(-1, 12)
    noise = np.asarray(data["noise"]).reshape(-1, 5, 12)
    scale = np.asarray(data["scale"]).reshape(-1, 2, 12)
    subj = np.asarray(data["subj"], dtype=str)
    keep = subj != args.target

    def std_pairs(mode):
        if mode == "global":
            Xc, Nz, Sc = clean[keep], noise[keep], scale[keep]
            fv, ft, fa, fr = f_va, f_te, f_adv, f_rnd
        else:
            Xc_list, Nz_list, Sc_list = [], [], []
            for s in np.unique(subj[keep]):
                m = keep & (subj == s)
                mu, sd = clean[m].mean(0), clean[m].std(0).clip(1e-8)
                Xc_list.append((clean[m] - mu) / sd)
                Nz_list.append((noise[m] - mu) / sd)
                Sc_list.append((scale[m] - mu) / sd)
            Xc = np.concatenate(Xc_list)
            Nz = np.concatenate(Nz_list)
            Sc = np.concatenate(Sc_list)
            mu, sd = f_va.mean(0), f_va.std(0).clip(1e-8)
            fv, ft, fa, fr = (f_va - mu) / sd, (f_te - mu) / sd, (f_adv - mu) / sd, (f_rnd - mu) / sd
        return Xc, Nz, Sc, fv, ft, fa, fr

    for mode in ("global", "subject"):
        Xc, Nz, Sc, fv, ft, fa, fr = std_pairs(mode)
        configs = {
            "all_noise_scale": np.concatenate([Nz.reshape(-1, 12), Sc.reshape(-1, 12)]),
            "noise_all": Nz.reshape(-1, 12),
            "noise_excl0": Nz[:, :4].reshape(-1, 12),
            "noise_-20_-6": Nz[:, [1, 3]].reshape(-1, 12),
            "noise_-10": Nz[:, 2].reshape(-1, 12),
            "scale_only": Sc.reshape(-1, 12),
        }
        for name, anom in configs.items():
            X = np.concatenate([Xc, anom])
            lab = np.r_[np.zeros(len(Xc)), np.ones(len(anom))]
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
            clf.fit(X, lab)
            sc_te = clf.predict_proba(ft)[:, 1]; sc_fv = clf.predict_proba(fv)[:, 1]
            thr = np.quantile(sc_fv, 0.85, method="higher")
            auc_adv = roc_auc_score(np.r_[np.zeros(len(ft)), np.ones(len(fa))], np.r_[sc_te, clf.predict_proba(fa)[:, 1]])
            auc_rnd = roc_auc_score(np.r_[np.zeros(len(ft)), np.ones(len(fr))], np.r_[sc_te, clf.predict_proba(fr)[:, 1]])
            print(f"[{mode:7s}] {name:15s} n_anom={len(anom):6d} AUC_pgd={auc_adv:.3f} AUC_rnd={auc_rnd:.3f} "
                  f"flag_clean={(sc_te>thr).mean()*100:4.1f}% flag_pgd={(clf.predict_proba(fa)[:,1]>thr).mean()*100:4.1f}% "
                  f"flag_rnd={(clf.predict_proba(fr)[:,1]>thr).mean()*100:4.1f}%", flush=True)
        # Target-trained oracle (upper bound) using clean val + PGD val? Use test split in-sample.
        X = np.r_[ft, fa]; lab = np.r_[np.zeros(len(ft)), np.ones(len(fa))]
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")).fit(X, lab)
        print(f"[{mode:7s}] oracle target in-sample AUC={roc_auc_score(lab, clf.predict_proba(X)[:,1]):.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
