"""Build source-subject guard feature cache for D2/D4 (Fuglsang M1, 2 s windows).

For every subject: fit fold-0 M1 (inner-validation alpha), compute guard features on
fold-0 inner-validation clean windows and on matched band-limited Gaussian noise at
PSR [-30, -20, -10, -6, 0] dB and amplitude scaling x0.5/x1.5 (the latter two are
stored for diagnostics only; the confirmatory guard uses the non-primary PSRs).
Saves clean (N,12), noise (n_subj, 5, n_win, 12), scale (n_subj, 2, n_win, 12),
subject block order and per-window subject ids.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from hearguard.attacks.pgd import AttackBudget, matched_random_noise
from hearguard.data.cache import available_subjects, load_trial_cache, load_window_cache
from hearguard.data.datasets import dataset_fs
from hearguard.guard_eval import ALL_PSRS_DB, feature_matrix
from hearguard.pipeline import fit_m1, map_fold_trials, subject_folds, subject_index, trf_scores


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="fuglsang")
    ap.add_argument("--processed", type=Path, default=Path("data/processed/fuglsang"))
    ap.add_argument("--window", type=float, default=2.0)
    ap.add_argument("--max-windows", type=int, default=150)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("data/processed/fuglsang/guard_source_features.npz"))
    args = ap.parse_args()
    torch.set_num_threads(max(1, args.threads))
    fs = dataset_fs(args.data)
    subjects = available_subjects(args.processed, args.window)
    t0 = time.perf_counter()

    clean_by, noise_by, scale_by, ids_by = [], [], [], []
    for s in subjects:
        ws = load_window_cache(args.processed, args.window, s)
        ids, eeg, env = load_trial_cache(args.processed, s)
        split = subject_folds(s, len(ids), 5, 0)[0]
        tr, va, te = map_fold_trials(split, ids)
        dec = fit_m1(eeg, env, tr, va, fs=fs)
        m = ws.trial_mask(va)
        n = min(int(m.sum()), args.max_windows)
        x = ws.x[m][:n]
        e = ws.env[m][:n]
        sc = trf_scores(dec, x, e)
        clean_by.append(feature_matrix(x, sc, fs))
        rng = np.random.default_rng(subject_index(s))
        nz = []
        for psr in ALL_PSRS_DB:
            xb = matched_random_noise(
                torch.as_tensor(x), fs, AttackBudget(psr, (1.0, 8.0)),
                seed=int(rng.integers(1 << 30)),
            ).numpy()
            nz.append(feature_matrix(xb, trf_scores(dec, xb, e), fs))
        noise_by.append(np.stack(nz, axis=0))
        scv = []
        for scale in (0.5, 1.5):
            xb = x * scale
            scv.append(feature_matrix(xb, trf_scores(dec, xb, e), fs))
        scale_by.append(np.stack(scv, axis=0))
        ids_by.append(np.full(n, s, dtype=object))
        print(f"source {s}: {n} windows ({time.perf_counter()-t0:.1f}s)", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        subjects=np.array(subjects, dtype=object),
        clean=np.concatenate(clean_by, axis=0),
        noise=np.stack(noise_by, axis=0),
        scale=np.stack(scale_by, axis=0),
        subj=np.concatenate(ids_by, axis=0),
        psrs=np.array(ALL_PSRS_DB, dtype=np.float64),
    )
    print(f"wrote {args.out} ({time.perf_counter()-t0:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
