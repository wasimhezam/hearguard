"""Measure added latency of the D2 runtime guard on the reference laptop CPU.

Per-window (2 s, 64-channel Fuglsang) timing of the runtime guard components:
cheap feature extraction, feature-vector assembly, per-subject standardisation,
logistic-regression scoring and threshold flagging. Also reports the M1 decoder
per-window latency and the combined per-window decision+guard latency for context.

Run single-threaded for a conservative (no-parallelism) estimate:
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src python scripts/bench_latency.py

Windows used: S1 fold-0 clean inner-validation windows (250 windows at 2 s), the
same development split used to lock the guard recipe. No outer test windows are
touched. Warm-up iterations are discarded; each window is timed in 5 passes and the
per-window median across passes is used for the median/p95 across windows.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

from hearguard.data.cache import load_trial_cache, load_window_cache
from hearguard.data.datasets import dataset_fs
from hearguard.guard import extract_guard_features, features_to_vector
from hearguard.guard_eval import (
    NON_PRIMARY_PSRS_DB,
    calibrate_from_target,
    feature_matrix,
    fit_guard_from_cache,
)
from hearguard.pipeline import fit_m1, map_fold_trials, subject_folds, trf_scores


def _lat_rows(n: int, x: np.ndarray, env: np.ndarray, scores: np.ndarray, cg, dec, fs: float):
    """One timing pass over n windows; returns per-window latency dict arrays."""
    rows = []
    for i in range(n):
        xi = x[i]
        si = scores[i]
        ei = env[i]
        t0 = time.perf_counter_ns()
        f = extract_guard_features(xi, fs, decision_scores=si)
        t1 = time.perf_counter_ns()
        v = features_to_vector(f)
        t2 = time.perf_counter_ns()
        z = (v - cg.mu) / cg.sd
        t3 = time.perf_counter_ns()
        p = float(cg.guard.pipeline.predict_proba(z.reshape(1, -1))[0, 1])
        t4 = time.perf_counter_ns()
        _ = p > cg.threshold
        t5 = time.perf_counter_ns()
        # Decoder reference: batch-of-one M1 decision on the same window.
        t6 = time.perf_counter_ns()
        _ = trf_scores(dec, xi[None], ei[None])
        t7 = time.perf_counter_ns()
        rows.append(
            (
                (t1 - t0) / 1e6,  # feature extraction
                (t2 - t1) / 1e6,  # vectorisation
                (t3 - t2) / 1e6,  # standardisation
                (t4 - t3) / 1e6,  # logistic score
                (t5 - t4) / 1e6,  # threshold flag
                (t5 - t0) / 1e6,  # total guard added
                (t7 - t6) / 1e6,  # M1 per-window decision
            )
        )
    return np.asarray(rows, dtype=np.float64)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="fuglsang")
    ap.add_argument("--processed", type=Path, default=Path("data/processed/fuglsang"))
    ap.add_argument("--window", type=float, default=2.0)
    ap.add_argument("--subject", default="S1")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument(
        "--guard-cache",
        type=Path,
        default=Path("data/processed/fuglsang/guard_source_features.npz"),
    )
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("results/latency/guard_latency.json"))
    args = ap.parse_args()
    torch.set_num_threads(max(1, args.threads))
    fs = dataset_fs(args.data)

    ws = load_window_cache(args.processed, args.window, args.subject)
    ids, eeg_by, env_by = load_trial_cache(args.processed, args.subject)
    split = subject_folds(args.subject, len(ids), 5, 0)[0]
    tr, va, te = map_fold_trials(split, ids)
    dec = fit_m1(eeg_by, env_by, tr, va, fs=fs)
    m = ws.trial_mask(va)
    x, env = ws.x[m], ws.env[m]
    scores = trf_scores(dec, x, env)
    guard = fit_guard_from_cache(args.guard_cache, args.subject)
    cg = calibrate_from_target(guard, feature_matrix(x, scores, fs), max_clean_abstention=0.14)
    n = len(x)

    # Warm-up (discarded).
    _ = _lat_rows(min(30, n), x, env, scores, cg, dec, fs)

    passes = []
    for r in range(args.repeats):
        order = np.random.default_rng(100 + r).permutation(n)
        passes.append(_lat_rows(n, x[order], env[order], scores[order], cg, dec, fs))
    # (repeats, n, 7) -> per-window median across repeats
    med = np.median(np.stack(passes, axis=0), axis=0)
    names = [
        "feature_extraction_ms",
        "vectorise_ms",
        "standardise_ms",
        "logistic_score_ms",
        "threshold_flag_ms",
        "guard_total_added_ms",
        "m1_decision_ms",
    ]
    summary = {}
    for j, name in enumerate(names):
        v = med[:, j]
        summary[name] = {
            "median": float(np.median(v)),
            "p95": float(np.quantile(v, 0.95)),
            "mean": float(v.mean()),
            "max": float(v.max()),
        }
    # Combined per-window decoder + guard (sum of per-window medians is a bound;
    # report the median of per-window sums).
    combined = med[:, 6] + med[:, 5]
    summary["decision_plus_guard_ms"] = {
        "median": float(np.median(combined)),
        "p95": float(np.quantile(combined, 0.95)),
        "mean": float(combined.mean()),
        "max": float(combined.max()),
    }
    out = {
        "config": {
            "data": args.data,
            "window_s": args.window,
            "subject": args.subject,
            "split": "fold 0 inner-validation (clean)",
            "n_windows": int(n),
            "repeats": int(args.repeats),
            "threads": int(args.threads),
            "torch_threads": int(torch.get_num_threads()),
            "guard_source_psrs_db": list(NON_PRIMARY_PSRS_DB),
            "calibration_max_clean_abstention": 0.14,
        },
        "env": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "torch": torch.__version__,
            "cpu_count": os.cpu_count(),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        },
        "summary": summary,
        "per_window_medians_ms": {name: med[:, j].tolist() for j, name in enumerate(names)},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out}")
    for name in names + ["decision_plus_guard_ms"]:
        s = summary[name]
        print(f"  {name:24s} median={s['median']:.3f} ms  p95={s['p95']:.3f} ms  max={s['max']:.3f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
