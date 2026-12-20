"""A3 calibration label poisoning (M1 primary), frozen protocol §6.

For each outer fold: the trial-level 5-fold split of 60 trials gives 38 outer-training
trials, 10 inner-validation trials and 12 outer-test trials. Draw 30 calibration trials
from the 38 outer-training trials, leave the remaining 8 training + 10 inner-validation
trials (18 total) for clean alpha selection, and never touch the outer test fold.
(Protocol prose said 36 training / 6 remaining / 12 inner-validation; the actual split
sizes are 38 / 8 / 10, a count-only erratum recorded in docs/day1_log.md.) Poisoning
swaps attended/unattended envelopes of a nested random subset of the 30 calibration
trials (p = 0, 1, 5, 10, 20%; primary 10%). The Gram matrix of the clean EEG design is
shared across poisoning levels; only the target vector changes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from hearguard.data.cache import available_subjects, load_trial_cache, load_window_cache
from hearguard.data.datasets import dataset_fs
from hearguard.evaluation import accuracy_summary, binary_decisions
from hearguard.models.trf import TRFDecoder, pearson
from hearguard.pipeline import map_fold_trials, subject_folds, subject_index, trf_scores
from hearguard.stats import bootstrap_ci


def _stack_x(dec: TRFDecoder, trials, eeg_by) -> torch.Tensor:
    xs = []
    for t in trials:
        e = torch.as_tensor(np.asarray(eeg_by[t]), dtype=torch.float64)
        xs.append(dec._design(e))
    return torch.cat(xs, dim=0)


def _target_vector(dec: TRFDecoder, trials, env_att_by) -> torch.Tensor:
    ys = []
    for t in trials:
        v = np.asarray(env_att_by[t])
        if v.ndim == 2:
            v = v[0]
        ys.append(dec._target(torch.as_tensor(v, dtype=torch.float64)))
    y = torch.cat(ys)
    return (y - y.mean()) / y.std().clamp_min(1e-8)


def _solve_from_gram(gram: torch.Tensor, rhs: torch.Tensor, alphas):
    p = gram.shape[0] - 1
    out = []
    for alpha in alphas:
        reg = torch.zeros((p + 1,), dtype=gram.dtype)
        reg[:p] = float(alpha)
        sol = torch.linalg.solve(gram + torch.diag(reg), rhs)
        out.append((sol[:p], float(sol[p]), float(alpha)))
    return out


def _score_trials(dec: TRFDecoder, trials, eeg_by, env_by) -> float:
    e = np.stack([np.asarray(eeg_by[t]) for t in trials])
    v = np.stack([np.asarray(env_by[t])[0] if np.asarray(env_by[t]).ndim == 2 else np.asarray(env_by[t])
                  for t in trials])
    return float(dec.score(e, v))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="fuglsang", choices=["fuglsang", "imperial"])
    ap.add_argument("--processed", type=Path, default=None)
    ap.add_argument("--window", type=float, default=2.0)
    ap.add_argument("--subjects", nargs="*", default=None)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--fold-seed", type=int, default=0)
    ap.add_argument("--calibration-trials", type=int, default=30)
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.0, 0.01, 0.05, 0.10, 0.20])
    ap.add_argument("--primary-fraction", type=float, default=0.10)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0, 100.0])
    ap.add_argument("--lags", type=float, nargs=2, default=[0.0, 0.25])
    ap.add_argument("--threads", type=int, default=int(os.environ.get("HEARGUARD_THREADS", "4")))
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--resume", action="store_true", help="reuse completed per-subject part files")
    args = ap.parse_args(argv)
    torch.set_num_threads(max(1, args.threads))
    processed = args.processed or Path("data/processed") / args.data
    fs = dataset_fs(args.data)
    subjects = args.subjects or available_subjects(processed, args.window)
    out_dir = args.out_dir or Path("results/attacks") / args.data / f"m1_win{args.window:g}s"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.subjects:
        if len(subjects) > 2:
            prefix = f"a3_{subjects[0]}-{subjects[-1]}"
        else:
            prefix = f"a3_{'_'.join(subjects)}"
    else:
        prefix = "a3_results"
    part_dir = out_dir / "parts"
    part_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    per_subject: dict = {}
    all_folds: list[dict] = []
    for subj in subjects:
        t_sub = time.time()
        part_path = part_dir / f"{prefix}_{subj}.json"
        if args.resume and part_path.exists():
            part = json.loads(part_path.read_text())
            per_subject[subj] = part["per_subject"]
            all_folds.extend(part["folds"])
            print(f"[{subj}] resumed from {part_path}", flush=True)
            continue
        ws = load_window_cache(processed, args.window, subj)
        ids, eeg_by, env_by = load_trial_cache(processed, subj)
        folds = subject_folds(subj, len(ids), args.n_folds, args.fold_seed)
        fold_rows: list[dict] = []
        preds_by_frac: dict[float, dict[str, list[np.ndarray]]] = {
            f: {"pred": [], "y": []} for f in args.fractions
        }
        for split in folds:
            tr, va, te = map_fold_trials(split, ids)
            rng = np.random.default_rng(subject_index(subj) * 1000 + int(split.fold) * 7 + 13)
            cal = sorted(rng.choice(np.asarray(tr), size=args.calibration_trials, replace=False).tolist())
            val_trials = sorted(set(tr) - set(cal) | set(va))
            n_lags = int(round((args.lags[1] - args.lags[0]) * fs)) + 1
            dec = TRFDecoder(fs=fs, lags_s=tuple(args.lags), n_lags=n_lags,
                             alphas=tuple(args.alphas))
            x = _stack_x(dec, cal, eeg_by)
            dec.feat_mean = x.mean(dim=0)
            dec.feat_std = x.std(dim=0).clamp_min(1e-8)
            x_std = (x - dec.feat_mean) / dec.feat_std
            n = float(x_std.shape[0])
            p = x_std.shape[1]
            gram = torch.empty((p + 1, p + 1), dtype=x_std.dtype)
            gram[:p, :p] = (x_std.T @ x_std) / n
            mean_x = x_std.mean(dim=0)
            gram[:p, p] = mean_x; gram[p, :p] = mean_x; gram[p, p] = 1.0
            perm = rng.permutation(len(cal))
            m_te = ws.trial_mask(te)
            for frac in args.fractions:
                k = int(round(frac * len(cal)))
                poisoned = set(int(cal[i]) for i in perm[:k])
                # swap the attended envelope for poisoned calibration trials
                env_att = {}
                for t in cal:
                    env_att[t] = env_by[t][0] if t not in poisoned else env_by[t][1]
                y = _target_vector(dec, cal, env_att)
                rhs = torch.empty((p + 1,), dtype=x_std.dtype)
                rhs[:p] = (x_std.T @ y) / n
                rhs[p] = y.mean()
                best = None
                for w, b, alpha in _solve_from_gram(gram, rhs, args.alphas):
                    dec.w, dec.bias, dec.alpha = w, b, alpha
                    val_score = _score_trials(dec, val_trials, eeg_by, env_by)
                    if best is None or val_score > best[0]:
                        best = (val_score, alpha, w.clone(), b)
                _, dec.alpha, dec.w, dec.bias = best
                s_te = trf_scores(dec, ws.x[m_te], ws.env[m_te])
                pred = binary_decisions(s_te)
                acc = accuracy_summary(ws.y[m_te], pred)
                row = {
                    "subject": subj, "fold": int(split.fold), "fraction": float(frac),
                    "n_poisoned": int(k), "n_calibration": int(len(cal)),
                    "n_alpha_selection_trials": int(len(val_trials)),
                    "n_windows": int(m_te.sum()), "alpha": float(dec.alpha),
                    "accuracy": float(acc["conservative_accuracy"]),
                    "selective_accuracy": float(acc["selective_accuracy"]),
                    "coverage": float(acc["coverage"]),
                    "clean_accuracy_fold": None,
                }
                fold_rows.append(row); all_folds.append(row)
                d = preds_by_frac[float(frac)]
                d["pred"].append(pred); d["y"].append(ws.y[m_te])
            # fill clean reference for reporting convenience
            clean_rows = [r for r in fold_rows if r["fold"] == split.fold and r["fraction"] == 0.0]
            if clean_rows:
                for r in fold_rows:
                    if r["fold"] == split.fold:
                        r["clean_accuracy_fold"] = clean_rows[0]["accuracy"]
        subj_summary = {}
        for frac in args.fractions:
            d = preds_by_frac[float(frac)]
            y = np.concatenate(d["y"]); pred = np.concatenate(d["pred"])
            acc = accuracy_summary(y, pred)
            subj_summary[str(float(frac))] = {
                "n_poisoned_per_fold": [int(r["n_poisoned"]) for r in fold_rows if r["fraction"] == float(frac)],
                "n_windows": int(len(y)),
                "accuracy": float(acc["conservative_accuracy"]),
                "selective_accuracy": float(acc["selective_accuracy"]),
                "coverage": float(acc["coverage"]),
            }
        clean_acc = subj_summary["0.0"]["accuracy"]
        for frac in args.fractions:
            subj_summary[str(float(frac))]["drop_vs_clean_pp"] = float(
                (clean_acc - subj_summary[str(float(frac))]["accuracy"]) * 100.0
            )
        per_subject[subj] = subj_summary
        part_path.write_text(
            json.dumps(
                {
                    "subject": subj,
                    "per_subject": subj_summary,
                    "folds": [r for r in fold_rows],
                    "finished_unix": int(time.time()),
                },
                indent=2,
            )
        )
        prim = subj_summary[str(float(args.primary_fraction))]
        print(
            f"[{subj}] clean={clean_acc*100:.2f}%  primary {args.primary_fraction*100:g}% "
            f"acc={prim['accuracy']*100:.2f}% drop={prim['drop_vs_clean_pp']:.2f}pp "
            f"({time.time()-t_sub:.1f}s)",
            flush=True,
        )

    dataset_summary = {}
    for frac in args.fractions:
        key = str(float(frac))
        accs = np.array([per_subject[s][key]["accuracy"] for s in subjects])
        drops = np.array([per_subject[s][key]["drop_vs_clean_pp"] for s in subjects])
        ci = bootstrap_ci(drops, n_boot=10000, seed=0)
        dataset_summary[key] = {
            "accuracy": {
                "values": {s: float(per_subject[s][key]["accuracy"]) for s in subjects},
                "mean": float(accs.mean()), "sd": float(accs.std(ddof=1)) if len(accs) > 1 else 0.0,
            },
            "drop_vs_clean_pp": {
                "values": {s: float(per_subject[s][key]["drop_vs_clean_pp"]) for s in subjects},
                "mean": float(drops.mean()), "sd": float(drops.std(ddof=1)) if len(drops) > 1 else 0.0,
                "ci95": [float(ci["lo"]), float(ci["hi"])],
            },
        }
        print(f"[summary {frac*100:g}%] acc={accs.mean()*100:.2f}% "
              f"drop={drops.mean():.2f}pp CI95=[{ci['lo']:.2f},{ci['hi']:.2f}]", flush=True)

    result = {
        "config": {
            "data": args.data, "model": "m1", "window_s": args.window,
            "subjects": subjects, "fractions": list(map(float, args.fractions)),
            "primary_fraction": float(args.primary_fraction),
            "calibration_trials": args.calibration_trials,
            "split_sizes_per_fold": {"train": 38, "inner_val": 10, "test": 12,
                                     "calibration": int(args.calibration_trials),
                                     "alpha_selection": 18},
            "n_folds": args.n_folds, "fold_seed": args.fold_seed,
            "alphas": list(map(float, args.alphas)), "lags_s": list(map(float, args.lags)),
            "pre_registration": "prereg-v1 (tag prereg-v1, 2026-12-19)",
        },
        "per_subject": per_subject, "folds": all_folds, "summary": dataset_summary,
        "elapsed_seconds": time.time() - t_start, "finished_unix": int(time.time()),
    }
    out_path = out_dir / f"{prefix}.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(f"[done] wrote {out_path} ({result['elapsed_seconds']:.1f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
