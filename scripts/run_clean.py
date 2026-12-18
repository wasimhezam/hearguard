"""Clean within-subject 5-fold evaluation for M1 (TRF) or M2 (match-mismatch EEGNet).

Examples
--------
Pilot (2 Imperial subjects, M1, 2 s windows):
    PYTHONPATH=src .venv/bin/python scripts/run_clean.py \
        --data imperial --model m1 --window 2 --subjects sub-000 sub-001

Full run:
    PYTHONPATH=src .venv/bin/python scripts/run_clean.py --data fuglsang --model m1 --window 2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from hearguard.data.cache import (
    available_subjects,
    load_trial_cache,
    load_window_cache,
)
from hearguard.pipeline import (
    DecisionScore,
    evaluate_m1_subject,
    evaluate_m2_subject,
    subject_folds,
    subject_index,
)
from hearguard.stats import bootstrap_ci


def _summary_line(values: list[float]) -> str:
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    if v.size == 0:
        return "n=0"
    ci = bootstrap_ci(v, n_boot=2000, seed=0)
    sd = float(v.std(ddof=1)) if v.size > 1 else 0.0
    return (f"mean={v.mean() * 100:.2f}%  sd={sd * 100:.2f}  "
            f"95% subject-bootstrap CI [{ci['lo'] * 100:.2f}, {ci['hi'] * 100:.2f}]  n={v.size}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, choices=["imperial", "fuglsang"])
    ap.add_argument("--processed", type=Path, default=None)
    ap.add_argument("--model", required=True, choices=["m1", "m2"])
    ap.add_argument("--window", type=float, default=2.0)
    ap.add_argument("--subjects", nargs="*", default=None)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--fold-seed", type=int, default=0)
    # M1 options
    ap.add_argument("--lags", type=float, nargs=2, default=[0.0, 0.25], metavar=("LO_S", "HI_S"))
    ap.add_argument("--n-lags", type=int, default=0, help="0 = auto from fs and lag range")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0, 100.0])
    # M2 options
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--temporal-kernel-s", type=float, default=0.25)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    processed = args.processed or Path("data/processed") / args.data
    subjects = args.subjects or available_subjects(processed, args.window)
    if not subjects:
        raise SystemExit(f"no cached windows for {processed} at window {args.window:g}s")
    out_dir = args.out_dir or Path("results/clean") / args.data / f"{args.model}_win{args.window:g}s"
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    config = {
        "data": args.data,
        "model": args.model,
        "window_s": args.window,
        "subjects": subjects,
        "n_folds": args.n_folds,
        "fold_seed": args.fold_seed,
        "processed": str(processed),
        "lags_s": args.lags if args.model == "m1" else None,
        "n_lags": (args.n_lags or None) if args.model == "m1" else None,
        "alphas": args.alphas if args.model == "m1" else None,
        "seeds": args.seeds if args.model == "m2" else None,
        "epochs": args.epochs if args.model == "m2" else None,
        "patience": args.patience if args.model == "m2" else None,
        "batch_size": args.batch_size if args.model == "m2" else None,
        "lr": args.lr if args.model == "m2" else None,
        "weight_decay": args.weight_decay if args.model == "m2" else None,
        "temporal_kernel_s": args.temporal_kernel_s if args.model == "m2" else None,
    }

    all_folds: list[dict] = []
    subject_scores: dict = {}
    for subj in subjects:
        ws = load_window_cache(processed, args.window, subj)
        if ws.x.shape[1] == 0:
            raise SystemExit(f"empty windows for {subj}")
        if args.verbose or True:
            fs_note = ""
            print(f"[{subj}] windows={len(ws)} trials={len(np.unique(ws.trial))} "
                  f"channels={ws.x.shape[1]} fs={fs_note}", flush=True)
        if args.model == "m1":
            # fs and channel count come from the dataset config
            from hearguard.data.datasets import dataset_fs

            fs = dataset_fs(args.data)
            _, eeg_by_trial, env_by_trial = load_trial_cache(processed, subj)
            rows, pooled = evaluate_m1_subject(
                ws, eeg_by_trial, env_by_trial, fs=fs, subject=subj,
                n_folds=args.n_folds, fold_seed=args.fold_seed,
                lags_s=tuple(args.lags), n_lags=args.n_lags or None,
                alphas=tuple(args.alphas),
            )
            all_folds.extend(rows)
            subject_scores[subj] = asdict(pooled)
            print(f"  -> M1 pooled clean acc {pooled.conservative_accuracy * 100:.2f}% "
                  f"(sel {pooled.selective_accuracy * 100:.2f}%, cov {pooled.coverage * 100:.1f}%) "
                  f"alpha per fold {[r['alpha'] for r in rows]}", flush=True)
        else:
            from hearguard.data.datasets import dataset_fs

            fs = dataset_fs(args.data)
            per_seed = evaluate_m2_subject(
                ws, fs=fs, subject=subj, seeds=tuple(args.seeds),
                n_folds=args.n_folds, fold_seed=args.fold_seed,
                max_epochs=args.epochs, patience=args.patience,
                batch_size=args.batch_size, lr=args.lr,
                weight_decay=args.weight_decay,
                temporal_kernel_s=args.temporal_kernel_s,
                verbose=args.verbose,
            )
            entry = {}
            for seed, (rows, pooled) in per_seed.items():
                all_folds.extend(rows)
                entry[f"seed_{seed}"] = asdict(pooled)
                print(f"  -> M2 seed={seed} pooled clean acc "
                      f"{pooled.conservative_accuracy * 100:.2f}% "
                      f"(sel {pooled.selective_accuracy * 100:.2f}%, "
                      f"cov {pooled.coverage * 100:.1f}%)", flush=True)
            # subject-level mean across seeds (primary seed separately reported)
            entry["mean_across_seeds"] = float(np.mean(
                [entry[f"seed_{s}"]["conservative_accuracy"] for s in args.seeds]
            ))
            subject_scores[subj] = entry

    # summaries
    summary: dict = {}
    if args.model == "m1":
        accs = [subject_scores[s]["conservative_accuracy"] for s in subjects]
        sel = [subject_scores[s]["selective_accuracy"] for s in subjects]
        cov = [subject_scores[s]["coverage"] for s in subjects]
        summary = {
            "conservative_accuracy": {
                "values": dict(zip(subjects, accs)),
                **bootstrap_ci(np.asarray(accs, dtype=float), n_boot=10_000, seed=0),
                "sd": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
            },
            "selective_accuracy": {
                "values": dict(zip(subjects, sel)),
                **bootstrap_ci(np.asarray(sel, dtype=float), n_boot=10_000, seed=0),
            },
            "coverage": {
                "values": dict(zip(subjects, cov)),
                **bootstrap_ci(np.asarray(cov, dtype=float), n_boot=10_000, seed=0),
            },
        }
        print(f"\n[summary] {args.data} M1 win={args.window:g}s conservative accuracy: "
              f"{_summary_line(accs)}")
    else:
        for s in args.seeds:
            accs = [subject_scores[sub][f"seed_{s}"]["conservative_accuracy"] for sub in subjects]
            print(f"[summary] {args.data} M2 win={args.window:g}s seed={s}: {_summary_line(accs)}")
        mean_accs = [subject_scores[sub]["mean_across_seeds"] for sub in subjects]
        summary = {
            "mean_across_seeds": {
                "values": dict(zip(subjects, mean_accs)),
                **bootstrap_ci(np.asarray(mean_accs, dtype=float), n_boot=10_000, seed=0),
                "sd": float(np.std(mean_accs, ddof=1)) if len(mean_accs) > 1 else 0.0,
            },
            "per_seed": {
                str(s): {
                    "values": dict(zip(subjects, [
                        subject_scores[sub][f"seed_{s}"]["conservative_accuracy"] for sub in subjects
                    ])),
                    **bootstrap_ci(np.asarray([
                        subject_scores[sub][f"seed_{s}"]["conservative_accuracy"] for sub in subjects
                    ], dtype=float), n_boot=10_000, seed=0),
                }
                for s in args.seeds
            },
        }
        print(f"[summary] {args.data} M2 win={args.window:g}s mean over seeds: "
              f"{_summary_line(mean_accs)}")

    result = {
        "config": config,
        "subject_scores": subject_scores,
        "summary": summary,
        "folds": all_folds,
        "elapsed_seconds": time.time() - t_start,
        "finished_unix": int(time.time()),
    }
    out_path = out_dir / ("results.json" if not args.subjects else "pilot_results.json")
    out_path.write_text(json.dumps(result, indent=2))
    print(f"[done] wrote {out_path} ({result['elapsed_seconds']:.1f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
