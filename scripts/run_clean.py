"""Clean within-subject 5-fold evaluation for M1 (TRF) or M2 (match-mismatch EEGNet).

Examples
--------
Pilot (2 Imperial subjects, M1, 2 s windows):
    PYTHONPATH=src .venv/bin/python scripts/run_clean.py \\
        --data imperial --model m1 --window 2 --subjects sub-000 sub-001

Pre-freeze validation-only selection (skips outer-test scoring):
    PYTHONPATH=src .venv/bin/python scripts/run_clean.py \\
        --data fuglsang --model m1 --window 2 --validation-only

Full confirmatory run (after prereg freeze):
    PYTHONPATH=src .venv/bin/python scripts/run_clean.py --data fuglsang --model m1 --window 2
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

from hearguard.data.cache import (
    available_subjects,
    load_trial_cache,
    load_window_cache,
)
from hearguard.pipeline import (
    evaluate_m1_subject,
    evaluate_m2_subject,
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


def _score_block(values: dict[str, float]) -> dict:
    arr = np.asarray(list(values.values()), dtype=float)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return {"values": values, "n": 0}
    return {
        "values": values,
        **bootstrap_ci(finite, n_boot=10_000, seed=0),
        "sd": float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0,
    }


def _m1_summary(subject_scores: dict, subjects: list[str], split: str) -> dict:
    def col(field: str) -> dict[str, float]:
        return {s: float(subject_scores[s][split][field]) for s in subjects}

    return {
        "split": split,
        "conservative_accuracy": _score_block(col("conservative_accuracy")),
        "selective_accuracy": _score_block(col("selective_accuracy")),
        "coverage": _score_block(col("coverage")),
    }


def _m2_summary(
    subject_scores: dict, subjects: list[str], seeds: list[int], split: str
) -> dict:
    out = {"split": split, "per_seed": {}}
    for s in seeds:
        vals = {
            sub: float(subject_scores[sub][f"seed_{s}"][split]["conservative_accuracy"])
            for sub in subjects
        }
        out["per_seed"][str(s)] = _score_block(vals)
    mean_vals = {
        sub: float(subject_scores[sub][f"mean_across_seeds_{split}"]) for sub in subjects
    }
    out["mean_across_seeds"] = _score_block(mean_vals)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, choices=["imperial", "fuglsang"])
    ap.add_argument("--processed", type=Path, default=None)
    ap.add_argument("--model", required=True, choices=["m1", "m2"])
    ap.add_argument("--window", type=float, default=2.0)
    ap.add_argument("--subjects", nargs="*", default=None)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--fold-seed", type=int, default=0)
    ap.add_argument(
        "--validation-only",
        action="store_true",
        help="score only inner-validation folds (skip outer-test scoring for pre-freeze selection)",
    )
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
    ap.add_argument("--threads", type=int, default=int(os.environ.get("HEARGUARD_THREADS", "2")))
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    torch.set_num_threads(max(1, int(args.threads)))
    torch.set_num_interop_threads(1)

    processed = args.processed or Path("data/processed") / args.data
    subjects = args.subjects or available_subjects(processed, args.window)
    if not subjects:
        raise SystemExit(f"no cached windows for {processed} at window {args.window:g}s")
    out_dir = args.out_dir or Path("results/clean") / args.data / f"{args.model}_win{args.window:g}s"
    out_dir.mkdir(parents=True, exist_ok=True)

    score_test = not args.validation_only
    primary_split = "val" if args.validation_only else "test"

    t_start = time.time()
    config = {
        "data": args.data,
        "model": args.model,
        "window_s": args.window,
        "subjects": subjects,
        "n_folds": args.n_folds,
        "fold_seed": args.fold_seed,
        "processed": str(processed),
        "validation_only": bool(args.validation_only),
        "primary_split": primary_split,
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
        print(f"[{subj}] windows={len(ws)} trials={len(np.unique(ws.trial))} "
              f"channels={ws.x.shape[1]} split={primary_split}", flush=True)
        if args.model == "m1":
            from hearguard.data.datasets import dataset_fs

            fs = dataset_fs(args.data)
            _, eeg_by_trial, env_by_trial = load_trial_cache(processed, subj)
            rows, pooled_test, pooled_val = evaluate_m1_subject(
                ws, eeg_by_trial, env_by_trial, fs=fs, subject=subj,
                n_folds=args.n_folds, fold_seed=args.fold_seed,
                lags_s=tuple(args.lags), n_lags=args.n_lags or None,
                alphas=tuple(args.alphas), score_test=score_test,
            )
            all_folds.extend(rows)
            subject_scores[subj] = {
                "test": asdict(pooled_test),
                "val": asdict(pooled_val),
                "alpha_per_fold": [float(r["alpha"]) for r in rows],
            }
            chosen = pooled_val if args.validation_only else pooled_test
            print(f"  -> M1 {primary_split} pooled clean acc "
                  f"{chosen.conservative_accuracy * 100:.2f}% "
                  f"(sel {chosen.selective_accuracy * 100:.2f}%, "
                  f"cov {chosen.coverage * 100:.1f}%) "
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
                verbose=args.verbose, score_test=score_test,
            )
            entry = {}
            for seed, (rows, pooled_test, pooled_val) in per_seed.items():
                all_folds.extend(rows)
                entry[f"seed_{seed}"] = {
                    "test": asdict(pooled_test),
                    "val": asdict(pooled_val),
                }
                chosen = pooled_val if args.validation_only else pooled_test
                print(f"  -> M2 seed={seed} {primary_split} pooled clean acc "
                      f"{chosen.conservative_accuracy * 100:.2f}% "
                      f"(sel {chosen.selective_accuracy * 100:.2f}%, "
                      f"cov {chosen.coverage * 100:.1f}%)", flush=True)
            for split in ("test", "val"):
                entry[f"mean_across_seeds_{split}"] = float(np.mean([
                    entry[f"seed_{s}"][split]["conservative_accuracy"] for s in args.seeds
                ]))
            subject_scores[subj] = entry

    if args.model == "m1":
        summary = {
            "primary_split": primary_split,
            primary_split: _m1_summary(subject_scores, subjects, primary_split),
        }
        lines = []
        if score_test:
            summary["test"] = _m1_summary(subject_scores, subjects, "test")
            lines.append("[summary] test  " + _summary_line(
                list(summary["test"]["conservative_accuracy"]["values"].values())
            ))
        if args.validation_only:
            summary["val"] = _m1_summary(subject_scores, subjects, "val")
        lines.append(f"[summary] {primary_split}  " + _summary_line(
            list(summary[primary_split]["conservative_accuracy"]["values"].values())
        ))
        print(f"\n[summary] {args.data} M1 win={args.window:g}s conservative accuracy")
        for line in lines:
            print(line)
    else:
        summary = {
            "primary_split": primary_split,
            primary_split: _m2_summary(subject_scores, subjects, args.seeds, primary_split),
        }
        if score_test:
            summary["test"] = _m2_summary(subject_scores, subjects, args.seeds, "test")
        if args.validation_only:
            summary["val"] = _m2_summary(subject_scores, subjects, args.seeds, "val")
        for s in args.seeds:
            accs = [
                subject_scores[sub][f"seed_{s}"][primary_split]["conservative_accuracy"]
                for sub in subjects
            ]
            print(f"[summary] {args.data} M2 win={args.window:g}s seed={s} "
                  f"({primary_split}): {_summary_line(accs)}")
        mean_accs = [
            subject_scores[sub][f"mean_across_seeds_{primary_split}"] for sub in subjects
        ]
        print(f"[summary] {args.data} M2 win={args.window:g}s mean over seeds "
              f"({primary_split}): {_summary_line(mean_accs)}")

    result = {
        "config": config,
        "subject_scores": subject_scores,
        "summary": summary,
        "folds": all_folds,
        "elapsed_seconds": time.time() - t_start,
        "finished_unix": int(time.time()),
    }
    if args.validation_only:
        suffix = "val_results.json"
    elif args.subjects:
        suffix = "pilot_results.json"
    else:
        suffix = "results.json"
    out_path = out_dir / suffix
    out_path.write_text(json.dumps(result, indent=2))
    print(f"[done] wrote {out_path} ({result['elapsed_seconds']:.1f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
