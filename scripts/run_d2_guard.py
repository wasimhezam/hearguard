"""D2 runtime-guard evaluation against A1 PGD on outer test folds (Fuglsang M1).

For each outer fold: fit clean M1 (inner-validation alpha only), evaluate clean, A1 PGD
at the primary budget, and matched random noise on the outer test windows; extract
cheap guard features; calibrate the logistic guard threshold on that fold's clean
inner-validation windows only; abstain on flagged test windows.

Guard detector training uses other subjects only (leave-one-subject-out), clean windows
plus matched band-limited random noise at non-primary PSR budgets from the cached
source feature table, with per-subject z-scoring. The target PGD attack strength
(-10 dB) is not used by the detector or threshold.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from hearguard.attacks.pgd import AttackBudget, matched_random_noise, pgd_attack
from hearguard.data.cache import available_subjects, load_trial_cache, load_window_cache
from hearguard.data.datasets import dataset_fs
from hearguard.evaluation import binary_decisions
from hearguard.guard_eval import (
    NON_PRIMARY_PSRS_DB,
    calibrate_from_target,
    feature_matrix,
    fit_guard_from_cache,
    guard_summary,
)
from hearguard.models.trf import margin_objective
from hearguard.pipeline import fit_m1, map_fold_trials, subject_folds, subject_index, trf_scores
from hearguard.stats import bootstrap_ci


METRIC_KEYS = (
    "attacked_asr",
    "guarded_asr",
    "relative_asr_reduction",
    "clean_accuracy_undefended",
    "clean_accuracy_defended",
    "clean_selective_accuracy",
    "clean_coverage",
    "clean_abstention_rate",
    "clean_selective_drop_pp",
    "attacked_abstention_rate",
    "random_wrong_rate_undefended",
    "random_wrong_rate_guarded",
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="fuglsang", choices=["fuglsang"])
    ap.add_argument("--processed", type=Path, default=None)
    ap.add_argument("--window", type=float, default=2.0)
    ap.add_argument("--subjects", nargs="*", default=None)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--fold-seed", type=int, default=0)
    ap.add_argument("--primary-budget", type=float, default=-10.0)
    ap.add_argument("--band", type=float, nargs=2, default=[1.0, 8.0])
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--step-scale", type=float, default=2.5)
    ap.add_argument("--max-clean-abstention", type=float, default=0.14)
    ap.add_argument(
        "--guard-cache",
        type=Path,
        default=Path("data/processed/fuglsang/guard_source_features.npz"),
    )
    ap.add_argument("--threads", type=int, default=int(os.environ.get("HEARGUARD_THREADS", "4")))
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--resume", action="store_true", help="reuse completed per-subject part files")
    args = ap.parse_args(argv)
    torch.set_num_threads(max(1, args.threads))
    processed = args.processed or Path("data/processed") / args.data
    fs = dataset_fs(args.data)
    subjects = args.subjects or available_subjects(processed, args.window)
    out_dir = args.out_dir or Path("results/defenses") / args.data / f"m1_win{args.window:g}s"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.subjects:
        prefix = f"d2_guard_{subjects[0]}-{subjects[-1]}" if len(subjects) > 2 else f"d2_guard_{'_'.join(subjects)}"
    else:
        prefix = "d2_guard_results"
    part_dir = out_dir / "parts"
    part_dir.mkdir(parents=True, exist_ok=True)
    budget = AttackBudget(args.primary_budget, tuple(args.band))
    t_start = time.time()

    per_subject: dict[str, dict] = {}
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
        guard = fit_guard_from_cache(args.guard_cache, subj)
        fold_rows: list[dict] = []
        pooled: dict[str, list[np.ndarray]] = {
            k: [] for k in ("y", "clean_pred", "adv_pred", "rnd_pred",
                            "flag_clean", "flag_adv", "flag_rnd")
        }
        for split in folds:
            tr, va, te = map_fold_trials(split, ids)
            t0 = time.perf_counter()
            dec = fit_m1(eeg_by, env_by, tr, va, fs=fs)
            fit_s = time.perf_counter() - t0
            m_va, m_te = ws.trial_mask(va), ws.trial_mask(te)
            x_te, env_te, y_te = ws.x[m_te], ws.env[m_te], ws.y[m_te]
            clean_scores = trf_scores(dec, x_te, env_te)
            clean_pred = binary_decisions(clean_scores)
            att = env_te[np.arange(len(y_te)), y_te]
            una = env_te[np.arange(len(y_te)), 1 - y_te]
            obj = margin_objective(
                dec,
                torch.as_tensor(att, dtype=torch.float32),
                torch.as_tensor(una, dtype=torch.float32),
            )
            t0 = time.perf_counter()
            x_adv, info = pgd_attack(
                obj, torch.as_tensor(x_te), fs=fs, budget=budget, steps=args.steps,
                step_scale=args.step_scale, random_start=True, restarts=1,
                generator=torch.Generator().manual_seed(subject_index(subj) * 1000 + int(split.fold)),
            )
            attack_s = time.perf_counter() - t0
            x_adv_np = x_adv.numpy()
            adv_scores = trf_scores(dec, x_adv_np, env_te)
            adv_pred = binary_decisions(adv_scores)
            x_rnd = matched_random_noise(
                torch.as_tensor(x_te), fs, budget,
                seed=subject_index(subj) * 100 + int(split.fold) + 5000,
            ).numpy()
            rnd_scores = trf_scores(dec, x_rnd, env_te)
            rnd_pred = binary_decisions(rnd_scores)

            # Guard features and per-fold clean calibration (inner-validation only).
            x_va, env_va = ws.x[m_va], ws.env[m_va]
            s_va = trf_scores(dec, x_va, env_va)
            f_va = feature_matrix(x_va, s_va, fs)
            cg = calibrate_from_target(guard, f_va, args.max_clean_abstention)
            f_te = feature_matrix(x_te, clean_scores, fs)
            f_adv = feature_matrix(x_adv_np, adv_scores, fs)
            f_rnd = feature_matrix(x_rnd, rnd_scores, fs)
            flag_clean = cg.flags(f_te)
            flag_adv = cg.flags(f_adv)
            flag_rnd = cg.flags(f_rnd)
            summ = guard_summary(
                y_te, clean_pred, adv_pred, rnd_pred, flag_clean, flag_adv, flag_rnd
            )
            row = {
                "subject": subj,
                "fold": int(split.fold),
                "n_test_windows": int(len(y_te)),
                "alpha": float(dec.alpha),
                "measured_psr_db_mean": float(info["psr_db_mean"]),
                "threshold": float(cg.threshold),
                "calibration_abstention": float(np.mean(cg.anomaly_score(f_va) > cg.threshold)),
                "fit_seconds": fit_s,
                "attack_seconds": attack_s,
                **summ,
            }
            fold_rows.append(row)
            all_folds.append(row)
            pooled["y"].append(y_te)
            pooled["clean_pred"].append(clean_pred)
            pooled["adv_pred"].append(adv_pred)
            pooled["rnd_pred"].append(rnd_pred)
            pooled["flag_clean"].append(flag_clean)
            pooled["flag_adv"].append(flag_adv)
            pooled["flag_rnd"].append(flag_rnd)
            print(
                f"  [{subj} f{split.fold}] ASR={summ['attacked_asr']*100:.1f}% -> "
                f"guarded={summ['guarded_asr']*100:.1f}% "
                f"relRed={summ['relative_asr_reduction']*100:.1f}% "
                f"cleanDrop={summ['clean_selective_drop_pp']:.2f}pp "
                f"cleanAbst={summ['clean_abstention_rate']*100:.1f}% "
                f"flagPGD={(flag_adv.mean())*100:.0f}% t={attack_s:.1f}s",
                flush=True,
            )
        pooled_summ = guard_summary(
            np.concatenate(pooled["y"]),
            np.concatenate(pooled["clean_pred"]),
            np.concatenate(pooled["adv_pred"]),
            np.concatenate(pooled["rnd_pred"]),
            np.concatenate(pooled["flag_clean"]),
            np.concatenate(pooled["flag_adv"]),
            np.concatenate(pooled["flag_rnd"]),
        )
        per_subject[subj] = {
            "pooled": pooled_summ,
            "folds": fold_rows,
            "calibration_abstention": [r["calibration_abstention"] for r in fold_rows],
            "alpha_per_fold": [r["alpha"] for r in fold_rows],
        }
        part_path.write_text(
            json.dumps(
                {
                    "subject": subj,
                    "per_subject": per_subject[subj],
                    "folds": fold_rows,
                    "finished_unix": int(time.time()),
                },
                indent=2,
            )
        )
        print(
            f"[{subj}] pooled ASR={pooled_summ['attacked_asr']*100:.1f}% -> "
            f"{pooled_summ['guarded_asr']*100:.1f}% relRed={pooled_summ['relative_asr_reduction']*100:.1f}% "
            f"cleanSelective={pooled_summ['clean_selective_accuracy']*100:.2f}% "
            f"drop={pooled_summ['clean_selective_drop_pp']:.2f}pp "
            f"abst={pooled_summ['clean_abstention_rate']*100:.1f}% ({time.time()-t_sub:.1f}s)",
            flush=True,
        )

    summary: dict[str, dict] = {}
    for key in METRIC_KEYS:
        vals = np.array([per_subject[s]["pooled"][key] for s in subjects], dtype=np.float64)
        ci = bootstrap_ci(vals, n_boot=10_000, seed=0)
        summary[key] = {
            "values": {s: float(per_subject[s]["pooled"][key]) for s in subjects},
            "mean": float(vals.mean()),
            "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "ci95": [float(ci["lo"]), float(ci["hi"])],
        }
    for key in ("attacked_asr", "guarded_asr", "relative_asr_reduction",
                "clean_accuracy_undefended", "clean_selective_accuracy",
                "clean_abstention_rate", "clean_selective_drop_pp"):
        b = summary[key]
        print(
            f"[summary] {key}: mean={b['mean']*100 if abs(b['mean'])<=1.5 else b['mean']:.2f}"
            f"{'%' if abs(b['mean'])<=1.5 else 'pp'} sd={b['sd']*100:.2f} "
            f"CI95=[{b['ci95'][0]*100:.2f},{b['ci95'][1]*100:.2f}]",
            flush=True,
        )

    result = {
        "config": {
            "data": args.data, "model": "m1", "window_s": args.window,
            "subjects": subjects, "n_folds": args.n_folds, "fold_seed": args.fold_seed,
            "primary_budget_db": float(args.primary_budget),
            "band_hz": list(map(float, args.band)),
            "steps": args.steps, "step_scale": args.step_scale,
            "guard_cache": str(args.guard_cache),
            "guard_source_psrs_db": list(NON_PRIMARY_PSRS_DB),
            "max_clean_abstention_calibration": float(args.max_clean_abstention),
            "pre_registration": "prereg-v1 (tag prereg-v1, 2026-12-19)",
        },
        "summary": summary,
        "per_subject": per_subject,
        "folds": all_folds,
        "elapsed_seconds": time.time() - t_start,
        "finished_unix": int(time.time()),
    }
    out_path = out_dir / f"{prefix}.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(f"[done] wrote {out_path} ({result['elapsed_seconds']:.1f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
