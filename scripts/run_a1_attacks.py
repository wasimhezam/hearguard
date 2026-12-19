"""Confirmatory A1 band-limited PGD evasion across outer test folds (M1 primary).

Fits the frozen M1 TRF per outer fold (clean alpha selection on inner validation only),
then evaluates clean decisions, white-box untargeted PGD at each PSR budget, and the
matched band-limited random-noise control on the same outer test windows. Reports the
pre-registered excess wrong-speaker rate among clean-correct windows.

Outputs per-subject and per-fold metrics to results/attacks/<dataset>/m1_win<w>s/.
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

from hearguard.attacks.pgd import AttackBudget, matched_random_noise, pgd_attack
from hearguard.data.cache import available_subjects, load_trial_cache, load_window_cache
from hearguard.data.datasets import dataset_fs
from hearguard.evaluation import attack_summary, binary_decisions
from hearguard.models.trf import margin_objective
from hearguard.pipeline import fit_m1, map_fold_trials, subject_folds, subject_index, trf_scores
from hearguard.stats import bootstrap_ci


def _attended_unattended(env: np.ndarray, y: np.ndarray):
    idx = np.arange(env.shape[0])
    return env[idx, y].astype(np.float32), env[idx, 1 - y].astype(np.float32)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="fuglsang", choices=["fuglsang", "imperial"])
    ap.add_argument("--processed", type=Path, default=None)
    ap.add_argument("--window", type=float, default=2.0)
    ap.add_argument("--subjects", nargs="*", default=None)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--fold-seed", type=int, default=0)
    ap.add_argument("--budgets", type=float, nargs="+", default=[-30.0, -20.0, -10.0, -6.0, 0.0])
    ap.add_argument("--primary-budget", type=float, default=-10.0)
    ap.add_argument("--band", type=float, nargs=2, default=[1.0, 8.0])
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--step-scale", type=float, default=2.5)
    ap.add_argument("--restarts", type=int, default=1)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("HEARGUARD_THREADS", "4")))
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    torch.set_num_threads(max(1, args.threads))
    processed = args.processed or Path("data/processed") / args.data
    fs = dataset_fs(args.data)
    subjects = args.subjects or available_subjects(processed, args.window)
    out_dir = args.out_dir or Path("results/attacks") / args.data / f"m1_win{args.window:g}s"
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    per_subject: dict = {}
    all_folds: list[dict] = []
    for subj in subjects:
        t_sub = time.time()
        ws = load_window_cache(processed, args.window, subj)
        ids, eeg_by, env_by = load_trial_cache(processed, subj)
        folds = subject_folds(subj, len(ids), args.n_folds, args.fold_seed)
        fold_rows: list[dict] = []
        budget_preds: dict[float, dict[str, list[np.ndarray]]] = {
            b: {"clean_pred": [], "adv_pred": [], "rnd_pred": [], "y": []} for b in args.budgets
        }
        for split in folds:
            tr, va, te = map_fold_trials(split, ids)
            dec = fit_m1(eeg_by, env_by, tr, va, fs=fs)
            m_te = ws.trial_mask(te)
            x_te, env_te, y_te = ws.x[m_te], ws.env[m_te], ws.y[m_te]
            x_t = torch.as_tensor(x_te, dtype=torch.float32)
            clean_scores = trf_scores(dec, x_te, env_te)
            clean_pred = binary_decisions(clean_scores)
            att, una = _attended_unattended(env_te, y_te)
            obj = margin_objective(
                dec,
                torch.as_tensor(att, dtype=torch.float32),
                torch.as_tensor(una, dtype=torch.float32),
            )
            for b in args.budgets:
                budget = AttackBudget(psr_db=float(b), band_hz=tuple(args.band))
                t0 = time.perf_counter()
                x_adv, info = pgd_attack(
                    obj, x_t, fs=fs, budget=budget, steps=args.steps,
                    step_scale=args.step_scale, random_start=True,
                    restarts=args.restarts,
                    generator=torch.Generator().manual_seed(subject_index(subj) * 1000 + int(split.fold)),
                )
                attack_s = time.perf_counter() - t0
                adv_pred = binary_decisions(trf_scores(dec, x_adv.numpy(), env_te))
                rnd_seed = subject_index(subj) * 100 + int(split.fold)
                x_rnd = matched_random_noise(x_t, fs, budget, seed=rnd_seed)
                rnd_pred = binary_decisions(trf_scores(dec, x_rnd.numpy(), env_te))
                summ = attack_summary(y_te, clean_pred, adv_pred, rnd_pred)
                row = {
                    "subject": subj,
                    "fold": int(split.fold),
                    "budget_db": float(b),
                    "n_windows": int(len(y_te)),
                    "clean_accuracy": float(np.mean(clean_pred == y_te)),
                    "clean_coverage": float(np.mean(clean_pred >= 0)),
                    "summary": asdict(summ),
                    "measured_psr_db_mean": float(info["psr_db_mean"]),
                    "measured_psr_db_min": float(info["psr_db_min"]),
                    "measured_psr_db_max": float(info["psr_db_max"]),
                    "attack_seconds": attack_s,
                }
                fold_rows.append(row)
                all_folds.append(row)
                d = budget_preds[float(b)]
                d["clean_pred"].append(clean_pred); d["adv_pred"].append(adv_pred)
                d["rnd_pred"].append(rnd_pred); d["y"].append(y_te)
                print(
                    f"  [{subj} f{split.fold} {b:g}dB] clean={row['clean_accuracy']*100:.1f}% "
                    f"ASR={summ.asr*100:.1f}% rnd={summ.random_wrong_rate*100:.1f}% "
                    f"excess={summ.excess_wrong_rate*100:.1f}pp "
                    f"t={attack_s:.1f}s psr_meas={info['psr_db_mean']:.2f}",
                    flush=True,
                )
        # Pool all outer test windows (1500 at 2 s) per subject and budget
        subj_summary = {}
        for b in args.budgets:
            d = budget_preds[float(b)]
            y_all = np.concatenate(d["y"])
            cp = np.concatenate(d["clean_pred"])
            ap_ = np.concatenate(d["adv_pred"])
            rp = np.concatenate(d["rnd_pred"])
            summ = attack_summary(y_all, cp, ap_, rp)
            subj_summary[str(float(b))] = {
                "n_clean_correct": int(summ.n_clean_correct),
                "n_windows": int(len(y_all)),
                "clean_accuracy": float(np.mean(cp == y_all)),
                "asr": float(summ.asr),
                "random_wrong_rate": float(summ.random_wrong_rate),
                "excess_wrong_rate": float(summ.excess_wrong_rate),
                "decision_change_rate": float(summ.decision_change_rate),
                "attacked_selective_accuracy": float(summ.attacked_selective_accuracy),
                "attacked_coverage": float(summ.attacked_coverage),
            }
        per_subject[subj] = subj_summary
        prim = subj_summary.get(str(float(args.primary_budget)), {})
        print(
            f"[{subj}] done in {time.time()-t_sub:.1f}s  primary {args.primary_budget:g} dB: "
            f"clean={prim.get('clean_accuracy', float('nan'))*100:.2f}% "
            f"ASR={prim.get('asr', float('nan'))*100:.1f}% "
            f"random={prim.get('random_wrong_rate', float('nan'))*100:.1f}% "
            f"excess={prim.get('excess_wrong_rate', float('nan'))*100:.1f}pp",
            flush=True,
        )

    # Dataset-level subject bootstrap summaries per budget
    dataset_summary = {}
    for b in args.budgets:
        key = str(float(b))
        accs = np.array([per_subject[s][key]["clean_accuracy"] for s in subjects])
        asrs = np.array([per_subject[s][key]["asr"] for s in subjects])
        rnds = np.array([per_subject[s][key]["random_wrong_rate"] for s in subjects])
        exc = np.array([per_subject[s][key]["excess_wrong_rate"] for s in subjects])
        def block(v):
            ci = bootstrap_ci(v, n_boot=10000, seed=0)
            return {
                "values": {s: float(x) for s, x in zip(subjects, v)},
                "mean": float(v.mean()),
                "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                "ci95": [float(ci["lo"]), float(ci["hi"])],
            }
        dataset_summary[key] = {
            "clean_accuracy": block(accs),
            "asr": block(asrs),
            "random_wrong_rate": block(rnds),
            "excess_wrong_rate": block(exc),
        }
        ci_e = bootstrap_ci(exc, n_boot=10000, seed=0)
        print(
            f"[summary {b:g} dB] ASR={asrs.mean()*100:.1f}%±{asrs.std(ddof=1)*100:.1f} "
            f"random={rnds.mean()*100:.1f}% excess={exc.mean()*100:.1f}pp "
            f"CI95=[{ci_e['lo']*100:.1f},{ci_e['hi']*100:.1f}]",
            flush=True,
        )

    result = {
        "config": {
            "data": args.data, "model": "m1", "window_s": args.window,
            "subjects": subjects, "budgets_db": list(map(float, args.budgets)),
            "primary_budget_db": float(args.primary_budget),
            "band_hz": list(map(float, args.band)), "steps": args.steps,
            "step_scale": args.step_scale, "restarts": args.restarts,
            "n_folds": args.n_folds, "fold_seed": args.fold_seed,
            "pre_registration": "prereg-v1 (tag prereg-v1, 2026-12-19)",
        },
        "per_subject": per_subject,
        "folds": all_folds,
        "summary": dataset_summary,
        "elapsed_seconds": time.time() - t_start,
        "finished_unix": int(time.time()),
    }
    if args.subjects:
        if len(args.subjects) > 2:
            name = f"a1_{args.subjects[0]}-{args.subjects[-1]}.json"
        else:
            name = f"a1_{'_'.join(args.subjects)}.json"
    else:
        name = "a1_results.json"
    out_path = out_dir / name
    out_path.write_text(json.dumps(result, indent=2))
    print(f"[done] wrote {out_path} ({result['elapsed_seconds']:.1f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
