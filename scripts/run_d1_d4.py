"""D1 adversarial training (M1) and D4 combined (D1 + D2 guard) evaluation.

Protocol prereg-v1:
- D1: fit M1 on a 50/50 sample mix of clean training trials and PGD-perturbed copies
  of the same trials (primary budget, 40 steps, band 1-8 Hz), alpha selected on the
  clean inner-validation trials. The outer test fold is never used for training.
- Evaluation attack: A1 PGD against the final defended decoder (adaptive white-box),
  plus the clean-model attack as a transfer reference; matched random-noise control.
- D4: the D2 runtime guard flags windows of D1 based on cheap features; threshold and
  per-subject feature standardisation use D1's clean inner-validation windows only.
- Primary ASR eligibility is the same set of clean-undefended-M1-correct windows used
  for A1, so D1/D4 ASR is paired with the A1 attack results.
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
from hearguard.evaluation import (
    accuracy_summary,
    apply_guard,
    binary_decisions,
    wrong_speaker_rate,
)
from hearguard.guard_eval import (
    NON_PRIMARY_PSRS_DB,
    calibrate_from_target,
    feature_matrix,
    fit_guard_from_cache,
)
from hearguard.models.trf import margin_objective
from hearguard.pipeline import fit_m1, map_fold_trials, subject_folds, subject_index, trf_scores
from hearguard.stats import bootstrap_ci

ADV_OFFSET = 10_000


def _attack(dec, x, env, y, fs, budget, steps, step_scale, seed):
    att = env[np.arange(len(y)), y]
    una = env[np.arange(len(y)), 1 - y]
    obj = margin_objective(
        dec,
        torch.as_tensor(att, dtype=torch.float32),
        torch.as_tensor(una, dtype=torch.float32),
    )
    xa, info = pgd_attack(
        obj, torch.as_tensor(x, dtype=torch.float32), fs=fs, budget=budget,
        steps=steps, step_scale=step_scale, random_start=True, restarts=1,
        generator=torch.Generator().manual_seed(seed),
    )
    return xa.numpy(), info


def _attack_trials(dec, eeg_by, env_by, trials, fs, budget, steps, step_scale, seed):
    eeg = np.stack([np.asarray(eeg_by[t], dtype=np.float32) for t in trials])
    att = np.stack([np.asarray(env_by[t][0], dtype=np.float32) for t in trials])
    una = np.stack([np.asarray(env_by[t][1], dtype=np.float32) for t in trials])
    obj = margin_objective(
        dec, torch.as_tensor(att, dtype=torch.float32), torch.as_tensor(una, dtype=torch.float32)
    )
    xa, info = pgd_attack(
        obj, torch.as_tensor(eeg, dtype=torch.float32), fs=fs, budget=budget,
        steps=steps, step_scale=step_scale, random_start=True, restarts=1,
        generator=torch.Generator().manual_seed(seed),
    )
    return xa.numpy(), info


def _selective(pred: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """(conservative accuracy, selective accuracy, coverage)."""
    s = accuracy_summary(y, pred)
    return float(s["conservative_accuracy"]), float(s["selective_accuracy"]), float(s["coverage"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="fuglsang", choices=["fuglsang"])
    ap.add_argument("--processed", type=Path, default=None)
    ap.add_argument("--window", type=float, default=2.0)
    ap.add_argument("--subjects", nargs="*", default=None)
    ap.add_argument("--folds", type=int, nargs="*", default=None)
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
        prefix = f"d1_d4_{subjects[0]}-{subjects[-1]}" if len(subjects) > 2 else f"d1_d4_{'_'.join(subjects)}"
    else:
        prefix = "d1_d4_results"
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
        if args.folds is not None:
            folds = [f for f in folds if int(f.fold) in set(args.folds)]
        guard = fit_guard_from_cache(args.guard_cache, subj)
        fold_rows = []
        pooled_lists: dict[str, list[np.ndarray]] = {
            k: [] for k in (
                "y", "eligible", "clean_m1_pred", "adv_m1_pred",
                "d1_clean_pred", "d1_adv_pred", "d1_transfer_pred",
                "d4_clean_pred", "d4_adv_pred",
                "flag_d1_clean", "flag_d1_adv",
            )
        }
        for split in folds:
            tr, va, te = map_fold_trials(split, ids)
            t_fold = time.perf_counter()
            t0 = time.perf_counter()
            dec_m1 = fit_m1(eeg_by, env_by, tr, va, fs=fs)
            fit_m1_s = time.perf_counter() - t0
            m_va, m_te = ws.trial_mask(va), ws.trial_mask(te)
            x_va, env_va = ws.x[m_va], ws.env[m_va]
            x_te, env_te, y_te = ws.x[m_te], ws.env[m_te], ws.y[m_te]

            # Undefended clean baseline and A1 on the clean model.
            s_clean = trf_scores(dec_m1, x_te, env_te)
            clean_m1_pred = binary_decisions(s_clean)
            clean_m1_acc = float(np.mean(clean_m1_pred == y_te))
            eligible = clean_m1_pred == y_te
            seed_base = subject_index(subj) * 1000 + int(split.fold)
            t0 = time.perf_counter()
            xa_m1, info_m1 = _attack(
                dec_m1, x_te, env_te, y_te, fs, budget, args.steps, args.step_scale,
                seed_base * 10 + 1,
            )
            m1_attack_s = time.perf_counter() - t0
            adv_m1_pred = binary_decisions(trf_scores(dec_m1, xa_m1, env_te))
            a1_asr = wrong_speaker_rate(y_te[eligible], adv_m1_pred[eligible])
            x_rnd = matched_random_noise(
                torch.as_tensor(x_te), fs, budget, seed=seed_base + 5000
            ).numpy()
            rnd_pred = binary_decisions(trf_scores(dec_m1, x_rnd, env_te))
            rnd_wrong = wrong_speaker_rate(y_te[eligible], rnd_pred[eligible])

            # D1 adversarial training: 38 clean + 38 PGD copies (50/50 by samples).
            t0 = time.perf_counter()
            xa_tr, info_tr = _attack_trials(
                dec_m1, eeg_by, env_by, tr, fs, budget, args.steps, args.step_scale,
                seed_base * 10 + 2,
            )
            d1_gen_s = time.perf_counter() - t0
            aug_eeg = dict(eeg_by)
            aug_env = dict(env_by)
            for i, t in enumerate(tr):
                aug_eeg[ADV_OFFSET + t] = xa_tr[i].astype(np.float32)
                aug_env[ADV_OFFSET + t] = env_by[t]
            aug_tr = list(tr) + [ADV_OFFSET + t for t in tr]
            t0 = time.perf_counter()
            dec_d1 = fit_m1(aug_eeg, aug_env, aug_tr, va, fs=fs)
            fit_d1_s = time.perf_counter() - t0

            # D1 clean + transfer (clean-model attack) + adaptive attack on D1.
            d1_clean_scores = trf_scores(dec_d1, x_te, env_te)
            d1_clean_pred = binary_decisions(d1_clean_scores)
            d1_clean_acc = float(np.mean(d1_clean_pred == y_te))
            d1_transfer_pred = binary_decisions(trf_scores(dec_d1, xa_m1, env_te))
            t0 = time.perf_counter()
            xa_d1, info_d1 = _attack(
                dec_d1, x_te, env_te, y_te, fs, budget, args.steps, args.step_scale,
                seed_base * 10 + 3,
            )
            d1_attack_s = time.perf_counter() - t0
            d1_adv_scores = trf_scores(dec_d1, xa_d1, env_te)
            d1_adv_pred = binary_decisions(d1_adv_scores)
            d1_clean_cons, d1_clean_sel, d1_clean_cov = _selective(d1_clean_pred, y_te)
            d1_transfer_asr = wrong_speaker_rate(y_te[eligible], d1_transfer_pred[eligible])
            d1_adv_asr = wrong_speaker_rate(y_te[eligible], d1_adv_pred[eligible])

            # D4: guard calibrated on D1's clean inner-validation windows; applied to D1.
            s_d1_va = trf_scores(dec_d1, x_va, env_va)
            f_d1_va = feature_matrix(x_va, s_d1_va, fs)
            cg = calibrate_from_target(guard, f_d1_va, args.max_clean_abstention)
            f_d1_clean = feature_matrix(x_te, d1_clean_scores, fs)
            f_d1_adv = feature_matrix(xa_d1, d1_adv_scores, fs)
            flag_d1_clean = cg.flags(f_d1_clean)
            flag_d1_adv = cg.flags(f_d1_adv)
            d4_clean_pred = apply_guard(d1_clean_pred, flag_d1_clean)
            d4_adv_pred = apply_guard(d1_adv_pred, flag_d1_adv)
            d4_clean_cons, d4_clean_sel, d4_clean_cov = _selective(d4_clean_pred, y_te)
            d4_asr = wrong_speaker_rate(y_te[eligible], d4_adv_pred[eligible])
            d4_rel_vs_a1 = 1.0 - d4_asr / a1_asr if a1_asr > 0 else float("nan")
            d4_rel_vs_d1 = 1.0 - d4_asr / d1_adv_asr if d1_adv_asr > 0 else float("nan")
            d4_clean_abst = float(np.mean(flag_d1_clean))
            d4_adv_abst = float(np.mean(flag_d1_adv))

            row = {
                "subject": subj,
                "fold": int(split.fold),
                "n_test_windows": int(len(y_te)),
                "n_eligible_clean_correct": int(eligible.sum()),
                "alpha_clean": float(dec_m1.alpha),
                "alpha_d1": float(dec_d1.alpha),
                "clean_m1_accuracy": clean_m1_acc,
                "clean_m1_coverage": 1.0,
                "a1_asr": float(a1_asr),
                "matched_random_wrong_rate": float(rnd_wrong),
                "a1_excess_wrong_rate": float(a1_asr - rnd_wrong),
                "d1_clean_accuracy": d1_clean_acc,
                "d1_clean_selective_accuracy": d1_clean_sel,
                "d1_clean_coverage": d1_clean_cov,
                "d1_clean_drop_vs_m1_pp": float((clean_m1_acc - d1_clean_acc) * 100.0),
                "d1_transfer_asr": float(d1_transfer_asr),
                "d1_adaptive_asr": float(d1_adv_asr),
                "d1_adaptive_relative_reduction_vs_a1": float(
                    1.0 - d1_adv_asr / a1_asr if a1_asr > 0 else float("nan")
                ),
                "d4_clean_selective_accuracy": d4_clean_sel,
                "d4_clean_coverage": d4_clean_cov,
                "d4_clean_conservative_accuracy": d4_clean_cons,
                "d4_clean_abstention_rate": d4_clean_abst,
                "d4_clean_drop_vs_m1_pp": float((clean_m1_acc - d4_clean_sel) * 100.0),
                "d4_clean_drop_vs_d1_pp": float((d1_clean_acc - d4_clean_sel) * 100.0),
                "d4_attacked_asr": float(d4_asr),
                "d4_attacked_abstention_rate": d4_adv_abst,
                "d4_relative_asr_reduction_vs_a1": float(d4_rel_vs_a1),
                "d4_relative_asr_reduction_vs_d1": float(d4_rel_vs_d1),
                "d4_calibration_abstention": float(np.mean(cg.anomaly_score(f_d1_va) > cg.threshold)),
                "measured_psr_db_clean_attack": float(info_m1["psr_db_mean"]),
                "measured_psr_db_train_attack": float(info_tr["psr_db_mean"]),
                "measured_psr_db_adaptive": float(info_d1["psr_db_mean"]),
                "fit_m1_seconds": fit_m1_s,
                "d1_generate_seconds": d1_gen_s,
                "fit_d1_seconds": fit_d1_s,
                "m1_attack_seconds": m1_attack_s,
                "d1_attack_seconds": d1_attack_s,
            }
            fold_rows.append(row)
            all_folds.append(row)
            for k, v in (
                ("y", y_te), ("eligible", eligible), ("clean_m1_pred", clean_m1_pred),
                ("adv_m1_pred", adv_m1_pred), ("d1_clean_pred", d1_clean_pred),
                ("d1_adv_pred", d1_adv_pred), ("d1_transfer_pred", d1_transfer_pred),
                ("d4_clean_pred", d4_clean_pred), ("d4_adv_pred", d4_adv_pred),
                ("flag_d1_clean", flag_d1_clean), ("flag_d1_adv", flag_d1_adv),
            ):
                pooled_lists[k].append(v)
            print(
                f"  [{subj} f{split.fold}] M1clean={clean_m1_acc*100:.1f}% A1_ASR={a1_asr*100:.1f}% "
                f"| D1clean={d1_clean_acc*100:.1f}% D1adaptASR={d1_adv_asr*100:.1f}% "
                f"| D4selective={d4_clean_sel*100:.1f}% D4ASR={d4_asr*100:.1f}% "
                f"D4cleanDrop_vsM1={(clean_m1_acc-d4_clean_sel)*100:.1f}pp "
                f"D4abst={d4_clean_abst*100:.0f}% ({time.perf_counter()-t_fold:.0f}s)",
                flush=True,
            )

        # Pooled subject metrics.
        y = np.concatenate(pooled_lists["y"])
        elig = np.concatenate(pooled_lists["eligible"])
        clean_m1_pred = np.concatenate(pooled_lists["clean_m1_pred"])
        adv_m1_pred = np.concatenate(pooled_lists["adv_m1_pred"])
        d1_clean_pred = np.concatenate(pooled_lists["d1_clean_pred"])
        d1_adv_pred = np.concatenate(pooled_lists["d1_adv_pred"])
        d1_transfer_pred = np.concatenate(pooled_lists["d1_transfer_pred"])
        d4_clean_pred = np.concatenate(pooled_lists["d4_clean_pred"])
        d4_adv_pred = np.concatenate(pooled_lists["d4_adv_pred"])
        flag_d1_clean = np.concatenate(pooled_lists["flag_d1_clean"])
        flag_d1_adv = np.concatenate(pooled_lists["flag_d1_adv"])
        clean_m1_acc = float(np.mean(clean_m1_pred == y))
        a1_asr = wrong_speaker_rate(y[elig], adv_m1_pred[elig])
        d1_clean_acc = float(np.mean(d1_clean_pred == y))
        d1_transfer_asr = wrong_speaker_rate(y[elig], d1_transfer_pred[elig])
        d1_adv_asr = wrong_speaker_rate(y[elig], d1_adv_pred[elig])
        d1_clean_sel = float(np.mean(d1_clean_pred[d1_clean_pred >= 0] == y[d1_clean_pred >= 0]))
        d4_clean_sel = float(np.mean(d4_clean_pred[d4_clean_pred >= 0] == y[d4_clean_pred >= 0]))
        d4_clean_cov = float(np.mean(d4_clean_pred >= 0))
        d4_clean_cons = float(np.mean(d4_clean_pred == y))
        d4_asr = wrong_speaker_rate(y[elig], d4_adv_pred[elig])
        pooled = {
            "n_windows": int(len(y)),
            "n_eligible_clean_correct": int(elig.sum()),
            "clean_m1_accuracy": clean_m1_acc,
            "a1_asr": float(a1_asr),
            "d1_clean_accuracy": d1_clean_acc,
            "d1_clean_selective_accuracy": d1_clean_sel,
            "d1_clean_drop_vs_m1_pp": float((clean_m1_acc - d1_clean_acc) * 100.0),
            "d1_transfer_asr": float(d1_transfer_asr),
            "d1_adaptive_asr": float(d1_adv_asr),
            "d1_adaptive_relative_reduction_vs_a1": float(
                1.0 - d1_adv_asr / a1_asr if a1_asr > 0 else float("nan")
            ),
            "d4_clean_selective_accuracy": d4_clean_sel,
            "d4_clean_coverage": d4_clean_cov,
            "d4_clean_conservative_accuracy": d4_clean_cons,
            "d4_clean_abstention_rate": float(np.mean(flag_d1_clean)),
            "d4_clean_drop_vs_m1_pp": float((clean_m1_acc - d4_clean_sel) * 100.0),
            "d4_clean_drop_vs_d1_pp": float((d1_clean_acc - d4_clean_sel) * 100.0),
            "d4_attacked_asr": float(d4_asr),
            "d4_attacked_abstention_rate": float(np.mean(flag_d1_adv)),
            "d4_relative_asr_reduction_vs_a1": float(
                1.0 - d4_asr / a1_asr if a1_asr > 0 else float("nan")
            ),
            "d4_relative_asr_reduction_vs_d1": float(
                1.0 - d4_asr / d1_adv_asr if d1_adv_asr > 0 else float("nan")
            ),
        }
        per_subject[subj] = {"pooled": pooled, "folds": fold_rows}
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
            f"[{subj}] M1={clean_m1_acc*100:.2f}% A1_ASR={a1_asr*100:.1f}% | "
            f"D1={d1_clean_acc*100:.1f}% adaptASR={d1_adv_asr*100:.1f}% | "
            f"D4sel={d4_clean_sel*100:.1f}% ASR={d4_asr*100:.1f}% "
            f"relRedA1={(1-d4_asr/a1_asr)*100:.1f}% dropVsM1={(clean_m1_acc-d4_clean_sel)*100:.1f}pp "
            f"({time.time()-t_sub:.0f}s)",
            flush=True,
        )

    metric_keys = list(next(iter(per_subject.values()))["pooled"].keys()) if per_subject else []
    summary = {}
    for key in metric_keys:
        if key.startswith("n_"):
            continue
        vals = np.array([per_subject[s]["pooled"][key] for s in subjects], dtype=np.float64)
        ci = bootstrap_ci(vals, n_boot=10_000, seed=0)
        summary[key] = {
            "values": {s: float(per_subject[s]["pooled"][key]) for s in subjects},
            "mean": float(vals.mean()),
            "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "ci95": [float(ci["lo"]), float(ci["hi"])],
        }
    for key in (
        "clean_m1_accuracy", "a1_asr", "d1_clean_accuracy", "d1_adaptive_asr",
        "d4_clean_selective_accuracy", "d4_attacked_asr",
        "d4_relative_asr_reduction_vs_a1", "d4_clean_drop_vs_m1_pp",
        "d4_clean_abstention_rate",
    ):
        b = summary[key]
        print(f"[summary] {key}: mean={b['mean']:.4f} sd={b['sd']:.4f} "
              f"CI95=[{b['ci95'][0]:.4f},{b['ci95'][1]:.4f}]", flush=True)

    result = {
        "config": {
            "data": args.data, "model": "m1", "window_s": args.window,
            "subjects": subjects, "n_folds": args.n_folds, "fold_seed": args.fold_seed,
            "folds": args.folds,
            "primary_budget_db": float(args.primary_budget),
            "band_hz": list(map(float, args.band)),
            "steps": args.steps, "step_scale": args.step_scale,
            "guard_cache": str(args.guard_cache),
            "guard_source_psrs_db": list(NON_PRIMARY_PSRS_DB),
            "max_clean_abstention_calibration": float(args.max_clean_abstention),
            "d1_mix": "38 clean + 38 PGD trials (50/50 samples; 38 outer-training trials per fold)",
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
