"""Pre-registered primary statistics: sign-flip tests with Holm correction.

Reads the frozen result JSONs and writes results/tables/primary_tests.json.

Primary family (Holm-adjusted, per protocol section 8):
  H1  excess wrong-speaker rate at -10 dB (M1, 2 s, 18 subjects)
  H1b accuracy drop vs clean at 10% calibration poisoning (18 subjects)
  H2  relative ASR reduction of the primary defense D4 (18 subjects; only if available)

Secondary (reported with raw p, not in the Holm family):
  D2-only relative ASR reduction (the guard alone).

All tests are two-sided subject-level sign-flip permutation tests (10,000 draws, seed 0)
on per-subject paired values; means and 95% percentile bootstrap CIs (10,000, seed 0)
are reported alongside Cliff's delta effect sizes where a contrast is defined.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from hearguard.stats import bootstrap_ci, cliffs_delta, holm_bonferroni, signflip_permutation_test

ROOT = Path(__file__).resolve().parents[1]
A1 = ROOT / "results/attacks/fuglsang/m1_win2s/a1_results.json"
A3 = ROOT / "results/attacks/fuglsang/m1_win2s/a3_results.json"
D2 = ROOT / "results/defenses/fuglsang/m1_win2s/d2_guard_results.json"
D14 = ROOT / "results/defenses/fuglsang/m1_win2s/d1_d4_results.json"
OUT = ROOT / "results/tables/primary_tests.json"


def _subjects(d) -> list[str]:
    return sorted(d["per_subject"], key=lambda s: int(s[1:]))


def _pack(values: np.ndarray, effect: dict | None = None) -> dict:
    ci = bootstrap_ci(values, n_boot=10_000, seed=0)
    test = signflip_permutation_test(values, n_perm=10_000, seed=0)
    out = {
        "n": int(values.size),
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)),
        "ci95": [float(ci["lo"]), float(ci["hi"])],
        "p_raw": float(test["p_value"]),
    }
    if effect:
        out.update(effect)
    return out


def main() -> int:
    tests: dict[str, dict] = {}

    # ---- H1: excess wrong-speaker rate at the primary budget ----
    a1 = json.loads(A1.read_text())
    subs = _subjects(a1)
    k = "-10.0"
    excess = np.array([a1["per_subject"][s][k]["excess_wrong_rate"] for s in subs])
    asr = np.array([a1["per_subject"][s][k]["asr"] for s in subs])
    rnd = np.array([a1["per_subject"][s][k]["random_wrong_rate"] for s in subs])
    tests["H1_excess_wrong_rate_neg10db"] = {
        **_pack(excess, {
            "unit": "fraction of clean-correct windows",
            "attack_wrong_rate_mean": float(asr.mean()),
            "random_wrong_rate_mean": float(rnd.mean()),
            "cliffs_delta_attack_vs_random": float(cliffs_delta(asr, rnd)),
            "pass_20pp": bool(excess.mean() >= 0.20),
        }),
        "hypothesis": "H1: excess wrong-speaker rate >= 20 pp at -10 dB, 95% CI excludes 0, Holm p<0.05",
    }

    # ---- H1b: calibration poisoning accuracy drop at 10% ----
    a3 = json.loads(A3.read_text())
    subs3 = _subjects(a3)
    drop = np.array([a3["per_subject"][s]["0.1"]["drop_vs_clean_pp"] for s in subs3])
    acc_clean = np.array([a3["per_subject"][s]["0.0"]["accuracy"] for s in subs3])
    acc_10 = np.array([a3["per_subject"][s]["0.1"]["accuracy"] for s in subs3])
    tests["H1b_accuracy_drop_10pct"] = {
        **_pack(drop, {
            "unit": "percentage points",
            "clean_accuracy_mean": float(acc_clean.mean()),
            "poisoned_accuracy_mean": float(acc_10.mean()),
            "cliffs_delta_clean_vs_poisoned": float(cliffs_delta(acc_clean, acc_10)),
            "pass_5pp": bool(drop.mean() >= 5.0),
        }),
        "hypothesis": "H1b: accuracy drop >= 5 pp at 10% calibration label corruption, Holm p<0.05",
    }

    # ---- H2: relative ASR reduction of the combined primary defense (D4) ----
    if D14.exists():
        d14 = json.loads(D14.read_text())
        subs14 = _subjects(d14)
        rel = np.array(
            [d14["per_subject"][s]["pooled"]["d4_relative_asr_reduction_vs_a1"] for s in subs14]
        )
        d4_asr = np.array([d14["per_subject"][s]["pooled"]["d4_attacked_asr"] for s in subs14])
        m1_asr = np.array([d14["per_subject"][s]["pooled"]["a1_asr"] for s in subs14])
        tests["H2_relative_asr_reduction_D4"] = {
            **_pack(rel, {
                "unit": "fractional reduction",
                "d4_attacked_asr_mean": float(d4_asr.mean()),
                "undefended_attacked_asr_mean": float(m1_asr.mean()),
                "pass_50pct": bool(rel.mean() >= 0.50),
            }),
            "hypothesis": "H2 (primary defense D4): relative ASR reduction >= 50%, Holm p<0.05",
        }
    else:
        tests["H2_relative_asr_reduction_D4"] = {"status": "pending D1/D4 run"}

    # ---- Holm across the primary family (H1, H1b, H2) ----
    family = [k for k, v in tests.items() if "p_raw" in v]
    raw = np.array([tests[k]["p_raw"] for k in family])
    adj = holm_bonferroni(raw)
    for k, p in zip(family, adj):
        tests[k]["p_holm"] = float(p)
        tests[k]["p_holm_pass_0.05"] = bool(p < 0.05)

    # ---- Secondary: D2-only relative ASR reduction ----
    if D2.exists():
        d2 = json.loads(D2.read_text())
        subs2 = _subjects(d2)
        rel2 = np.array([d2["per_subject"][s]["pooled"]["relative_asr_reduction"] for s in subs2])
        tests["D2_only_relative_asr_reduction"] = {
            **_pack(rel2, {"unit": "fractional reduction"}),
            "hypothesis": "secondary (guard alone, not in Holm family)",
            "note": "not part of the pre-registered primary family; reported as secondary",
        }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "holm_family": family,
        "tests": tests,
        "inputs": {
            "a1": str(A1.relative_to(ROOT)),
            "a3": str(A3.relative_to(ROOT)),
            "d2": str(D2.relative_to(ROOT)),
            "d1_d4": str(D14.relative_to(ROOT)) if D14.exists() else None,
        },
    }, indent=2))
    print(f"wrote {OUT}")
    for k, v in tests.items():
        if "p_raw" in v:
            ph = v.get("p_holm", float("nan"))
            print(f"{k:38s} mean={v['mean']:.4f} CI95=[{v['ci95'][0]:.4f},{v['ci95'][1]:.4f}] "
                  f"p_raw={v['p_raw']:.4g} p_holm={ph:.4g}")
        else:
            print(f"{k:38s} {v.get('status')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
