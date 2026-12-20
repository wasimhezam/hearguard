"""Merge split attack-result JSONs (per-worker subject blocks) into one dataset file.

Usage:
    python scripts/merge_attack_results.py --kind a1 --out results/attacks/fuglsang/m1_win2s/a1_results.json \
        results/attacks/fuglsang/m1_win2s/a1_S1-S9.json results/attacks/fuglsang/m1_win2s/a1_S10-S18.json
    python scripts/merge_attack_results.py --kind a3 --out results/attacks/fuglsang/m1_win2s/a3_results.json \
        results/attacks/fuglsang/m1_win2s/a3_S1-S9.json results/attacks/fuglsang/m1_win2s/a3_S10-S18.json

The merged summary is recomputed from per-subject values with the same subject-level
bootstrap (10,000 resamples, seed 0) used by the runners, so it is identical to a single
18-subject run with the same deterministic folds.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from hearguard.stats import bootstrap_ci


def _block(values: dict[str, float]) -> dict:
    v = np.array(list(values.values()), dtype=np.float64)
    ci = bootstrap_ci(v, n_boot=10_000, seed=0)
    return {
        "values": {s: float(x) for s, x in values.items()},
        "mean": float(v.mean()),
        "sd": float(v.std(ddof=1)) if v.size > 1 else 0.0,
        "ci95": [float(ci["lo"]), float(ci["hi"])],
    }


def _merge_a1(parts: list[dict]) -> dict:
    per_subject: dict = {}
    folds: list = []
    for p in parts:
        for s, block in p["per_subject"].items():
            if s in per_subject:
                raise ValueError(f"duplicate subject {s}")
            per_subject[s] = block
        folds.extend(p.get("folds", []))
    budgets = list(parts[0]["config"]["budgets_db"])
    summary = {}
    for b in budgets:
        key = str(float(b))
        summary[key] = {
            field: _block({s: per_subject[s][key][field] for s in per_subject})
            for field in ("clean_accuracy", "asr", "random_wrong_rate", "excess_wrong_rate")
        }
    config = dict(parts[0]["config"])
    config["subjects"] = list(per_subject.keys())
    return {
        "config": config,
        "per_subject": per_subject,
        "folds": folds,
        "summary": summary,
        "merged_from": [p["config"].get("subjects", []) for p in parts],
        "elapsed_seconds": float(sum(p.get("elapsed_seconds", 0.0) for p in parts)),
        "finished_unix": int(max(p.get("finished_unix", 0) for p in parts)),
    }


def _merge_a3(parts: list[dict]) -> dict:
    per_subject: dict = {}
    folds: list = []
    for p in parts:
        for s, block in p["per_subject"].items():
            if s in per_subject:
                raise ValueError(f"duplicate subject {s}")
            per_subject[s] = block
        folds.extend(p.get("folds", []))
    fractions = list(parts[0]["config"]["fractions"])
    summary = {}
    for f in fractions:
        key = str(float(f))
        acc = {s: per_subject[s][key]["accuracy"] for s in per_subject}
        drop = {s: per_subject[s][key]["drop_vs_clean_pp"] for s in per_subject}
        summary[key] = {"accuracy": _block(acc), "drop_vs_clean_pp": _block(drop)}
    config = dict(parts[0]["config"])
    config["subjects"] = list(per_subject.keys())
    return {
        "config": config,
        "per_subject": per_subject,
        "folds": folds,
        "summary": summary,
        "merged_from": [p["config"].get("subjects", []) for p in parts],
        "elapsed_seconds": float(sum(p.get("elapsed_seconds", 0.0) for p in parts)),
        "finished_unix": int(max(p.get("finished_unix", 0) for p in parts)),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kind", choices=["a1", "a3"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("inputs", type=Path, nargs="+")
    args = ap.parse_args(argv)
    parts = [json.loads(p.read_text()) for p in args.inputs]
    merged = _merge_a1(parts) if args.kind == "a1" else _merge_a3(parts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(merged, indent=2))
    print(f"wrote {args.out}: {len(merged['per_subject'])} subjects")
    for key, block in merged["summary"].items():
        if args.kind == "a1":
            e = block["excess_wrong_rate"]
            print(f"  {key:>6s} dB: excess={e['mean']*100:.1f}pp CI95="
                  f"[{e['ci95'][0]*100:.1f},{e['ci95'][1]*100:.1f}] "
                  f"ASR={block['asr']['mean']*100:.1f}% rnd={block['random_wrong_rate']['mean']*100:.1f}%")
        else:
            d = block["drop_vs_clean_pp"]
            print(f"  {key:>6s}: acc={block['accuracy']['mean']*100:.2f}% "
                  f"drop={d['mean']:.2f}pp CI95=[{d['ci95'][0]:.2f},{d['ci95'][1]:.2f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
