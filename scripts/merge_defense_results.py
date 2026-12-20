"""Merge split defense-result JSONs (per-worker subject blocks) into one dataset file.

Works for the D2 guard runner and the D1/D4 runner, whose per-subject entries contain a
`pooled` metric dict. The merged summary is recomputed from per-subject values with the
same subject-level bootstrap (10,000 resamples, seed 0) as the runners.

Usage:
    python scripts/merge_defense_results.py --out results/defenses/fuglsang/m1_win2s/d2_guard_results.json \
        results/defenses/fuglsang/m1_win2s/d2_guard_S1-S9.json \
        results/defenses/fuglsang/m1_win2s/d2_guard_S10-S18.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from hearguard.stats import bootstrap_ci


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("inputs", type=Path, nargs="+")
    args = ap.parse_args(argv)
    parts = [json.loads(p.read_text()) for p in args.inputs]
    per_subject: dict = {}
    all_folds: list = []
    for p in parts:
        for s, block in p["per_subject"].items():
            if s in per_subject:
                raise ValueError(f"duplicate subject {s}")
            per_subject[s] = block
        all_folds.extend(p.get("folds", []))
    subjects = list(per_subject.keys())
    metric_keys = [k for k in per_subject[subjects[0]]["pooled"]]
    summary = {}
    for key in metric_keys:
        vals = np.array([per_subject[s]["pooled"][key] for s in subjects], dtype=np.float64)
        ci = bootstrap_ci(vals, n_boot=10_000, seed=0)
        summary[key] = {
            "values": {s: float(per_subject[s]["pooled"][key]) for s in subjects},
            "mean": float(vals.mean()),
            "sd": float(vals.std(ddof=1)) if vals.size > 1 else 0.0,
            "ci95": [float(ci["lo"]), float(ci["hi"])],
        }
    config = dict(parts[0]["config"])
    result = {
        "config": config,
        "summary": summary,
        "per_subject": per_subject,
        "folds": all_folds,
        "merged_from": [p["config"].get("subjects", []) for p in parts],
        "elapsed_seconds": float(sum(p.get("elapsed_seconds", 0.0) for p in parts)),
        "finished_unix": int(max(p.get("finished_unix", 0) for p in parts)),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(f"wrote {args.out}: {len(per_subject)} subjects, {len(all_folds)} folds")
    for key in metric_keys:
        b = summary[key]
        if key.startswith("n_"):
            continue
        print(f"  {key:34s} mean={b['mean']:.4f} sd={b['sd']:.4f} "
              f"CI95=[{b['ci95'][0]:.4f},{b['ci95'][1]:.4f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
