"""Build cached Imperial ear-EEG trials and window datasets.

Outputs (git-ignored, under data/processed/imperial/):
- envelopes/trial_XX_{attended,ignored}.npy  (computed once from the WAVs)
- trials/sub-XXX.npz                          filtered EEG + aligned envelopes per trial
- windows/win{window_s}s/sub-XXX.npz          WindowedAAD arrays (x,y,env,trial,starts)
- cache_manifest.json                         counts, seeds, preprocessing parameters

The candidate order is randomized per window with a deterministic seed
(subject index * 100 + round(window_s * 10)), so candidate 0/1 are exchangeable and
`y` is the index of the attended candidate. Decisions are scored against `y`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from hearguard.data.imperial import (
    ENVELOPE_BAND_HZ,
    ENVELOPE_POWER,
    filter_eeg_trial,
    load_imperial,
    save_windows,
    windows_for_subject,
)

DEFAULT_ROOT = Path("data/raw/imperial/extracted")
DEFAULT_PROCESSED = Path("data/processed/imperial")
EEG_BAND_HZ = (0.5, 8.0)


def _subject_index(subject: str) -> int:
    return int(subject.split("-")[-1])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED)
    ap.add_argument("--windows", type=float, nargs="+", default=[2.0])
    ap.add_argument("--subjects", nargs="*", default=None,
                    help="optional subject ids (e.g. sub-000); default all")
    ap.add_argument("--no-trials", action="store_true",
                    help="do not (re)write filtered trial cache")
    args = ap.parse_args(argv)

    t0 = time.time()
    processed = args.processed
    env_cache = processed / "envelopes"
    trials_dir = processed / "trials"
    trials_dir.mkdir(parents=True, exist_ok=True)

    print(f"[load] {args.root} (envelope cache: {env_cache})")
    data = load_imperial(args.root, cache_dir=env_cache)
    subjects = data.subjects()
    if args.subjects:
        missing = sorted(set(args.subjects) - set(subjects))
        if missing:
            raise SystemExit(f"unknown subjects: {missing}")
        subjects = sorted(args.subjects)
    print(f"[load] {len(subjects)} subjects, fs={data.fs}, channels={data.channels}, "
          f"non-empty trials={sum(len(data.eeg[s]) for s in subjects)}, "
          f"envelope cache={'hit' if any(env_cache.glob('*.npy')) else 'built'}")

    manifest: dict = {
        "source_root": str(args.root),
        "fs_hz": data.fs,
        "channels": list(data.channels),
        "eeg_band_hz": list(EEG_BAND_HZ),
        "envelope_band_hz": list(ENVELOPE_BAND_HZ),
        "envelope_power": ENVELOPE_POWER,
        "windows_s": list(args.windows),
        "subjects": {},
        "generated_unix": int(time.time()),
    }

    for subj in subjects:
        sidx = _subject_index(subj)
        subj_info: dict = {"n_trials": len(data.eeg[subj]), "trials": sorted(data.eeg[subj])}
        if not args.no_trials:
            arrays = {}
            for tid in sorted(data.eeg[subj]):
                eeg_f = filter_eeg_trial(data.eeg[subj][tid], data.fs, EEG_BAND_HZ)
                env = data.env[tid]
                n = min(eeg_f.shape[-1], env.shape[-1])
                arrays[f"eeg_{tid:02d}"] = eeg_f[:, :n].astype(np.float32)
                arrays[f"env_{tid:02d}"] = env[:, :n].astype(np.float32)
            out = trials_dir / f"{subj}.npz"
            np.savez(out, **arrays)
            subj_info["trials_cache"] = str(out)
        for w in args.windows:
            seed = sidx * 100 + int(round(w * 10))
            ws = windows_for_subject(data, subj, window_s=w, seed=seed, eeg_band_hz=EEG_BAND_HZ)
            out = processed / "windows" / f"win{w:g}s" / f"{subj}.npz"
            save_windows(ws, out)
            per_trial = {int(t): int((ws.trial == t).sum()) for t in sorted(set(ws.trial.tolist()))}
            subj_info.setdefault("windows", {})[f"{w:g}"] = {
                "n_windows": int(len(ws)),
                "seed": seed,
                "positive_label_fraction": float(ws.y.mean()),
                "per_trial": per_trial,
                "path": str(out),
                "bytes": out.stat().st_size,
            }
        manifest["subjects"][subj] = subj_info
        nwin = ", ".join(
            f"{w:g}s={subj_info['windows'][f'{w:g}']['n_windows']}" for w in args.windows
        )
        print(f"[ok] {subj}: trials={len(data.eeg[subj])}, windows {nwin}  "
              f"({time.time() - t0:.1f}s)")

    for w in args.windows:
        n = sum(manifest["subjects"][s]["windows"][f"{w:g}"]["n_windows"] for s in subjects)
        pos = np.mean([manifest["subjects"][s]["windows"][f"{w:g}"]["positive_label_fraction"]
                       for s in subjects])
        print(f"[summary] window {w:g}s: {n} windows across {len(subjects)} subjects, "
              f"mean positive-label fraction {pos:.3f}")

    man_path = processed / "cache_manifest.json"
    man_path.parent.mkdir(parents=True, exist_ok=True)
    man_path.write_text(json.dumps(manifest, indent=2))
    print(f"[done] manifest -> {man_path} ({time.time() - t0:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
