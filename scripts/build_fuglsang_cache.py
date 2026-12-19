"""Build cached Fuglsang trials and randomized-candidate window datasets.

Outputs under data/processed/fuglsang/:
- trials/<subject>.npz    filtered EEG (64, T) + envelopes (2, T) per trial
- windows/win{w}s/<subject>.npz   WindowedAAD arrays with randomized candidate order
- cache_manifest.json     counts, seeds, preprocessing parameters, data checks

Preprocessing (fixed before modelling):
- exclude EXG1/EXG2 EOG columns (keep 64 scalp channels),
- band-pass EEG 0.5-8 Hz and both envelopes 0.5-8 Hz (zero-phase 4th-order Butterworth
  sosfiltfilt, applied independently to each trial),
- non-overlapping windows of w seconds (default 2 s and 5 s),
- candidate order (wavA attended vs wavB unattended) randomized per window with a
  deterministic seed: subject index * 100 + round(w * 10).

Inputs: data/raw/fuglsang/extracted/S*_data_preproc.mat (extracted via
scripts/inspect_fuglsang.py, or directly from the stored zip by this script if needed).
"""

from __future__ import annotations

import argparse
import json
import time
import zipfile
from pathlib import Path

import numpy as np

from hearguard.data.fuglsang import (
    DEFAULT_FS,
    EXTRACT_DIR,
    RAW_DIR,
    list_mat_files,
    load_fuglsang_mat,
    subject_from_filename,
    subject_sort_key,
)
from hearguard.data.windows import build_aligned_windows, save_windows
from hearguard.signal import bandpass_filter

EEG_BAND_HZ = (0.5, 8.0)
ENVELOPE_BAND_HZ = (0.5, 8.0)
ZIP_PATH = RAW_DIR / "DATA_preproc.zip"


def extract_subject_mats(zip_path: Path, extract_dir: Path) -> list[Path]:
    """Extract S{n}_data_preproc.mat members (stored) from the verified archive."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            name = info.filename
            if not name.endswith("_data_preproc.mat"):
                continue
            target = extract_dir / Path(name).name
            if target.is_file() and target.stat().st_size == info.file_size:
                continue
            print(f"[extract] {name} ({info.file_size / 1e6:.1f} MB)")
            with zf.open(info) as src, open(target, "wb") as dst:
                while chunk := src.read(1 << 20):
                    dst.write(chunk)
    return list_mat_files(extract_dir)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--processed", type=Path, default=Path("data/processed/fuglsang"))
    ap.add_argument("--extract-dir", type=Path, default=EXTRACT_DIR)
    ap.add_argument("--zip", type=Path, default=ZIP_PATH)
    ap.add_argument("--windows", type=float, nargs="+", default=[2.0, 5.0])
    ap.add_argument("--subjects", nargs="*", default=None,
                    help="subject ids like S10; default all extracted MAT files")
    args = ap.parse_args(argv)

    processed = args.processed
    trials_dir = processed / "trials"
    trials_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    mat_files = list_mat_files(args.extract_dir)
    if args.subjects:
        wanted = set(args.subjects)
        mat_files = [p for p in mat_files if subject_from_filename(p) in wanted]
    if not mat_files:
        raise SystemExit(f"no S*_data_preproc.mat found in {args.extract_dir}; run inspect_fuglsang.py")

    existing_manifest: dict = {}
    man_path = processed / "cache_manifest.json"
    if man_path.is_file():
        try:
            existing_manifest = json.loads(man_path.read_text())
        except Exception:
            existing_manifest = {}
    manifest: dict = {
        "source": "Fuglsang et al. DATA_preproc.zip",
        "fs_hz": DEFAULT_FS,
        "n_eeg_channels": 64,
        "excluded_eog_columns": ["EXG1", "EXG2"],
        "eeg_band_hz": list(EEG_BAND_HZ),
        "envelope_band_hz": list(ENVELOPE_BAND_HZ),
        "windows_s": list(args.windows),
        "subjects": dict(existing_manifest.get("subjects", {})),
        "generated_unix": int(time.time()),
    }

    for mat_path in mat_files:
        subj = subject_from_filename(mat_path)
        sidx = subject_sort_key(subj)
        t_sub = time.time()
        sub = load_fuglsang_mat(mat_path)
        trial_ids = sorted(sub.trial_ids)
        eeg_f: dict[int, np.ndarray] = {}
        env_f: dict[int, np.ndarray] = {}
        for tid in trial_ids:
            eeg_f[tid] = bandpass_filter(
                sub.eeg[tid].astype(np.float64), sub.fs, *EEG_BAND_HZ
            ).astype(np.float32)
            env_f[tid] = bandpass_filter(
                sub.env[tid].astype(np.float64), sub.fs, *ENVELOPE_BAND_HZ
            ).astype(np.float32)

        # trial cache
        arrays = {}
        for tid in trial_ids:
            arrays[f"eeg_{tid:02d}"] = eeg_f[tid]
            arrays[f"env_{tid:02d}"] = env_f[tid]
        trial_out = trials_dir / f"{subj}.npz"
        np.savez(trial_out, **arrays)

        subj_info: dict = {
            "n_trials": len(trial_ids),
            "trial_lengths": sorted(set(int(eeg_f[t].shape[-1]) for t in trial_ids)),
            "trials_cache": str(trial_out),
            "fs_hz": sub.fs,
            "channels": list(sub.channel_names),
            "event_value_counts": {
                str(v): sum(1 for t in trial_ids if sub.event_value.get(t) == v)
                for v in sorted(set(sub.event_value.values()))
            },
            "windows": {},
            "raw_stats": {
                "eeg_std_per_trial_min": float(min(sub.eeg[t].std() for t in trial_ids)),
                "eeg_std_per_trial_max": float(max(sub.eeg[t].std() for t in trial_ids)),
                "envA_std_per_trial_median": float(np.median([sub.env[t][0].std() for t in trial_ids])),
                "envB_std_per_trial_median": float(np.median([sub.env[t][1].std() for t in trial_ids])),
            },
        }
        for w in args.windows:
            seed = sidx * 100 + int(round(w * 10))
            ws = build_aligned_windows(
                [eeg_f[t] for t in trial_ids], [env_f[t] for t in trial_ids],
                fs=sub.fs, window_s=w, trial_ids=np.asarray(trial_ids), seed=seed,
            )
            out = processed / "windows" / f"win{w:g}s" / f"{subj}.npz"
            save_windows(ws, out)
            per_trial = {int(t): int((ws.trial == t).sum()) for t in trial_ids}
            subj_info["windows"][f"{w:g}"] = {
                "n_windows": int(len(ws)),
                "seed": seed,
                "positive_label_fraction": float(ws.y.mean()),
                "per_trial": per_trial,
                "path": str(out),
                "bytes": out.stat().st_size,
            }
        manifest["subjects"][subj] = subj_info
        counts = ", ".join(
            f"{w:g}s={subj_info['windows'][f'{w:g}']['n_windows']}" for w in args.windows
        )
        print(f"[ok] {subj}: trials={len(trial_ids)}, lengths={subj_info['trial_lengths']}, "
              f"windows {counts} ({time.time() - t_sub:.1f}s)", flush=True)

    man_path.write_text(json.dumps(manifest, indent=2))
    print(f"[done] manifest -> {man_path} ({time.time() - t0:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
