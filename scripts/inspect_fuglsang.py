"""Inspect the Fuglsang preprocessed MAT files without assuming their exact layout.

Extracts one or more `S{n}_data_preproc.mat` members from DATA_preproc.zip (the zip
stores them uncompressed) into data/raw/fuglsang/extracted/, loads them with
scipy.io.loadmat and prints a generic structural summary. Writes a JSON manifest.

Usage:
    PYTHONPATH=src .venv/bin/python scripts/inspect_fuglsang.py --subjects 10
    PYTHONPATH=src .venv/bin/python scripts/inspect_fuglsang.py          # all 18
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ZIP = Path("data/raw/fuglsang/DATA_preproc.zip")
EXTRACT_DIR = Path("data/raw/fuglsang/extracted")
MANIFEST = Path("data/processed/fuglsang_manifest.json")


def extract_member(zf: zipfile.ZipFile, name: str, out_dir: Path) -> Path:
    target = out_dir / name
    target.parent.mkdir(parents=True, exist_ok=True)
    info = zf.getinfo(name)
    if target.is_file() and target.stat().st_size == info.file_size:
        return target
    with zf.open(info) as src, open(target, "wb") as dst:
        while chunk := src.read(1 << 20):
            dst.write(chunk)
    return target


def _obj_summary(v, depth: int = 0, max_depth: int = 3) -> object:
    """JSON-friendly summary of a scipy loadmat object."""
    if depth > max_depth:
        return "..."
    if hasattr(v, "_fieldnames"):
        return {
            f: _obj_summary(getattr(v, f), depth + 1, max_depth)
            for f in v._fieldnames
        }
    if isinstance(v, np.ndarray):
        if v.dtype == object:
            flat = v.ravel()
            return {
                "kind": "cell",
                "shape": list(v.shape),
                "items": [_obj_summary(flat[i], depth + 1, max_depth) for i in range(min(flat.size, 6))],
                "n_items": int(v.size),
            }
        if v.dtype.kind in "US":
            return {"kind": "str", "value": str(v.ravel()[0]) if v.size else ""}
        arr = np.asarray(v)
        out = {
            "kind": "ndarray",
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
        }
        if arr.size and np.issubdtype(arr.dtype, np.number):
            finite = arr[np.isfinite(arr)]
            if finite.size:
                out.update(
                    min=float(finite.min()), max=float(finite.max()),
                    mean=float(finite.mean()), n_nonfinite=int(arr.size - finite.size),
                )
        return out
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    if isinstance(v, (bytes, str)):
        return str(v)
    return type(v).__name__


def inspect_subject(mat_path: Path) -> dict:
    mat = loadmat(str(mat_path), squeeze_me=False, struct_as_record=False)
    keys = [k for k in mat if not k.startswith("__")]
    info = {"file": str(mat_path), "bytes": mat_path.stat().st_size, "top_keys": keys}
    info["structure"] = {k: _obj_summary(mat[k]) for k in keys}
    # targeted trial summary if the expected `data` struct is present
    data = mat.get("data")
    if data is not None:
        sim = {
            "type": type(data).__name__,
            "shape": list(data.shape) if isinstance(data, np.ndarray) else None,
            "dtype": str(data.dtype) if isinstance(data, np.ndarray) else None,
        }
        if isinstance(data, np.ndarray) and data.dtype == object:
            first = data.ravel()[0]
            if hasattr(first, "_fieldnames"):
                sim["item_fields"] = list(first._fieldnames)
                fields = {}
                for f in first._fieldnames:
                    val = getattr(first, f)
                    fields[f] = _obj_summary(val, 0, 2)
                sim["item_summary"] = fields
            sim["n_items"] = int(data.size)
        info["data_struct"] = sim
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zip", type=Path, default=ZIP)
    ap.add_argument("--extract-dir", type=Path, default=EXTRACT_DIR)
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--subjects", nargs="*", type=int, default=None,
                    help="subject numbers (1..18); default all")
    args = ap.parse_args(argv)

    with zipfile.ZipFile(args.zip) as zf:
        names = sorted(n for n in zf.namelist() if n.endswith("_data_preproc.mat"))
        print(f"[zip] {len(names)} subject MAT files: {names[:3]} ... {names[-2:]}")
        wanted = args.subjects
        if wanted is None:
            wanted = list(range(1, 19))
        manifest = {}
        if args.manifest.is_file():
            try:
                manifest = json.loads(args.manifest.read_text())
            except Exception:
                manifest = {}
        for sn in wanted:
            name = f"S{sn}_data_preproc.mat"
            if name not in zf.namelist():
                print(f"[skip] {name} not in archive")
                continue
            path = extract_member(zf, name, args.extract_dir)
            print(f"[inspect] {name} ({path.stat().st_size / 1e6:.1f} MB)")
            info = inspect_subject(path)
            manifest[name] = info
            print(json.dumps({k: info[k] for k in ("data_struct",) if k in info}, indent=1)[:2000])
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(manifest, indent=2))
        print(f"[ok] manifest -> {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
