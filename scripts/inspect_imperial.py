"""Inspect the Imperial ear-EEG archive without assuming its internal structure.

- verifies the archive size/MD5,
- lists members and summarizes file types/sizes,
- extracts the HDF5 file (and small text/metadata files), skipping audio by default,
- walks the HDF5 tree and writes a JSON manifest of groups, datasets, shapes, dtypes, attrs.

Run after `scripts/download_imperial.py`:
    PYTHONPATH=src .venv/bin/python scripts/inspect_imperial.py
"""

from __future__ import annotations

import argparse
import json
import zipfile
from collections import Counter
from pathlib import Path

import h5py

from hearguard.utils import verify_file

ZIP = Path("data/raw/imperial/icl_earEEG_dataset.zip")
EXPECTED_SIZE = 560_863_717
EXPECTED_MD5 = "84692382ccc59a513e78188acd4ad667"
EXTRACT_DIR = Path("data/raw/imperial/extracted")
MANIFEST = Path("data/processed/imperial_manifest.json")
SKIP_AUDIO = (".wav", ".flac", ".mp3", ".m4a", ".ogg")


def summarize_zip(zf: zipfile.ZipFile) -> dict:
    infos = zf.infolist()
    by_ext: Counter[str] = Counter()
    bytes_by_ext: Counter[str] = Counter()
    for i in infos:
        ext = Path(i.filename).suffix.lower() or "<none>"
        by_ext[ext] += 1
        bytes_by_ext[ext] += i.file_size
    return {
        "n_members": len(infos),
        "total_uncompressed_bytes": sum(i.file_size for i in infos),
        "by_extension": {
            ext: {"count": by_ext[ext], "uncompressed_bytes": bytes_by_ext[ext]}
            for ext in sorted(by_ext)
        },
        "members": [
            {"name": i.filename, "size": i.file_size, "compressed": i.compress_size}
            for i in infos
        ],
    }


def _attrs(obj) -> dict:
    out = {}
    for k, v in obj.attrs.items():
        if isinstance(v, bytes):
            v = v.decode("utf-8", "replace")
        elif hasattr(v, "tolist"):
            v = v.tolist()
        try:
            json.dumps(v)
        except TypeError:
            v = str(v)
        out[str(k)] = v
    return out


def walk_h5(h5: h5py.File, max_depth: int = 3) -> list[dict]:
    rows: list[dict] = []

    def visit(name: str, obj, depth: int) -> None:
        row = {"path": "/" + name if name else "/", "kind": type(obj).__name__}
        if isinstance(obj, h5py.Dataset):
            row.update(
                shape=list(obj.shape),
                dtype=str(obj.dtype),
                chunks=obj.chunks,
                compression=obj.compression,
            )
            if obj.size and obj.ndim <= 2:
                try:
                    sample = obj[0] if obj.ndim == 1 else obj[0, 0]
                    row["first_value"] = float(sample) if hasattr(sample, "__float__") else str(sample)
                except Exception:
                    pass
        row["attrs"] = _attrs(obj)
        rows.append(row)
        if depth < max_depth and isinstance(obj, h5py.Group):
            for child_name, child in obj.items():
                visit(f"{name}/{child_name}" if name else child_name, child, depth + 1)

    visit("", h5, 0)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zip", type=Path, default=ZIP)
    ap.add_argument("--extract-dir", type=Path, default=EXTRACT_DIR)
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--extract-audio", action="store_true")
    args = ap.parse_args(argv)

    if not verify_file(args.zip, EXPECTED_SIZE, EXPECTED_MD5):
        raise SystemExit(f"[fail] archive missing or failed verification: {args.zip}")

    args.extract_dir.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(args.zip) as zf:
        zsummary = summarize_zip(zf)
        print(f"[zip] {zsummary['n_members']} members, "
              f"{zsummary['total_uncompressed_bytes'] / 1e9:.2f} GB uncompressed")
        for ext, info in zsummary["by_extension"].items():
            print(f"      {ext:8s} {info['count']:4d} files  {info['uncompressed_bytes'] / 1e6:9.1f} MB")

        extracted = []
        for info in zf.infolist():
            if info.is_dir():
                continue
            ext = Path(info.filename).suffix.lower()
            if ext in SKIP_AUDIO and not args.extract_audio:
                continue
            rel = Path(info.filename)
            if rel.parts and rel.parts[0] == "upload_folder":
                rel = Path(*rel.parts[1:])
            if not rel.parts:
                continue
            target = args.extract_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_file() and target.stat().st_size == info.file_size:
                extracted.append(str(target))
                continue
            print(f"[extract] {info.filename} ({info.file_size / 1e6:.1f} MB)")
            with zf.open(info) as src, open(target, "wb") as dst:
                while chunk := src.read(1 << 20):
                    dst.write(chunk)
            extracted.append(str(target))

    h5_files = [Path(p) for p in extracted if p.lower().endswith((".h5", ".hdf5"))]
    manifest = {
        "archive": str(args.zip),
        "archive_md5": EXPECTED_MD5,
        "archive_bytes": EXPECTED_SIZE,
        "zip": zsummary,
        "extracted": extracted,
        "hdf5": {},
    }
    for h5_path in h5_files:
        print(f"[h5] {h5_path}")
        with h5py.File(h5_path, "r") as h5:
            rows = walk_h5(h5)
        for row in rows:
            if row["kind"] == "Dataset":
                print(f"      {row['path']:60s} shape={row['shape']} dtype={row['dtype']} "
                      f"attrs={row['attrs']}")
            else:
                print(f"      {row['path']:60s} [{row['kind']}] attrs={row['attrs']}")
        manifest["hdf5"][str(h5_path)] = rows

    args.manifest.write_text(json.dumps(manifest, indent=2))
    print(f"[ok] manifest -> {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
