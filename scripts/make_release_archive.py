"""Create the Zenodo-ready release archive from a tagged git ref.

The archive is produced with `git archive`, so it contains only committed files
(code, configs, frozen results, docs, award PDF/transcript) and excludes raw or
processed data, virtual environments, ignored rendered WAVs and the MP4. This
keeps raw dataset redistribution out of the record and makes the archive
reproducible from the frozen tag.

Usage:
    python scripts/make_release_archive.py --ref HEAD --out /tmp/opencode/HearGuard_v1.0_zenodo_draft.tar.gz
    python scripts/make_release_archive.py --ref results-v1 --out submission/HearGuard_v1.0_zenodo.tar.gz
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ref", default="HEAD", help="git tag/commit to archive (use results-v1 at freeze)")
    ap.add_argument("--out", type=Path, required=True, help="output .tar.gz path")
    ap.add_argument("--prefix", default="HearGuard-v1.0.0/")
    ap.add_argument("--require-clean", action="store_true", help="fail if tracked files are dirty")
    args = ap.parse_args(argv)

    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=ROOT, text=True, capture_output=True, check=True,
    ).stdout.strip()
    if args.require_clean and status:
        print("error: tracked files are dirty:\n" + status, file=sys.stderr)
        return 1

    commit = subprocess.run(
        ["git", "rev-parse", f"{args.ref}^{{commit}}"],
        cwd=ROOT, text=True, capture_output=True, check=True,
    ).stdout.strip()
    describe = subprocess.run(
        ["git", "describe", "--tags", "--always", args.ref],
        cwd=ROOT, text=True, capture_output=True, check=True,
    ).stdout.strip()

    out = args.out if args.out.is_absolute() else ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "archive", "--format=tar.gz", f"--prefix={args.prefix}", "-o", str(out), args.ref],
        cwd=ROOT, check=True,
    )

    with tarfile.open(out, "r:gz") as tf:
        members = [m for m in tf.getmembers() if m.isfile()]
    forbidden = [m.name for m in members
                 if "/data/raw/" in m.name or "/data/processed/" in m.name
                 or m.name.endswith((".wav", ".mp4", ".h5", ".zip"))]
    if forbidden:
        out.unlink(missing_ok=True)
        print("error: forbidden data/audio files in archive: " + ", ".join(forbidden[:5]),
              file=sys.stderr)
        return 1

    manifest = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ref": args.ref,
        "describe": describe,
        "commit": commit,
        "archive": str(out.relative_to(ROOT)) if out.is_relative_to(ROOT) else str(out),
        "bytes": out.stat().st_size,
        "sha256": sha256(out),
        "n_files": len(members),
        "prefix": args.prefix,
        "excluded": ["raw/processed EEG and audio data", ".venv", "rendered WAV/MP4", "per-subject parts/"],
    }
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
