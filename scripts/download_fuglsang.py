"""Download and verify the Fuglsang et al. EEG & audio AAD dataset (Zenodo 1199011).

Only `DATA_preproc.zip` (preprocessed EEG at 64 Hz + aligned attended/unattended
envelopes) and the authors' `preproc_data.m` are downloaded; the 16 GB raw EEG archive
and the separate AUDIO.zip are not needed.

Uses `curl -4` because IPv6 connectivity to Zenodo was unreliable on the build machine.
Safe to re-run: if the local archive already matches size+MD5 it skips the download.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from hearguard.utils import verify_file

RECORD_ID = "1199011"
CONCEPT_ID = "1199010"
DOI = "10.5281/zenodo.1199011"
API_URL = f"https://zenodo.org/api/records/{RECORD_ID}"
BASE_URL = f"https://zenodo.org/api/records/{RECORD_ID}/files"
DEFAULT_DIR = Path("data/raw/fuglsang")

FILES = {
    "DATA_preproc.zip": {
        "size": 1_838_947_136,
        "md5": "1c1ca1390ad99ff41c33f36ca67f8418",
    },
    "preproc_data.m": {
        "size": 6_252,
        "md5": "7723ddc5334f5aa1f473143251fdcffd",
    },
}
EXPECTED_LICENSE = "cc-by-nc-4.0"


def fetch_metadata(timeout: int = 60) -> dict:
    """Fetch the Zenodo record metadata via curl (IPv4) and sanity-check it."""
    proc = subprocess.run(
        ["curl", "-4", "-sS", "--connect-timeout", "20", "--max-time", str(timeout),
         "-A", "hearguard-data", API_URL],
        check=True, capture_output=True, text=True,
    )
    meta = json.loads(proc.stdout)
    assert str(meta["id"]) == RECORD_ID, meta.get("id")
    assert meta["doi"] == DOI, meta.get("doi")
    assert (meta["metadata"].get("license") or {}).get("id") == EXPECTED_LICENSE
    files = {f["key"]: f for f in meta["files"]}
    for key, spec in FILES.items():
        f = files[key]
        assert f["size"] == spec["size"], (key, f["size"])
        assert f["checksum"] == f"md5:{spec['md5']}", (key, f["checksum"])
    return meta


def download_one(key: str, out_dir: Path, force: bool = False, attempts: int = 80) -> Path:
    spec = FILES[key]
    out = out_dir / key
    out.parent.mkdir(parents=True, exist_ok=True)
    if not force and verify_file(out, spec["size"], spec["md5"]):
        print(f"[ok] already present and verified: {out} ({spec['size']} bytes)")
        return out
    if force and out.exists():
        out.unlink()
    url = f"{BASE_URL}/{key}/content"
    for attempt in range(1, attempts + 1):
        have = out.stat().st_size if out.is_file() else 0
        if have > spec["size"]:
            raise SystemExit(f"[fail] {out} larger than expected; remove it and retry")
        if have == spec["size"]:
            break
        cmd = [
            "curl", "-4", "-L", "--fail", "-C", "-",
            "--connect-timeout", "30", "--max-time", "1800",
            "-A", "hearguard-data", "-o", str(out), url,
        ]
        print(f"[attempt {attempt}] {key}: resuming from {have / 1e6:.1f} MB")
        rc = subprocess.run(cmd).returncode
        now = out.stat().st_size if out.is_file() else 0
        print(f"[attempt {attempt}] curl rc={rc}, now {now / 1e6:.1f} MB")
        if rc != 0:
            time.sleep(min(5 * attempt, 30))
    if not verify_file(out, spec["size"], spec["md5"]):
        size = out.stat().st_size if out.is_file() else 0
        raise SystemExit(
            f"[fail] verification failed for {out} (size={size}, expected={spec['size']}); "
            "re-run the script to resume"
        )
    print(f"[ok] downloaded and verified {out} MD5={spec['md5']} size={spec['size']}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-metadata", action="store_true")
    ap.add_argument("--files", nargs="+", default=list(FILES), choices=list(FILES))
    args = ap.parse_args(argv)

    if not args.skip_metadata:
        meta = fetch_metadata()
        print(f"[meta] {meta['metadata']['title']} | {meta['doi']} | "
              f"license={EXPECTED_LICENSE} | published={meta['metadata'].get('publication_date')}")

    if args.verify_only:
        ok = all(
            verify_file(args.out_dir / k, spec["size"], spec["md5"])
            for k, spec in FILES.items()
        )
        print("[ok] all verified" if ok else "[fail] not all files verified")
        return 0 if ok else 1

    for key in args.files:
        download_one(key, args.out_dir, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
