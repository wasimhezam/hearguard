"""Download and verify the Imperial College Ear-EEG AAD dataset (Zenodo 10260082).

Uses `curl -4` because IPv6 connectivity to Zenodo was unreliable on the build machine.
Safe to re-run: if the local file already matches size+MD5 it skips the download.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from hearguard.utils import verify_file

RECORD_ID = "10260082"
DOI = "10.5281/zenodo.10260082"
API_URL = f"https://zenodo.org/api/records/{RECORD_ID}"
FILE_URL = f"https://zenodo.org/records/{RECORD_ID}/files/icl_earEEG_dataset.zip?download=1"
DEFAULT_OUT = Path("data/raw/imperial/icl_earEEG_dataset.zip")
EXPECTED_SIZE = 560_863_717
EXPECTED_MD5 = "84692382ccc59a513e78188acd4ad667"
EXPECTED_LICENSE = "cc-by-4.0"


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
    f = files["icl_earEEG_dataset.zip"]
    assert f["size"] == EXPECTED_SIZE, f["size"]
    assert f["checksum"] == f"md5:{EXPECTED_MD5}", f["checksum"]
    return meta


def download(out: Path, force: bool = False, attempts: int = 30) -> Path:
    """Download with resume-after-reset until the archive verifies.

    Zenodo resets long connections intermittently on this network; `curl -C -`
    resumes from the partial file on each attempt instead of restarting.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    if not force and verify_file(out, EXPECTED_SIZE, EXPECTED_MD5):
        print(f"[ok] already present and verified: {out} ({EXPECTED_SIZE} bytes)")
        return out
    if force and out.exists():
        out.unlink()

    for attempt in range(1, attempts + 1):
        have = out.stat().st_size if out.is_file() else 0
        if have > EXPECTED_SIZE:
            raise SystemExit(f"[fail] {out} is larger than expected; remove it and re-download")
        if have == EXPECTED_SIZE:
            break
        cmd = [
            "curl", "-4", "-L", "--fail", "-C", "-",
            "--connect-timeout", "30", "--max-time", "900",
            "-A", "hearguard-data", "-o", str(out), FILE_URL,
        ]
        print(f"[attempt {attempt}] resuming from {have / 1e6:.1f} MB")
        rc = subprocess.run(cmd).returncode
        now = out.stat().st_size if out.is_file() else 0
        print(f"[attempt {attempt}] curl rc={rc}, now {now / 1e6:.1f} MB")
        if rc != 0:
            time.sleep(min(5 * attempt, 30))

    if not verify_file(out, EXPECTED_SIZE, EXPECTED_MD5):
        size = out.stat().st_size if out.is_file() else 0
        raise SystemExit(
            f"[fail] verification failed for {out} (size={size}, expected={EXPECTED_SIZE}); "
            "re-run the script to resume"
        )
    print(f"[ok] downloaded and verified MD5={EXPECTED_MD5} size={EXPECTED_SIZE}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--skip-metadata", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    if not args.skip_metadata:
        meta = fetch_metadata()
        print(f"[meta] {meta['metadata']['title']} | {meta['doi']} | "
              f"license={EXPECTED_LICENSE} | published={meta['metadata'].get('publication_date')}")

    if args.verify_only:
        ok = verify_file(args.out, EXPECTED_SIZE, EXPECTED_MD5)
        print("[ok] verified" if ok else "[fail] not verified")
        return 0 if ok else 1

    download(args.out, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
