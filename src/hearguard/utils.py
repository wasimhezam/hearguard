"""Small shared utilities (hashing, verification, config paths)."""

from __future__ import annotations

import hashlib
from pathlib import Path


def md5sum(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Return the MD5 hex digest of a file (streamed, memory-safe)."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_file(path: str | Path, expected_size: int, expected_md5: str) -> bool:
    """Return True iff the file exists with the expected byte size and MD5 digest."""
    p = Path(path)
    if not p.is_file():
        return False
    if p.stat().st_size != int(expected_size):
        return False
    return md5sum(p) == expected_md5.lower().removeprefix("md5:")
