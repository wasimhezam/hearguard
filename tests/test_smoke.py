"""Smoke tests for the Day-1 repository skeleton."""

from pathlib import Path

import hearguard
from hearguard.utils import md5sum, verify_file


def test_version():
    assert hearguard.__version__ == "0.1.0"


def test_md5_and_verify(tmp_path: Path):
    p = tmp_path / "example.bin"
    p.write_bytes(b"hearguard")
    expected = md5sum(p)
    assert verify_file(p, 9, expected)
    assert verify_file(p, 9, "md5:" + expected)
    assert not verify_file(p, 10, expected)
    assert not verify_file(tmp_path / "missing.bin", 9, expected)


def test_configs_exist():
    root = Path(__file__).resolve().parents[1]
    for rel in [
        "configs/data/imperial.yaml",
        "configs/data/fuglsang.yaml",
        "configs/model/m1_trf.yaml",
        "configs/model/m2_eegnet.yaml",
        "configs/attack/pgd.yaml",
        "configs/defense/guard.yaml",
    ]:
        assert (root / rel).is_file(), rel
