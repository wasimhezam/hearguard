"""Static dataset facts shared by data builders and evaluation scripts.

Verified from the downloaded archives / record metadata on 18 Dec 2026 (see
docs/data_statement.md and data/README.md). Only facts read from source archives
or API metadata are listed here.
"""

from __future__ import annotations

DATASETS: dict[str, dict] = {
    "imperial": {
        "fs": 256.0,          # HDF5 /fs = b'256'
        "n_channels": 2,      # left_ear, right_ear
        "window_hop_s": None,  # non-overlapping
    },
    "fuglsang": {
        "fs": 64.0,           # preproc_data.m: resampled to 64 Hz
        "n_channels": 64,     # 64-channel BioSemi after preprocessing
        "window_hop_s": None,
    },
}


def dataset_fs(name: str) -> float:
    return float(DATASETS[name]["fs"])


def dataset_channels(name: str) -> int:
    return int(DATASETS[name]["n_channels"])
