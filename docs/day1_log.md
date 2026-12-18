# Day 1 log — 18 December 2026

## Environment
- Host: Linux `wasimhezam-t470`, 4 CPU cores, 15 GiB RAM, ~82 GB free.
- System Python 3.13.5; `uv 0.13.15`; git 2.47.3.
- Repo: `/home/wasim/hearguard`; venv `.venv` (Python 3.13.5).
- Installed: numpy 2.5.5, scipy 1.18.1, scikit-learn 1.10.0, h5py (see
  `requirements.lock`), matplotlib 3.11.2, pandas 3.1.2, pytest 9.2.0; package
  `hearguard==0.1.0` editable. PyTorch is deferred to Day 6+ (CPU wheel).
- Tests: `PYTHONPATH=src .venv/bin/python -m pytest -q` → 3 passed.

## Data
- Imperial College Ear-EEG AAD dataset: Zenodo record `10260082`,
  DOI `10.5281/zenodo.10260082`, CC-BY-4.0.
- Archive: `icl_earEEG_dataset.zip`, 560,863,717 bytes,
  MD5 `84692382ccc59a513e78188acd4ad667`.
- Zenodo API initially timed out over IPv6 (`getent hosts` returned IPv6 first; curl
  exit 35). `curl -4` succeeds. Download script and inspect script force IPv4.
- Download started in background at ~09:04 UTC; verification and HDF5 inspection pending.

## Decisions
- Repo name/brand: **HearGuard**; MIT for code; datasets not redistributed.
- Package layout `src/hearguard`; configs for data/model/attack/defense; prereg freeze
  planned for Day 3 (20 Dec).
- No results yet; README/docs explicitly state scaffolding status.

## Next
- Verify archive MD5; list members; extract HDF5; write `imperial_manifest.json`.
- Confirm channels/units/trials/labels/audio alignment from the actual file, not
  assumptions.
- Then download Fuglsang preprocessed and freeze `prereg-v1`.
