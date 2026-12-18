# Data statement — HearGuard

**Status:** Day 1 draft; final lock on Day 3 (20 Dec 2026). No dataset is redistributed by
this repository.

## 1. Primary: Imperial College Ear-EEG Dataset for Auditory Attention Decoding

| Field | Value |
|---|---|
| DOI | `10.5281/zenodo.10260082` (Zenodo record `10260082`) |
| Title | Imperial College Ear-EEG Dataset for Auditory Attention Decoding |
| Version | Record snapshot served 18 Dec 2026; last-modified header 2026-11-08 |
| License | **CC-BY-4.0** (attribution required) |
| Source paper | arXiv `2401.05187` — "Comparison of linear and nonlinear methods for decoding selective attention to speech from ear-EEG recordings" |
| Participants | 18 (per arXiv abstract) |
| Signal | Ear-EEG; 256 Hz |
| Stimuli | Two-talker listening with aligned speech audio; audio files included |
| Archive | `icl_earEEG_dataset.zip` |
| Size / checksum | 560,863,717 bytes; MD5 `84692382ccc59a513e78188acd4ad667` |
| Access | `https://zenodo.org/records/10260082` (Zenodo API; IPv4 needed on this machine) |
| Local path | `data/raw/imperial/icl_earEEG_dataset.zip` (git-ignored) |
| Use | Research; cite dataset and source paper; no endorsement by the authors |

Fields to confirm from the archive on Day 2: channel count, units, trial count, label
encoding, audio format and alignment. Nothing in this table about those fields is assumed.

## 2. Replication: Fuglsang et al. EEG & audio dataset for AAD

| Field | Value |
|---|---|
| DOI / record | `10.5281/zenodo.1199011` (record page `1199010`) |
| License | **CC-BY-NC-4.0** — non-commercial; do not redistribute |
| Participants | 18, normal hearing |
| Signal | 64-channel Biosemi scalp EEG, 512 Hz |
| Stimuli | Two competing speech streams (~50 s trials), simulated rooms |
| Files needed | `DATA_preproc.zip` (1,838.9 MB) + `AUDIO.zip` (385.1 MB) if needed; skip 16 GB raw EEG |
| Use | Research replication; cite dataset and associated publications |

## 3. Optional external check: AASD

`10.5281/zenodo.24460140`, CC-BY-4.0, 18 participants, 60 × 60 s trials with spontaneous
button-press attention switches; processed EEG 1,872.6 MB. Sampling rate/channel count
must be confirmed before use. Only if the Day-19 gate allows.

## 4. What we will not do

- No new human-subject data collection; no IRB submission expected (confirm institution).
- No redistribution of dataset files; only code, configs, manifests and derived
  (non-reconstructive) aggregate results.
- No commercial use of the CC-BY-NC-4.0 dataset.
- No attempt to re-identify participants or link datasets.

## 5. Download and verification

```bash
PYTHONPATH=src .venv/bin/python scripts/download_imperial.py
```

The script fetches Zenodo metadata via `curl -4`, checks record id, DOI, license, size
and MD5, downloads if needed, and verifies the local archive.
