# HearGuard

**Adversarial robustness of auditory-attention neurosteering for hearing aids.**

HearGuard is an open benchmark, red-team toolkit and lightweight runtime guard for
EEG-based auditory attention decoding (AAD) in neurosteered hearing aids. It is being
built solo, CPU-first, on public de-identified datasets for the International BCI Award
2027 (BCI Technology Innovation Award; eligibility to be confirmed).

> **Status: Day 2 (19 December 2026) — preregistration frozen.** The analysis protocol
> is frozen as `prereg-v1` (`docs/protocol.md`) before attack/defense held-out
> evaluation. Clean M1 validation-only baselines on Fuglsang are available (see
> `docs/day1_log.md`); confirmatory outer-test and attack/defense results are pending
> and will be added as they are produced. Results freeze: 9 January 2027.

## Why

AAD is the enabling BCI for hearing aids that amplify the voice a listener intends to
follow. Recent work has made AAD real-time and wearable, but the integrity of the
closed loop under adversarial interference is untested. A wrong AAD decision does not
just mislabel a trial: it suppresses the voice the user is trying to hear.

HearGuard asks two questions:

1. How vulnerable are lightweight AAD decoders to realistic test-time EEG perturbation
   and calibration-data poisoning on open ear-EEG and scalp-EEG data?
2. Can adversarial training plus a CPU-fast runtime guard reduce attack success while
   preserving clean accuracy and real-time latency?

## Planned deliverables (by 15 January 2027)

- Open-source code, configs, tests and a benchmark card with fixed trial-level splits.
- Pre-registered threat models, attack budgets, defenses and statistics.
- Reproducible key figures and tables; archived Zenodo release.
- Replayed hearing-aid demo (simulated gain, rendered audio) and 2-minute video.
- 2-page award PDF.

## Repository layout

```
src/hearguard/        Python package (data, models, attacks, defenses, eval, demo)
configs/              YAML configs: data, model, attack, defense (draft until prereg)
scripts/              Download, inspection, training, evaluation, reproduction
docs/                 Protocol, threat model, data statement, leakage checklist, dual use
tests/                Fast unit/smoke tests
results/              Generated figures/tables (git-ignored except .gitkeep)
data/                 Raw/processed data (git-ignored; not redistributed)
```

## Data

Public datasets are downloaded from Zenodo; nothing licensed is committed here.

| Dataset | Zenodo | License | Local role |
|---|---|---|---|
| Fuglsang et al. EEG & audio dataset for AAD | `10.5281/zenodo.1199011` (concept `1199010`) | CC-BY-NC-4.0 | Primary candidate (64-ch scalp EEG, 64 Hz preprocessed) |
| Imperial College Ear-EEG Dataset for AAD | `10.5281/zenodo.10260082` | CC-BY-4.0 | Ear-EEG boundary/secondary (source paper: ~55% at 5 s) |
| AASD spontaneous attention switching | `10.5281/zenodo.24460140` | CC-BY-4.0 | Optional stretch external check |

See `docs/data_statement.md` for provenance, checksums and use restrictions.

## Quickstart (CPU)

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
# CPU PyTorch (2.16.0+cpu installed from the CPU wheel index / local wheel):
# uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu

PYTHONPATH=src .venv/bin/python scripts/download_imperial.py
PYTHONPATH=src .venv/bin/python scripts/download_fuglsang.py
PYTHONPATH=src .venv/bin/python -m pytest -q
```

Network note: on this machine IPv6 to some hosts is unreliable; the download script
forces IPv4 via `curl -4`.

## Integrity and dual use

- Research stress test on public, de-identified data only; no live humans, headsets,
  hearing aids or physical attack hardware.
- Attacks and defenses are released together; no exploit tooling or device targeting.
- See `docs/dual_use.md`, `docs/threat_model.md` and `LICENSE` (MIT for code; datasets
  remain under their original licenses).

## References

The project's verified reference list and prior-art audit live in the project workspace
(`review/aad-audit/prior_art.md`) and will be added here as `docs/related_work.md`
before the results freeze.
