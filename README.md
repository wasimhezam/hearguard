# HearGuard

**An adversarial robustness audit and runtime guard for auditory-attention neurosteering.**

HearGuard is an open benchmark, red-team toolkit and runtime integrity check for
EEG-based auditory attention decoding (AAD) in neurosteered hearing aids. It was
developed on CPU from public, de-identified data for the International BCI Award 2027
(BCI Technology Innovation Award).

**Status.** Confirmatory results are complete. Release freeze: 23 December 2026;
public repository and Zenodo archive released on 23 December 2026; award submission:
23 December 2026.

**Repository:** <https://github.com/wasimhezam/hearguard> · **Zenodo archive:**
<https://doi.org/10.5281/zenodo.25556960>

## What the study found

- Clean linear TRF decoding on Fuglsang 64-channel EEG reached **63.7%** (95% CI
  62.1–65.4) across 18 listeners, 90 outer folds and 2 s windows.
- A band-limited white-box PGD attack at −10 dB PSR flipped **99.8%** of clean-correct
  decisions, against **14.7%** for matched random noise (excess 85.1 pp; H1 passed,
  Holm p = 0.0003).
- Poisoning 10% of a 30-trial calibration set moved accuracy by **0.71 pp**; at 20% the
  drop was 1.60 pp. H1b was rejected.
- Adversarial training (D1) cost 6.04 pp clean accuracy and still allowed **99.22%**
  adaptive attack success. D1 is reported as a negative result.
- A 12-feature runtime guard (D2) cut attack success to **1.64%** (98.35% relative
  reduction), changed selective clean accuracy by **−0.03 pp**, abstained on 14.33% of
  clean windows, and added **4.74 ms** median latency.
- The pre-registered combined defense (D4) reduced attack success by **97.10%** but cost
  5.88 pp clean selective accuracy, so **H2 was rejected** as pre-registered.

D2 meets the H2 metric gates on subject means; D4 does not. Both outcomes are reported.

## What is in the release

- Frozen confirmatory result JSONs for clean decoding, A1, A3, D1, D2 and D4.
- The pre-registered protocol, threat model, benchmark card, data statement and
  leakage checklist.
- Attack, defense, replay and latency code with CPU-only configurations.
- A held-out replay demo using the dataset's real stimulus WAVs and a simulated
  two-source gain.
- The two-page award PDF, its figure builder, and the video transcript.

## Repository layout

```
src/hearguard/        Python package: data, models, attacks, defenses, evaluation, demo
configs/              YAML configurations for data, model, attack and defense
scripts/              Download, training, evaluation, statistics, figures, PDF and video
docs/                 Protocol, threat model, data statement, benchmark card, runbook
tests/                Unit and smoke tests
results/              Frozen result JSONs, tables and figures
submission/           Award PDF, transcript and release metadata
data/                 Raw and processed data (git-ignored; not redistributed)
```

## Data

All datasets are public and downloaded from Zenodo. Nothing licensed is committed to
this repository.

| Dataset | Zenodo | License | Role |
|---|---|---|---|
| Fuglsang et al. EEG and audio dataset for AAD | `10.5281/zenodo.1199011` | CC-BY-NC-4.0 | Primary: 64-channel scalp EEG |
| Imperial College Ear-EEG Dataset for AAD | `10.5281/zenodo.10260082` | CC-BY-4.0 | Ear-EEG boundary check only |
| AASD spontaneous attention switching | `10.5281/zenodo.24460140` | CC-BY-4.0 | Optional external check, not used in primary claims |

`docs/data_statement.md` records provenance, checksums and use restrictions.

## Reproducing the analysis

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

PYTHONPATH=src .venv/bin/python scripts/download_fuglsang.py
PYTHONPATH=src .venv/bin/python scripts/download_imperial.py
PYTHONPATH=src .venv/bin/python -m pytest -q
```

The confirmatory pipeline runs on CPU:

```bash
PYTHONPATH=src .venv/bin/python scripts/run_clean.py --data fuglsang --model m1 --window 2
PYTHONPATH=src .venv/bin/python scripts/run_a1_attacks.py --data fuglsang --window 2
PYTHONPATH=src .venv/bin/python scripts/run_poisoning.py --data fuglsang --window 2
PYTHONPATH=src .venv/bin/python scripts/run_d2_guard.py --data fuglsang --window 2
PYTHONPATH=src .venv/bin/python scripts/run_d1_d4.py --data fuglsang --window 2
PYTHONPATH=src .venv/bin/python scripts/primary_stats.py
```

`docs/day1_log.md` records the exact command history, including the two-worker split
used for the defense runs and the merge steps. The pre-registered protocol is
`docs/protocol.md` (tag `prereg-v1`); the frozen results are tagged `results-v1`.

Figures and the award PDF:

```bash
PYTHONPATH=src .venv/bin/python scripts/make_schematic.py
PYTHONPATH=src .venv/bin/python scripts/make_award_figure.py
PYTHONPATH=src .venv/bin/python scripts/build_award_pdf.py
```

## Scope and dual use

This is a research stress test on public, de-identified data. No live person, headset,
hearing aid or physical attack hardware was used, and no clinical claim is made. Attacks
and defenses are released together. See `docs/dual_use.md`, `docs/threat_model.md`,
`LICENSE` (MIT for code), and `NOTICE` (dataset licenses).

## Author contributions

**Wasim Hezam** (sole author): Conceptualization, Data curation, Formal analysis,
Investigation, Methodology, Project administration, Software, Validation,
Visualization, Writing – original draft, Writing – review & editing.

## How to cite

Cite the v1.0.0 software release:

```bibtex
@software{hezam_hearguard_2026,
  author    = {Hezam, Wasim},
  title     = {HearGuard: Adversarial Robustness Audit and Runtime Guard for Auditory-Attention Neurosteering},
  month     = dec,
  year      = 2026,
  publisher = {Zenodo},
  version   = {1.0.0},
  doi       = {10.5281/zenodo.25556960},
  url       = {https://doi.org/10.5281/zenodo.25556960}
}
```

The DOI above resolves to version 1.0.0. The concept DOI,
[10.5281/zenodo.25556959](https://doi.org/10.5281/zenodo.25556959), resolves to the
latest release. Citation metadata is also in `CITATION.cff`.

## Contact

Wasim Hezam · Taiz University, Yemen · wasimhezam@gmail.com
