# HearGuard benchmark card (v1.0, 21 Dec 2026)

**Status:** confirmatory benchmark card; primary numbers are from the pre-registered
(`prereg-v1`) confirmatory runs (D1/D4 completed 21 Dec 2026) and remain provisional
until the 9 Jan 2027 results freeze.
**Scope:** in-silico stress test of EEG-based auditory attention decoding (AAD) on public,
de-identified data. No live hardware, no human testing, no clinical claim.

## Datasets

| Dataset | Role | Subjects / trials | Signals | License | Source |
|---|---|---|---|---|---|
| Fuglsang et al. EEG & audio for AAD | **primary** | 18 / 60 trials each (~50 s) | 64-ch scalp EEG, 64 Hz preprocessed, 0.1 Hz HP + EOG-corrected; re-bandpassed 0.5–8 Hz locally | CC-BY-NC-4.0 | Zenodo `10.5281/zenodo.1199011` (concept `1199010`) |
| Imperial College ear-EEG AAD | ear-EEG boundary check only (never enters primary claims) | 19 subject folders (`sub-000`…`sub-018`), 303 non-empty trials (26,738 windows at 2 s) | 2 ear channels, 256 Hz | CC-BY-4.0 | Zenodo `10.5281/zenodo.10260082` |
| AASD spontaneous attention switching | optional stretch (not used) | — | — | CC-BY-4.0 | Zenodo `10.5281/zenodo.24460140` |

Fuglsang archive `DATA_preproc.zip` (1,838,947,136 bytes) MD5
`1c1ca1390ad99ff41c33f36ca67f8418`. Envelopes are the dataset's attended/unattended
speech envelopes; candidate order is randomized per window with a deterministic seed.
Details and checksums: `docs/data_statement.md`.

## Task, windows and splits

- **Decision task:** match–mismatch between reconstructed/decoded EEG and two candidate
  speech envelopes (binary AAD decision). Labels: `y` = attended candidate index.
- **Windows:** non-overlapping 1, 2, 5 s (primary **2 s**; 25 windows per 50 s trial;
  1500 windows per subject at 2 s across 5 folds).
- **Outer splits:** trial-level 5-fold within subject, fold seed 0, fixed before modelling.
  Each fold: 38 outer-training trials, 10 inner-validation trials, 12 outer-test trials
  (60 trials total per subject). Every trial is tested exactly once.
- **Inner validation:** used only for ridge-alpha selection, thresholds and early
  stopping; outer test trials are never used for fitting, selection or thresholding.

## Models

- **M1 (primary):** linear stimulus-reconstruction TRF; 17 lags spanning 0–250 ms at
  64 Hz; multi-channel lagged EEG features; ridge α ∈ {0.01, 0.1, 1, 10, 100} selected
  on inner validation; decision = higher Pearson correlation of the reconstruction with
  the two candidate envelopes. Differentiable in PyTorch for white-box attacks.
- **M2 (secondary):** compact match–mismatch EEGNet-style two-encoder CNN (~10k
  parameters) with envelope encoder, cosine match score and softmax over candidates;
  CPU-trained with early stopping; reduced comparator (S1/S2, 2 s, validation) per
  protocol. Not used for any primary claim.

## Threat model and attacks (all tested in-silico)

| ID | Attack | Frozen configuration | Status |
|---|---|---|---|
| A1 | Band-limited white-box PGD evasion | PSR grid −30, −20, −10 (primary), −6, 0 dB; band 1–8 Hz; 40 steps; step scale 2.5×budget/steps; random start; 1 restart; linear-phase FIR projection and per-trial exact PSR rescaling after every step | Full 18-subject confirmatory run done |
| Control | Matched random noise | Gaussian noise through the same FIR band-limiter and per-trial PSR; seed fixed per subject/fold | Done with A1 |
| A3 | Calibration label poisoning | 30 calibration trials sampled from the outer-training split; swap attended/unattended envelope on a nested random subset at p = 0, 1, 5, 10 (primary), 20%; effective swapped trials per fold 0, 0, 2, 3, 6 of 30 | Full 18-subject confirmatory run done |
| A2 | Universal/transfer perturbation | Protocol secondary | Not run |
| A4 | Audio-envelope mimicry | Protocol exploratory | Not run |

Attack seeds are fixed by subject index and fold (`subject_index*1000 + fold` for PGD,
`subject_index*100 + fold` for matched noise). The 2-subject pilot used S1/S2 inner
splits and is excluded from confirmatory estimates.

## Defenses

| ID | Defense | Frozen configuration | Status |
|---|---|---|---|
| D1 | Adversarial training (M1) | 38 clean + 38 PGD-perturbed outer-training trials (copies generated with the clean-model decoder on the same training split; −10 dB, 1–8 Hz, 40 steps), α selected on clean inner validation; adaptive white-box evaluation | Full 18-subject confirmatory run done (negative) |
| D2 | Runtime guard | 12 cheap per-window features; per-subject z-score; L2 logistic detector trained LOSO on 17 source subjects' clean + matched noise at **non-primary** budgets {−30, −20, −6, 0} dB (primary −10 dB held out); threshold at the 14% quantile on the target fold's clean inner-validation windows only; flagged → abstain (hold last gain) | Full 18-subject confirmatory run done |
| D3 | Poisoning-robust calibration | Protocol secondary | Not run (A3 negative) |
| D4 | Combined D1 + D2 | Primary protocol defense for H2; guard calibrated on D1's clean inner-validation windows | Full 18-subject run done; H2 rejected (clean drop 5.9 pp) |

The guard's model-disagreement feature is fixed to 0 in the M1-only deployment
(documented in protocol §7). The guard recipe was refined during S1 fold-0 development
(per-subject standardisation; noise-only anomaly training; no amplitude-scaling
anomalies) before the held-out defense run; this development exposure is disclosed.

## Metrics and primary outcomes

- **Clean accuracy:** conservative (abstain = not correct) and selective (accepted
  windows only) with coverage.
- **Attack success rate (ASR):** fraction of clean-correct windows selecting the wrong
  speaker; abstentions are neither correct nor wrong and are reported separately.
- **Excess wrong-speaker rate:** ASR(attack) − ASR(matched random noise) on the same
  clean-correct windows (primary H1 outcome).
- **Defense:** guarded wrong-speaker rate among clean-correct windows, relative ASR
  reduction, clean selective-accuracy drop (pp), clean abstention/coverage, attacked
  abstention, conservative clean accuracy.
- **Latency:** per 2 s window on the reference laptop CPU, single-threaded, median/p95.
- **Inference:** subject is the unit (n = 18); 10,000-resample subject bootstrap 95%
  CIs; paired sign-flip permutation tests with Holm correction where applicable.

## Confirmatory results snapshot (18 subjects, 5 folds, M1, 2 s)

- **Clean outer-test accuracy:** 63.68% (SD 3.69; 95% CI [62.10, 65.39]), coverage 100%.
- **Imperial ear-EEG clean boundary (frozen default M1 pipeline):** 52.39% (SD 2.12; 95%
  CI [51.45, 53.29], n=19; excluding `sub-000` 52.44%, excluding `sub-000`+`sub-002`
  52.55%). Near chance; boundary check only, no ear-EEG claims.
- **A1, primary −10 dB:** ASR 99.8% (SD 0.4), matched-random wrong rate 14.7%,
  **excess wrong-speaker rate 85.1 pp** (95% CI [80.6, 88.4]). Budget curve (excess):
  −30 dB 70.4 pp, −20 dB 89.7 pp, −10 dB 85.1 pp, −6 dB 79.7 pp, 0 dB 70.1 pp.
- **A3, primary 10% (3 of 30 trials swapped):** accuracy 63.36% → 62.65%, drop
  **0.71 pp** (95% CI [0.48, 0.93]); 0/18 subjects ≥5 pp. H1b **rejected**.
- **D2 guard:** ASR 99.80% → guarded **1.64%**; relative reduction **98.35%**
  (95% CI [96.66, 99.65]); clean selective drop **−0.03 pp** (CI [−0.23, 0.19], max
  subject +0.94 pp); held-out clean abstention **14.33%** ([13.23, 15.52]), 6/18
  subjects >15%; calibration abstention 13.6% in every fold; matched-random wrong rate
  14.75% → 0%.
- **Guard latency:** **4.74 ms** median added (p95 5.43 ms); M1 decision 0.77 ms.
- **D1 adversarial training (negative):** clean selective accuracy 57.64% vs 63.68%
  (drop **6.04 pp**, 95% CI [5.11, 6.99]); static-transfer ASR 4.45%, but adaptive
  white-box PGD ASR **99.22%** (relative reduction vs A1 0.59%, 95% CI [0.02, 1.37]);
  12/18 subjects drop >5 pp.
- **D4 combined D1+D2 (H2 pre-registered, rejected):** attacked ASR **2.88%** (95% CI
  [0.82, 5.39]; A1 99.80%), relative reduction **97.10%** ([94.57, 99.18]); clean
  selective accuracy 57.80%, drop **5.88 pp** ([4.70, 7.09]); clean abstention **14.21%**
  ([13.13, 15.37]; 6/18 subjects >15%); conservative clean accuracy 49.61%, coverage
  85.79%; attacked abstention 97.27%. **H2 rejected:** the ≤2 pp clean-drop gate fails
  and the mean drop exceeds the >5 pp rejection threshold (mean abstention ≤15% and
  latency ≤50 ms pass; 11/18 subjects drop >5 pp). S1-excluded: rel. reduction 97.51%,
  drop 6.10 pp, abstention 14.28%.

## Leakage and integrity controls

- All scalers, filters, α selection, guard standardisation and thresholds are fitted on
  outer-training or inner-validation data only; test windows only scored once after
  configurations are frozen.
- Candidate order randomized per window with deterministic seed; silent/tie windows
  abstain by rule (`TIE_TOL = 1e-6`).
- Pre-registration tag `prereg-v1` (`docs/protocol.md`), with disclosed development
  exposure of S1/S2 outer-test clean metrics during a TRF lag-bug debug and S1 fold-0
  test windows in D1/D2 development; S1/S2-excluded sensitivity analyses are reported.
- Unit tests: scoring/tie/silence rules, synthetic manipulation checks, TRF post-stimulus
  lag test, guard feature/calibration tests.

## Reproduce

See `README.md` (Reproducing the analysis) and `docs/day1_log.md` for exact commands and
outputs. Raw and processed datasets are not redistributed; download scripts and checksums
are in `scripts/` and `docs/data_statement.md`. Results paths:
`results/clean/fuglsang/m1_win2s/results.json`,
`results/attacks/fuglsang/m1_win2s/a1_results.json`, `.../a3_results.json`,
`results/defenses/fuglsang/m1_win2s/d2_guard_results.json`,
`results/defenses/fuglsang/m1_win2s/d1_d4_results.json`, and the Imperial boundary
`results/clean/imperial/m1_win2s/results.json`.
