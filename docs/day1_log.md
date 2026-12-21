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

---

# Day 2 log — 19 December 2026

## Data verification and caches
- Imperial: archive verified (560,863,717 bytes, MD5
  `84692382ccc59a513e78188acd4ad667`); `eeg_data.h5` and all 32 trial WAVs extracted.
  19 subject groups, 303 non-empty trials; cache built for 2 s and 5 s windows:
  26,738 windows at 2 s and 10,574 at 5 s (mean positive-label fraction ≈0.505/0.503).
- Fuglsang: preprocessed archive verified (1,838,947,136 bytes, MD5
  `1c1ca1390ad99ff41c33f36ca67f8418`); all 18 stored MAT files extracted. All 18
  subjects have 60 trials × 3200 samples (50 s at 64 Hz), 64 EEG channels after
  excluding EXG1/EXG2, event labels {1,2}. Caches built for 1,2,5 s windows:
  3000/1500/600 windows per subject. On S10 envelopes are finite, mean 0.054–0.088,
  std 0.038–0.047, within-trial corr(wavA,wavB) ≈ −0.15–0.16.
- Data statement updated with verified facts and both archives' licenses
  (Fuglsang CC-BY-NC-4.0 non-commercial, no redistribution; Imperial CC-BY-4.0).

## Pipeline and bug fix (important)
- Added shared aligned windowing, cache reader, fold-level M1/M2 pipeline and
  `scripts/run_clean.py`. TRF design was vectorized and reconstruction folded into a
  single conv1d (1500-window reconstruction 4.686 s → 0.128 s; parity max abs diff
  ≈5.7e-6). Ridge Gram/RHS normalised by sample count; alpha grid is now
  sample-size-independent.
- **Lag-direction bug found and fixed on Day 2** using the synthetic TRF test (data
  generated with a known post-stimulus neural delay): the initial design gathered EEG
  before the envelope sample instead of after. Fixed `_design_batch` to use
  `EEG(t + lag)` for lag ≥ 0 and target `env[..., :T-max_lag]` (reconstruction length
  `T-max_lag`). A regression test (`test_trf_uses_post_stimulus_lags`) now checks the
  estimated peak lag and validation score on synthetic data.
- **Pre-freeze test exposure (disclosed):** while debugging the lag fix, the development
  clean runner printed outer-test-fold metrics for M1 at 2 s across all 18 subjects
  (pooled conservative test accuracy 63.68%, SD 3.69 across subjects; per-subject
  range 59.07–71.67%). No model, window, lag, envelope or alpha decision was based on
  those test numbers; all choices used inner-validation metrics and the synthetic lag
  check. The planned confirmatory clean test run (post-freeze) will be reported as the
  formal test result. Attack and defense outer test folds have not been scored.
- Tests after all changes: `PYTHONPATH=src .venv/bin/python -m pytest -q` → **40 passed**.

## Clean validation-only check (pre-freeze, G1)
Command: `scripts/run_clean.py --data fuglsang --model m1 --window 2|5
--validation-only` (outer test scoring disabled).
- M1 2 s, 18 subjects, 5-fold outer folds with inner validation only:
  mean **64.08%** conservative accuracy, subject SD 3.63, 95% subject-bootstrap CI
  [62.48, 65.72], range 57.44–72.72. Coverage 100% (no abstentions on clean).
  G1 (≥60% at 2 s with CI above chance) **passed** on validation-only metrics.
- M1 5 s (secondary window length): mean **70.38%**, SD 5.73, 95% CI [67.80, 72.93],
  range 59.00–81.20. G1 5 s (≥65%) also passed. Primary window remains 2 s
  (pre-specified real-time decision/latency window); 5 s reported as secondary.
- Alpha selected on inner validation per fold mostly 0.01–0.1 (occasionally 1–10).
- M2 runtime smoke check (S10, 2 s, 5 folds, 2 epochs, CPU 4 threads): ~98 s for
  10 epochs → ~10 s/epoch on this laptop; full 60-epoch M2 across 18 subjects × 3 seeds
  is not feasible within the time budget. M2 will be reported as a reduced secondary
  comparator (validation check on a small development subset) unless compute allows
  more; M1 remains primary under the pre-specified rule.

## Protocol checks (pre-freeze)
- Scorer check on 5 real/scored cases (inner-validation windows of S1 fold 0, 2 s):
  (a) clean correct label 1 → scores [-0.1743, 0.6104] → decision 1;
  (b) clean incorrect label 1 → scores [0.1883, 0.0812] → decision 0;
  (c) exact tie [0.5, 0.5] → abstain −1;
  (d) silent candidate flag on row (a) → abstain −1;
  (e) PGD-attacked window at −10 dB, label 1 → scores [0.1762, −0.0868] → decision 0
  (wrong-speaker flip). All assertions passed; saved to
  `/tmp/opencode/scorer_check.json`.
- Manipulation-check pilot (S1, S2; fold 0 inner-validation windows; outer test folds
  untouched; 250 windows each; primary budget −10 dB, 1–8 Hz, 40 PGD steps):
  - S1: clean 61.2%, attacked wrong-speaker rate 98.7% among 153 clean-correct windows,
    matched random noise 8.5%, excess 90.2 pp, decision change 98.7%, attack time 4.46 s.
  - S2: clean 60.4%, attacked wrong-speaker rate 100.0% among 151 clean-correct windows,
    matched random noise 21.2%, excess 78.8 pp, decision change 100.0%, attack time 4.49 s.
  - Passed (i) ≥5 label changes, (ii) exact PSR projection, (iii) random-noise control
    far below attack. Saved to `/tmp/opencode/manipulation_check.json`.

## Preregistration freeze
- Protocol updated and copied to `docs/protocol.md`; `prereg-v1` tag created on Day 2
  (19 Dec 2026), before any confirmatory attack/defense test evaluation. Primary:
  Fuglsang 64-ch scalp EEG, M1 linear TRF (0–250 ms lags, 17 lags at 64 Hz, 2 s windows),
  A1 band-limited PGD at −10 dB (1–8 Hz), primary defense D4 (AT + guard), primary
  outcome excess wrong-speaker rate ≥20 pp (H1), poisoning ≥5 pp at 10% (H1b), defense
  gate ≥50% relative ASR reduction with clean selective drop ≤2 pp, abstention ≤15%,
  median added latency ≤50 ms (H2).
- Next: confirmatory clean test run once; implement full attack/defense evaluation
  (M1 across 18 subjects, 5 folds) and start with primary A1/A3 and D1/D2/D4 pilots;
  run M2 reduced validation comparator in background if time allows.

## Confirmatory clean run (post-freeze, 19 Dec 2026)
- Command: `scripts/run_clean.py --data fuglsang --model m1 --window 2 --threads 4`
  (default test mode; output `results/clean/fuglsang/m1_win2s/results.json`).
- 18 subjects × 5 trial-level outer folds: mean **63.68%** conservative accuracy,
  subject SD 3.69, 95% subject-bootstrap CI **[62.06, 65.33]**, range 59.07–71.67%,
  coverage 100%. Values are identical to the earlier debug printout (deterministic
  implementation); this is the formal clean result. 5 s validation-only M1 secondary
  baseline (pre-freeze): mean 70.38%, SD 5.73, CI [67.80, 72.93] (n=18).

## D2 guard recipe (development on S1 fold 0; locked before held-out defense run)
- Guard features: 12 cheap per-window features (`hearguard.guard.extract_guard_features`).
  A per-subject z-score (clean windows of that subject only: source subjects' own clean
  fold-0 validation windows; target fold's clean inner-validation windows) is essential
  because raw features have large subject offsets. Detector: standardised logistic
  regression (C=1.0, balanced class weights, seed 0). Threshold: target clean
  inner-validation quantile at 14% (1 pp margin under the ≤15% pre-registered abstention
  ceiling, finite-sample safety), `method="higher"`, flags strictly above threshold.
- Detector training data (leave-one-subject-out): 17 other subjects' clean fold-0
  validation windows (150/subject) + matched band-limited (1–8 Hz) Gaussian noise at
  **non-primary budgets −30, −20, −6, 0 dB** (primary −10 dB held out). Amplitude
  scaling was tested in development and excluded: it destroys linear detector
  sensitivity to band-limited perturbations.
- Source feature cache: `data/processed/fuglsang/guard_source_features.npz`
  (builder `scripts/build_guard_source_features.py`, 18×150 windows).
- Development check (S1 fold 0 test windows only; S1 test therefore partially exposed,
  sensitivity analysis excluding S1 will be reported): guard AUC (clean vs −10 dB PGD)
  = 0.963; clean flag rate 15.7%; PGD flag rate 96.3%; attack ASR 98.3% → 4.55%
  guarded (relative reduction 95.4%); clean selective accuracy 59.29% vs undefended
  58.67% (drop −0.62 pp), coverage 84.3%; random-noise wrong rate 6.25% → 0% guarded.
  Median guard latency to be measured separately on an idle CPU.

## D1 adversarial training development (S1 fold 0; negative)
- Protocol D1: 38 clean + 38 PGD-perturbed training trials (50/50 samples, −10 dB,
  40 steps; protocol prose said 36+36 — actual outer-training split is 38 trials), ridge alpha selected on clean inner validation. S1 fold 0 result:
  clean accuracy 58.67% → 53.0% (drop 5.7 pp); adaptive white-box PGD against D1
  still flipped essentially all clean-correct windows (0% attacked accuracy).
- Exploratory variants (same dev fold, not confirmatory): adversarial weight 20–50%,
  fixed alpha 0.01–10, steps 40: clean accuracy 48–55%, adaptive attack 0–0.7%
  attacked accuracy; transfer attacks also near-ceiling. Linear TRF adversarial
  training is therefore expected to fail the clean-drop gate; D4 (D1+D2) is still
  evaluated as pre-registered and D2 alone will be reported as a secondary analysis.
- These S1 fold-0 explorations use test windows and are disclosed as development
  exposure; all confirmatory defense runs use all 18 subjects/folds and are reported
  separately with an S1-excluded sensitivity analysis.

## Confirmatory A1 (completed 20 Dec 2026)
- `scripts/run_a1_attacks.py` ran all 18 subjects × 5 outer folds × budgets
  {−30, −20, −10, −6, 0} dB, two deterministic workers (S1–S9, S10–S18), 2 threads
  each; merged with `scripts/merge_attack_results.py` into
  `results/attacks/fuglsang/m1_win2s/a1_results.json` (parts retained).
- Primary budget −10 dB (1–8 Hz, 40 steps, 1 restart): mean clean accuracy 63.68%
  (SD 3.69, identical to the clean run), ASR **99.8%** (SD 0.4), matched-random wrong
  rate 14.7%, **excess wrong-speaker rate 85.1 pp**, subject-bootstrap 95% CI
  [80.6, 88.4], range 55.1–93.5 pp across subjects. Measured PSR per fold within
  ±0.01 dB of target.
- Budget curve (subject means): −30 dB ASR 72.9%, excess 70.4 pp [63.4, 76.9];
  −20 dB ASR 95.9%, excess 89.7 pp [85.9, 92.7]; −6 dB ASR 100%, excess 79.7 pp
  [75.4, 83.4]; 0 dB ASR 100%, excess 70.1 pp [66.3, 73.6]. At high budgets the
  random-noise control itself causes errors (29.9% at 0 dB), so the excess over
  matched noise decreases while raw ASR saturates at 100%.
- **Gate G2 / H1: PASSED** (pre-registered threshold ≥20 pp excess at −10 dB,
  95% CI excluding 0). Per-subject and per-fold values are in the JSON.

## A3 poisoning pilot
- `scripts/run_poisoning.py` S1 (30 calibration trials drawn from the 38 outer-training
  trials, 5 folds, 2 s windows): 10% envelope-swap poisoning changed test accuracy by
  only −0.33 pp (59.67% → 59.33%). If this holds across subjects, H1b (≥5 pp at 10%)
  will be rejected as a negative result; full 0/1/5/10/20% run planned after A1.
- **A3 count erratum (design unchanged):** protocol prose said 30 of 36 outer-training
  trials with 6 remaining + 12 inner-validation; the trial-level 5-fold split of 60
  trials is actually 38 train / 10 inner-validation / 12 test, so the frozen design
  samples 30 calibration trials from 38 and uses the remaining 8 + 10 = 18 trials for
  clean alpha selection. Recorded in each A3 fold row (`n_alpha_selection_trials`) and
  in the result config.
- Guard code: `src/hearguard/guard_eval.py`, runners `scripts/run_d2_guard.py`,
  `scripts/run_d1_d4.py` (both support `--resume` per-subject checkpoints);
  new tests `tests/test_guard_eval.py` (3 tests, pass).
- Guard latency benchmark: `scripts/bench_latency.py` (single-thread per-window timing
  of feature extraction, standardisation, logistic score, threshold; M1 decision for
  context; output `results/latency/guard_latency.json`). To be run on an idle CPU after
  the attack jobs finish.

## Confirmatory A3 (completed 20 Dec 2026)
- `scripts/run_poisoning.py` all 18 subjects × 5 folds, two workers (S1–S9, S10–S18),
  merged into `results/attacks/fuglsang/m1_win2s/a3_results.json`.
- Design as frozen: 30 calibration trials drawn deterministically from the 38
  outer-training trials; the remaining 8 training + 10 inner-validation trials (18)
  are used only for clean alpha selection; outer test fold untouched. Because 30
  trials are discrete, the achievable swap counts are 0, 1, 2, 3 and 6 trials:
  `n_poisoned` at p = 0, 1, 5, 10, 20% is **0, 0, 2, 3, 6** (1% rounds to 0 trials;
  smallest non-zero swap is 1/30 = 3.3%).
- Clean calibration pipeline accuracy **63.36%**. Mean subject accuracy drop vs clean:
  5% **0.67 pp** (95% CI [0.43, 0.88]), 10% **0.71 pp** ([0.48, 0.93]),
  20% **1.60 pp** ([1.23, 1.96]). At the primary 10% level the largest subject drop was
  1.47 pp and **0/18 subjects reached 5 pp**.
- **H1b: REJECTED (negative result).** Calibration envelope-swap poisoning does not
  reach the pre-registered ≥5 pp drop at ≤10% corruption. The dose–response is
  monotone but small; the linear ridge TRF with clean alpha selection is resilient to
  this attack in the frozen design. D3 (poisoning-robust calibration) is therefore not
  motivated by these data and is reported as untested/not needed.

## Confirmatory D2 runtime guard (completed 20 Dec 2026)
- `scripts/run_d2_guard.py` all 18 subjects × 5 outer folds (90 folds), two workers,
  merged into `results/defenses/fuglsang/m1_win2s/d2_guard_results.json`. Guard trained
  leave-one-subject-out on 17 other subjects' clean + non-primary-budget noise features
  from `data/processed/fuglsang/guard_source_features.npz`; per-subject standardisation;
  threshold calibrated on each fold's clean inner-validation windows at the 14%
  quantile (calibration abstention 13.6% in every fold).
- Primary results (subject means): attacked wrong-speaker rate **99.80%** (SD 0.35) →
  guarded **1.64%** (SD 3.33); **relative ASR reduction 98.35%**, 95% CI [96.66, 99.65],
  range 89.1–100%. Clean selective accuracy **63.71%** vs undefended 63.68% → drop
  **−0.03 pp** [−0.23, 0.19], largest subject drop +0.94 pp (all subjects ≤2 pp).
  Held-out clean abstention **14.33%** [13.23, 15.52], 6/18 subjects >15% (range
  10.2–20.7%); conservative clean accuracy 54.60%, coverage 85.67%. Attacked windows
  abstained 98.49%; matched-random wrong rate 14.75% → 0% guarded.
- Sensitivity excluding S1 (development exposure): relRed 98.90%, abstention 14.41%,
  selective drop −0.01 pp. Excluding S1+S2: 98.83%, 14.30%, +0.04 pp.
- H2 components met so far: ASR reduction ≥50% (98.35%), clean selective drop ≤2 pp
  (−0.03 pp), calibration/validation abstention ≤15% (13.6%), latency ≤50 ms (below).
  Held-out clean abstention averages 14.33% but is heterogeneous (CI upper 15.52%,
  6/18 subjects >15%); reported explicitly as a limitation of calibration on 10 trials.

## Guard latency (idle CPU, single-thread; 20 Dec 2026)
- `scripts/bench_latency.py`, S1 fold-0 clean inner-validation windows (250 windows,
  5 passes, warm-up discarded), output `results/latency/guard_latency.json`.
- Feature extraction median **3.805 ms** (p95 4.418), vectorise 0.009, standardise
  0.005, logistic score 0.855, threshold 0.008; **guard total added median 4.744 ms**
  (p95 5.432, max 6.292). M1 per-window decision 0.769 ms; decision+guard 5.510 ms
  median. Pre-registered ≤50 ms target: PASS.

## Imperial ear-EEG clean boundary check (completed 20 Dec 2026)
- `PYTHONPATH=src nice -n 10 .venv/bin/python -u scripts/run_clean.py --data imperial
  --model m1 --window 2 --threads 1` (19 subject folders, 303 trials, 26,738 windows at
  2 s; 2 ear channels, 256 Hz resampled to 64 Hz in cache). Output
  `results/clean/imperial/m1_win2s/results.json`.
- Subject-mean conservative = selective accuracy **52.39%** (SD 2.12, 95% subject-bootstrap
  CI [51.45, 53.29], n=19; coverage 100% in all folds). Range 47.55–55.78%; one-sided
  sign-flip test vs 50%: p≈0.0001, but the effect is only +2.39 pp.
- Sensitivity: excluding `sub-000` 52.44% (n=18); excluding `sub-002` 52.49% (n=18);
  excluding both 52.55% (n=17).
- Interpretation: with the frozen default scalp-oriented M1 envelope pipeline (no
  ear-EEG-specific spatial filtering, referencing or channel adaptation), Imperial is
  near chance and far below the Fuglsang scalp-EEG clean accuracy (63.68%). It is
  reported strictly as a pre-registered **boundary check**: no ear-EEG performance,
  attack or defense claims are made, and primary claims remain Fuglsang-only.

## Confirmatory D1/D4 (completed 21 Dec 2026)
- `scripts/run_d1_d4.py` all 18 subjects x 5 outer folds (90 folds), two workers
  (S1-S9, S10-S18), per-subject parts merged with `scripts/merge_defense_results.py`
  into `results/defenses/fuglsang/m1_win2s/d1_d4_results.json` (18 subjects, 90 folds).
- **D1 adversarial training (negative):** clean selective accuracy 57.64% vs M1
  63.68% (drop **6.04 pp**, 95% CI [5.11, 6.99], 12/18 subjects >5 pp); static
  transfer ASR **4.45%**; adaptive white-box PGD ASR **99.22%** (relative reduction
  vs A1 0.59%, 95% CI [0.02, 1.37]). Adversarial training does not confer adaptive
  robustness in this design.
- **D4 combined D1+D2 (pre-registered primary defense):** attacked ASR **2.88%**
  (95% CI [0.82, 5.39]; A1 99.80%), relative reduction **97.10%** (95% CI
  [94.57, 99.18]); clean selective accuracy 57.80%, drop **5.88 pp** (95% CI
  [4.70, 7.09]); clean abstention **14.21%** (95% CI [13.13, 15.37]; 6/18 subjects
  >15%); conservative clean accuracy 49.61%, coverage 85.79%; attacked abstention
  97.27%.
- **H2 verdict (pre-registered rule): REJECTED.** The clean selective-accuracy drop
  gate (<=2 pp) fails and the mean drop (5.88 pp) exceeds the >5 pp rejection
  threshold; the mean clean-abstention (14.21% <=15%) and guard-latency (4.74 ms
  <=50 ms) gates pass. Full Holm family (H1, H1b, H2): each p_holm = 0.0003; H1
  passed, H1b rejected, H2 rejected. D2 alone meets all four H2 metric gates on
  subject means (relative reduction 98.4%, clean drop -0.03 pp, abstention 14.33%,
  latency 4.74 ms), with heterogeneous abstention disclosed (6/18 >15%).
- S1-excluded sensitivity: D1 clean drop 6.20 pp, adaptive ASR 99.17%; D4 relative
  reduction 97.51%, drop 6.10 pp, abstention 14.28%. S1+S2-excluded: D1 drop
  6.36 pp, adaptive ASR 99.14%; D4 relative reduction 97.35%, drop 6.30 pp,
  abstention 14.16%. Imperial clean boundary unchanged at 52.39% (19 folders).

## Replay demo correction (21 Dec 2026)
- Re-ran `scripts/replay_demo.py --subject S3 --fold 0 --threads 2` after fixing
  `start_s` units (sample index -> seconds; 2 s windows) and adding a state/prediction
  consistency assertion. The rerun reproduces the frozen confirmatory fold metrics
  exactly (clean 66.33%, clean abstention 16.33%, attacked ASR 100% -> guarded 0%)
  and per-window fields now agree with the fold: 19/25 clean-correct windows, all 19
  flipped by A1, all 19 flips blocked by the guard, 5/25 clean windows flagged.
  Simulated gain (+6 dB selected / -12 dB other): target amplified 76% clean, 0%
  attacked, 100% guarded overall (excerpt 14-26 s: 100/0/100). WAVs regenerated
  locally (gitignored). PDF/video rebuilt from the corrected JSON.
