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
