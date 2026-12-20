# Defense implementation notes (D1, D2, D4)

Status: frozen before the full held-out defense evaluation on 20 Dec 2026. This file
records implementation details, the exact frozen recipe, and the small number of
post-freeze clarifications. It supplements `docs/protocol.md` (prereg-v1) and
`configs/defense/guard.yaml`; the protocol's hypotheses and gates are unchanged.

## D2 — runtime guard

**Features (12, cheap, per 2 s window; `hearguard.guard.extract_guard_features`).**
Log band power in 1–4, 4–8 and 8–13 Hz; spectral flatness; log RMS; kurtosis; log max
abs; log-determinant of the channel covariance; model disagreement; decision margin;
decision entropy; temporal coefficient of variation of chunk RMS. For the M1-only
deployment evaluated here, `model_disagreement` is 0 (documented in the protocol); the
remaining features are decoder-score features (margin/entropy) plus EEG statistics.

**Subject standardisation is mandatory.** Raw guard features have large subject-specific
offsets (electrode gain/impedance, alpha power, amplitude scale). A per-subject z-score
using that subject's clean windows is applied before pooling and before scoring:
- source subjects: their own clean fold-0 inner-validation windows (150/subject);
- target subject: the current outer fold's clean inner-validation windows only.

Without this step the detector is at or below chance for cross-subject PGD detection
(development AUC 0.43–0.79 across configurations); with it, development AUC for the
primary −10 dB PGD attack was 0.963 on S1 fold 0 (S1 test windows, disclosed
development exposure).

**Detector training (leave-one-subject-out).** Logistic regression
(`StandardScaler` + `LogisticRegression(C=1.0, class_weight="balanced",
max_iter=2000, random_state=0)`). Training rows: 17 other subjects' clean fold-0
inner-validation windows plus matched band-limited (1–8 Hz) Gaussian perturbations at
the **non-primary** A1 budgets {−30, −20, −6, 0} dB. The primary −10 dB attack strength
is held out from detector training, and amplitude-scaling/other artifacts are excluded
from training because development showed they destroy the linear detector's sensitivity
to band-limited perturbations (AUC 0.485 for an all-anomaly detector vs 0.947–0.969 for
noise-only).

**Threshold.** Calibrated on the target fold's clean inner-validation windows only, at
the 0.86 quantile (`method="higher"`, i.e. ~14% calibration abstention, a 1 pp
finite-sample margin under the pre-registered ≤15% cap). Flags strictly above threshold.
No target attack examples are used for fitting or calibration.

**Implementation.** `src/hearguard/guard_eval.py` (`fit_guard_from_cache`,
`calibrate_from_target`, `feature_matrix`, `guard_summary`); source feature cache
`data/processed/fuglsang/guard_source_features.npz` built by
`scripts/build_guard_source_features.py`; runner `scripts/run_d2_guard.py`.

## D1 — adversarial training

M1 TRF fitted on 38 clean outer-training trials plus 38 PGD-perturbed copies of the
same trials (50/50 by samples; the actual outer-training split is 38 trials — the
protocol prose said 36, count erratum), at −10 dB, 1–8 Hz, 40 steps, step scale 2.5, one
restart, perturbations generated from the clean-model decoder fitted on the same outer
training split. Ridge alpha selected on the clean inner-validation trials only.
Evaluation: adaptive white-box PGD against the final D1 decoder, plus the clean-model
attack as a transfer reference, and matched random noise. No outer test data are used
for training or alpha selection. `scripts/run_d1_d4.py`.

**Development finding (disclosed, S1 fold 0).** D1 reduced clean accuracy by ~5.7 pp
and adaptive PGD still flipped essentially all clean-correct windows (attacked accuracy
0%). Exploratory variants (adversarial weight 20–50%, fixed alpha 0.01–10) remained
between 48% and 55% clean accuracy with 0–0.7% adaptive attacked accuracy. The full
18-subject evaluation is still run as pre-registered; D2-only is reported as a
secondary analysis.

## D4 — combined (primary defense for H2)

D1 + D2. The guard is fitted from the source cache (clean M1 features + non-primary
noise) and calibrated on D1's clean inner-validation windows; it is then applied to
D1's clean and adaptively attacked test predictions. The pre-registered H2 gate is:
relative ASR reduction ≥50%, clean selective-accuracy drop ≤2 pp, clean abstention
≤15%, median added latency ≤50 ms. Because the source detector was built from clean-M1
features while D4's decoder is D1, decision-score features may shift; this is recorded
as a limitation, and the clean-val calibration (mean/std and threshold) is fitted on
D1's own clean windows to limit the shift.

## Post-freeze clarifications (no design change)

1. **Guard recipe refinement.** Per-subject standardisation and noise-only anomaly
   training were selected during development on S1 fold 0 (before the full held-out
   defense run) after the initial global-standardisation/all-anomaly recipe failed.
   Both recipes are documented; the confirmatory run uses the refined one and the
   development exposure is disclosed. This is the defense-config implementation detail
   anticipated by the protocol.
2. **A3 split counts and rounding.** Trial-level 5-fold on 60 trials yields 38 train /
   10 inner-validation / 12 test, not 36/6/12 as the protocol prose stated. A3 still
   draws 30 calibration trials from the outer-training split and uses the remaining
   8 + 10 = 18 trials for clean alpha selection. Counts are recorded in each A3 fold
   row and in the result config. The achievable poisoned-trial counts at p = 1, 5, 10,
   20% are 0, 2, 3, 6 of 30 (integer rounding); 1% therefore coincides with 0%.
3. **Latency measurement.** `scripts/bench_latency.py` measures the guard on an idle
   CPU, single-threaded, on S1 fold-0 clean inner-validation windows; median and p95 of
   feature extraction, standardisation, logistic scoring and thresholding are reported
   separately, with the M1 per-window decision for context.

## Commands

```bash
# D2 guard, all subjects/folds, primary budget
PYTHONPATH=src python scripts/run_d2_guard.py --subjects S1 ... S18 \
  --window 2 --threads 4 --resume

# D1 + D4, all subjects/folds
PYTHONPATH=src python scripts/run_d1_d4.py --subjects S1 ... S18 \
  --window 2 --threads 4 --resume

# latency (idle CPU)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src python scripts/bench_latency.py
```
