# Leakage and evaluation-hygiene checklist

Tick each item for every reported result; attach the run config hash.

## Splits
- [ ] Splits are at the **trial** (or recording) level, defined before any modelling.
- [ ] No trial contributes windows to both train and test.
- [ ] Windows are non-overlapping within an evaluation set (hop = window length), or the
      overlap policy is stated and both variants reported.
- [ ] Subject-wise splits (LOSO) keep all trials of a subject disjoint from training.
- [ ] Test folds are frozen and not used for model selection, calibration or thresholding.
- [ ] Transition windows around AASD switches (±1 s) are excluded from the primary
      analysis if AASD is used.

## Preprocessing
- [ ] Bandpass/notch/filter coefficients and envelope extraction are fixed before
      training and applied identically to train/test.
- [ ] Scalers, PCA/ICA, channel selection and any unsupervised step are fit on training
      data only.
- [ ] No preprocessing statistics (mean/std, covariance, thresholds) computed on test.

## Models and attacks
- [ ] Hyperparameters chosen on inner validation or development subjects only.
- [ ] Attack hyperparameters selected on development subjects/folds; frozen before test.
- [ ] Random-noise and sham controls computed on the same windows and budget.
- [ ] Attack success computed only on clean-correct windows, and defined explicitly.
- [ ] No attack uses test labels beyond the standard white-box objective; targeted
      results reported separately from untargeted.
- [ ] Guard detector trained on source subjects (or synthetic artifacts) and calibrated
      on target-subject clean data only; leave-one-attack-family-out reported.
- [ ] Threshold chosen to satisfy the pre-registered clean abstention constraint, not to
      optimise test attack results.
- [ ] Poisoning percentage applied within the calibration set only; test set untouched.

## Statistics
- [ ] Unit of analysis and paired structure stated; subject-level bootstrap/permutation.
- [ ] Primary outcomes pre-registered; everything else labelled exploratory.
- [ ] Missing/excluded windows counted and reasons reported; no silent imputation.
- [ ] Seeds and config hashes recorded; means ± SD over seeds reported.
- [ ] Negative or partial results reported; no post-hoc changes without reporting both.

## Reproducibility
- [ ] One-command reproduction from clean clone tested.
- [ ] Environment lockfile, configs, figures/tables scripts committed.
- [ ] Results freeze tag (`results-v1`) and Zenodo DOI recorded.
