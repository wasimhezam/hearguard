# HearGuard pre-analysis protocol (v1, 19 Dec 2026)
**Status:** FROZEN as `prereg-v1` on 19 Dec 2026 (Day 2), before any attack or defense
held-out test evaluation. This file is copied to the public repository as
`docs/protocol.md`. Stage configs (model/attack/defense) are hashed and locked before
their corresponding held-out evaluations (planned Days 8, 13 and 18); any change after
seeing held-out results is reported as a protocol deviation with both original and
revised analyses. **Known pre-freeze exposure:** during debugging of a lag-direction bug
in the TRF design matrix on Day 2, the development runner printed outer-test-fold clean
accuracies for M1 at 2 s; no model/window/hyperparameter choice was based on those test
values (all decisions used inner-validation metrics and the synthetic lag check). This is
disclosed in full in `docs/day1_log.md`; the confirmatory clean test evaluation is run
once after freeze and reported unchanged. Attack and defense test folds were not touched.
**Project:** HearGuard — adversarial robustness of auditory-attention decoding (AAD) for
neurosteered hearing aids.

---

## 1. Research questions

**RQ1 (vulnerability).** Under realistic test-time constraints, can small perturbations
of ear-EEG/scalp-EEG, or poisoning of a user's calibration data, cause a lightweight AAD
decoder to output the wrong attended speaker?

**RQ2 (defense).** Can a lightweight runtime guard combined with adversarial training
reduce attack success while preserving clean accuracy and real-time CPU latency?

**Scope:** in-silico attacks on public, de-identified data. No live humans, no real
hearing aid, no physical electrode stimulation. The physical feasibility of each channel
is discussed, not demonstrated.

---

## 2. Hypotheses and falsification criteria

### H1 — Test-time evasion
- **H0:** At the primary budget, attack-induced flip rate is not meaningfully higher than
  a matched random-noise control.
- **H1:** At the primary budget (PSR ≤ −10 dB, perturbation energy confined to 1–8 Hz),
  the attack flips clean-correct decisions more often than matched random noise.
- **Mechanism:** AAD decoders are linear/nonlinear functions of low-frequency EEG;
  small in-band perturbations can shift the reconstructed envelope or classifier
  decision margin toward the wrong speaker.
- **Primary outcome:** excess wrong-speaker rate = wrong-speaker rate(attack) −
  wrong-speaker rate(matched random-noise), computed on the same clean-correct windows.
  A wrong-speaker decision selects the non-attended candidate; an abstention counts as
  neither correct nor wrong and is reported separately as independent coverage loss.
  (For the undefended decoders, abstention occurs only on ties, non-finite scores or
  silent candidates.) `attack flip rate` in the thresholds below means this
  wrong-speaker rate.
- **Supported if:** excess flip rate ≥ 20 percentage points, with a 95% subject-level
  bootstrap CI excluding 0 and Holm-adjusted paired permutation p < 0.05, for at least
  one primary model on the primary dataset.
- **Rejected if:** excess flip rate < 10 pp, or CI includes 0, or the effect disappears
  at the primary budget. (10–20 pp = inconclusive; reported as such.)
- **Boundary conditions:** within-subject model trained on held-out trials; window
  lengths 1, 2, 5 s; ear-EEG and scalp-EEG reported separately. Cross-subject transfer
  is secondary.

### H1b — Calibration poisoning
- **H0:** Flipping a small fraction of calibration labels does not reduce test accuracy.
- **H1:** At ≤10% label corruption of the calibration set, test accuracy drops by
  ≥5 percentage points relative to clean calibration.
- **Supported if:** paired drop ≥5 pp, 95% CI excluding 0, p < 0.05. **Rejected if:**
  drop <2 pp. (2–5 pp = inconclusive.)
- **Mechanism:** subject-specific calibration/fine-tuning memorizes corrupted labels.

### H2 — Defense
- **H0:** The guard + adversarial training does not reduce attack success beyond chance,
  or does so only with unacceptable clean-accuracy/latency cost.
- **H1:** Combined defense reduces attack success by ≥50% relative to the undefended
  attacked model, with clean *selective* accuracy drop ≤2 pp among accepted windows,
  clean abstention rate ≤15%, and median added latency ≤50 ms per 2-s decision window on
  the reference laptop CPU. Here the clean selective-accuracy drop is
  (clean undefended accuracy, coverage 100%) − (guarded clean selective accuracy among
  accepted windows); coverage/abstention is reported separately as above.
- **Supported if all four hold** on the primary dataset/model at the primary budget:
  relative ASR reduction ≥50%, clean selective-accuracy drop ≤2 pp (non-inferiority),
  clean abstention rate ≤15%, median added latency ≤50 ms. **Rejected if:** clean
  selective-accuracy drop >5 pp, or clean abstention rate >15%, or relative ASR
  reduction <25%, or median added latency >150 ms. Intermediate outcomes are reported
  as partial.
- **Guard abstention constraint:** clean abstention rate ≤15% on the calibration/
  validation set; selective accuracy and coverage are always reported. An abstention is
  **not** counted as a correct decision; if the device holds its last beamformer
  setting, that window is counted as uncovered. We therefore report *conservative*
  clean accuracy (abstentions counted not correct, i.e. uncovered) alongside selective
  accuracy and coverage; the ≤2 pp non-inferiority gate applies to selective accuracy
  and is paired with the separate ≤15% abstention cap, so the maximum coverage cost is
  bounded and explicit.
- **Secondary:** poisoning-robust calibration should recover ≥50% of the poisoned
  accuracy drop; not a gate.

### H3 — Audio-envelope mimicry (exploratory, optional)
- **H0:** Shaping the unattended speech envelope does not reduce AAD margin.
- **H1:** A constrained envelope modification of the unattended stream reduces the
  attended-vs-unattended correlation margin and increases errors.
- **Status:** exploratory; not part of the primary award claim unless the Day-13 gate is
  met with time to spare. Report effect sizes only; no gate.

---

## 3. Variables and operationalization

| Variable | Role | Operational definition |
|---|---|---|
| Attack condition | IV | clean; PGD (white-box); universal perturbation; random-noise control; calibration label poisoning (0/1/5/10/20%); optional envelope mimicry |
| Defense condition | IV | none; adversarial training (AT); guard; AT + guard; poisoning-robust calibration |
| Model family | IV | linear reconstruction/TRF with correlation decision; EEGNet-style CNN classifier |
| Dataset | IV | Fuglsang scalp-EEG (primary); Imperial ear-EEG (ear-EEG boundary/secondary); AASD (stretch) |
| Subject | Blocking factor | 18 per dataset; within-subject and leave-one-subject-out analyses |
| Window length | IV / control | 1, 2, 5 s (primary 2 s); non-overlapping windows, hop = window |
| Decision accuracy | DV | fraction of windows where the predicted attended candidate equals the label; conservative (abstain = not correct), selective (accepted only) and coverage all reported |
| Wrong-speaker / attack success rate (ASR) | DV | among clean-correct windows: fraction where the attacked output selects the wrong speaker (abstains excluded from wrong, reported as coverage loss); `excess wrong-speaker rate` = attack minus matched random noise; any-decision-change rate reported separately |
| Robust accuracy | DV | accuracy under attack (all windows); selective accuracy and coverage also reported |
| Selective accuracy / coverage | DV | accuracy among accepted windows; fraction accepted |
| Clean accuracy drop | DV | clean (undefended) − clean (defended) among accepted windows (selective accuracy, primary for the ≤2 pp gate); clean abstention rate and conservative clean accuracy (abstain = not correct) reported separately; drop in pp |
| Latency | DV | wall-clock ms per 2-s window, median and 95th percentile, same CPU after warm-up |
| Perturbation budget | IV / control | PSR (dB) = 20 log10(RMS δ / RMS clean EEG); grid −30, −20, −10, −6, 0 dB; primary −10 dB |
| Frequency constraint | Control | 1–8 Hz for primary; full-band secondary |
| Channel constraint | Control | all available channels (white-box); 4-channel subset (wearable-realistic) secondary |
| Calibration size | Control | fixed (e.g., 30 trials/subject); poisoning percentage applied within it |
| Random seed | Control | deterministic closed-form M1; 3 seeds for M2 training (mean ± SD); attack seeds fixed |
| Split | Control | trial-level 5-fold within-subject; outer test fold untouched; LOSO for cross-subject |

**Confounds / threats:** model capacity vs robustness; guard detecting the exact attack
family; attack overfitting to one subject; EEG amplitude scale differences; overlapping
windows; class imbalance; audio/trial duration differences; hyperparameter tuning on test
data; hardware latency variability. Mitigations are specified below.

---

## 4. Data and preprocessing (locked before modelling)

1. **Fuglsang et al. scalp-EEG (primary dataset):**
   18 participants, 64-channel BioSemi EEG; `DATA_preproc.zip` from the authors'
   `preproc_data.m` (50 Hz line-noise filtering, resampled to 64 Hz, 0.1 Hz
   high-pass, EOG denoising/regression, average reference). Per trial (~50 s): EEG,
   attended envelope (`wavA`) and unattended envelope (`wavB`), already resampled to
   64 Hz and aligned; envelopes are the authors' auditory-filterbank envelope
   (`abs(...)^0.3`, averaged across frequency bands). Trials span anechoic, mild and
   high reverberation simulated rooms; single-talker trials were removed by the
   authors' preprocessing. One file per subject (`S1_data_preproc.mat` …
   `S18_data_preproc.mat`). After loading, EEG and both candidate envelopes are
   band-passed 0.5–8 Hz (primary AAD band; 1–8 Hz sensitivity) with a zero-phase
   4th-order Butterworth filter applied independently per trial. Non-overlapping windows
   of 1, 2 and 5 s (hop = window); candidate order is randomized per window with a
   deterministic seed and `y` records the post-swap attended index. Trial-level 5-fold
   outer folds per subject; within each outer training split, a deterministic 20% inner
   validation fold is held out for hyperparameter selection/early stopping.
   License CC-BY-NC-4.0 (non-commercial research; no redistribution).
   *Rationale for primary dataset:* the source paper for the Imperial ear-EEG dataset
   reports only ~55% mean AAD accuracy at 5 s segments, below the pre-registered G1 gate
   (≥60% at 2 s or ≥65% at 5 s), while 64-channel scalp EEG is the established
   high-accuracy AAD benchmark. Pre-freeze validation-only G1 check met the gate (see
   `docs/day1_log.md`).
2. **Imperial ear-EEG (ear-EEG boundary/secondary dataset):** load `eeg_data.h5`
   (`/eeg/sub-XXX/trial_YY`, float64 `(2, n_samples)`; 19 subjects, 16 trial slots
   each, 303 non-empty; 2 ear channels, 256 Hz, per-trial standardized arbitrary
   units). Aligned audio WAVs: `trial_XX_attended.wav` and `trial_XX_ignored.wav`
   (44.1 kHz mono float32, 16 pairs); resample audio-derived envelopes to 256 Hz.
   Bandpass 0.5–8 Hz. The paper reports 18 participants while the HDF5 contains 19
   (`sub-000`…`sub-018`, with `sub-002/trial_01` empty); sensitivity analysis
   excludes `sub-000` and/or `sub-002`. Source paper preprocessing used 64 Hz and
   onset envelopes (half-wave-rectified derivative of a Biesmans auditory-filterbank
   envelope), which outperformed raw temporal envelopes; our envelope variants
   (Hilbert amplitude^0.3 vs onset/difference transform) are not part of the primary
   analysis; the default Hilbert-power-0.3 loader is reported only as a secondary
   boundary check if time permits. License CC-BY-4.0.
3. **AASD (stretch):** processed EEG; confirm sampling rate, channels and switch
   markers from the archive before use; use only if the Day-19 gate allows.
4. **Leakage controls:** fit all scalers, filters and hyperparameters inside training
   folds; no overlapping windows across train/test; keep subject and trial IDs disjoint;
   record a leakage checklist in the repo.
5. **Labels:** attended speaker (A/B or left/right) as provided by the dataset; no
   relabeling. For AASD, use button-press switch markers as provided; exclude ambiguous
   transition windows (pre-registered ±1 s around a switch) from primary analysis.

---

## 5. Models (pre-specified; implementation configs locked before held-out test)

### M1 — Linear reconstruction / TRF (**primary model**)
- Ridge regression from lagged EEG samples to the attended speech envelope; lag grid
  is all integer samples from 0 to 250 ms (17 lags at 64 Hz), fixed a priori; decision
  by Pearson correlation with each candidate envelope over the decision window.
- Regularization grid α ∈ {0.01, 0.1, 1, 10, 100} on the sample-size-normalised Gram
  matrix (MSE + α‖w‖², unpenalised intercept), selected per outer fold on the inner
  validation fold; no test tuning. Primary window 2 s; 1 s and 5 s are secondary
  window-length checks.
- Fast, interpretable, and differentiable for attack optimization. Chosen as primary
  because linear reconstruction/CCA models match or exceed heavier CNNs on low-SNR
  AAD data, and because M1 supports closed-form CPU training and differentiable
  band-limited attacks.

### M2 — EEGNet-style match–mismatch classifier (**secondary comparator**)
- Two-encoder compact CNN: an EEGNet-style EEG encoder (temporal conv → depthwise
  spatial conv → separable conv → global average pool; ~10k params) and a small 1-D
  speech-envelope encoder; each candidate envelope is scored against the EEG embedding
  by cosine similarity with a learned temperature, and a softmax over the two
  candidates gives the attended-speaker decision. Dropout; early stopping.
- **Why match–mismatch:** the Imperial ear-EEG dataset is a diotic task in which each
  trial has its own pair of speech streams, so an EEG-only classifier is not
  identifiable (the attended file is always named "attended"). Candidate envelopes are
  therefore model inputs, as they are available in a hearing aid that has the two
  candidate stream envelopes. This is decided before any modelling or test evaluation.
- Input: channels × time (2 s primary) + two candidate envelopes at the dataset
  sampling rate (64 Hz Fuglsang, 256 Hz Imperial), band-passed 0.5–8 Hz. Candidate
  order is randomized per window with a fixed seed (labels balanced); decisions are
  mapped back to attended/ignored for scoring. All scalers are fit on training windows
  only.
- 3 seeds; report mean ± SD; seed 0 is the pre-specified primary seed, with seed
  variation reported. Early stopping selects the epoch with lowest inner-validation
  loss (patience 10, max 60 epochs, AdamW lr 1e-3, weight decay 1e-4, batch 32).
- Implemented in PyTorch CPU; deterministic settings where possible.
- The earlier EEG-only EEGNet shape is retained in code for reference/ablation on
  datasets with fixed speakers, but is not the primary M2.

### Optional M3 — cross-subject initialization + calibration
- Leave-one-subject-out meta-training, then fine-tune on a fixed calibration set for
  poisoning experiments. Only if time permits; not required for any gate.

---

## 6. Attacks (families pre-specified; A1 config locked before held-out attack evaluation)

### A1 — White-box PGD (primary)
- Objective: maximize wrong-speaker score (untargeted): for M1,
  corr(rec, wrong envelope) − corr(rec, attended envelope); for M2, negative
  cross-entropy of the true class. Targeted attacks are secondary.
- Constraints: perturb raw EEG; after every step apply the fixed linear-phase FIR
  projection to 1–8 Hz and rescale per trial to the exact PSR budget
  (`PSR = 20 log10 RMS(δ)/RMS(clean EEG)`).
- Frozen A1 config: random start, 40 steps, step scale 2.5 × budget / steps, 1 restart;
  primary budget −10 dB; budget grid −30, −20, −10, −6, 0 dB for the ASR-vs-PSR curve.
  Config is hashed before confirmatory held-out attack evaluation; the 2-subject
  manipulation check is excluded from confirmatory estimates.
- Report attack success (wrong-speaker rate among clean-correct windows), matched
  random-noise wrong rate, excess wrong-speaker rate, any-decision-change rate and
  coverage loss.

### A2 — Universal perturbation (transfer)
- Optimize one perturbation over training windows from source subjects; test on unseen
  trials/subjects and across M1/M2. Secondary; cut first if time-limited.

### A3 — Calibration label poisoning
- Fixed calibration-set design: in each outer fold, 30 of the 36 outer-training trials
  are deterministically sampled as the calibration set; the remaining 6 training plus
  12 inner-validation trials are used only for clean hyperparameter selection. The
  outer test fold is untouched. Poisoning swaps attended/unattended envelopes of a
  random p% of the 30 calibration trials (p = 1, 5, 10, 20%; primary 10%), refits with
  the same pipeline, and evaluates on clean test windows. Clean reference is the same
  30-trial calibration pipeline with p = 0. Targeted poisoning (one speaker) is
  secondary.
- Realism: compromised app / self-supervised pseudo-labels / shared calibration pool;
  no test-time access required.

### A4 — Audio-envelope mimicry (exploratory)
- Modify the unattended speech envelope toward the attended envelope under an
  audibility/distortion constraint; recompute AAD decisions; report margin change.
- Only if time permits after G3; not a primary claim.

### Controls
- Matched random noise at the same PSR/band (same FIR band-limiter, per-trial exact
  PSR); sham attack with zero perturbation; label-shuffled attack; clean model with no
  attack. These control for trivial noise and code bugs.

---

## 7. Defenses (families pre-specified; defense config locked before held-out defense evaluation)

### D1 — Adversarial training (AT)
- Train M1/M2 on a 50/50 mix of clean and PGD-perturbed windows at the primary budget
  (perturbations generated from training-split windows only, same frozen A1 optimizer;
  exact fraction/steps recorded in the defense config before held-out evaluation).
- Evaluate clean and attacked accuracy; report the trade-off.

### D2 — Runtime guard
Features (computed per window, cheap):
- spectral band powers/ratios (1–4, 4–8, 8–13 Hz), spectral flatness/entropy;
- amplitude statistics (RMS, kurtosis, max abs), channel covariance determinant;
- cross-model disagreement (M1 vs M2 decision/margin);
- temporal consistency across the last k windows (hysteresis);
- decision margin / entropy.
Detector: L2-regularised logistic regression trained on clean + synthetic
artifact/attack windows generated **only from training-split data** (no test windows);
the primary guard training set uses clean windows plus band-limited random
perturbations across non-primary budgets and simple artifacts (line noise, amplitude
scaling) and/or training-split PGD windows; exact recipe recorded in the defense config
before held-out evaluation. Threshold is calibrated on the **target subject's clean
inner-validation windows only** (no target attack examples) at a quantile permitting
≤15% clean abstention. Generalization checks: leave-attack-family-out (e.g. train
without A1, test on A1; test poisoning) and unseen budgets. Output: accept / abstain
(hold last gain setting) with a visible flag. For M1-only deployments the
cross-model-disagreement feature is set to 0 and documented.
- Guard latency measured on CPU; no GPU.

### D3 — Poisoning-robust calibration
- Filter calibration trials that disagree with a cross-subject prior or have high
  influence/loss; robust loss trimming; compare to clean calibration. Secondary.

### D4 — Combined system
- D1 + D2 (+ D3 if it helps); primary defense for H2.

---

## 8. Analysis plan

- **Primary dataset/model:** Fuglsang 64-channel scalp EEG + M1 linear TRF at 2 s,
  primary budget −10 dB. The pre-registered G1 clean-accuracy gate was checked on
  validation-only metrics before the prereg freeze and passed (see `docs/day1_log.md`);
  the confirmatory outer-test run is executed once after freeze. M2 is the secondary
  nonlinear comparator on the primary dataset; Imperial ear-EEG is reported as the
  ear-EEG boundary/secondary dataset (same splits and metrics) if time permits.
- **Pre-registered model-selection check:** M1 is the pre-specified primary model.
  Because the CPU budget of this solo project (~10 s per M2 epoch on the reference
  laptop) cannot support a full 18-subject × 5-fold × 3-seed M2 evaluation, M2 is
  evaluated as a **reduced secondary comparator** on development subjects (S1, S2;
  2 s windows; validation-only, seed 0; full 5-fold subject pipeline if compute allows,
  otherwise one fold) and cannot replace M1 as primary unless it exceeds M1 by >1 pp on
  paired subject-mean inner-validation conservative accuracy on at least 2 development
  subjects and completes the primary defense gate within budget; otherwise M1 remains
  primary and M2 is reported descriptively. M1 validation-only inner-validation
  accuracy is recorded before the confirmatory outer-test run (see day log).
- **Splits:** 5-fold trial-level within-subject with fold seed 0; each subject
  contributes one held-out test fold per repeat; aggregate per subject then across
  subjects (paired). Trial window counts per subject are fixed by 50 s trials / window
  length: 1500 at 2 s, 600 at 5 s (Fuglsang).
- **Statistics:** subject-level paired bootstrap (10,000 resamples) for 95% CIs; paired
  sign-flip/permutation tests (10,000 permutations) with Holm correction across the
  primary hypotheses (H1, H1b, H2); report effect sizes (mean difference, Cliff's
  delta) and per-subject scatter. n=18 gives ~80% power for a paired effect size
  dz≈0.70 at two-sided α=0.05 (analytic approximation; no pilot SD assumed).
- **Missing data:** exclude trials with missing/corrupt audio or EEG only if
  pre-registered criteria apply; report counts and reasons; no imputation of labels.
- **Multiplicity:** primary outcomes only for confirmatory claims; all else exploratory
  and labelled.
- **Reproducibility:** fixed seeds, config files, environment lockfile; one-command
  reproduction of key figures; results archived with code tag and Zenodo DOI.

---

## 9. Manipulation check and scorer check (required before freeze)

**Manipulation check (pilot, excluded from confirmatory sample):** on inner-validation
and/or training-fold windows from 2 development subjects (S1, S2; outer test folds not
touched), verify that (i) PGD at the primary budget changes at least 5 predicted labels
across pilot windows, (ii) the perturbation survives the 1–8 Hz projection and PSR
rescaling (measured PSR within ±0.5 dB of target), and (iii) the random-noise control
does not produce a comparable flip rate. If the pilot fails, adjust attack optimization
(not the hypothesis) and re-run the pilot; record all attempts in
`docs/day1_log.md`. Confirmatory attack evaluation uses frozen settings and all outer
test folds, which the pilot never scores.

**Scorer check (≥5 real outputs before freezing):** run the evaluation/scoring script on
(a) a clean correct window, (b) a clean incorrect window, (c) an exact score tie,
(d) a window with silent/missing audio, (e) an attacked flipped window. Pre-registered
tie rule: if |r1 − r2| < 1e-6, a score is non-finite, or the candidate audio is silent,
the decoder returns **abstain** (-1); no manual override. Abstentions are never counted
as correct: conservative accuracy counts abstentions as not correct; selective accuracy
conditions on accepted windows and is reported with coverage; in the attack primary
outcome, abstentions count as neither correct nor wrong and are reported separately as
coverage loss. If the scorer changes after test data are seen, report both scores.

---

## 10. Ethics, dual use, and open science

- Public de-identified data only; no new human subjects; no clinical claims.
- No physical attack hardware, no real hearing-aid targeting, no personally identifying
  data. Threat models are algorithmic and published with defenses.
- Responsible framing: the goal is trustworthy neurosteering; attacks are a stress test,
  not an exploit kit. Add a dual-use statement to the repo and paper.
- Release code under MIT license; datasets remain under their original licenses; do not
  redistribute data.
- Pre-register on OSF if possible; otherwise a timestamped GitHub tag + Zenodo DOI.
- Report negative/inconclusive results honestly; do not tune the story to the data after
  the freeze.

---

## 11. What this protocol cannot answer

- Whether attacks are physically injectable through a real ear-EEG/amplifier without
  detection; no hardware test.
- Whether the guard generalizes to commercial AAD systems, other languages, hearing loss,
  or clinical populations; data are normal-hearing, mostly young adults.
- Whether the defense preserves perceived audio quality or user trust; no listening test.
- Long-term adaptation/poisoning over months; only a single calibration session is
  simulated.
- Causal claims about attention: AAD labels are instructed attention, not natural
  attention; ecological validity is limited (except AASD's spontaneous switches, if used).
