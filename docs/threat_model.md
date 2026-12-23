# Threat model — HearGuard (v1.0, accompanies `prereg-v1`, 19 Dec 2026)

**Scope:** in-silico stress tests on public de-identified EEG. No live humans, no
headsets, no hearing aids, no physical stimulation hardware, no commercial device
targeting. This document is a research threat model that motivates defenses; it is not
an exploit guide and is released with the defenses.

## 1. Asset and harm

**Asset:** the attention decision that drives the gain/beamformer of a neurosteered
hearing aid (which speaker is amplified, which is suppressed).

**Harm from a wrong decision:** the user cannot follow the intended speaker; the device
amplifies the distractor. In a safety-critical setting this is a loss of availability
and integrity of assistance. Repeated manipulation could also bias what information the
user hears (influence).

## 2. Attack surfaces (AAD-specific)

| ID | Surface | Attacker capability (in-silico test) | Realism caveat |
|---|---|---|---|
| A1 | Test-time EEG perturbation | White-box add band-limited (1–8 Hz) perturbation to EEG windows under a PSR budget; projected after each step | Requires access to the neural signal path (electrode/amplifier/software compromise) or an external interference source; physical injectability is **not** tested |
| A2 | Universal / transfer perturbation | A single perturbation crafted on source subjects/model family; tested on unseen trials/subjects and the other model family | Same physical caveat; tests whether attacks need per-subject white-box access |
| A3 | Calibration-data poisoning | Flip labels of 1–20% of a fixed per-user calibration set; retrain/fine-tune; test on clean data | Realistic if calibration labels/trials come from a compromised app, shared pool or self-supervised pseudo-labeling; no test-time access needed |
| A4 | Audio-envelope mimicry (exploratory) | Shape the unattended speech envelope toward the attended envelope under a distortion constraint | Attacker must control one audio stream; audibility/utility of the modification untested; not a primary claim |

## 3. Out of scope

- Physical electrode stimulation, EMG/audio injection hardware, RF/electromagnetic attacks.
- Attacks on real hearing aids, apps, Bluetooth links or clinical infrastructure.
- Re-identification, extraction of speech content from EEG, or privacy attacks.
- Long-term (months) poisoning or adaptive attackers with real-time feedback.
- Any claim that these attacks would work on commercial devices.

## 4. Defenses

1. **Adversarial training** at the primary budget (M2), augmented training for M1.
2. **Runtime guard:** cheap spectral/amplitude features plus cross-model and
   cross-window consistency; calibrated on the target subject's clean data only; flags
   anomalies and abstains (holds the last safe gain setting) rather than switching to a
   potentially hijacked decision.
3. **Poisoning-robust calibration** (secondary): filter calibration trials that disagree
   with a cross-subject prior or have high influence.
4. **Evaluation hygiene:** leave-one-attack-family-out, random-noise and sham controls,
   unseen budgets and subjects, no threshold tuning on test attacks.

## 5. Claims boundary

Results are claimed only for the data, models, budgets and attacks evaluated. Novelty
claims are bounded to the literature searched through 17 Dec 2026 and re-checked at the
23 Dec 2026 freeze. The physical feasibility of A1/A2 is future work requiring hardware
and ethics approval.
