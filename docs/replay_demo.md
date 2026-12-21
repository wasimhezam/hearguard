# Replay demo (held-out trial, clean → attacked → guarded)

**Status:** generated 20 Dec 2026 and re-run 21 Dec 2026 from the frozen prereg-v1
recipe (fixed `start_s` to seconds and per-window field alignment); assets are in
`results/demo/` and regenerate with one command. **In-silico replay on public,
de-identified data; no live headset, hearing aid or human participant is involved.**

## What it shows

One complete 50 s trial (25 non-overlapping 2 s windows) from a held-out outer-test
fold of a subject never used in development (**S3, outer fold 0, trial id 1**). The
frozen D2 pipeline is re-fitted exactly as in the confirmatory run:

- M1 linear TRF trained on the fold's 38 outer-training trials, ridge α selected on
  its 10 inner-validation trials (α = 0.01 here);
- clean model decision (target vs distractor by Pearson correlation);
- A1 band-limited PGD attack at −10 dB (1–8 Hz, 40 steps, step scale 2.5, random
  start, seed `subject_index*1000 + fold`);
- D2 runtime guard: logistic detector trained leave-one-subject-out on the other 17
  subjects' clean + non-primary-budget noise features, per-subject standardised,
  threshold at the 14% quantile of this fold's clean inner-validation windows
  (threshold 0.2478; calibration abstention 13.6%);
- flagged windows abstain → the simulated gain holds its previous setting.

**Reproduction check:** the replay reproduces the frozen confirmatory fold metrics
exactly: clean accuracy 66.33% (frozen 66.33%), clean abstention 16.33% (frozen
16.33%), attacked ASR 100.0% (frozen 100.0%), guarded ASR 0.0% (frozen 0.0%).
Across this trial: 19/25 clean-correct windows; all 19 are flipped by the attack; all
19 flips are flagged by the guard; 5/25 clean windows are flagged (16.3%).

## Simulated gain

The demo does not have a real hearing aid or beamformer. For each 2 s window the
selected speaker receives **+6 dB** and the other **−12 dB** (a two-source mixing rule
with 25 ms smoothing); an abstention (or a guard flag) holds the previous window's
gain state. The initial state is the target-amplified (safe) setting. On this trial the
target is amplified on **76%** of windows clean, **0%** under the undefended attack,
and **100%** with the guard (attack flagged on every window).

## Audio

The two speech streams are the dataset's real stimulus WAVs, matched to the trial's
provided envelopes (`wavA`/`wavB`) by envelope correlation (`AUDIO.zip`, MD5
`18532a2882ccd87c448c9481b4b2c47d`):

- attended stream: `aske_story5_trial_1.wav` (r = 0.622 with the trial envelope);
- distractor stream: `marianne_story1_trial_1.wav` (r = 0.626).

Rendered files (not committed to git because they are large; regenerate locally):

- `clean_full.wav`, `attacked_full.wav`, `guarded_full.wav` — 50 s, 44.1 kHz mono;
- `clean_excerpt.wav`, `attacked_excerpt.wav`, `guarded_excerpt.wav` — the same 12 s
  excerpt (14–26 s; windows 7–12), where clean = 100% target, attacked = 0% target,
  guarded = 100% target.

## Files

- `scripts/replay_demo.py` — re-fits the fold, attacks, runs the guard, picks the best
  trial by a deterministic rule, renders the figure and audio.
- `results/demo/replay_demo.json` — per-window decisions, scores, flags, gains and the
  audio match metadata.
- `results/demo/replay_timeline.png` / `.pdf` — three-panel timeline (margin, guard
  score, selected-speaker gains).
- `results/demo/*.wav` — rendered simulated-gain audio (gitignored).

Regenerate:

```bash
PYTHONPATH=src python scripts/replay_demo.py --subject S3 --fold 0 --threads 2
```

Raw audio is not redistributed; download `AUDIO.zip` from Zenodo record 1199011
(CC-BY-NC-4.0) and extract into `data/raw/fuglsang/audio/`.
