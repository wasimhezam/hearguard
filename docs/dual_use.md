# Dual-use statement

HearGuard studies whether EEG-based auditory attention decoding (AAD) can be
manipulated, and how to defend it. Because the same knowledge could be misused, we
commit to the following.

## What this project is
- A research stress test of AAD algorithms on **public, de-identified** EEG datasets.
- A benchmark and a defense layer intended to make neurosteered hearing aids safer.
- Released attacks and defenses **together**, so that defensive evaluation is possible
  without lowering the bar for attackers.

## What this project is not
- No attacks on real hearing aids, commercial products, clinical devices, or people.
- No physical stimulation/EMG/electromagnetic injection hardware or instructions.
- No exploit code targeting deployed systems, and no real-time attack tooling for use
  outside the benchmark.
- No re-identification or privacy attack on dataset participants.

## Release rules
- Publish code, configs and aggregate results; do not redistribute licensed data.
- Include this statement and the threat-model scope in the repository, paper and video.
- Do not release anything that bypasses a real device's safety mechanisms.
- If a real-world vulnerability were discovered in a deployed product, follow
  coordinated disclosure with the manufacturer and do not publish before a fix.

## Framing
The project's goal is trustworthy neurosteering: users, clinicians and regulators should
be able to know when an attention decoder is reliable and to keep the device in a safe
state when it is not. Reported results will state their limits, including that all
attacks here are in silico and that physical feasibility is untested.
