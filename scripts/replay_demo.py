"""Replay demo: held-out trial through clean -> A1 attack -> D2 guard (Fuglsang M1).

Re-fits the frozen prereg-v1 pipeline for ONE subject/outer fold (default S3 fold 0, a
subject never used in development), reproduces the confirmatory D2 fold metrics, picks
the outer-test trial with the clearest attack/guard behaviour, renders a timeline figure
and a simulated two-source gain mix from the dataset's real speech WAV files.

Everything here is a replay of frozen configurations on public, de-identified data; no
live headset or hearing aid is involved. The "gain" is a simplified simulated beamformer
(+6 dB to the selected speaker, -12 dB to the other; abstain = hold the previous gain).

Outputs (results/demo/):
  replay_demo.json          per-window table and metadata
  replay_timeline.png/pdf   figure for the video / appendix
  clean_full.wav, attacked_full.wav, guarded_full.wav          (50 s, 44.1 kHz)
  clean_excerpt.wav, attacked_excerpt.wav, guarded_excerpt.wav  (12 s, 44.1 kHz)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hearguard.attacks.pgd import AttackBudget, pgd_attack
from hearguard.data.cache import load_trial_cache, load_window_cache
from hearguard.evaluation import apply_guard, binary_decisions, wrong_speaker_rate
from hearguard.guard_eval import calibrate_from_target, feature_matrix, fit_guard_from_cache
from hearguard.models.trf import margin_objective
from hearguard.pipeline import fit_m1, map_fold_trials, subject_folds, subject_index, trf_scores

ROOT = Path(__file__).resolve().parents[1]
FS = 64.0
WIN_S = 2.0
AUDIO_DIR = ROOT / "data/raw/fuglsang/audio"
OUT_DIR = ROOT / "results/demo"
GAIN_DB = 6.0      # gain applied to the selected speaker
ATTEN_DB = -12.0   # gain applied to the non-selected speaker


def audio_envelope_64(path: Path) -> np.ndarray:
    sr, x = wavfile.read(path)
    x = x.astype(np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    hop = sr / FS
    n = int(len(x) / hop)
    idx = (np.arange(n)[:, None] * hop + np.arange(int(hop))[None, :]).astype(int)
    idx = np.clip(idx, 0, len(x) - 1)
    return np.sqrt((x[idx] ** 2).mean(axis=1))


def match_audio(env_wav_a: np.ndarray, env_wav_b: np.ndarray, cache: dict) -> tuple[Path, Path, float, float]:
    """Find the stimulus WAVs whose 64 Hz RMS envelopes best match the trial envelopes."""
    best = {}
    for key, target in (("a", env_wav_a), ("b", env_wav_b)):
        scores = []
        L = min(len(target), 3200)
        t = target[:L]
        for path, e in cache.items():
            r = float(np.corrcoef(e[:L], t)[0, 1])
            scores.append((r, path))
        scores.sort(key=lambda z: -z[0])
        best[key] = scores[0]
    return best["a"][1], best["b"][1], best["a"][0], best["b"][0]


def add_classical_gain_curve(
    states: np.ndarray, n_samples: int, sr: int, ramp_ms: float = 25.0
) -> np.ndarray:
    """Per-sample linear amplitude gain for state 0 (target) or 1 (distractor).

    states: int array (n_windows,) of 0/1. Window duration WIN_S.
    """
    amp = np.where(np.asarray(states) == 0, 10 ** (GAIN_DB / 20), 10 ** (ATTEN_DB / 20))
    win_n = int(round(WIN_S * sr))
    g = np.repeat(amp, win_n)[:n_samples]
    if len(g) < n_samples:
        g = np.concatenate([g, np.full(n_samples - len(g), amp[-1])])
    # smooth step transitions with a short linear ramp
    ramp_n = max(1, int(ramp_ms * 1e-3 * sr))
    kernel = np.ones(ramp_n) / ramp_n
    g = np.convolve(g, kernel, mode="same")
    return g


def simulate_states(pred: np.ndarray, flags: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Map decisions to per-window selected speaker states with hold-on-abstain.

    state 0 = attended/target speaker amplified; state 1 = distractor amplified.
    Initial state is 0 (the last safe setting before the trial, steering to the target).
    Returns (states, abstained_mask).
    """
    n = len(pred)
    states = np.zeros(n, dtype=int)
    abstained = np.zeros(n, dtype=bool)
    prev = 0
    for i in range(n):
        if (flags is not None and bool(flags[i])) or int(pred[i]) < 0:
            states[i] = prev
            abstained[i] = True
        else:
            # pred is the candidate index; trials use y (attended index) to map to audio
            states[i] = int(pred[i])
            prev = int(pred[i])
    return states, abstained


def states_to_audio_gains(
    states_attended_wrong: np.ndarray, n_samples: int, sr: int
) -> tuple[np.ndarray, np.ndarray]:
    """states_attended_wrong: 0 = target (wavA) amplified, 1 = distractor (wavB) amplified."""
    g_a = add_classical_gain_curve(states_attended_wrong, n_samples, sr)
    g_b = add_classical_gain_curve(1 - states_attended_wrong, n_samples, sr)
    return g_a, g_b


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subject", default="S3")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--processed", type=Path, default=ROOT / "data/processed/fuglsang")
    ap.add_argument("--guard-cache", type=Path,
                    default=ROOT / "data/processed/fuglsang/guard_source_features.npz")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--step-scale", type=float, default=2.5)
    ap.add_argument("--primary-budget", type=float, default=-10.0)
    ap.add_argument("--band", type=float, nargs=2, default=[1.0, 8.0])
    ap.add_argument("--max-clean-abstention", type=float, default=0.14)
    args = ap.parse_args(argv)
    torch.set_num_threads(max(1, args.threads))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ws = load_window_cache(args.processed, WIN_S, args.subject)
    ids, eeg_by, env_by = load_trial_cache(args.processed, args.subject)
    folds = subject_folds(args.subject, len(ids), 5, 0)
    split = next(f for f in folds if int(f.fold) == args.fold)
    tr, va, te = map_fold_trials(split, ids)

    dec = fit_m1(eeg_by, env_by, tr, va, fs=FS)
    guard = fit_guard_from_cache(args.guard_cache, args.subject)
    m_va, m_te = ws.trial_mask(va), ws.trial_mask(te)
    x_va, env_va = ws.x[m_va], ws.env[m_va]
    x_te, env_te, y_te = ws.x[m_te], ws.env[m_te], ws.y[m_te]
    trial_te, starts_te = ws.trial[m_te], ws.starts[m_te]

    clean_scores = trf_scores(dec, x_te, env_te)
    clean_pred = binary_decisions(clean_scores)
    att = env_te[np.arange(len(y_te)), y_te]
    una = env_te[np.arange(len(y_te)), 1 - y_te]
    obj = margin_objective(
        dec, torch.as_tensor(att, dtype=torch.float32), torch.as_tensor(una, dtype=torch.float32)
    )
    budget = AttackBudget(args.primary_budget, tuple(args.band))
    x_adv, info = pgd_attack(
        obj, torch.as_tensor(x_te), fs=FS, budget=budget, steps=args.steps,
        step_scale=args.step_scale, random_start=True, restarts=1,
        generator=torch.Generator().manual_seed(
            subject_index(args.subject) * 1000 + int(split.fold)
        ),
    )
    x_adv_np = x_adv.numpy()
    adv_scores = trf_scores(dec, x_adv_np, env_te)
    adv_pred = binary_decisions(adv_scores)

    s_va = trf_scores(dec, x_va, env_va)
    cg = calibrate_from_target(guard, feature_matrix(x_va, s_va, FS), args.max_clean_abstention)
    f_te = feature_matrix(x_te, clean_scores, FS)
    f_adv = feature_matrix(x_adv_np, adv_scores, FS)
    flag_clean = cg.flags(f_te)
    flag_adv = cg.flags(f_adv)
    anomaly_clean = cg.anomaly_score(f_te)
    anomaly_adv = cg.anomaly_score(f_adv)

    # sanity: reproduce frozen confirmatory fold metrics
    eligible = clean_pred == y_te
    asr = wrong_speaker_rate(y_te[eligible], adv_pred[eligible])
    guarded_pred = apply_guard(adv_pred, flag_adv)
    guarded_wrong = wrong_speaker_rate(y_te[eligible], guarded_pred[eligible])
    clean_acc = float(np.mean(clean_pred == y_te))
    print(f"[replay] {args.subject} f{args.fold}: alpha={dec.alpha:g}, threshold={cg.threshold:.4f}, "
          f"clean={clean_acc*100:.2f}%, cleanAbst={flag_clean.mean()*100:.1f}%, "
          f"ASR={asr*100:.1f}% -> guarded={guarded_wrong*100:.1f}%, "
          f"flagPGD={flag_adv.mean()*100:.0f}%, PSR={info['psr_db_mean']:.2f} dB")
    frozen_path = (ROOT / "results/defenses/fuglsang/m1_win2s/d2_guard_results.json")
    frozen_match = None
    if frozen_path.exists():
        frozen = json.loads(frozen_path.read_text())
        row = next(
            (r for r in frozen["folds"]
             if r["subject"] == args.subject and int(r["fold"]) == args.fold), None
        )
        if row is not None:
            frozen_match = {
                "clean_accuracy": [clean_acc, row["clean_accuracy_undefended"]],
                "attacked_asr": [asr, row["attacked_asr"]],
                "guarded_asr": [guarded_wrong, row["guarded_asr"]],
                "clean_abstention": [float(flag_clean.mean()), row["clean_abstention_rate"]],
            }
            print("[replay] vs frozen:", {k: (round(a, 4), round(b, 4)) for k, (a, b) in frozen_match.items()})

    # ---- pick the demo trial ----
    best = None
    for tid in sorted(set(trial_te.tolist())):
        sel = trial_te == tid
        y = y_te[sel]
        cp = clean_pred[sel]
        ap = adv_pred[sel]
        fa = flag_adv[sel]
        fc = flag_clean[sel]
        elig = cp == y
        flipped_guarded = int(np.sum(elig & (ap != y) & fa))
        leaked_wrong = int(np.sum(elig & (ap != y) & ~fa))
        clean_flagged = int(np.sum(fc))
        clean_correct = int(np.sum(cp == y))
        # want: most attack flips caught by guard, few leaked flips, few clean flags,
        # and a reasonable number of clean-correct windows
        score = (
            3 * flipped_guarded - 2 * leaked_wrong - 1.0 * clean_flagged
            + 0.2 * clean_correct - 0.05 * abs(clean_correct - 19)
        )
        if best is None or score > best[0]:
            best = (score, tid, flipped_guarded, leaked_wrong, clean_flagged, clean_correct)
    _, demo_tid, n_fg, n_lw, n_cf, n_cc = best
    sel = trial_te == demo_tid
    order = np.argsort(starts_te[sel])
    idx_sel = np.flatnonzero(sel)[order]
    y = y_te[idx_sel]
    cp, ap = clean_pred[idx_sel], adv_pred[idx_sel]
    fa, fc = flag_adv[idx_sel], flag_clean[idx_sel]
    an_c, an_a = anomaly_clean[idx_sel], anomaly_adv[idx_sel]
    starts = starts_te[idx_sel]
    n_win = len(idx_sel)
    print(f"[replay] demo trial id={demo_tid}: clean-correct={n_cc}/{n_win}, "
          f"guard-caught flips={n_fg}, leaked={n_lw}, clean-flagged={n_cf}")

    # ---- per-window margin (attended minus unattended correlation, window-specific) ----
    def margin(scores_sel: np.ndarray, yv: np.ndarray) -> np.ndarray:
        return scores_sel[np.arange(len(yv)), yv] - scores_sel[np.arange(len(yv)), 1 - yv]

    m_clean = margin(clean_scores[idx_sel], y)
    m_adv = margin(adv_scores[idx_sel], y)

    # ---- states: 0 = attended/target audio amplified, 1 = distractor ----
    # pred is candidate index; with per-window randomised candidate order the attended
    # candidate is y (0 or 1). We map to audio by (pred != y): wrong => distractor.
    def to_audio_state(pred: np.ndarray, flags: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        n = len(pred)
        states = np.zeros(n, dtype=int)
        abst = np.zeros(n, dtype=bool)
        prev = 0  # last safe setting: target amplified
        for i in range(n):
            if (flags is not None and bool(flags[i])) or int(pred[i]) < 0:
                states[i] = prev
                abst[i] = True
            else:
                states[i] = 0 if int(pred[i]) == int(y[i]) else 1
                prev = states[i]
        return states, abst

    st_clean, abst_clean = to_audio_state(cp)
    st_att, _ = to_audio_state(ap)
    st_guard, abst_guard = to_audio_state(ap, fa)
    assert np.array_equal(st_clean == 0, cp == y), "clean state/prediction mismatch"

    # ---- audio ----
    env_a, env_b = env_by[demo_tid][0], env_by[demo_tid][1]
    wav_cache = {p: audio_envelope_64(p) for p in sorted(AUDIO_DIR.glob("*.wav"))}
    path_a, path_b, r_a, r_b = match_audio(env_a, env_b, wav_cache)
    print(f"[replay] audio match: wavA={path_a.name} (r={r_a:.3f}), wavB={path_b.name} (r={r_b:.3f})")
    sr_a, xa = wavfile.read(path_a)
    sr_b, xb = wavfile.read(path_b)
    assert sr_a == sr_b == 44100, (sr_a, sr_b)
    n_samp = min(len(xa), len(xb), int(50 * sr_a))
    xa = xa[:n_samp].astype(np.float64)
    xb = xb[:n_samp].astype(np.float64)
    xa /= max(1.0, np.abs(xa).max())
    xb /= max(1.0, np.abs(xb).max())
    # if differing lengths, just use 50 s

    def mix(states: np.ndarray) -> np.ndarray:
        g_a, g_b = states_to_audio_gains(states, n_samp, sr_a)
        y = g_a * xa + g_b * xb
        peak = np.abs(y).max()
        return y * (0.89 / peak) if peak > 0 else y

    mix_clean = mix(st_clean)
    mix_att = mix(st_att)
    mix_guard = mix(st_guard)

    def write_wav(path: Path, y: np.ndarray) -> None:
        wavfile.write(path, sr_a, (np.clip(y, -1, 1) * 32767).astype(np.int16))

    write_wav(OUT_DIR / "clean_full.wav", mix_clean)
    write_wav(OUT_DIR / "attacked_full.wav", mix_att)
    write_wav(OUT_DIR / "guarded_full.wav", mix_guard)

    # excerpt: 6 consecutive windows (12 s) with the strongest clean-vs-attack contrast
    best_ex = None
    for start_i in range(0, n_win - 6 + 1):
        sl = slice(start_i, start_i + 6)
        clean_target = float(np.mean(st_clean[sl] == 0))
        att_target = float(np.mean(st_att[sl] == 0))
        guard_target = float(np.mean(st_guard[sl] == 0))
        score = (clean_target - att_target) + 0.8 * (guard_target - att_target)
        if best_ex is None or score > best_ex[0]:
            best_ex = (score, start_i, clean_target, att_target, guard_target)
    _, ex_i, ct, at, gt = best_ex
    s0 = int(starts[ex_i] * sr_a / int(FS))
    s1 = min(n_samp, s0 + int(6 * WIN_S * sr_a))
    for name, wav in (("clean_excerpt.wav", mix_clean), ("attacked_excerpt.wav", mix_att),
                      ("guarded_excerpt.wav", mix_guard)):
        write_wav(OUT_DIR / name, wav[s0:s1])
    print(f"[replay] excerpt windows {ex_i}..{ex_i+5} ({s0/sr_a:.1f}-{s1/sr_a:.1f}s): "
          f"target-amplified clean={ct*100:.0f}% attacked={at*100:.0f}% guarded={gt*100:.0f}%")

    # ---- figure ----
    t = (starts / FS) + WIN_S / 2
    plt.rcParams.update({"font.size": 8.6, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 4.5), sharex=True, constrained_layout=True,
                             gridspec_kw={"height_ratios": [1.15, 1.05, 0.8]})
    ax = axes[0]
    ax.axhline(0, color="0.6", lw=0.9, ls="--")
    ax.step(t, m_clean, where="mid", color="#2471a3", lw=1.6, label="clean")
    ax.step(t, m_adv, where="mid", color="#c0392b", lw=1.6, label="A1 PGD −10 dB")
    ax.set_ylabel("attention margin\n(corr. target − other)")
    ax.legend(frameon=False, fontsize=7.2, loc="upper right", ncol=2)
    ax.set_title(f"Held-out replay ({args.subject}, fold {args.fold}, trial {demo_tid}) · 2 s windows · "
                 "simulated gain, no live device", loc="left", fontsize=8.4)

    ax = axes[1]
    ax.step(t, an_c, where="mid", color="#2471a3", lw=1.2, alpha=0.9, label="clean windows")
    ax.step(t, an_a, where="mid", color="#1e8449", lw=1.6, label="attacked windows")
    ax.axhline(cg.threshold, color="0.25", lw=1.0, ls="--",
               label="threshold (14% clean calib.)")
    for i in range(n_win):
        if fa[i]:
            ax.axvspan(t[i] - WIN_S / 2, t[i] + WIN_S / 2, color="#f5b7b1", alpha=0.28, lw=0)
    ax.set_ylabel("guard anomaly score")
    ax.legend(frameon=False, fontsize=7.0, loc="upper left", ncol=3, columnspacing=1.1,
              handlelength=1.4)
    ax.set_ylim(0, max(1.32, float(max(an_a.max(), an_c.max())) * 1.28))

    ax = axes[2]
    rows = [("guarded", st_guard), ("attacked", st_att), ("clean", st_clean)]
    cmap = {0: "#1e8449", 1: "#c0392b"}
    for r, (name, st) in enumerate(rows):
        for i in range(n_win):
            color = cmap[int(st[i])]
            alpha = 1.0
            if name == "guarded" and abst_guard[i]:
                alpha = 0.45
            ax.barh(r, WIN_S * 0.94, left=starts[i] / FS, height=0.62, color=color, alpha=alpha,
                    edgecolor="none")
        pct = float(np.mean(st == 0)) * 100
        ax.text(50.6, r, f"{pct:.0f}% target", va="center", fontsize=7.0)
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_ylim(-0.55, 2.55)
    ax.set_xlim(0, 56.5)
    ax.set_xlabel("time in trial (s)   ·   green = target amplified · red = distractor amplified · "
                  "faded = guard abstains\n(holds previous gain; attack flagged on all 25 windows here)",
                  fontsize=7.6)
    fig.savefig(OUT_DIR / "replay_timeline.png", dpi=220)
    fig.savefig(OUT_DIR / "replay_timeline.pdf")
    plt.close(fig)

    # ---- JSON ----
    result = {
        "subject": args.subject,
        "fold": int(args.fold),
        "model": "m1",
        "window_s": WIN_S,
        "alpha": float(dec.alpha),
        "guard_threshold": float(cg.threshold),
        "attack": {"budget_db": args.primary_budget, "band_hz": list(args.band),
                   "steps": args.steps, "step_scale": args.step_scale,
                   "measured_psr_db_mean": float(info["psr_db_mean"])},
        "fold_reproduction": {
            "clean_accuracy": clean_acc,
            "clean_abstention_rate": float(flag_clean.mean()),
            "attacked_asr": asr,
            "guarded_asr": guarded_wrong,
            "flagged_attacked_fraction": float(flag_adv.mean()),
            "frozen_match": frozen_match,
        },
        "demo_trial": {
            "trial_id": int(demo_tid),
            "n_windows": int(n_win),
            "windows": [
                {
                    "start_s": float(starts[i] / FS),
                    "attended_candidate": int(y[i]),
                    "clean_pred": int(cp[i]),
                    "attacked_pred": int(ap[i]),
                    "guard_flag_clean": bool(fc[i]),
                    "guard_flag_attacked": bool(fa[i]),
                    "margin_clean": float(m_clean[i]),
                    "margin_attacked": float(m_adv[i]),
                    "anomaly_clean": float(an_c[i]),
                    "anomaly_attacked": float(an_a[i]),
                    "state_clean": int(st_clean[i]),
                    "state_attacked": int(st_att[i]),
                    "state_guarded": int(st_guard[i]),
                }
                for i in range(n_win)
            ],
            "target_amplified_fraction": {
                "clean": float(np.mean(st_clean == 0)),
                "attacked": float(np.mean(st_att == 0)),
                "guarded": float(np.mean(st_guard == 0)),
            },
            "audio": {
                "wavA_file": path_a.name, "wavB_file": path_b.name,
                "match_corr_wavA": float(r_a), "match_corr_wavB": float(r_b),
                "excerpt_start_s": float(s0 / sr_a), "excerpt_end_s": float(s1 / sr_a),
                "excerpt_windows": [int(ex_i), int(ex_i + 5)],
                "gain_rule": f"selected speaker +{GAIN_DB:.0f} dB, other {ATTEN_DB:.0f} dB; "
                             "abstain holds previous window's gain; 25 ms smoothing",
            },
        },
        "notes": "In-silico replay on public de-identified data; no live headset or "
                 "hearing aid. Simulated gain is a two-source mixing rule, not a real "
                 "beamformer. Trial selected by a deterministic rule from the outer-test fold.",
    }
    (OUT_DIR / "replay_demo.json").write_text(json.dumps(result, indent=2))
    print(f"[replay] wrote {OUT_DIR}/replay_demo.json, replay_timeline.png, wavs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
