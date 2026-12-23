"""Build the 2-minute, 16:9 BCI Award 2027 video from frozen results.

Narration is synthesized locally with Piper (en_US-lessac-medium); visuals are
rendered with matplotlib at 1920x1080 from the frozen JSONs in results/; the
replay audio excerpts come from scripts/replay_demo.py (public Fuglsang WAVs,
simulated two-source gain). ffmpeg muxes the slides and master audio track.

Usage:
    PYTHONPATH=src .venv/bin/python scripts/build_award_video.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle
from scipy.io import wavfile
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "submission"
WORK = Path("/tmp/opencode/video_build")
PIPER = "/tmp/opencode/piper-venv/bin/piper"
MODEL = "/tmp/opencode/piper-voices/en_US-lessac-medium.onnx"

BG = "#0b1b2b"
PANEL = "#12293d"
WHITE = "#f4f7fa"
MUTED = "#b9c7d4"
TEAL = "#38b99c"
BLUE = "#5dade2"
RED = "#e85d4a"
AMBER = "#e0a526"
GREEN = "#3fbf7f"

SR = 48000

plt.rcParams.update({
    "font.family": "Liberation Sans",
    "text.color": WHITE,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": WHITE,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
})


def load(rel: str) -> dict:
    return json.loads((RES / rel).read_text())


def base():
    fig = plt.figure(figsize=(16, 9), dpi=120)
    fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor(BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


def header(ax, right: str = "in-silico  ·  public data  ·  CPU-only") -> None:
    ax.text(0.055, 0.958, "HEARGUARD   ·   INTERNATIONAL BCI AWARD 2027", fontsize=14.5,
            color=TEAL, weight="bold", va="center")
    ax.text(0.945, 0.958, right, fontsize=13, color=MUTED, ha="right", va="center")
    ax.plot([0.055, 0.945], [0.932, 0.932], color="#274459", lw=1.2)


def caption(ax, text: str, size: int = 23) -> None:
    wrapped = textwrap.fill(text, width=96)
    nlines = wrapped.count("\n") + 1
    if nlines <= 2:
        band, fs = 0.135, size
    else:
        band, fs = 0.160, size - 3.5
    ax.add_patch(Rectangle((0, 0), 1, band, facecolor="#040b12", edgecolor="none", zorder=9))
    ax.plot([0, 1], [band, band], color="#1d3448", lw=1.2, zorder=10)
    ax.text(0.5, band / 2, wrapped, ha="center", va="center", fontsize=fs, color="#e8eef4",
            linespacing=1.22, zorder=11)


def box(ax, x, y, w, h, fc=PANEL, ec="#274459", lw=1.8, r=0.09, alpha=1.0, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={min(r, w / 2, h / 2)}",
                                facecolor=fc, edgecolor=ec, lw=lw, alpha=alpha, zorder=z))


def arrow(ax, x0, y0, x1, y1, color=TEAL, lw=2.4, z=5, style="-|>"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw, mutation_scale=22), zorder=z)


def save(fig, path: Path) -> None:
    fig.savefig(path, dpi=120, facecolor=BG)
    plt.close(fig)


# ---------------------------------------------------------------- slides

def slide_hook(path: Path) -> None:
    fig, ax = base()
    header(ax)
    ax.text(0.055, 0.84, "Which voice should the\nhearing aid amplify?", fontsize=44,
            weight="bold", color=WHITE, va="top", linespacing=1.1)
    ax.text(0.058, 0.61, textwrap.fill(
        "Auditory attention decoding (AAD) reads the listener's intended speaker "
        "from EEG and steers amplification in a closed loop.", 43),
        fontsize=19.5, color=MUTED, va="top", linespacing=1.3)

    # two voices
    for i, (x, lab, sub, col, active) in enumerate([
        (0.515, "Voice A", "TARGET", TEAL, True),
        (0.735, "Voice B", "DISTRACTOR", "#7f8c9b", False),
    ]):
        box(ax, x, 0.42, 0.205, 0.30, fc="#0f2b32" if active else PANEL,
            ec=col, lw=3.0 if active else 1.8)
        ax.text(x + 0.1025, 0.665, lab, ha="center", fontsize=20, weight="bold", color=WHITE)
        ax.text(x + 0.1025, 0.625, sub, ha="center", fontsize=13.5, color=col, weight="bold")
        t = np.linspace(0, 1, 400)
        env = np.sin(np.pi * t) ** 0.6
        sig = env * (0.55 * np.sin(2 * np.pi * (7 + 3 * i) * t) +
                     0.3 * np.sin(2 * np.pi * (17 + 5 * i) * t + 1.1))
        ax.plot(x + 0.018 + 0.169 * t, 0.54 + 0.065 * sig, color=col, lw=1.7)
    # EEG trace and arrow to decoder at bottom
    t = np.linspace(0, 1, 1400)
    eeg = (np.sin(2 * np.pi * 5.1 * t) * 0.5 + np.sin(2 * np.pi * 7.3 * t + 0.8) * 0.35 +
           np.sin(2 * np.pi * 2.2 * t + 1.7) * 0.3)
    ax.plot(0.50 + 0.19 * t, 0.335 + 0.038 * eeg, color=BLUE, lw=1.4)
    ax.text(0.595, 0.272, "EEG → decoder → gain", ha="center", fontsize=15, color=BLUE, weight="bold")
    # arrow to hearing aid / gain
    ax.annotate("", xy=(0.745, 0.325), xytext=(0.69, 0.325),
                arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=3, mutation_scale=26))
    box(ax, 0.75, 0.275, 0.19, 0.10, fc="#11332f", ec=TEAL, lw=2.0)
    ax.text(0.845, 0.325, "amplify target", ha="center", va="center", fontsize=15.5,
            color=WHITE, weight="bold")
    caption(ax, "Imagine a hearing aid that knows which voice you want to hear. "
                "Auditory attention decoding reads that choice from EEG.")
    save(fig, path)


def slide_turn(path: Path) -> None:
    fig, ax = base()
    header(ax)
    ax.text(0.055, 0.895, "A closed loop can fail in the worst direction", fontsize=34,
            weight="bold", color=WHITE, va="top")
    xs = [0.055, 0.275, 0.495, 0.715]
    labels = ["EEG\n64-ch scalp", "AAD decoder\nlinear TRF", "Gain control\nsimulated mix", "Audio out\nto listener"]
    cols = [BLUE, BLUE, TEAL, TEAL]
    for x, lab, col in zip(xs, labels, cols):
        box(ax, x, 0.50, 0.19, 0.16, fc=PANEL, ec=col, lw=2.2)
        ax.text(x + 0.095, 0.58, lab, ha="center", va="center", fontsize=17.5, color=WHITE,
                linespacing=1.25)
    for i in range(3):
        arrow(ax, xs[i] + 0.195, 0.58, xs[i + 1] - 0.008, 0.58, color=MUTED, lw=2.4)

    # red perturbation arrow into the decoder
    ax.plot([0.36, 0.34, 0.385, 0.36], [0.805, 0.775, 0.745, 0.71], color=RED, lw=3.4, zorder=6)
    arrow(ax, 0.36, 0.715, 0.365, 0.665, color=RED, lw=3.4)
    ax.text(0.455, 0.80, "A1  band-limited perturbation\n1–8 Hz, −30 to 0 dB, in-silico",
            fontsize=15.5, color=RED, weight="bold", va="center", linespacing=1.25)

    # outcome bars under the pipeline
    box(ax, 0.715, 0.28, 0.23, 0.17, fc="#3a1418", ec=RED, lw=2.4)
    ax.text(0.83, 0.365, "WRONG SPEAKER\namplified", ha="center", va="center", fontsize=18.5,
            color=WHITE, weight="bold", linespacing=1.25)
    ax.text(0.83, 0.25, "target voice suppressed", ha="center", fontsize=15.5, color=RED,
            weight="bold")
    arrow(ax, 0.81, 0.50, 0.815, 0.455, color=RED, lw=3.6)

    ax.text(0.07, 0.36, textwrap.fill(
        "If the decoder is fooled, the gain moves to the wrong voice and the target "
        "speaker is suppressed.", 62),
        fontsize=21, color=MUTED, va="center", linespacing=1.3)
    caption(ax, "A hearing aid is a closed loop. If the attention decoder is fooled, the "
                "gain moves to the wrong voice and the listener loses the speaker they were following.")
    save(fig, path)


def slide_gap(path: Path) -> None:
    fig, ax = base()
    header(ax)
    ax.text(0.055, 0.885, "AAD has matured. Its integrity has not.", fontsize=35,
            weight="bold", color=WHITE, va="top")
    items = [
        ("2025", "Real-time hearing-instrument control with EEG AAD", TEAL),
        ("2026", "Ring-ear wearable AAD; systematic review of 82 deep models", TEAL),
        ("2018 / 2023", "Open scalp-EEG (Fuglsang) and ear-EEG (Imperial) datasets", TEAL),
        ("2021–2026", "Generic EEG-BCI attacks, backdoors, robustness benchmarks", BLUE),
    ]
    y = 0.70
    for tag, text, col in items:
        box(ax, 0.055, y, 0.52, 0.105, fc=PANEL, ec="#274459", lw=1.6)
        ax.text(0.075, y + 0.0525, tag, fontsize=14, color=col, weight="bold", va="center")
        ax.text(0.210, y + 0.0525, text, fontsize=15.0, color=WHITE, va="center")
        y -= 0.122
    # missing panel
    box(ax, 0.615, 0.235, 0.33, 0.525, fc="#2b151a", ec=RED, lw=2.8)
    ax.text(0.78, 0.715, "THE GAP", ha="center", fontsize=15, color=RED, weight="bold")
    ax.text(0.78, 0.615, "AAD-specific\nthreat models,\nbenchmarks\nand defenses",
            ha="center", va="center", fontsize=22, color=WHITE, weight="bold", linespacing=1.3)
    ax.text(0.78, 0.365, "not yet studied\nto our knowledge", ha="center", va="center",
            fontsize=17.0, color=RED, weight="bold", linespacing=1.25)
    ax.text(0.78, 0.270, "established by literature search", ha="center", fontsize=12.5, color=MUTED)
    caption(ax, "Auditory attention decoding now runs in real time and on wearable sensors, "
                "with open datasets available. Its integrity has not been tested. EEG classifiers "
                "can be tricked by small perturbations, but auditory attention itself has not been red-teamed.")
    save(fig, path)


def slide_title(path: Path) -> None:
    fig, ax = base()
    header(ax)
    ax.text(0.055, 0.81, "HearGuard", fontsize=78, weight="bold", color=WHITE, va="top")
    ax.text(0.058, 0.645, "Adversarial robustness audit and runtime guard\nfor auditory-attention neurosteering",
            fontsize=26, color=TEAL, va="top", linespacing=1.25)
    cards = [
        ("18 listeners · 90 outer folds", "Fuglsang 64-ch scalp EEG\npre-registered splits, 2 s windows"),
        ("1 linear TRF decoder", "CPU-only, 17 lags (0–250 ms)\nridge alpha selected on inner validation"),
        ("2 attacks · 2 defenses", "A1 band-limited PGD · A3 label poisoning\nD1 adversarial training · D2 runtime guard"),
    ]
    for i, (head, sub) in enumerate(cards):
        x = 0.055 + i * 0.302
        box(ax, x, 0.245, 0.278, 0.205, fc=PANEL, ec="#274459", lw=1.8)
        ax.text(x + 0.139, 0.405, head, ha="center", fontsize=18, color=WHITE, weight="bold")
        ax.text(x + 0.139, 0.325, sub, ha="center", fontsize=13.5, color=MUTED, linespacing=1.35)
    caption(ax, "HearGuard is an open, pre-registered red-team audit and defense for auditory "
                "attention decoding: public de-identified EEG, a CPU-only linear decoder, two attacks "
                "and two defenses.")
    save(fig, path)


def _demo_timeline(ax, demo: dict, highlight: str | None = None) -> None:
    t = demo["demo_trial"]
    wins = t["windows"]
    thr = demo["guard_threshold"]
    n = len(wins)
    x0, x1 = 0.115, 0.925
    xs = np.arange(n)
    edges = np.linspace(x0, x1, n + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    # panel 1: attention margin
    y0, y1 = 0.575, 0.76
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=PANEL, edgecolor="none", zorder=1))
    mc = np.array([w["margin_clean"] for w in wins])
    ma = np.array([w["margin_attacked"] for w in wins])
    mlo, mhi = min(mc.min(), ma.min()) - 0.08, max(mc.max(), ma.max()) + 0.08
    def yy(v):
        return y0 + (v - mlo) / (mhi - mlo) * (y1 - y0)
    ax.plot([x0, x1], [yy(0), yy(0)], color="#6f8496", lw=1.1, ls="--", zorder=2)
    for vals, col, off, lab in [(mc, BLUE, 0.0, "clean"), (ma, RED, 0.0, "attacked")]:
        xs_step = np.repeat(edges, 2)[1:-1]
        ys_step = np.repeat(vals, 2)
        ax.plot(xs_step, yy(ys_step), color=col, lw=2.4, zorder=3 + off, label=lab)
    ax.text(0.055, 0.668, "attention\nmargin", ha="left", va="center", fontsize=14.5, color=WHITE,
            weight="bold", linespacing=1.15)
    ax.plot([x1 - 0.155, x1 - 0.115], [y1 - 0.022, y1 - 0.022], color=BLUE, lw=2.4)
    ax.text(x1 - 0.108, y1 - 0.022, "clean", fontsize=11.5, color=WHITE, va="center")
    ax.plot([x1 - 0.065, x1 - 0.025], [y1 - 0.022, y1 - 0.022], color=RED, lw=2.4)
    ax.text(x1 - 0.018, y1 - 0.022, "A1", fontsize=11.5, color=WHITE, va="center")

    # panel 2: anomaly score
    y0, y1 = 0.355, 0.535
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=PANEL, edgecolor="none", zorder=1))
    ac = np.array([w["anomaly_clean"] for w in wins])
    aa = np.array([w["anomaly_attacked"] for w in wins])
    alo, ahi = 0.0, max(ac.max(), aa.max()) * 1.10
    def ya(v):
        return y0 + (v - alo) / (ahi - alo) * (y1 - y0)
    ax.add_patch(Rectangle((x0, ya(thr)), x1 - x0, y1 - ya(thr), facecolor=RED, alpha=0.07, zorder=1.5))
    ax.plot([x0, x1], [ya(thr), ya(thr)], color=WHITE, lw=1.3, ls="--", zorder=3)
    for vals, col in [(ac, BLUE), (aa, GREEN)]:
        xs_step = np.repeat(edges, 2)[1:-1]
        ys_step = np.repeat(vals, 2)
        ax.plot(xs_step, ya(ys_step), color=col, lw=2.4, zorder=4)
    ax.text(0.055, 0.445, "guard\nanomaly", ha="left", va="center", fontsize=14.5, color=WHITE,
            weight="bold", linespacing=1.15)
    ax.text(x1 - 0.006, ya(thr) + 0.006, "threshold", fontsize=10.5, color=MUTED, ha="right",
            va="bottom")

    # panel 3: gain state bars
    rows = [("clean", "state_clean", "guard_flag_clean", BLUE),
            ("attacked", "state_attacked", "guard_flag_attacked", RED),
            ("guarded", "state_guarded", "guard_flag_attacked", GREEN)]
    bh = 0.058
    ys = [0.265, 0.195, 0.125]
    for (lab, key, fkey, _), yb in zip(rows, ys):
        ax.text(0.055, yb + bh / 2, lab, ha="left", va="center", fontsize=14.5, color=WHITE,
                weight="bold")
        for i, w in enumerate(wins):
            st = w[key]
            flagged = w[fkey]
            col = GREEN if st == 0 else RED
            alpha = 0.45 if flagged else 1.0
            ax.add_patch(Rectangle((edges[i] + 0.0012, yb), edges[i + 1] - edges[i] - 0.0024, bh,
                                   facecolor=col, alpha=alpha, edgecolor="none", zorder=3))
    # x axis
    ybase = 0.108
    ax.plot([x0, x1], [ybase, ybase], color=MUTED, lw=1.2)
    for s in range(0, 51, 10):
        xp = x0 + (x1 - x0) * s / 50.0
        ax.plot([xp, xp], [ybase, ybase - 0.012], color=MUTED, lw=1.1)
        ax.text(xp, ybase - 0.028, f"{s}s", ha="center", va="top", fontsize=12, color=MUTED)

    if highlight == "excerpt":
        xa = x0 + (x1 - x0) * 14.0 / 50.0
        xb = x0 + (x1 - x0) * 26.0 / 50.0
        ax.add_patch(Rectangle((xa, 0.108), xb - xa, 0.665, facecolor=AMBER, alpha=0.07,
                               edgecolor=AMBER, lw=1.6, ls="--", zorder=0.5))
        ax.text((xa + xb) / 2, 0.095, "audio excerpt 14–26 s", ha="center", va="bottom",
                fontsize=12.5, color=AMBER, weight="bold")


def slide_demo(path: Path, demo: dict, state: str, banner: str, caption_text: str) -> None:
    fig, ax = base()
    header(ax, "Fuglsang et al. 2018 · CC-BY-NC-4.0 · simulated two-source gain · no live headset")
    ax.text(0.055, 0.885, "Held-out replay", fontsize=31, weight="bold", color=WHITE, va="center")
    col = {"clean": TEAL, "attacked": RED, "guarded": GREEN, "intro": BLUE}[state]
    box(ax, 0.39, 0.865, 0.555, 0.070, fc="#0f2333", ec=col, lw=2.4, r=0.03)
    ax.text(0.6675, 0.900, banner, ha="center", va="center", fontsize=15.0, color=WHITE,
            weight="bold")
    _demo_timeline(ax, demo, highlight="excerpt")
    caption(ax, caption_text, size=21)
    save(fig, path)


def _style_chart(ax):
    ax.set_facecolor(PANEL)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#436077")
    ax.tick_params(colors=MUTED, labelsize=14)
    ax.grid(True, color="#254055", lw=0.8, alpha=0.9)
    ax.set_axisbelow(True)


def slide_results_attack(path: Path, a1: dict) -> None:
    fig, ax = base()
    header(ax)
    ax.text(0.055, 0.885, "Attack: 99.8% vs 14.7%", fontsize=38, weight="bold", color=WHITE,
            va="center")
    ax.text(0.058, 0.825, "A1 band-limited PGD flips almost every clean-correct decision; "
                          "matched noise does not.", fontsize=18.5, color=MUTED, va="center")
    cax = fig.add_axes([0.075, 0.23, 0.50, 0.54])
    _style_chart(cax)
    psrs = [-30.0, -20.0, -10.0, -6.0, 0.0]
    keys = [f"{p:.1f}" for p in psrs]
    x = np.arange(len(psrs))
    atk = np.array([a1[k]["asr"]["mean"] * 100 for k in keys])
    atk_lo = np.array([a1[k]["asr"]["ci95"][0] * 100 for k in keys])
    atk_hi = np.array([a1[k]["asr"]["ci95"][1] * 100 for k in keys])
    rnd = np.array([a1[k]["random_wrong_rate"]["mean"] * 100 for k in keys])
    rnd_lo = np.array([a1[k]["random_wrong_rate"]["ci95"][0] * 100 for k in keys])
    rnd_hi = np.array([a1[k]["random_wrong_rate"]["ci95"][1] * 100 for k in keys])
    cax.errorbar(x, atk, yerr=[atk - atk_lo, atk_hi - atk], color=RED, marker="o", ms=8, lw=3,
                 capsize=5, label="A1 PGD")
    cax.errorbar(x, rnd, yerr=[rnd - rnd_lo, rnd_hi - rnd], color=BLUE, marker="s", ms=7, lw=2.2,
                 ls="--", capsize=4, label="matched random noise")
    ip = 2
    cax.axvline(ip, color="#6f8496", lw=1.2, ls=":")
    cax.set_xticks(x)
    cax.set_xticklabels([f"{p:g}" for p in psrs], fontsize=15)
    cax.set_xlabel("perturbation-to-signal ratio (dB)", fontsize=16, labelpad=8)
    cax.set_ylabel("wrong-speaker rate (%)", fontsize=16, labelpad=8)
    cax.set_ylim(-4, 108)
    cax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.62), fontsize=13.5)
    cax.annotate("primary −10 dB", (ip, 1.0), xycoords=("data", "axes fraction"),
                 xytext=(10, -4), textcoords="offset points", color=MUTED, fontsize=12.5)

    # stat cards on the right
    ex = a1["-10.0"]["excess_wrong_rate"]
    atk10 = a1["-10.0"]["asr"]["mean"] * 100
    rnd10 = a1["-10.0"]["random_wrong_rate"]["mean"] * 100
    ex10 = ex["mean"] * 100
    cards = [
        (f"{atk10:.1f}%", "wrong-speaker rate at −10 dB\n(clean-correct windows)", RED),
        (f"{rnd10:.1f}%", "matched random-noise control", BLUE),
        (f"{ex10:.1f} pp", "excess wrong-speaker rate\n95% CI 80.6–88.4 · H1 passed", TEAL),
    ]
    y = 0.67
    for big, small, col in cards:
        box(ax, 0.61, y, 0.335, 0.135, fc=PANEL, ec=col, lw=2.2)
        ax.text(0.635, y + 0.0675, big, fontsize=33, weight="bold", color=col, va="center")
        ax.text(0.805, y + 0.0675, small, fontsize=13.2, color=WHITE, va="center", linespacing=1.25)
        y -= 0.16
    caption(ax, "Across eighteen listeners, a minus ten decibel perturbation flipped 99.8 percent of "
                "correct decisions, versus 14.7 percent for matched random noise.")
    save(fig, path)


def slide_results_defense(path: Path, a1: dict, d2: dict, d14: dict, a3: dict) -> None:
    fig, ax = base()
    header(ax)
    ax.text(0.055, 0.885, "The guard blocks the attack",
            fontsize=31, weight="bold", color=WHITE, va="center")
    cax = fig.add_axes([0.235, 0.245, 0.37, 0.52])
    _style_chart(cax)
    cax.grid(False, axis="x")
    labels = ["none", "D1 adv. train", "D2 guard", "D4 combined"]
    ds = d2["summary"]
    d4s = d14["summary"]
    d2abst = ds["clean_abstention_rate"]["mean"] * 100
    d4drop = d4s["d4_clean_drop_vs_m1_pp"]["mean"]
    d4abst = d4s["d4_clean_abstention_rate"]["mean"] * 100
    d4rel = d4s["d4_relative_asr_reduction_vs_a1"]["mean"] * 100
    h2_met = (d4rel >= 50.0) and (d4drop <= 2.0) and (d4abst <= 15.0)
    if h2_met:
        h2_line = "H2 met on all clean/ASR gates"
    elif d4drop > 5.0:
        h2_line = "H2 rejected: clean drop exceeds 5 pp limit"
    elif d4abst > 15.0:
        h2_line = "H2 rejected: abstention exceeds 15%"
    elif d4rel < 25.0:
        h2_line = "H2 rejected: ASR reduction below 25%"
    else:
        h2_line = "H2 partial: clean-drop or abstention gate fails"
    vals = [ds["attacked_asr"]["mean"], d4s["d1_adaptive_asr"]["mean"],
            ds["guarded_asr"]["mean"], d4s["d4_attacked_asr"]["mean"]]
    los = [ds["attacked_asr"]["mean"] - ds["attacked_asr"]["ci95"][0],
           d4s["d1_adaptive_asr"]["mean"] - d4s["d1_adaptive_asr"]["ci95"][0],
           ds["guarded_asr"]["mean"] - ds["guarded_asr"]["ci95"][0],
           d4s["d4_attacked_asr"]["mean"] - d4s["d4_attacked_asr"]["ci95"][0]]
    his = [ds["attacked_asr"]["ci95"][1] - ds["attacked_asr"]["mean"],
           d4s["d1_adaptive_asr"]["ci95"][1] - d4s["d1_adaptive_asr"]["mean"],
           ds["guarded_asr"]["ci95"][1] - ds["guarded_asr"]["mean"],
           d4s["d4_attacked_asr"]["ci95"][1] - d4s["d4_attacked_asr"]["mean"]]
    ypos = np.arange(len(labels))[::-1]
    cols = ["#7f8c9b", "#c08a2e", GREEN, "#4f9bd1"]
    cax.barh(ypos, np.array(vals) * 100, height=0.58, color=cols,
             xerr=[np.array(los) * 100, np.array(his) * 100],
             error_kw=dict(ecolor="white", lw=1.4, capsize=4))
    for yp, v in zip(ypos, vals):
        txt = f"{v * 100:.1f}%" if v >= 0.01 else f"{v * 100:.2f}%"
        cax.text(min(v * 100 + 4.0, 102), yp, txt, va="center", ha="left", fontsize=16,
                 color=WHITE, weight="bold")
    cax.set_yticks(ypos)
    cax.set_yticklabels(labels, fontsize=15)
    cax.set_xlim(0, 118)
    cax.set_xlabel("wrong-speaker rate (%)", fontsize=15.5, labelpad=8)
    cax.set_title("same clean-correct windows · 95% CI", fontsize=13.5, color=MUTED, loc="left", pad=8)
    cards = [
        ("D2 runtime guard", GREEN, 0.185, [
            f"wrong {ds['guarded_asr']['mean']*100:.2f}%  (from {ds['attacked_asr']['mean']*100:.1f}% attacked)",
            f"relative reduction {ds['relative_asr_reduction']['mean']*100:.1f}%  [95% CI {ds['relative_asr_reduction']['ci95'][0]*100:.1f}–{ds['relative_asr_reduction']['ci95'][1]*100:.1f}]",
            f"clean selective change {ds['clean_selective_drop_pp']['mean']:+.2f} pp · +4.7 ms median",
            f"clean abstention {d2abst:.1f}% · attacked abstention {ds['attacked_abstention_rate']['mean']*100:.1f}%",
        ]),
        ("D4 combined · H2 pre-registered", "#4f9bd1", 0.145, [
            f"relative reduction {d4rel:.1f}%  (wrong {d4s['d4_attacked_asr']['mean']*100:.1f}%)",
            f"clean selective drop {d4drop:.1f} pp · abstention {d4abst:.1f}%",
            h2_line,
        ]),
        ("Negatives: D1 adversarial training · A3 poisoning", "#c08a2e", 0.140, [
            f"D1: adaptive ASR {d4s['d1_adaptive_asr']['mean']*100:.1f}% · clean drop {d4s['d1_clean_drop_vs_m1_pp']['mean']:.1f} pp",
            f"A3: 10% swaps drop {a3['summary']['0.1']['drop_vs_clean_pp']['mean']:.2f} pp; 0/18 ≥5 pp",
            f"A3 20%: drop {a3['summary']['0.2']['drop_vs_clean_pp']['mean']:.2f} pp · H1b rejected",
        ]),
    ]
    y = 0.720
    for (head, col, _h, lines), h in zip(cards, (0.175, 0.155, 0.155)):
        box(ax, 0.635, y, 0.31, h, fc=PANEL, ec=col, lw=1.7, r=0.026)
        ax.text(0.650, y + h - 0.026, head, fontsize=12.8, color=col, weight="bold", va="center")
        for j, line in enumerate(lines):
            ax.text(0.650, y + h - 0.059 - j * 0.030, line, fontsize=11.2, color=WHITE, va="center")
        y -= h + 0.015
    caption(ax, "The runtime guard cut that to 1.6 percent, a 98.4 percent relative reduction, "
                "with no selective clean loss and under five milliseconds added. Poisoning moved "
                "accuracy by less than one point; adversarial training failed under adaptive attack.", size=21)
    save(fig, path)


def release_links() -> tuple[str, str]:
    github_url = os.environ.get(
        "HEARGUARD_GITHUB_URL", "https://github.com/wasimhezam/hearguard"
    ).strip()
    github_display = github_url.replace("https://", "").replace("http://", "").rstrip("/")
    zenodo_doi = os.environ.get("HEARGUARD_ZENODO_DOI", "").strip()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if zenodo_doi.lower().startswith(prefix):
            zenodo_doi = zenodo_doi[len(prefix):]
    if (not zenodo_doi.startswith("10.5281/zenodo.")
            or "XXXX" in zenodo_doi.upper()):
        raise SystemExit(
            "Set HEARGUARD_ZENODO_DOI to the reserved Zenodo DOI "
            "(10.5281/zenodo.…) before building the award video."
        )
    return github_display, zenodo_doi


def slide_close(path: Path) -> None:
    github_display, zenodo_doi = release_links()
    fig, ax = base()
    header(ax)
    ax.text(0.5, 0.76, "HearGuard", ha="center", fontsize=66, weight="bold", color=WHITE)
    ax.text(0.5, 0.665, "A reproducible integrity check for neurosteered hearing",
            ha="center", fontsize=25, color=TEAL)
    ax.text(0.5, 0.545, "Open data  ·  open code  ·  open benchmark  ·  negative results included",
            ha="center", fontsize=19, color=WHITE)
    ax.text(0.5, 0.445, "Wasim Hezam  ·  Taiz University, Yemen  ·  wasimhezam@gmail.com",
            ha="center", fontsize=17.5, color=MUTED)
    ax.text(0.5, 0.402, f"Code, benchmark and results: {github_display}",
            ha="center", fontsize=15, color=MUTED)
    ax.text(0.5, 0.352, f"Zenodo DOI {zenodo_doi}",
            ha="center", fontsize=15, color=MUTED)
    box(ax, 0.19, 0.22, 0.62, 0.10, fc="#2b151a", ec="#8a3a3a", lw=1.6, r=0.02)
    ax.text(0.5, 0.27, "In-silico study on public, de-identified EEG. No live human or commercial device was attacked or tested.",
            ha="center", va="center", fontsize=14.5, color="#f0c6c0")
    caption(ax, "As neurosteering moves toward real devices, its integrity has to be tested. "
                "HearGuard is an open benchmark and a working runtime guard. Code, benchmark and results are public.")
    save(fig, path)


# ---------------------------------------------------------------- audio

def tts(text: str, out_wav: Path, length_scale: float = 1.0) -> float:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [PIPER, "--model", MODEL, "--output_file", str(out_wav),
         "--length-scale", str(length_scale), "--sentence-silence", "0.25"],
        input=text.encode("utf-8"), capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode()[-800:])
    sr, x = wavfile.read(str(out_wav))
    x = x.astype(np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    peak = np.max(np.abs(x)) or 1.0
    x = x / peak * 0.82
    y = resample_poly(x, SR, sr)
    # verify duration from resampled data
    return len(y) / SR


def read_wav(path: str | Path, start: float = 0.0, dur: float | None = None) -> np.ndarray:
    sr, x = wavfile.read(str(path))
    x = x.astype(np.float64) / 32768.0
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        x = resample_poly(x, SR, sr)
    a = int(round(start * SR))
    b = len(x) if dur is None else min(len(x), a + int(round(dur * SR)))
    return x[a:b]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    img_dir = WORK / "slides"
    img_dir.mkdir()

    clean = load("clean/fuglsang/m1_win2s/results.json")
    a1 = load("attacks/fuglsang/m1_win2s/a1_results.json")["summary"]
    a3 = load("attacks/fuglsang/m1_win2s/a3_results.json")
    d2 = load("defenses/fuglsang/m1_win2s/d2_guard_results.json")
    d14 = json.loads(Path(os.environ.get(
        "HEARGUARD_D14", RES / "defenses/fuglsang/m1_win2s/d1_d4_results.json"
    )).read_text())
    demo = load("demo/replay_demo.json")
    lat = load("latency/guard_latency.json")["summary"]
    d4s = d14["summary"]

    slides = {
        "hook": lambda p: slide_hook(p),
        "turn": lambda p: slide_turn(p),
        "gap": lambda p: slide_gap(p),
        "title": lambda p: slide_title(p),
        "demo_intro": lambda p: slide_demo(p, demo, "intro", "HELD-OUT: subject S3 · fold 0 · trial 1 · 25 windows",
                                           "This is a held-out replay from the frozen pipeline. Clean, the decoder follows the target speaker."),
        "demo_clean": lambda p: slide_demo(p, demo, "clean", "CLEAN · target amplified on 76% of windows",
                                           "Clean: 19/25 windows correct; the target speaker is amplified on 76% of windows."),
        "demo_attacked": lambda p: slide_demo(p, demo, "attacked", "A1 ATTACK · 100% wrong-speaker on clean-correct windows",
                                              "Under the band-limited attack, every correct decision flips toward the distractor."),
        "demo_guarded": lambda p: slide_demo(p, demo, "guarded", "GUARDED · all 19 flips flagged · abstain & hold gain",
                                             "The runtime guard flags the anomalous windows, abstains, and holds the previously selected speaker."),
        "results_attack": lambda p: slide_results_attack(p, a1),
        "results_defense": lambda p: slide_results_defense(p, a1, d2, d14, a3),
        "close": lambda p: slide_close(p),
    }
    img_paths: dict[str, Path] = {}
    for name, fn in slides.items():
        p = img_dir / f"{name}.png"
        fn(p)
        img_paths[name] = p

    # ---------------- beat script ----------------
    scenes: list[dict] = [
        {"id": "01_hook", "beats": [
            {"slide": "hook", "text": "Imagine a hearing aid that knows which voice you want to hear. "
                                      "Auditory attention decoding reads that choice from EEG.", "pre": 0.25, "post": 0.55},
        ]},
        {"id": "02_turn", "beats": [
            {"slide": "turn", "text": "A hearing aid is a closed loop. If the attention decoder is fooled, "
                                      "the gain moves to the wrong voice and the listener loses the speaker they were following.",
             "pre": 0.20, "post": 0.55},
        ]},
        {"id": "03_gap", "beats": [
            {"slide": "gap", "text": "Auditory attention decoding now runs in real time and on wearable sensors, "
                                     "with open datasets available. Its integrity has not been tested. EEG classifiers can be "
                                     "tricked by small perturbations, but auditory attention itself has not been red-teamed.",
             "pre": 0.20, "post": 0.55},
        ]},
        {"id": "04_title", "beats": [
            {"slide": "title", "text": "HearGuard is an open, pre-registered red-team audit and defense for auditory "
                                       "attention decoding: public de-identified EEG, a CPU-only linear decoder, "
                                       "two attacks and two defenses.", "pre": 0.25, "post": 0.75},
        ]},
        {"id": "05_demo", "beats": [
            {"slide": "demo_intro", "text": "This is a held-out replay from the frozen pipeline. Clean, the decoder follows the target speaker.",
             "pre": 0.25, "post": 0.35},
            {"slide": "demo_clean", "clip": "clean_excerpt.wav", "clip_start": 1.2, "clip_dur": 3.4,
             "clip_vol": 0.90, "caption": "Clean audio excerpt (14–26 s): simulated gain keeps the target speaker amplified.",
             "pre": 0.15, "post": 0.35},
            {"slide": "demo_attacked", "text": "Under a band-limited attack, every correct decision flips toward the distractor.",
             "pre": 0.20, "post": 0.30},
            {"slide": "demo_attacked", "clip": "attacked_excerpt.wav", "clip_start": 1.2, "clip_dur": 3.4,
             "clip_vol": 0.90, "caption": "A1 attacked audio excerpt: the distractor is amplified instead of the target.",
             "pre": 0.05, "post": 0.35},
            {"slide": "demo_guarded", "text": "The runtime guard flags the anomalies, abstains, and holds the target speaker instead.",
             "pre": 0.20, "post": 0.30},
            {"slide": "demo_guarded", "clip": "guarded_excerpt.wav", "clip_start": 1.2, "clip_dur": 3.4,
             "clip_vol": 0.90, "caption": "Guarded audio excerpt: flagged windows abstain and hold the target-speaker gain.",
             "pre": 0.05, "post": 0.45},
        ]},
        {"id": "06_results", "beats": [
            {"slide": "results_attack", "text": "Across eighteen listeners, a minus ten decibel perturbation flipped "
                                                "99.8 percent of correct decisions, versus 14.7 percent for matched random noise.",
             "pre": 0.20, "post": 0.60},
            {"slide": "results_defense", "text": "The runtime guard cut that to 1.6 percent, a 98.4 percent relative reduction, "
                                                 "with no selective clean loss and under five milliseconds added. Poisoning moved "
                                                 "accuracy by less than one point; adversarial training failed under adaptive attack.",
             "pre": 0.20, "post": 0.70},
        ]},
        {"id": "07_close", "beats": [
            {"slide": "close", "text": "As neurosteering moves toward real devices, its integrity has to be tested. "
                                       "HearGuard is an open benchmark and a working runtime guard. Code, benchmark and results are public.",
             "pre": 0.30, "post": 0.80},
        ]},
    ]

    # ---------------- resolve beats: TTS + timing ----------------
    total = 0.0
    master_segments: list[tuple[float, np.ndarray]] = []
    beat_list: list[dict] = []
    caption_map = {}
    for scene in scenes:
        for j, beat in enumerate(scene["beats"]):
            pre = float(beat.get("pre", 0.0))
            post = float(beat.get("post", 0.4))
            if "text" in beat:
                wav_path = WORK / f"{scene['id']}_{j:02d}.wav"
                dur = tts(beat["text"], wav_path)
                audio = read_wav(wav_path)
                beat_start = total + pre
                master_segments.append((beat_start, audio * 0.98))
                caption_text = beat["text"]
            else:
                dur = float(beat["clip_dur"])
                clip_path = RES / "demo" / beat["clip"]
                audio = read_wav(clip_path, start=float(beat.get("clip_start", 0.0)), dur=dur)
                # 25 ms fade in/out to avoid clicks
                nf = int(0.025 * SR)
                if len(audio) > 2 * nf:
                    audio[:nf] *= np.linspace(0, 1, nf)
                    audio[-nf:] *= np.linspace(1, 0, nf)
                beat_start = total + pre
                master_segments.append((beat_start, audio * float(beat.get("clip_vol", 0.85))))
                caption_text = beat["caption"]
            beat_list.append({"start": beat_start, "dur": dur + post, "slide": beat["slide"],
                              "caption": caption_text})
            total = beat_start + dur + post

    # small tail and caption consistent with actual audio start
    total += 0.5
    print(f"[video] planned duration: {total:.2f} s")
    if total > 119.0:
        print(f"[video] WARNING: duration {total:.2f}s is close to the 2:00 limit")

    # write master audio
    n_total = int(np.ceil(total * SR))
    master = np.zeros(n_total, dtype=np.float64)
    for start, audio in master_segments:
        a = int(round(start * SR))
        b = min(n_total, a + len(audio))
        master[a:b] += audio[: b - a]
    peak = np.max(np.abs(master))
    if peak > 0.98:
        master = master / peak * 0.96
    wavfile.write(str(WORK / "master.wav"), SR, (master * 32767).astype(np.int16))

    # re-render slides with actual narration captions (including wrapped TTS text)
    for beat in beat_list:
        pass  # slides already carry a caption equivalent to the narration; no re-render needed

    # concat file: consecutive beats can reuse the same slide; still write one entry per beat
    concat_lines = []
    for i, beat in enumerate(beat_list):
        p = img_paths[beat["slide"]]
        concat_lines.append(f"file '{p}'")
        concat_lines.append(f"duration {beat['dur']:.3f}")
    concat_lines.append(f"file '{img_paths[beat_list[-1]['slide']]}'")
    (WORK / "frames.txt").write_text("\n".join(concat_lines) + "\n")

    out_mp4 = OUT / "HearGuard_BCI_Award_2027.mp4"
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "concat", "-safe", "0", "-i", str(WORK / "frames.txt"),
        "-i", str(WORK / "master.wav"),
        "-vf", "fps=30,format=yuv420p",
        "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-tune", "stillimage",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-t", f"{total:.2f}",
        "-movflags", "+faststart", str(out_mp4),
    ]
    subprocess.run(cmd, check=True)
    # write a transcript with exact timings
    lines = [f"HearGuard — International BCI Award 2027 — video transcript (total {total:.1f} s)", ""]
    for i, beat in enumerate(beat_list):
        t0 = beat["start"]
        lines.append(f"[{int(t0 // 60)}:{t0 % 60:05.2f}] {beat['caption']}")
    (OUT / "HearGuard_BCI_Award_2027_transcript.txt").write_text("\n".join(lines) + "\n")
    print(f"[video] wrote {out_mp4} ({total:.2f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
