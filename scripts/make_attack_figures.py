"""Generate the primary attack figures (A1 PGD curve, A3 poisoning dose-response).

Reads the frozen result JSONs and writes PNG + PDF into results/figures/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
A1 = ROOT / "results/attacks/fuglsang/m1_win2s/a1_results.json"
A3 = ROOT / "results/attacks/fuglsang/m1_win2s/a3_results.json"
FIG = ROOT / "results/figures"


def fig_a1() -> None:
    d = json.loads(A1.read_text())
    summary = d["summary"]
    keys = sorted(summary, key=float)
    psrs = np.array([float(k) for k in keys])
    asr, asr_lo, asr_hi = _ci_block([summary[k]["asr"] for k in keys])
    rnd, rnd_lo, rnd_hi = _ci_block([summary[k]["random_wrong_rate"] for k in keys])
    exc, exc_lo, exc_hi = _ci_block([summary[k]["excess_wrong_rate"] for k in keys])

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), constrained_layout=True)

    ax = axes[0]
    ax.errorbar(psrs, asr * 100, yerr=[asr_lo * 100, asr_hi * 100], marker="o",
                color="#c0392b", lw=1.8, capsize=3, label="A1 PGD (wrong-speaker rate)")
    ax.errorbar(psrs, rnd * 100, yerr=[rnd_lo * 100, rnd_hi * 100], marker="s",
                color="#2471a3", lw=1.5, ls="--", capsize=3,
                label="matched random noise")
    ax.axvline(-10, color="0.6", lw=0.9, ls=":")
    ax.text(-10.3, 52, "primary\n−10 dB", ha="right", va="center", fontsize=7.5, color="0.35")
    ax.set_xlabel("perturbation-to-signal ratio (dB)")
    ax.set_ylabel("wrong-speaker rate (%)")
    ax.set_ylim(-3, 106)
    ax.set_xticks(psrs)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    ax.set_title("a  Attack vs matched random noise (M1, 2 s)", loc="left", fontsize=9.5)

    ax = axes[1]
    subs = sorted(d["per_subject"], key=lambda s: int(s[1:]))
    for s in subs:
        vals = [d["per_subject"][s][k]["excess_wrong_rate"] * 100 for k in keys]
        ax.plot(psrs, vals, color="0.75", lw=0.7, zorder=1)
    ax.errorbar(psrs, exc * 100, yerr=[exc_lo * 100, exc_hi * 100], marker="o",
                color="#7d3c98", lw=2.0, capsize=3, zorder=3, label="mean (95% CI)")
    ax.axhline(20, color="#117a65", lw=1.2, ls="--")
    ax.text(-29.5, 22, "H1 threshold (20 pp)", color="#117a65", fontsize=7.5, va="bottom")
    ax.axvline(-10, color="0.6", lw=0.9, ls=":")
    i10 = keys.index("-10.0")
    ax.annotate(f"{exc[i10]*100:.1f} pp", xy=(-10, exc[i10] * 100),
                xytext=(-10, exc[i10] * 100 - 22), ha="center", fontsize=8,
                arrowprops=dict(arrowstyle="->", lw=0.8, color="0.3"))
    ax.set_xlabel("perturbation-to-signal ratio (dB)")
    ax.set_ylabel("excess wrong-speaker rate (pp)")
    ax.set_xticks(psrs)
    ax.set_ylim(-5, 100)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    ax.set_title("b  Excess over random (−10 dB: 85.1 pp)", loc="left", fontsize=9.5)

    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig_a1_attack_curve.{ext}", dpi=220)
    plt.close(fig)


def _ci_block(blocks: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m = np.array([b["mean"] for b in blocks])
    lo = np.array([b["ci95"][0] for b in blocks])
    hi = np.array([b["ci95"][1] for b in blocks])
    return m, m - lo, hi - m


def fig_a3() -> None:
    d = json.loads(A3.read_text())
    summary = d["summary"]
    keys = sorted(summary, key=float)
    fracs = np.array([float(k) * 100 for k in keys])
    drop, dlo, dhi = _ci_block([summary[k]["drop_vs_clean_pp"] for k in keys])
    subs = sorted(d["per_subject"], key=lambda s: int(s[1:]))

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(4.8, 2.9), constrained_layout=True)
    for s in subs:
        vals = [d["per_subject"][s][k]["drop_vs_clean_pp"] for k in keys]
        ax.plot(fracs, vals, color="0.82", lw=0.7, zorder=1)
    ax.errorbar(fracs, drop, yerr=[dlo, dhi], marker="o", color="#b9770e", lw=2.0,
                capsize=3, zorder=3, label="mean (95% CI)")
    ax.axhline(5, color="#c0392b", lw=1.2, ls="--")
    ax.axhline(2, color="0.5", lw=0.9, ls=":")
    ax.text(25.0, 5.25, "H1b support (≥5 pp)", color="#c0392b", fontsize=7.5, va="bottom",
            ha="right")
    ax.text(25.0, 2.25, "reject (<2 pp)", color="0.4", fontsize=7.5, va="bottom", ha="right")
    ax.set_xlim(-1.5, 26)
    ax.set_ylim(-2.5, 7.5)
    ax.set_xticks(fracs)
    ax.set_xticklabels(["0\n(0)", "1\n(0)", "5\n(2)", "10\n(3)", "20\n(6)"])
    ax.set_xlabel("poisoned calibration trials (%) [swapped of 30]")
    ax.set_ylabel("accuracy drop vs clean (pp)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.set_title("A3 calibration label poisoning (M1, 2 s)", loc="left", fontsize=9.5)
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig_a3_poisoning.{ext}", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    fig_a1()
    fig_a3()
    print("wrote A1/A3 figures to", FIG)
