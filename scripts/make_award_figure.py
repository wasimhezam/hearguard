"""Publication figure for the BCI Award PDF (3 panels, frozen confirmatory JSONs).

Panel a: A1 PGD wrong-speaker rate vs matched random noise across PSR budgets.
Panel b: wrong-speaker rate after each defense (D1 adversarial training, D2 guard,
         D4 combined) on the same clean-correct windows.
Panel c: the two pre-registered D4/H2 clean-data gates (selective drop <= 2 pp and
         abstention <= 15%) with D1, D2 and D4 shown for context.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
A1 = ROOT / "results/attacks/fuglsang/m1_win2s/a1_results.json"
D2 = ROOT / "results/defenses/fuglsang/m1_win2s/d2_guard_results.json"
D14 = Path(os.environ.get(
    "HEARGUARD_D14",
    ROOT / "results/defenses/fuglsang/m1_win2s/d1_d4_results.json",
))
OUT = ROOT / "results/figures"


def main() -> int:
    if not D14.exists():
        print("D1/D4 merged results not available yet; skipping award figure")
        return 0
    a1 = json.loads(A1.read_text())["summary"]
    d2 = json.loads(D2.read_text())["summary"]
    d14 = json.loads(D14.read_text())["summary"]

    plt.rcParams.update({
        "font.size": 7.8,
        "axes.titlesize": 8.2,
        "axes.labelsize": 7.8,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 7.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "errorbar.capsize": 2.2,
    })
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.35), constrained_layout=True)

    # ---------------- panel a ----------------
    ax = axes[0]
    psrs = [-30.0, -20.0, -10.0, -6.0, 0.0]
    keys = [f"{p:.1f}" for p in psrs]
    xpos = np.arange(len(psrs))
    atk = np.array([a1[k]["asr"]["mean"] * 100 for k in keys])
    atk_lo = np.array([a1[k]["asr"]["ci95"][0] * 100 for k in keys])
    atk_hi = np.array([a1[k]["asr"]["ci95"][1] * 100 for k in keys])
    rnd = np.array([a1[k]["random_wrong_rate"]["mean"] * 100 for k in keys])
    rnd_lo = np.array([a1[k]["random_wrong_rate"]["ci95"][0] * 100 for k in keys])
    rnd_hi = np.array([a1[k]["random_wrong_rate"]["ci95"][1] * 100 for k in keys])
    ax.errorbar(xpos, atk, yerr=[atk - atk_lo, atk_hi - atk], color="#c0392b", marker="o",
                ms=4, lw=1.5, label="A1 PGD")
    ax.errorbar(xpos, rnd, yerr=[rnd - rnd_lo, rnd_hi - rnd], color="#2471a3", marker="s",
                ms=3.6, lw=1.3, ls="--", label="matched random noise")
    ip = psrs.index(-10.0)
    ax.axvline(ip, color="0.55", lw=0.8, ls=":")
    ax.annotate(f"{atk[ip]:.1f}%", (ip, atk[ip]), xytext=(-2, -10), textcoords="offset points",
                ha="right", fontsize=7.0, color="#c0392b")
    ax.annotate(f"{rnd[ip]:.1f}%", (ip, rnd[ip]), xytext=(4, 6), textcoords="offset points",
                ha="left", fontsize=7.0, color="#2471a3")
    ax.set_xticks(xpos, [f"{p:g}" for p in psrs])
    ax.set_xlabel("perturbation-to-signal ratio (dB)")
    ax.set_ylabel("wrong-speaker rate (%)")
    ax.set_ylim(-3, 108)
    ax.set_title("a  A1 evasive PGD vs random noise", loc="left")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.55))

    # ---------------- panel b ----------------
    ax = axes[1]
    labels = ["none", "D1", "D2", "D4"]
    vals = [
        d2["attacked_asr"]["mean"] * 100,
        d14["d1_adaptive_asr"]["mean"] * 100,
        d2["guarded_asr"]["mean"] * 100,
        d14["d4_attacked_asr"]["mean"] * 100,
    ]
    errs_lo = [
        (d2["attacked_asr"]["mean"] - d2["attacked_asr"]["ci95"][0]) * 100,
        (d14["d1_adaptive_asr"]["mean"] - d14["d1_adaptive_asr"]["ci95"][0]) * 100,
        (d2["guarded_asr"]["mean"] - d2["guarded_asr"]["ci95"][0]) * 100,
        (d14["d4_attacked_asr"]["mean"] - d14["d4_attacked_asr"]["ci95"][0]) * 100,
    ]
    errs_hi = [
        (d2["attacked_asr"]["ci95"][1] - d2["attacked_asr"]["mean"]) * 100,
        (d14["d1_adaptive_asr"]["ci95"][1] - d14["d1_adaptive_asr"]["mean"]) * 100,
        (d2["guarded_asr"]["ci95"][1] - d2["guarded_asr"]["mean"]) * 100,
        (d14["d4_attacked_asr"]["ci95"][1] - d14["d4_attacked_asr"]["mean"]) * 100,
    ]
    colors = ["#7f8c8d", "#b9770e", "#1e8449", "#2874a6"]
    xb = np.arange(len(labels))
    ax.bar(xb, vals, color=colors, width=0.66)
    ax.errorbar(xb, vals, yerr=[errs_lo, errs_hi], fmt="none", ecolor="black", lw=0.9)
    for xi, v, hi in zip(xb, vals, errs_hi):
        ax.text(xi, min(v + hi + 4.5, 103), f"{v:.1f}%" if v >= 1 else f"{v:.2f}%",
                ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(xb, labels)
    ax.set_ylim(0, 114)
    ax.set_ylabel("wrong-speaker rate (%)")
    ax.set_title("b  Attack after each defense", loc="left")

    # ---------------- panel c ----------------
    ax = axes[2]
    abst = np.array([
        0.0,
        d2["clean_abstention_rate"]["mean"] * 100,
        d14["d4_clean_abstention_rate"]["mean"] * 100,
    ])
    drop = np.array([
        d14["d1_clean_drop_vs_m1_pp"]["mean"],
        d2["clean_selective_drop_pp"]["mean"],
        d14["d4_clean_drop_vs_m1_pp"]["mean"],
    ])
    drop_lo = np.array([
        d14["d1_clean_drop_vs_m1_pp"]["ci95"][0],
        d2["clean_selective_drop_pp"]["ci95"][0],
        d14["d4_clean_drop_vs_m1_pp"]["ci95"][0],
    ])
    drop_hi = np.array([
        d14["d1_clean_drop_vs_m1_pp"]["ci95"][1],
        d2["clean_selective_drop_pp"]["ci95"][1],
        d14["d4_clean_drop_vs_m1_pp"]["ci95"][1],
    ])
    xmax = max(18.0, float(abst.max()) + 3.0)
    ymin = min(-1.5, float(drop_lo.min()) - 0.8)
    ymax = max(8.0, float(drop_hi.max()) + 1.6)
    ax.add_patch(Rectangle((0, ymin), 15.0, 2.0 - ymin, color="#1e8449", alpha=0.10, lw=0))
    ax.axvline(15.0, color="#1e8449", lw=1.0, ls="--")
    ax.axhline(2.0, color="#1e8449", lw=1.0, ls="--")
    ax.axhline(0.0, color="0.75", lw=0.7)
    markers = ["o", "o", "o"]
    point_colors = ["#b9770e", "#1e8449", "#2874a6"]
    for xi, yi, lo, hi, lab, col, mk in zip(
        abst, drop, drop_lo, drop_hi, ["D1", "D2", "D4"], point_colors, markers
    ):
        ax.errorbar([xi], [yi], yerr=[[yi - lo], [hi - yi]], fmt=mk, ms=5, color=col,
                    lw=1.1, zorder=4)
        dx, dy, ha = 4, 3, "left"
        if lab in ("D2", "D4"):
            dx, ha = -5, "right"
        if lab == "D1":
            dx, dy = 4, -8
        ax.annotate(lab, (xi, yi), xytext=(dx, dy), textcoords="offset points",
                    fontsize=7.0, color=col, ha=ha, fontweight="bold")
    ax.set_xlim(-0.7, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel("held-out clean abstention (%)")
    ax.set_ylabel("clean selective drop (pp)")
    ax.set_title("c  Clean-data gates", loc="left")
    ax.text(0.3, ymax - 0.25, "2 pp", fontsize=6.2, color="#1e8449", va="top")
    ax.text(15.35, ymin + 0.25, "15%", fontsize=6.2, color="#1e8449", va="bottom")

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_award_results.png", dpi=320)
    fig.savefig(OUT / "fig_award_results.pdf")
    plt.close(fig)
    print("wrote", OUT / "fig_award_results.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
