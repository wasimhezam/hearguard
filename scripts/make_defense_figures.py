"""Generate defense figures from the frozen D2 guard and D1/D4 result JSONs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D2 = ROOT / "results/defenses/fuglsang/m1_win2s/d2_guard_results.json"
D14 = ROOT / "results/defenses/fuglsang/m1_win2s/d1_d4_results.json"
FIG = ROOT / "results/figures"


def fig_d2() -> None:
    d = json.loads(D2.read_text())
    ps = d["per_subject"]
    subs = sorted(ps, key=lambda s: int(s[1:]))
    x = np.arange(len(subs))

    unguarded = np.array([ps[s]["pooled"]["attacked_asr"] * 100 for s in subs])
    guarded = np.array([ps[s]["pooled"]["guarded_asr"] * 100 for s in subs])
    abst = np.array([ps[s]["pooled"]["clean_abstention_rate"] * 100 for s in subs])
    clean_un = np.array([ps[s]["pooled"]["clean_accuracy_undefended"] * 100 for s in subs])
    clean_sel = np.array([ps[s]["pooled"]["clean_selective_accuracy"] * 100 for s in subs])
    cal = np.array([np.mean(ps[s]["calibration_abstention"]) * 100 for s in subs])

    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.75), constrained_layout=True)

    ax = axes[0]
    for xu, xg, u, g in zip(np.zeros(len(subs)), np.ones(len(subs)), unguarded, guarded):
        ax.plot([xu, xg], [u, g], color="0.72", lw=0.8, zorder=1)
    ax.scatter(np.zeros(len(subs)), unguarded, s=18, color="#c0392b", zorder=3,
               label="no guard")
    ax.scatter(np.ones(len(subs)), guarded, s=18, color="#1e8449", zorder=3,
               label="D2 guard")
    ax.scatter([0], [unguarded.mean()], marker="D", s=40, color="black", zorder=4)
    ax.scatter([1], [guarded.mean()], marker="D", s=40, color="black", zorder=4)
    ax.plot([0, 1], [unguarded.mean(), guarded.mean()], color="black", lw=1.4, zorder=2)
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(-4, 106)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"no guard\n{unguarded.mean():.1f}%",
                        f"D2 guard\n{guarded.mean():.1f}%"])
    ax.set_ylabel("wrong-speaker rate (%)")
    ax.set_title("a  PGD −10 dB: wrong speaker", loc="left", fontsize=9)
    ax.text(0.5, 56, f"rel. reduction\n{(1 - guarded.mean() / unguarded.mean()) * 100:.1f}%",
            ha="center", va="center", fontsize=7.2, color="#333333",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.95))

    ax = axes[1]
    colors = ["#c0392b" if a > 15 else "#2471a3" for a in abst]
    ax.bar(x, abst, color=colors, width=0.72)
    ax.axhline(15, color="#c0392b", lw=1.1, ls="--")
    ax.axhline(cal.mean(), color="0.4", lw=1.0, ls=":")
    ax.text(-0.6, 27.6, f"mean {abst.mean():.1f}%  ({int((abst > 15).sum())}/18 > 15% gate)",
            ha="left", va="top", fontsize=6.9, color="#333333")
    ax.text(-0.6, 24.6, "dashed: 15% gate   dotted: 14% target",
            ha="left", va="top", fontsize=6.4, color="0.35")
    ax.set_ylim(0, 28)
    ax.set_xlim(-0.8, len(subs) - 0.2)
    ax.set_xticks(x[::2])
    ax.set_xticklabels([subs[i].replace("S", "") for i in range(0, len(subs), 2)],
                       fontsize=6.5)
    ax.set_xlabel("subject (S#)")
    ax.set_ylabel("held-out clean abstention (%)")
    ax.set_title("b  Clean abstention (test windows)", loc="left", fontsize=9)

    ax = axes[2]
    lo, hi = 55, 75
    ax.plot([lo, hi], [lo, hi], color="0.6", lw=0.9, ls="--")
    ax.scatter(clean_un, clean_sel, s=18, color="#2471a3", zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("clean accuracy, no guard (%)")
    ax.set_ylabel("guarded clean selective accuracy (%)")
    ax.set_title("c  Clean selective accuracy", loc="left", fontsize=9)
    ax.text(0.04, 0.06, "points on/above diagonal: no clean loss\nmean drop −0.03 pp (max +0.94 pp)",
            transform=ax.transAxes, ha="left", fontsize=7.2, color="#333333")

    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig_d2_guard.{ext}", dpi=220)
    plt.close(fig)


def fig_defense_summary() -> None:
    """D1, D2 and D4 comparison (requires the merged D1/D4 result)."""
    if not D14.exists():
        print("D1/D4 results not available yet; skipping defense summary")
        return
    d2 = json.loads(D2.read_text())["summary"]
    d14 = json.loads(D14.read_text())["summary"]

    labels = ["no defense", "D1: adv. training", "D2: guard", "D4: D1 + D2"]
    # For no defense, use D2's undefended values (clean & attacked M1).
    asr_after = [d2["attacked_asr"]["mean"] * 100,
                 d14["d1_adaptive_asr"]["mean"] * 100,
                 d2["guarded_asr"]["mean"] * 100,
                 d14["d4_attacked_asr"]["mean"] * 100]
    clean_sel = [d2["clean_accuracy_undefended"] * 100,
                 d14["d1_clean_accuracy"]["mean"] * 100,
                 d2["clean_selective_accuracy"]["mean"] * 100,
                 d14["d4_clean_selective_accuracy"]["mean"] * 100]
    abst = [0.0,
            0.0,
            d2["clean_abstention_rate"]["mean"] * 100,
            d14["d4_clean_abstention_rate"]["mean"] * 100]

    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6), constrained_layout=True)
    x = np.arange(len(labels))
    colors = ["#7f8c8d", "#b9770e", "#1e8449", "#2874a6"]

    ax = axes[0]
    ax.bar(x, asr_after, color=colors)
    for xi, v in zip(x, asr_after):
        ax.text(xi, v + 2, f"{v:.0f}%", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(["none", "D1", "D2", "D4"], fontsize=8)
    ax.set_ylim(0, 112)
    ax.set_ylabel("wrong-speaker rate (%)")
    ax.set_title("a  Attack success after defense", loc="left", fontsize=9)

    ax = axes[1]
    ax.bar(x, clean_sel, color=colors)
    for xi, v in zip(x, clean_sel):
        ax.text(xi, v + 1, f"{v:.1f}%", ha="center", fontsize=7)
    ax.axhline(clean_sel[0], color="0.4", lw=0.9, ls="--")
    ax.set_ylim(0, 80)
    ax.set_xticks(x)
    ax.set_xticklabels(["none", "D1", "D2", "D4"], fontsize=8)
    ax.set_ylabel("clean selective accuracy (%)")
    ax.set_title("b  Clean accuracy cost", loc="left", fontsize=9)

    ax = axes[2]
    ax.bar(x, abst, color=colors)
    for xi, v in zip(x, abst):
        ax.text(xi, v + 0.5, f"{v:.1f}%", ha="center", fontsize=7)
    ax.axhline(15, color="#c0392b", lw=1.0, ls="--")
    ax.text(3.4, 15.4, "15% cap", ha="right", va="bottom", fontsize=7, color="#c0392b")
    ax.set_ylim(0, 20)
    ax.set_xticks(x)
    ax.set_xticklabels(["none", "D1", "D2", "D4"], fontsize=8)
    ax.set_ylabel("clean abstention (%)")
    ax.set_title("c  Held-out clean abstention", loc="left", fontsize=9)

    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig_defense_summary.{ext}", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    fig_d2()
    fig_defense_summary()
    print("wrote defense figures to", FIG)
