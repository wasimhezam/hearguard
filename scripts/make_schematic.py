"""Schematic of the HearGuard pipeline, threat surfaces and defenses (Fig. 1).

Produces vector PDF/SVG + 300 dpi PNG in results/figures/.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results/figures"

BLUE = "#2874a6"
BLUE_F = "#d6eaf8"
RED = "#c0392b"
RED_F = "#fdedec"
GREEN = "#1e8449"
GREEN_F = "#d5f5e3"
GREY = "#5d6d7e"
GREY_F = "#eaecee"


def box(ax, x0, y0, x1, y1, text, fc, ec, fs=6.5, lw=1.3):
    ax.add_patch(
        FancyBboxPatch(
            (x0, y0), x1 - x0, y1 - y0,
            boxstyle="round,pad=0.14,rounding_size=0.6",
            fc=fc, ec=ec, lw=lw, zorder=2,
        )
    )
    ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center",
            fontsize=fs, color="#1b2631", zorder=3, linespacing=1.22)


def arrow(ax, x0, y0, x1, y1, color, lw=1.4, ls="-", rad=0.0):
    ax.add_patch(
        FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11,
                        lw=lw, color=color, linestyle=ls, zorder=4,
                        connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0)
    )


def main() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(7.4, 3.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 43.5)
    ax.axis("off")

    # ---------------- main signal chain (top row) ----------------
    y0, y1 = 31.0, 41.0
    chain = [
        (0.5, 15.5, "EEG\n64-ch scalp"),
        (17.0, 28.0, "Band-pass\n0.5–8 Hz"),
        (29.5, 45.5, "AAD decoder\nlinear TRF"),
        (47.0, 63.0, "Envelope match\n2 candidates"),
        (64.5, 78.0, "Decision\ntarget speaker"),
        (79.5, 99.5, "Beamformer /\ngain control"),
    ]
    for x0, x1, t in chain:
        box(ax, x0, y0, x1, y1, t, BLUE_F, BLUE, fs=6.7)
    for (a0, a1, _), (b0, b1, _) in zip(chain[:-1], chain[1:]):
        arrow(ax, a1 + 0.25, (y0 + y1) / 2, b0 - 0.25, (y0 + y1) / 2, BLUE, lw=1.3)

    # subject-specific calibration input
    box(ax, 30.5, 22.0, 44.5, 28.0, "user calibration\n(~30 trials)", GREY_F, GREY, fs=6.4)
    arrow(ax, 37.5, 28.25, 37.5, 30.75, GREY, lw=1.2, ls=(0, (2.5, 1.8)))

    # ---------------- bottom row: attacks and defenses ----------------
    by0, by1 = 7.0, 16.0
    box(ax, 0.5, by0, 19.0, by1, "A1  band-limited PGD\n1–8 Hz, −30…0 dB", RED_F, RED, fs=6.4)
    box(ax, 20.5, by0, 39.0, by1, "A3  calibration\nlabel poisoning", RED_F, RED, fs=6.4)
    box(ax, 40.5, by0, 59.0, by1, "A4  envelope mimicry\n(exploratory)", RED_F, RED, fs=6.4)
    box(ax, 60.5, by0, 79.0, by1, "D1  adversarial\ntraining", GREEN_F, GREEN, fs=6.4)
    box(ax, 80.5, by0, 99.0, by1, "D2  runtime guard\n4.7 ms / window", GREEN_F, GREEN, fs=6.4)

    arrow(ax, 9.75, by1 + 0.3, 9.75, 30.7, RED, lw=1.5)
    arrow(ax, 28.5, by1 + 0.3, 33.5, 21.7, RED, lw=1.5)
    arrow(ax, 49.75, by1 + 0.3, 55.0, 30.7, RED, lw=1.5, ls=(0, (3.5, 2)))
    arrow(ax, 71.0, by1 + 0.3, 46.0, 30.7, GREEN, lw=1.5, rad=-0.12)
    arrow(ax, 89.75, by1 + 0.3, 72.5, 30.7, GREEN, lw=1.5)

    ax.text(99.0, 24.2, "flag → abstain /\nhold last gain", fontsize=6.2, color=GREEN,
            ha="right", va="center", linespacing=1.15)

    # ---------------- key + footer ----------------
    ax.text(0.5, 3.4,
            "Blue: signal path   ·   Red: in-silico threat (public, de-identified data only)"
            "   ·   Green: defense   ·   Dashed: exploratory / calibration input",
            fontsize=5.9, color="#34495e", va="center")
    ax.text(0.5, 0.8,
            "Frozen protocol prereg-v1 · Fuglsang 64-ch scalp EEG, 18 subjects · "
            "M1 linear TRF, 2 s windows · CPU-only",
            fontsize=5.9, color=GREY, va="center")

    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig_schematic.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / "fig_schematic.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / "fig_schematic.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
    print("wrote schematic to", FIG)
