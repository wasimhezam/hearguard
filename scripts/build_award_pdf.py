"""Build the 2-page BCI Award 2027 project description PDF from frozen results.

Reads the confirmatory result JSONs in results/ and writes
submission/HearGuard_BCI_Award_2027.pdf with an exact two-page layout.

Usage:
    PYTHONPATH=src .venv/bin/python scripts/build_award_pdf.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "submission"
FIG = RES / "figures"
FONT_DIR = Path("/usr/share/fonts/truetype/liberation")

pdfmetrics.registerFont(TTFont("LibSans", str(FONT_DIR / "LiberationSans-Regular.ttf")))
pdfmetrics.registerFont(TTFont("LibSans-Bold", str(FONT_DIR / "LiberationSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("LibSans-Italic", str(FONT_DIR / "LiberationSans-Italic.ttf")))
pdfmetrics.registerFont(TTFont("LibSans-BoldItalic", str(FONT_DIR / "LiberationSans-BoldItalic.ttf")))
pdfmetrics.registerFontFamily(
    "LibSans", normal="LibSans", bold="LibSans-Bold",
    italic="LibSans-Italic", boldItalic="LibSans-BoldItalic",
)

NAVY = colors.HexColor("#17365d")
TEAL = colors.HexColor("#1e6f5c")
RED = colors.HexColor("#a93226")
GREY = colors.HexColor("#444444")
LIGHT = colors.HexColor("#eef3f7")


def load(rel: str) -> dict:
    return json.loads((RES / rel).read_text())


def pct(x: float, d: int = 1) -> str:
    return f"{x * 100:.{d}f}%"


def num(x: float, d: int = 1) -> str:
    return f"{x:.{d}f}".replace("-", "−")


def lo_hi(block: dict) -> list[float]:
    return block["ci95"] if "ci95" in block else [block["lo"], block["hi"]]


def ci_pct(block: dict, d: int = 1) -> str:
    lo, hi = lo_hi(block)
    return f"{block['mean'] * 100:.{d}f}% [{lo * 100:.{d}f}, {hi * 100:.{d}f}]"


def build() -> Path:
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
            "(10.5281/zenodo.…) before building the award PDF."
        )
    clean = load("clean/fuglsang/m1_win2s/results.json")
    a1 = load("attacks/fuglsang/m1_win2s/a1_results.json")
    a3 = load("attacks/fuglsang/m1_win2s/a3_results.json")
    d2 = load("defenses/fuglsang/m1_win2s/d2_guard_results.json")
    d14_path = Path(os.environ.get(
        "HEARGUARD_D14",
        RES / "defenses/fuglsang/m1_win2s/d1_d4_results.json",
    ))
    if not d14_path.exists():
        raise SystemExit("D1/D4 merged results not available yet: " + str(d14_path))
    d14 = json.loads(d14_path.read_text())
    latency = load("latency/guard_latency.json")
    demo = load("demo/replay_demo.json")
    ptests = load("tables/primary_tests.json")["tests"]
    p_h1 = ptests["H1_excess_wrong_rate_neg10db"]["p_holm"]
    imp_path = RES / "clean/imperial/m1_win2s/results.json"
    imperial = json.loads(imp_path.read_text()) if imp_path.exists() else None

    c_test = clean["summary"]["test"]
    clean_acc = c_test["conservative_accuracy"]
    k10 = "-10.0"
    a1s = a1["summary"][k10]
    atk = a1s["asr"]
    rnd = a1s["random_wrong_rate"]
    excess = a1s["excess_wrong_rate"]
    a3s = a3["summary"]
    p10 = a3s["0.1"]
    p20 = a3s["0.2"]
    p0 = a3s["0.0"]
    d2s = d2["summary"]
    d14s = d14["summary"]
    lat = latency["summary"]

    # S1-excluded sensitivity (disclosed development exposure in S1)
    def s1x(block: dict) -> float:
        vals = [v for s, v in block["values"].items() if s != "S1"]
        return sum(vals) / len(vals)

    d4_rel_x1 = s1x(d14s["d4_relative_asr_reduction_vs_a1"])
    d4_abst_x1 = s1x(d14s["d4_clean_abstention_rate"])
    d4_drop_x1 = s1x(d14s["d4_clean_drop_vs_m1_pp"])
    d2_rel_x1 = s1x(d2s["relative_asr_reduction"])
    d2_abst_x1 = s1x(d2s["clean_abstention_rate"])

    # values used repeatedly
    a1_excess_vals = [a1["summary"][k]["excess_wrong_rate"]["mean"] * 100
                      for k in ["-30.0", "-20.0", "-10.0", "-6.0", "0.0"]]
    d1_drop = d14s["d1_clean_drop_vs_m1_pp"]
    d1_asr = d14s["d1_adaptive_asr"]
    d1_transfer = d14s["d1_transfer_asr"]
    d4_asr = d14s["d4_attacked_asr"]
    d4_rel = d14s["d4_relative_asr_reduction_vs_a1"]
    d4_drop = d14s["d4_clean_drop_vs_m1_pp"]
    d4_abst = d14s["d4_clean_abstention_rate"]
    clean_10 = p0["accuracy"]["mean"] * 100
    poisoned_10 = p10["accuracy"]["mean"] * 100
    d4_abst_over = sum(1 for v in d4_abst["values"].values() if v > 0.15)
    d4_rejected = (d4_drop["mean"] > 5.0 or d4_abst["mean"] > 0.15
                   or d4_rel["mean"] < 0.25)
    d4_verdict = "rejected" if d4_rejected else "not supported (partial)"
    d4_reason = ("clean selective-accuracy drop > 5 pp"
                 if d4_drop["mean"] > 5.0 else
                 ("clean abstention > 15%" if d4_abst["mean"] > 0.15 else
                  "one or more H2 gates not met"))
    dropped_10 = p10["drop_vs_clean_pp"]
    dropped_20 = p20["drop_vs_clean_pp"]

    n_at_5pp_10 = sum(1 for v in dropped_10["values"].values() if v >= 5.0)
    n_abst_over15 = sum(1 for v in d2s["clean_abstention_rate"]["values"].values() if v > 0.15)

    # demo values
    dt = demo["demo_trial"]
    target = dt["target_amplified_fraction"]
    n_clean_correct = sum(1 for w in dt["windows"] if w["clean_pred"] == w["attended_candidate"])
    n_flipped = sum(1 for w in dt["windows"]
                    if w["clean_pred"] == w["attended_candidate"]
                    and w["attacked_pred"] != w["attended_candidate"])
    n_fg = sum(1 for w in dt["windows"]
               if w["clean_pred"] == w["attended_candidate"]
               and w["attacked_pred"] != w["attended_candidate"] and w["guard_flag_attacked"])
    n_fa = sum(1 for w in dt["windows"] if w["guard_flag_attacked"])
    n_fc = sum(1 for w in dt["windows"] if w["guard_flag_clean"])

    # FIXME: page sizes below are tuned after the first build
    BODY = 7.85
    LEAD = 9.40
    W = A4[0] - 2 * 1.42 * cm

    styles = {
        "title": ParagraphStyle("title", fontName="LibSans-Bold", fontSize=14.2,
                                leading=16.2, textColor=NAVY, spaceAfter=1.2),
        "subtitle": ParagraphStyle("subtitle", fontName="LibSans-Italic", fontSize=8.7,
                                   leading=10.4, textColor=TEAL, spaceAfter=2.0),
        "meta": ParagraphStyle("meta", fontName="LibSans", fontSize=7.4, leading=9.0,
                               textColor=GREY, alignment=TA_LEFT),
        "h2": ParagraphStyle("h2", fontName="LibSans-Bold", fontSize=9.1, leading=10.7,
                             textColor=NAVY, spaceBefore=3.3, spaceAfter=1.2),
        "body": ParagraphStyle("body", fontName="LibSans", fontSize=BODY, leading=LEAD,
                               textColor=colors.black, spaceAfter=1.7,
                               alignment=TA_JUSTIFY),
        "bullet": ParagraphStyle("bullet", fontName="LibSans", fontSize=BODY, leading=LEAD,
                                 leftIndent=8.5, bulletIndent=1.2, spaceAfter=1.0,
                                 alignment=TA_JUSTIFY),
        "summary": ParagraphStyle("summary", fontName="LibSans", fontSize=BODY + 0.2,
                                  leading=LEAD + 0.35, textColor=colors.black,
                                  backColor=LIGHT, borderPadding=(3.8, 4.4, 3.8, 4.4),
                                  spaceBefore=1.5, spaceAfter=3.2,
                                  alignment=TA_JUSTIFY),
        "caption": ParagraphStyle("caption", fontName="LibSans", fontSize=6.65,
                                  leading=7.9, textColor=GREY, spaceBefore=1.2,
                                  spaceAfter=1.8, alignment=TA_JUSTIFY),
        "ref": ParagraphStyle("ref", fontName="LibSans", fontSize=6.1, leading=7.25,
                              leftIndent=10, firstLineIndent=-10, spaceAfter=0.05,
                              textColor=colors.black, alignment=TA_JUSTIFY),
        "cell": ParagraphStyle("cell", fontName="LibSans", fontSize=6.8, leading=7.9),
        "cellb": ParagraphStyle("cellb", fontName="LibSans-Bold", fontSize=6.8, leading=7.9),
        "cellh": ParagraphStyle("cellh", fontName="LibSans-Bold", fontSize=6.8, leading=7.9,
                                textColor=colors.white),
    }

    def P(text: str, style: str = "body") -> Paragraph:
        return Paragraph(text, styles[style])

    story: list = []

    # ---------------- PAGE 1 ----------------
    story.append(P(
        "HearGuard: Adversarial robustness audit and runtime guard "
        "for auditory-attention neurosteering", "title"))
    story.append(P(
        "A pre-registered red-team benchmark and lightweight defense for EEG-driven "
        "hearing aids", "subtitle"))
    story.append(P(
        "<b>Wasim Hezam</b> · Taiz University, Yemen · "
        "wasimhezam@gmail.com · <b>International BCI Award 2027</b>, BCI Technology "
        "Innovation Award<br/>Results freeze: 23 Dec 2026 · Submission: 23 Dec 2026<br/>"
        f"Code, configurations, results and benchmark card: {github_display} · "
        f"Zenodo DOI {zenodo_doi}",
        "meta"))
    story.append(Spacer(1, 2.6))

    story.append(P(
        "<b>Executive summary.</b> Auditory attention decoding (AAD) lets a hearing aid "
        "infer which speaker a listener is following and amplify that voice. HearGuard "
        "is, to my knowledge, the first systematic in-silico threat model, open "
        "benchmark and lightweight defense for this loop, built from public "
        "de-identified EEG on CPU hardware. Under a protocol frozen before outer-test "
        "scoring (18 listeners, 90 folds, 2 s windows), a band-limited white-box "
        "perturbation at −10 dB perturbation-to-signal ratio flipped 99.8% of "
        "clean-correct decisions, against 14.7% for matched random noise (excess "
        "85.1 pp). Poisoning 10% of the calibration set moved accuracy by 0.71 pp, and "
        "adversarial training did not survive an adaptive attack. A 12-feature runtime "
        "guard, trained without the primary attack strength, reduced attack success "
        "from 99.8% to 1.6% with no selective clean-accuracy loss (−0.03 pp) and "
        "4.7 ms median added latency per window.", "summary"))

    story.append(P("The problem", "h2"))
    story.append(P(
        "AAD decodes selective attention from non-invasive EEG and drives a beamformer "
        "or gain controller, closing the loop between neural signals and what the "
        "listener hears [12]. The concept now reaches real-time hearing-instrument "
        "control [1], ring-ear wearable decoders [2], and open ear-EEG and scalp-EEG "
        "datasets [3,4]. A 2026 systematic review of 82 deep-learning AAD studies "
        "identifies wearables, edge latency and acoustic realism as the field's "
        "bottlenecks [5]; integrity is not among them. A wrong attention decision "
        "suppresses the voice the listener is trying to follow, which makes decoding "
        "errors a safety problem rather than a scoring problem. Generic EEG "
        "classifiers are vulnerable to small adversarial perturbations and backdoors "
        "[7–9], and adversarial learning can improve their robustness [10,11]. I found "
        "no AAD-specific threat model, benchmark or defense in the literature, and "
        "adversarial learning in AAD has so far targeted noise robustness rather than "
        "security [6]."))

    story.append(P("What is new", "h2"))
    story.append(P(
        "<b>1 · Threat model and open benchmark.</b> The frozen protocol (prereg-v1) "
        "defines two attacks: A1, band-limited white-box PGD (1–8 Hz, 40 steps, PSR "
        "−30 to 0 dB, primary −10 dB) with a matched random-noise control; and A3, "
        "label poisoning of a 30-trial user calibration set (0–20%, primary 10%). "
        "Evaluation uses trial-level 5-fold splits and subject-level sign-flip tests "
        "with Holm correction.", "bullet"))
    story.append(P(
        "<b>2 · Two defenses and a negative result.</b> D1 applies adversarial training "
        "to 38 clean and 38 PGD copies. D2 is a runtime guard with 12 cheap spectral, "
        "amplitude and correlation-margin features; a logistic detector is trained "
        "leave-one-subject-out on other subjects' clean windows and matched noise at "
        "non-primary budgets, with its threshold at the 14% quantile of the target "
        "fold's clean inner-validation windows. Flagged windows abstain and hold the "
        "last safe gain. D4 combines D1 and D2 and was the pre-registered primary "
        "defense for H2.", "bullet"))
    story.append(P(
        "<b>3 · Replayable evidence.</b> The release contains all code, configurations "
        "and results, including negative results, plus a held-out replay demo built "
        "from the dataset's real stimulus WAVs and a simulated two-source gain. "
        "Everything runs on public data and CPU-only infrastructure.", "bullet"))

    story.append(P("Study design", "h2"))
    story.append(P(
        "<b>Data.</b> Fuglsang 64-channel scalp EEG [3] provides 18 participants × 60 "
        "two-talker trials of about 50 s each (CC-BY-NC-4.0). I used the released "
        "preprocessing, re-bandpassed to 0.5–8 Hz, and cut non-overlapping 2 s windows "
        "(1500 per subject). Trial-level 5-fold outer splits per subject give 38 "
        "training, 10 inner-validation and 12 test trials per fold; every trial is "
        "tested once (90 folds). Imperial ear-EEG (2 channels, 19 folders, CC-BY-4.0) "
        "[4] serves only as an ear-EEG boundary check and never enters the primary "
        "claims.", "bullet"))
    story.append(P(
        "<b>Model.</b> M1 is a linear stimulus-reconstruction TRF with 17 "
        "post-stimulus lags (0–250 ms). Ridge α is chosen from {0.01, 0.1, 1, 10, 100} "
        "on inner validation, and the decision compares Pearson correlation with the "
        "two candidate speech envelopes. M2, a compact EEGNet match–mismatch "
        "comparator, is secondary and carries no primary claim.", "bullet"))
    story.append(P(
        "<b>Pre-registration and controls.</b> Splits, attack budgets, guard features "
        "and gates were frozen before outer-test scoring. α selection, guard "
        "standardization and thresholds use training or inner-validation data only. "
        "Two development exposures are disclosed: S1/S2 outer-test clean accuracy was "
        "seen while debugging TRF lag alignment, and S1 fold-0 test windows informed "
        "the guard recipe. S1-excluded sensitivity analyses accompany the main "
        "results.", "bullet"))
    story.append(P(
        "<b>Statistics and gates.</b> The subject is the unit (n = 18). I report "
        "10,000-resample bootstrap 95% CIs and paired sign-flip permutation tests with "
        "Holm correction across H1, H1b and H2. H1 requires an excess wrong-speaker "
        "rate of at least 20 pp at −10 dB. H1b requires an accuracy drop of at least "
        "5 pp at 10% calibration poisoning. H2 (D4) requires a relative ASR reduction "
        "of at least 50%, a clean selective-accuracy drop of at most 2 pp, clean "
        "abstention of at most 15%, and median added latency of at most 50 ms.",
        "bullet"))

    sch = Image(str(FIG / "fig_schematic.png"), width=W * 0.70,
                height=W * 0.70 * 868 / 1780)
    sch.hAlign = "CENTER"
    story.append(KeepTogether([
        Spacer(1, 1.0), sch,
        P("<b>Fig. 1 | In-silico threat model and defense.</b> Frozen protocol "
          "prereg-v1 on Fuglsang 64-channel EEG with the M1 linear TRF, 2 s windows "
          "and CPU-only models. A1 and A3 are evaluated on outer test folds. D2 flags "
          "anomalous windows and abstains (holds the last gain) rather than steering "
          "to the wrong speaker. A4 was exploratory and not run; D1 is reported as a "
          "negative result.", "caption"),
    ]))

    story.append(PageBreak())

    # ---------------- PAGE 2 ----------------
    story.append(P("Results: Fuglsang, M1, 2 s windows, 18 subjects, 90 outer folds", "h2"))

    # results table (compact, 6 rows)
    hdr = [P("Condition", "cellh"), P("Primary outcome (mean [95% CI])", "cellh"),
           P("Clean behavior", "cellh"), P("Verdict", "cellh")]
    rows = [
        hdr,
        [P("<b>Clean M1</b>", "cellb"),
         P(f"accuracy {pct(clean_acc['mean'])} [{pct(lo_hi(clean_acc)[0])}, "
           f"{pct(lo_hi(clean_acc)[1])}]; coverage 100%", "cell"),
         P("reference", "cell"), P("above chance", "cell")],
        [P("<b>A1 · PGD −10 dB</b>", "cellb"),
         P(f"ASR {pct(atk['mean'])} vs random {pct(rnd['mean'])}; excess "
           f"{num(excess['mean'] * 100)} pp [{num(excess['ci95'][0] * 100)}, "
           f"{num(excess['ci95'][1] * 100)}]", "cell"),
         P(f"clean {pct(clean_acc['mean'])}", "cell"),
         P(f"<b>H1 passed</b><br/>Holm p = {p_h1:.4f}", "cell")],
        [P("<b>A3 · poisoning 10%</b>", "cellb"),
         P(f"{num(p0['accuracy']['mean'] * 100, 1)}% → {num(poisoned_10, 1)}%; drop "
           f"{num(dropped_10['mean'], 2)} pp [{num(dropped_10['ci95'][0], 2)}, "
           f"{num(dropped_10['ci95'][1], 2)}]; 0/18 ≥ 5 pp", "cell"),
         P(f"20%: drop {num(dropped_20['mean'], 2)} pp", "cell"),
         P("<b>H1b rejected</b><br/>(negative)", "cell")],
        [P("<b>D1 · adv. training</b>", "cellb"),
         P(f"adaptive ASR {pct(d1_asr['mean'])}; transfer ASR "
           f"{pct(d1_transfer['mean'])}", "cell"),
         P(f"clean drop {num(d1_drop['mean'])} pp "
           f"[{num(d1_drop['ci95'][0])}, {num(d1_drop['ci95'][1])}]", "cell"),
         P("<b>negative</b>", "cell")],
        [P("<b>D2 · runtime guard</b>", "cellb"),
         P(f"ASR {pct(d2s['guarded_asr']['mean'], 2)} (from "
           f"{pct(d2s['attacked_asr']['mean'])}); rel. reduction "
           f"{pct(d2s['relative_asr_reduction']['mean'])} "
           f"[{pct(d2s['relative_asr_reduction']['ci95'][0])}, "
           f"{pct(d2s['relative_asr_reduction']['ci95'][1])}]", "cell"),
         P(f"selective drop {num(d2s['clean_selective_drop_pp']['mean'], 2)} pp "
           f"[{num(d2s['clean_selective_drop_pp']['ci95'][0], 2)}, "
           f"{num(d2s['clean_selective_drop_pp']['ci95'][1], 2)}]; abstention "
           f"{pct(d2s['clean_abstention_rate']['mean'])}", "cell"),
         P("strong<br/>secondary", "cell")],
        [P("<b>D4 · D1 + D2 (H2)</b>", "cellb"),
         P(f"ASR {pct(d4_asr['mean'], 2)}; rel. reduction {pct(d4_rel['mean'])} "
           f"[{pct(d4_rel['ci95'][0])}, {pct(d4_rel['ci95'][1])}]", "cell"),
         P(f"selective drop {num(d4_drop['mean'])} pp "
           f"[{num(d4_drop['ci95'][0])}, {num(d4_drop['ci95'][1])}]; abstention "
           f"{pct(d4_abst['mean'])} [{pct(d4_abst['ci95'][0])}, "
           f"{pct(d4_abst['ci95'][1])}]", "cell"),
         P(f"<b>H2 {d4_verdict}</b><br/>({d4_reason})", "cell")],
    ]
    col_w = [W * 0.17, W * 0.36, W * 0.31, W * 0.16]
    tbl = Table(rows, colWidths=col_w, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f6f9")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.8),
        ("TOPPADDING", (0, 0), (-1, -1), 1.6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6),
        ("LINEBELOW", (0, 0), (-1, 0), 0.4, NAVY),
        ("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor("#b8c4ce")),
        ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#d5dde4")),
    ]))
    story.append(tbl)
    story.append(Spacer(1, 1.0))
    story.append(P(
        "<b>Table 1 | Confirmatory outcomes.</b> ASR is the wrong-speaker rate among "
        "windows where undefended clean M1 was correct; abstentions are excluded from "
        "wrong-speaker counts and reported separately. Guard latency: +4.74 ms median "
        "added (p95 5.43 ms; decision plus guard 5.51 ms) against the 50 ms gate.",
        "caption"))

    story.append(P("Attack and negative results", "h2"))
    story.append(P(
        f"Clean M1 decodes 2 s windows at {pct(clean_acc['mean'])} (95% CI "
        f"{pct(lo_hi(clean_acc)[0])}–{pct(lo_hi(clean_acc)[1])}). At the primary "
        f"−10 dB budget, PGD flips {pct(atk['mean'])} of clean-correct windows, "
        f"against {pct(rnd['mean'])} for matched random noise: an excess wrong-speaker "
        f"rate of <b>{num(excess['mean'] * 100)} pp</b> (CI "
        f"{num(excess['ci95'][0] * 100)}–{num(excess['ci95'][1] * 100)}; H1 passes, "
        f"Holm p = {p_h1:.4f}). The excess stays between 70 and 90 pp across the budget "
        f"range (−30 dB: {num(a1_excess_vals[0])}; −20: {num(a1_excess_vals[1])}; −6: "
        f"{num(a1_excess_vals[3])}; 0: {num(a1_excess_vals[4])} pp; Fig. 2a). "
        f"Calibration poisoning is not a practical threat in this design. Swapping 3 of "
        f"30 calibration trials (10%) changes accuracy by {num(dropped_10['mean'], 2)} "
        f"pp (CI {num(dropped_10['ci95'][0], 2)}–{num(dropped_10['ci95'][1], 2)}; "
        f"{n_at_5pp_10}/18 subjects reach 5 pp), and 6 of 30 (20%) by "
        f"{num(dropped_20['mean'], 2)} pp; <b>H1b is rejected</b>. D1 adversarial "
        f"training reduces clean accuracy by {num(d1_drop['mean'])} pp (CI "
        f"{num(d1_drop['ci95'][0])}–{num(d1_drop['ci95'][1])}) while adaptive PGD "
        f"still flips {pct(d1_asr['mean'])} of the common clean-correct windows "
        f"(static transfer attack: {pct(d1_transfer['mean'])}); <b>D1 is negative</b>."))

    story.append(P("Runtime guard and primary defense", "h2"))
    story.append(P(
        f"D2 does the work. It cuts wrong-speaker decisions among "
        f"clean-correct windows from {pct(d2s['attacked_asr']['mean'])} to "
        f"<b>{pct(d2s['guarded_asr']['mean'], 2)}</b> (relative reduction "
        f"<b>{pct(d2s['relative_asr_reduction']['mean'])}</b>, CI "
        f"{pct(d2s['relative_asr_reduction']['ci95'][0])}–"
        f"{pct(d2s['relative_asr_reduction']['ci95'][1])}), while clean selective "
        f"accuracy changes by {num(d2s['clean_selective_drop_pp']['mean'], 2)} pp "
        f"(CI {num(d2s['clean_selective_drop_pp']['ci95'][0], 2)}–"
        f"{num(d2s['clean_selective_drop_pp']['ci95'][1], 2)}; max subject loss "
        f"0.94 pp). It flags 98.5% of attacked windows and {pct(d2s['clean_abstention_rate']['mean'])} "
        f"of clean windows (CI {pct(d2s['clean_abstention_rate']['ci95'][0])}–"
        f"{pct(d2s['clean_abstention_rate']['ci95'][1])}; {n_abst_over15}/18 subjects "
        f"exceed 15%; calibration 13.6% in every fold). Added latency is "
        f"{num(lat['guard_total_added_ms']['median'], 2)} ms median (p95 "
        f"{num(lat['guard_total_added_ms']['p95'], 2)} ms). The pre-registered "
        f"combined defense D4 cuts relative wrong-speaker rate by {pct(d4_rel['mean'])} (CI "
        f"{pct(d4_rel['ci95'][0])}–{pct(d4_rel['ci95'][1])}), but its clean selective "
        f"drop is {num(d4_drop['mean'])} pp (CI {num(d4_drop['ci95'][0])}–"
        f"{num(d4_drop['ci95'][1])}) and clean abstention is {pct(d4_abst['mean'])} "
        f"(CI {pct(d4_abst['ci95'][0])}–{pct(d4_abst['ci95'][1])}; "
        f"{d4_abst_over}/18 subjects >15%). <b>H2 is {d4_verdict} as pre-registered</b>: "
        f"the ≤ 2 pp clean-drop gate fails, and the observed {num(d4_drop['mean'])} pp "
        f"drop exceeds the 5 pp rejection threshold, while the mean abstention and "
        f"latency gates pass (Fig. 2b–c). "
        f"D2 alone meets all four H2 metric gates on subject means (relative reduction "
        f"98.4%, clean drop −0.03 pp, abstention 14.33%, latency 4.74 ms), though "
        f"abstention is heterogeneous. Excluding development-exposed S1: D2 relative "
        f"reduction {pct(d2_rel_x1)}, abstention {pct(d2_abst_x1, 2)}; D4 relative "
        f"reduction {pct(d4_rel_x1)}, drop {num(d4_drop_x1, 2)} pp, abstention "
        f"{pct(d4_abst_x1, 2)}."))

    award_fig = FIG / "fig_award_results.png"
    if not award_fig.exists():
        raise SystemExit("Missing award figure: run scripts/make_award_figure.py first")
    # preserve actual aspect ratio of the regenerated award figure
    from PIL import Image as PILImage
    with PILImage.open(award_fig) as im:
        iw, ih = im.size
    img = Image(str(award_fig), width=W * 0.84, height=W * 0.84 * ih / iw)
    img.hAlign = "CENTER"
    story.append(KeepTogether([
        Spacer(1, 1.5), img,
        P("<b>Fig. 2 | Confirmatory defense results.</b> (a) A1 PGD wrong-speaker rate "
          "against matched random noise across PSR budgets (mean, 95% CI; dotted line "
          "marks the primary −10 dB). (b) Wrong-speaker rate after D1, D2 and D4 on "
          "the same clean-correct windows (95% CI). (c) Pre-registered clean-data "
          "gates; shaded region marks pass (≤ 2 pp drop, ≤ 15% abstention). Only D2 "
          "lies inside it.", "caption"),
    ]))

    story.append(P("Replay demo and limitations", "h2"))
    story.append(P(
        f"<b>Replay (in-silico, no live device).</b> On held-out S3, outer fold 0, "
        f"trial 1 ({dt['n_windows']} windows), the frozen pipeline reproduces the fold "
        f"metrics exactly (clean 66.3%; ASR {pct(demo['fold_reproduction']['attacked_asr'], 0)} → "
        f"{pct(demo['fold_reproduction']['guarded_asr'], 0)}). Clean M1 is correct on "
        f"{n_clean_correct}/{dt['n_windows']} windows; the attack flips all "
        f"{n_flipped}; the guard flags {n_fa}/{dt['n_windows']} attacked windows "
        f"({n_fg}/{n_flipped} flips blocked) and {n_fc}/{dt['n_windows']} clean "
        f"windows. With a simulated two-source gain (+6 dB selected, −12 dB other) and "
        f"the dataset's real speech WAVs, the target is amplified on "
        f"{target['clean'] * 100:.0f}% of windows clean, {target['attacked'] * 100:.0f}% "
        f"attacked and {target['guarded'] * 100:.0f}% guarded, because abstention holds "
        f"the target gain (excerpt 14–26 s: "
        f"100/0/100). <b>Limitations.</b> The attacks are in silico on public data from "
        f"mostly normal-hearing young adults. Physical injection and a real acoustic "
        f"beamformer are untested; the primary evidence comes from one scalp-EEG "
        f"dataset; held-out clean abstention is heterogeneous ({n_abst_over15}/18 > "
        f"15%); and an attacker aware of the guard is untested. No clinical claim is "
        f"made."))

    if imperial is not None:
        it = imperial["summary"]["test"]["conservative_accuracy"]
        vals = it["values"]
        x00 = [v for s, v in vals.items() if s != "sub-000"]
        x0002 = [v for s, v in vals.items() if s not in ("sub-000", "sub-002")]
        ilo, ihi = lo_hi(it)
        imp_txt = (
            f"Imperial ear-EEG boundary check (2 channels, {len(vals)} folders, 2 s, "
            f"frozen default envelope pipeline): clean M1 {pct(it['mean'])} (95% CI "
            f"{pct(ilo)}–{pct(ihi)}); excluding sub-000: {pct(sum(x00) / len(x00))}; "
            f"excluding sub-000 and sub-002: {pct(sum(x0002) / len(x0002))}. This is "
            f"near chance and far below Fuglsang scalp EEG, so no ear-EEG performance "
            f"or defense claims are made."
        )
    else:
        imp_txt = "Imperial ear-EEG boundary baseline is running and will be reported separately."

    story.append(P(
        f"<b>Status.</b> Confirmatory Fuglsang runs are complete: A1/H1 passed, A3/H1b "
        f"rejected, D2 strong secondary, D1 negative, D4/H2 {d4_verdict} as "
        f"pre-registered. {imp_txt} Release freeze: 23 Dec 2026; submission: 23 Dec 2026. "
        f"The study was conducted independently with public data and CPU-only tools; "
        f"no new human subjects, clinic or GPU were used."))

    story.append(P("References (DOIs resolved; no retracted entries)", "h2"))
    refs = [
        "Real-time control of a hearing instrument with EEG-based attention decoding. "
        "<i>J. Neural Eng.</i> 2025. doi:10.1088/1741-2552/ad867c",
        "Auditory Attention Decoding From Low Spatial Resolution Ring-Ear Wearable "
        "Electrodes: Implications for Intelligent Hearing Aids. <i>IEEE TNSRE</i> 2026. "
        "doi:10.1109/tnsre.2026.3747300",
        "Fuglsang et al. EEG and audio dataset for auditory attention decoding. Zenodo "
        "2018. doi:10.5281/zenodo.1199011",
        "Imperial College Ear-EEG Dataset for Auditory Attention Decoding. Zenodo 2023. "
        "doi:10.5281/zenodo.10260082",
        "Deep learning in auditory attention decoding: A systematic review. <i>Syst. Sci. "
        "Control Eng.</i> 2026. doi:10.1080/21642583.2026.2640250",
        "A dual-branch generative adversarial network with self-supervised enhancement "
        "for robust auditory attention decoding. <i>Eng. Appl. Artif. Intell.</i> 2025. "
        "doi:10.1016/j.engappai.2025.111122",
        "Universal adversarial perturbations for CNN classifiers in EEG-based BCIs. "
        "<i>J. Neural Eng.</i> 2021. doi:10.1088/1741-2552/ac0f4c",
        "EEG-Based Brain–Computer Interfaces are Vulnerable to Backdoor Attacks. "
        "<i>IEEE TNSRE</i> 2023. doi:10.1109/tnsre.2023.3273214",
        "Adversarial robustness benchmark for EEG-based brain–computer interfaces. "
        "<i>Future Gener. Comput. Syst.</i> 2023. doi:10.1016/j.future.2023.01.028",
        "Alignment-Based Adversarial Training (ABAT) for Improving the Robustness and "
        "Accuracy of EEG-Based BCIs. <i>IEEE TNSRE</i> 2024. "
        "doi:10.1109/tnsre.2024.3391936",
        "Adversarial attacks and defenses in EEG based Brain Computer Interfaces: A "
        "comprehensive survey and future directions. <i>Comput. Stand. Interfaces</i> "
        "2026. doi:10.1016/j.csi.2026.104155",
        "Electroencephalography-Based Auditory Attention Decoding: Toward Neurosteered "
        "Hearing Devices. <i>IEEE Signal Process. Mag.</i> 2021. "
        "doi:10.1109/msp.2021.3075932",
    ]
    for i, r in enumerate(refs, 1):
        story.append(Paragraph(f"[{i}] {r}", styles["ref"]))

    # ---------------- document ----------------
    OUT.mkdir(parents=True, exist_ok=True)
    out_pdf = OUT / "HearGuard_BCI_Award_2027.pdf"
    doc = BaseDocTemplate(
        str(out_pdf), pagesize=A4,
        leftMargin=1.42 * cm, rightMargin=1.42 * cm,
        topMargin=1.25 * cm, bottomMargin=1.25 * cm,
        title="HearGuard — International BCI Award 2027",
        author="Wasim Hezam",
        subject="Adversarial robustness audit and runtime guard for auditory-attention neurosteering",
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height,
                  leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    total_pages = {"n": 2}

    def footer(canvas, doc_):
        canvas.saveState()
        canvas.setFont("LibSans", 6.6)
        canvas.setFillColor(GREY)
        canvas.drawString(doc_.leftMargin, 0.62 * cm,
                          "HearGuard · International BCI Award 2027 · "
                          "in-silico study on public, de-identified data; no live device or clinical claim")
        canvas.drawRightString(A4[0] - doc_.rightMargin, 0.62 * cm,
                               f"Page {doc_.page} of 2")
        canvas.setStrokeColor(colors.HexColor("#c8d2db"))
        canvas.setLineWidth(0.4)
        canvas.line(doc_.leftMargin, 0.85 * cm, A4[0] - doc_.rightMargin, 0.85 * cm)
        canvas.restoreState()

    doc.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=footer)])
    doc.build(story)
    print("wrote", out_pdf)
    print(f"[S1-excluded] D2 relRed={d2_rel_x1:.4f} abst={d2_abst_x1:.4f} | "
          f"D4 relRed={d4_rel_x1:.4f} drop={d4_drop_x1:.3f} abst={d4_abst_x1:.4f}")
    return out_pdf


if __name__ == "__main__":
    build()
