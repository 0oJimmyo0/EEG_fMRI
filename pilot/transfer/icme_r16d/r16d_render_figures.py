#!/usr/bin/env python3
"""ICME-R16D Task 4: Render final IEEE ICME 2027 publication figures (vector PDF
with embedded TrueType CID fonts, zero Type 3, 300-DPI PNG previews, LaTeX
inclusion snippets, and combined visual review sheet).

Zero internal stage codes in any figure title, axis label, legend, or caption.
Accessible Okabe-Ito colorblind-safe palette + grayscale-distinguishable markers.
"""
from __future__ import annotations

import csv
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 7.5,
    "axes.titlesize": 8.0,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
})

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
R16A = WT / "pilot/transfer/icme_r16a"
R16CR = WT / "pilot/transfer/icme_r16cr"
R16CS = WT / "pilot/transfer/icme_r16cs"

# Okabe-Ito accessible palette
BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
GRAY = "#666666"
BLACK = "#111111"


def _read_csv(p: pathlib.Path) -> list[dict[str, str]]:
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def make_fig1() -> None:
    rows = [r for r in _read_csv(R16A / "FIG1_F1_ALLOC_CURVES.csv") if r["mode"] == "orig"]
    r16cr = json.loads((R16CR / "R16CR_SUMMARY.json").read_text(encoding="utf-8"))
    r16cs = json.loads((R16CS / "R16CS_SUMMARY.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.35), constrained_layout=True)

    # Panel A: Historical frozen CBraMod allocation curves + zero & train-mean baselines
    ax = axes[0]
    x = np.array([0, 1, 2])
    xlabs = ["N3", "N6", "N9"]
    for arm, lab, col, mk, ls in [
        ("A", "Adaptive CV", BLUE, "o", "-"),
        ("C_rho0.01", "Matched df", ORANGE, "s", "--"),
        ("CV_1SE", "CV-1SE", GREEN, "^", ":"),
    ]:
        sub = {r["allocation"]: r for r in rows if r["arm"] == arm}
        ys = [float(sub[k]["nmse_mean"]) for k in xlabs]
        ax.plot(x, ys, color=col, marker=mk, linestyle=ls, linewidth=1.3, markersize=4.5, label=lab)
    sub_z = {r["allocation"]: float(r["zero_nmse"]) for r in rows if r["arm"] == "A"}
    sub_tm = {r["allocation"]: float(r["trainmean_nmse"]) for r in rows if r["arm"] == "A"}
    ax.axhline(sub_z["N3"], color=BLACK, linestyle="-.", linewidth=0.9, label="Zero baseline")
    ax.plot(x, [sub_tm[k] for k in xlabs], color=GRAY, marker="x", linestyle="-", linewidth=0.8, markersize=4, label="Train mean")
    ax.set_xticks(x, xlabs)
    ax.set_ylabel("Common-ref. NMSE")
    ax.set_title("A. Historical CBraMod curves")
    ax.legend(frameon=False, loc="upper right", ncol=1)

    # Panel B: F1 (Adaptive - Matched df) G contrast across designs with raw seed points
    ax = axes[1]
    designs = ["Hist.\n(1 seed)", "CV-only\n(3 seeds)", "Alloc-only\nnested", "Joint\nnested"]
    means = [
        r16cr["historical_r16c_anchors"]["orig_k0"]["F1_A_minus_C"],
        r16cs["primary_comparison_by_mode"]["cv_only"]["F1_A_vs_C_3seed_participant_avg"]["mean"],
        r16cr["primary_summary"]["alloc_only_historical"]["F1_A_minus_C_3seed_avg"]["mean"],
        r16cr["primary_summary"]["joint_historical"]["F1_A_minus_C_3seed_avg"]["mean"],
    ]
    raw_pts = [
        [means[0]],
        list(r16cs["primary_comparison_by_mode"]["cv_only"]["F1_A_vs_C_G_diff_per_seed"].values()),
        list(r16cr["primary_summary"]["alloc_only_historical"]["F1_A_minus_C_per_seed"].values()),
        list(r16cr["primary_summary"]["joint_historical"]["F1_A_minus_C_per_seed"].values()),
    ]
    xp = np.arange(len(designs))
    ax.axhline(0.0, color=GRAY, linewidth=0.7, linestyle="--")
    ax.bar(xp, means, width=0.55, color=[BLUE, "#56B4E9", ORANGE, PURPLE], edgecolor=BLACK, linewidth=0.5, alpha=0.85)
    for i, pts in enumerate(raw_pts):
        jx = np.linspace(-0.12, 0.12, len(pts)) if len(pts) > 1 else np.array([0.0])
        ax.scatter(xp[i] + jx, pts, color=BLACK, s=13, zorder=5, label="Seed values" if i == 1 else None)
    ax.set_xticks(xp, designs)
    ax.set_ylabel(r"$F_1\;\Delta G_{A-C}$")
    ax.set_title("B. Readout contrast by design")
    ax.legend(frameon=False, loc="upper right")

    # Panel C: Adaptive N9 preference retention (explicitly separating denominators!)
    ax = axes[2]
    cats = ["Eval boot.\n(10k res.)", "CV-only\n(3 seeds)", "Alloc-only\n(3 seeds)", "Joint\n(3 seeds)"]
    vals = [0.9128, 0.0, 0.0, 0.0]
    xc = np.arange(len(cats))
    ax.bar(xc, vals, width=0.55, color=[BLUE, GRAY, GRAY, GRAY], edgecolor=BLACK, linewidth=0.5)
    for i, txt in enumerate(["91.3%", "0/3", "0/3", "0/3"]):
        ax.text(xc[i], vals[i] + 0.03, txt, ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax.set_ylim(0, 1.12)
    ax.set_xticks(xc, cats, fontsize=6.0)
    ax.set_ylabel("Adaptive N9 share")
    ax.set_title("C. N9 retention (diff. denom.)")

    fig.savefig(HERE / "FIG1_STABILITY_VS_DESIGN_SENSITIVITY.pdf")
    fig.savefig(HERE / "FIG1_STABILITY_VS_DESIGN_SENSITIVITY.png", dpi=300)
    plt.close(fig)


def make_fig2() -> None:
    tn = _read_csv(R16CR / "R16CR_TEMPORAL_NULL_TABLE.csv")
    dd = _read_csv(HERE / "R16D_DELTA_D_DECOMPOSITION.csv")
    ver = json.loads((HERE / "R16D_INDEPENDENT_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.35), constrained_layout=True)

    # Panel A: Original vs restricted temporal Pearson r (6 corrected design-seed runs)
    ax = axes[0]
    labels_6 = ["A-s42", "A-1024", "A-3407", "J-s42", "J-1024", "J-3407"]
    x6 = np.arange(6)
    r_orig = [float(r["F1_A_r_N3"]) for r in tn if r["shift_mode"] == "orig_k0"]
    r_rest = [float(r["F1_A_r_N3"]) for r in tn if r["shift_mode"] == "restricted_9_111"]
    ax.bar(x6 - 0.18, r_orig, width=0.35, color=BLUE, edgecolor=BLACK, linewidth=0.4, label="Original")
    ax.bar(x6 + 0.18, r_rest, width=0.35, color=ORANGE, edgecolor=BLACK, linewidth=0.4, label="Shifted (k=9..111)")
    ax.axhline(0.0, color=GRAY, linewidth=0.6)
    ax.set_xticks(x6, labels_6, rotation=28, ha="right")
    ax.set_ylim(0, 0.0255)
    ax.set_ylabel("Temporal Pearson r")
    ax.set_title("A. Alignment destroyed by shifts")
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=5.9)

    # Panel B: Paired orig vs restricted D across all 6 corrected design-seed runs (6/6 increase!)
    ax = axes[1]
    d_orig = [float(r["D_orig"]) for r in dd]
    d_rest = [float(r["D_restricted"]) for r in dd]
    for i in range(6):
        ax.plot([0, 1], [d_orig[i], d_rest[i]], color=BLUE if i < 3 else ORANGE, marker="o" if i < 3 else "s", linewidth=1.2, markersize=4.5,
                label=("Alloc-only" if i == 0 else ("Joint" if i == 3 else None)))
    ax.axhline(0.0, color=GRAY, linewidth=0.6, linestyle="--")
    ax.set_xticks([0, 1], ["Original", "Shifted\n(k=9..111)"])
    ax.set_ylabel(r"Interaction $D$")
    ax.set_title("B. D increases in 6/6 runs")
    ax.legend(frameon=False, loc="upper left")

    # Panel C: Signed F1 and -C1 contributions to delta_D = delta_F1 - delta_C1 (joint 3-seed avg)
    ax = axes[2]
    jp = ver["pooled_delta_D_3seed_participant_avg"]["joint_historical"]
    vals = [jp["delta_D"]["mean"], jp["delta_F1"]["mean"], -jp["delta_C1"]["mean"]]
    los = [vals[0] - jp["delta_D"]["ci_low"], vals[1] - jp["delta_F1"]["ci_low"], (-jp["delta_C1"]["ci_low"]) - vals[2]]
    his = [jp["delta_D"]["ci_high"] - vals[0], jp["delta_F1"]["ci_high"] - vals[1], vals[2] - (-jp["delta_C1"]["ci_high"])]
    xc = np.array([0, 1, 2])
    ax.bar(xc, vals, width=0.55, color=[BLACK, BLUE, ORANGE], edgecolor=BLACK, linewidth=0.5, alpha=0.85)
    ax.errorbar(xc, vals, yerr=[np.abs(los), np.abs(his)], fmt="none", ecolor=BLACK, elinewidth=0.9, capsize=2.5)
    ax.axhline(0.0, color=GRAY, linewidth=0.6, linestyle="--")
    ax.set_xticks(xc, [r"$\delta D$", r"$\delta F_1$", r"$-\delta C_1$"])
    ax.set_ylabel("Joint 3-seed change")
    ax.set_title(r"C. $\delta D = \delta F_1 - \delta C_1$ (joint avg.)")

    fig.savefig(HERE / "FIG2_TEMPORAL_CORRESPONDENCE_AND_DELTA_D.pdf")
    fig.savefig(HERE / "FIG2_TEMPORAL_CORRESPONDENCE_AND_DELTA_D.png", dpi=300)
    plt.close(fig)


def make_fig3() -> None:
    rows = _read_csv(R16A / "FIG3_SYNTHETIC_REVERSALS_REGRET.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.35), constrained_layout=True)

    # Panel A: Original vs offset-removed vs centered G difference for the 6 useful reversal pairs (3 distinct settings)
    ax = axes[0]
    y = np.arange(len(rows))
    labs = [f"{r['teacher'].replace('_', ' ')} ({r['snr_stratum']})\n{r['arm_a'].replace('_rho0.01','').replace('_norm100','')} vs {r['arm_b'].replace('_rho0.01','').replace('_norm100','')}" for r in rows]
    go = [abs(float(r["ga_orig"]) - float(r["gb_orig"])) for r in rows]
    gf = [abs(float(r["ga_offset"]) - float(r["gb_offset"])) for r in rows]
    ax.barh(y + 0.18, go, height=0.34, color=BLUE, edgecolor=BLACK, linewidth=0.4, label="Original")
    ax.barh(y - 0.18, gf, height=0.34, color=ORANGE, edgecolor=BLACK, linewidth=0.4, label="Offset removed")
    ax.set_yticks(y, labs, fontsize=6.0)
    ax.invert_yaxis()
    ax.set_xlabel(r"$|G_a - G_b|$")
    ax.set_title("A. 6 reversal pairs (3 distinct settings)")
    ax.legend(frameon=False, loc="upper right")

    # Panel B: Directional relative regret (min-normalized)
    ax = axes[1]
    rab = [float(r["rel_min_ab_orig"]) for r in rows]
    rba = [float(r["rel_min_ba_orig"]) for r in rows]
    ax.barh(y + 0.18, rab, height=0.34, color=GREEN, edgecolor=BLACK, linewidth=0.4, label=r"Regret $a \to b$")
    ax.barh(y - 0.18, rba, height=0.34, color=PURPLE, edgecolor=BLACK, linewidth=0.4, label=r"Regret $b \to a$")
    ax.set_yticks(y, [f"Pair {i+1}" for i in range(len(rows))])
    ax.invert_yaxis()
    ax.set_xlabel("Relative regret vs. optimum")
    ax.set_title("B. Directional allocation regret")
    ax.legend(frameon=False, loc="upper right")

    fig.savefig(HERE / "FIG3_SYNTHETIC_USEFUL_REVERSALS.pdf")
    fig.savefig(HERE / "FIG3_SYNTHETIC_USEFUL_REVERSALS.png", dpi=300)
    plt.close(fig)


def make_review_sheet() -> None:
    import matplotlib.image as mpimg
    imgs = [
        mpimg.imread(HERE / "FIG1_STABILITY_VS_DESIGN_SENSITIVITY.png"),
        mpimg.imread(HERE / "FIG2_TEMPORAL_CORRESPONDENCE_AND_DELTA_D.png"),
        mpimg.imread(HERE / "FIG3_SYNTHETIC_USEFUL_REVERSALS.png"),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 8.2), constrained_layout=True)
    for ax, im, title in zip(axes, imgs, ["Figure 1", "Figure 2", "Figure 3"]):
        ax.imshow(im)
        ax.set_title(title, fontsize=9, fontweight="bold")
        ax.axis("off")
    fig.savefig(HERE / "R16D_VISUAL_REVIEW_SHEET.png", dpi=200)
    plt.close(fig)


def main() -> int:
    make_fig1()
    make_fig2()
    make_fig3()
    make_review_sheet()
    tex = r"""\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{FIG1_STABILITY_VS_DESIGN_SENSITIVITY.pdf}
\caption{Evaluation resampling stability versus training-design sensitivity for frozen CBraMod ($F_1$) on ds007216 B360 ($n=13$). (A) Historical allocation curves relative to zero and training-mean baselines. (B) $F_1$ Adaptive minus matched-df endpoint gain with raw seed values ($42, 1024, 3407$). (C) Adaptive N9 preference retention under bootstrap resampling ($n=10{,}000$) versus alternative training designs ($n=3$ seeds; distinct denominators).}
\label{fig:stability}
\end{figure*}

\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{FIG2_TEMPORAL_CORRESPONDENCE_AND_DELTA_D.pdf}
\caption{Temporal correspondence and readout interaction across all six corrected design-seed runs on ds007216 B360. (A) Original versus restricted-shift ($k=9\ldots 111$) temporal Pearson correlation. (B) Interaction $D$ increases in $6/6$ shifted runs. (C) Joint three-seed participant-averaged decomposition $\delta D = \delta F_1 - \delta C_1$ (95\% participant CIs; descriptive contribution).}
\label{fig:temporal}
\end{figure*}

\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{FIG3_SYNTHETIC_USEFUL_REVERSALS.pdf}
\caption{Useful readout-induced allocation reversals across six pairs drawn from three distinct synthetic settings. (A) Absolute gain differences before and after removing participant offsets. (B) Directional relative regret versus the optimal allocation under each readout.}
\label{fig:synthetic}
\end{figure*}
"""
    (HERE / "R16D_FIGURES_LATEX.tex").write_text(tex, encoding="utf-8")
    print("[r16d-t4] Rendered FIG1, FIG2, FIG3, review sheet, and LaTeX snippets.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
