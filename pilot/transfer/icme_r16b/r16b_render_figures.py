#!/usr/bin/env python3
"""ICME-R16B Tasks 2–4 & 6: Render publication-ready Figures 1–3 (IEEE ICME
2027 double-column 7.16 in width, Okabe-Ito colorblind-safe palette, distinct
markers for grayscale readability, embedded Type 42 fonts, >=7.5-8 pt text),
high-res 300-DPI PNG previews, a combined visual review sheet, and LaTeX
inclusion snippets.

Reads ONLY verified public-safe CSV/JSON inputs.
"""
from __future__ import annotations

import csv
import json
import pathlib
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
R16A = WT / "pilot/transfer/icme_r16a"
R12IV = WT / "pilot/transfer/icme_r12i_v"

# IEEE ICME 2027 typography & vector PDF settings (matplotlib official docs)
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 6.8,
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# Okabe-Ito colorblind-safe palette
OI = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "orange": "#E69F00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "black": "#111111",
    "gray": "#666666",
}


def _read_csv(p: pathlib.Path) -> list[dict[str, str]]:
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_p = HERE / f"{stem}.pdf"
    png_p = HERE / f"{stem}.png"
    fig.savefig(pdf_p, format="pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png_p, format="png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def make_fig1() -> None:
    """Figure 1: Same supervision, different conclusions (ds007216 B360 F1 orig)."""
    f1_rows = [r for r in _read_csv(R16A / "FIG1_F1_ALLOC_CURVES.csv") if r["mode"] == "orig"]
    exc_rows = [r for r in _read_csv(R16A / "R16A_F1_EXCESS_AND_PAIRWISE_CONTRASTS.csv") if r["objective"] == "absolute" and r["contrast"] == "N3-N9"]

    by_arm_lab = {(r["arm"], r["allocation"]): r for r in f1_rows}
    exc_n39 = {r["readout"]: r for r in exc_rows}
    labs = ["N3", "N6", "N9"]
    xs = np.array([0, 1, 2], dtype=float)

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.16, 2.75), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.34})

    # Panel A: NMSE vs N3/N6/N9
    series_cfg = [
        ("A", "Adaptive (A)", OI["vermilion"], "o", "-", 1.6, 5.2, 0.0),
        ("C_rho0.01", "Matched-df (C)", OI["blue"], "s", "-", 1.6, 4.8, 0.0),
        ("CV_1SE", "CV-1SE (100% $\\alpha$=1e5)", OI["green"], "^", "--", 1.3, 5.6, -0.025),
    ]
    for arm, label, color, mk, ls, lw, ms, dx in series_cfg:
        ys = np.array([float(by_arm_lab[(arm, l)]["nmse_mean"]) for l in labs])
        axA.plot(xs + dx, ys, color=color, marker=mk, linestyle=ls, linewidth=lw, markersize=ms, label=label, zorder=4)
        # Mark point-estimate optimum with bold hollow ring
        bi = int(np.argmin(ys))
        axA.scatter([xs[bi] + dx], [ys[bi]], s=110, facecolors="none", edgecolors=color, linewidths=1.25, zorder=5)

    # Allocated training-mean curve (offset slightly rightward so overlapping CV-1SE is legible)
    tm_ys = np.array([float(by_arm_lab[("A", l)]["trainmean_nmse"]) for l in labs])
    axA.plot(xs + 0.035, tm_ys, color=OI["black"], marker="D", linestyle=":", linewidth=1.2, markersize=3.8,
             label="Alloc. train mean", zorder=3)
    bi_tm = int(np.argmin(tm_ys))
    axA.scatter([xs[bi_tm] + 0.035], [tm_ys[bi_tm]], s=95, facecolors="none", edgecolors=OI["black"], linewidths=1.0, zorder=5)

    # Zero predictor baseline
    z_y = float(by_arm_lab[("A", "N3")]["zero_nmse"])
    axA.axhline(z_y, color=OI["gray"], linestyle="-.", linewidth=1.05, label="Zero predictor", zorder=2)

    axA.set_xticks(xs)
    axA.set_xticklabels(["N3\n(120/p)", "N6\n(60/p)", "N9\n(40/p)"])
    axA.set_ylabel("Common-reference NMSE\n(lower is better)")
    axA.set_ylim(0.9718, 0.9840)
    axA.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
    axA.set_title("(a) ds007216 B360 $F_1$: Absolute NMSE", fontweight="bold", loc="left")
    axA.grid(axis="y", linestyle=":", alpha=0.45, linewidth=0.6)
    axA.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#dddddd", ncol=2, borderpad=0.3, handlelength=1.5, fontsize=6.0, columnspacing=0.8)
    axA.annotate("All readouts worse than\nzero predictor (0/90 useful)", xy=(0.06, z_y), xytext=(0.48, 0.97205),
                 fontsize=6.2, color=OI["gray"], arrowprops=dict(arrowstyle="->", color=OI["gray"], lw=0.7))

    # Panel B: Participant-paired G = NMSE(N3) - NMSE(N9) with 95% paired t-CI
    b_items = [
        ("A", "Adaptive\n(A)", OI["vermilion"], "o"),
        ("C_rho0.01", "Matched-df\n(C)", OI["blue"], "s"),
        ("CV_1SE", "CV-1SE", OI["green"], "^"),
        ("alloc_trainmean", "Alloc.\ntrain mean", OI["black"], "D"),
    ]
    yp = np.arange(len(b_items))[::-1]
    axB.axvline(0.0, color=OI["gray"], linestyle="--", linewidth=0.9, zorder=1)
    for y, (key, lbl, color, mk) in zip(yp, b_items):
        row = exc_n39[key]
        mu = float(row["mean"])
        lo = float(row["ci_low"])
        hi = float(row["ci_high"])
        axB.errorbar(mu, y, xerr=[[mu - lo], [hi - mu]], fmt=mk, color=color, ecolor=color,
                     elinewidth=1.4, capsize=3.2, markersize=5.8, zorder=4)
        axB.text(mu, y + 0.22, f"{mu:+.4f}", ha="center", va="bottom", fontsize=6.5, color=color, fontweight="bold")

    axB.set_yticks(yp)
    axB.set_yticklabels([lbl for _, lbl, _, _ in b_items])
    axB.set_ylim(-0.60, 3.72)
    axB.set_xlim(-0.0040, 0.0044)
    axB.xaxis.set_major_locator(mticker.MultipleLocator(0.002))
    axB.xaxis.set_major_formatter(mticker.FormatStrFormatter("%+.3f"))
    axB.set_xlabel("Paired $G = \\mathrm{NMSE}(N_3) - \\mathrm{NMSE}(N_9)$ (95% $t$-CI)")
    axB.set_title("(b) Paired Allocation Gain ($n=13$)", fontweight="bold", loc="left")
    axB.grid(axis="x", linestyle=":", alpha=0.45, linewidth=0.6)
    axB.text(-0.00385, -0.50, "← favors N3", fontsize=6.4, color=OI["gray"], ha="left", va="bottom")
    axB.text(0.00425, -0.50, "favors N9 →", fontsize=6.4, color=OI["gray"], ha="right", va="bottom")

    fig.subplots_adjust(left=0.09, right=0.99, top=0.88, bottom=0.20)
    _save_fig(fig, "FIG1_SAME_SUPERVISION_DIFFERENT_CONCLUSIONS")


def make_fig2() -> None:
    """Figure 2: Mechanisms (A: F1 effective feature df; B: signed 4-term G-diff;
    C: ds003768 B270 fixed_eval_only D(gamma))."""
    f2_rows = [r for r in _read_csv(R16A / "FIG2_OFFSET_AND_SHRINKAGE.csv") if r["rep"] == "F1"]
    f2b_rows = _read_csv(R16A / "FIG2B_F1_4TERM_DECOMP.csv")
    dg_rows = _read_csv(HERE / "R16B_DS003768_B270_D_GAMMA.csv")

    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(7.16, 2.70), gridspec_kw={"width_ratios": [1.0, 1.15, 1.05], "wspace": 0.39})

    # Panel A: F1 effective feature df (log scale, excluding intercept)
    by_al = {(r["arm"], r["allocation"]): float(r["df_mean"]) for r in f2_rows}
    labs = ["N3", "N6", "N9"]
    xs = np.array([0, 1, 2], dtype=float)
    arm_cfg = [
        ("A", "Adaptive (A)", OI["vermilion"], "o", "-"),
        ("C_rho0.01", "Matched-df (C)", OI["blue"], "s", "-"),
        ("fixed_norm100", "Fixed $\\alpha$=100", OI["orange"], "v", "-."),
        ("CV_1SE", "CV-1SE", OI["green"], "^", "--"),
    ]
    for arm, lbl, color, mk, ls in arm_cfg:
        ys = [by_al[(arm, l)] for l in labs]
        axA.plot(xs, ys, color=color, marker=mk, linestyle=ls, linewidth=1.45, markersize=4.6, label=lbl)
    axA.set_yscale("log")
    axA.set_ylim(0.004, 12.0)
    axA.set_xticks(xs)
    axA.set_xticklabels(labs)
    axA.set_ylabel("Effective feature df\n(log scale, excl. intercept)")
    axA.set_title("(a) ds007216 $F_1$: Feature df", fontweight="bold", loc="left")
    axA.grid(axis="y", which="major", linestyle=":", alpha=0.45, linewidth=0.6)
    axA.legend(loc="center left", bbox_to_anchor=(0.0, 0.38), frameon=True, framealpha=0.92, edgecolor="#dddddd", fontsize=6.2)

    # Panel B: Signed 4-term decomposition of F1 G differences (A vs C, A vs CV_1SE)
    by_p = {(r["arm_a"], r["arm_b"]): r for r in f2b_rows}
    p_ac = by_p[("A", "C_rho0.01")]
    p_av = by_p[("A", "CV_1SE")]
    terms = [
        ("Gdiff_mean_energy", "Mean\nenergy", OI["orange"]),
        ("Gdiff_temp_energy", "Temp.\nenergy", OI["vermilion"]),
        ("Gdiff_mean_align", "Mean\nalign.", OI["sky"]),
        ("Gdiff_temp_align", "Temp.\nalign.", OI["blue"]),
        ("Gdiff_nmse", "Net\n$\\Delta G$", OI["black"]),
    ]
    tx = np.arange(len(terms), dtype=float)
    w = 0.34
    v_ac = [float(p_ac[k]) for k, _, _ in terms]
    v_av = [float(p_av[k]) for k, _, _ in terms]
    axB.axhline(0.0, color=OI["gray"], linewidth=0.8)
    axB.bar(tx - w / 2, v_ac, width=w, color=OI["blue"], edgecolor="white", linewidth=0.4, label="$A - C$ (+0.0043)")
    axB.bar(tx + w / 2, v_av, width=w, color=OI["green"], edgecolor="white", linewidth=0.4, hatch="///", label="$A - \\mathrm{CV}_{1\\mathrm{SE}}$ (+0.0039)")
    axB.set_xticks(tx)
    axB.set_xticklabels([lbl for _, lbl, _ in terms], fontsize=6.6)
    axB.set_ylabel("Signed contribution to $\\Delta G$")
    axB.set_ylim(-0.0018, 0.0061)
    axB.yaxis.set_major_formatter(mticker.FormatStrFormatter("%+.3f"))
    axB.set_title("(b) ds007216 $F_1$: $\\Delta G$ Terms", fontweight="bold", loc="left")
    axB.grid(axis="y", linestyle=":", alpha=0.45, linewidth=0.6)
    axB.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#dddddd", fontsize=6.1)

    # Panel C: ds003768 B270 fixed_eval_only D(gamma) curve (R14B)
    gam = np.array([float(r["gamma"]) for r in dg_rows])
    dm = np.array([float(r["D_mean"]) for r in dg_rows])
    lo = np.array([float(r["D_ci95_low"]) for r in dg_rows])
    hi = np.array([float(r["D_ci95_high"]) for r in dg_rows])
    axC.axhline(0.0, color=OI["gray"], linestyle="--", linewidth=0.85, label="$D = 0$")
    axC.axvline(1.0, color=OI["purple"], linestyle=":", linewidth=1.0, label="Observed $\\gamma=1$")
    axC.fill_between(gam, lo, hi, color=OI["vermilion"], alpha=0.18)
    axC.plot(gam, dm, color=OI["vermilion"], marker="o", linewidth=1.55, markersize=4.5, label="$D(\\gamma)$ (95% $t$-CI)")
    axC.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    axC.set_xlabel("Offset scale $\\gamma$ (fixed model)")
    axC.set_ylabel("Interaction $D(\\gamma)$")
    axC.set_ylim(-0.0024, 0.0126)
    axC.yaxis.set_major_formatter(mticker.FormatStrFormatter("%+.3f"))
    axC.set_title("(c) ds003768 B270: $D(\\gamma)$ (R14B)", fontweight="bold", loc="left")
    axC.grid(axis="y", linestyle=":", alpha=0.45, linewidth=0.6)
    axC.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#dddddd", fontsize=6.1)

    fig.subplots_adjust(left=0.075, right=0.99, top=0.88, bottom=0.21)
    _save_fig(fig, "FIG2_MECHANISMS_DF_DECOMP_DGAMMA")


def make_fig3() -> None:
    """Figure 3: Useful synthetic prediction (R12I-V stringent pairs/reversals
    & 6 original stringent reversals grouped by 3 distinct settings)."""
    r12s = json.loads((R12IV / "R12I_V_SUMMARY.json").read_text())
    r6 = _read_csv(R16A / "FIG3_SYNTHETIC_REVERSALS_REGRET.csv")

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.16, 2.95), gridspec_kw={"width_ratios": [0.88, 1.32], "wspace": 0.72})

    # Panel A: Stringent useful pairs and reversals across interventions (out of 120 ref pair cells)
    modes = ["orig", "offset", "pc"]
    mlabs = ["Original\n($P$)", "Offset-rem.\n($P_{\\mathrm{offset}}$)", "Pred.-cent.\n($P_c$)"]
    pairs = [r12s["stringent_usefulness_counts"][m]["pairs"] for m in modes]
    revs = [r12s["stringent_usefulness_counts"][m]["reversals"] for m in modes]
    mx = np.arange(3, dtype=float)
    w = 0.36
    b1 = axA.bar(mx - w / 2, pairs, width=w, color=OI["sky"], edgecolor="white", linewidth=0.5, label="Stringent pairs (/120)")
    b2 = axA.bar(mx + w / 2, revs, width=w, color=OI["vermilion"], edgecolor="white", linewidth=0.5, hatch="///", label="Exp. reversals (/120)")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            axA.text(b.get_x() + b.get_width() / 2, h + 0.55, f"{int(h)}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    axA.set_xticks(mx)
    axA.set_xticklabels(mlabs)
    axA.set_ylim(0, 32.5)
    axA.set_ylabel("Count across 120 reference pair cells")
    axA.set_title("(a) Stringent Synthetic Sets (R12I-V)", fontweight="bold", loc="left")
    axA.grid(axis="y", linestyle=":", alpha=0.45, linewidth=0.6)
    axA.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#dddddd", fontsize=6.4)

    # Panel B: 6 original stringent reversals grouped by 3 distinct teacher x rep x SNR settings
    # Sort by setting then arm pair for clean grouping
    r6_sorted = sorted(r6, key=lambda r: (r["teacher"], r["snr_stratum"], r["arm_a"], r["arm_b"]))
    short_labels = []
    reg_orig_pct = []
    reg_off_pct = []
    persist_flags = []
    setting_short = {
        ("common_balanced", "strong"): "CB str.",
        ("F1_planted", "moderate"): "Pl. mod.",
        ("F1_planted", "strong"): "Pl. str.",
    }
    arm_short = {"A": "A", "C_rho0.01": "C", "fixed_norm100": "F100", "CV_1SE": "CV"}
    for r in r6_sorted:
        st = setting_short[(r["teacher"], r["snr_stratum"])]
        ap = f"{arm_short[r['arm_a']]} vs {arm_short[r['arm_b']]}"
        mech = "off-dep." if r["mechanism_class"] == "feature_offset_dependent" else "temp."
        short_labels.append(f"{st} | {ap} ({mech})")
        # Max directional relative regret (100 * (NMSE(sel)-min)/min) across A->B and B->A
        reg_orig_pct.append(100.0 * max(float(r["rel_min_ab_orig"]), float(r["rel_min_ba_orig"])))
        reg_off_pct.append(100.0 * max(float(r["rel_min_ab_offset"]), float(r["rel_min_ba_offset"])))
        persist_flags.append(int(r["exp_rev_offset"]))

    yp = np.arange(len(r6_sorted))[::-1]
    bh = 0.36
    axB.barh(yp + bh / 2, reg_orig_pct, height=bh, color=OI["blue"], label="Original $P$ (max dir. rel. regret)")
    axB.barh(yp - bh / 2, reg_off_pct, height=bh, color=OI["orange"], hatch="///", edgecolor="white", linewidth=0.3,
             label="Offset-removed $P_{\\mathrm{offset}}$")
    for y, pf, vo, vf in zip(yp, persist_flags, reg_orig_pct, reg_off_pct):
        tag = "persists" if pf == 1 else "resolved"
        axB.text(max(vo, vf) + 0.14, y, tag, va="center", ha="left", fontsize=6.2,
                 color=OI["vermilion"] if pf == 1 else OI["green"], fontweight="bold")
    axB.set_yticks(yp)
    axB.set_yticklabels(short_labels, fontsize=6.6)
    axB.set_xlim(0, 7.8)
    axB.set_xlabel("Max directional relative regret (%) [$100\\,\\Delta\\mathrm{NMSE}/\\mathrm{NMSE}_{\\min}$]", fontsize=7.5)
    axB.set_title("(b) 6 Orig. Stringent Reversals (3 Settings)", fontweight="bold", loc="left")
    axB.grid(axis="x", linestyle=":", alpha=0.45, linewidth=0.6)
    axB.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#dddddd", fontsize=6.1)

    fig.subplots_adjust(left=0.075, right=0.99, top=0.88, bottom=0.19)
    _save_fig(fig, "FIG3_SYNTHETIC_USEFUL_REVERSALS_REGRET")


def make_review_sheet() -> None:
    """Stack the 3 300-DPI PNG previews vertically into one visual review sheet."""
    imgs = [
        Image.open(HERE / "FIG1_SAME_SUPERVISION_DIFFERENT_CONCLUSIONS.png"),
        Image.open(HERE / "FIG2_MECHANISMS_DF_DECOMP_DGAMMA.png"),
        Image.open(HERE / "FIG3_SYNTHETIC_USEFUL_REVERSALS_REGRET.png"),
    ]
    w = max(im.width for im in imgs)
    pad = 40
    h = sum(im.height for im in imgs) + pad * (len(imgs) + 1)
    canvas = Image.new("RGB", (w + 2 * pad, h), (255, 255, 255))
    y = pad
    for im in imgs:
        canvas.paste(im, (pad + (w - im.width) // 2, y))
        y += im.height + pad
    canvas.save(HERE / "R16B_VISUAL_REVIEW_SHEET.png", dpi=(150, 150))


def write_latex_snippets() -> None:
    tex = r"""% ICME-R16B LaTeX Figure Inclusion Snippets (IEEE ICME 2027)
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{FIG1_SAME_SUPERVISION_DIFFERENT_CONCLUSIONS.pdf}
  \caption{Same fixed-budget supervision yields divergent allocation preferences on ds007216 B360 ($F_1$, original predictions, $n=13$ disjoint evaluation participants). (a) Common-reference NMSE across $N_3/N_6/N_9$ with point-estimate optima circled; overlapping CV-1SE ($\alpha_{\mathrm{norm}}=10^5$ in 100\% of allocations) and allocation-specific training-mean curves are slightly offset horizontally for legibility. All readouts are worse than the zero predictor (0/90 useful). (b) Participant-paired $G=\mathrm{NMSE}(N_3)-\mathrm{NMSE}(N_9)$ with 95\% $t$-CIs (positive favors $N_9$). Note weak $N_3/N_6$ separation for CV-1SE ($+0.000114$, $p=0.871$).}
  \label{fig:f1_alloc}
\end{figure*}

\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{FIG2_MECHANISMS_DF_DECOMP_DGAMMA.pdf}
  \caption{Mechanistic diagnostics across datasets and estimands. (a) ds007216 $F_1$ effective feature degrees of freedom (log scale, excluding the intercept) showing CV-1SE collapse to $\mathrm{df}\approx 0.008$. (b) Signed four-term decomposition of ds007216 $F_1$ readout differences $\Delta G$ ($A-C$ and $A-\mathrm{CV}_{1\mathrm{SE}}$; exact float64 closure). (c) Separate dataset and estimand: ds003768 B270 ($n=12$) fixed-model feature-offset intervention trajectory $D(\gamma)$ from R14B (95\% $t$-CIs), showing $\gamma=1$ observed reference and $D=0$. Descriptive attribution only; does not imply causal mediation or a universal correction.}
  \label{fig:mechanisms}
\end{figure*}

\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{FIG3_SYNTHETIC_USEFUL_REVERSALS_REGRET.pdf}
  \caption{Controlled synthetic simulation reusing ds007216 geometry (R12I-V; zero real fMRI outcomes). (a) Stringent useful pair counts and expected-risk reversals across 120 reference pair cells under original ($P$), offset-removed ($P_{\mathrm{offset}}$), and prediction-centered ($P_c$) scoring; usefulness sets change across interventions. (b) Maximum directional relative regret (\%) for the six original stringent reversals, grouped by their three distinct teacher$\times$representation$\times$SNR settings (CB=common-balanced; not six independent replications). Four reversals persist under $P_{\mathrm{offset}}$ and two feature-offset-dependent planted reversals resolve.}
  \label{fig:synthetic}
\end{figure*}
"""
    (HERE / "R16B_FIGURES_LATEX.tex").write_text(tex, encoding="utf-8")


def main() -> int:
    t0 = time.time()
    make_fig1()
    make_fig2()
    make_fig3()
    make_review_sheet()
    write_latex_snippets()
    print(f"[r16b-render] rendered 3 vector PDFs, 3 300-DPI PNGs, review sheet, and LaTeX snippets in {time.time()-t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
