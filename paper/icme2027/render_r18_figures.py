#!/usr/bin/env python3
"""ICME-R18: Top-conference redesign of the three publication data figures.

Reads strictly from existing verified public-safe artifacts under:
  - pilot/transfer/icme_r16a/
  - pilot/transfer/icme_r16cr/
  - pilot/transfer/icme_r16cs/
  - pilot/transfer/icme_r16d/

Outputs vector PDFs (TrueType CID Type 42, zero Type 3) and 300-DPI PNGs to:
  paper/icme2027/figures/{fig1_stability_vs_design,fig2_temporal_and_delta_d,fig3_synthetic_reversals}.{pdf,png}
plus a combined visual QA sheet:
  paper/icme2027/R18_VISUAL_REVIEW_SHEET.png

Preserves render_r17a_figures.py unchanged. Zero internal stage codes.
"""
from __future__ import annotations

import csv
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from matplotlib.colors import ListedColormap
from PIL import Image

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 7.6,
    "axes.titlesize": 8.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.4,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "axes.edgecolor": "#333333",
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "text.color": "#1A1A1A",
})

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[1]
R16A = WT / "pilot/transfer/icme_r16a"
R16CR = WT / "pilot/transfer/icme_r16cr"
R16CS = WT / "pilot/transfer/icme_r16cs"
R16D = WT / "pilot/transfer/icme_r16d"
FIG_DIR = HERE / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Muted colorblind-safe Okabe-Ito palette
BLUE = "#0072B2"
SKY = "#56B4E9"
TEAL = "#2A9D8F"
ORANGE = "#D55E00"
AMBER = "#E69F00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
ROSE_SHADE = "#F4E1E1"
POS_SHADE = "#EBF5EE"
GRAY = "#5C646B"
LIGHT_GRAY = "#B8C0C8"
BLACK = "#1A1A1A"

# Ordered sequential palette for Preferred Allocation Matrix (N3 < N6 < N9)
SAND_N3 = "#E9DFC9"
TEAL_N6 = "#4C9A96"
NAVY_N9 = "#1D4E7A"


def _read_csv(p: pathlib.Path) -> list[dict[str, str]]:
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _style_grid(ax: plt.Axes, axis: str = "y") -> None:
    ax.set_axisbelow(True)
    ax.grid(axis=axis, linestyle="--", linewidth=0.55, color=LIGHT_GRAY, alpha=0.45)


def make_fig1() -> None:
    rows = [r for r in _read_csv(R16A / "FIG1_F1_ALLOC_CURVES.csv") if r["mode"] == "orig"]
    r16cr = json.loads((R16CR / "R16CR_SUMMARY.json").read_text(encoding="utf-8"))
    r16cs = json.loads((R16CS / "R16CS_SUMMARY.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(
        1, 3, figsize=(7.16, 2.52),
        gridspec_kw={"width_ratios": [1.08, 1.02, 1.08]},
        constrained_layout=True,
    )

    # ---- Panel A: NMSE curves with shaded unuseful regime ----
    ax = axes[0]
    _style_grid(ax, "y")
    x = np.array([0, 1, 2])
    xlabs = ["N3\n(3×120)", "N6\n(6×60)", "N9\n(9×40)"]
    sub_z = {r["allocation"]: float(r["zero_nmse"]) for r in rows if r["arm"] == "A"}
    sub_tm = {r["allocation"]: float(r["trainmean_nmse"]) for r in rows if r["arm"] == "A"}
    y_zero = sub_z["N3"]
    ymin, ymax = 0.9724, 0.9825
    ax.axhspan(y_zero, ymax, color=ROSE_SHADE, alpha=0.55, zorder=0)
    ax.axhline(y_zero, color=BLACK, linestyle="-.", linewidth=0.95, zorder=2, label="Zero (P ≡ 0)")
    ax.plot(
        x, [sub_tm[k] for k in ("N3", "N6", "N9")],
        color=GRAY, marker="x", linestyle="-", linewidth=0.85, markersize=4.0,
        zorder=3, label="Train mean",
    )
    for arm, lab, col, mk, ls in [
        ("A", "Adaptive CV", BLUE, "o", "-"),
        ("C_rho0.01", r"Matched df ($C_{\mathrm{df}}$)", ORANGE, "s", "--"),
        ("CV_1SE", "CV-1SE", GREEN, "^", ":"),
    ]:
        sub = {r["allocation"]: r for r in rows if r["arm"] == arm}
        ys = [float(sub[k]["nmse_mean"]) for k in ("N3", "N6", "N9")]
        ax.plot(
            x, ys, color=col, marker=mk, linestyle=ls, linewidth=1.35,
            markersize=4.3, zorder=4, label=lab,
        )
    ax.text(
        0.03, 0.97395, "Unuseful regime (worse than P ≡ 0)",
        fontsize=5.55, color="#7A3E3E", style="italic", va="bottom", ha="left",
    )
    ax.set_xticks(x, xlabs)
    ax.set_xlim(-0.22, 2.22)
    ax.set_ylim(ymin, ymax)
    ax.set_ylabel("Common-ref. NMSE")
    ax.set_title("A. Frozen CBraMod (n=13, hist.)", loc="left", pad=6)
    ax.legend(
        frameon=True, facecolor="white", edgecolor="none", framealpha=0.82,
        loc="upper right", ncol=1, handlelength=1.55, labelspacing=0.28, fontsize=5.65,
    )

    # ---- Panel B: Dot-and-mean strip plot for ΔG_{A-C} ----
    ax = axes[1]
    _style_grid(ax, "y")
    designs = ["Hist.\n(ref.)", "CV-only\n(3s)", "Alloc.\nnested", "Joint\nnested"]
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
    colors_b = [BLUE, SKY, ORANGE, PURPLE]
    xp = np.arange(len(designs))
    ax.axhline(0.0, color=GRAY, linewidth=0.75, linestyle="--", zorder=1)
    ax.axvline(0.5, color=LIGHT_GRAY, linewidth=0.95, linestyle="--", zorder=1)
    ax.text(0.0, 0.00528, "Single\nref.", ha="center", va="top", fontsize=5.4, color=GRAY)
    ax.text(2.0, 0.00528, "3-seed design audits", ha="center", va="top", fontsize=5.4, color=GRAY)

    for i, (m, pts, col) in enumerate(zip(means, raw_pts, colors_b)):
        # Range whisker across seeds
        if len(pts) > 1:
            ax.plot([xp[i], xp[i]], [min(pts), max(pts)], color=col, linewidth=1.2, alpha=0.65, zorder=2)
            offsets = np.linspace(-0.14, 0.14, len(pts))
            ax.scatter(
                xp[i] + offsets, pts, facecolors="white", edgecolors=col,
                s=22, linewidths=1.15, zorder=4,
                label="Individual seeds" if i == 1 else None,
            )
        # Mean horizontal tick + diamond
        ax.plot([xp[i] - 0.18, xp[i] + 0.18], [m, m], color=BLACK, linewidth=1.45, zorder=5)
        ax.scatter(
            [xp[i]], [m], color=col, edgecolor=BLACK, marker="D",
            s=30, linewidths=0.7, zorder=6,
            label="Mean (or single ref.)" if i == 0 else None,
        )

    ax.set_xticks(xp, designs)
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(-0.0024, 0.00545)
    ax.set_ylabel(r"CBraMod $\Delta G_{A-C_{\mathrm{df}}}$")
    ax.set_title("B. Readout contrast (n=13 paired)", loc="left", pad=6)
    ax.legend(frameon=False, loc="lower left", fontsize=5.65, handletextpad=0.35)

    # ---- Panel C: Ordered sequential Preferred Allocation Matrix ----
    ax = axes[2]
    row_labels = [
        "Hist. (boot 91.3%)",
        "CV-only (3 seeds)",
        "Alloc. s42",
        "Alloc. s1024",
        "Alloc. s3407",
        "Joint s42",
        "Joint s1024",
        "Joint s3407",
    ]
    col_labels = ["Adapt.", r"$C_{\mathrm{df}}$", "CV-1SE"]
    # N3=0 (light sand), N6=1 (medium teal), N9=2 (deep navy)
    mat = np.array([
        [2, 0, 1],
        [1, 0, 1],
        [1, 0, 0],
        [0, 0, 0],
        [0, 0, 1],
        [1, 0, 0],
        [0, 0, 0],
        [0, 0, 1],
    ])
    cmap = ListedColormap([SAND_N3, TEAL_N6, NAVY_N9])
    ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0, vmax=2)
    # Crisp white cell borders
    for r_i in range(mat.shape[0] + 1):
        ax.axhline(r_i - 0.5, color="white", linewidth=0.9)
    for c_i in range(mat.shape[1] + 1):
        ax.axvline(c_i - 0.5, color="white", linewidth=0.9)
    # Bold separator below Row 1 (Hist. boot 91.3%)
    ax.axhline(0.5, color=BLACK, linewidth=1.35, linestyle="--")
    txt_map = {0: "N3", 1: "N6", 2: "N9"}
    for r_i in range(mat.shape[0]):
        for c_i in range(mat.shape[1]):
            v = int(mat[r_i, c_i])
            ax.text(
                c_i, r_i, txt_map[v], ha="center", va="center",
                fontsize=6.5, fontweight="bold",
                color="white" if v == 2 else ("#0F2B29" if v == 1 else "#3D3528"),
            )
    ax.set_xticks(np.arange(3), col_labels)
    ax.set_yticks(np.arange(len(row_labels)), row_labels, fontsize=6.15)
    ax.set_title("C. Preferred alloc. (0/9 = N9)", loc="center", pad=6, fontsize=7.3)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.6)
        s.set_edgecolor("#444444")

    fig.savefig(FIG_DIR / "fig1_stability_vs_design.pdf")
    fig.savefig(FIG_DIR / "fig1_stability_vs_design.png", dpi=300)
    plt.close(fig)


def make_fig2() -> None:
    dec_rows = _read_csv(R16A / "FIG2B_F1_4TERM_DECOMP.csv")
    f1_ac = next(r for r in dec_rows if r["rep"] == "F1" and r["arm_a"] == "A" and r["arm_b"] == "C_rho0.01")
    tn = _read_csv(R16CR / "R16CR_TEMPORAL_NULL_TABLE.csv")
    dd = _read_csv(R16D / "R16D_DELTA_D_DECOMPOSITION.csv")
    ver = json.loads((R16D / "R16D_INDEPENDENT_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))

    r_orig_mean = float(np.mean([float(r["F1_A_r_N3"]) for r in tn if r["shift_mode"] == "orig_k0"]))
    r_rest_mean = float(np.mean([float(r["F1_A_r_N3"]) for r in tn if r["shift_mode"] == "restricted_9_111"]))

    fig, axes = plt.subplots(
        1, 3, figsize=(7.16, 2.52),
        gridspec_kw={"width_ratios": [1.14, 1.0, 1.0]},
        constrained_layout=True,
    )

    # ---- Panel A: 4-term decomposition of historical F1 ΔG_{A-C_df} ----
    ax = axes[0]
    _style_grid(ax, "y")
    terms = ["Mean\nenergy", "Temporal\nvar.", "Mean\nalign.", "Temporal\nalign."]
    vals_a = [
        float(f1_ac["Gdiff_mean_energy"]),
        float(f1_ac["Gdiff_temp_energy"]),
        float(f1_ac["Gdiff_mean_align"]),
        float(f1_ac["Gdiff_temp_align"]),
    ]
    cols_a = [ORANGE, AMBER, SKY, BLUE]
    xa = np.arange(len(terms))
    ax.axhline(0.0, color=GRAY, linewidth=0.75, linestyle="--", zorder=1)
    bars = ax.bar(xa, vals_a, width=0.58, color=cols_a, edgecolor=BLACK, linewidth=0.5, alpha=0.92, zorder=3)
    for bar, v in zip(bars, vals_a):
        va = "bottom" if v >= 0 else "top"
        dy = 0.00014 if v >= 0 else -0.00014
        ax.text(
            bar.get_x() + bar.get_width() / 2.0, v + dy,
            f"{v:+.5f}", ha="center", va=va, fontsize=5.35, fontweight="bold",
        )
    # Crisp callout badge with shifted temporal Pearson r drop
    ax.text(
        0.98, 0.96,
        f"Hist. total: {float(f1_ac['Gdiff_nmse']):+.5f}\n"
        f"Shifted r: {r_orig_mean:.3f} → {r_rest_mean:.4f}",
        transform=ax.transAxes, ha="right", va="top", fontsize=5.3,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F7F9FB", edgecolor=LIGHT_GRAY, linewidth=0.6),
    )
    ax.set_xticks(xa, terms)
    ax.set_ylim(-0.00145, 0.00535)
    ax.set_ylabel(r"Contribution to $\Delta G_{A-C_{\mathrm{df}}}$")
    ax.set_title("A. Hist. CBraMod energy breakdown", loc="left", pad=6)

    # ---- Panel B: Slopegraph of D (Original -> Shifted) ----
    ax = axes[1]
    _style_grid(ax, "y")
    d_orig = [float(r["D_orig"]) for r in dd]
    d_rest = [float(r["D_restricted"]) for r in dd]
    ymin_b, ymax_b = -0.00145, 0.00485
    ax.axhspan(0.0, ymax_b, color=POS_SHADE, alpha=0.55, zorder=0)
    ax.axhline(0.0, color=GRAY, linewidth=0.75, linestyle="--", zorder=1)
    for i in range(6):
        is_joint = i >= 3
        col = ORANGE if is_joint else BLUE
        mk = "s" if is_joint else "o"
        ls = "-" if is_joint else "--"
        ax.plot(
            [0, 1], [d_orig[i], d_rest[i]],
            color=col, marker=mk, linestyle=ls, linewidth=1.25, markersize=4.3,
            markeredgecolor=BLACK, markeredgewidth=0.4, zorder=3,
            label=("Joint (dep.)" if i == 3 else ("Alloc.-only (dep.)" if i == 0 else None)),
        )
    ax.text(
        0.5, 0.94, "6/6 runs rise\n(prefs persist 6/6)",
        transform=ax.transAxes, ha="center", va="top", fontsize=5.6,
        color="#1D5A36", fontweight="bold",
    )
    ax.set_xticks([0, 1], ["Original\n(k = 0)", "Shifted\n(k = 9…111)"])
    ax.set_xlim(-0.22, 1.22)
    ax.set_ylim(ymin_b, ymax_b)
    ax.set_ylabel(r"Interaction $D$")
    ax.set_title("B. Shifted D across 6 runs", loc="left", pad=6)
    ax.legend(frameon=False, loc="lower right", fontsize=5.65)

    # ---- Panel C: Joint 3-seed δD = δF1 - δC1 attribution ----
    ax = axes[2]
    _style_grid(ax, "y")
    jp = ver["pooled_delta_D_3seed_participant_avg"]["joint_historical"]
    vals = [jp["delta_D"]["mean"], jp["delta_F1"]["mean"], -jp["delta_C1"]["mean"]]
    ci_lo = [jp["delta_D"]["ci_low"], jp["delta_F1"]["ci_low"], -jp["delta_C1"]["ci_high"]]
    ci_hi = [jp["delta_D"]["ci_high"], jp["delta_F1"]["ci_high"], -jp["delta_C1"]["ci_low"]]
    yerr_lo = [vals[i] - ci_lo[i] for i in range(3)]
    yerr_hi = [ci_hi[i] - vals[i] for i in range(3)]
    xc = np.array([0, 1, 2])
    ax.axhline(0.0, color=GRAY, linewidth=0.75, linestyle="--", zorder=1)
    ax.bar(
        xc, vals, width=0.52, color=[GRAY, BLUE, ORANGE],
        edgecolor=BLACK, linewidth=0.55, alpha=0.88, zorder=3,
    )
    ax.errorbar(
        xc, vals, yerr=[yerr_lo, yerr_hi], fmt="none",
        ecolor=BLACK, elinewidth=1.0, capsize=3.0, zorder=4,
    )
    for i, v in enumerate(vals):
        ax.text(
            xc[i], ci_hi[i] + 0.00014, f"{v:+.5f}",
            ha="center", va="bottom", fontsize=5.5, fontweight="bold",
        )
    ax.text(
        0.5, 0.94, "89.0% descriptive C1 share\n(95% CIs cross 0)",
        transform=ax.transAxes, ha="center", va="top", fontsize=5.45,
        color="#7A3E10", style="italic",
    )
    ax.set_xticks(xc, [r"$\delta D$", r"$\delta F_1$", r"$-\delta C_1$"])
    ax.set_ylim(-0.00075, 0.00415)
    ax.set_ylabel("Joint 3-seed change")
    ax.set_title(r"C. $\delta D = \delta F_1 - \delta C_1$ (95% CI)", loc="left", pad=6)

    fig.savefig(FIG_DIR / "fig2_temporal_and_delta_d.pdf")
    fig.savefig(FIG_DIR / "fig2_temporal_and_delta_d.png", dpi=300)
    plt.close(fig)


def make_fig3() -> None:
    rows = _read_csv(R16A / "FIG3_SYNTHETIC_REVERSALS_REGRET.csv")
    fig, axes = plt.subplots(
        1, 2, figsize=(7.16, 2.68), sharey=True,
        gridspec_kw={"width_ratios": [1.38, 1.0]},
        constrained_layout=True,
    )

    y = np.arange(len(rows))
    labs = []
    for r in rows:
        t_clean = r["teacher"].replace("common_balanced", "Balanced").replace("F1_planted", "Planted CBraMod")
        def _clean_arm(name: str) -> str:
            return {
                "A": "Adaptive",
                "C_rho0.01": r"$C_{\mathrm{df}}$",
                "fixed_norm100": "Fixed-100",
                "CV_1SE": "CV-1SE",
            }.get(name, name)
        a_c, b_c = _clean_arm(r["arm_a"]), _clean_arm(r["arm_b"])
        tag = " [offset-dep.]" if r["mechanism_class"] == "feature_offset_dependent" else ""
        labs.append(f"{t_clean} ({r['snr_stratum']}){tag}\n{a_c} vs. {b_c}")

    # ---- Panel A: Signed diverging dumbbell plot across G = 0 ----
    ax = axes[0]
    _style_grid(ax, "x")
    ax.axvline(0.0, color=BLACK, linewidth=0.85, linestyle="--", zorder=2)
    off_dy = 0.14
    for i, r in enumerate(rows):
        ga_o, gb_o = float(r["ga_orig"]), float(r["gb_orig"])
        ga_f, gb_f = float(r["ga_offset"]), float(r["gb_offset"])
        # Original (solid line, filled markers)
        ax.plot([ga_o, gb_o], [i - off_dy, i - off_dy], color="#444444", linewidth=1.3, zorder=3)
        ax.scatter(
            [ga_o], [i - off_dy], color=BLUE, edgecolor=BLACK, s=30, linewidths=0.6,
            marker="o", zorder=4, label=r"Orig. $G_a$" if i == 0 else None,
        )
        ax.scatter(
            [gb_o], [i - off_dy], color=ORANGE, edgecolor=BLACK, s=32, linewidths=0.6,
            marker="s", zorder=4, label=r"Orig. $G_b$" if i == 0 else None,
        )
        # Offset-removed (dashed line, hollow markers)
        ax.plot([ga_f, gb_f], [i + off_dy, i + off_dy], color=GRAY, linewidth=0.95, linestyle=":", zorder=2)
        ax.scatter(
            [ga_f], [i + off_dy], facecolors="white", edgecolors=BLUE, s=26, linewidths=1.1,
            marker="o", zorder=4, label=r"Offset-rem. $G_a$" if i == 0 else None,
        )
        ax.scatter(
            [gb_f], [i + off_dy], facecolors="white", edgecolors=ORANGE, s=28, linewidths=1.1,
            marker="s", zorder=4, label=r"Offset-rem. $G_b$" if i == 0 else None,
        )

    ax.text(-0.011, -0.58, "← favors N3", fontsize=5.6, color=GRAY, ha="left", va="center")
    ax.text(0.002, -0.58, "favors N6/N9 →", fontsize=5.6, color=GRAY, ha="left", va="center")
    ax.set_yticks(y, labs, fontsize=6.05)
    ax.invert_yaxis()
    ax.set_xlim(-0.0125, 0.052)
    ax.set_xlabel(r"Signed endpoint gain $G = \mathrm{NMSE}_{N3} - \mathrm{NMSE}_{\mathrm{high}}$")
    ax.set_title("A. Signed strict reversals across G = 0", loc="left", pad=6)
    ax.legend(
        frameon=True, facecolor="white", edgecolor=LIGHT_GRAY, framealpha=0.92,
        loc="upper right", ncol=1, fontsize=5.55, handletextpad=0.35, labelspacing=0.3,
        borderpad=0.35,
    )

    # ---- Panel B: Directional relative regret (%) with shared y-axis ----
    ax = axes[1]
    _style_grid(ax, "x")
    rab = [100.0 * float(r["rel_min_ab_orig"]) for r in rows]
    rba = [100.0 * float(r["rel_min_ba_orig"]) for r in rows]
    b1 = ax.barh(
        y - 0.17, rab, height=0.32, color=TEAL, edgecolor=BLACK, linewidth=0.45,
        label=r"Choose $N_a^*$ under $b$", zorder=3,
    )
    b2 = ax.barh(
        y + 0.17, rba, height=0.32, color=PURPLE, edgecolor=BLACK, linewidth=0.45,
        label=r"Choose $N_b^*$ under $a$", zorder=3,
    )
    for bar, v in list(zip(b1, rab)) + list(zip(b2, rba)):
        if v >= 5.0:
            ax.text(
                v + 0.12, bar.get_y() + bar.get_height() / 2.0,
                f"{v:.2f}%", ha="left", va="center", fontsize=5.6, fontweight="bold",
            )
    ax.set_xlim(0.0, 6.85)
    ax.set_xlabel("Relative regret vs. optimum (%)")
    ax.set_title("B. Directional allocation regret (%)", loc="left", pad=6)
    ax.tick_params(axis="y", left=False)
    ax.legend(
        frameon=True, facecolor="white", edgecolor="none", framealpha=0.88,
        loc="upper right", fontsize=5.7, handletextpad=0.4,
    )

    fig.savefig(FIG_DIR / "fig3_synthetic_reversals.pdf")
    fig.savefig(FIG_DIR / "fig3_synthetic_reversals.png", dpi=300)
    plt.close(fig)


def make_review_sheet() -> None:
    imgs = [
        Image.open(FIG_DIR / "fig1_stability_vs_design.png"),
        Image.open(FIG_DIR / "fig2_temporal_and_delta_d.png"),
        Image.open(FIG_DIR / "fig3_synthetic_reversals.png"),
    ]
    w = max(im.width for im in imgs)
    pad = 36
    h = sum(im.height for im in imgs) + pad * (len(imgs) + 1)
    sheet = Image.new("RGB", (w + 2 * pad, h), "white")
    y_cur = pad
    for im in imgs:
        sheet.paste(im, (pad, y_cur))
        y_cur += im.height + pad
    sheet.save(HERE / "R18_VISUAL_REVIEW_SHEET.png")


def main() -> int:
    make_fig1()
    make_fig2()
    make_fig3()
    make_review_sheet()
    print("[r18-fig] Rendered fig1, fig2, fig3 PDF/PNG + R18_VISUAL_REVIEW_SHEET.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
