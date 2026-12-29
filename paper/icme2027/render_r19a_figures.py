#!/usr/bin/env python3
"""ICME-R19A: Redesign Figs. 2-4 to match figures/fig1_mechanism.pdf aesthetics.

Reads strictly from existing verified public-safe artifacts under:
  - pilot/transfer/icme_r16a/
  - pilot/transfer/icme_r16cr/
  - pilot/transfer/icme_r16cs/
  - pilot/transfer/icme_r16d/
  - pilot/transfer/icme_r18x/
  - pilot/transfer/icme_r18xv/

Outputs true vector PDF (TrueType CID Type 42, zero Type 3), SVG, and 300-DPI PNG:
  paper/icme2027/figures/fig2_stability_vs_design.{pdf,svg,png}
  paper/icme2027/figures/fig3_temporal_and_delta_d.{pdf,svg,png}
  paper/icme2027/figures/fig4_synthetic_reversals.{pdf,svg,png}
plus combined QA sheet:
  paper/icme2027/R19A_VISUAL_REVIEW_SHEET.png

Leaves figures/fig1_mechanism.pdf, render_r17a_figures.py, and
render_r18_figures.py strictly untouched.
"""
from __future__ import annotations

import csv
import json
import pathlib
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from PIL import Image

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "font.size": 7.4,
    "axes.titlesize": 8.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7.1,
    "ytick.labelsize": 7.1,
    "legend.fontsize": 6.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "axes.edgecolor": "#46545B",
    "xtick.color": "#2C3A40",
    "ytick.color": "#2C3A40",
    "text.color": "#2C3A40",
})

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[1]
R16A = WT / "pilot/transfer/icme_r16a"
R16CR = WT / "pilot/transfer/icme_r16cr"
R16CS = WT / "pilot/transfer/icme_r16cs"
R16D = WT / "pilot/transfer/icme_r16d"
R18XV = WT / "pilot/transfer/icme_r18xv"
FIG_DIR = HERE / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Muted slate/stone palette matched to figures/fig1_mechanism.pdf (grayscale-safe)
INK = "#2C3A40"
SLATE_DARK = "#364C56"
SLATE_MID = "#5D767E"
SLATE_LIGHT = "#A8BDC4"
SLATE_MIST = "#DCE4E7"
STONE_DARK = "#7D7B73"
STONE_MID = "#A6A39B"
STONE_LIGHT = "#EAEAE5"
TERRA = "#9C6152"       # muted warm accent (always paired with shape/hatch/text)
TERRA_MIST = "#F1E8E5"
DIVIDER = "#C4CCCF"
GRID = "#D4DADC"

FIG_W = 7.08  # exact printed \textwidth (510 pt) matching fig1_mechanism.pdf


def _read_csv(p: pathlib.Path) -> list[dict[str, str]]:
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _style_grid(ax: plt.Axes, axis: str = "y") -> None:
    ax.set_axisbelow(True)
    ax.grid(axis=axis, linestyle="--", linewidth=0.5, color=GRID, alpha=0.85)


def make_fig2() -> None:
    rows = [r for r in _read_csv(R16A / "FIG1_F1_ALLOC_CURVES.csv") if r["mode"] == "orig"]
    r16cr = json.loads((R16CR / "R16CR_SUMMARY.json").read_text(encoding="utf-8"))
    r16cs = json.loads((R16CS / "R16CS_SUMMARY.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(
        1, 3, figsize=(FIG_W, 2.38),
        gridspec_kw={"width_ratios": [1.08, 1.00, 1.08]},
        constrained_layout=True,
    )

    # ---- Panel A: NMSE curves ----
    ax = axes[0]
    _style_grid(ax, "y")
    x = np.array([0, 1, 2])
    xlabs = ["N3\n(3×120)", "N6\n(6×60)", "N9\n(9×40)"]
    sub_z = {r["allocation"]: float(r["zero_nmse"]) for r in rows if r["arm"] == "A"}
    sub_tm = {r["allocation"]: float(r["trainmean_nmse"]) for r in rows if r["arm"] == "A"}
    y_zero = sub_z["N3"]
    ymin, ymax = 0.9724, 0.9826
    ax.axhspan(y_zero, ymax, color=TERRA_MIST, alpha=0.72, zorder=0)
    ax.axhline(y_zero, color=INK, linestyle="-.", linewidth=0.9, zorder=2, label="Zero (P ≡ 0)")
    ax.plot(
        x, [sub_tm[k] for k in ("N3", "N6", "N9")],
        color=STONE_MID, marker="x", linestyle="-", linewidth=0.85, markersize=4.0,
        zorder=3, label="Train mean",
    )
    for arm, lab, col, mk, ls in [
        ("A", "Adaptive CV", SLATE_DARK, "o", "-"),
        ("C_rho0.01", r"Matched df ($C_{\mathrm{df}}$)", TERRA, "s", "--"),
        ("CV_1SE", "CV-1SE", SLATE_MID, "^", ":"),
    ]:
        sub = {r["allocation"]: r for r in rows if r["arm"] == arm}
        ys = [float(sub[k]["nmse_mean"]) for k in ("N3", "N6", "N9")]
        ax.plot(
            x, ys, color=col, marker=mk, linestyle=ls, linewidth=1.35,
            markersize=4.4, zorder=4, label=lab,
        )
    ax.text(
        0.03, 0.9738, "Above zero baseline",
        fontsize=6.2, color=TERRA, style="italic", va="bottom", ha="left",
    )
    ax.set_xticks(x, xlabs)
    ax.set_xlim(-0.22, 2.22)
    ax.set_ylim(ymin, ymax)
    ax.set_ylabel("Common-ref. NMSE")
    ax.set_title("A. Allocation curves (n=13)", loc="left", pad=6)
    ax.legend(
        frameon=True, facecolor="white", edgecolor=DIVIDER, framealpha=0.92,
        loc="upper right", handlelength=1.6, labelspacing=0.28, fontsize=6.1,
        borderpad=0.32,
    )

    # ---- Panel B: Dot-and-mean strip plot for ΔG_{A-C_df} ----
    ax = axes[1]
    _style_grid(ax, "y")
    designs = ["Hist.\n(ref.)", "CV-only\n(3×)", "Alloc.\nnested", "Joint\nnested"]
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
    cols_b = [SLATE_DARK, SLATE_MID, STONE_DARK, TERRA]
    mks_b = ["D", "D", "D", "D"]
    xp = np.arange(len(designs))
    ax.axhline(0.0, color=STONE_MID, linewidth=0.8, linestyle="--", zorder=1)
    ax.axvline(0.5, color=DIVIDER, linewidth=0.95, linestyle="--", zorder=1)
    ax.text(0.0, 0.00525, "Single", ha="center", va="top", fontsize=6.0, color=STONE_DARK)
    ax.text(2.0, 0.00525, "3-seed audits", ha="center", va="top", fontsize=6.0, color=STONE_DARK)

    for i, (m, pts, col, mk) in enumerate(zip(means, raw_pts, cols_b, mks_b)):
        if len(pts) > 1:
            ax.plot([xp[i], xp[i]], [min(pts), max(pts)], color=col, linewidth=1.2, alpha=0.7, zorder=2)
            offsets = np.linspace(-0.45, -0.17, len(pts))
            ax.scatter(
                xp[i] + offsets, pts, facecolors="white", edgecolors=col,
                s=24, linewidths=1.15, zorder=4,
                label="Seed (42/1024/3407)" if i == 1 else None,
            )
        ax.plot([xp[i] - 0.18, xp[i] + 0.18], [m, m], color=INK, linewidth=1.45, zorder=3)
        ax.scatter(
            [xp[i]], [m], color=col, edgecolor=INK, marker=mk,
            s=32, linewidths=0.65, zorder=6,
            label="Mean (or single ref.)" if i == 0 else None,
        )

    ax.set_xticks(xp, designs)
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(-0.00245, 0.00555)
    ax.set_ylabel(r"CBraMod $\Delta G_{A-C_{\mathrm{df}}}$")
    ax.set_title(r"B. Readout contrast ($\Delta G$)", loc="left", pad=6)
    ax.legend(
        frameon=True, facecolor="white", edgecolor=DIVIDER, framealpha=0.92,
        loc="upper right", bbox_to_anchor=(0.99, 0.90), fontsize=5.8,
        handletextpad=0.35, borderpad=0.28,
    )

    # ---- Panel C: True vector Rectangle matrix (0 raster images!) ----
    from matplotlib.patches import Rectangle
    ax = axes[2]
    row_labels = [
        "Hist. (91.3%*)",
        "CV-only (3×)",
        "Alloc. s42",
        "Alloc. s1024",
        "Alloc. s3407",
        "Joint s42",
        "Joint s1024",
        "Joint s3407",
    ]
    col_labels = ["Adapt.", r"$C_{\mathrm{df}}$", "CV-1SE"]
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
    fill_map = {0: STONE_LIGHT, 1: SLATE_LIGHT, 2: SLATE_DARK}
    txt_map = {0: "N3", 1: "N6", 2: "N9"}
    n_rows, n_cols = mat.shape
    for r_i in range(n_rows):
        for c_i in range(n_cols):
            v = int(mat[r_i, c_i])
            rect = Rectangle(
                (c_i - 0.5, r_i - 0.5), 1.0, 1.0,
                facecolor=fill_map[v], edgecolor="white", linewidth=1.0, zorder=1,
            )
            ax.add_patch(rect)
            ax.text(
                c_i, r_i, txt_map[v], ha="center", va="center",
                fontsize=7.1, fontweight="bold",
                color="white" if v == 2 else (INK if v == 1 else "#4B4942"),
                zorder=2,
            )
    ax.axhline(0.5, color=INK, linewidth=1.4, linestyle="--", zorder=3)
    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)
    ax.set_xticks(np.arange(n_cols), col_labels)
    ax.set_yticks(np.arange(n_rows), row_labels, fontsize=6.9)
    ax.tick_params(length=0)
    ax.set_title("C. Preferred (0/9 alt. = N9)", loc="left", pad=6)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.65)
        s.set_edgecolor("#46545B")

    fig.savefig(FIG_DIR / "fig2_stability_vs_design.pdf")
    fig.savefig(FIG_DIR / "fig2_stability_vs_design.svg")
    fig.savefig(FIG_DIR / "fig2_stability_vs_design.png", dpi=300)
    plt.close(fig)


def make_fig3() -> None:
    dec_rows = _read_csv(R16A / "FIG2B_F1_4TERM_DECOMP.csv")
    f1_ac = next(r for r in dec_rows if r["rep"] == "F1" and r["arm_a"] == "A" and r["arm_b"] == "C_rho0.01")
    dd = _read_csv(R16D / "R16D_DELTA_D_DECOMPOSITION.csv")
    ver = json.loads((R16D / "R16D_INDEPENDENT_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
    ra = json.loads((R18XV / "R18XV_REAL_DATA_AUDIT.json").read_text(encoding="utf-8"))

    r_drop_pct = ra["pearson_r_restricted_shift"]["collapse_pct"]
    r_d_orig = ra["pearson_r_restricted_shift"]["mean_abs_D_r_orig"]
    r_d_shift = ra["pearson_r_restricted_shift"]["mean_abs_D_r_shift_expectation"]

    fig, axes = plt.subplots(
        1, 3, figsize=(FIG_W, 2.38),
        gridspec_kw={"width_ratios": [1.14, 1.0, 1.0]},
        constrained_layout=True,
    )

    # ---- Panel A: 4-term decomposition ----
    ax = axes[0]
    _style_grid(ax, "y")
    terms = ["Mean\nenergy", "Temp.\nvar.", "Mean\nalign.", "Temp.\nalign."]
    vals_a = [
        float(f1_ac["Gdiff_mean_energy"]),
        float(f1_ac["Gdiff_temp_energy"]),
        float(f1_ac["Gdiff_mean_align"]),
        float(f1_ac["Gdiff_temp_align"]),
    ]
    cols_a = [STONE_DARK, STONE_MID, SLATE_LIGHT, SLATE_DARK]
    hatches_a = ["", "//", "", "\\\\"]
    xa = np.arange(len(terms))
    ax.axhline(0.0, color=STONE_MID, linewidth=0.75, linestyle="--", zorder=1)
    bars = ax.bar(
        xa, vals_a, width=0.58, color=cols_a, edgecolor=INK,
        linewidth=0.55, alpha=0.95, zorder=3,
    )
    for bar, v, h in zip(bars, vals_a, hatches_a):
        bar.set_hatch(h)
        va = "bottom" if v >= 0 else "top"
        dy = 0.00014 if v >= 0 else -0.00014
        ax.text(
            bar.get_x() + bar.get_width() / 2.0, v + dy,
            f"{v:+.5f}", ha="center", va=va, fontsize=5.8, fontweight="bold",
        )
    ax.text(
        0.97, 0.96,
        f"Total: {float(f1_ac['Gdiff_nmse']):+.5f}\n"
        f"|D^(r)|: −{r_drop_pct:.1f}%",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.4,
        bbox=dict(boxstyle="round,pad=0.28", facecolor=STONE_LIGHT, edgecolor=DIVIDER, linewidth=0.6),
    )
    ax.set_xticks(xa, terms)
    ax.set_ylim(-0.00148, 0.00585)
    ax.set_ylabel(r"Contribution to $\Delta G_{A-C_{\mathrm{df}}}$")
    ax.set_title("A. Energy decomposition", loc="left", pad=6)

    # ---- Panel B: Slopegraph of D (k=0 -> k=9..111) ----
    ax = axes[1]
    _style_grid(ax, "y")
    d_orig = [float(r["D_orig"]) for r in dd]
    d_rest = [float(r["D_restricted"]) for r in dd]
    ymin_b, ymax_b = -0.00145, 0.00495
    ax.axhspan(0.0, ymax_b, color=SLATE_MIST, alpha=0.62, zorder=0)
    ax.axhline(0.0, color=STONE_MID, linewidth=0.75, linestyle="--", zorder=1)
    for i in range(6):
        is_joint = i >= 3
        col = TERRA if is_joint else SLATE_DARK
        mk = "s" if is_joint else "o"
        ls = "-" if is_joint else "--"
        ax.plot(
            [0, 1], [d_orig[i], d_rest[i]],
            color=col, marker=mk, linestyle=ls, linewidth=1.3, markersize=4.4,
            markeredgecolor=INK, markeredgewidth=0.45, zorder=3,
            label=("Joint (dep.)" if i == 3 else ("Alloc.-only (dep.)" if i == 0 else None)),
        )
    ax.text(
        0.5, 0.94, "6/6 rise",
        transform=ax.transAxes, ha="center", va="top", fontsize=7.0,
        color=SLATE_DARK, fontweight="bold",
    )
    ax.set_xticks([0, 1], ["Original\n(k = 0)", "Avg. shift\n(k = 9…111)"])
    ax.set_xlim(-0.22, 1.22)
    ax.set_ylim(ymin_b, ymax_b)
    ax.set_ylabel(r"NMSE interaction $D$")
    ax.set_title("B. Shifted NMSE D (6 runs)", loc="left", pad=6)
    ax.legend(frameon=False, loc="lower right", fontsize=6.1)

    # ---- Panel C: Joint 3-seed δD = δF1 − δC1 ----
    ax = axes[2]
    _style_grid(ax, "y")
    jp = ver["pooled_delta_D_3seed_participant_avg"]["joint_historical"]
    vals = [jp["delta_D"]["mean"], jp["delta_F1"]["mean"], -jp["delta_C1"]["mean"]]
    ci_lo = [jp["delta_D"]["ci_low"], jp["delta_F1"]["ci_low"], -jp["delta_C1"]["ci_high"]]
    ci_hi = [jp["delta_D"]["ci_high"], jp["delta_F1"]["ci_high"], -jp["delta_C1"]["ci_low"]]
    yerr_lo = [vals[i] - ci_lo[i] for i in range(3)]
    yerr_hi = [ci_hi[i] - vals[i] for i in range(3)]
    xc = np.array([0, 1, 2])
    ax.axhline(0.0, color=STONE_MID, linewidth=0.75, linestyle="--", zorder=1)
    bars_c = ax.bar(
        xc, vals, width=0.52, color=[STONE_MID, SLATE_DARK, TERRA],
        edgecolor=INK, linewidth=0.55, alpha=0.92, zorder=3,
    )
    for bar, h in zip(bars_c, ["", "//", ""]):
        bar.set_hatch(h)
    ax.errorbar(
        xc, vals, yerr=[yerr_lo, yerr_hi], fmt="none",
        ecolor=INK, elinewidth=1.05, capsize=3.0, zorder=4,
    )
    for i, v in enumerate(vals):
        ax.text(
            xc[i], ci_hi[i] + 0.00014, f"{v:+.5f}",
            ha="center", va="bottom", fontsize=6.5, fontweight="bold",
        )
    ax.set_xticks(xc, [r"$\delta D$", r"$\delta F_1$", r"$-\delta C_1$"])
    ax.set_ylim(-0.00075, 0.00405)
    ax.set_ylabel("Joint 3-seed change")
    ax.set_title(r"C. $\delta D = \delta F_1 - \delta C_1$ (95% CI)", loc="left", pad=6)

    fig.savefig(FIG_DIR / "fig3_temporal_and_delta_d.pdf")
    fig.savefig(FIG_DIR / "fig3_temporal_and_delta_d.svg")
    fig.savefig(FIG_DIR / "fig3_temporal_and_delta_d.png", dpi=300)
    plt.close(fig)


def make_fig4() -> None:
    rows = _read_csv(R16A / "FIG3_SYNTHETIC_REVERSALS_REGRET.csv")
    fig, axes = plt.subplots(
        1, 2, figsize=(FIG_W, 2.58), sharey=True,
        gridspec_kw={"width_ratios": [1.35, 0.98]},
        constrained_layout=False,
    )
    fig.subplots_adjust(left=0.345, right=0.985, top=0.87, bottom=0.19, wspace=0.06)

    def _clean_arm(name: str) -> str:
        return {
            "A": "Adaptive",
            "C_rho0.01": r"$C_{\mathrm{df}}$",
            "fixed_norm100": "Fixed-100",
            "CV_1SE": "CV-1SE",
        }.get(name, name)

    y = np.arange(len(rows))
    pair_labs = []
    for r in rows:
        dag = "†" if r["mechanism_class"] == "feature_offset_dependent" else ""
        pair_labs.append(f"{_clean_arm(r['arm_a'])} vs. {_clean_arm(r['arm_b'])}{dag}")

    # Group backgrounds for the three teacher settings without repeated row labels
    for ax in axes:
        ax.axhspan(-0.5, 0.5, color=SLATE_MIST, alpha=0.40, zorder=0)
        ax.axhspan(1.5, 5.5, color=STONE_LIGHT, alpha=0.55, zorder=0)
        ax.axhline(0.5, color=DIVIDER, linewidth=0.8, zorder=1)
        ax.axhline(1.5, color=DIVIDER, linewidth=0.8, zorder=1)

    # Dedicated left group-label column (zero overlap with pair tick labels!)
    for y_pos, glabel in [
        (0.0, "Balanced\n(strong)"),
        (1.0, "Planted F₁\n(mod.)"),
        (3.5, "Planted F₁\n(strong)"),
    ]:
        axes[0].text(
            -0.50, y_pos, glabel, transform=axes[0].get_yaxis_transform(),
            ha="right", va="center", fontsize=6.8, fontweight="bold",
            color=SLATE_DARK, clip_on=False,
        )
    # Subtle vertical separator between group column and pair labels
    axes[0].plot(
        [-0.46, -0.46], [-0.45, 5.45],
        transform=axes[0].get_yaxis_transform(),
        color=DIVIDER, linewidth=0.8, clip_on=False,
    )

    # ---- Panel A: Diverging dumbbell ----
    ax = axes[0]
    _style_grid(ax, "x")
    ax.axvline(0.0, color=INK, linewidth=0.85, linestyle="--", zorder=2)
    off_dy = 0.14
    for i, r in enumerate(rows):
        ga_o, gb_o = float(r["ga_orig"]), float(r["gb_orig"])
        ga_f, gb_f = float(r["ga_offset"]), float(r["gb_offset"])
        ax.plot([ga_o, gb_o], [i - off_dy, i - off_dy], color=INK, linewidth=1.25, zorder=3)
        ax.scatter(
            [ga_o], [i - off_dy], color=SLATE_DARK, edgecolor=INK, s=30, linewidths=0.55,
            marker="o", zorder=4, label=r"Orig. $G_a$" if i == 0 else None,
        )
        ax.scatter(
            [gb_o], [i - off_dy], color=TERRA, edgecolor=INK, s=32, linewidths=0.55,
            marker="s", zorder=4, label=r"Orig. $G_b$" if i == 0 else None,
        )
        ax.plot([ga_f, gb_f], [i + off_dy, i + off_dy], color=STONE_DARK, linewidth=0.95, linestyle=":", zorder=2)
        ax.scatter(
            [ga_f], [i + off_dy], facecolors="white", edgecolors=SLATE_DARK, s=26, linewidths=1.1,
            marker="o", zorder=4, label=r"Offset-rem. $G_a$" if i == 0 else None,
        )
        ax.scatter(
            [gb_f], [i + off_dy], facecolors="white", edgecolors=TERRA, s=28, linewidths=1.1,
            marker="s", zorder=4, label=r"Offset-rem. $G_b$" if i == 0 else None,
        )

    ax.text(-0.0115, -0.58, "← favors N3", fontsize=6.4, color=STONE_DARK, ha="left", va="center")
    ax.text(0.002, -0.58, "favors N9 →", fontsize=6.4, color=STONE_DARK, ha="left", va="center")
    ax.set_yticks(y, pair_labs, fontsize=6.8)
    ax.invert_yaxis()
    ax.set_xlim(-0.0128, 0.052)
    ax.set_xlabel(r"Endpoint gain $G = \mathrm{NMSE}_{N3} - \mathrm{NMSE}_{N9}$")
    ax.set_title("A. Endpoint gains", loc="left", pad=6)
    ax.legend(
        frameon=True, facecolor="white", edgecolor=DIVIDER, framealpha=0.94,
        loc="upper right", fontsize=5.95, handletextpad=0.35, labelspacing=0.28,
        borderpad=0.32,
    )

    # ---- Panel B: Directional relative regret (%) ----
    ax = axes[1]
    _style_grid(ax, "x")
    rab = [100.0 * float(r["rel_min_ab_orig"]) for r in rows]
    rba = [100.0 * float(r["rel_min_ba_orig"]) for r in rows]
    b1 = ax.barh(
        y - 0.17, rab, height=0.32, color=SLATE_MID, edgecolor=INK, linewidth=0.45,
        label=r"Choose $N_a^*$ under $b$", zorder=3,
    )
    b2 = ax.barh(
        y + 0.17, rba, height=0.32, color=STONE_LIGHT, edgecolor=INK, linewidth=0.5,
        hatch="///", label=r"Choose $N_b^*$ under $a$", zorder=3,
    )
    for bar, v in list(zip(b1, rab)) + list(zip(b2, rba)):
        if v >= 5.0:
            ax.text(
                v + 0.12, bar.get_y() + bar.get_height() / 2.0,
                f"{v:.2f}%", ha="left", va="center", fontsize=6.05, fontweight="bold",
            )
    ax.set_xlim(0.0, 6.85)
    ax.set_xlabel("Relative regret vs. optimum (%)")
    ax.set_title("B. Directional regret (%)", loc="left", pad=6)
    ax.tick_params(axis="y", left=False)
    ax.legend(
        frameon=True, facecolor="white", edgecolor=DIVIDER, framealpha=0.92,
        loc="upper right", fontsize=6.05, handletextpad=0.4,
    )

    fig.savefig(FIG_DIR / "fig4_synthetic_reversals.pdf")
    fig.savefig(FIG_DIR / "fig4_synthetic_reversals.svg")
    fig.savefig(FIG_DIR / "fig4_synthetic_reversals.png", dpi=300)
    plt.close(fig)


def make_review_sheet() -> None:
    tmp = pathlib.Path("/tmp/r19a_inspect")
    tmp.mkdir(parents=True, exist_ok=True)
    f1_png = tmp / "fig1_mech_sheet.png"
    subprocess.run(
        ["pdftoppm", "-png", "-r", "300", "-singlefile", str(FIG_DIR / "fig1_mechanism.pdf"), str(f1_png.with_suffix(""))],
        check=True,
    )
    imgs = [
        Image.open(f1_png),
        Image.open(FIG_DIR / "fig2_stability_vs_design.png"),
        Image.open(FIG_DIR / "fig3_temporal_and_delta_d.png"),
        Image.open(FIG_DIR / "fig4_synthetic_reversals.png"),
    ]
    w = max(im.width for im in imgs)
    pad = 40
    h = sum(im.height for im in imgs) + pad * (len(imgs) + 1)
    sheet = Image.new("RGB", (w + 2 * pad, h), "white")
    y_cur = pad
    for im in imgs:
        sheet.paste(im, (pad, y_cur))
        y_cur += im.height + pad
    sheet.save(HERE / "R19A_VISUAL_REVIEW_SHEET.png")


def main() -> int:
    make_fig2()
    make_fig3()
    make_fig4()
    make_review_sheet()
    print("[r19a] Rendered fig2, fig3, fig4 (PDF/SVG/PNG) + R19A_VISUAL_REVIEW_SHEET.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
