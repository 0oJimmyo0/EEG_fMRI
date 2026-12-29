#!/usr/bin/env python3
"""ICME-R21B: Redesign Figures 2-4 from verified public-safe source artifacts.

Reads only existing verified public-safe artifacts under pilot/transfer/:
  - icme_r16a/FIG1_F1_ALLOC_CURVES.csv
  - icme_r16a/FIG2B_F1_4TERM_DECOMP.csv
  - icme_r16a/FIG3_SYNTHETIC_REVERSALS_REGRET.csv
  - icme_r16d/R16D_DELTA_D_DECOMPOSITION.csv
  - icme_r16d/R16D_INDEPENDENT_VERIFICATION_RECEIPT.json
  - icme_r19b0/R19B1_GATE1_REPLAY.json
  - icme_r20c/R20C_DS007216_PER_SEED.csv
  - icme_r20c/R20C_DS007216_SUMMARY.json
  - icme_r20c/R20C_P6B1_PAIR_AUDIT.csv

Writes true vector PDF (TrueType CID Type 42, zero Type 3), SVG, 300-DPI PNG:
  figures/fig2_stability_vs_design.{pdf,svg,png}
  figures/fig3_temporal_and_delta_d.{pdf,svg,png}
  figures/fig4_synthetic_reversals.{pdf,svg,png}
and the exact plotted data record:
  pilot/transfer/icme_r21b/R21B_FIGURE_DATA.json
plus a composite visual-review sheet:
  R21B_VISUAL_REVIEW_SHEET.png

Leaves figures/fig1_mechanism.pdf byte-identically untouched.
The two pre-existing user typography edits in render_r19a_figures.py
(math notation for |D^(r)| and non-overlapping direction labels) are
reconciled here in the redesigned Figures 3 and 4.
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
from matplotlib.patches import Patch
from PIL import Image

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "font.size": 7.2,
    "axes.titlesize": 7.9,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.2,
    "xtick.labelsize": 6.7,
    "ytick.labelsize": 6.7,
    "legend.fontsize": 6.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.65,
    "axes.edgecolor": "#46545B",
    "xtick.color": "#2C3A40",
    "ytick.color": "#2C3A40",
    "text.color": "#2C3A40",
})

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[1]
P = WT / "pilot/transfer"
R16A = P / "icme_r16a"
R16D = P / "icme_r16d"
R19B0 = P / "icme_r19b0"
R20C = P / "icme_r20c"
R21B = P / "icme_r21b"
FIG_DIR = HERE / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
R21B.mkdir(parents=True, exist_ok=True)

# Muted slate/stone palette matched to figures/fig1_mechanism.pdf (grayscale-safe)
INK = "#2C3A40"
SLATE_DARK = "#364C56"
SLATE_MID = "#5D767E"
SLATE_LIGHT = "#A8BDC4"
SLATE_MIST = "#DCE4E7"
STONE_DARK = "#7D7B73"
STONE_MID = "#A6A39B"
STONE_LIGHT = "#EAEAE5"
TERRA = "#9C6152"
TERRA_MIST = "#F1E8E5"
DIVIDER = "#C4CCCF"
GRID = "#D4DADC"

FIG_W = 7.08  # exact printed \textwidth (510 pt) matching fig1_mechanism.pdf


def _read_csv(p: pathlib.Path) -> list[dict[str, str]]:
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _style_grid(ax: plt.Axes, axis: str = "y") -> None:
    ax.set_axisbelow(True)
    ax.grid(axis=axis, linestyle="--", linewidth=0.45, color=GRID, alpha=0.85)


def make_fig2(data_out: dict) -> None:
    curves = [r for r in _read_csv(R16A / "FIG1_F1_ALLOC_CURVES.csv") if r["mode"] == "orig"]
    seeds_raw = _read_csv(R20C / "R20C_DS007216_PER_SEED.csv")
    summary = json.loads((R20C / "R20C_DS007216_SUMMARY.json").read_text(encoding="utf-8"))

    arms = [
        ("A", "Adaptive CV", SLATE_DARK, "o", "-"),
        ("C_rho0.01", r"Matched df ($C_{\mathrm{df}}$)", TERRA, "s", "--"),
        ("CV_1SE", "CV-1SE", SLATE_MID, "^", ":"),
    ]
    hist_curves = {}
    for arm, *_ in arms:
        sub = {r["allocation"]: r for r in curves if r["arm"] == arm}
        hist_curves[arm] = {
            k: {
                "nmse": float(sub[k]["nmse_mean"]),
                "zero": float(sub[k]["zero_nmse"]),
                "trainmean": float(sub[k]["trainmean_nmse"]),
            }
            for k in ("N3", "N6", "N9")
        }
    sub_z = {r["allocation"]: float(r["zero_nmse"]) for r in curves if r["arm"] == "A"}
    sub_tm = {r["allocation"]: float(r["trainmean_nmse"]) for r in curves if r["arm"] == "A"}
    y_zero = sub_z["N3"]

    seeds = []
    for r in seeds_raw:
        pref = r["pref"]
        seeds.append({
            "seed": int(r["seed"]),
            "pref": pref,
            "d69": float(r["d69_mean"]),
            "G39": float(r["G39_mean"]),
            "support": float(r["boot_pref_rate_" + pref]),
            "margin": float(r["preference_margin"]),
        })
    seeds.sort(key=lambda d: d["d69"])

    hist = summary["historical_comparison"]
    hist_d69 = float(hist["historical_d69"])
    hist_support = float(hist["historical_conditional_bootstrap_N9_preference_stability"])
    prefs = summary["new_30_seeds"]["pref_counts"]
    ge95_by = {"N6": 0, "N9": 0, "N3": 0}
    for s in seeds:
        if s["support"] >= 0.95:
            ge95_by[s["pref"]] += 1

    fig = plt.figure(figsize=(FIG_W, 2.42))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.02, 1.25, 1.25], wspace=0.27,
                          left=0.055, right=0.992, bottom=0.16, top=0.865)

    # ---- Panel A: historical allocation curves ----
    ax = fig.add_subplot(gs[0, 0])
    _style_grid(ax, "y")
    x = np.array([0, 1, 2])
    xlabs = ["N3\n(3×120)", "N6\n(6×60)", "N9\n(9×40)"]
    ymin, ymax = 0.9724, 0.9828
    ax.axhspan(y_zero, ymax, color=TERRA_MIST, alpha=0.72, zorder=0)
    ax.axhline(y_zero, color=INK, linestyle="-.", linewidth=0.9, zorder=2, label="Zero ($P\\!\\equiv\\!0$)")
    ax.plot(
        x, [sub_tm[k] for k in ("N3", "N6", "N9")],
        color=STONE_MID, marker="x", linestyle="-", linewidth=0.85, markersize=4.0,
        zorder=3, label="Train mean",
    )
    for arm, lab, col, mk, ls in arms:
        ys = [hist_curves[arm][k]["nmse"] for k in ("N3", "N6", "N9")]
        ax.plot(x, ys, color=col, marker=mk, linestyle=ls, linewidth=1.35,
                markersize=4.4, zorder=4, label=lab)
    ax.text(0.03, y_zero + 0.00010, "above zero", fontsize=6.0, color=TERRA,
            style="italic", va="bottom", ha="left")
    ax.set_xticks(x, xlabs)
    ax.set_xlim(-0.22, 2.22)
    ax.set_ylim(ymin, ymax)
    ax.set_ylabel("Common-ref. NMSE")
    ax.set_title("A. Historical curves (F1, n=13)", loc="left", pad=6)
    ax.legend(frameon=True, facecolor="white", edgecolor=DIVIDER, framealpha=0.92,
              loc="upper right", handlelength=1.6, labelspacing=0.25, fontsize=5.9,
              borderpad=0.30)

    # ---- Panel B: sorted 30-seed G69 contrasts ----
    ax = fig.add_subplot(gs[0, 1])
    _style_grid(ax, "y")
    xb = np.arange(len(seeds))
    vals = [s["d69"] for s in seeds]
    cols = [SLATE_DARK if s["pref"] == "N6" else TERRA for s in seeds]
    ax.bar(xb, vals, width=0.78, color=cols, edgecolor=INK, linewidth=0.30, zorder=3)
    ax.axhline(0.0, color=INK, linewidth=0.8, zorder=4)
    ax.set_xlim(-0.8, 30.8)
    ax.set_ylim(-0.0055, 0.0044)
    ax.set_xticks([0, 4, 9, 14, 19, 24, 29], ["1", "5", "10", "15", "20", "25", "30"])
    ax.set_xlabel("30 CV-only designs (sorted by $G_{69}$)")
    ax.set_ylabel(r"$G_{69}$")
    ax.set_title("B. 30-seed contrasts", loc="left", pad=6)
    ax.text(0.02, 0.96, "← N6 favored", transform=ax.transAxes, ha="left", va="top",
            fontsize=6.0, color=SLATE_DARK, fontweight="bold")
    ax.text(0.98, 0.96, "N9 favored →", transform=ax.transAxes, ha="right", va="top",
            fontsize=6.0, color=TERRA, fontweight="bold")
    ax.text(0.02, 0.82,
            f"Historical seed (separate):\n$G_{{69}}={hist_d69:+.5f}$",
            transform=ax.transAxes, ha="left", va="top", fontsize=5.6,
            color=STONE_DARK,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white",
                      edgecolor=DIVIDER, linewidth=0.5, alpha=0.92))
    ax.legend(
        handles=[Patch(facecolor=SLATE_DARK, edgecolor=INK, label=f"N6 winner ({prefs['N6']})"),
                 Patch(facecolor=TERRA, edgecolor=INK, label=f"N9 winner ({prefs['N9']})")],
        frameon=True, facecolor="white", edgecolor=DIVIDER, framealpha=0.92,
        loc="lower right", fontsize=5.8, handlelength=1.0, handletextpad=0.35,
        borderpad=0.28, labelspacing=0.22,
    )

    # ---- Panel C: aligned conditional bootstrap support ----
    ax = fig.add_subplot(gs[0, 2])
    _style_grid(ax, "y")
    supports = [s["support"] for s in seeds]
    ax.axhspan(0.0, 0.95, color=STONE_LIGHT, alpha=0.45, zorder=0)
    ax.bar(xb, supports, width=0.78, color=cols, edgecolor=INK, linewidth=0.30, zorder=3)
    ax.axhline(0.95, color=INK, linestyle="--", linewidth=0.95, zorder=5)
    ax.set_xlim(-0.8, 30.8)
    ax.set_ylim(0.0, 1.42)
    ax.set_xticks([0, 4, 9, 14, 19, 24, 29], ["1", "5", "10", "15", "20", "25", "30"])
    ax.set_xlabel("30 CV-only designs (same order)")
    ax.set_ylabel("Winner bootstrap support")
    ax.set_title("C. Conditional support", loc="left", pad=6)
    ax.text(0.02, 0.985,
            f"Dashed: retrospective 95% cutoff\n"
            f"≥95%: {ge95_by['N6']} N6, {ge95_by['N9']} N9 "
            f"({prefs['N6'] - ge95_by['N6']} N6 below)",
            transform=ax.transAxes, ha="left", va="top", fontsize=5.7,
            color=INK, bbox=dict(boxstyle="round,pad=0.22", facecolor="white",
                                 edgecolor=DIVIDER, linewidth=0.5, alpha=0.92))
    ax.text(0.985, 0.985,
            f"Historical seed\n(separate):\n{100*hist_support:.1f}%",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.6,
            color=STONE_DARK,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white",
                      edgecolor=DIVIDER, linewidth=0.5, alpha=0.92))

    fig.savefig(FIG_DIR / "fig2_stability_vs_design.pdf")
    fig.savefig(FIG_DIR / "fig2_stability_vs_design.svg")
    fig.savefig(FIG_DIR / "fig2_stability_vs_design.png", dpi=300)
    plt.close(fig)

    data_out["fig2"] = {
        "historical_curves": hist_curves,
        "historical_reference": {
            "seed": int(hist["historical_seed"]),
            "d69": hist_d69,
            "boot_N9_support": hist_support,
            "pref": "N9",
        },
        "seed_preferences": prefs,
        "support_ge_95_by_pref": ge95_by,
        "seeds_sorted_by_d69": seeds,
    }


def make_fig3(data_out: dict) -> None:
    dec_rows = _read_csv(R16A / "FIG2B_F1_4TERM_DECOMP.csv")
    f1_ac = next(r for r in dec_rows if r["rep"] == "F1" and r["arm_a"] == "A" and r["arm_b"] == "C_rho0.01")
    dd = _read_csv(R16D / "R16D_DELTA_D_DECOMPOSITION.csv")
    ver = json.loads((R16D / "R16D_INDEPENDENT_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
    replay = json.loads((R19B0 / "R19B1_GATE1_REPLAY.json").read_text(encoding="utf-8"))["per_run"]

    terms = [
        ("Mean\nenergy", float(f1_ac["Gdiff_mean_energy"])),
        ("Temp.\nvariance", float(f1_ac["Gdiff_temp_energy"])),
        ("Mean\nalignment", float(f1_ac["Gdiff_mean_align"])),
        ("Temp.\nalignment", float(f1_ac["Gdiff_temp_align"])),
    ]
    total = float(f1_ac["Gdiff_nmse"])

    orig_abs = float(np.mean([float(r["r_abs_D0"]) for r in replay]))
    mean_indiv = float(np.mean([float(r["r_mean_abs_Dk"]) for r in replay]))
    signed_avg = float(np.mean([float(r["r_abs_mean_Dk"]) for r in replay]))
    attenuation_pct = 100.0 * (1.0 - mean_indiv / orig_abs)
    cancellation_pct = 100.0 * (1.0 - signed_avg / orig_abs)
    beyond_attenuation_pct = 100.0 * (1.0 - signed_avg / mean_indiv)

    fig = plt.figure(figsize=(FIG_W, 2.92))
    gs = fig.add_gridspec(2, 2, wspace=0.25, hspace=0.52,
                          left=0.08, right=0.99, bottom=0.13, top=0.94)

    # ---- Panel A: energy decomposition of Delta G ----
    ax = fig.add_subplot(gs[0, 0])
    _style_grid(ax, "y")
    xa = np.arange(4)
    vals = [v for _, v in terms]
    cols_a = [SLATE_DARK, SLATE_MID, STONE_DARK, STONE_MID]
    hatches = ["", "", "//", "//"]
    bars = ax.bar(xa, vals, width=0.58, color=cols_a, edgecolor=INK,
                  linewidth=0.55, alpha=0.95, zorder=3)
    for bar, v, h in zip(bars, vals, hatches):
        if h:
            bar.set_hatch(h)
        va = "bottom" if v >= 0 else "top"
        dy = 0.00013 if v >= 0 else -0.00013
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + dy, f"{v:+.5f}",
                ha="center", va=va, fontsize=5.7, fontweight="bold")
    ax.axhline(0.0, color=STONE_MID, linewidth=0.75, linestyle="--", zorder=1)
    ax.text(0.97, 0.96, f"Total $\\Delta G = {total:+.5f}$", transform=ax.transAxes,
            ha="right", va="top", fontsize=6.2,
            bbox=dict(boxstyle="round,pad=0.25", facecolor=STONE_LIGHT,
                      edgecolor=DIVIDER, linewidth=0.55))
    ax.set_xticks(xa, [t for t, _ in terms])
    ax.set_ylim(-0.00145, 0.00475)
    ax.set_ylabel(r"Contribution to $\Delta G$")
    ax.set_title(r"A. $\Delta G$: energy vs alignment", loc="left", pad=6)
    ax.legend(handles=[Patch(facecolor=SLATE_DARK, edgecolor=INK, label="Energy"),
                       Patch(facecolor=STONE_DARK, edgecolor=INK, hatch="//", label="Alignment")],
              frameon=False, loc="upper right", bbox_to_anchor=(0.99, 0.84),
              fontsize=5.7, handlelength=1.0, handletextpad=0.35, labelspacing=0.2)

    # ---- Panel B: D before/after restricted shifts, 6 runs ----
    ax = fig.add_subplot(gs[0, 1])
    _style_grid(ax, "y")
    d_orig = [float(r["D_orig"]) for r in dd]
    d_rest = [float(r["D_restricted"]) for r in dd]
    ymin_b, ymax_b = -0.00145, 0.00495
    ax.axhspan(0.0, ymax_b, color=SLATE_MIST, alpha=0.55, zorder=0)
    ax.axhline(0.0, color=STONE_MID, linewidth=0.75, linestyle="--", zorder=1)
    for i in range(len(dd)):
        is_joint = dd[i]["cond"].startswith("joint")
        col = TERRA if is_joint else SLATE_DARK
        mk = "s" if is_joint else "o"
        ls = "-" if is_joint else "--"
        ax.plot([0, 1], [d_orig[i], d_rest[i]], color=col, marker=mk, linestyle=ls,
                linewidth=1.25, markersize=4.2, markeredgecolor=INK,
                markeredgewidth=0.4, zorder=3,
                label=("Joint" if is_joint and i == 3 else ("Alloc.-only" if (not is_joint) and i == 0 else None)))
    ax.text(0.58, 0.985, "6/6 increase", transform=ax.transAxes, ha="center", va="top",
            fontsize=6.4, color=SLATE_DARK, fontweight="bold")
    ax.set_xticks([0, 1], ["Original\n($k=0$)", "Restricted\navg. $k=9..111$"])
    ax.set_xlim(-0.22, 1.22)
    ax.set_ylim(ymin_b, ymax_b)
    ax.set_ylabel(r"Interaction $D=\Delta G_{F1}-\Delta G_{C1}$")
    ax.set_title(r"B. Shifted interaction $D$", loc="left", pad=6)
    ax.legend(frameon=True, facecolor="white", edgecolor=DIVIDER, framealpha=0.92,
              loc="upper left", fontsize=5.7, handlelength=1.5, borderpad=0.25,
              labelspacing=0.2)

    # ---- Panel C: delta D comparator attribution ----
    ax = fig.add_subplot(gs[1, 0])
    _style_grid(ax, "y")
    jp = ver["pooled_delta_D_3seed_participant_avg"]["joint_historical"]
    vals_c = [jp["delta_D"]["mean"], jp["delta_F1"]["mean"], -jp["delta_C1"]["mean"]]
    ci_lo = [jp["delta_D"]["ci_low"], jp["delta_F1"]["ci_low"], -jp["delta_C1"]["ci_high"]]
    ci_hi = [jp["delta_D"]["ci_high"], jp["delta_F1"]["ci_high"], -jp["delta_C1"]["ci_low"]]
    yerr_lo = [vals_c[i] - ci_lo[i] for i in range(3)]
    yerr_hi = [ci_hi[i] - vals_c[i] for i in range(3)]
    xc = np.array([0, 1, 2])
    ax.axhline(0.0, color=STONE_MID, linewidth=0.75, linestyle="--", zorder=1)
    bars_c = ax.bar(xc, vals_c, width=0.52, color=[STONE_MID, SLATE_DARK, TERRA],
                    edgecolor=INK, linewidth=0.55, alpha=0.92, zorder=3)
    for bar, h in zip(bars_c, ["", "//", ""]):
        if h:
            bar.set_hatch(h)
    ax.errorbar(xc, vals_c, yerr=[yerr_lo, yerr_hi], fmt="none", ecolor=INK,
                elinewidth=1.05, capsize=3.0, zorder=4)
    for i, v in enumerate(vals_c):
        ax.text(xc[i], ci_hi[i] + 0.00013, f"{v:+.5f}", ha="center", va="bottom",
                fontsize=5.9, fontweight="bold")
    ax.text(0.97, 0.98, "All 95% CIs cross zero\n$C_1$ share 89.0% (descriptive)",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.7,
            bbox=dict(boxstyle="round,pad=0.23", facecolor=STONE_LIGHT,
                      edgecolor=DIVIDER, linewidth=0.55))
    ax.set_xticks(xc, [r"$\delta D$", r"$\delta F_1$", r"$-\delta C_1$"])
    ax.set_ylim(-0.00065, 0.00475)
    ax.set_ylabel(r"Restricted-shift change")
    ax.set_title(r"C. $\delta D=\delta F_1-\delta C_1$ (95% CI)", loc="left", pad=6)

    # ---- Panel D: Pearson |D^(r)| attenuation vs signed cancellation ----
    ax = fig.add_subplot(gs[1, 1])
    _style_grid(ax, "x")
    labels_d = ["Original\n($k=0$)", "Mean individual\nshift $k$", "Signed shift\naverage"]
    vals_d = [orig_abs, mean_indiv, signed_avg]
    cols_d = [SLATE_DARK, SLATE_MID, TERRA]
    ypos = np.array([2.0, 1.0, 0.0])
    ax.set_xscale("log")
    ax.hlines(ypos, 1e-5, vals_d, color=cols_d, linewidth=1.7, alpha=0.65, zorder=2)
    ax.scatter(vals_d, ypos, s=38, color=cols_d, edgecolor=INK, linewidth=0.55, zorder=4)
    for yv, v in zip(ypos, vals_d):
        ax.text(v * 1.20, yv, f"{v:.6f}" if v >= 1e-4 else f"{v:.5f}",
                va="center", ha="left", fontsize=6.1, fontweight="bold")
    ax.set_yticks(ypos, labels_d)
    ax.set_xlim(1e-5, 3.2e-2)
    ax.set_ylim(-0.55, 2.55)
    ax.set_xlabel(r"Magnitude of Pearson contrast $|D^{(r)}|$ (log scale)")
    ax.set_title(r"D. Temporal correlation: attenuation vs cancellation", loc="left", pad=6)
    ax.text(0.985, 0.04,
            f"individual: −{attenuation_pct:.1f}%\n"
            f"signed avg: −{cancellation_pct:.1f}% vs orig.\n"
            f"−{beyond_attenuation_pct:.1f}% beyond individual",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=5.6,
            color=INK,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white",
                      edgecolor=DIVIDER, linewidth=0.5, alpha=0.92))

    fig.savefig(FIG_DIR / "fig3_temporal_and_delta_d.pdf")
    fig.savefig(FIG_DIR / "fig3_temporal_and_delta_d.svg")
    fig.savefig(FIG_DIR / "fig3_temporal_and_delta_d.png", dpi=300)
    plt.close(fig)

    data_out["fig3"] = {
        "energy_terms": {"mean_energy": terms[0][1], "temp_variance": terms[1][1],
                         "mean_alignment": terms[2][1], "temp_alignment": terms[3][1],
                         "total_delta_G": total},
        "D_runs": [{"cond": r["cond"], "seed": int(r["seed"]),
                    "D_orig": float(r["D_orig"]), "D_restricted": float(r["D_restricted"])}
                   for r in dd],
        "delta_D_joint": {
            "delta_D": jp["delta_D"]["mean"], "delta_D_ci": [jp["delta_D"]["ci_low"], jp["delta_D"]["ci_high"]],
            "delta_F1": jp["delta_F1"]["mean"], "delta_F1_ci": [jp["delta_F1"]["ci_low"], jp["delta_F1"]["ci_high"]],
            "delta_C1": jp["delta_C1"]["mean"], "delta_C1_ci": [jp["delta_C1"]["ci_low"], jp["delta_C1"]["ci_high"]],
            "c1_share": jp["descriptive_signed_C1_share"],
        },
        "pearson": {
            "original_abs_D_r": orig_abs,
            "mean_individual_abs_D_r": mean_indiv,
            "signed_average_abs_D_r": signed_avg,
            "attenuation_pct": attenuation_pct,
            "cancellation_pct": cancellation_pct,
            "beyond_attenuation_pct": beyond_attenuation_pct,
        },
    }


def make_fig4(data_out: dict) -> None:
    pairs = _read_csv(R20C / "R20C_P6B1_PAIR_AUDIT.csv")
    focus_order = ["F1_ordered", "F2_ordered", "F1_bridge26", "F2_bridge26"]
    focus = {r["variant"]: r for r in pairs if r["focus_A_vs_C_B1440"] == "True"}
    syn_rows = _read_csv(R16A / "FIG3_SYNTHETIC_REVERSALS_REGRET.csv")

    real_plot = []
    for v in focus_order:
        r = focus[v]
        real_plot.append({
            "variant": v,
            "preproc": "26ch" if "bridge" in v else "19ch",
            "arch": "F1" if v.startswith("F1") else "F2",
            "G69_x": float(r["G69_x_mean"]), "G69_x_lo": float(r["G69_x_ci95_t_low"]),
            "G69_x_hi": float(r["G69_x_ci95_t_high"]),
            "G69_y": float(r["G69_y_mean"]), "G69_y_lo": float(r["G69_y_ci95_t_low"]),
            "G69_y_hi": float(r["G69_y_ci95_t_high"]),
            "pref_x": "N" + r["pref_x"], "pref_y": "N" + r["pref_y"],
            "Delta69_mean": float(r["Delta69_mean"]),
            "Delta69_lo": float(r["Delta69_ci95_t_low"]),
            "Delta69_hi": float(r["Delta69_ci95_t_high"]),
        })

    def _clean_arm(name: str) -> str:
        return {
            "A": "A",
            "C_rho0.01": r"$C_{\mathrm{df}}$",
            "fixed_norm100": r"$F_{100}$",
            "CV_1SE": "CV-1SE",
        }.get(name, name)

    fig = plt.figure(figsize=(FIG_W, 2.72))
    ax_a = fig.add_axes([0.122, 0.185, 0.253, 0.675])
    ax_b = fig.add_axes([0.545, 0.185, 0.260, 0.675])
    ax_c = fig.add_axes([0.850, 0.185, 0.140, 0.675])

    # ---- Panel A: real NeuroBOLT B1440 G69 with participant CIs ----
    ax = ax_a
    _style_grid(ax, "x")
    ax.axvline(0.0, color=INK, linewidth=0.8, linestyle="--", zorder=1)
    row_y = [0.0, 1.0, 2.35, 3.35]
    ax.axhspan(-0.42, 1.42, color=SLATE_MIST, alpha=0.40, zorder=0)
    ax.axhspan(1.93, 3.77, color=STONE_LIGHT, alpha=0.55, zorder=0)
    ax.axhline(1.675, color=DIVIDER, linewidth=0.75, zorder=1)
    off = 0.15
    for i, d in enumerate(real_plot):
        yk = row_y[i]
        ax.errorbar([d["G69_x"]], [yk - off],
                    xerr=[[d["G69_x"] - d["G69_x_lo"]], [d["G69_x_hi"] - d["G69_x"]]],
                    fmt="o", color=SLATE_DARK, markeredgecolor=INK, markeredgewidth=0.4,
                    markersize=4.0, elinewidth=0.95, capsize=2.2, zorder=4,
                    label="Adaptive $A$" if i == 0 else None)
        ax.errorbar([d["G69_y"]], [yk + off],
                    xerr=[[d["G69_y"] - d["G69_y_lo"]], [d["G69_y_hi"] - d["G69_y"]]],
                    fmt="s", color=TERRA, markeredgecolor=INK, markeredgewidth=0.4,
                    markersize=3.8, elinewidth=0.95, capsize=2.2, zorder=4,
                    label=r"Matched df $C_{\mathrm{df}}$" if i == 0 else None)
    ax.set_yticks(row_y, ["F1 ordered\n19 ch", "F2 ordered\n19 ch", "F1 bridge\n26 ch", "F2 bridge\n26 ch"],
                  fontsize=6.1)
    ax.invert_yaxis()
    ax.set_xlim(-0.0148, 0.0199)
    ax.set_ylim(4.05, -0.92)
    ax.set_xticks([-0.01, 0.0, 0.01], ["−0.01", "0", "+0.01"])
    ax.set_xlabel(r"$G_{69}=\mathrm{NMSE}_{N6}-\mathrm{NMSE}_{N9}$")
    ax.set_title("A. Real B1440 $G_{69}$", loc="left", pad=6)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.50, 1.005),
              ncol=2, fontsize=5.3, handlelength=1.0, handletextpad=0.3,
              columnspacing=0.8, borderpad=0.1)

    # ---- Panel B: synthetic strict reversals, endpoint gains ----
    ax = ax_b
    _style_grid(ax, "x")

    y_syn = np.arange(len(syn_rows))
    pair_labels = []
    for r in syn_rows:
        dag = "†" if r["mechanism_class"] == "feature_offset_dependent" else ""
        if r["teacher"] == "common_balanced":
            head = "Balanced str.\n"
        elif r["snr_stratum"] == "moderate":
            head = "Planted mod.\n"
        else:
            head = "Planted str.\n"
        pair_labels.append(f"{head}{_clean_arm(r['arm_a'])} vs {_clean_arm(r['arm_b'])}{dag}")
    ax.axvline(0.0, color=INK, linewidth=0.8, linestyle="--", zorder=2)
    off_dy = 0.14
    for i, r in enumerate(syn_rows):
        ga_o, gb_o = float(r["ga_orig"]), float(r["gb_orig"])
        ga_f, gb_f = float(r["ga_offset"]), float(r["gb_offset"])
        ax.plot([ga_o, gb_o], [i - off_dy, i - off_dy], color=INK, linewidth=1.15, zorder=3)
        ax.scatter([ga_o], [i - off_dy], color=SLATE_DARK, edgecolor=INK, s=25,
                   linewidths=0.5, marker="o", zorder=4,
                   label=r"Orig. $G_a$" if i == 0 else None)
        ax.scatter([gb_o], [i - off_dy], color=TERRA, edgecolor=INK, s=27,
                   linewidths=0.5, marker="s", zorder=4,
                   label=r"Orig. $G_b$" if i == 0 else None)
        ax.plot([ga_f, gb_f], [i + off_dy, i + off_dy], color=STONE_DARK, linewidth=0.9,
                linestyle=":", zorder=2)
        ax.scatter([ga_f], [i + off_dy], facecolors="white", edgecolors=SLATE_DARK, s=22,
                   linewidths=1.0, marker="o", zorder=4,
                   label=r"Offset-rem. $G_a$" if i == 0 else None)
        ax.scatter([gb_f], [i + off_dy], facecolors="white", edgecolors=TERRA, s=24,
                   linewidths=1.0, marker="s", zorder=4,
                   label=r"Offset-rem. $G_b$" if i == 0 else None)
    ax.set_yticks(y_syn, pair_labels, fontsize=6.0)
    ax.invert_yaxis()
    ax.set_xlim(-0.0135, 0.0535)
    ax.set_xticks([-0.01, 0.0, 0.02, 0.04], ["−0.01", "0", "+0.02", "+0.04"])
    ax.set_xlabel(r"Endpoint gain $G=\mathrm{NMSE}_{N3}-\mathrm{NMSE}_{N9}$")
    ax.set_title("B. Synthetic strict reversals", loc="left", pad=6)
    ax.legend(frameon=True, facecolor="white", edgecolor=DIVIDER, framealpha=0.94,
              loc="center right", bbox_to_anchor=(0.995, 0.54),
              fontsize=5.0, handletextpad=0.3, labelspacing=0.16,
              borderpad=0.22, ncol=2, columnspacing=0.65, handlelength=1.0)

    # ---- Panel C: directional relative regret ----
    ax = ax_c
    _style_grid(ax, "x")
    rab = [100.0 * float(r["rel_min_ab_orig"]) for r in syn_rows]
    rba = [100.0 * float(r["rel_min_ba_orig"]) for r in syn_rows]
    b1 = ax.barh(y_syn - 0.17, rab, height=0.32, color=SLATE_MID, edgecolor=INK,
                 linewidth=0.4, label=r"Choose $N_a^*$ ($b$)", zorder=3)
    b2 = ax.barh(y_syn + 0.17, rba, height=0.32, color=STONE_LIGHT, edgecolor=INK,
                 linewidth=0.45, hatch="///", label=r"Choose $N_b^*$ ($a$)", zorder=3)
    for bar, v in list(zip(b1, rab)) + list(zip(b2, rba)):
        if v >= 5.0:
            ax.text(v + 0.18, bar.get_y() + bar.get_height() / 2.0, f"{v:.2f}%",
                    ha="left", va="center", fontsize=5.4, fontweight="bold")
    ax.set_xlim(0.0, 7.05)
    ax.set_ylim(5.65, -0.65)
    ax.set_xticks([0, 2, 4, 6], ["0", "2", "4", "6"])
    ax.set_xlabel("Relative regret (%)")
    ax.set_title("C. Regret", loc="left", pad=6)
    ax.tick_params(axis="y", left=False, labelleft=False)
    ax.legend(frameon=True, facecolor="white", edgecolor=DIVIDER, framealpha=0.92,
              loc="center right", bbox_to_anchor=(0.995, 0.50),
              fontsize=4.6, handletextpad=0.22, borderpad=0.16,
              labelspacing=0.14)

    fig.savefig(FIG_DIR / "fig4_synthetic_reversals.pdf")
    fig.savefig(FIG_DIR / "fig4_synthetic_reversals.svg")
    fig.savefig(FIG_DIR / "fig4_synthetic_reversals.png", dpi=300)
    plt.close(fig)

    data_out["fig4"] = {
        "real_g69": real_plot,
        "synthetic": [{
            "condition": r["condition"], "teacher": r["teacher"], "snr": r["snr_stratum"],
            "arm_a": r["arm_a"], "arm_b": r["arm_b"],
            "mechanism_class": r["mechanism_class"],
            "ga_orig": float(r["ga_orig"]), "gb_orig": float(r["gb_orig"]),
            "ga_offset": float(r["ga_offset"]), "gb_offset": float(r["gb_offset"]),
            "rel_min_ab_orig": float(r["rel_min_ab_orig"]),
            "rel_min_ba_orig": float(r["rel_min_ba_orig"]),
        } for r in syn_rows],
        "max_synthetic_regret_pct": 100.0 * max(
            max(float(r["rel_min_ab_orig"]), float(r["rel_min_ba_orig"])) for r in syn_rows),
    }


def make_review_sheet() -> None:
    tmp = R21B / "_tmp_preview"
    tmp.mkdir(parents=True, exist_ok=True)
    f1_png = tmp / "fig1_mech_sheet.png"
    subprocess.run(
        ["pdftoppm", "-png", "-r", "220", "-singlefile",
         str(FIG_DIR / "fig1_mechanism.pdf"), str(f1_png.with_suffix(""))],
        check=True,
    )
    imgs = [
        Image.open(f1_png),
        Image.open(FIG_DIR / "fig2_stability_vs_design.png"),
        Image.open(FIG_DIR / "fig3_temporal_and_delta_d.png"),
        Image.open(FIG_DIR / "fig4_synthetic_reversals.png"),
    ]
    imgs = [im.convert("RGB") for im in imgs]
    w = max(im.width for im in imgs)
    pad = 28
    h = sum(im.height for im in imgs) + pad * (len(imgs) + 1)
    sheet = Image.new("RGB", (w + 2 * pad, h), "white")
    y_cur = pad
    for im in imgs:
        sheet.paste(im, (pad, y_cur))
        y_cur += im.height + pad
    sheet.save(HERE / "R21B_VISUAL_REVIEW_SHEET.png")
    subprocess.run(["rm", "-rf", str(tmp)], check=True)


def main() -> int:
    data_out = {
        "schema": "icme-r21b-figure-data-v1",
        "stage": "ICME-R21B",
        "sources": {
            "fig2": ["pilot/transfer/icme_r16a/FIG1_F1_ALLOC_CURVES.csv",
                     "pilot/transfer/icme_r20c/R20C_DS007216_PER_SEED.csv",
                     "pilot/transfer/icme_r20c/R20C_DS007216_SUMMARY.json"],
            "fig3": ["pilot/transfer/icme_r16a/FIG2B_F1_4TERM_DECOMP.csv",
                     "pilot/transfer/icme_r16d/R16D_DELTA_D_DECOMPOSITION.csv",
                     "pilot/transfer/icme_r16d/R16D_INDEPENDENT_VERIFICATION_RECEIPT.json",
                     "pilot/transfer/icme_r19b0/R19B1_GATE1_REPLAY.json"],
            "fig4": ["pilot/transfer/icme_r20c/R20C_P6B1_PAIR_AUDIT.csv",
                     "pilot/transfer/icme_r16a/FIG3_SYNTHETIC_REVERSALS_REGRET.csv"],
        },
    }
    make_fig2(data_out)
    make_fig3(data_out)
    make_fig4(data_out)
    (R21B / "R21B_FIGURE_DATA.json").write_text(
        json.dumps(data_out, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    make_review_sheet()
    print("[r21b] Rendered fig2, fig3, fig4 (PDF/SVG/PNG) + R21B_VISUAL_REVIEW_SHEET.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
