#!/usr/bin/env python3
"""ICME-R23B: Visual communication and residual clarity redesign of Figures 1-4 and Fig. S1.

Reads only verified public-safe artifacts under pilot/transfer/. Writes new versioned
vector PDF/SVG/PNG assets; leaves all earlier figure assets and renderers untouched.

Outputs:
  figures/fig1_questions_r23b.{pdf,svg,png}
  figures/fig2_allocation_evidence_r23b.{pdf,svg,png}
  figures/fig3_energy_alignment_r23b.{pdf,svg,png}
  figures/fig4_useful_disagreement_r23b.{pdf,svg,png}
  figures/figS1_delta_d_comparator_r23b.{pdf,svg,png}
  pilot/transfer/icme_r23b/R23B_FIGURE_DATA.json
  paper/icme2027/R23B_BEFORE_AFTER_CONTACT_SHEET.png
  pilot/transfer/icme_r23b/R23B_GRAYSCALE_CHECK.png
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
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
from PIL import Image

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "font.size": 7.2,
    "axes.titlesize": 8.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.1,
    "xtick.labelsize": 6.7,
    "ytick.labelsize": 6.7,
    "legend.fontsize": 6.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.65,
    "axes.edgecolor": "#46545B",
    "xtick.color": "#2C3A40",
    "ytick.color": "#2C3A40",
    "text.color": "#1F2A30",
})

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[1]
P = WT / "pilot/transfer"
R15B = P / "icme_r15b"
R16A = P / "icme_r16a"
R16CR = P / "icme_r16cr"
R16D = P / "icme_r16d"
R19B0 = P / "icme_r19b0"
R20C = P / "icme_r20c"
R23B = P / "icme_r23b"
FIG_DIR = HERE / "figures"
R23B.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Colorblind-safe Okabe-Ito palette plus neutral ink
INK = "#1F2A30"
MUTED = "#5D6A70"
FAINT = "#8A969C"
GRID = "#D9DEE1"
DIVIDER = "#C6CED2"
PANEL_BG = "#F6F8F9"
N3 = "#E69F00"
N6 = "#009E73"
N9 = "#D55E00"
N3_L = "#F8E7C4"
N6_L = "#CBEADF"
N9_L = "#F4D4C5"
ADAPT = "#0072B2"
MATCH = "#CC79A7"
CV1SE = "#6B777D"
ENERGY = "#0072B2"
ALIGN = "#CC79A7"
ENERGY_L = "#D7E9F3"
ALIGN_L = "#F0DDE8"
FIG_W = 7.08


def _read_csv(p: pathlib.Path) -> list[dict[str, str]]:
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.svg")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)


def _label(ax, x, y, text, **kw):
    if "fs" in kw:
        kw["fontsize"] = kw.pop("fs")
    kw.setdefault("fontsize", 6.2)
    kw.setdefault("color", INK)
    kw.setdefault("ha", "left")
    kw.setdefault("va", "center")
    return ax.text(x, y, text, **kw)


def _pill(ax, x, y, text, face, edge, txt=INK, fs=5.9, pad=0.35):
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=txt, fontweight="bold",
            bbox=dict(boxstyle=f"round,pad={pad}", facecolor=face, edgecolor=edge, linewidth=0.65), zorder=8)


def _panel_title(ax, title, cohort):
    ax.text(0.0, 0.995, title, transform=ax.transAxes, ha="left", va="top",
            fontsize=7.6, fontweight="bold", color=INK)
    ax.text(0.0, 0.925, cohort, transform=ax.transAxes, ha="left", va="top",
            fontsize=5.65, color=MUTED)


def make_fig1(data_out: dict) -> None:
    curves = [r for r in _read_csv(R16A / "FIG1_F1_ALLOC_CURVES.csv") if r["mode"] == "orig"]
    seeds_raw = _read_csv(R20C / "R20C_DS007216_PER_SEED.csv")
    summary = json.loads((R20C / "R20C_DS007216_SUMMARY.json").read_text(encoding="utf-8"))
    r16cr = json.loads((R16CR / "R16CR_SUMMARY.json").read_text(encoding="utf-8"))
    f1ac = next(r for r in _read_csv(R16A / "FIG2B_F1_4TERM_DECOMP.csv")
                if r["rep"] == "F1" and r["arm_a"] == "A" and r["arm_b"] == "C_rho0.01")
    pairs = [r for r in _read_csv(R20C / "R20C_P6B1_PAIR_AUDIT.csv") if r["focus_A_vs_C_B1440"] == "True"]
    prefs = summary["new_30_seeds"]["pref_counts"]
    support = {int(r["seed"]): (r["pref"], float(r["boot_pref_rate_" + r["pref"]])) for r in seeds_raw}
    ge95 = {k: sum(1 for p, s in support.values() if p == k and s >= 0.95) for k in ("N6", "N9")}
    below_n6 = sum(1 for p, s in support.values() if p == "N6" and s < 0.95)
    hist_support = 100.0 * float(summary["historical_comparison"]["historical_conditional_bootstrap_N9_preference_stability"])
    zero_nmse = float(next(r for r in curves if r["arm"] == "A" and r["allocation"] == "N3")["zero_nmse"])
    hist_d0 = float(r16cr["historical_r16c_anchors"]["orig_k0"]["D_F1_C1_AC"])
    hist_df = float(r16cr["historical_r16c_anchors"]["full_circ"]["D_F1_C1_AC"])
    hist_dr = float(r16cr["historical_r16c_anchors"]["restricted_9_111"]["D_F1_C1_AC"])
    real_regret = 100.0 * max(float(r["max_rel_regret_global"]) for r in pairs)

    fig = plt.figure(figsize=(FIG_W, 2.55))
    axs = [fig.add_axes([0.012, 0.015, 0.315, 0.97]),
           fig.add_axes([0.345, 0.015, 0.315, 0.97]),
           fig.add_axes([0.675, 0.015, 0.315, 0.97])]
    for ax in axs:
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.008,rounding_size=0.018",
                                    transform=ax.transAxes, facecolor=PANEL_BG, edgecolor=DIVIDER,
                                    linewidth=0.6, zorder=0, clip_on=False))

    # ---------------- Panel A ----------------
    ax = axs[0]
    _panel_title(ax, "A. Fixed budget, conflicting winners", "ds007216 quasi-rest · n=13")
    _label(ax, 0.04, 0.835, "$B=360$ paired observations; each bar is one participant", fs=5.85, color=MUTED)
    rows = [("N3", 3, 120, N3, N3_L, 0.72), ("N6", 6, 60, N6, N6_L, 0.58), ("N9", 9, 40, N9, N9_L, 0.44)]
    x0, x1 = 0.24, 0.82
    for lab, k, per, col, light, y in rows:
        _pill(ax, 0.115, y, lab, light, col, txt=col, fs=6.3, pad=0.32)
        seg = (x1 - x0) / k
        for i in range(k):
            ax.add_patch(Rectangle((x0 + i * seg + 0.004, y - 0.031), seg - 0.008, 0.062,
                                   facecolor=light, edgecolor=col, linewidth=0.55, zorder=3))
        _label(ax, 0.84, y, f"{k}×{per}", fs=6.0, color=INK, fontweight="bold")
    _label(ax, 0.04, 0.355, "30 inner-CV seeds on the fixed historical allocations", fs=6.0, color=INK, fontweight="bold")

    def draw_sq_row(x_start, n, y, col, light, hatch=None, per_row=10):
        for i in range(n):
            r = i // per_row; c = i % per_row
            ax.add_patch(Rectangle((x_start + c * 0.026, y - r * 0.033), 0.019, 0.019,
                                   facecolor=light if hatch else col, edgecolor=col,
                                   linewidth=0.45, hatch=hatch, zorder=4))
    draw_sq_row(0.05, 20, 0.295, N6, N6_L, per_row=10)
    draw_sq_row(0.56, 5, 0.295, N6, "#FFFFFF", hatch="////", per_row=5)
    draw_sq_row(0.74, 5, 0.295, N9, N9_L, per_row=5)
    _label(ax, 0.50, 0.215, f"{ge95['N6']} N6 ≥95%  ·  {ge95['N9']} N9 ≥95%", fs=5.4, color=INK, ha="center", fontweight="bold")
    _label(ax, 0.50, 0.165, f"{below_n6} N6 <95% (hatched)", fs=5.1, color=MUTED, ha="center")
    ax.text(0.50, 0.105, f"High-support winners: {ge95['N6']} N6 vs {ge95['N9']} N9",
            ha="center", va="center", fontsize=5.5, color=INK, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=DIVIDER, linewidth=0.55), zorder=7)
    ax.text(0.50, 0.032, f"Historical fixed-design bootstrap: {hist_support:.1f}% N9\n(separate design; not one of the 30 seeds)",
            ha="center", va="center", fontsize=4.8, color=MUTED, linespacing=1.08,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#EEF2F3", edgecolor=DIVIDER,
                      linewidth=0.5, linestyle="--"), zorder=7)

    # ---------------- Panel B ----------------
    ax = axs[1]
    _panel_title(ax, "B. Shift time: energy vs alignment", "ds007216 quasi-rest · n=13")
    ax.add_patch(FancyBboxPatch((0.05, 0.585), 0.90, 0.245, boxstyle="round,pad=0.008,rounding_size=0.018",
                                facecolor="white", edgecolor=DIVIDER, linewidth=0.55, zorder=1))
    t = np.linspace(0, 1, 200)
    pwave = 0.5 + 0.25 * np.sin(2 * np.pi * (t * 2.0)) * np.exp(-0.4 * (t - 0.3) ** 2)
    ywave = 0.5 + 0.25 * np.sin(2 * np.pi * ((t - 0.16) * 2.0)) * np.exp(-0.4 * (t - 0.46) ** 2)
    ax.plot(0.12 + 0.36 * t, 0.675 + 0.125 * (pwave - 0.5) * 2, color=ADAPT, lw=1.25, zorder=3)
    ax.plot(0.50 + 0.36 * t, 0.675 + 0.125 * (ywave - 0.5) * 2, color=N9, lw=1.25, ls="--", zorder=3)
    ax.annotate("", xy=(0.66, 0.725), xytext=(0.51, 0.725),
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.9), zorder=4)
    _label(ax, 0.50, 0.855, "Shift target Y only; prediction P stays fixed", fs=6.15, color=INK, ha="center")
    _label(ax, 0.13, 0.605, "P fixed", fs=6.1, color=ADAPT, fontweight="bold")
    _label(ax, 0.87, 0.605, "Y shifted", fs=6.1, color=N9, fontweight="bold", ha="right")

    def card(x, y, w, h, title, body, col, light):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.016",
                                    facecolor=light, edgecolor=col, linewidth=0.65, zorder=2))
        _label(ax, x + 0.03, y + h - 0.03, title, fs=6.15, color=col, fontweight="bold", va="top")
        _label(ax, x + 0.03, y + 0.06, body, fs=6.1, color=INK, va="bottom")
    card(0.05, 0.265, 0.42, 0.235, "Prediction energy", "unchanged by shift\n(mean + variance)", ADAPT, ENERGY_L)
    card(0.53, 0.265, 0.42, 0.235, "Alignment with target", "changes under shift\n(reduced correlation)", ALIGN, ALIGN_L)
    ax.text(0.50, 0.155, f"Historical D: {hist_d0:+.5f} → {hist_df:+.5f} (full-shift avg)\n/ {hist_dr:+.5f} (restricted)",
            ha="center", va="center", fontsize=4.95, color=INK, linespacing=1.12,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=DIVIDER, linewidth=0.55), zorder=7)
    _label(ax, 0.50, 0.065, "D rises in 6/6 nested runs as alignment is removed", fs=6.0, color=MUTED, ha="center")

    # ---------------- Panel C ----------------
    ax = axs[2]
    _panel_title(ax, "C. Useful disagreement (retrospective)", "NeuroBOLT discovery · n=12")
    _label(ax, 0.04, 0.855, "B = 1440; both probes pass all four criteria at N3, N6, N9", fs=5.35, color=MUTED)
    def disagreement_row(y, name, col, light, alloc, alloc_col, alloc_light, desc):
        _pill(ax, 0.20, y, name, light, col, txt=col, fs=6.15, pad=0.30)
        ax.annotate("", xy=(0.52, y), xytext=(0.37, y),
                    arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.1), zorder=4)
        _pill(ax, 0.63, y, alloc, alloc_light, alloc_col, txt=alloc_col, fs=7.0, pad=0.36)
        _label(ax, 0.75, y, desc, fs=5.85, color=INK)
    disagreement_row(0.67, "Adaptive CV", ADAPT, ENERGY_L, "N9", N9, N9_L, "9 × 160 obs")
    disagreement_row(0.46, "Matched-df", MATCH, ALIGN_L, "N6", N6, N6_L, "6 × 240 obs")
    ax.text(0.50, 0.31, f"Real-data max relative regret: {real_regret:.3f}%",
            ha="center", va="center", fontsize=6.1, color=INK, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=DIVIDER, linewidth=0.55), zorder=7)
    _label(ax, 0.50, 0.215, "4 model × preprocessing focus comparisons", fs=6.0, color=MUTED, ha="center")
    _label(ax, 0.50, 0.135, "Discovery cohort only; no external validation", fs=6.0, color=MUTED, ha="center")
    _label(ax, 0.50, 0.055, "Retrospective; outcome-informed selection", fs=6.0, color=MUTED, ha="center")

    _save(fig, "fig1_questions_r23b")
    data_out["fig1"] = {
        "budget": 360,
        "allocations": {"N3": [3, 120], "N6": [6, 60], "N9": [9, 40]},
        "preference_counts": prefs,
        "high_support": {"N6": ge95["N6"], "N9": ge95["N9"], "N6_below": below_n6, "cutoff": 0.95},
        "historical_bootstrap_N9": hist_support / 100.0,
        "zero_predictor_nmse": zero_nmse,
        "historical_D": {"original": hist_d0, "full_circular": hist_df, "restricted": hist_dr},
        "real_focus_pairs": len(pairs),
        "real_max_relative_regret_pct": real_regret,
        "energy_terms": {
            "mean_energy": float(f1ac["Gdiff_mean_energy"]),
            "temp_variance": float(f1ac["Gdiff_temp_energy"]),
            "mean_alignment": float(f1ac["Gdiff_mean_align"]),
            "temp_alignment": float(f1ac["Gdiff_temp_align"]),
        },
    }


def make_fig2(data_out: dict) -> None:
    curves = [r for r in _read_csv(R16A / "FIG1_F1_ALLOC_CURVES.csv") if r["mode"] == "orig"]
    seeds_raw = _read_csv(R20C / "R20C_DS007216_PER_SEED.csv")
    summary = json.loads((R20C / "R20C_DS007216_SUMMARY.json").read_text(encoding="utf-8"))
    arms = [("A", "Adaptive CV → N9", ADAPT, "o", "-"),
            ("C_rho0.01", "Matched-df → N3", MATCH, "s", "--"),
            ("CV_1SE", "CV-1SE → N6", CV1SE, "^", ":")]
    hist_curves = {}
    for arm, *_ in arms:
        sub = {r["allocation"]: r for r in curves if r["arm"] == arm}
        hist_curves[arm] = {k: {"nmse": float(sub[k]["nmse_mean"]), "zero": float(sub[k]["zero_nmse"]),
                                "tm": float(sub[k]["trainmean_nmse"])} for k in ("N3", "N6", "N9")}
    z = float(next(r for r in curves if r["arm"] == "A")["zero_nmse"])
    trainmean = [float(next(r for r in curves if r["arm"] == "A" and r["allocation"] == k)["trainmean_nmse"])
                 for k in ("N3", "N6", "N9")]
    seeds = []
    for r in seeds_raw:
        pref = r["pref"]
        seeds.append({"seed": int(r["seed"]), "pref": pref, "d69": float(r["d69_mean"]),
                      "G39": float(r["G39_mean"]),
                      "support": float(r["boot_pref_rate_" + pref]),
                      "margin": float(r["preference_margin"])})
    seeds.sort(key=lambda s: s["d69"])
    hist = summary["historical_comparison"]
    hist_d69 = float(hist["historical_d69"])
    hist_support = 100.0 * float(hist["historical_conditional_bootstrap_N9_preference_stability"])
    prefs = summary["new_30_seeds"]["pref_counts"]
    ge95 = {k: sum(1 for s in seeds if s["pref"] == k and s["support"] >= 0.95) for k in ("N6", "N9")}
    below_n6 = sum(1 for s in seeds if s["pref"] == "N6" and s["support"] < 0.95)

    fig = plt.figure(figsize=(FIG_W, 2.72))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.08, 1.14, 1.02], wspace=0.31,
                          left=0.078, right=0.992, bottom=0.215, top=0.825)

    # Panel A
    ax = fig.add_subplot(gs[0, 0])
    ax.set_axisbelow(True); ax.grid(axis="y", ls="--", lw=0.45, color=GRID, alpha=0.9)
    x = np.array([0, 1, 2])
    ymin, ymax = 0.9724, 0.9845
    ax.axhspan(z, ymax, color="#F2EEE7", alpha=0.62, zorder=0)
    ax.axhline(z, color=INK, ls="-.", lw=1.35, zorder=2, label="Zero predictor (0.9734; not 1)")
    ax.plot(x, trainmean, color=FAINT, marker="x", ls="--", lw=0.85, ms=4.0, zorder=3,
            label="Training-mean baseline")
    for arm, lab, col, mk, ls in arms:
        ys = [hist_curves[arm][k]["nmse"] for k in ("N3", "N6", "N9")]
        ax.plot(x, ys, color=col, marker=mk, ls=ls, lw=1.35, ms=4.5, zorder=4, label=lab)
    ax.text(0.03, z + 0.00018, "above zero predictor (worse)", fontsize=5.4, color="#7A5A22", va="bottom")
    ax.set_xticks(x, ["N3\n(3×120)", "N6\n(6×60)", "N9\n(9×40)"])
    ax.set_xlim(-0.22, 2.22); ax.set_ylim(ymin, ymax)
    ax.set_ylabel("Common-reference NMSE", labelpad=2.5)
    ax.set_title("A. Historical curves (CBraMod)", loc="left", pad=6)
    ax.legend(frameon=True, facecolor="white", edgecolor=DIVIDER, framealpha=0.96,
              loc="upper center", ncol=2, fontsize=5.05, handlelength=1.25, columnspacing=0.55,
              borderpad=0.22, labelspacing=0.16)

    # Panel B
    ax = fig.add_subplot(gs[0, 1])
    ax.set_axisbelow(True); ax.grid(axis="y", ls="--", lw=0.45, color=GRID, alpha=0.9)
    xb = np.arange(len(seeds))
    vals = np.array([s["d69"] for s in seeds])
    for i, s in enumerate(seeds):
        c = N6 if s["pref"] == "N6" else N9
        if s["pref"] == "N6" and s["support"] < 0.95:
            ax.bar(i, vals[i], width=0.78, color="#FFFFFF", edgecolor=c, linewidth=0.5, hatch="////", zorder=3)
        else:
            ax.bar(i, vals[i], width=0.78, color=c, edgecolor=INK, linewidth=0.25, zorder=3)
    ax.axhline(0.0, color=INK, lw=0.9, zorder=4)
    ax.set_xlim(-0.9, 30.8); ax.set_ylim(-0.0056, 0.0056)
    ax.set_xticks([0, 4, 9, 14, 19, 24, 29], ["1", "5", "10", "15", "20", "25", "30"])
    ax.set_xlabel("30 inner-CV seeds, sorted by $G_{69}$")
    ax.set_ylabel(r"$G_{69}=\mathrm{NMSE}_{N6}-\mathrm{NMSE}_{N9}$")
    ax.set_title("B. 30 inner-CV seeds on fixed allocations", loc="left", pad=6)
    ax.text(0.02, 0.975, "N6 better", transform=ax.transAxes, ha="left", va="top", fontsize=5.4, color=N6, fontweight="bold")
    ax.text(0.98, 0.975, "N9 better", transform=ax.transAxes, ha="right", va="top", fontsize=5.4, color=N9, fontweight="bold")
    ax.text(0.02, 0.895, f"High-support winners (≥95%):\n{ge95['N6']} N6  ·  {ge95['N9']} N9",
            transform=ax.transAxes, ha="left", va="top", fontsize=5.4, color=INK, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=DIVIDER, linewidth=0.5, alpha=0.96))
    ax.text(0.98, 0.82, f"Historical seed\n(separate): {hist_d69:+.5f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.4, color=MUTED,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#F6F8F9", edgecolor=DIVIDER,
                      linewidth=0.45, linestyle="--"))
    ax.legend(handles=[Patch(facecolor=N6, edgecolor=INK, label="N6 ≥95%"),
                       Patch(facecolor="white", edgecolor=N6, hatch="////", label="N6 <95%"),
                       Patch(facecolor=N9, edgecolor=INK, label="N9 ≥95%")],
              frameon=True, facecolor="white", edgecolor=DIVIDER, framealpha=0.95,
              loc="lower right", fontsize=5.1, handlelength=1.0, handletextpad=0.3,
              borderpad=0.22, labelspacing=0.14)

    # Panel C
    ax = fig.add_subplot(gs[0, 2])
    ax.set_axisbelow(True); ax.grid(axis="y", ls="--", lw=0.45, color=GRID, alpha=0.9)
    sup = np.array([s["support"] for s in seeds])
    for i, s in enumerate(seeds):
        c = N6 if s["pref"] == "N6" else N9
        if s["pref"] == "N6" and s["support"] < 0.95:
            ax.bar(i, sup[i], width=0.78, color="#FFFFFF", edgecolor=c, linewidth=0.5, hatch="////", zorder=3)
        else:
            ax.bar(i, sup[i], width=0.78, color=c, edgecolor=INK, linewidth=0.25, zorder=3)
    ax.axhline(0.95, color=INK, ls="--", lw=1.0, zorder=5)
    ax.set_xlim(-0.9, 30.8); ax.set_ylim(0.0, 1.26)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticks([0, 4, 9, 14, 19, 24, 29], ["1", "5", "10", "15", "20", "25", "30"])
    ax.set_xlabel("30 inner-CV seeds (same order)")
    ax.set_ylabel("Bootstrap support", labelpad=2.5)
    ax.set_title("C. Conditional support", loc="left", pad=6)
    ax.plot([-0.4, -0.4, 24.4, 24.4], [1.02, 1.06, 1.06, 1.02], color=N6, lw=0.9, clip_on=False)
    ax.text(12.0, 1.085, f"{ge95['N6']} of 25 N6 ≥95% ({below_n6} below)", ha="center", va="bottom",
            fontsize=5.4, color=N6, fontweight="bold")
    ax.plot([25.0, 25.0, 29.4, 29.4], [1.02, 1.06, 1.06, 1.02], color=N9, lw=0.9, clip_on=False)
    ax.text(27.2, 1.085, f"{ge95['N9']} N9 ≥95%", ha="center", va="bottom", fontsize=5.4, color=N9, fontweight="bold")
    pos = ax.get_position()
    fig.text(pos.x0 + pos.width / 2.0, 0.008,
             f"Dashed: 95% cutoff · Historical bootstrap: {hist_support:.1f}% N9\n(separate design; not among the 30 seeds)",
             ha="center", va="bottom", fontsize=4.8, color=MUTED, linespacing=1.12)

    _save(fig, "fig2_allocation_evidence_r23b")
    data_out["fig2"] = {
        "historical_curves": hist_curves,
        "historical_reference": {"seed": int(hist["historical_seed"]), "d69": hist_d69,
                                 "boot_N9_support": hist_support / 100.0, "pref": "N9"},
        "zero_predictor_nmse": z,
        "seed_preferences": prefs,
        "support_ge_95_by_pref": ge95,
        "seeds_sorted_by_d69": seeds,
    }


def make_fig3(data_out: dict) -> None:
    dec = next(r for r in _read_csv(R16A / "FIG2B_F1_4TERM_DECOMP.csv")
               if r["rep"] == "F1" and r["arm_a"] == "A" and r["arm_b"] == "C_rho0.01")
    dd = _read_csv(R16D / "R16D_DELTA_D_DECOMPOSITION.csv")
    ver = json.loads((R16D / "R16D_INDEPENDENT_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
    replay = json.loads((R19B0 / "R19B1_GATE1_REPLAY.json").read_text(encoding="utf-8"))["per_run"]
    anchors = json.loads((R16CR / "R16CR_SUMMARY.json").read_text(encoding="utf-8"))["historical_r16c_anchors"]
    terms = [("Mean\nenergy", float(dec["Gdiff_mean_energy"]), ENERGY, ""),
             ("Temporal\nvariance", float(dec["Gdiff_temp_energy"]), ENERGY, ""),
             ("Mean\nalignment", float(dec["Gdiff_mean_align"]), ALIGN, "////"),
             ("Temporal\nalignment", float(dec["Gdiff_temp_align"]), ALIGN, "////")]
    total = float(dec["Gdiff_nmse"])
    energy_sum = terms[0][1] + terms[1][1]
    align_sum = terms[2][1] + terms[3][1]
    orig_abs = float(np.mean([float(r["r_abs_D0"]) for r in replay]))
    mean_indiv = float(np.mean([float(r["r_mean_abs_Dk"]) for r in replay]))
    signed_avg = float(np.mean([float(r["r_abs_mean_Dk"]) for r in replay]))
    att = 100.0 * (1.0 - mean_indiv / orig_abs)
    cancel = 100.0 * (1.0 - signed_avg / orig_abs)
    beyond = 100.0 * (1.0 - signed_avg / mean_indiv)

    fig = plt.figure(figsize=(FIG_W, 2.42))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.30, 0.92], wspace=0.36,
                          left=0.082, right=0.985, bottom=0.19, top=0.86)

    # Panel A
    ax = fig.add_subplot(gs[0, 0])
    ax.set_axisbelow(True); ax.grid(axis="y", ls="--", lw=0.45, color=GRID, alpha=0.9)
    xa = np.arange(4)
    vals = [v for _, v, _, _ in terms]
    bars = ax.bar(xa, vals, width=0.62, color=[c for _, _, c, _ in terms],
                  edgecolor=INK, linewidth=0.55, zorder=3)
    for b, (_, v, _, h) in zip(bars, terms):
        if h: b.set_hatch(h)
    for i, v in enumerate(vals):
        dy = 0.00015 if v >= 0 else -0.00015
        ax.text(xa[i], v + dy, f"{v:+.5f}", ha="center", va="bottom" if v >= 0 else "top",
                fontsize=5.75, fontweight="bold")
    ax.axhline(0, color=INK, lw=0.7, ls="--", zorder=1)
    ax.set_xticks(xa, [t for t, *_ in terms])
    ax.set_ylim(-0.0016, 0.0059)
    ax.set_ylabel(r"Contribution to $\Delta G$ (NMSE)")
    ax.set_title("A. Prediction energy dominates $\\Delta G$", loc="left", pad=6)
    ax.text(0.97, 0.95, f"Total $\\Delta G = {total:+.5f}$", transform=ax.transAxes, ha="right", va="top",
            fontsize=5.75, bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=DIVIDER, linewidth=0.5))
    ax.plot([-0.35, -0.35, 1.35, 1.35], [0.00515, 0.00555, 0.00555, 0.00515], color=ENERGY, lw=0.8, clip_on=False)
    ax.text(0.50, 0.00568, f"Energy {energy_sum:+.5f}", ha="center", va="bottom", fontsize=5.5, color=ENERGY, fontweight="bold")
    ax.plot([1.65, 1.65, 3.35, 3.35], [0.0011, 0.0015, 0.0015, 0.0011], color=ALIGN, lw=0.8, clip_on=False)
    ax.text(2.50, 0.00162, f"Alignment {align_sum:+.5f}", ha="center", va="bottom", fontsize=5.5, color=ALIGN, fontweight="bold")
    ax.legend(handles=[Patch(facecolor=ENERGY, edgecolor=INK, label="Energy"),
                       Patch(facecolor=ALIGN, edgecolor=INK, hatch="////", label="Alignment")],
              frameon=False, loc="lower left", fontsize=5.45, handlelength=1.0, handletextpad=0.3)

    # Panel B
    ax = fig.add_subplot(gs[0, 1])
    ax.set_axisbelow(True); ax.grid(axis="y", ls="--", lw=0.45, color=GRID, alpha=0.9)
    # 6 runs original -> restricted at x=0,1; historical separate at x=2.2,3.2
    for i, r in enumerate(dd):
        jointly = r["cond"].startswith("joint")
        col = MATCH if jointly else ADAPT
        mk = "s" if jointly else "o"
        ls = "-" if jointly else "--"
        ax.plot([0, 1], [float(r["D_orig"]), float(r["D_restricted"])], color=col, marker=mk, ls=ls,
                lw=1.05, ms=3.8, markeredgecolor=INK, markeredgewidth=0.35, zorder=3,
                label=("Joint runs (3)" if jointly and i == 4 else ("Allocation-only runs (3)" if not jointly and i == 0 else None)))
    ax.plot([2.2, 3.2], [float(anchors["orig_k0"]["D_F1_C1_AC"]), float(anchors["restricted_9_111"]["D_F1_C1_AC"])],
            color=INK, marker="D", ls=":", lw=1.0, ms=4.0, zorder=3, label="Historical reference")
    ax.axvline(1.65, color=DIVIDER, lw=0.8, ls="--")
    ax.axhline(0, color=INK, lw=0.65, ls="--", zorder=1)
    ax.set_xticks([0, 1, 2.2, 3.2], ["Original", "Restricted", "Historical\noriginal", "Historical\nrestricted"])
    ax.set_xlim(-0.35, 3.65)
    ax.set_ylim(-0.0014, 0.0112)
    ax.set_ylabel("Interaction $D$ (NMSE)")
    ax.set_title("B. Squared-error interaction rises under shifts", loc="left", pad=6)
    ax.text(0.5, 0.0069, "6/6 runs\nincrease", ha="center", va="center", fontsize=5.5, color=INK, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=DIVIDER, linewidth=0.5))
    ax.legend(frameon=True, facecolor="white", edgecolor=DIVIDER, framealpha=0.95,
              loc="upper left", fontsize=5.45, handlelength=1.3, borderpad=0.22, labelspacing=0.15)

    # Panel C
    ax = fig.add_subplot(gs[0, 2])
    ax.set_axisbelow(True); ax.grid(axis="x", ls="--", lw=0.45, color=GRID, alpha=0.9)
    ys = np.array([2.0, 1.0, 0.0])
    vals_c = [orig_abs, mean_indiv, signed_avg]
    cols_c = [ADAPT, CV1SE, ALIGN]
    ax.set_xscale("log")
    ax.hlines(ys, 2e-5, vals_c, color=cols_c, lw=1.4, alpha=0.65, zorder=2)
    ax.scatter(vals_c, ys, s=36, color=cols_c, edgecolor=INK, linewidth=0.5, zorder=4)
    ax.set_yticks(ys, ["Original", "Individual\nshifts (mean)", "Signed\naverage"])
    ax.set_xlim(2e-5, 2.2e-2)
    ax.set_ylim(-0.55, 2.55)
    ax.set_xlabel(r"Pearson interaction $|D^{(r)}|$ (log scale)")
    ax.set_title("C. Pearson interaction", loc="left", pad=6)
    for yv, v in zip(ys, vals_c):
        ax.text(v * 1.25, yv, f"{v:.6f}" if v >= 1e-4 else f"{v:.5f}",
                va="center", ha="left", fontsize=5.75, fontweight="bold")
    ax.annotate("", xy=(mean_indiv * 1.15, 1.26), xytext=(orig_abs * 0.88, 1.74),
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.7))
    ax.annotate("", xy=(signed_avg * 1.3, 0.26), xytext=(mean_indiv * 1.0, 0.74),
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.7))
    ax.text(0.00135, 1.52, f"−{att:.1f}%", ha="left", va="center", fontsize=5.25, color=MUTED)
    ax.text(0.000115, 0.52, f"−{cancel:.1f}% vs orig\n−{beyond:.1f}% vs indiv", ha="left", va="center",
            fontsize=5.5, color=MUTED, linespacing=1.1)

    _save(fig, "fig3_energy_alignment_r23b")
    jp = ver["pooled_delta_D_3seed_participant_avg"]["joint_historical"]
    data_out["fig3"] = {
        "energy_terms": {"mean_energy": terms[0][1], "temp_variance": terms[1][1],
                         "mean_alignment": terms[2][1], "temp_alignment": terms[3][1],
                         "total_delta_G": total},
        "D_runs": [{"cond": r["cond"], "seed": int(r["seed"]),
                    "D_orig": float(r["D_orig"]), "D_restricted": float(r["D_restricted"])} for r in dd],
        "historical_D": {"original": float(anchors["orig_k0"]["D_F1_C1_AC"]),
                         "full_circular": float(anchors["full_circ"]["D_F1_C1_AC"]),
                         "restricted": float(anchors["restricted_9_111"]["D_F1_C1_AC"])},
        "delta_D_joint": {"delta_D": jp["delta_D"]["mean"],
                          "delta_D_ci": [jp["delta_D"]["ci_low"], jp["delta_D"]["ci_high"]],
                          "delta_F1": jp["delta_F1"]["mean"],
                          "delta_F1_ci": [jp["delta_F1"]["ci_low"], jp["delta_F1"]["ci_high"]],
                          "delta_C1": jp["delta_C1"]["mean"],
                          "delta_C1_ci": [jp["delta_C1"]["ci_low"], jp["delta_C1"]["ci_high"]],
                          "c1_share": jp["descriptive_signed_C1_share"]},
        "pearson": {"original_abs_D_r": orig_abs, "mean_individual_abs_D_r": mean_indiv,
                    "signed_average_abs_D_r": signed_avg, "attenuation_pct": att,
                    "cancellation_pct": cancel, "beyond_attenuation_pct": beyond},
    }


def make_fig4(data_out: dict) -> None:
    pairs = _read_csv(R20C / "R20C_P6B1_PAIR_AUDIT.csv")
    focus_order = ["F1_ordered", "F2_ordered", "F1_bridge26", "F2_bridge26"]
    focus = {r["variant"]: r for r in pairs if r["focus_A_vs_C_B1440"] == "True"}
    syn = _read_csv(R16A / "FIG3_SYNTHETIC_REVERSALS_REGRET.csv")
    real = []
    labels = {
        "F1_ordered": "CBraMod 19-channel",
        "F2_ordered": "LaBraM 19-channel",
        "F1_bridge26": "CBraMod 26-channel",
        "F2_bridge26": "LaBraM 26-channel",
    }
    for v in focus_order:
        r = focus[v]
        real.append({"variant": v, "label": labels[v], "pref_x": "N" + r["pref_x"], "pref_y": "N" + r["pref_y"],
                     "gx": float(r["G69_x_mean"]), "gx_lo": float(r["G69_x_ci95_t_low"]),
                     "gx_hi": float(r["G69_x_ci95_t_high"]),
                     "gy": float(r["G69_y_mean"]), "gy_lo": float(r["G69_y_ci95_t_low"]),
                     "gy_hi": float(r["G69_y_ci95_t_high"]),
                     "regret": 100.0 * float(r["max_rel_regret_global"])})

    def arm_label(name: str) -> str:
        return {"A": "Adaptive CV", "C_rho0.01": "matched-df", "fixed_norm100": "Fixed-100", "CV_1SE": "CV-1SE"}.get(name, name)

    fig = plt.figure(figsize=(FIG_W, 2.58))
    ax_a = fig.add_axes([0.145, 0.205, 0.335, 0.665])   # real panel incl. labels ~48% width
    ax_b = fig.add_axes([0.615, 0.205, 0.150, 0.665])
    ax_c = fig.add_axes([0.840, 0.205, 0.145, 0.665])

    # ---- Panel A: real data ----
    ax = ax_a
    ax.set_axisbelow(True); ax.grid(axis="x", ls="--", lw=0.45, color=GRID, alpha=0.9)
    ax.axvline(0.0, color=INK, lw=0.85, ls="--", zorder=1)
    ax.axvspan(-0.015, 0.0, color="#F2EEE7", alpha=0.5, zorder=0)
    ax.axvspan(0.0, 0.019, color="#E7F3EE", alpha=0.45, zorder=0)
    ys = np.array([0.0, 1.0, 2.25, 3.25])
    for y, d in zip(ys, real):
        ax.errorbar([d["gx"]], [y - 0.16], xerr=[[d["gx"] - d["gx_lo"]], [d["gx_hi"] - d["gx"]]],
                    fmt="o", color=ADAPT, markeredgecolor=INK, markeredgewidth=0.4,
                    ms=4.4, elinewidth=1.0, capsize=2.4, zorder=4,
                    label="Adaptive CV" if d["variant"] == "F1_ordered" else None)
        ax.errorbar([d["gy"]], [y + 0.16], xerr=[[d["gy"] - d["gy_lo"]], [d["gy_hi"] - d["gy"]]],
                    fmt="s", color=MATCH, markeredgecolor=INK, markeredgewidth=0.4,
                    ms=4.0, elinewidth=1.0, capsize=2.4, zorder=4,
                    label="matched-df" if d["variant"] == "F1_ordered" else None)
    ax.set_yticks(ys, [d["label"] for d in real], fontsize=5.8)
    ax.tick_params(axis="y", pad=2)
    ax.invert_yaxis()
    ax.set_xlim(-0.015, 0.0195)
    ax.set_ylim(4.20, -1.55)
    ax.set_xticks([-0.01, 0.0, 0.01], ["−0.01", "0", "+0.01"])
    ax.set_xlabel(r"$G_{69}$ = NMSE$_{N6}$ − NMSE$_{N9}$", labelpad=2)
    ax.set_title("A. Real discovery data (B=1440)", loc="left", pad=16, fontsize=7.7)
    ax.text(0.50, -1.30, "Both probes pass gate at N3/N6/N9; real max regret 0.773%",
            transform=ax.get_yaxis_transform(), ha="center", va="center", fontsize=5.2, color=INK,
            bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=DIVIDER, linewidth=0.45))
    # compact custom row: markers and explanation
    ax.scatter([-0.0125], [-0.82], s=28, color=ADAPT, edgecolor=INK, linewidth=0.4, zorder=5)
    ax.text(-0.0108, -0.82, "Adaptive CV", va="center", ha="left", fontsize=5.2, color=INK)
    ax.scatter([0.0010], [-0.82], s=26, color=MATCH, edgecolor=INK, linewidth=0.4, marker="s", zorder=5)
    ax.text(0.0027, -0.82, "matched-df", va="center", ha="left", fontsize=5.2, color=INK)
    ax.text(0.0110, -0.82, "bars: 95% CIs", va="center", ha="left", fontsize=5.1, color=MUTED)
    ax.text(0.08, -0.34, "← favors N6", transform=ax.get_yaxis_transform(), ha="left", va="center",
            fontsize=5.25, color=MUTED)
    ax.text(0.92, -0.34, "favors N9 →", transform=ax.get_yaxis_transform(), ha="right", va="center",
            fontsize=5.25, color=MUTED)

    # ---- Panel B: synthetic endpoint reversals ----
    ax = ax_b
    ax.set_axisbelow(True); ax.grid(axis="x", ls="--", lw=0.45, color=GRID, alpha=0.9)
    y_syn = np.arange(len(syn))
    pair_labels = []
    for r in syn:
        dag = "†" if r["mechanism_class"] == "feature_offset_dependent" else ""
        if r["teacher"] == "common_balanced":
            head = "Balanced, strong"
        elif r["snr_stratum"] == "moderate":
            head = "CBraMod, moderate"
        else:
            head = "CBraMod, strong"
        pair_labels.append(f"{head}\n{arm_label(r['arm_a'])} vs {arm_label(r['arm_b'])}{dag}")
    ax.axvline(0.0, color=INK, lw=0.8, ls="--", zorder=2)
    for i, r in enumerate(syn):
        ga, gb = float(r["ga_orig"]), float(r["gb_orig"])
        sa, sb = float(r["ga_se_orig"]), float(r["gb_se_orig"])
        ax.errorbar([ga], [i], xerr=[[1.96 * sa], [1.96 * sa]], fmt="o", color=ADAPT,
                    markeredgecolor=INK, ms=3.5, elinewidth=0.7, capsize=1.5, zorder=4,
                    label="Probe a" if i == 0 else None)
        ax.errorbar([gb], [i], xerr=[[1.96 * sb], [1.96 * sb]], fmt="s", color=MATCH,
                    markeredgecolor=INK, ms=3.3, elinewidth=0.7, capsize=1.5, zorder=4,
                    label="Probe b" if i == 0 else None)
    ax.set_yticks(y_syn, pair_labels, fontsize=5.0)
    ax.tick_params(axis="y", pad=2)
    ax.invert_yaxis()
    ax.set_ylim(5.5, -0.5)
    ax.set_xlim(-0.014, 0.056)
    ax.set_xticks([-0.01, 0.0, 0.02, 0.04], ["−0.01", "0", "+0.02", "+0.04"], fontsize=5.9)
    ax.set_xlabel("Endpoint gain $G$ =\nNMSE$_{N3}$ − NMSE$_{N9}$", fontsize=5.9, labelpad=2)
    ax.set_title("B. Synthetic reversals", loc="left", pad=16, fontsize=7.5)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.50, 1.005), ncol=2,
              fontsize=5.0, handlelength=0.8, handletextpad=0.2, columnspacing=0.5, borderpad=0.0)
    ax.text(0.98, 0.01, "† offset-dependent", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=5.25, color=MUTED)

    # ---- Panel C: synthetic regret ----
    ax = ax_c
    ax.set_axisbelow(True); ax.grid(axis="x", ls="--", lw=0.45, color=GRID, alpha=0.9)
    r_ab = [100.0 * float(r["rel_min_ab_orig"]) for r in syn]
    r_ba = [100.0 * float(r["rel_min_ba_orig"]) for r in syn]
    b1 = ax.barh(y_syn - 0.17, r_ab, height=0.32, color=ADAPT, edgecolor=INK, linewidth=0.35, label=r"$a\to b$", zorder=3)
    b2 = ax.barh(y_syn + 0.17, r_ba, height=0.32, color=MATCH, edgecolor=INK, linewidth=0.35, hatch="///", label=r"$b\to a$", zorder=3)
    for bar, v in list(zip(b1, r_ab)) + list(zip(b2, r_ba)):
        if v >= 5.0:
            ax.text(v + 0.18, bar.get_y() + bar.get_height() / 2, f"{v:.2f}%", ha="left", va="center",
                    fontsize=5.25, fontweight="bold")
    ax.set_xlim(0, 8.6); ax.set_ylim(5.65, -0.65)
    ax.set_xticks([0, 2, 4, 6], ["0", "2", "4", "6"], fontsize=5.9)
    ax.set_xlabel("Synthetic regret (%)", fontsize=5.9, labelpad=2)
    ax.set_title("C. Synthetic regret", loc="left", pad=16, fontsize=7.2)
    ax.tick_params(axis="y", left=False, labelleft=False)

    _save(fig, "fig4_useful_disagreement_r23b")
    data_out["fig4"] = {
        "real": real,
        "real_max_relative_regret_pct": max(d["regret"] for d in real),
        "synthetic": [{"condition": r["condition"], "teacher": r["teacher"], "snr": r["snr_stratum"],
                       "arm_a": r["arm_a"], "arm_b": r["arm_b"], "mechanism_class": r["mechanism_class"],
                       "ga_orig": float(r["ga_orig"]), "gb_orig": float(r["gb_orig"]),
                       "ga_se_orig": float(r["ga_se_orig"]), "gb_se_orig": float(r["gb_se_orig"]),
                       "rel_min_ab_orig": float(r["rel_min_ab_orig"]),
                       "rel_min_ba_orig": float(r["rel_min_ba_orig"])} for r in syn],
        "max_synthetic_regret_pct": 100.0 * max(max(float(r["rel_min_ab_orig"]), float(r["rel_min_ba_orig"])) for r in syn),
    }


def make_supp_fig(data_out: dict) -> None:
    ver = json.loads((R16D / "R16D_INDEPENDENT_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
    jp = ver["pooled_delta_D_3seed_participant_avg"]["joint_historical"]
    vals = [jp["delta_D"]["mean"], jp["delta_F1"]["mean"], -jp["delta_C1"]["mean"]]
    los = [jp["delta_D"]["ci_low"], jp["delta_F1"]["ci_low"], -jp["delta_C1"]["ci_high"]]
    his = [jp["delta_D"]["ci_high"], jp["delta_F1"]["ci_high"], -jp["delta_C1"]["ci_low"]]
    labels = ["Change in $D$", "CBraMod gain\nchange", "−band-power\ngain change"]
    cols = [ADAPT, N6, N9]
    fig, ax = plt.subplots(figsize=(3.42, 2.18))
    fig.subplots_adjust(left=0.22, right=0.985, bottom=0.22, top=0.86)
    x = np.arange(3)
    ax.set_axisbelow(True); ax.grid(axis="y", ls="--", lw=0.45, color=GRID, alpha=0.9)
    ax.axhline(0, color=INK, lw=0.7, ls="--", zorder=1)
    bars = ax.bar(x, vals, width=0.56, color=cols, edgecolor=INK, linewidth=0.55, alpha=0.92, zorder=3)
    ax.errorbar(x, vals, yerr=[np.array(vals) - np.array(los), np.array(his) - np.array(vals)],
                fmt="none", ecolor=INK, elinewidth=1.0, capsize=3.0, zorder=4)
    for i, v in enumerate(vals):
        ax.text(x[i], his[i] + 0.00016, f"{v:+.5f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    ax.set_xticks(x, labels, fontsize=6.4)
    ax.set_ylim(-0.0007, 0.0049)
    ax.set_ylabel("Shift-induced change", fontsize=6.8)
    ax.tick_params(axis="y", labelsize=6.1)
    ax.set_title("Shift-induced attribution (joint nested seeds)", loc="left", fontsize=7.4, fontweight="bold", pad=5)
    ax.text(0.02, 0.97, "Means and 95% participant CIs; all CIs cross zero\nBand-power share 89.0% is descriptive, not causal",
            transform=ax.transAxes, ha="left", va="top", fontsize=5.8,
            bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor=DIVIDER, linewidth=0.5))
    fig.savefig(FIG_DIR / "figS1_delta_d_comparator_r23b.pdf")
    fig.savefig(FIG_DIR / "figS1_delta_d_comparator_r23b.svg")
    fig.savefig(FIG_DIR / "figS1_delta_d_comparator_r23b.png", dpi=300)
    plt.close(fig)
    data_out["figS1"] = {"delta_D": vals[0], "delta_D_ci": [los[0], his[0]],
                         "delta_F1": vals[1], "delta_F1_ci": [los[1], his[1]],
                         "delta_C1": -vals[2], "minus_delta_C1": vals[2],
                         "minus_delta_C1_ci": [los[2], his[2]],
                         "c1_share": jp["descriptive_signed_C1_share"]}


def make_contact_sheet() -> None:
    # Before assets: use old R23A assets (rendered from PDFs to PNG) and old fig1 PDF
    tmp = R23B / "_tmp_sheet"
    tmp.mkdir(parents=True, exist_ok=True)
    def pdf_to_png(pdf: pathlib.Path, tag: str, dpi: int = 140) -> Image.Image:
        out = tmp / tag
        subprocess.run(["pdftoppm", "-png", "-r", str(dpi), "-singlefile", str(pdf), str(out)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return Image.open(str(out) + ".png").convert("RGB")
    before = [pdf_to_png(FIG_DIR / n, f"b{i}") for i, n in enumerate(
        ["fig1_mechanism.pdf", "fig2_stability_vs_design.pdf", "fig3_temporal_and_delta_d.pdf", "fig4_synthetic_reversals.pdf"], 1)]
    after = [pdf_to_png(FIG_DIR / n, f"a{i}") for i, n in enumerate(
        ["fig1_questions_r23b.pdf", "fig2_allocation_evidence_r23b.pdf", "fig3_energy_alignment_r23b.pdf",
         "fig4_useful_disagreement_r23b.pdf"], 1)]
    # scale each column to common width
    def scale_to(im: Image.Image, w: int) -> Image.Image:
        return im.resize((w, max(1, int(im.height * w / im.width))), Image.LANCZOS)
    w = 980
    before = [scale_to(im, w) for im in before]
    after = [scale_to(im, w) for im in after]
    pad = 26
    sep = 30
    label_h = 30
    col_b = sum(im.height + label_h + 18 for im in before)
    col_a = sum(im.height + label_h + 18 for im in after)
    H = max(col_b, col_a) + pad * 2 + label_h
    W = 2 * w + 3 * pad + sep
    sheet = Image.new("RGB", (W, H), "white")
    from PIL import ImageDraw, ImageFont
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 24)
    except Exception:
        font = ImageFont.load_default()
    draw.text((pad, 12), "BEFORE (R23A)", fill="#1F2A30", font=font)
    draw.text((pad + w + sep, 12), "AFTER (R23B)", fill="#1F2A30", font=font)
    y1 = y2 = pad + label_h
    for im in before:
        sheet.paste(im, (pad, y1)); y1 += im.height + label_h + 18
    for im in after:
        sheet.paste(im, (pad + w + sep, y2)); y2 += im.height + label_h + 18
    sheet.save(HERE / "R23B_BEFORE_AFTER_CONTACT_SHEET.png")
    # grayscale QA strip for new main figures
    gray_rows = []
    for i, im in enumerate(after, 1):
        g = im.convert("L").convert("RGB")
        gray_rows.append(scale_to(g, w))
    gh = sum(im.height + 18 for im in gray_rows) + pad * 2 + label_h
    gs = Image.new("RGB", (w + 2 * pad, gh), "white")
    gd = ImageDraw.Draw(gs)
    gd.text((pad, 12), "GRAYSCALE CHECK — R23B FIGURES 1-4", fill="#000000", font=font)
    yy = pad + label_h
    for im in gray_rows:
        gs.paste(im, (pad, yy)); yy += im.height + 18
    gs.save(R23B / "R23B_GRAYSCALE_CHECK.png")
    subprocess.run(["rm", "-rf", str(tmp)], check=True)


def main() -> int:
    data_out = {"schema": "icme-r23b-figure-data-v1", "stage": "ICME-R23B",
                "sources": {
                    "fig1": ["icme_r16a/FIG1_F1_ALLOC_CURVES.csv", "icme_r20c/R20C_DS007216_PER_SEED.csv",
                             "icme_r20c/R20C_DS007216_SUMMARY.json", "icme_r16cr/R16CR_SUMMARY.json",
                             "icme_r16a/FIG2B_F1_4TERM_DECOMP.csv", "icme_r20c/R20C_P6B1_PAIR_AUDIT.csv"],
                    "fig2": ["icme_r16a/FIG1_F1_ALLOC_CURVES.csv", "icme_r20c/R20C_DS007216_PER_SEED.csv",
                             "icme_r20c/R20C_DS007216_SUMMARY.json"],
                    "fig3": ["icme_r16a/FIG2B_F1_4TERM_DECOMP.csv", "icme_r16d/R16D_DELTA_D_DECOMPOSITION.csv",
                             "icme_r16d/R16D_INDEPENDENT_VERIFICATION_RECEIPT.json", "icme_r19b0/R19B1_GATE1_REPLAY.json",
                             "icme_r16cr/R16CR_SUMMARY.json"],
                    "fig4": ["icme_r20c/R20C_P6B1_PAIR_AUDIT.csv", "icme_r16a/FIG3_SYNTHETIC_REVERSALS_REGRET.csv"],
                    "figS1": ["icme_r16d/R16D_INDEPENDENT_VERIFICATION_RECEIPT.json"],
                }}
    make_fig1(data_out)
    make_fig2(data_out)
    make_fig3(data_out)
    make_fig4(data_out)
    make_supp_fig(data_out)
    (R23B / "R23B_FIGURE_DATA.json").write_text(json.dumps(data_out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    make_contact_sheet()
    print("[r23b] rendered new Fig1-4, FigS1, data record, before/after contact sheet, grayscale check")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
