"""A2-S6B figures from the public statistical results receipt (vector PDFs)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from acmmm.paper_a import a2s6b_common as c

TASKS = ["mosi_lv", "mosi_la", "enrico_sw", "har_ag"]
TITLES = {"mosi_lv": "CMU-MOSI L+V", "mosi_la": "CMU-MOSI L+A", "enrico_sw": "Enrico", "har_ag": "UCI HAR"}
ARCHS = ["U1", "U2", "ADD", "CONCAT", "LRTF", "MIF"]
FULL = ["ADD", "CONCAT", "LRTF", "MIF"]
INTER = ["CONCAT", "LRTF", "MIF"]
PROJ = ["D1", "D2", "D3", "D4"]


def main() -> None:
    r = json.loads((c.PUBLIC_RECEIPT_DIR / "A2S6B_STATISTICAL_RESULTS_RECEIPT.json").read_text())
    figdir = c.WORKTREE / "acmmm/paper_a/figures"; figdir.mkdir(parents=True, exist_ok=True)
    cm = {(x["task"], x["dim"], x["arch"], x["condition"]): x for x in r["condition_metrics"]}

    # Figure 1: full predictor architecture NLL and balanced accuracy at d=32
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5), constrained_layout=True)
    for col, task in enumerate(TASKS):
        vals = [cm[(task, 32, a, "FULL")]["nll_mean_group"] for a in ARCHS]
        errs = [cm[(task, 32, a, "FULL")]["nll_mean_group_seed_sd"] for a in ARCHS]
        ax = axes[0, col]
        ax.bar(np.arange(len(ARCHS)), vals, yerr=errs, capsize=2, color=["#999999", "#999999", "#1b9e77", "#d95f02", "#7570b3", "#e7298a"])
        ax.set_xticks(np.arange(len(ARCHS))); ax.set_xticklabels(ARCHS, rotation=45, fontsize=7)
        ax.set_title(TITLES[task], fontsize=9)
        if col == 0: ax.set_ylabel("Group-balanced NLL (d=32, lower better)")
        ax2 = axes[1, col]
        bacc = [cm[(task, 32, a, "FULL")]["balanced_accuracy"] for a in ARCHS]
        bacc_sd = [cm[(task, 32, a, "FULL")].get("balanced_accuracy_seed_sd") or 0.0 for a in ARCHS]
        ax2.bar(np.arange(len(ARCHS)), bacc, yerr=bacc_sd, capsize=2, color=["#999999", "#999999", "#1b9e77", "#d95f02", "#7570b3", "#e7298a"])
        ax2.set_xticks(np.arange(len(ARCHS))); ax2.set_xticklabels(ARCHS, rotation=45, fontsize=7)
        ax2.set_ylim(0, 1.0)
        if col == 0: ax2.set_ylabel("Balanced accuracy")
    fig.suptitle("A2-S6B frozen neural architectures at d=32, budget 100% (mean ± initialization-seed SD; U1/U2 unimodal, ADD additive baseline, CONCAT/LRTF/MIF interaction-capable)", fontsize=10)
    fig.savefig(figdir / "A2S6B_fig1_architecture_performance.pdf"); plt.close(fig)

    # Figure 2: G projection gap heatmaps with simultaneous-support overlay
    prim = {(x["task"], x["dim"], x["arch"], x["projection"]): x for x in r["primary_family_rows_d32"] if x["estimand"].startswith("L_")}
    g_rows = {(x["task"], x["dim"], x["arch"], x["projection"]): x for x in r["G_family_rows_d32"]}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True)
    for ax, task in zip(axes.ravel(), TASKS):
        M = np.zeros((len(INTER) * len(PROJ), 1)); labels = []
        marks = []
        for a in INTER:
            for p in PROJ:
                row = g_rows[(task, 32, a, p)]; pr = prim[(task, 32, a, p)]
                M[len(labels), 0] = row["mean"]
                m = ""
                if row["practical_positive_gap"]: m += "*"
                elif row["practical_negative_gap"]: m += "x"
                if pr["simultaneous_statistical_support"]: m += "S"
                marks.append(m); labels.append(f"{a}/{p}")
        vmax = max(0.02, float(np.max(np.abs(M))))
        im = ax.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        for i in range(M.shape[0]):
            ax.text(0, i, f"{M[i,0]:+.3f} {marks[i]}", ha="center", va="center", fontsize=7)
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=7); ax.set_xticks([])
        ax.set_title(TITLES[task], fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("A2-S6B projection-retraining gap G = NLL(projection) - NLL(retrained ADD) at d=32\n(* practical positive G, x practical negative G, S simultaneous L>0 & U<0; positive G favors retrained additive)", fontsize=10)
    fig.savefig(figdir / "A2S6B_fig2_projection_gap_matrices.pdf"); plt.close(fig)

    # Figure 3: D4 gap reduction contrasts vs D1/D3 with adjusted CIs
    d4 = {(x["task"], x["dim"], x["arch"], x["projection_second"]): x for x in r["D4_gap_contrast_rows_d32"]}
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    for ax, task in zip(axes.ravel(), TASKS):
        xpos = np.arange(len(INTER)); offsets = [-0.16, 0.16]
        for j, pair in enumerate(("D1", "D3")):
            means = []; lo = []; hi = []
            for a in INTER:
                row = d4[(task, 32, a, pair)]; means.append(row["mean"]); lo.append(row["ci95_adjusted"][0]); hi.append(row["ci95_adjusted"][1])
            means = np.asarray(means); lo = np.asarray(lo); hi = np.asarray(hi)
            ax.errorbar(xpos + offsets[j], means, yerr=[means - lo, hi - means], fmt="o" if pair == "D1" else "s",
                        capsize=3, label=f"D4−{pair}")
        ax.axhline(0, color="black", lw=0.8); ax.axhline(0.005, color="grey", ls="--", lw=0.8); ax.axhline(-0.005, color="grey", ls="--", lw=0.8)
        ax.set_xticks(xpos); ax.set_xticklabels(INTER, fontsize=8)
        ax.set_title(TITLES[task], fontsize=10); ax.grid(alpha=0.2)
        if task == TASKS[0]: ax.set_ylabel("D4−P gap contrast ΔNLL (negative reduces gap)")
    h, l = axes.ravel()[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.suptitle("A2-S6B D4 nonlinear additive projection versus D1 evaluation-EMAP and D3 linear additive projection (Bonferroni M=24 adjusted 95% CIs, d=32)", fontsize=10)
    fig.savefig(figdir / "A2S6B_fig3_D4_gap_reduction.pdf"); plt.close(fig)
    print(json.dumps({"figures": [p.name for p in sorted(figdir.glob("A2S6B_*.pdf"))]}, indent=2))


if __name__ == "__main__":
    main()
