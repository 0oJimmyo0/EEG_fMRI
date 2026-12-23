"""Generate publication-ready A2-S5 PDF figures from the public results receipt."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from acmmm.paper_a import a2s5_common as c

TASKS = ["mosi_lv", "mosi_la", "enrico_sw", "har_ag"]
TITLES = {"mosi_lv": "CMU-MOSI: Language + Vision", "mosi_la": "CMU-MOSI: Language + Audio",
          "enrico_sw": "Enrico: Screenshot + Wireframe", "har_ag": "UCI HAR: Accelerometer + Gyroscope"}
COLORS = {25: "#1b9e77", 50: "#d95f02", 100: "#7570b3"}
MARKERS = {4: "o", 8: "s", 16: "^", 32: "D"}


def main() -> None:
    r = json.loads((c.PUBLIC_RECEIPT_DIR / "A2S5_EXPERIMENT_RESULTS_RECEIPT.json").read_text())
    cfg = c.read_json(c.config_path()); DIMS = cfg["design"]["dims"]; BUDGETS = cfg["design"]["budget_pcts"]
    figdir = c.WORKTREE / "acmmm/paper_a/figures"; figdir.mkdir(parents=True, exist_ok=True)
    L_rows = {(x["task"], x["dim"], x["budget_pct"]): x for x in r["primary_inference_B_L"] if x["variant"] == "raw_centered_pca"}
    U_rows = {(x["task"], x["dim"], x["budget_pct"]): x for x in r["primary_inference_B_U"] if x["variant"] == "raw_centered_pca"}
    # Figure 1 reliance-utility scatter
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), constrained_layout=True)
    for ax, task in zip(axes.ravel(), TASKS):
        for dim in DIMS:
            for budget in BUDGETS:
                lr = L_rows[(task, dim, budget)]; ur = U_rows[(task, dim, budget)]
                x = lr["mean"]; y = -ur["mean"]
                xerr = [[x - lr["ci95_adjusted"][0]], [lr["ci95_adjusted"][1] - x]]
                yci = [-ur["ci95_adjusted"][1], -ur["ci95_adjusted"][0]]
                yerr = [[y - yci[0]], [yci[1] - y]]
                ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt=MARKERS[dim], color=COLORS[budget],
                            alpha=0.85, markersize=6, capsize=2, label=f"d={dim}, n={budget}%")
        ax.axhline(0, color="black", lw=0.8); ax.axvline(0, color="black", lw=0.8)
        ax.axhline(0.005, color="grey", ls="--", lw=0.8); ax.axvline(0.005, color="grey", ls="--", lw=0.8)
        ax.set_title(TITLES[task], fontsize=10)
        ax.set_xlabel("L_B = NLL(interaction-removed B) - NLL(B)")
        ax.set_ylabel("-U_B = NLL(B) - NLL(A)")
        ax.grid(alpha=0.2)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=8, frameon=False)
    fig.suptitle("Reliance–utility coexistence (dots: upper-right quadrant L>0 and U<0; adjusted 95% CIs)", fontsize=11)
    fig.savefig(figdir / "A2S5_fig1_reliance_utility_scatter.pdf")
    plt.close(fig)
    # Figure 2 C model contrast heatmaps
    contrasts = r["secondary_C_model_contrasts"]
    cmap = {(x["task"], x["dim"], x["budget_pct"], x["comparator"]): x for x in contrasts}
    cells = [(dim, budget) for dim in DIMS for budget in BUDGETS]
    fig, axes = plt.subplots(2, 2, figsize=(9, 9), constrained_layout=True)
    for ax, task in zip(axes.ravel(), TASKS):
        M = np.zeros((len(cells), 4)); S = np.full((len(cells), 4), "", dtype=object)
        for i, (dim, budget) in enumerate(cells):
            for j, comp in enumerate(["A", "B", "D", "F"]):
                row = cmap[(task, dim, budget, comp)]
                M[i, j] = row["mean"]
                if row["decision"] == "C_PRACTICAL_ADVANTAGE": S[i, j] = "*"
                elif row["decision"] == "C_PRACTICAL_DISADVANTAGE": S[i, j] = "x"
        vmax = max(0.02, float(np.max(np.abs(M))))
        im = ax.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        for i in range(len(cells)):
            for j in range(4):
                ax.text(j, i, f"{M[i,j]:+.3f}{S[i,j]}", ha="center", va="center", fontsize=6)
        ax.set_yticks(range(len(cells))); ax.set_yticklabels([f"d{d},n{b}" for d, b in cells], fontsize=6)
        ax.set_xticks(range(4)); ax.set_xticklabels(["vs A", "vs B", "vs D", "vs F"], fontsize=8)
        ax.set_title(TITLES[task], fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("C model contrast ΔNLL = NLL(comparator) − NLL(C) (positive favors C; * practical advantage, x disadvantage)", fontsize=11)
    fig.savefig(figdir / "A2S5_fig2_model_contrast_matrices.pdf")
    plt.close(fig)
    # Figure 3 sensitivity comparison at budget100
    norm_rows = {(x["task"], x["dim"], x["estimand"]): x for x in r["sensitivity_block_zscore_primary"]}
    matched_rows = {(x["task"], x["dim"], x["estimand"]): x for x in r["sensitivity_matched"]}
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
    for ax, task in zip(axes.ravel(), TASKS):
        dims = DIMS; xpos = np.arange(len(dims))
        def negrow(r):
            return {"mean": -r["mean"],
                    "ci95_adjusted": [-r["ci95_adjusted"][1], -r["ci95_adjusted"][0]]}
        series = [
            ("raw L_B", [L_rows[(task, d, 100)] for d in dims], "o", "#1b9e77"),
            ("raw -U_B", [negrow(U_rows[(task, d, 100)]) for d in dims], "s", "#1b9e77"),
            ("zscore L_B", [norm_rows[(task, d, "L_B")] for d in dims], "o", "#d95f02"),
            ("zscore -U_B", [negrow(norm_rows[(task, d, "U_B")]) for d in dims], "s", "#d95f02"),
            ("matched L_B", [matched_rows[(task, d, "L_Bmatched")] for d in dims], "o", "#7570b3"),
            ("matched -U_B", [negrow(matched_rows[(task, d, "U_Bmatched")]) for d in dims], "s", "#7570b3"),
        ]
        for k, (label, rows, mk, col) in enumerate(series):
            offset = (k - 2.5) * 0.08
            y = [row["mean"] for row in rows]
            lo = [row["mean"] - row["ci95_adjusted"][0] for row in rows]
            hi = [row["ci95_adjusted"][1] - row["mean"] for row in rows]
            ax.errorbar(xpos + offset, y, yerr=[lo, hi], fmt=mk, color=col, label=label, markersize=4, capsize=2, ls="none")
        ax.axhline(0, color="black", lw=0.8); ax.axhline(0.005, color="grey", ls="--", lw=0.8)
        ax.set_xticks(xpos); ax.set_xticklabels([f"d={d}" for d in dims])
        ax.set_title(TITLES[task], fontsize=10); ax.grid(alpha=0.2)
        ax.set_ylabel("mean group-level ΔNLL (nats)")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle("Budget-100% sensitivity: raw PCA vs feature-block z-score PCA vs matched-search grid", fontsize=11)
    fig.savefig(figdir / "A2S5_fig3_sensitivity_comparison.pdf")
    plt.close(fig)
    # Figure 4 model metrics across datasets
    metrics = r["condition_model_metrics"]
    models = ["U1", "U2", "A", "B", "C", "D", "F"]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6), constrained_layout=True)
    for col, task in enumerate(TASKS):
        by_model_nll = defaultdict(list); by_model_bacc = defaultdict(list)
        for row in metrics:
            if row["task"] == task and row["variant"] == "raw_centered_pca" and row["model"] in models:
                by_model_nll[row["model"]].append(row["nll_mean_group"])
                by_model_bacc[row["model"]].append(row["balanced_accuracy"])
        x = np.arange(len(models))
        ax = axes[0, col]
        ax.bar(x, [np.mean(by_model_nll[m]) for m in models], yerr=[np.std(by_model_nll[m], ddof=1) for m in models], capsize=2, color="#4c72b0")
        ax.set_xticks(x); ax.set_xticklabels(models, fontsize=8); ax.set_title(TITLES[task], fontsize=9)
        if col == 0: ax.set_ylabel("Mean group-balanced NLL (lower better)")
        ax = axes[1, col]
        ax.bar(x, [np.mean(by_model_bacc[m]) for m in models], yerr=[np.std(by_model_bacc[m], ddof=1) for m in models], capsize=2, color="#55a868")
        ax.set_xticks(x); ax.set_xticklabels(models, fontsize=8)
        if col == 0: ax.set_ylabel("Mean balanced accuracy (higher better)")
    fig.suptitle(f"Model performance across {len(DIMS)*len(BUDGETS)} development cells per dataset (mean ± SD; raw PCA preprocessing)", fontsize=11)
    fig.savefig(figdir / "A2S5_fig4_model_performance.pdf")
    plt.close(fig)
    print(json.dumps({"figures": [p.name for p in sorted(figdir.glob("A2S5_*.pdf"))]}, indent=2))


if __name__ == "__main__":
    main()
