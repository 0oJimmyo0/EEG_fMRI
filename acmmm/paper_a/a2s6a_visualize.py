"""Generate publication-ready A2-S6A PDF figures from the public diagnostics receipt."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from acmmm.paper_a import a2s6a_common as c

TASKS = ["mosi_lv", "mosi_la", "enrico_sw", "har_ag"]
TITLES = {"mosi_lv": "CMU-MOSI: Language + Vision", "mosi_la": "CMU-MOSI: Language + Audio",
          "enrico_sw": "Enrico: Screenshot + Wireframe", "har_ag": "UCI HAR: Accelerometer + Gyroscope"}
DISTINCT = ["D0", "D1", "D3"]
DIAG_COLORS = {"D0": "#1b9e77", "D1": "#d95f02", "D3": "#7570b3"}
DIAG_MARKERS = {"D0": "o", "D1": "s", "D3": "^"}
PAIR_LABELS = [("D1", "D0"), ("D3", "D0"), ("D3", "D1")]


def main() -> None:
    r = json.loads((c.PUBLIC_RECEIPT_DIR / "A2S6A_DIAGNOSTICS_RESULTS_RECEIPT.json").read_text())
    figdir = c.WORKTREE / "acmmm/paper_a/figures"; figdir.mkdir(parents=True, exist_ok=True)
    rows = {(x["task"], int(x["dim"]), x["diagnostic"], x["estimand"]): x for x in r["diagnostic_inference_rows"]}
    pairs = {(x["task"], int(x["dim"]), x["diagnostic_first"], x["diagnostic_second"]): x for x in r["pairwise_projection_disagreement"]}

    # Figure 1: reliance under distinct diagnostics + shared U
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for ax, task in zip(axes.ravel(), TASKS):
        xs = []; labels = []
        k = 0
        for diag in DISTINCT:
            for dim in (8, 32):
                row = rows[(task, dim, diag, f"L_{diag}")]
                y = row["mean"]; lo, hi = row["ci95_adjusted"]
                ax.errorbar(k, y, yerr=[[y - lo], [hi - y]], fmt=DIAG_MARKERS[diag], color=DIAG_COLORS[diag],
                            capsize=3, markersize=5)
                xs.append(k); labels.append(f"{diag}\nd{dim}"); k += 1
        # U is shared across diagnostics: plot once per dimension with offset
        for j, dim in enumerate((8, 32)):
            ur = rows[(task, dim, "D0", "U")]
            y = ur["mean"]; lo, hi = ur["ci95_adjusted"]
            xpos = len(DISTINCT) * 2 + j
            ax.errorbar(xpos, y, yerr=[[y - lo], [hi - y]], fmt="D", color="#444444", capsize=3, markersize=5,
                        label="U (same all diagnostics)" if j == 0 else None)
            xs.append(xpos); labels.append(f"U\nd{dim}")
        ax.axhline(0, color="black", lw=0.8)
        ax.axhline(0.005, color="grey", ls="--", lw=0.8)
        ax.axhline(-0.005, color="grey", ls="--", lw=0.8)
        ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=6)
        ax.set_title(TITLES[task], fontsize=10); ax.grid(alpha=0.2)
        ax.set_ylabel("group-level ΔNLL (nats)")
    h, l = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("A2-S6A reliance L_diag = NLL(projection) − NLL(frozen B) and shared U = NLL(A) − NLL(B)\n"
                 "(negative U favors additive A; dots/bars are Bonferroni-adjusted 95% CIs; practical margin ±0.005 nats)", fontsize=11)
    fig.savefig(figdir / "A2S6A_fig1_diagnostic_reliance_comparison.pdf")
    plt.close(fig)

    # Figure 2: pairwise projection disagreement heatmaps
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for ax, task in zip(axes.ravel(), TASKS):
        M = np.zeros((2, 3)); S = np.full((2, 3), "", dtype=object)
        for i, dim in enumerate((8, 32)):
            for j, (da, db) in enumerate(PAIR_LABELS):
                row = pairs[(task, dim, da, db)]
                M[i, j] = row["mean"]
                if row["practical_disagreement"]:
                    S[i, j] = "*" if row["decision"].endswith("FIRST_WORSE_HIGHER_NLL") else "x"
        vmax = max(0.02, float(np.max(np.abs(M))))
        im = ax.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        for i in range(2):
            for j in range(3):
                ax.text(j, i, f"{M[i,j]:+.3f}{S[i,j]}", ha="center", va="center", fontsize=8)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["d=8", "d=32"])
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["D1−D0", "D3−D0", "D3−D1"], fontsize=8)
        ax.set_title(TITLES[task], fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("A2-S6A pairwise projection disagreement ΔL = NLL(diag_a) − NLL(diag_b)\n"
                 "(negative: second diagnostic projects closer/better; * / x marks practical disagreement with adjusted CI; M=24)", fontsize=11)
    fig.savefig(figdir / "A2S6A_fig2_projection_disagreement.pdf")
    plt.close(fig)

    # Figure 3: support matrix and centering sensitivity
    cells = sorted({(x["task"], int(x["dim"])) for x in r["cell_diagnostic_classification"]})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    ax = axes[0]
    keys = ["support_D0", "support_D1", "support_D2_alias", "support_D3"]
    mat = np.zeros((len(cells), len(keys)))
    for i, (task, dim) in enumerate(cells):
        row = next(x for x in r["cell_diagnostic_classification"] if x["task"] == task and int(x["dim"]) == dim)
        for j, k in enumerate(keys):
            mat[i, j] = 1.0 if row[k] else 0.0
    ax.imshow(mat, cmap="Greens", vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(len(cells))); ax.set_yticklabels([f"{t} d{d}" for t, d in cells], fontsize=7)
    ax.set_xticks(range(4)); ax.set_xticklabels(["D0", "D1", "D2=alias", "D3"], fontsize=8)
    for i in range(len(cells)):
        for j in range(4):
            ax.text(j, i, "yes" if mat[i, j] else "no", ha="center", va="center", fontsize=7,
                    color="white" if mat[i, j] else "black")
    ax.set_title("Simultaneous directional-disagreement support by diagnostic (M=16)", fontsize=10)
    ax2 = axes[1]
    xpos = np.arange(len(cells))
    for j, (da, db) in enumerate((("D1", "D0"), ("D3", "D0"), ("D3", "D1"))):
        means = []; lows = []; highs = []
        for (task, dim) in cells:
            row = pairs[(task, dim, da, db)]
            means.append(row["mean"]); lows.append(row["ci95_adjusted"][0]); highs.append(row["ci95_adjusted"][1])
        ax2.errorbar(xpos + (j - 1) * 0.18, means,
                     yerr=[np.asarray(means) - np.asarray(lows), np.asarray(highs) - np.asarray(means)],
                     fmt="o", capsize=2, markersize=4, label=f"{da}−{db}")
    ax2.axhline(0, color="black", lw=0.8); ax2.axhline(0.005, color="grey", ls="--", lw=0.8); ax2.axhline(-0.005, color="grey", ls="--", lw=0.8)
    ax2.set_xticks(xpos); ax2.set_xticklabels([f"{t}\nd{d}" for t, d in cells], fontsize=6)
    ax2.set_ylabel("pairwise ΔNLL (nats)"); ax2.grid(alpha=0.2); ax2.legend(fontsize=7, frameon=False)
    ax2.set_title("Centering sensitivity D1−D0 and joint-LS shifts D3−D0 / D3−D1", fontsize=9)
    fig.suptitle("Diagnostic support survives official EMAP and coefficient deletion; joint-distribution LS is more favorable to B\n"
                 "D2 training-reference equals D0 to <=1.2e-14 max abs logit; D1−D0 centering shifts are small/CI-inclusive", fontsize=10)
    fig.savefig(figdir / "A2S6A_fig3_support_and_centering.pdf")
    plt.close(fig)
    print(json.dumps({"figures": [p.name for p in sorted(figdir.glob("A2S6A_*.pdf"))]}, indent=2))


if __name__ == "__main__":
    main()
