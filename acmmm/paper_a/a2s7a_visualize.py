"""A2-S7A public-safe aggregate figures (3 vector PDFs).

Uses only public receipt aggregates and the analytic counterexample; no raw data.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from acmmm.paper_a import a2s7a_common as c


def _load(name: str) -> dict:
    return json.loads((c.PUBLIC_RECEIPT_DIR / name).read_text(encoding="utf-8"))


def main() -> None:
    mech = _load("A2S7A_MECHANISM_RESULTS_RECEIPT.json")
    c.FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                         "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "pdf.fonttype": 42, "ps.fonttype": 42})

    # ---------------- Figure 1 ----------------
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax = axes[0]
    ts = 0.2
    def ell(s):
        return 0.5 * (np.logaddexp(0, -s) + np.logaddexp(0, s))
    def Lexact(p, cv):
        return (1 - p) * (ell(ts - cv) - ell(ts)) + p * (ell(ts - cv) - ell(ts - 2 * cv))
    cs = np.linspace(0, 20, 300)
    for p in (0.0, 0.25, 0.5, 0.6):
        ax.plot(cs, [Lexact(p, x) for x in cs], label=f"p={p:g}")
    ax.axhline(c.PRACTICAL, ls=":", lw=0.8, color="grey")
    ax.axhline(-c.PRACTICAL, ls=":", lw=0.8, color="grey")
    ax.axhline(0, lw=0.8, color="black")
    ax.set_xlabel("c in f = t + c(X1 X2 - 1), t = 0.2")
    ax.set_ylabel(r"Product-marginal reliance $L_p(c,t)$ (nats)")
    ax.set_title("(a) Interaction counterexample: unbounded reliance")
    ax.legend(frameon=False)

    ax = axes[1]
    summary = mech["moment_decomposition_summary"]
    tasks = list(c.DATASET_TASKS)
    labels = ["MOSI L+V", "MOSI L+A", "Enrico", "UCI HAR"]
    archs = ["LRTF", "MIF"]
    x = np.arange(len(tasks)); w = 0.35
    for j, arch in enumerate(archs):
        eh = []; sl = []
        for task in tasks:
            row = next(r for r in summary if r["task"] == task and r["dim"] == 32 and r["arch"] == arch)
            eh.append(row["mean_Eh_norm"]); sl.append(row["mean_slope_correction_norm"])
        ax.bar(x + (j - 0.5) * w, eh, width=w / 2.1, label=f"{arch} ||E[h]||")
        ax.bar(x + (j - 0.5) * w + w / 2.1, sl, width=w / 2.1, label=f"{arch} ||Σ†E[Xh]||")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Mean norm across d=32 cases")
    ax.set_title("(b) Moment decomposition: slope correction dominates")
    ax.legend(frameon=False, ncol=2, fontsize=7)
    fig.tight_layout()
    fig.savefig(c.FIG_DIR / "A2S7A_fig1_math_dependence_mechanism.pdf", bbox_inches="tight")
    plt.close(fig)

    # ---------------- Figure 2 ----------------
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    proj_order = ["D1", "D2", "D2-I", "D2-S", "D3", "D4"]
    colors = {"D1": "#7f7f7f", "D2": "#1f77b4", "D2-I": "#2ca02c", "D2-S": "#ff7f0e", "D3": "#d62728", "D4": "#9467bd"}
    ax = axes[0]
    rows = [r for r in mech["primary_LU_rows_d32"] if r["task"] == "enrico_sw" and r["arch"] == "LRTF"
            and str(r["estimand"]).startswith("L_")]
    rmap = {r["projection"]: r for r in rows}
    xs = np.arange(len(proj_order))
    for i, P in enumerate(proj_order):
        r = rmap[P]
        m = r["mean"]; lo, hi = r["ci95_adjusted"]
        ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="o", color=colors[P], capsize=3, ms=5)
    ax.axhline(0, color="black", lw=0.8)
    ax.axhline(c.PRACTICAL, ls=":", color="grey", lw=0.8)
    ax.axhline(-c.PRACTICAL, ls=":", color="grey", lw=0.8)
    ax.set_xticks(xs); ax.set_xticklabels(proj_order)
    ax.set_ylabel(r"$L_P = \mathrm{NLL}(P f)-\mathrm{NLL}(f)$ (nats)")
    ax.set_title("(a) Enrico LRTF d=32: D2→D3 reliance sign reversal")

    ax = axes[1]
    p6 = ["D0", "D1", "D2-I", "D2-S", "D3"]
    for i, task, col, marker in ((0, "enrico_sw", "#d62728", "o"), (1, "har_ag", "#1f77b4", "s")):
        rows = [r for r in mech["A2S6A_B_LU_rows_d32"] if r["task"] == task and str(r["estimand"]).startswith("L_")]
        rm = {r["projection"]: r for r in rows}
        means = [rm[p]["mean"] for p in p6]
        los = [rm[p]["ci95_adjusted"][0] for p in p6]; his = [rm[p]["ci95_adjusted"][1] for p in p6]
        off = -0.08 if i == 0 else 0.08
        ax.errorbar(np.arange(len(p6)) + off, means,
                    yerr=[np.array(means) - np.array(los), np.array(his) - np.array(means)],
                    fmt=marker, color=col, capsize=3, ms=4.5, label="Enrico" if task == "enrico_sw" else "UCI HAR")
    ax.axhline(0, color="black", lw=0.8)
    ax.axhline(c.PRACTICAL, ls=":", color="grey", lw=0.8)
    ax.axhline(-c.PRACTICAL, ls=":", color="grey", lw=0.8)
    ax.set_xticks(np.arange(len(p6))); ax.set_xticklabels(p6)
    ax.set_ylabel(r"$L_P$ for historical bilinear B (nats)")
    ax.set_title("(b) A2-S6A B d=32: intercept/slope corrections")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(c.FIG_DIR / "A2S7A_fig2_projection_moment_reversal.pdf", bbox_inches="tight")
    plt.close(fig)

    # ---------------- Figure 3 ----------------
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.8))
    # (a) practical positive G counts by architecture and projection
    ax = axes[0]
    archs = ["CONCAT", "LRTF", "MIF"]
    p_show = ["D1", "D2", "D2-I", "D2-S", "D3", "D4"]
    for dim, hatch, alpha in ((32, "", 0.9), (8, "//", 0.55)):
        rows = mech["G_rows_d32"] if dim == 32 else mech["G_rows_d8_sensitivity"]
        for ai, arch in enumerate(archs):
            xs = np.arange(len(p_show))
            counts = []
            for P in p_show:
                counts.append(sum(1 for r in rows if r["arch"] == arch and r["projection"] == P and r["practical_positive_gap"]))
            ax.bar(xs + (ai - 1) * 0.26, counts, width=0.24, alpha=alpha, hatch=hatch,
                   label=f"{arch} d{dim}", color={"CONCAT": "#7f7f7f", "LRTF": "#1f77b4", "MIF": "#d62728"}[arch])
    ax.set_xticks(np.arange(len(p_show))); ax.set_xticklabels(p_show, rotation=25)
    ax.set_ylabel("Cells with practical positive G (of 4 tasks)")
    ax.set_title("(a) Projection-retraining gap G by architecture")
    ax.legend(frameon=False, fontsize=6, ncol=2)

    # (b) G_D3 vs teacher NLL group
    ax = axes[1]
    trows = mech["teacher_quality_mechanism_rows"]
    for arch, col, marker in (("ADD", "#2ca02c", "P"), ("CONCAT", "#7f7f7f", "^"),
                              ("LRTF", "#1f77b4", "o"), ("MIF", "#d62728", "s")):
        sub = [r for r in trows if r["arch"] == arch]
        ax.scatter([r["teacher_nll_group"] for r in sub], [r["G_D3"] for r in sub],
                   s=26 if arch in ("LRTF", "MIF") else 18, alpha=0.85, color=col, marker=marker,
                   label=arch, edgecolor="white", linewidth=0.4)
    ax.axhline(c.PRACTICAL, ls=":", color="grey", lw=0.8)
    ax.set_xlabel("Teacher group-balanced NLL")
    ax.set_ylabel(r"$G_{D3}$ (nats)")
    ax.set_title("(b) Teacher predictive quality vs gap")
    ax.legend(frameon=False, fontsize=7)

    # (c) seed SD of teacher vs seed SD of G_D3
    ax = axes[2]
    for arch, col, marker in (("ADD", "#2ca02c", "P"), ("CONCAT", "#7f7f7f", "^"),
                              ("LRTF", "#1f77b4", "o"), ("MIF", "#d62728", "s")):
        sub = [r for r in trows if r["arch"] == arch and r.get("seed_G_D3_sd") is not None]
        ax.scatter([r["teacher_seed_nll_sd"] for r in sub], [r["seed_G_D3_sd"] for r in sub],
                   s=24, alpha=0.85, color=col, marker=marker, label=arch, edgecolor="white", linewidth=0.4)
    ax.set_xlabel("Teacher group-NLL seed SD")
    ax.set_ylabel(r"$G_{D3}$ seed SD")
    ax.set_title("(c) Initialization sensitivity vs gap variability")
    fig.tight_layout()
    fig.savefig(c.FIG_DIR / "A2S7A_fig3_gap_teacher_sensitivity.pdf", bbox_inches="tight")
    plt.close(fig)
    print({"figures_written": 3})


if __name__ == "__main__":
    main()
