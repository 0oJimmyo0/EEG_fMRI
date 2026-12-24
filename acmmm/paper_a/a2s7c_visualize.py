"""A2-S7C vector PDF figures from public statistical results receipt."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from acmmm.paper_a import a2s7c_common as c


def main() -> None:
    t0 = time.time()
    stats = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S7C_STATISTICAL_RESULTS_RECEIPT.json")
    fig_dir = c.FIG_DIR; fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8})
    cell_rows = stats["cell_rows"]
    primary = [r for r in cell_rows if r["arch"] in c.INTERACTION_ARCHS]
    kl_rows = [r for r in stats["kl_decomposition_rows"] if r["arch"] in c.INTERACTION_ARCHS]

    # Figure 1: KL distortion vs teacher-error alignment (vector scatter + zero-risk line)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    colors = {"D1": "#1f77b4", "D2": "#2ca02c", "D3": "#ff7f0e", "D4": "#d62728"}
    markers = {"D1": "o", "D2": "s", "D3": "^", "D4": "D"}
    xs = [r["KL_distortion"]["mean"] for r in kl_rows]
    ys = [r["teacher_error_alignment"]["mean"] for r in kl_rows]
    styles = [r["projection"] for r in kl_rows]
    for P in c.PROJECTIONS:
        idx = [i for i, s in enumerate(styles) if s == P]
        ax.scatter([xs[i] for i in idx], [ys[i] for i in idx], s=24, c=colors[P],
                   marker=markers[P], label=P, alpha=0.85, edgecolors="none")
    lim = max(max(xs), max([abs(y) for y in ys]) + 1e-3) * 1.08
    grid = np.linspace(0, max(xs) * 1.05 + 1e-6, 100)
    ax.plot(grid, -grid, color="black", lw=0.8, ls="--", label="risk difference L = 0")
    ax.axhline(0, color="gray", lw=0.6)
    ax.set_xlabel("Predictive distortion: mean KL(p_f || p_Pf) [nats]")
    ax.set_ylabel("Teacher-error alignment: mean (p_f - e_y)^T(Pf - f) [nats]")
    ax.set_title("A2-S7C: KL distortion vs teacher-error alignment (96 primary cells)")
    ax.legend(frameon=False, ncol=2, loc="best")
    ax.grid(alpha=0.2, lw=0.4)
    fig.tight_layout()
    f1 = fig_dir / "A2S7C_fig1_kl_alignment.pdf"; fig.savefig(f1, format="pdf"); plt.close(fig)

    # Figure 2: heatmaps of L, U, G for primary cells tasks x (arch, projection)
    cols = [(a, P) for a in c.INTERACTION_ARCHS for P in c.PROJECTIONS]
    tasks = list(c.ALL_TASKS)
    def mat(field):
        M = np.zeros((len(tasks), len(cols)))
        for i, t in enumerate(tasks):
            for j, (a, P) in enumerate(cols):
                rec = next(r for r in primary if r["task"] == t and r["arch"] == a and r["projection"] == P)
                M[i, j] = rec[field]["mean"]
        return M
    mats = [("L = NLL(Pf) - NLL(f)", mat("L")), ("U = NLL(ADD) - NLL(f)", mat("U")), ("G = NLL(Pf) - NLL(ADD)", mat("G"))]
    fig, axes = plt.subplots(3, 1, figsize=(11.0, 6.8), sharex=True)
    for ax, (title, M) in zip(axes, mats):
        vmax = float(np.max(np.abs(M))) + 1e-6
        im = ax.pcolormesh(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax, edgecolors="white", linewidth=0.4)
        ax.set_yticks(np.arange(len(tasks)) + 0.5); ax.set_yticklabels(tasks)
        ax.set_title(f"{title}  (color scale +/-{vmax:.3f})", fontsize=8)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j + 0.5, i + 0.5, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=5.2)
    axes[-1].set_xticks(np.arange(len(cols)) + 0.5)
    axes[-1].set_xticklabels([f"{a}\n{P}" for a, P in cols], fontsize=6)
    fig.suptitle("A2-S7C primary cell means (nats; d=32, full budget)", fontsize=9)
    fig.tight_layout()
    f2 = fig_dir / "A2S7C_fig2_LUG_cells.pdf"; fig.savefig(f2, format="pdf"); plt.close(fig)

    # Figure 3: teacher-quality strata classification counts + teacher validation comparison
    strata_rows = stats["teacher_quality_strata_LG_rows"]
    strata_names = ["competitive", "noncompetitive", "stable", "unstable"]
    strict_counts = []; practical_counts = []
    for s in strata_names:
        rows_s = [r for r in strata_rows if r["stratum"] == s]
        strict_counts.append(sum(1 for r in rows_s if r["classification"]["strict_simultaneous_disagreement_supported"]))
        practical_counts.append(sum(1 for r in rows_s if r["classification"]["practical_both_supported"]))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8))
    x = np.arange(len(strata_names)); w = 0.36
    ax1.bar(x - w / 2, strict_counts, width=w, label="strict supported", color="#4c78a8")
    ax1.bar(x + w / 2, practical_counts, width=w, label="practical-both", color="#f58518")
    ax1.set_xticks(x); ax1.set_xticklabels(strata_names)
    ax1.set_ylabel("Primary cells (of 96 per stratum)")
    ax1.set_title("Teacher-quality strata: reversal cells")
    ax1.legend(frameon=False, fontsize=7)
    qsum = stats["teacher_quality_summary"]
    for arch in c.ARCHS:
        rs = [q for q in qsum if q["arch"] == arch]
        ax2.scatter([q["add_val_nll_mean"] for q in rs], [q["teacher_val_nll_mean"] for q in rs],
                    s=26, label=arch, alpha=0.85)
    lo = min(min(q["add_val_nll_mean"] for q in qsum), min(q["teacher_val_nll_mean"] for q in qsum))
    hi = max(max(q["add_val_nll_mean"] for q in qsum), max(q["teacher_val_nll_mean"] for q in qsum))
    ax2.plot([lo, hi], [lo, hi], color="black", lw=0.7, ls="--")
    ax2.set_xlabel("ADD inner-CV validation NLL [nats]")
    ax2.set_ylabel("Teacher inner-CV validation NLL [nats]")
    ax2.set_title("Training-only teacher-quality validation")
    ax2.legend(frameon=False, fontsize=6, ncol=2)
    ax2.grid(alpha=0.2, lw=0.4)
    fig.tight_layout()
    f3 = fig_dir / "A2S7C_fig3_teacher_quality_strata.pdf"; fig.savefig(f3, format="pdf"); plt.close(fig)

    receipt = {
        "schema_version": "paper_a_a2s7c_visualization_receipt_v1",
        "status": "A2S7C_VECTOR_FIGURES_GENERATED",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "figures": [{"file": p.name, "sha256": c.sha_file(p), "bytes": p.stat().st_size}
                    for p in (f1, f2, f3)],
        "vector_only": True,
        "timing": {"visualize_wall_s": float(time.time() - t0)},
        "stop_boundary": "STOP after A2-S7C; no sealed evaluation or additional experiments.",
    }
    c.write_json(c.PUBLIC_RECEIPT_DIR / "A2S7C_VISUALIZATION_RECEIPT.json", receipt)
    print(json.dumps({"status": receipt["status"], "figures": [x["file"] for x in receipt["figures"]]}, indent=2))


if __name__ == "__main__":
    main()
