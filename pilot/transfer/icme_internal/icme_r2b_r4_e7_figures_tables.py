"""ICME-R2B-R4 E7: reproducible vector figures (PDF+SVG) and LaTeX-ready tables.

Reads verified public-safe CSVs/JSONs only. All values traceable to artifacts.
Zero-reference lines and uncertainty labels included where applicable.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os_env = None
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
FIG = HERE / "figures"
TAB = HERE / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 7.5, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "axes.spines.top": False, "axes.spines.right": False,
})
REPS = ["C1", "C2", "F1", "F2", "M1", "M2"]
COLORS = {"C1": "#4C78A8", "C2": "#F58518", "F1": "#54A24B", "F2": "#E45756", "M1": "#72B7B2", "M2": "#B279A2"}
VAR_TO_REP = {"C1_ordered": "C1", "C2_ordered": "C2", "F1_ordered": "F1", "F2_ordered": "F2",
              "M1_ordered": "M1", "M2_native": "M2"}


def read_csv(name):
    with (HERE / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, stem):
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def float_or_none(v):
    if v is None or v == "" or v == "None":
        return None
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except Exception:
        return None


def tex_escape(s):
    return str(s).replace("_", "\\_").replace("%", "\\%").replace("&", "\\&").replace("#", "\\#")


def write_tex(stem, caption, label, header, rows):
    lines = [
        "\\begin{table}[t]", "\\centering", "\\small",
        f"\\caption{{{caption}}}", f"\\label{{{label}}}",
        "\\begin{tabular}{" + "l" + "r" * (len(header) - 1) + "}", "\\hline",
        " & ".join(tex_escape(h) for h in header) + " \\\\", "\\hline",
    ]
    for r in rows:
        lines.append(" & ".join(tex_escape(x) for x in r) + " \\\\")
    lines += ["\\hline", "\\end{tabular}", "\\end{table}", ""]
    (TAB / f"{stem}.tex").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    e1 = read_csv("CONSOLIDATED_RESULTS.csv")
    e2 = read_csv("ERROR_DECOMPOSITION.csv")
    e3 = read_csv("PARTICIPANT_ROBUSTNESS.csv")
    e4 = read_csv("TEMPORAL_BLOCK_RESULTS.csv")
    e5 = read_csv("READOUT_ROBUSTNESS.csv")
    e6 = read_csv("ALLOCATION_EFFICIENCY.csv")
    ma = read_csv("METRIC_AGREEMENT.csv")
    e4_json = json.loads((HERE / "ICME_R2B_R4_E4_RESULTS.json").read_text())
    p6b1_pub = json.loads((WT / "pilot/transfer/p6/p6b1/P6B1_SCIENTIFIC_RESULTS.json").read_text())
    manifest = json.loads((HERE / "ICME_R2B_R4_E4_ALLOCATIONS.json").read_text())

    # ---------- Figure 1: allocation design schematic ----------
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), gridspec_kw={"width_ratios": [1.15, 1.0]})
    ax = axes[0]
    budgets = [360, 720, 1440]
    Ns = [3, 6, 9]
    colors_N = {3: "#4C78A8", 6: "#54A24B", 9: "#F58518"}
    ypos = {}
    y = 0
    for b in budgets[::-1]:
        for n in Ns:
            ypos[(b, n)] = y
            frames = b // n
            ax.barh(y, frames, height=0.72, color=colors_N[n], alpha=0.85, edgecolor="black", linewidth=0.4)
            ax.text(frames + 8, y, f"{n}x{frames} = {b}", va="center", fontsize=6.0)
            y += 1
        y += 0.4
    ax.set_yticks([ypos[(b, n)] for b in budgets[::-1] for n in Ns])
    ax.set_yticklabels([f"B{b}, N{n}" for b in budgets[::-1] for n in Ns], fontsize=5.8)
    ax.set_xlabel("Frames per participant (1 frame = 2.1 s TR)")
    ax.set_title("(a) P6-B1 allocation design: exact B frames", fontsize=8)
    ax.set_xlim(0, 620)
    ax.grid(axis="x", ls=":", lw=0.4, alpha=0.6)
    ax = axes[1]
    support = 501
    ax.plot([0, support], [0, 0], color="black", lw=0.6)
    starts = manifest["block_layout"]["position_starts"]
    pos = list(starts.keys())
    for ci, (label, cond) in enumerate([("A: 3x1x240", "A"), ("B: 3x3x80", "B"), ("C: 9x1x80", "C")]):
        yy = 2.6 - ci * 0.85
        if cond == "A":
            # show a representative frozen A allocation slot layout (start range)
            ax.add_patch(Rectangle((0, yy - 0.14), 240, 0.28, color="#4C78A8", alpha=0.8))
            ax.text(245, yy, "3 participants; 1 contiguous block", va="center", fontsize=5.8)
        elif cond == "B":
            for k, p in enumerate(pos):
                st = starts[p]
                ax.add_patch(Rectangle((st, yy - 0.14), 80, 0.28, color="#54A24B", alpha=0.8))
                ax.text(st + 40, yy + 0.22, p, ha="center", fontsize=5.2)
            ax.text(465, yy, "3 blocks/participant", va="center", fontsize=5.8)
        else:
            for k, p in enumerate(pos):
                st = starts[p]
                for j in range(3):
                    ax.add_patch(Rectangle((st, yy - 0.2 + j * 0.12), 80, 0.10, color="#F58518", alpha=0.8))
            ax.text(465, yy, "9 participants, 1 block each; rotation", va="center", fontsize=5.8)
    ax.set_yticks([2.6, 1.75, 0.9])
    ax.set_yticklabels(["A (N3)", "B (N3)", "C (N9)"])
    ax.set_xlabel("Support-local frame index (0-500; 16-s history before each frame)")
    ax.set_xlim(-10, 620)
    ax.set_ylim(0.45, 3.15)
    ax.set_title("(b) E4 B720 matched temporal-block schematic", fontsize=8)
    ax.grid(axis="x", ls=":", lw=0.4, alpha=0.6)
    fig.tight_layout()
    save(fig, "fig1_allocation_design_schematic")

    # ---------- Figure 2: allocation curves across budgets and reps ----------
    p6_cond = {}
    for key, c in p6b1_pub["condition_summaries"].items():
        group, variant, arm, pca, bstr, nstr = key.split("|")
        if group == "primary" and pca == "None":
            p6_cond[(variant, arm, int(bstr[1:]), int(nstr[1:]))] = (float(c["condition_nmse_mean"]), float(c["condition_nmse_participant_sd_sample"]))
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), sharey=True)
    for ax, b in zip(axes, [360, 720, 1440]):
        for rep in REPS:
            var = {"C1": "C1_ordered", "C2": "C2_ordered", "F1": "F1_ordered", "F2": "F2_ordered",
                   "M1": "M1_ordered", "M2": "M2_native"}[rep]
            xs = [3, 6, 9]
            lo = [p6_cond[(var, "A", b, n)][0] for n in xs]
            sd = [p6_cond[(var, "A", b, n)][1] for n in xs]
            ax.errorbar(xs, lo, yerr=sd, marker="o", ms=3.2, lw=1.2, capsize=2,
                        color=COLORS[rep], label=rep, alpha=0.9)
        ax.set_title(f"B={b} (Arm A; 12 participants)", fontsize=7.5)
        ax.set_xlabel("Participants N (fixed total frames)")
        ax.set_xticks([3, 6, 9])
        ax.grid(ls=":", lw=0.4, alpha=0.6)
    axes[0].set_ylabel("Common-reference NMSE (lower better)")
    axes[2].legend(loc="best", ncol=2, frameon=False)
    fig.tight_layout()
    save(fig, "fig2_allocation_curves")

    # ---------- Figure 3: absolute performance + interaction forest ----------
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    ax = axes[0]
    rep_y = np.arange(len(REPS))[::-1]
    for j, n in enumerate((3, 9)):
        vals = []
        sds = []
        for rep in REPS:
            var = {"C1": "C1_ordered", "C2": "C2_ordered", "F1": "F1_ordered", "F2": "F2_ordered",
                   "M1": "M1_ordered", "M2": "M2_native"}[rep]
            m0, sd0 = p6_cond[(var, "A", 1440, n)]
            vals.append(m0); sds.append(sd0)
        ax.barh(rep_y + (0.18 if n == 3 else -0.18), vals, xerr=sds, height=0.34, label=f"N{n}",
                color="#777777" if n == 3 else "#BBBBBB", edgecolor="black", lw=0.3, capsize=2)
    ax.set_yticks(rep_y)
    ax.set_yticklabels(REPS)
    ax.set_xlabel("Common-reference NMSE (B1440, Arm A)")
    ax.set_title("(a) Absolute NMSE (lower better)")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", ls=":", lw=0.4, alpha=0.5)
    ax = axes[1]
    plot_rows = []
    for rep in ["C2", "F1", "F2", "M1", "M2"]:
        for b in (1440, 720):
            cid = f"primary|{rep}|A|B{b}"
            rec = next((r for r in e3 if r["source_stage"] == "P6-B1" and r["effect_type"] == "I"
                        and r["contrast_id"] == cid and r["pca_rank"] in ("", "None")), None)
            if rec:
                plot_rows.append((rep, b, float(rec["effect_mean"]), float(rec["bootstrap_ci_low"]), float(rec["bootstrap_ci_high"])))
    y = np.arange(len(plot_rows))[::-1]
    for yy, (rep, b, m, lo, hi) in zip(y, plot_rows):
        ax.errorbar(m, yy, xerr=[[m - lo], [hi - m]], fmt="o", ms=3.2, capsize=2,
                    color="#4C78A8" if b == 1440 else "#F58518", lw=1.1)
    ax.axvline(0, color="black", lw=0.7, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r}, B{b}" for r, b, *_ in plot_rows], fontsize=6)
    ax.set_xlabel("I = G_rep - G_C1 (negative = smaller diversity benefit)")
    ax.set_title("(b) Interaction forest (95% participant bootstrap CI)")
    ax.grid(axis="x", ls=":", lw=0.4, alpha=0.5)
    fig.tight_layout()
    save(fig, "fig3_absolute_and_interaction_forest")

    # ---------- Figure 4: pretrained vs random controls ----------
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    ax = axes[0]
    jrows = []
    for arch in ("F1", "F2"):
        for arm in ("A", "C"):
            for b in (1440, 720):
                cid = f"{arch}|B{b}|{arm}|J"
                rec = next((r for r in e3 if r["source_stage"] == "P6-C" and r["effect_type"] == "J" and r["contrast_id"] == cid), None)
                if rec:
                    jrows.append((arch, arm, b, float(rec["effect_mean"]), float(rec["bootstrap_ci_low"]), float(rec["bootstrap_ci_high"])))
    y = np.arange(len(jrows))[::-1]
    for yy, (arch, arm, b, m, lo, hi) in zip(y, jrows):
        ax.errorbar(m, yy, xerr=[[m - lo], [hi - m]], fmt="o", ms=3.2, capsize=2,
                    color="#54A24B" if arch == "F1" else "#E45756", lw=1.1)
    ax.axvline(0, color="black", lw=0.7, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{a}, {arm}{b}" for a, arm, b, *_ in jrows], fontsize=6)
    ax.set_xlabel("J = G_pretrained - mean_seed(G_random)")
    ax.set_title("(a) Pretrained vs random J (95% participant CI)")
    ax.grid(axis="x", ls=":", lw=0.4, alpha=0.5)
    ax = axes[1]
    labels = []
    gp = []; gr = []
    for arch in ("F1", "F2"):
        for b in (1440, 720):
            rg = next((r for r in e3 if r["source_stage"] == "P6-C" and r["effect_type"] == "G" and r["contrast_id"] == f"{arch}|B{b}|A|G_pretrained"), None)
            rr = next((r for r in e3 if r["source_stage"] == "P6-C" and r["effect_type"] == "G_random_mean_seed" and r["contrast_id"] == f"{arch}|B{b}|A|mean_seed_G_random_participant_values"), None)
            if rg and rr:
                labels.append(f"{arch} B{b}"); gp.append(float(rg["effect_mean"])); gr.append(float(rr["effect_mean"]))
    x = np.arange(len(labels))
    ax.bar(x - 0.18, gp, width=0.34, label="pretrained", color="#54A24B", edgecolor="black", lw=0.3)
    ax.bar(x + 0.18, gr, width=0.34, label="mean random (5 seeds)", color="#BBBBBB", edgecolor="black", lw=0.3)
    ax.axhline(0, color="black", lw=0.7, ls="--")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=6)
    ax.set_ylabel("G = NMSE(N3) - NMSE(N9)")
    ax.set_title("(b) G_pretrained vs G_random (Arm A)")
    ax.legend(frameon=False, fontsize=6)
    ax.grid(axis="y", ls=":", lw=0.4, alpha=0.5)
    fig.tight_layout()
    save(fig, "fig4_pretrained_vs_random_controls")

    # ---------- Figure 5: temporal-block comparison ----------
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    ax = axes[0]
    cond_rows = {}
    for r in e4:
        if r["row_type"] == "condition" and r["metric"] == "common_reference_nmse":
            cond_rows[(r["condition_or_gain"], r["representation"], r["arm"])] = (float(r["mean"]), float(r["sd_sample"]))
    xs = np.arange(len(["C1", "C2", "F1", "F2"])) * 1.0
    for j, (cond, arm, col, alpha) in enumerate([("A", "A", "#4C78A8", 0.9), ("B", "A", "#54A24B", 0.9), ("C", "A", "#F58518", 0.9)]):
        vals = [cond_rows[(cond, rep, "A")][0] for rep in ["C1", "C2", "F1", "F2"]]
        sds = [cond_rows[(cond, rep, "A")][1] for rep in ["C1", "C2", "F1", "F2"]]
        ax.bar(xs + (j - 1) * 0.25, vals, width=0.22, yerr=sds, capsize=2, label=f"{cond} (Arm A)",
               color=col, alpha=alpha, edgecolor="black", lw=0.3)
    ax.set_xticks(xs); ax.set_xticklabels(["C1", "C2", "F1", "F2"])
    ax.set_ylabel("Common-reference NMSE")
    ax.set_title("(a) E4 conditions (Arm A; mean +/- participant SD)")
    ax.legend(frameon=False, fontsize=6)
    ax.grid(axis="y", ls=":", lw=0.4, alpha=0.5)
    ax = axes[1]
    grows = []
    for g in ("A-B", "B-C", "A-C"):
        for arm in ("A", "C"):
            for rep in ("C1", "C2", "F1", "F2"):
                r = next((x for x in e4 if x["row_type"] == "gain" and x["condition_or_gain"] == g
                          and x["metric"] == "common_reference_nmse" and x["arm"] == arm
                          and x["representation"] == rep), None)
                if r:
                    grows.append((g, arm, rep, float(r["mean"]), float(r["bootstrap_ci_low"]), float(r["bootstrap_ci_high"])))
    # show Arm A gains per representation and Arm C C1/C2? To keep readable, show gain for each rep at Arm A only + Arm C as small markers
    # Use x = gain groups, colors by arm.
    gain_labels = [g for g in ("A-B", "B-C", "A-C")]
    for i, g in enumerate(gain_labels):
        for j, arm in enumerate(("A", "C")):
            subset = [x for x in grows if x[0] == g and x[1] == arm]
            yvals = [float(x[3]) for x in subset]
            yerr = [[float(x[3]) - float(x[4]) for x in subset], [float(x[5]) - float(x[3]) for x in subset]]
            ax.errorbar([i + (j - 0.5) * 0.22] * len(subset), yvals, yerr=yerr, fmt="o", ms=2.8, capsize=1.5,
                        color="#4C78A8" if arm == "A" else "#F58518", alpha=0.85)
    ax.axhline(0, color="black", lw=0.7, ls="--")
    ax.set_xticks(range(len(gain_labels))); ax.set_xticklabels(["A-B\n(temporal frag.)", "B-C\n(diversity)", "A-C\n(total)"], fontsize=6.5)
    ax.set_ylabel("NMSE gain (positive = lower NMSE)")
    ax.set_title("(b) E4 gains (Arm A blue; Arm C orange; 95% CI)")
    ax.grid(axis="y", ls=":", lw=0.4, alpha=0.5)
    fig.tight_layout()
    save(fig, "fig5_temporal_block_comparison")

    # ---------- Figure 6: error decomposition and metric agreement ----------
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    ax = axes[0]
    d_rows = []
    for rep in ["C2", "F1", "F2", "M1", "M2"]:
        var = {"C2": "C2_ordered", "F1": "F1_ordered", "F2": "F2_ordered", "M1": "M1_ordered", "M2": "M2_native"}[rep]
        rec = next((r for r in e2 if r["record_type"] == "effect" and r["effect_type"] == "I"
                    and r["variant"] == var and r["arm"] == "A" and r["budget"] == "1440"), None)
        if rec:
            d_rows.append((rep, float(rec["bias_sq_nmse_mean"]), float(rec["scale_mismatch_nmse_mean"]),
                           float(rec["correlation_nmse_mean"])))
    x = np.arange(len(d_rows))
    w = 0.25
    ax.bar(x - w, [r[1] for r in d_rows], width=w, label="mean bias$^2$", color="#4C78A8")
    ax.bar(x, [r[2] for r in d_rows], width=w, label="scale mismatch", color="#F58518")
    ax.bar(x + w, [r[3] for r in d_rows], width=w, label="correlation", color="#54A24B")
    ax.axhline(0, color="black", lw=0.7, ls="--")
    ax.set_xticks(x); ax.set_xticklabels([r[0] for r in d_rows])
    ax.set_ylabel("Signed component of I_NMSE")
    ax.set_title("(a) Error decomposition of I (B1440, Arm A)")
    ax.legend(frameon=False, fontsize=6)
    ax.grid(axis="y", ls=":", lw=0.4, alpha=0.5)
    ax = axes[1]
    pair_rows = [r for r in ma if r.get("analysis_task") == "E2" and r.get("row_type") == "interaction_direction"
                 and r.get("metric_b") == "r2_eval_benefit"]
    xv = [float(r["value_a"]) for r in pair_rows]
    yv = [float(r["value_b"]) for r in pair_rows]
    agree = [r["direction_agreement"] == "True" for r in pair_rows]
    ax.scatter([a for a, ok in zip(xv, agree) if ok], [b for b, ok in zip(yv, agree) if ok],
               s=14, color="#54A24B", label="same direction", alpha=0.8)
    ax.scatter([a for a, ok in zip(xv, agree) if not ok], [b for b, ok in zip(yv, agree) if not ok],
               s=18, color="#E45756", marker="x", label="opposite/zero direction")
    ax.axhline(0, color="black", lw=0.6, ls="--"); ax.axvline(0, color="black", lw=0.6, ls="--")
    lim = max(max(abs(min(xv)), abs(max(xv))), max(abs(min(yv)), abs(max(yv)))) * 1.1
    ax.plot([-lim, lim], [-lim, lim], color="grey", lw=0.5, ls=":")
    ax.set_xlabel("I_NMSE"); ax.set_ylabel("I_R2 (benefit orientation)")
    ax.set_title("(b) Metric direction agreement (E2)")
    ax.legend(frameon=False, fontsize=6)
    ax.grid(ls=":", lw=0.4, alpha=0.5)
    fig.tight_layout()
    save(fig, "fig6_error_decomposition_metric_agreement")

    # ---------- LaTeX tables ----------
    # Consolidated sources counts
    src_counts = {}
    for r in e1:
        src_counts.setdefault(r["source_stage"], {}).setdefault(r["record_type"], 0)
        src_counts[r["source_stage"]][r["record_type"]] += 1
    trows = []
    for src in sorted(src_counts):
        d = src_counts[src]
        trows.append([src, d.get("condition", 0), d.get("contrast", 0), d.get("missing_cell", 0)])
    write_tex("table_consolidated_sources", "E1 consolidated evidence counts by source and record type (public-safe aggregates; missing/incompatible cells explicit).", "tab:consolidated_sources",
              ["Source", "Conditions", "Contrasts", "Missing cells"], trows)

    # Primary interactions table (Arm A, primary ordered, 10 contrasts)
    trows = []
    for rep in ["C2", "F1", "F2", "M1", "M2"]:
        for b in (1440, 720):
            rec = next((r for r in e3 if r["source_stage"] == "P6-B1" and r["effect_type"] == "I"
                        and r["contrast_id"] == f"primary|{rep}|A|B{b}"), None)
            if not rec:
                continue
            trows.append([
                rep, b, f"{float(rec['effect_mean']):.4f}", f"{float(rec['bootstrap_ci_low']):.4f}",
                f"{float(rec['bootstrap_ci_high']):.4f}", f"{rec['negative_count']}/12",
                f"{float(rec['loo_mean_min']):.4f} to {float(rec['loo_mean_max']):.4f}",
                rec["signflip_two_sided_p"] if rec["signflip_two_sided_p"] else "-",
                rec["holm_stepdown_value"] if rec["holm_stepdown_value"] else "-",
            ])
    write_tex("table_primary_interactions", "P6-B1 primary ordered 19ch I interactions (Arm A). CI: 95\\% participant-cluster bootstrap (descriptive). Sign-flip/Holm exploratory diagnostics only, not gates.", "tab:primary_interactions",
              ["Rep", "Budget", "I mean", "CI low", "CI high", "Neg/12", "LOO mean range", "2-sided p", "Holm"], trows)

    # Error decomposition table
    trows = []
    for rep in ["C2", "F1", "F2", "M1", "M2"]:
        var = {"C2": "C2_ordered", "F1": "F1_ordered", "F2": "F2_ordered", "M1": "M1_ordered", "M2": "M2_native"}[rep]
        rec = next((r for r in e2 if r["record_type"] == "effect" and r["effect_type"] == "I"
                    and r["variant"] == var and r["arm"] == "A" and r["budget"] == "1440"), None)
        if rec:
            trows.append([rep, f"{float(rec['total_nmse_mean']):.4f}", f"{float(rec['bias_sq_nmse_mean']):.4f}",
                          f"{float(rec['scale_mismatch_nmse_mean']):.4f}", f"{float(rec['correlation_nmse_mean']):.4f}",
                          f"{float(rec['cancellation_index']):.3f}"])
    write_tex("table_error_decomposition", "E2 signed error-decomposition components of primary I interactions (B1440, Arm A). Components are linear in MSE; not causal mediation.", "tab:error_decomposition",
              ["Rep", "I total", "Bias$^2$", "Scale", "Correlation", "Cancellation"], trows)

    # Allocation marginal table (Arm A primary reps, N3->N6/N6->N9 at B1440/B720; budget marginals at N9? show observed)
    trows = []
    for rep in REPS:
        var = {"C1": "C1_ordered", "C2": "C2_ordered", "F1": "F1_ordered", "F2": "F2_ordered",
               "M1": "M1_ordered", "M2": "M2_native"}[rep]
        rec1440_3 = next((r for r in e6 if r["source_stage"] == "P6-B1" and r["group"] == "primary" and r["variant"] == var and r["arm"] == "A" and int(r["budget"]) == 1440 and int(r["n_participants"]) == 3), None)
        rec720_9 = next((r for r in e6 if r["source_stage"] == "P6-B1" and r["group"] == "primary" and r["variant"] == var and r["arm"] == "A" and int(r["budget"]) == 720 and int(r["n_participants"]) == 9), None)
        if rec1440_3 and rec720_9:
            trows.append([rep,
                          f"{float(rec1440_3['marginal_N3_to_N6_nmse']):.4f}", f"{float(rec1440_3['marginal_N6_to_N9_nmse']):.4f}",
                          f"{float(rec1440_3['marginal_B360_to_B720_nmse']):.4f}" if rec1440_3["marginal_B360_to_B720_nmse"] not in ("", "None") else "-",
                          f"{float(rec1440_3['marginal_B720_to_B1440_nmse']):.4f}" if rec1440_3["marginal_B720_to_B1440_nmse"] not in ("", "None") else "-",
                          f"{float(rec1440_3['advantage_vs_C1_nmse']):.4f}" if rec1440_3["advantage_vs_C1_nmse"] not in ("", "None") else "-"])
    write_tex("table_allocation_efficiency", "E6 observed marginal gains (NMSE; positive means lower NMSE) at B1440/N3 for P6-B1 Arm A, plus representation advantage vs C1.", "tab:allocation_efficiency",
              ["Rep", "N3-$>$N6", "N6-$>$N9", "B360-$>$B720", "B720-$>$B1440", "Adv. vs C1"], trows)

    # Temporal block table (Arm A gains and interactions)
    trows = []
    for g in ("A-B", "B-C", "A-C"):
        for rep in ("C1", "C2", "F1", "F2"):
            for arm in ("A", "C"):
                rec = next((r for r in e4 if r["row_type"] == "gain" and r["condition_or_gain"] == g
                            and r["metric"] == "common_reference_nmse" and r["arm"] == arm
                            and r["representation"] == rep), None)
                if rec:
                    trows.append([g, rep, arm, f"{float(rec['mean']):.4f}", f"{float(rec['bootstrap_ci_low']):.4f}",
                                  f"{float(rec['bootstrap_ci_high']):.4f}", rec["negative_count"]])
    write_tex("table_temporal_block", "E4 matched-temporal-block NMSE gains (positive means lower NMSE). CI: 95\\% participant-cluster bootstrap (descriptive).", "tab:temporal_block",
              ["Gain", "Rep", "Arm", "Mean", "CI low", "CI high", "Neg/12"], trows)

    # Readout controls table: effective rank and achieved df for primary ordered reps at B1440/N3/A; PCA interactions; random J
    trows = []
    for rep in REPS:
        var = {"C1": "C1_ordered", "C2": "C2_ordered", "F1": "F1_ordered", "F2": "F2_ordered",
               "M1": "M1_ordered", "M2": "M2_native"}[rep]
        erg = next((r for r in e5 if r["item_type"] == "effective_rank_geometry" and r["variant"] == var and r["budget"] == "1440" and r["n_participants"] == "3"), None)
        adf = next((r for r in e5 if r["item_type"] == "alpha_df_boundary_by_budget_N_arm" and r["variant"] == var and r["arm"] == "A" and r["budget"] == "1440" and r["n_participants"] == "3"), None)
        if erg and adf:
            trows.append([rep, f"{float(erg['effective_rank_PR_mean']):.2f}", f"{float(erg['effective_rank_entropy_mean']):.2f}",
                          f"{float(adf['achieved_df_mean']):.2f}", f"{float(adf['alpha_upper_boundary_1e5_rate']):.3f}"])
    write_tex("table_readout_controls", "E5 representation-specific effective rank, achieved df and extended upper-boundary alpha frequency (P6-B1 Arm A, B1440/N3).", "tab:readout_controls",
              ["Rep", "PR rank", "Entropy rank", "Achieved df", "Upper-boundary rate"], trows)

    print(json.dumps({"figures": sorted(p.name for p in FIG.glob("*")), "tables": sorted(p.name for p in TAB.glob("*.tex"))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
