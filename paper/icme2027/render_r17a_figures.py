#!/usr/bin/env python3
"""ICME-R17A Gate 4: Refined IEEE ICME 2027 publication figures.

Addresses every Gate 4 review requirement:
  - Fig 1: zero legend overlap, participant counts & paired observations,
    categorical preferred-allocation matrix replacing shared-scale bar comparison
    between bootstrap probability and 3 seed counts.
  - Fig 2: precise non-absolute wording ("Temporal correspondence under
    restricted shifts"), explicit Adaptive CBraMod N3 label, dependent design-seed
    pairs, 95% CIs crossing zero clearly marked.
  - Fig 3: descriptive labels, percentage relative regret, and explicit marker
    identifying the two offset-dependent reversals.
  - Embedded TrueType CID fonts (type 42), zero Type 3, zero internal stage codes.
"""
from __future__ import annotations

import csv
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 7.2,
    "axes.titlesize": 7.6,
    "axes.labelsize": 7.0,
    "xtick.labelsize": 6.4,
    "ytick.labelsize": 6.4,
    "legend.fontsize": 5.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.65,
})

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[1]
R16A = WT / "pilot/transfer/icme_r16a"
R16CR = WT / "pilot/transfer/icme_r16cr"
R16CS = WT / "pilot/transfer/icme_r16cs"
R16D = WT / "pilot/transfer/icme_r16d"
FIG_DIR = HERE / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

BLUE = "#0072B2"
SKY = "#56B4E9"
ORANGE = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
GRAY = "#666666"
BLACK = "#111111"


def _read_csv(p: pathlib.Path) -> list[dict[str, str]]:
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def make_fig1() -> None:
    rows = [r for r in _read_csv(R16A / "FIG1_F1_ALLOC_CURVES.csv") if r["mode"] == "orig"]
    r16cr = json.loads((R16CR / "R16CR_SUMMARY.json").read_text(encoding="utf-8"))
    r16cs = json.loads((R16CS / "R16CS_SUMMARY.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.38), constrained_layout=True)

    # Panel A: Historical frozen CBraMod curves (n=13 eval, 360 obs/alloc)
    ax = axes[0]
    x = np.array([0, 1, 2])
    xlabs = ["N3\n(3x120)", "N6\n(6x60)", "N9\n(9x40)"]
    for arm, lab, col, mk, ls in [
        ("A", "Adaptive CV", BLUE, "o", "-"),
        ("C_rho0.01", "Matched df", ORANGE, "s", "--"),
        ("CV_1SE", "CV-1SE", GREEN, "^", ":"),
    ]:
        sub = {r["allocation"]: r for r in rows if r["arm"] == arm}
        ys = [float(sub[k]["nmse_mean"]) for k in ("N3", "N6", "N9")]
        ax.plot(x, ys, color=col, marker=mk, linestyle=ls, linewidth=1.25, markersize=4.2, label=lab)
    sub_z = {r["allocation"]: float(r["zero_nmse"]) for r in rows if r["arm"] == "A"}
    sub_tm = {r["allocation"]: float(r["trainmean_nmse"]) for r in rows if r["arm"] == "A"}
    ax.axhline(sub_z["N3"], color=BLACK, linestyle="-.", linewidth=0.85, label="Zero")
    ax.plot(x, [sub_tm[k] for k in ("N3", "N6", "N9")], color=GRAY, marker="x", linestyle="-", linewidth=0.75, markersize=3.8, label="Train mean")
    ax.set_xticks(x, xlabs)
    ax.set_ylim(0.9726, 0.9822)
    ax.set_ylabel("Common-ref. NMSE")
    ax.set_title("A. Frozen CBraMod (n=13, hist.)")
    ax.legend(frameon=False, loc="upper right", ncol=2, handlelength=1.4, columnspacing=0.7)

    # Panel B: F1 Adaptive - Matched-df G contrast with raw seed values
    ax = axes[1]
    designs = ["Hist.\n(1 seed)", "CV-only\n(3 seeds)", "Alloc.\nnested", "Joint\nnested"]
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
    xp = np.arange(len(designs))
    ax.axhline(0.0, color=GRAY, linewidth=0.65, linestyle="--")
    ax.bar(xp, means, width=0.52, color=[BLUE, SKY, ORANGE, PURPLE], edgecolor=BLACK, linewidth=0.5, alpha=0.88)
    for i, pts in enumerate(raw_pts):
        jx = np.linspace(-0.12, 0.12, len(pts)) if len(pts) > 1 else np.array([0.0])
        ax.scatter(xp[i] + jx, pts, color=BLACK, s=13, zorder=5, label="Seed values" if i == 1 else None)
    ax.set_xticks(xp, designs)
    ax.set_ylabel(r"CBraMod $\Delta G_{A-C}$")
    ax.set_title("B. Readout contrast (n=13 paired)")
    ax.legend(frameon=False, loc="upper right")

    # Panel C: Categorical preferred-allocation matrix (NO shared prob/count bar scale!)
    ax = axes[2]
    row_labels = [
        "Hist. (boot 91.3%)",
        "CV-only s42/1024/3407",
        "Alloc s42",
        "Alloc s1024",
        "Alloc s3407",
        "Joint s42",
        "Joint s1024",
        "Joint s3407",
    ]
    col_labels = ["Adapt.", "Match df", "CV-1SE"]
    # N3=0, N6=1, N9=2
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
    cmap = matplotlib.colors.ListedColormap(["#E69F00", "#56B4E9", "#0072B2"])
    ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0, vmax=2, alpha=0.82)
    txt_map = {0: "N3", 1: "N6", 2: "N9"}
    for r_i in range(mat.shape[0]):
        for c_i in range(mat.shape[1]):
            ax.text(c_i, r_i, txt_map[int(mat[r_i, c_i])], ha="center", va="center",
                    fontsize=6.1, fontweight="bold", color=BLACK if mat[r_i, c_i] < 2 else "white")
    ax.set_xticks(np.arange(3), col_labels)
    ax.set_yticks(np.arange(len(row_labels)), row_labels, fontsize=5.8)
    ax.set_title("C. Preferred allocation matrix")
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.5)

    fig.savefig(FIG_DIR / "fig1_stability_vs_design.pdf")
    fig.savefig(FIG_DIR / "fig1_stability_vs_design.png", dpi=300)
    plt.close(fig)


def make_fig2() -> None:
    tn = _read_csv(R16CR / "R16CR_TEMPORAL_NULL_TABLE.csv")
    dd = _read_csv(R16D / "R16D_DELTA_D_DECOMPOSITION.csv")
    ver = json.loads((R16D / "R16D_INDEPENDENT_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.38), constrained_layout=True)

    # Panel A: Original vs restricted-shift temporal Pearson r (Adaptive CBraMod N3)
    ax = axes[0]
    labels_6 = ["A-s42", "A-1024", "A-3407", "J-s42", "J-1024", "J-3407"]
    x6 = np.arange(6)
    r_orig = [float(r["F1_A_r_N3"]) for r in tn if r["shift_mode"] == "orig_k0"]
    r_rest = [float(r["F1_A_r_N3"]) for r in tn if r["shift_mode"] == "restricted_9_111"]
    ax.bar(x6 - 0.18, r_orig, width=0.35, color=BLUE, edgecolor=BLACK, linewidth=0.4, label="Original (k=0)")
    ax.bar(x6 + 0.18, r_rest, width=0.35, color=ORANGE, edgecolor=BLACK, linewidth=0.4, label="Shifted (k=9..111)")
    ax.axhline(0.0, color=GRAY, linewidth=0.6)
    ax.set_xticks(x6, labels_6, rotation=26, ha="right")
    ax.set_ylim(0, 0.0255)
    ax.set_ylabel("Temporal Pearson r")
    ax.set_title("A. Adaptive CBraMod N3 corr.")
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=5.6)

    # Panel B: Paired original vs restricted-shift D (6/6 dependent design-seed runs increase)
    ax = axes[1]
    d_orig = [float(r["D_orig"]) for r in dd]
    d_rest = [float(r["D_restricted"]) for r in dd]
    for i in range(6):
        ax.plot([0, 1], [d_orig[i], d_rest[i]], color=BLUE if i < 3 else ORANGE,
                marker="o" if i < 3 else "s", linewidth=1.2, markersize=4.3,
                label=("Alloc-only (dep.)" if i == 0 else ("Joint (dep.)" if i == 3 else None)))
    ax.axhline(0.0, color=GRAY, linewidth=0.6, linestyle="--")
    ax.set_xticks([0, 1], ["Original\n(k=0)", "Shifted\n(k=9..111)"])
    ax.set_ylabel(r"Interaction $D$")
    ax.set_title("B. Shifted D rises (6/6 runs)")
    ax.legend(frameon=False, loc="upper left")

    # Panel C: Signed F1 and -C1 contributions to delta_D (95% participant CIs crossing zero)
    ax = axes[2]
    jp = ver["pooled_delta_D_3seed_participant_avg"]["joint_historical"]
    vals = [jp["delta_D"]["mean"], jp["delta_F1"]["mean"], -jp["delta_C1"]["mean"]]
    los = [vals[0] - jp["delta_D"]["ci_low"], vals[1] - jp["delta_F1"]["ci_low"], (-jp["delta_C1"]["ci_low"]) - vals[2]]
    his = [jp["delta_D"]["ci_high"] - vals[0], jp["delta_F1"]["ci_high"] - vals[1], vals[2] - (-jp["delta_C1"]["ci_high"])]
    xc = np.array([0, 1, 2])
    ax.bar(xc, vals, width=0.52, color=[BLACK, BLUE, ORANGE], edgecolor=BLACK, linewidth=0.5, alpha=0.86)
    ax.errorbar(xc, vals, yerr=[np.abs(los), np.abs(his)], fmt="none", ecolor=BLACK, elinewidth=0.9, capsize=2.6)
    ax.axhline(0.0, color=GRAY, linewidth=0.6, linestyle="--")
    ax.set_xticks(xc, [r"$\delta D$", r"$\delta F_1$", r"$-\delta C_1$"])
    ax.set_ylabel("Joint 3-seed change")
    ax.set_title(r"C. $\delta D = \delta F_1 - \delta C_1$ (95% CI)")

    fig.savefig(FIG_DIR / "fig2_temporal_and_delta_d.pdf")
    fig.savefig(FIG_DIR / "fig2_temporal_and_delta_d.png", dpi=300)
    plt.close(fig)


def make_fig3() -> None:
    rows = _read_csv(R16A / "FIG3_SYNTHETIC_REVERSALS_REGRET.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.38), constrained_layout=True)

    # Panel A: Absolute G diff before and after removing participant offsets (mark offset-dependent!)
    ax = axes[0]
    y = np.arange(len(rows))
    labs = []
    for r in rows:
        t_clean = r["teacher"].replace("common_balanced", "Balanced").replace("F1_planted", "Planted CBraMod")
        def _clean_arm(name: str) -> str:
            return {"A": "Adaptive", "C_rho0.01": "Match-df", "fixed_norm100": "Fixed-100", "CV_1SE": "CV-1SE"}.get(name, name)
        a_c, b_c = _clean_arm(r["arm_a"]), _clean_arm(r["arm_b"])
        tag = " [offset-dep.]" if r["mechanism_class"] == "feature_offset_dependent" else ""
        labs.append(f"{t_clean} ({r['snr_stratum']}){tag}\n{a_c} vs {b_c}")
    go = [abs(float(r["ga_orig"]) - float(r["gb_orig"])) for r in rows]
    gf = [abs(float(r["ga_offset"]) - float(r["gb_offset"])) for r in rows]
    ax.barh(y + 0.18, go, height=0.34, color=BLUE, edgecolor=BLACK, linewidth=0.4, label="Original")
    ax.barh(y - 0.18, gf, height=0.34, color=ORANGE, edgecolor=BLACK, linewidth=0.4, label="Offset removed")
    ax.set_yticks(y, labs, fontsize=5.7)
    ax.invert_yaxis()
    ax.set_xlabel(r"$|G_a - G_b|$")
    ax.set_title("A. 6 reversal pairs (3 settings)")
    ax.legend(frameon=False, loc="upper right")

    # Panel B: Directional relative regret in PERCENT (%)
    ax = axes[1]
    rab = [100.0 * float(r["rel_min_ab_orig"]) for r in rows]
    rba = [100.0 * float(r["rel_min_ba_orig"]) for r in rows]
    ax.barh(y + 0.18, rab, height=0.34, color=GREEN, edgecolor=BLACK, linewidth=0.4, label=r"Regret $a \to b$ (%)")
    ax.barh(y - 0.18, rba, height=0.34, color=PURPLE, edgecolor=BLACK, linewidth=0.4, label=r"Regret $b \to a$ (%)")
    ax.set_yticks(y, [f"Pair {i+1}" for i in range(len(rows))])
    ax.invert_yaxis()
    ax.set_xlabel("Relative regret vs. optimum (%)")
    ax.set_title("B. Directional allocation regret (%)")
    ax.legend(frameon=False, loc="upper right")

    fig.savefig(FIG_DIR / "fig3_synthetic_reversals.pdf")
    fig.savefig(FIG_DIR / "fig3_synthetic_reversals.png", dpi=300)
    plt.close(fig)


def main() -> int:
    make_fig1()
    make_fig2()
    make_fig3()
    print("[r17a-fig] Rendered fig1, fig2, fig3 PDF/PNG under paper/icme2027/figures/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
