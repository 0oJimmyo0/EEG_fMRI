#!/usr/bin/env python3
"""ICME-R11 public figures from public aggregate summaries only (no private data)."""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
RHO = (0.005, 0.01, 0.02, 0.05, 0.10)
EVAL_OFF = (0, 10, 20, 30, 40, 50, 60)
TRAIN_OFF = (0, 15, 30, 45, 60)


def load(name):
    return json.loads((HERE / name).read_text())


def err(s):
    ci = s["ci95_t"]
    return max(0.0, s["mean"] - ci[0]), max(0.0, ci[1] - s["mean"])


def main():
    sw = load("R11_SWEEP_ANALYSIS_SUMMARY.json")["summary"]
    ctrl = load("R11_CONTROLS_ANALYSIS_SUMMARY.json")
    task1 = load("R11_TASK1_AUDIT.json")

    # Figure 1: fixed-df readout sweep interactions
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    colors = {"common_reference_nmse": "#0072B2", "energy_nmse": "#D55E00", "alignment_nmse": "#009E73"}
    for met, col in colors.items():
        means = []; lows = []; highs = []
        for r in RHO:
            s = sw["by_rho"][f"{r:g}"]["G"]["F1"]["I_vs_C1"][met]
            means.append(s["mean"]); lo, hi = err(s); lows.append(lo); highs.append(hi)
        ax.errorbar(RHO, means, yerr=[lows, highs], marker="o", capsize=3, color=col,
                    label=met.replace("_nmse", "").replace("_", " "))
    obs = task1["R10_ds007216_F1_vs_C1"]["A"]["mean"]
    ax.axhline(obs, color="black", ls="--", lw=1.2, label="R10 Arm A adaptive observed")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks(RHO); ax.set_xticklabels([f"{r:g}" for r in RHO])
    ax.set_xlabel("Fixed effective-df fraction rho")
    ax.set_ylabel("F1 minus C1 allocation interaction (N3 minus N9)")
    ax.set_title("Readout complexity reverses the F1 allocation interaction")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(HERE / "R11_FIG_readout_sweep.png", dpi=160); plt.close(fig)

    # Figure 2: absolute NMSE with null predictors
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    labels = []; vals = []; los = []; his = []
    comps = ctrl["null_predictors_real_targets"]["comparisons"]
    for ro, ro_lab in (("ArmA_R10", "Arm A adaptive"), ("fixed_rho0.01", "fixed rho=.01")):
        for rep in ("C1", "F1"):
            for N in ("N3", "N9"):
                s = comps[ro][f"{rep}_{N}"]["condition"]
                labels.append(f"{ro_lab}\n{rep} {N}")
                vals.append(s["mean"]); lo, hi = err(s); los.append(lo); his.append(hi)
    x = np.arange(len(vals))
    ax.errorbar(x, vals, yerr=[los, his], fmt="o", capsize=3, color="#0072B2")
    ax.axhline(1.0, color="black", ls="--", lw=1.0, label="NMSE=1")
    zn = float(np.mean(ctrl["null_predictors_real_targets"]["zero_participant_NMSE"]))
    mn = float(np.mean(ctrl["null_predictors_real_targets"]["train_mean_participant_NMSE"]))
    ax.axhline(zn, color="#D55E00", ls=":", lw=1.1, label=f"zero/train-mean null (~{zn:.3f})")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("Participant mean common-reference NMSE (95% CI)")
    ax.set_title("Absolute predictive validity remains inconclusive")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout(); fig.savefig(HERE / "R11_FIG_absolute_nmse.png", dpi=160); plt.close(fig)

    # Figure 3: temporal controls and synthetic null
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6))
    ax = axes[0]
    for arm, col, lab in (("A", "#0072B2", "Arm A"), ("C_rho0.01", "#D55E00", "fixed rho=.01")):
        ms = [ctrl["eval_shift"]["summary"][str(k)][arm]["F1"]["I_vs_C1"]["common_reference_nmse"]["mean"] for k in EVAL_OFF]
        ax.plot(EVAL_OFF, ms, marker="o", color=col, label=lab)
    ax.axhline(0, color="gray", lw=0.8); ax.set_xlabel("Eval-only shift K"); ax.set_ylabel("F1 minus C1 interaction")
    ax.set_title("Eval-only cyclic shifts"); ax.legend(fontsize=7, frameon=False); ax.grid(alpha=0.25)
    ax = axes[1]
    ms = [ctrl["train_eval_refit"]["summary"][str(k)]["A"]["F1"]["I_vs_C1"]["common_reference_nmse"]["mean"] for k in TRAIN_OFF]
    ax.plot(TRAIN_OFF, ms, marker="o", color="#009E73")
    ax.axhline(0, color="gray", lw=0.8); ax.set_xlabel("Train+eval shift K"); ax.set_ylabel("F1 minus C1 interaction")
    ax.set_title("Train+eval refit shifts"); ax.grid(alpha=0.25)
    ax = axes[2]
    null_e = ctrl["synthetic_null"]["distributions"]["A"]["I_vs_C1:F1"]["common_reference_nmse"]
    nm = null_e["null_draw_means"]
    ax.scatter(np.zeros(len(nm)) + 0.9, nm, color="#777777", label="synthetic null draws")
    ax.errorbar([0.9], [null_e["null_mean"]], yerr=[[null_e["null_mean"] - null_e["null_q025"]],
                                                    [null_e["null_q975"] - null_e["null_mean"]]],
                fmt="s", color="#555555", capsize=4)
    obs = task1["R10_ds007216_F1_vs_C1"]["A"]["mean"]
    ax.scatter([0], [obs], color="#0072B2", s=50, label="observed Arm A")
    ps = ctrl["participant_specific_offsets"]["primary_null"]["draw_primary_means"]
    ax.scatter(np.zeros(len(ps)) + 0.45, ps, color="#D55E00", marker="^", label="participant-offset draws")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlim(-0.25, 1.25); ax.set_xticks([0, 0.45, 0.9]); ax.set_xticklabels(["obs", "p-offset", "synth null"])
    ax.set_ylabel("Primary F1 minus C1 interaction"); ax.set_title("Temporal/synthetic controls")
    ax.legend(fontsize=6, frameon=False); ax.grid(alpha=0.25, axis="y")
    fig.tight_layout(); fig.savefig(HERE / "R11_FIG_temporal_controls.png", dpi=160); plt.close(fig)

    # Figure 4: decomposition of interaction and readout difference
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    rd = ctrl["readout_difference_A_minus_C"]["F1"]
    groups = ["Arm A\ninteraction", "fixed rho=.01\ninteraction", "Arm A minus C\nreadout diff"]
    total = [rd["I_A"], sw["by_rho"]["0.01"]["G"]["F1"]["I_vs_C1"]["common_reference_nmse"], rd["A_minus_C"]]
    energy = [rd["decomp_energy_nmse"]["I_A"], sw["by_rho"]["0.01"]["G"]["F1"]["I_vs_C1"]["energy_nmse"],
              rd["decomp_energy_nmse"]["A_minus_C"]]
    align = [rd["decomp_alignment_nmse"]["I_A"], sw["by_rho"]["0.01"]["G"]["F1"]["I_vs_C1"]["alignment_nmse"],
             rd["decomp_alignment_nmse"]["A_minus_C"]]
    x = np.arange(3); w = 0.25
    for i, (arr, col, lab) in enumerate(((total, "#0072B2", "total"), (energy, "#D55E00", "energy"),
                                          (align, "#009E73", "alignment"))):
        ms = [s["mean"] for s in arr]
        lo = [err(s)[0] for s in arr]; hi = [err(s)[1] for s in arr]
        ax.bar(x + (i - 1) * w, ms, w, yerr=[lo, hi], capsize=3, color=col, label=lab)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(groups, fontsize=8)
    ax.set_ylabel("F1 minus C1 interaction contribution")
    ax.set_title("Exact normalized error decomposition")
    ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.25, axis="y")
    fig.tight_layout(); fig.savefig(HERE / "R11_FIG_decomposition.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    main()
