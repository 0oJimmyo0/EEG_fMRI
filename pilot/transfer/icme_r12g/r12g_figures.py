#!/usr/bin/env python3
"""ICME-R12G publication-quality public-safe figures."""
from __future__ import annotations

import csv
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12g_common as rc  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7,
                     "figure.dpi": 150, "savefig.dpi": 300,
                     "axes.spines.top": False, "axes.spines.right": False})


def _csv(name):
    p = HERE / name
    if not p.is_file():
        return []
    return list(csv.DictReader(open(p, newline="", encoding="utf-8")))


def fig_task1():
    a = rc.load(HERE / "R12G_TASK1_AUDIT.json")["components"]
    comps = ["energy_nmse", "alignment_nmse", "nmse"]
    labels = ["energy", "alignment", "total NMSE"]
    e = [a[c]["E_X_Var_I_given_X_mean_surr_var"] for c in comps]
    b = [a[c]["Var_X_E_I_given_X_strata_mean_surr_mean"] for c in comps]
    rvar = [a[c]["residual_test_var_around_surr_mean"] for c in comps]
    tot = [a[c]["Var_I_test_pooled_ddof1"] for c in comps]
    fr = [a[c]["frozen_variance_ratio_mean_surr_var_over_var_test"] for c in comps]
    pool = [a[c]["sensitivity_pooled_mixture_over_test_var"] for c in comps]
    resid = [a[c]["sensitivity_conditional_over_residual_test_var"] for c in comps]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    ax = axes[0]; x = np.arange(len(comps)); w = 0.2
    ax.bar(x - 1.5 * w, e, w, label="E_X Var(I|X)", color="#1f4e79")
    ax.bar(x - 0.5 * w, b, w, label="Var_X E(I|X)", color="#c00000")
    ax.bar(x + 0.5 * w, rvar, w, label="residual test var", color="#7f7f7f")
    ax.bar(x + 1.5 * w, tot, w, label="Var(I_test)", color="#70ad47")
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("variance (log scale)")
    ax.set_title("R12F estimand decomposition (public receipts)")
    ax.legend(frameon=False, ncol=2)
    ax = axes[1]
    ax.bar(x - w, fr, w, label="frozen ratio", color="#1f4e79")
    ax.bar(x, pool, w, label="pooled-mixture ratio", color="#70ad47")
    ax.bar(x + w, resid, w, label="conditional/residual ratio", color="#c00000")
    ax.axhline(0.8, color="k", ls=":", lw=0.8); ax.axhline(1.0, color="k", ls="--", lw=0.7)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0, 1.15)
    ax.set_title("Variance-ratio reconstructions"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(HERE / "R12G_FIG_task1_estimand_decomposition.png", bbox_inches="tight")
    plt.close(fig)


def fig_task2a():
    rows = _csv("R12G_T2A_FIXED_ARM_METRICS.csv")
    if not rows:
        return
    dgps = rc.T2_SCENARIOS
    methods = ["oracle_cov", "ar1_cov_train", "emp_taper_cov_train", "iid_proxy"]
    labels = ["oracle", "AR1 train", "taper train", "iid"]
    cols = ["#1f4e79", "#70ad47", "#7030a0", "#c00000"]
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6))
    x = np.arange(len(dgps)); w = 0.2
    for ax, metric, ylab, title in ((axes[0], "coverage_95", "95% coverage", "Fixed-arm coverage (energy, fixed_df0.01)"),
                                    (axes[1], "median_var_ratio_vs_oracle", "median var ratio", "Matched variance ratio"),
                                    (axes[2], "rejection_005", "rejection at .05", "Tail rejection")):
        for j, m in enumerate(methods):
            vals = []
            for d in dgps:
                rr = [r for r in rows if r["dgp"] == d and r["arm"] == "fixed_df_0.01"
                      and r["component"] == "energy" and r["method"] == m]
                vals.append(float(rr[0][metric]) if rr else np.nan)
            ax.bar(x + (j - 1.5) * w, vals, w, label=labels[j], color=cols[j])
        ax.set_xticks(x); ax.set_xticklabels([d.replace("_", "\n") for d in dgps], fontsize=6.5)
        ax.set_title(title); ax.set_ylabel(ylab)
        if metric in ("coverage_95",):
            ax.axhline(0.95, color="k", ls="--", lw=0.8); ax.set_ylim(0, 1.02)
        if metric == "rejection_005":
            ax.axhline(0.05, color="k", ls=":", lw=0.8)
        if metric == "median_var_ratio_vs_oracle":
            ax.axhline(1.0, color="k", ls="--", lw=0.8)
    axes[0].legend(frameon=False, fontsize=6)
    fig.tight_layout(); fig.savefig(HERE / "R12G_FIG_task2a_fixed_arm_calibration.png", bbox_inches="tight")
    plt.close(fig)


def fig_task2b():
    rows = _csv("R12G_T2B_SURROGATE_METRICS.csv")
    if not rows:
        return
    dgps = rc.T2_SCENARIOS
    arms = ["A_tuned_ridge", "fixed_df_0.01", "fixed_norm_100"]
    arm_lbl = {"A_tuned_ridge": "Arm A", "fixed_df_0.01": "fixed_df .01", "fixed_norm_100": "fixed_norm 100"}
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 6.4))
    for rowi, vmode in enumerate(("fixed", "rand")):
        for ci, (metric, title, ylim, refhline) in enumerate((
                ("coverage_95", "95% conditional coverage", (0.75, 1.0), 0.95),
                ("matched_variance_ratio", "matched conditional var ratio", (0.5, 1.5), 1.0),
                ("rejection_005", "tail rejection at .05", (0.0, 0.16), 0.05))):
            ax = axes[rowi, ci]; x = np.arange(len(dgps)); w = 0.12
            k = 0
            for method, mcol, hatch in (("parametric", "#1f4e79", ""), ("phase", "#c00000", "")):
                for arm in arms:
                    vals = []
                    for d in dgps:
                        rr = [r for r in rows if r["method"] == method and r["vmode"] == vmode
                              and r["dgp"] == d and r["arm"] == arm and r["component"] == "total"]
                        vals.append(float(rr[0][metric]) if rr else np.nan)
                    ax.bar(x + (k - 2.5) * w, vals, w, color=mcol,
                           alpha=0.45 + 0.25 * arms.index(arm), label=f"{method[:4]}-{arm_lbl[arm]}" if rowi == 0 and ci == 0 else None)
                    k += 1
            ax.axhline(refhline, color="k", ls=":", lw=0.8)
            ax.set_xticks(x); ax.set_xticklabels([d.replace("_", "\n") for d in dgps], fontsize=6)
            ax.set_ylim(*ylim)
            ax.set_title(f"{title} ({vmode} V)")
    axes[0, 0].legend(frameon=False, fontsize=5, ncol=2)
    fig.tight_layout(); fig.savefig(HERE / "R12G_FIG_task2b_surrogate_matched.png", bbox_inches="tight")
    plt.close(fig)


def fig_known():
    rows = _csv("R12G_T2C_KNOWN_METRICS.csv")
    if not rows:
        return
    conds = ["benefit_pos_snr0p25", "benefit_pos_snr1p0", "benefit_neg_snr0p25",
             "benefit_neg_snr1p0", "no_benefit_zero"]
    arms = ["A_tuned_ridge", "fixed_df_0.01"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    x = np.arange(len(conds)); w = 0.2
    for j, (method, mcol) in enumerate((("parametric", "#1f4e79"), ("phase", "#c00000"))):
        for k, arm in enumerate(arms):
            vals = []
            for cond in conds:
                rr = [r for r in rows if r["method"] == method and r["condition"] == cond
                      and r["arm"] == arm and r["component"] == "total"]
                vals.append(float(rr[0]["rejection_power_005"]) if rr else np.nan)
            axes[0].bar(x + (j * 2 + k - 1.5) * w, vals, w, color=mcol,
                        alpha=0.5 + 0.35 * k, label=f"{method}-{arm.replace('_', ' ')}")
    axes[0].axhline(0.05, color="k", ls=":", lw=0.8)
    axes[0].set_xticks(x); axes[0].set_xticklabels([c.replace("_", "\n") for c in conds], fontsize=6)
    axes[0].set_ylim(0, 1.05); axes[0].set_ylabel("rejection at .05")
    axes[0].set_title("Known-signal power (total interaction)")
    axes[0].legend(frameon=False, fontsize=5)
    # direction accuracy fixed arms
    fixed = ["fixed_df_0.01", "fixed_norm_100"]
    dir_conds = ["benefit_pos_snr0p25", "benefit_pos_snr1p0", "benefit_neg_snr0p25", "benefit_neg_snr1p0"]
    x2 = np.arange(len(dir_conds)); w2 = 0.18; k = 0
    for method, mcol in (("parametric", "#1f4e79"), ("phase", "#c00000")):
        for arm in fixed:
            vals = []
            for cond in dir_conds:
                rr = [r for r in rows if r["method"] == method and r["condition"] == cond
                      and r["arm"] == arm and r["component"] == "total"]
                v = float(rr[0]["direction_accuracy_vs_oracle_shift"]) if rr else np.nan
                vals.append(v)
            axes[1].bar(x2 + (k - 1.5) * w2, vals, w2, color=mcol, alpha=0.5 + 0.35 * fixed.index(arm),
                        label=f"{method}-{arm.replace('_', ' ')}")
            k += 1
    axes[1].axhline(0.8, color="k", ls="--", lw=0.8)
    axes[1].set_xticks(x2); axes[1].set_xticklabels([c.replace("_", "\n") for c in dir_conds], fontsize=6)
    axes[1].set_ylim(0, 1.05); axes[1].set_title("Direction accuracy vs oracle shift")
    axes[1].legend(frameon=False, fontsize=5)
    fig.tight_layout(); fig.savefig(HERE / "R12G_FIG_known_signal.png", bbox_inches="tight")
    plt.close(fig)


def fig_task3():
    rows = _csv("R12G_T3_METRICS.csv")
    if not rows:
        return
    cfgs = [c["name"] for c in rc.T3_CONFIGS]
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6))
    for ci, (metric, title, ylim, ref) in enumerate((
            ("coverage_95", "95% coverage (primary contrast)", (0.75, 1.0), 0.95),
            ("matched_variance_ratio", "matched var ratio", (0.5, 1.5), 1.0),
            ("rejection_005", "tail rejection .05", (0.0, 0.16), 0.05))):
        ax = axes[ci]; x = np.arange(len(cfgs)); w = 0.14; k = 0
        for method, mcol in (("parametric", "#1f4e79"), ("phase", "#c00000")):
            for vmode, alpha in (("fixed", 0.55), ("rand", 0.9)):
                vals = []
                for cn in cfgs:
                    rr = [r for r in rows if r["config"] == cn and r["method"] == method
                          and r["vmode"] == vmode and r["contrast"] == "primary"
                          and r["component"] == "total"]
                    # mean over arms
                    vals.append(np.mean([float(r[metric]) for r in rr]) if rr else np.nan)
                ax.bar(x + (k - 1.5) * w, vals, w, color=mcol, alpha=alpha,
                       label=f"{method}-{vmode}" if ci == 0 else None)
                k += 1
        ax.axhline(ref, color="k", ls=":", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels([c.replace("_", "\n") for c in cfgs], fontsize=6)
        ax.set_ylim(*ylim); ax.set_title(title)
    axes[0].legend(frameon=False, fontsize=6, ncol=2)
    fig.tight_layout(); fig.savefig(HERE / "R12G_FIG_task3_small_cohort.png", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    fig_task1()
    fig_task2a()
    fig_task2b()
    fig_known()
    fig_task3()
    print("R12G figures written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
