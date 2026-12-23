"""A2-S7B public-safe aggregate figures (3 vector PDFs)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit

from acmmm.paper_a import a2s7b_common as c


def _load(name: str) -> dict:
    return json.loads((c.PUBLIC_RECEIPT_DIR / name).read_text(encoding="utf-8"))


def C(a, b):
    return np.logaddexp(0.0, b) - expit(a) * b


def L_formulas(beta, theta, gamma):
    Rf = (np.log(2.0) / 3.0 + (2.0 / 3.0) * np.log(2.0 * np.cosh(beta / 2.0))
          - (beta * theta / 9.0) * np.tanh(gamma / 2.0))
    R0 = np.log(2.0)
    RD3 = np.log(2.0) / 3.0 + (2.0 / 3.0) * C(gamma, beta * theta / 3.0)
    return R0 - Rf, RD3 - Rf


def main() -> None:
    mech = _load("A2S7B_POPULATION_RESULTS_RECEIPT.json")
    fs = _load("A2S7B_FINITE_SAMPLE_RESULTS_RECEIPT.json")
    c.FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                         "legend.fontsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42})

    # Figure 1: math mechanism & parameter region
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    ax = axes[0]
    th = np.linspace(-1.49, 1.49, 400)
    L2, L3 = L_formulas(1.0, th, 1.5)
    ax.plot(th, L2, label=r"$L_{D2}$", lw=1.8, color="#1f77b4")
    ax.plot(th, L3, label=r"$L_{D3}$", lw=1.8, color="#d62728")
    ax.axhline(0, color="black", lw=0.8)
    ax.axhline(0.005, color="grey", ls=":", lw=0.7); ax.axhline(-0.005, color="grey", ls=":", lw=0.7)
    ax.axvline(1.35, color="#2ca02c", ls="--", lw=1.0)
    ax.scatter([1.35, 1.35], L_formulas(1.0, 1.35, 1.5), color=["#1f77b4", "#d62728"], zorder=5)
    ax.set_xlabel(r"$\theta$ ($\beta=1,\ \gamma=1.5$)")
    ax.set_ylabel("Risk difference (nats)")
    ax.set_title(r"(a) Exact $L_{D2},L_{D3}$ and proposed point")
    ax.legend(frameon=False)
    # parameter map theta-gamma for beta=1
    ax = axes[1]
    thg = np.linspace(-1.48, 1.48, 220); gam = np.linspace(-3.0, 3.0, 220)
    T, G = np.meshgrid(thg, gam)
    L2m, L3m = L_formulas(1.0, T, G)
    rev = (L2m > 0) & (L3m < 0)
    prac = (L2m >= 0.005) & (L3m <= -0.005)
    img = np.where(prac, 2, np.where(rev, 1, 0)).astype(float)
    ax.pcolormesh(thg, gam, img, shading="auto", rasterized=False,
                  cmap=matplotlib.colors.ListedColormap(["#f0f0f0", "#9dc3e6", "#1f4e79"]),
                  vmin=0, vmax=2)
    ax.axhline(1.5, color="black", ls=":", lw=0.7)
    ax.scatter([1.35], [1.5], color="red", s=35, zorder=5, label="proposed (1.35,1.5)")
    ax.set_xlabel(r"$\theta$ ($\beta=1$)")
    ax.set_ylabel(r"$\gamma$")
    ax.set_title("(b) Strict/practical reversal region (blue/dark)")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(c.FIG_DIR / "A2S7B_fig1_math_mechanism.pdf", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: population grid
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
    ax = axes[0]
    cats = ["independent", "intercept_only_covariance", "slope_only_mixed_third_moment", "combined"]
    labels = ["indep.", "intercept/\ncovariance", "slope /\nmixed", "combined"]
    strict = [mech["summary"]["fixed_by_category"][k]["strict_reversals"] for k in cats]
    prac = [mech["summary"]["fixed_by_category"][k]["practical_reversals"] for k in cats]
    tot = [mech["summary"]["fixed_by_category"][k]["n_rows"] for k in cats]
    x = np.arange(len(cats)); w = 0.35
    ax.bar(x - w / 2, strict, width=w, label="strict reversal", color="#1f77b4")
    ax.bar(x + w / 2, prac, width=w, label="practical reversal", color="#ff7f0e")
    for i in range(len(cats)):
        ax.text(i, max(strict[i], prac[i]) + 1, f"/{tot[i]}", ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Fixed-teacher population rows")
    ax.set_title("(a) Fixed-teacher reversals by mechanism")
    ax.legend(frameon=False, fontsize=7)
    ax = axes[1]
    targ = mech["targeted_distribution_grid_teacher_alpha0_beta1_additive_truth"]
    for aval, col, marker in [(-0.5, "#1f77b4", "o"), (0.0, "#2ca02c", "s"), (0.5, "#d62728", "^")]:
        sub = sorted([r for r in targ if abs(r["a"] - aval) < 1e-12 and r["b"] <= 1.21],
                     key=lambda r: r["b"])
        if not sub:
            continue
        bs = [r["b"] for r in sub]
        ax.plot(bs, [r["L_D2"] for r in sub], marker=marker, color=col, label=f"L_D2 a={aval:g}", lw=1.2, ms=4)
        ax.plot(bs, [r["L_D3"] for r in sub], marker=marker, color=col, ls="--", lw=1.0, ms=3, alpha=0.7)
    prop = next(r for r in targ if r["distribution_id"] == "a0_b1.35_proposed")
    ax.scatter([prop["b"], prop["b"]], [prop["L_D2"], prop["L_D3"]], color=["#2ca02c", "#d62728"], s=35, zorder=5)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("b (mixed-third-moment parameter); dashed = L_D3")
    ax.set_ylabel("Risk difference (nats)")
    ax.set_title("(b) Distribution grid, teacher α=0, β=1, additive truth")
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(c.FIG_DIR / "A2S7B_fig2_population_mechanism.pdf", bbox_inches="tight")
    plt.close(fig)

    # Figure 3: finite-sample learner + fixed track + OOS prediction
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.8))
    ax = axes[0]
    ns = fs["n_grid"]
    conditions_plot = [
        ("mixed_a0_b1.35__add_g1.5", "mixed+add", "#d62728"),
        ("combined_a0.5_b1.2__add_g1.5", "combined+add", "#9467bd"),
        ("cov_a0.5_b0__add_g1.5", "cov+add", "#1f77b4"),
        ("indep_a0_b0__add_g1.5", "indep+add", "#7f7f7f"),
    ]
    stmap = {(r["condition_id"], r["n"]): r["proportion"] for r in fs["strict_reversal_frequency_rows"]}
    prmap = {(r["condition_id"], r["n"]): r["proportion"] for r in fs["practical_reversal_frequency_rows"]}
    for cid, lab, col in conditions_plot:
        ax.plot(ns, [stmap[(cid, n)] for n in ns], marker="o", color=col, label=lab)
        ax.plot(ns, [prmap[(cid, n)] for n in ns], marker="o", ls="--", color=col, alpha=0.6)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns); ax.set_xticklabels([str(n) for n in ns])
    ax.set_ylim(-0.03, 0.5)
    ax.set_ylabel("Reversal frequency (solid strict, dashed practical)")
    ax.set_title("(a) Fitted learner track (500 draws)")
    ax.legend(frameon=False, fontsize=6, ncol=2)
    ax = axes[1]
    fsum = fs["fixed_teacher_summary_rows"]
    for fid, lab, col in (("proposed_mixed_additive", "proposed fixed", "#d62728"),
                          ("independent_additive_control", "independent fixed", "#7f7f7f")):
        sub = sorted([r for r in fsum if r["fixed_condition_id"] == fid], key=lambda r: r["n"])
        ax.plot([r["n"] for r in sub], [r["strict_reversal_frequency"] for r in sub],
                marker="o", color=col, label=lab + " strict")
        ax.plot([r["n"] for r in sub], [r["practical_reversal_frequency"] for r in sub],
                marker="o", ls="--", color=col, alpha=0.7, label=lab + " practical")
    ax.set_xscale("log", base=2); ax.set_xticks(ns); ax.set_xticklabels([str(n) for n in ns])
    ax.set_ylim(-0.03, 1.05)
    ax.set_title("(b) Fixed-teacher auxiliary track")
    ax.legend(frameon=False, fontsize=6)
    ax = axes[2]
    risk_r2 = [r["risk_discrepancy_oos"]["holdout_r2"] for r in fs["moment_predictor_rows"] if r["risk_discrepancy_oos"]["holdout_r2"] is not None]
    logit_r2 = [r["logit_discrepancy_oos"]["holdout_r2"] for r in fs["moment_predictor_rows"] if r["logit_discrepancy_oos"]["holdout_r2"] is not None]
    ax.scatter(risk_r2, logit_r2, s=16, alpha=0.7, color="#1f77b4")
    ax.axvline(0, color="black", lw=0.7, ls=":")
    ax.axhline(0.9, color="grey", lw=0.7, ls=":")
    ax.set_xlabel("Out-of-sample R²: predictive-risk discrepancy")
    ax.set_ylabel("Out-of-sample R²: logit discrepancy")
    ax.set_title("(c) Moment predictors: logit vs risk")
    fig.tight_layout()
    fig.savefig(c.FIG_DIR / "A2S7B_fig3_finite_sample.pdf", bbox_inches="tight")
    plt.close(fig)
    print({"figures_written": 3})


if __name__ == "__main__":
    main()
