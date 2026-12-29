#!/usr/bin/env python3
"""Publication-quality diagnostic figures for ICME-R12 (public-safe aggregates only)."""
from __future__ import annotations

import csv
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12_common as rc  # noqa: E402

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "figure.dpi": 150, "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False,
})
COL = {"A_tuned_ridge": "#1f4e79", "fixed_df_0.01": "#c00000", "fixed_df_0.05": "#e69138",
       "fixed_norm_100": "#7030a0", "NEC_0.01": "#2e7d32", "NEC_0.05": "#00a878",
       "NEC_0.10": "#4dd0e1", "NEC_0.25": "#9ccc65"}


def _read_csv(name):
    with open(HERE / name, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def fig_mechanism():
    der = rc.load(HERE / "R12B_DERIVATION_VERIFICATION.json")
    cov = rc.load(HERE / "R12C_COVERAGE_FIXTURE.json")
    syn = rc.load(HERE / "R12C_SYNTHETIC_SUMMARY.json")
    mc = der["fixtures"]["matched_df_counterexample"]
    lam = 1.0
    s2A = np.asarray(mc["spectrum_A_s2"]); s2B = np.asarray(mc["spectrum_B_s2"])
    wA = s2A / (s2A + lam) ** 2; wB = s2B / (s2B + lam) ** 2
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3))
    ax = axes[0]
    idxA = np.arange(len(wA)); idxB = np.arange(len(wB)) + len(wA) + 1
    ax.bar(idxA, wA, color="#1f4e79", label="Spectrum A (d_eff=1)")
    ax.bar(idxB, wB, color="#c00000", label="Spectrum B (d_eff=1)")
    ax.set_yscale("log")
    ax.set_xticks(np.r_[idxA, idxB]); ax.set_xticklabels([f"A{i+1}" for i in range(len(wA))] + [f"B{i+1}" for i in range(len(wB))], rotation=45)
    ax.set_ylabel("centered energy weight  $s_i^2/(s_i^2+\\lambda)^2$")
    ax.set_title("Matched $d_{eff}$ does not match energy weights")
    ax.legend(frameon=False)
    ax.text(0.03, 0.95, f"$K_A$={mc['random_X_energy_per_unit_variance_A']:.4f}\n$K_B$={mc['random_X_energy_per_unit_variance_B']:.4f}\n(+{100*mc['relative_energy_gap']:.1f}%)",
            transform=ax.transAxes, va="top", fontsize=8)
    # panel B: diagnostic K_train vs observed energy
    ax = axes[1]
    dv = syn["diagnostic_validation"]
    cells = [c for c in dv["iid_cells"] + dv["correlated_cells"]]
    x = np.array([c["predicted_K_exact_mean"] for c in cells])
    y = np.array([c["observed_mean"] for c in cells])
    iid_mask = np.array([c in dv["iid_cells"] for c in cells])
    ax.scatter(x[iid_mask], y[iid_mask], s=18, c="#1f4e79", alpha=0.8, label="i.i.d. targets")
    ax.scatter(x[~iid_mask], y[~iid_mask], s=18, c="#c00000", alpha=0.8, label="AR(1) targets")
    if x.size:
        lo = min(x.min(), y.min()); hi = max(x.max(), y.max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="identity")
    ax.set_xlabel("analytic $K_{exact}$ (conditional null)")
    ax.set_ylabel("synthetic mean realized energy")
    ax.set_title("Null prediction-energy calibration")
    ax.legend(frameon=False)
    ax.text(0.03, 0.95, f"fixed-arm Spearman $K_{{train}}$ = {dv['spearman_K_train_vs_observed_energy_fixed_arms_all_null']:.3f}\ni.i.d. cells within tolerance = {dv['iid_analytic_cells_within_tolerance']}/{dv['iid_analytic_cells_total']}",
            transform=ax.transAxes, va="top", fontsize=8)
    # panel C: coverage
    ax = axes[2]
    labels = []; vals = []; errs = []
    for key, d in cov["cells"].items():
        for arm, v in d.items():
            labels.append(f"{key.replace('|','/')}/{arm.replace('fixed_df_','df').replace('fixed_norm_','norm').replace('NEC_','NEC')}")
            vals.append(v["coverage_fraction"]); errs.append(v["coverage_mc_se"])
    order = np.argsort(vals)
    ypos = np.arange(len(vals))
    ax.errorbar(np.array(vals)[order], ypos, xerr=np.array(errs)[order], fmt="o", ms=3, color="#1f4e79")
    ax.axvline(0.95, color="k", ls="--", lw=1)
    ax.set_yticks(ypos); ax.set_yticklabels([labels[i] for i in order], fontsize=6)
    ax.set_xlabel("95% participant-t CI coverage of analytic truth")
    ax.set_title("Coverage fixture (600 draws/cell)")
    ax.set_xlim(max(0.0, min(vals) - 0.08), min(1.02, max(vals) + 0.05))
    fig.tight_layout()
    fig.savefig(HERE / "R12_FIG_mechanism_theory.png", bbox_inches="tight")
    plt.close(fig)


def fig_null_mitigation():
    syn = rc.load(HERE / "R12C_SYNTHETIC_SUMMARY.json")
    rows = _read_csv("R12C_NULL_INTERACTIONS.csv")
    arms = syn["arms"]
    H = syn["null_mitigation"]["H_null_abs_mean_pair_interaction"]
    sig = syn["null_mitigation"]["null_per_rep_participant_t_sig_rate"]
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.5))
    ax = axes[0]
    vals = [H[a] for a in arms]; colors = [COL.get(a, "#555555") for a in arms]
    ax.bar(np.arange(len(arms)), vals, color=colors)
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(arms))); ax.set_xticklabels([a.replace("_", "\n") for a in arms], fontsize=6.5)
    ax.set_ylabel("$H_{null}$ = mean $|\\bar I|$ over pairs")
    ax.set_title("Null interaction bias by readout")
    # panel B: heatmap of I means per pair and selected arms
    sel = ["A_tuned_ridge", "fixed_df_0.01", "fixed_df_0.05", "fixed_norm_100", "NEC_0.05"]
    pairs = []
    for r in rows:
        if r["pair"] not in pairs:
            pairs.append(r["pair"])
    mat = np.zeros((len(pairs), len(sel)))
    for i, pr in enumerate(pairs):
        for j, arm in enumerate(sel):
            row = next(r for r in rows if r["pair"] == pr and r["arm"] == arm)
            mat[i, j] = float(row["I_mean"])
    vmax = max(abs(mat.min()), abs(mat.max()), 1e-6)
    ax = axes[1]
    im = ax.imshow(mat * 1e3, aspect="auto", cmap="RdBu_r", vmin=-vmax * 1e3, vmax=vmax * 1e3)
    ax.set_yticks(np.arange(len(pairs))); ax.set_yticklabels([p.replace("_minus_", "\nvs ") for p in pairs], fontsize=6)
    ax.set_xticks(np.arange(len(sel))); ax.set_xticklabels([s.replace("_", "\n") for s in sel], fontsize=6)
    ax.set_title("Null interaction $\\bar I$ ($\\times 10^{-3}$)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    # panel C: significant null rate and reversal
    ax = axes[2]
    width = 0.4
    x = np.arange(len(arms))
    ax.bar(x - width / 2, [sig[a] for a in arms], width, color="#c00000", label="95% t CI excludes 0")
    rev = syn["null_mitigation"]["sign_reversal_rate_vs_A"]
    ax.bar(x + width / 2, [rev[a] for a in arms], width, color="#1f4e79", label="sign reversal vs tuned A")
    ax.set_xticks(x); ax.set_xticklabels([a.replace("_", "\n") for a in arms], fontsize=6.5)
    ax.set_ylabel("fraction of null repetitions")
    ax.set_title("Null false-significance and sign reversal")
    ax.legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(HERE / "R12_FIG_synthetic_null_mitigation.png", bbox_inches="tight")
    plt.close(fig)


def fig_known_signal():
    syn = rc.load(HERE / "R12C_SYNTHETIC_SUMMARY.json")
    kd = syn["known_signal_decision"]
    snrs = np.asarray(syn["known_snr_levels"], dtype=float)
    scens = list(kd.keys())
    sel_arms = ["A_tuned_ridge", "fixed_df_0.01", "fixed_df_0.05", "fixed_norm_100", "NEC_0.05"]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8))
    for si, name in enumerate(scens):
        ax = axes.ravel()[si]
        for arm in sel_arms:
            ys = [kd[name][str(s)][arm]["mean"] for s in syn["known_snr_levels"]]
            es = [kd[name][str(s)][arm]["se"] for s in syn["known_snr_levels"]]
            ax.errorbar(snrs, ys, yerr=1.96 * np.asarray(es), marker="o", ms=3.5, lw=1.4,
                        color=COL.get(arm, None), label=arm)
        ax.set_xscale("log")
        ax.axhline(0, color="k", lw=0.8, ls=":")
        ax.set_xlabel("known-signal SNR (variance ratio)")
        ax.set_ylabel("predictive improvement (ZeroNMSE - NMSE)")
        ax.set_title(name)
        if si == 0:
            ax.legend(frameon=False, fontsize=6.5)
    ax = axes.ravel()[3]
    # pooled retention vs SNR for NEC budgets and comparators
    for arm in ["fixed_df_0.01", "fixed_df_0.05", "fixed_norm_100", "NEC_0.01", "NEC_0.05", "NEC_0.10", "NEC_0.25"]:
        den = np.array([sum(kd[s][str(snr)]["A_tuned_ridge"]["mean"] for s in scens) for snr in syn["known_snr_levels"]])
        num = np.array([sum(kd[s][str(snr)][arm]["mean"] for s in scens) for snr in syn["known_snr_levels"]])
        ratio = np.divide(num, den, out=np.full_like(num, np.nan), where=np.abs(den) > 1e-12)
        ax.plot(snrs, ratio, marker="o", ms=3.5, lw=1.2, color=COL.get(arm, None), label=arm)
    ax.axhline(0.75, color="k", ls="--", lw=1, label="0.75 criterion")
    ax.axhline(1.0, color="k", ls=":", lw=0.8)
    ax.set_xscale("log"); ax.set_xlabel("known-signal SNR")
    ax.set_ylabel("pooled improvement retention vs tuned Ridge")
    ax.set_title("Known-signal retention (pooled scenarios)")
    ax.legend(frameon=False, fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(HERE / "R12_FIG_synthetic_known_signal.png", bbox_inches="tight")
    plt.close(fig)


def fig_retrospective():
    ret = rc.load(HERE / "R12E_RETROSPECTIVE_SUMMARY.json")
    pr = _read_csv("R12E_REAL_PRIMARY_INTERACTIONS.csv")
    z = np.load(rc.PRIV / "retrospective" / "retro_private.npz", allow_pickle=True)
    nobs = np.asarray(z["null_obs_energy"], dtype=float)
    nkex = np.asarray(z["null_k_exact"], dtype=float)
    alloc_N = np.asarray(z["alloc_N"], dtype=np.int64)[0]
    m3 = alloc_N == 3; m9 = alloc_N == 9
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.2))
    ax = axes[0, 0]
    for ai, (name, color) in enumerate((("A_r11", "#1f4e79"), ("C_rho0.01_r11", "#c00000"))):
        o = nobs[:, :, :, ai, :].ravel(); k = nkex[:, :, :, ai, :].ravel()
        lower = o > 0
        ax.scatter(k, o, s=2, alpha=0.12, color=color, label=f"{name} (Spearman={ret['analytic_validation_vs_R11_synthetic_null'][name]['spearman_K_exact_vs_observed']:.3f})")
    lim = [1e-4, max(nobs.max(), nkex.max()) * 2]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("analytic $K_{exact}$ (i.i.d. null proxy)")
    ax.set_ylabel("observed R11 synthetic-null energy")
    ax.set_title("R11 null energy: predicted vs observed")
    ax.legend(frameon=False, fontsize=6.5, markerscale=3)
    ax = axes[0, 1]
    for ai, (name, color) in enumerate((("A_r11", "#1f4e79"), ("C_rho0.01_r11", "#c00000"))):
        og = nobs[:, :, m3, ai, :].mean(axis=2) - nobs[:, :, m9, ai, :].mean(axis=2)
        kg = nkex[:, :, m3, ai, :].mean(axis=2) - nkex[:, :, m9, ai, :].mean(axis=2)
        ax.scatter(kg.ravel(), og.ravel(), s=6, alpha=0.25, color=color,
                   label=f"{name} (Pearson={ret['n3_n9_gap_validation'][name]['pearson_K_exact_gap_vs_observed_gap']:.3f})")
    ax.axhline(0, color="k", lw=0.7); ax.axvline(0, color="k", lw=0.7)
    ax.set_xlabel("predicted $K_{exact}$ N3$-$N9 gap")
    ax.set_ylabel("observed R11 synthetic-null N3$-$N9 energy gap")
    ax.set_title("Allocation energy-gap explanation")
    ax.legend(frameon=False, fontsize=6.5, markerscale=2)
    ax = axes[1, 0]
    arm_order = ["A_tuned_ridge", "fixed_df_0.01", "fixed_df_0.05", "fixed_norm_100",
                 "NEC_0.01", "NEC_0.05", "NEC_0.10", "NEC_0.25"]
    vals = []; lo = []; hi = []
    for arm in arm_order:
        row = next(r for r in pr if r["arm"] == arm)
        vals.append(float(row["mean"])); lo.append(float(row["ci95_t_low"])); hi.append(float(row["ci95_t_high"]))
    vals = np.array(vals); lo = np.array(lo); hi = np.array(hi)
    x = np.arange(len(arm_order))
    ax.bar(x, vals, color=[COL.get(a, "#777") for a in arm_order], alpha=0.85)
    ax.errorbar(x, vals, yerr=[vals - lo, hi - vals], fmt="none", ecolor="k", capsize=3, lw=1.2)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([a.replace("_", "\n") for a in arm_order], fontsize=6)
    ax.set_ylabel("F1$-$C1 Arm interaction $I$ (NMSE)")
    ax.set_title("ds007216 retrospective F1$-$C1 interaction")
    ax = axes[1, 1]
    sel_arms = ["A_tuned_ridge", "fixed_df_0.01", "fixed_df_0.05", "NEC_0.05"]
    x = np.arange(len(sel_arms)); w = 0.35
    energy = []; align = []
    for arm in sel_arms:
        rr = ret["primary_interaction_results"][arm]
        energy.append(rr["I_energy"]["mean"]); align.append(rr["I_alignment"]["mean"])
    ax.bar(x - w / 2, energy, w, label="energy component", color="#c00000")
    ax.bar(x + w / 2, align, w, label="alignment component", color="#1f4e79")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([a.replace("_", "\n") for a in sel_arms], fontsize=7)
    ax.set_ylabel("component of $I$ (NMSE)")
    ax.set_title("Interaction decomposition")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(HERE / "R12_FIG_retrospective.png", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    fig_mechanism()
    fig_null_mitigation()
    fig_known_signal()
    fig_retrospective()
    print("figures written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
