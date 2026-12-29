#!/usr/bin/env python3
"""Publication-quality R12F diagnostic figures (public-safe aggregates)."""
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
import r12f_common as rc  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7,
                     "figure.dpi": 150, "savefig.dpi": 300,
                     "axes.spines.top": False, "axes.spines.right": False})


def _csv(name):
    return list(csv.DictReader(open(HERE / name, newline="", encoding="utf-8")))


def fig_shared():
    s = rc.load(HERE / "R12F_A_SHARED_SUMMARY.json")
    rows = _csv("R12F_A_SHARED_INTERACTIONS.csv")
    arms = s["arms"]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.6))
    ax = axes[0]
    x = np.arange(len(arms)); w = 0.38
    ax.bar(x - w / 2, [s["H_null_original"][a] for a in arms], w, label="original R12", color="#7f7f7f")
    ax.bar(x + w / 2, [s["H_null_shared"][a] for a in arms], w, label="shared manifest", color="#1f4e79")
    ax.set_yscale("log"); ax.set_xticks(x)
    ax.set_xticklabels([a.replace("_", "\n") for a in arms], fontsize=6)
    ax.set_ylabel("$H_{null}$ = mean pair $|\\bar I|$")
    ax.set_title("Shared-manifest null interaction bias")
    ax.legend(frameon=False)
    ax = axes[1]
    arm_order = ["A_tuned_ridge", "fixed_df_0.01", "fixed_df_0.05", "fixed_norm_100",
                 "NEC_0.01", "NEC_0.05", "NEC_0.10", "NEC_0.25"]
    zero_o = []; cen_o = []; zero_s = []; cen_s = []
    for a in arm_order:
        rr = [r for r in rows if r["arm"] == a]
        zero_o.append(np.mean([float(r["zero_rejection_original"]) for r in rr]))
        cen_o.append(np.mean([float(r["center_rejection_original"]) for r in rr]))
        zero_s.append(np.mean([float(r["zero_rejection_shared"]) for r in rr]))
        cen_s.append(np.mean([float(r["center_rejection_shared"]) for r in rr]))
    x = np.arange(len(arm_order)); w = 0.2
    ax.bar(x - 1.5 * w, zero_o, w, color="#a6a6a6", label="zero reject orig")
    ax.bar(x - 0.5 * w, cen_o, w, color="#c00000", label="correct-null reject orig")
    ax.bar(x + 0.5 * w, zero_s, w, color="#9dc3e6", label="zero reject shared")
    ax.bar(x + 1.5 * w, cen_s, w, color="#1f4e79", label="correct-null reject shared")
    ax.axhline(0.05, color="k", ls=":", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([a.replace("_", "\n") for a in arm_order], fontsize=5.5)
    ax.set_ylabel("null rejection rate")
    ax.set_title("Rejection of I=0 vs correct-null rejection")
    ax.legend(frameon=False, fontsize=6, ncol=2)
    fig.tight_layout(); fig.savefig(HERE / "R12F_FIG_shared_manifest.png", bbox_inches="tight"); plt.close(fig)


def fig_cov():
    rows = _csv("R12F_C_DIAGNOSTIC_METHODS.csv")
    nsum = rc.load(HERE / "R12F_C_NULL_ANALYSIS.json")
    methods = ["iid_proxy", "ar1_cov_train", "emp_taper_cov_train", "oracle_cov"]
    labels = ["i.i.d. proxy", "AR(1) train", "tapered empirical", "oracle cov"]
    fixed = set(["fixed_df_0.01", "fixed_df_0.05", "fixed_norm_100"])
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6))
    ax = axes[0]
    cov_e = []; cov_t = []
    for m in methods:
        rr = [r for r in rows if r["method"] == m and r["arm"] in fixed and r["component"] == "energy"]
        rt = [r for r in rows if r["method"] == m and r["arm"] in fixed and r["component"] == "total"]
        cov_e.append(np.mean([float(r["interval_coverage"]) for r in rr]))
        cov_t.append(np.mean([float(r["interval_coverage"]) for r in rt]))
    x = np.arange(len(methods)); w = 0.36
    ax.bar(x - w / 2, cov_e, w, label="energy", color="#1f4e79")
    ax.bar(x + w / 2, cov_t, w, label="total NMSE", color="#c00000")
    ax.axhline(0.95, color="k", ls="--", lw=0.9)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("95% interval coverage"); ax.set_title("Null interval coverage (fixed arms)")
    ax.legend(frameon=False)
    ax = axes[1]
    mae = []; spear = []
    for m in methods:
        rr = [r for r in rows if r["method"] == m and r["arm"] in fixed and r["component"] == "energy"]
        mae.append(np.mean([float(r.get("mae_mu_vs_tau", r.get("mae_mu_vs_obs", 0))) for r in rr]))
        spear.append(np.mean([float(r.get("spearman_mu_vs_tau", r.get("spearman_mu_vs_obs", 0))) for r in rr]))
    ax.bar(x - w / 2, mae, w, label="MAE(mean)", color="#7030a0")
    ax2 = ax.twinx(); ax2.plot(x + w / 2, spear, "o-", color="#2e7d32", label="Spearman")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("MAE of predicted interaction mean"); ax2.set_ylabel("Spearman rank correlation")
    ax2.set_ylim(0, 1.05); ax.set_title("Mean estimation & rank calibration")
    ax = axes[2]
    pt = _csv("R12F_C_PARTICIPANT_T_COVERAGE.csv")
    arms = ["fixed_df_0.01", "fixed_df_0.05", "fixed_norm_100"]
    pe = [np.mean([float(r["participant_t_coverage_tau_cond"]) for r in pt if r["arm"] == a and r["component"] == "energy"]) for a in arms]
    ptt = [np.mean([float(r["participant_t_coverage_tau_cond"]) for r in pt if r["arm"] == a and r["component"] == "total"]) for a in arms]
    x2 = np.arange(len(arms))
    ax.bar(x2 - w / 2, pe, w, label="energy", color="#1f4e79")
    ax.bar(x2 + w / 2, ptt, w, label="total NMSE", color="#c00000")
    ax.axhline(0.95, color="k", ls="--", lw=0.9)
    ax.set_xticks(x2); ax.set_xticklabels([a.replace("_", "\n") for a in arms], fontsize=7)
    ax.set_ylabel("participant-t 95% coverage of $\\tau_{cond}$")
    ax.set_title("Matched-estimand participant-t coverage")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(HERE / "R12F_FIG_covariance_diagnostics.png", bbox_inches="tight"); plt.close(fig)


def fig_surrogate_known():
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6))
    sp = HERE / "R12F_C_SURROGATE_ANALYSIS.json"
    if sp.is_file():
        s = rc.load(sp)
        comps = list(s["by_component"].keys())
        rej = [s["by_component"][c]["rejection_rate_005"] for c in comps]
        cov = [s["by_component"][c]["coverage_95"] for c in comps]
        x = np.arange(len(comps)); w = 0.36
        ax = axes[0]
        ax.bar(x - w / 2, rej, w, label="rejection rate (nominal 0.05)", color="#c00000")
        ax.bar(x + w / 2, cov, w, label="95% coverage", color="#1f4e79")
        ax.axhline(0.05, color="k", ls=":", lw=0.8); ax.axhline(0.95, color="k", ls="--", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels([c.replace("_nmse", "").replace("nmse", "total") for c in comps])
        ax.set_ylim(0, 1.05); ax.set_title("Surrogate null calibration (primary null)")
        ax.legend(frameon=False, fontsize=6)
    else:
        axes[0].text(0.1, 0.5, "pending")
    kp = HERE / "R12F_C_KNOWN_SURROGATE.csv"
    if kp.is_file():
        rows = _csv("R12F_C_KNOWN_SURROGATE.csv")
        ax = axes[1]
        for g, col in (("known_iid", "#1f4e79"), ("known_ar", "#c00000")):
            rr = [r for r in rows if r["group"] == g and r["component"] == "total"]
            snrs = sorted(set(float(r["snr"]) for r in rr))
            vals = [max(float(r["surrogate_test_rejection_rate"]) for r in rr if float(r["snr"]) == s) for s in snrs]
            ax.plot(snrs, vals, "o-", color=col, label=f"{g} total")
        ax.axhline(0.05, color="k", ls=":", lw=0.8)
        ax.set_xscale("log"); ax.set_xlabel("known-signal SNR"); ax.set_ylabel("surrogate-null rejection rate")
        ax.set_title("Known-signal power (method 5)")
        ax.legend(frameon=False, fontsize=6.5)
        ax = axes[2]
        ko = HERE / "R12F_C_KNOWN_ORACLE_TESTS.csv"
        if ko.is_file():
            orows = _csv("R12F_C_KNOWN_ORACLE_TESTS.csv")
            for g, col in (("known_iid", "#1f4e79"), ("known_ar", "#c00000")):
                rr = [r for r in orows if r["group"] == g]
                snrs = sorted(set(float(r["snr"]) for r in rr))
                vals = [np.mean([float(r["oracle_null_interval_rejection_rate_obs"]) for r in rr if float(r["snr"]) == s]) for s in snrs]
                ax.plot(snrs, vals, "o-", color=col, label=f"{g} oracle null test")
            ax.axhline(0.05, color="k", ls=":", lw=0.8)
            ax.set_xscale("log"); ax.set_xlabel("known-signal SNR"); ax.set_ylabel("oracle null-interval rejection rate")
            ax.set_title("Known-signal oracle fixed-arm test")
            ax.legend(frameon=False, fontsize=6.5)
    fig.tight_layout(); fig.savefig(HERE / "R12F_FIG_surrogate_known.png", bbox_inches="tight"); plt.close(fig)


def fig_retro():
    p = HERE / "R12F_D_RETRO_SUMMARY.json"
    if not p.is_file():
        return
    s = rc.load(p)
    rows = s.get("surrogate_rows", [])
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6))
    comps = [("total", "total"), ("energy", "energy"), ("alignment", "alignment")]
    arms = ["A_tuned_ridge", "fixed_df_0.01", "fixed_norm_100"]
    for ai, (key, label) in enumerate(comps):
        ax = axes[ai]
        ypos = np.arange(len(arms) * 2)
        labels = []
        k = 0
        for variant, col, off in (("mean_preserved", "#1f4e79", -0.15), ("centered", "#c00000", 0.15)):
            for arm in arms:
                r = next((x for x in rows if x["contrast"] == "F1_minus_C1" and x["arm"] == arm
                          and x["component"] == key and x["variant"] == variant), None)
                if r is None:
                    k += 1; continue
                mean = float(r["observed_mean"])
                sm = float(r["surr_mean"]); lo = float(r["surr_q025"]); hi = float(r["surr_q975"])
                ax.plot([lo, hi], [k + off, k + off], "-", lw=1.0,
                        color="#1f4e79" if variant == "mean_preserved" else "#c00000")
                ax.plot([mean], [k + off], "o", ms=3.5,
                        color="#1f4e79" if variant == "mean_preserved" else "#c00000")
                if variant == "mean_preserved":
                    labels.append((k, arm.replace("_", "\n")))
                k += 1
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks([p for p, _ in labels]); ax.set_yticklabels([l for _, l in labels], fontsize=6)
        ax.set_xlabel(f"observed vs 95% surrogate interval ({label})")
        ax.set_title(f"ds007216 F1-C1: {label}")
    fig.tight_layout(); fig.savefig(HERE / "R12F_FIG_retrospective.png", bbox_inches="tight"); plt.close(fig)


def main() -> int:
    fig_shared()
    fig_cov()
    fig_surrogate_known()
    fig_retro()
    print("R12F figures written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
