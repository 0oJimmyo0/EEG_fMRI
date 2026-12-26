#!/usr/bin/env python3
"""ICME-R12G Task 1: independent reconstruction of R12F surrogate-calibration
estimand decomposition and variance-ratio sensitivities from public receipts."""
from __future__ import annotations

import csv
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12g_common as rc  # noqa: E402

CSV_PATH = rc.R12F_PUB / "R12F_C_SURROGATE_CALIBRATION.csv"
JSON_PATH = rc.R12F_PUB / "R12F_C_SURROGATE_ANALYSIS.json"
OUT_JSON = HERE / "R12G_TASK1_AUDIT.json"
OUT_CSV = HERE / "R12G_TASK1_ESTIMAND_DECOMPOSITION.csv"

Z = 1.959963984540054


def load_rows():
    rows = list(csv.DictReader(open(CSV_PATH, newline="", encoding="utf-8")))
    for r in rows:
        r["design"] = int(r["design"]); r["h"] = int(r["h"])
        for k in ("obs_I", "surr_mean", "surr_var", "surr_q025", "surr_q975", "p_two_sided_add1"):
            r[k] = float(r[k])
        r["reject_005"] = (r["reject_005"] == "True")
        r["covered_95"] = (r["covered_95"] == "True")
    return rows


def analyze_component(rows, comp, S=199, H=6):
    rr = [r for r in rows if r["component"] == comp]
    # unique conditional strata = (design, pair, arm); test h repeated H times
    groups = {}
    for r in rr:
        groups.setdefault((r["design"], r["pair"], r["arm"]), []).append(r)
    gs = sorted(groups.items())
    sm = np.array([v[0]["surr_mean"] for _, v in gs])
    sv = np.array([v[0]["surr_var"] for _, v in gs])
    obs = np.array([r["obs_I"] for r in rr])
    test_stratum_mean = np.array([np.mean([x["obs_I"] for x in v]) for _, v in gs])
    within_test_var = np.array([np.var([x["obs_I"] for x in v], ddof=1) for _, v in gs])
    # population/residual quantities
    e_cond_var = float(np.mean(sv))
    e_cond_var_pop = float(np.mean((S - 1.0) / S * sv))
    var_cond_mean = float(np.var(sm, ddof=1))
    mean_sm = float(np.mean(sm))
    pooled_surr_var_pop = float(np.mean((S - 1.0) / S * sv + (sm - mean_sm) ** 2))
    pooled_surr_var_ddof1 = float(pooled_surr_var_pop * (len(gs) * S) / (len(gs) * S - 1.0))
    var_obs_ddof1 = float(np.var(obs, ddof=1))
    var_obs_ddof0 = float(np.var(obs, ddof=0))
    resid = obs - np.array([next(x["surr_mean"] for x in v if False) if False else 0.0 for v in []]) if False else None
    # broadcast surr_mean per row
    sm_row = np.array([next(r["surr_mean"] for r in rr if r["design"] == r0["design"] and r["pair"] == r0["pair"]
                             and r["arm"] == r0["arm"] and r["h"] == r0["h"]) for r0 in [rr[0]]]) if False else None
    # efficient map
    smap = {(v[0]["design"], v[0]["pair"], v[0]["arm"]): v[0]["surr_mean"] for _, v in gs}
    sm_by_row = np.array([smap[(r["design"], r["pair"], r["arm"])] for r in rr])
    resid_var = float(np.var(obs - sm_by_row, ddof=1))
    mean_bias = float(np.mean(sm_by_row) - np.mean(obs))
    bias_scaled = float(abs(mean_bias) / np.std(obs, ddof=1))
    coverage = float(np.mean([r["covered_95"] for r in rr]))
    rejection = float(np.mean([r["reject_005"] for r in rr]))
    def der(success, n):
        p = float(np.mean(success))
        return float(math.sqrt(max(p * (1.0 - p), 0.0) / n))
    # design-cluster bootstrap SE over design clusters for coverage/rejection
    by_design = {}
    for r in rr:
        by_design.setdefault(r["design"], []).append(r)
    design_ids = sorted(by_design)
    rng = np.random.default_rng(rc.T1_SEED_BOOT)
    cov_boot = []; rej_boot = []
    vals_cov = np.array([np.mean([x["covered_95"] for x in by_design[d]]) for d in design_ids])
    vals_rej = np.array([np.mean([x["reject_005"] for x in by_design[d]]) for d in design_ids])
    for _ in range(2000):
        idx = rng.integers(0, len(design_ids), size=len(design_ids))
        cov_boot.append(float(np.mean(vals_cov[idx])))
        rej_boot.append(float(np.mean(vals_rej[idx])))
    out = {
        "component": comp,
        "n_test_draws": len(rr),
        "n_conditional_strata_design_pair_arm": len(gs),
        "n_designs": len(design_ids),
        "n_surrogate_draws": int(S),
        "n_test_draws_per_design": int(H),
        "E_X_Var_I_given_X_mean_surr_var": e_cond_var,
        "E_X_Var_I_given_X_pop_adjust": e_cond_var_pop,
        "Var_X_E_I_given_X_strata_mean_surr_mean": var_cond_mean,
        "Var_I_test_pooled_ddof1": var_obs_ddof1,
        "Var_I_test_pooled_ddof0": var_obs_ddof0,
        "Var_test_within_design_mean_sample_var": float(np.mean(within_test_var)),
        "Var_test_stratum_means": float(np.var(test_stratum_mean, ddof=1)),
        "pooled_surrogate_mixture_var_ddof1": pooled_surr_var_ddof1,
        "pooled_surrogate_mixture_var_pop": pooled_surr_var_pop,
        "sum_E_cond_var_plus_Var_cond_mean_ddof1": float(np.mean((S - 1.0) / S * sv) + var_cond_mean),
        "fraction_between_design_cond_mean_var": float(var_cond_mean / (var_cond_mean + np.mean((S - 1.0) / S * sv))),
        "frozen_variance_ratio_mean_surr_var_over_var_test": float(e_cond_var / var_obs_ddof1),
        "sensitivity_conditional_pop_over_unconditional_obs_pop": float(e_cond_var_pop / var_obs_ddof0),
        "sensitivity_pooled_mixture_over_test_var": float(pooled_surr_var_ddof1 / var_obs_ddof1),
        "sensitivity_pooled_mixture_pop_over_test_pop": float(pooled_surr_var_pop / var_obs_ddof0),
        "sensitivity_conditional_over_residual_test_var": float(e_cond_var / resid_var),
        "residual_test_var_around_surr_mean": resid_var,
        "surrogate_mean_bias_raw": mean_bias,
        "surrogate_mean_bias_scaled_by_sd_obs": bias_scaled,
        "coverage_95": coverage,
        "rejection_005": rejection,
        "mc_se_binomial_coverage_naive": der(np.array([r["covered_95"] for r in rr]), len(rr)),
        "mc_se_binomial_rejection_naive": der(np.array([r["reject_005"] for r in rr]), len(rr)),
        "design_cluster_bootstrap_se_coverage": float(np.std(cov_boot, ddof=1)),
        "design_cluster_bootstrap_se_rejection": float(np.std(rej_boot, ddof=1)),
        "design_cluster_bootstrap_ci_coverage": [float(np.percentile(cov_boot, 2.5)), float(np.percentile(cov_boot, 97.5))],
        "design_cluster_bootstrap_ci_rejection": [float(np.percentile(rej_boot, 2.5)), float(np.percentile(rej_boot, 97.5))],
    }
    return out


def main() -> int:
    rows = load_rows()
    results = {comp: analyze_component(rows, comp) for comp in rc.T1_COMPONENTS}
    # verify public summary numbers reproduce
    pub = rc.load(JSON_PATH)
    checks = {}
    for comp, raw in (("nmse", "total"), ("energy_nmse", "energy"), ("alignment_nmse", "alignment")):
        stored = pub["by_component"][raw]
        r = results[comp]
        checks[raw] = {
            "coverage_match": abs(r["coverage_95"] - stored["coverage_95"]) < 1e-12,
            "rejection_match": abs(r["rejection_005"] - stored["rejection_rate_005"]) < 1e-12,
            "bias_scaled_match": abs(r["surrogate_mean_bias_scaled_by_sd_obs"] - stored["bias_scaled"]) < 1e-10,
            "frozen_var_ratio_match": abs(r["frozen_variance_ratio_mean_surr_var_over_var_test"] - stored["var_ratio"]) < 1e-10,
        }
    out = {
        "schema": "icme-r12g-task1-audit-v1", "stage": "ICME-R12G",
        "created_utc": rc.now_utc(),
        "source_receipts": [
            "R12F_C_SURROGATE_CALIBRATION.csv", "R12F_C_SURROGATE_ANALYSIS.json",
            "R12F_A_SHARED_SUMMARY.json", "R12F_C_NULL_ANALYSIS.json",
            "R12F_C_KNOWN_ANALYSIS.json", "R12F_D_RETRO_SUMMARY.json",
        ],
        "preserved_original_R12F_decision": "SURROGATE_NULL_MISCALIBRATED (preserved; not changed by additive R12G estimand audit)",
        "components": results,
        "public_summary_reproduction_checks": checks,
        "all_public_summary_checks_pass": all(all(v.values()) for v in checks.values()),
        "estimand_definitions": {
            "E_X_Var_I_given_X": "Average over feature/manifest/contrast strata X of conditional variance Var(I | X); estimated by mean surrogate conditional variance over designs/pairs/arms.",
            "Var_X_E_I_given_X": "Variance across strata X of conditional mean E(I | X); estimated by variance of design-specific surrogate means across designs/pairs/arms.",
            "Var_I": "Total variance of a test draw I across the pooled designs/pairs/arms and H=6 test draws; equals E_X Var(I|X) + Var_X E(I|X) only for a correctly specified marginal mixture on the same strata and if test draws are sampled accordingly.",
            "frozen_ratio": "mean_stratum(surr_var) / Var_pooled(I_test); mismatches numerator E_X Var(I|X) with denominator Var(I), omitting Var_X E(I|X) and mixing pair/arm/component strata.",
        },
        "key_conclusion_draft": (
            "The frozen R12F variance-ratio criterion is an estimand mismatch: it divides mean conditional surrogate variance "
            "E_X[Var(I|X)] by total pooled test variance Var(I), which includes large between-design/contrast variance "
            "Var_X[E(I|X)]. For energy and total NMSE, between-stratum conditional-mean variance dominates. However, the residual "
            "variance around surrogate means also exceeds mean surrogate variance (energy ratio ~0.67, total ~0.83, alignment ~0.90), "
            "so the original failure reflects BOTH criterion mismatch and residual surrogate variance under-dispersion; it is not "
            "solely a naming artifact. The original SURROGATE_NULL_MISCALIBRATED decision is preserved."),
    }
    rc.write_json(OUT_JSON, out)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        keys = ["component"] + [k for k in next(iter(results.values())) if k != "component"]
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
        for comp, r in results.items():
            w.writerow(r)
    print("R12G Task1 audit complete; public summary checks pass =", out["all_public_summary_checks_pass"])
    for comp, r in results.items():
        print(comp, "frozen_ratio", round(r["frozen_variance_ratio_mean_surr_var_over_var_test"], 6),
              "E[Var|X]", round(r["E_X_Var_I_given_X_mean_surr_var"], 3),
              "Var[E|X]", round(r["Var_X_E_I_given_X_strata_mean_surr_mean"], 3),
              "Var[I]", round(r["Var_I_test_pooled_ddof1"], 3),
              "between_frac", round(r["fraction_between_design_cond_mean_var"], 3),
              "resid_ratio", round(r["sensitivity_conditional_over_residual_test_var"], 3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
