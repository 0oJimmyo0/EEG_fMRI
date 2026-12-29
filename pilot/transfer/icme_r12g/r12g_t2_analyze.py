#!/usr/bin/env python3
"""ICME-R12G Task 2 analysis: matched-estimand conditional calibration and known-signal metrics."""
from __future__ import annotations

import csv
import math
import pathlib
import sys

import numpy as np
from scipy import stats

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12g_common as rc  # noqa: E402

Z95 = 1.959963984540054
COMP_NAMES = ("energy", "alignment", "total")
SCENARIOS = list(rc.T2_SCENARIOS)
ARMS = list(rc.T2_ARMS)
FIXED_ARMS = list(rc.T2_FIXED_ARMS)
FIXED_IDX = {a: i for i, a in enumerate(FIXED_ARMS)}
ARMS_IDX = {a: i for i, a in enumerate(ARMS)}
METHODS_A = ("oracle_cov", "iid_proxy", "ar1_cov_train", "emp_taper_cov_train")
STRICT_METHODS = ("oracle_cv", "iid_cv", "ar1_cv", "emp_cv")
MOM_FIELDS = ("energy_mean", "energy_var", "alignment_mean", "alignment_var", "total_mean", "total_var")
FIELD_IDX = {"energy": (0, 1), "alignment": (2, 3), "total": (4, 5)}
CONDITIONS = list(rc.T2_KNOWN_TYPES)
COND_NAMES = ["benefit_pos_snr0p25", "benefit_pos_snr1p0", "benefit_neg_snr0p25",
              "benefit_neg_snr1p0", "no_benefit_zero"]


def _write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)


def _spearman(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(stats.spearmanr(x, y).statistic)


def _boot_ci_design(per_design, B=rc.T2_BOOT_REPS, seed=rc.T2_BOOT_SEED):
    """Bootstrap mean of per-design values (D,) or (D,k) -> SE/CI arrays."""
    A = np.asarray(per_design, float)
    if A.ndim == 1:
        A = A[:, None]
    D = A.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, D, size=(B, D))
    vals = A[idx].mean(axis=1)  # B,k
    se = vals.std(axis=0, ddof=1)
    lo = np.percentile(vals, 2.5, axis=0); hi = np.percentile(vals, 97.5, axis=0)
    return se, lo, hi


def analyze_t2a():
    p = rc.PRIV / "t2_analytic" / "t2_analytic_private.npz"
    if not p.is_file():
        return None
    with np.load(p, allow_pickle=True) as z:
        obs = np.asarray(z["obs_fixed"], dtype=np.float64)
        obs_alt = np.asarray(z["obs_fixed_altV"], dtype=np.float64)
        strict_obs = np.asarray(z["strict_obs"], dtype=np.float64)
        moments = np.asarray(z["moments"], dtype=np.float64)
        strict_mom = np.asarray(z["strict_mom"], dtype=np.float64)
        max_cl = float(z["max_closure"])
    D = obs.shape[0]
    oracle_i = METHODS_A.index("oracle_cov")
    iid_i = METHODS_A.index("iid_proxy")
    rows = []
    oracle_checks = []
    train_checks = {}
    strict_checks = {}
    for si, dgp_name in enumerate(SCENARIOS):
        for ai, arm in enumerate(FIXED_ARMS):
            for ci, comp in enumerate(COMP_NAMES):
                mf, vf = FIELD_IDX[comp]
                tau_m = moments[:, si, ai, oracle_i, mf]
                tau_v = np.maximum(moments[:, si, ai, oracle_i, vf], 0.0)
                obs_c = obs[:, si, ai, ci]
                for mi, meth in enumerate(METHODS_A):
                    mu = moments[:, si, ai, mi, mf]
                    var = np.maximum(moments[:, si, ai, mi, vf], 0.0)
                    signed = float(np.mean(mu - tau_m))
                    rms_tau = float(np.sqrt(np.mean(tau_m ** 2)))
                    abs_bias = abs(signed)
                    norm_abs_bias = abs_bias / max(rms_tau, 1e-30)
                    mae = float(np.mean(np.abs(mu - tau_m)))
                    sp = _spearman(mu, tau_m) if mi == oracle_i else _spearman(mu, tau_m)
                    ratio = var / np.maximum(tau_v, 1e-30)
                    med_ratio = float(np.median(ratio))
                    lo = mu - Z95 * np.sqrt(var); hi = mu + Z95 * np.sqrt(var)
                    cov = (obs_c >= lo) & (obs_c <= hi)
                    coverage = float(np.mean(cov))
                    rej = float(1.0 - coverage)
                    # design-level block bootstrap over repetitions (independent reps)
                    se_cov, lo_cov, hi_cov = _boot_ci_design((cov).astype(float), B=1000)
                    row = {
                        "dgp": dgp_name, "arm": arm, "component": comp, "method": meth,
                        "n_reps": int(D),
                        "mean_tau": float(np.mean(tau_m)), "rms_tau": rms_tau,
                        "mean_pred": float(np.mean(mu)),
                        "signed_bias_vs_oracle_mean": signed,
                        "abs_bias_vs_oracle_mean": abs_bias,
                        "normalized_abs_bias": norm_abs_bias,
                        "mae_vs_oracle_mean": mae,
                        "spearman_mu_tau": sp,
                        "median_var_ratio_vs_oracle": med_ratio,
                        "mean_var_ratio_vs_oracle": float(np.mean(ratio)),
                        "coverage_95": coverage, "rejection_005": rej,
                        "mc_se_coverage_binomial": float(math.sqrt(max(coverage * (1 - coverage), 0) / D)),
                        "cluster_bootstrap_se_coverage": float(se_cov[0]),
                        "cluster_bootstrap_ci_coverage": [float(lo_cov[0]), float(hi_cov[0])],
                        "mean_obs_fixedV": float(np.mean(obs_c)),
                        "mean_obs_randomV_sensitivity": float(np.mean(obs_alt[:, si, ai, ci])),
                        "max_closure": max_cl,
                    }
                    row["passes_oracle_criteria"] = bool(
                        (abs_bias <= 1e-8 or norm_abs_bias <= 0.02)
                        and 0.85 <= med_ratio <= 1.15
                        and 0.90 <= coverage <= 0.98
                        and 0.015 <= rej <= 0.085)
                    rows.append(row)
                    if meth == "oracle_cov" and comp in ("energy", "total"):
                        oracle_checks.append(row["passes_oracle_criteria"])
                    if meth in ("ar1_cov_train", "emp_taper_cov_train") and comp in ("energy", "total"):
                        pass_in = bool((abs_bias <= 1e-8 or norm_abs_bias <= 0.05)
                                       and (sp >= 0.85 if np.isfinite(sp) else False)
                                       and 0.5 <= med_ratio <= 2.0
                                       and 0.85 <= coverage <= 0.98)
                        train_checks.setdefault(meth, {}).setdefault(dgp_name, []).append(pass_in)
            # strict CV energy (once per DGP/arm, not per component)
            obs_cv = strict_obs[:, si, ai]
            for smi, smeth in enumerate(STRICT_METHODS):
                pred_m = strict_mom[:, si, ai, smi, 0]
                pred_v = np.maximum(strict_mom[:, si, ai, smi, 1], 0.0)
                lo = pred_m - Z95 * np.sqrt(pred_v); hi = pred_m + Z95 * np.sqrt(pred_v)
                cov = (obs_cv >= lo) & (obs_cv <= hi)
                base = {
                    "dgp": dgp_name, "arm": arm, "method": smeth, "n_reps": int(D),
                    "mean_obs_cv_energy": float(np.mean(obs_cv)),
                    "mean_pred": float(np.mean(pred_m)),
                    "mae_vs_oracle_cv_mean": float(np.mean(np.abs(pred_m - strict_mom[:, si, ai, 0, 0]))),
                    "signed_bias_vs_oracle_cv_mean": float(np.mean(pred_m - strict_mom[:, si, ai, 0, 0])),
                    "spearman_vs_oracle_cv": _spearman(pred_m, strict_mom[:, si, ai, 0, 0]),
                    "coverage_95": float(np.mean(cov)),
                    "rejection_005": float(1.0 - np.mean(cov)),
                }
                rows.append({"dgp": dgp_name, "arm": arm, "component": "energy_strict_cv",
                             "method": smeth, **{k: v for k, v in base.items() if k not in ("dgp", "arm", "method")}})
                if smeth in ("ar1_cv", "emp_cv"):
                    strict_checks.setdefault(smeth, {}).setdefault(dgp_name, []).append(base)
    # save CSV of fixed arm rows only? include strict rows too but separate file
    fixed_rows = [r for r in rows if r["component"] != "energy_strict_cv"]
    strict_rows = [r for r in rows if r["component"] == "energy_strict_cv"]
    _write_csv(HERE / "R12G_T2A_FIXED_ARM_METRICS.csv", fixed_rows)
    _write_csv(HERE / "R12G_T2A_STRICT_CV_METRICS.csv", strict_rows)
    # evaluate labels
    oracle_valid = bool(all(oracle_checks))
    train_labels = {}
    for meth, dd in train_checks.items():
        in_domains = [d for d in ("iid", "ar1", "ma2", "participant_hetero")]
        in_ok = all(all(dd.get(d, [False])) for d in in_domains)
        shift_ok = all(dd.get("distribution_shift", [False]))
        train_labels[meth] = {
            "in_domain_pass_by_dgp": {d: bool(all(dd.get(d, [False]))) for d in SCENARIOS},
            "in_domain_valid": bool(in_ok), "distribution_shift_valid": bool(shift_ok),
            "label": ("TRAIN_COV_VALID_ALL_SYNTHETIC" if in_ok and shift_ok else
                      "TRAIN_COV_VALID_IN_DOMAIN_SHIFT_NOT_VALID" if in_ok else
                      "TRAIN_COV_NOT_VALID_IN_DOMAIN"),
        }
    strict_labels = {}
    for meth, dd in strict_checks.items():
        # compare MAE vs iid_cv per dgp/arm
        iid_map = {(r["dgp"], r["arm"]): r["mae_vs_oracle_cv_mean"] for r in strict_rows if r["method"] == "iid_cv"}
        by_dgp = {}
        for dgp_name, recs in dd.items():
            ok = True
            for rec in recs:
                mae = rec["mae_vs_oracle_cv_mean"]
                iid_mae = iid_map[(dgp_name, rec["arm"])]
                ok = ok and (mae <= 0.5 * iid_mae) and (0.85 <= rec["coverage_95"] <= 0.98)
            by_dgp[dgp_name] = bool(ok)
        in_domains = [d for d in ("iid", "ar1", "ma2", "participant_hetero")]
        in_ok = all(by_dgp[d] for d in in_domains)
        shift_ok = by_dgp.get("distribution_shift", False)
        strict_labels[meth] = {
            "pass_by_dgp": by_dgp, "in_domain_valid": bool(in_ok),
            "distribution_shift_valid": bool(shift_ok),
            "label": ("STRICT_TRAINONLY_CV_VALID_ALL_SYNTHETIC" if in_ok and shift_ok else
                      "STRICT_TRAINONLY_CV_VALID_IN_DOMAIN_SHIFT_NOT_VALID" if in_ok else
                      "STRICT_TRAINONLY_CV_NOT_VALID_IN_DOMAIN"),
        }
    summary = {
        "schema": "icme-r12g-t2a-summary-v1", "stage": "ICME-R12G",
        "created_utc": rc.now_utc(), "n_reps": int(D), "scenarios": SCENARIOS,
        "arms": FIXED_ARMS, "methods": list(METHODS_A), "strict_methods": list(STRICT_METHODS),
        "max_closure": max_cl,
        "oracle_fixed_arm_valid": oracle_valid,
        "training_covariance_labels": train_labels,
        "strict_cv_labels": strict_labels,
        "unlabeled_eval_geometry_conditional_valid": bool(
            all(v["in_domain_valid"] for v in train_labels.values())),
        "fixed_denominator_only_note": "Fixed-arm analytic/trained intervals are evaluated at fixed V=1; random-V fixed-arm analytical validity is not claimed (see Task 2-B full-pipeline random-V surrogates).",
    }
    rc.write_json(HERE / "R12G_T2A_SUMMARY.json", summary)
    return summary


def _surrogate_cell_metrics(surr, test, B=rc.T2_BOOT_REPS, seed=rc.T2_BOOT_SEED):
    """surr: D,S; test: D,H -> metric dict with design-cluster bootstrap."""
    D, S = surr.shape; H = test.shape[1]
    q025 = np.percentile(surr, 2.5, axis=1); q975 = np.percentile(surr, 97.5, axis=1)
    q05 = np.percentile(surr, 5.0, axis=1); q95 = np.percentile(surr, 95.0, axis=1)
    m = surr.mean(axis=1); v = surr.var(axis=1, ddof=1)
    # per design test arrays
    cov = np.zeros(D); rej05 = np.zeros(D); rej10 = np.zeros(D)
    cov90 = np.zeros(D); res = np.zeros(D); sq = np.zeros(D)
    for d in range(D):
        sv = surr[d]; x = test[d]
        p_le = (1.0 + np.sum(sv[None, :] <= x[:, None], axis=1)) / (S + 1.0)
        p_ge = (1.0 + np.sum(sv[None, :] >= x[:, None], axis=1)) / (S + 1.0)
        pv = np.minimum(1.0, 2.0 * np.minimum(p_le, p_ge))
        cov[d] = np.mean((x >= q025[d]) & (x <= q975[d]))
        cov90[d] = np.mean((x >= q05[d]) & (x <= q95[d]))
        rej05[d] = np.mean(pv <= 0.05)
        rej10[d] = np.mean(pv <= 0.10)
        rdd = x - m[d]
        res[d] = np.mean(rdd); sq[d] = np.mean(rdd ** 2)
    all_test = test.reshape(-1)
    sd_test = float(np.std(all_test, ddof=1))
    cov_mean = float(cov.mean()); rej05_mean = float(rej05.mean()); rej10_mean = float(rej10.mean())
    mean_res = float(res.mean()); scaled_bias = float(abs(mean_res) / max(sd_test, 1e-30))
    var_ratio = float(v.mean() / max(sq.mean(), 1e-30))
    # design-cluster bootstrap for key metrics using counts matrix
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, D, size=(B, D))
    # use loop over B? vectorized with counts matrix
    C = np.zeros((B, D)); C[np.arange(B)[:, None], idx] += 1.0
    C /= D
    b_cov = C @ cov; b_rej05 = C @ rej05; b_rej10 = C @ rej10
    b_res = C @ res; b_v = C @ v; b_sq = C @ sq
    b_ratio = b_v / np.maximum(b_sq, 1e-30)
    b_sbias = np.abs(b_res) / max(sd_test, 1e-30)
    def pack(x): return {"se": float(np.std(x, ddof=1)),
                         "ci95": [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]}
    return {
        "n_designs": int(D), "n_test": int(D * H), "n_surrogate": int(S),
        "coverage_95": cov_mean, "coverage_90": float(cov90.mean()),
        "rejection_005": rej05_mean, "rejection_010": rej10_mean,
        "mean_residual": mean_res, "scaled_mean_bias": scaled_bias,
        "sd_test_pooled": sd_test,
        "mean_surr_var": float(v.mean()), "mean_residual_sq": float(sq.mean()),
        "matched_variance_ratio": var_ratio,
        "surr_mean_between_design_var": float(np.var(m, ddof=1)),
        "boot_coverage": pack(b_cov), "boot_rejection_005": pack(b_rej05),
        "boot_rejection_010": pack(b_rej10), "boot_scaled_mean_bias": pack(b_sbias),
        "boot_matched_variance_ratio": pack(b_ratio),
    }


def analyze_t2b():
    p = rc.PRIV / "t2_surrogate" / "t2_surrogate_private.npz"
    if not p.is_file():
        return None
    with np.load(p, allow_pickle=True) as z:
        arrays = {
            ("parametric", "fixed"): np.asarray(z["surr_param_fixed"], dtype=np.float64),
            ("parametric", "rand"): np.asarray(z["surr_param_rand"], dtype=np.float64),
            ("phase", "fixed"): np.asarray(z["surr_phase_fixed"], dtype=np.float64),
            ("phase", "rand"): np.asarray(z["surr_phase_rand"], dtype=np.float64),
            ("test_fixed", None): np.asarray(z["test_fixed"], dtype=np.float64),
            ("test_rand", None): np.asarray(z["test_rand"], dtype=np.float64),
            ("scenarios", None): np.asarray(z["scenarios"]),
            ("arms", None): np.asarray(z["arms"]),
        }
    rows = []
    checks = {}
    for method in ("parametric", "phase"):
        for vmode in ("fixed", "rand"):
            for si, dgp_name in enumerate(SCENARIOS):
                for ai, arm in enumerate(ARMS):
                    for ci, comp in enumerate(COMP_NAMES):
                        surr = arrays[(method, vmode)][:, si, :, ai, ci]  # D,S
                        test = arrays[("test_" + vmode, None)][:, si, :, ai, ci]  # D,H
                        m = _surrogate_cell_metrics(surr, test)
                        ok = bool(0.90 <= m["coverage_95"] <= 0.985
                                  and 0.015 <= m["rejection_005"] <= 0.085
                                  and 0.05 <= m["rejection_010"] <= 0.16
                                  and m["scaled_mean_bias"] <= 0.10
                                  and 0.80 <= m["matched_variance_ratio"] <= 1.25)
                        row = {"method": method, "vmode": vmode, "dgp": dgp_name, "arm": arm,
                               "component": comp, "pass": ok, **m}
                        rows.append(row)
                        checks.setdefault((method, vmode), []).append(ok)
    # simplify rows for CSV (nested lists convert to strings)
    csv_rows = []
    for r in rows:
        rr = {}
        for k, v in r.items():
            if isinstance(v, (dict, list)):
                rr[k] = str(v)
            else:
                rr[k] = v
        csv_rows.append(rr)
    _write_csv(HERE / "R12G_T2B_SURROGATE_METRICS.csv", csv_rows)
    labels = {}
    for method in ("parametric", "phase"):
        fixed_ok = bool(all(checks.get((method, "fixed"), [])))
        rand_ok = bool(all(checks.get((method, "rand"), [])))
        # Arm A / all arms checks
        def all_arm(vmode, arms_list):
            return all(r["pass"] for r in rows if r["method"] == method and r["vmode"] == vmode and r["arm"] in arms_list)
        adaptive_valid = all_arm("fixed", ["A_tuned_ridge"]) and all_arm("rand", ["A_tuned_ridge"])
        full_qualified = fixed_ok and rand_ok
        labels[method] = {
            "fixed_v_mode_all_pass": fixed_ok, "random_v_mode_all_pass": rand_ok,
            "fixed_arms_only_all_pass": bool(all(r["pass"] for r in rows if r["method"] == method
                                                 and r["arm"] in rc.T2_FIXED_ARMS)),
            "adaptive_arm_all_pass": bool(all(r["pass"] for r in rows if r["method"] == method
                                              and r["arm"] == "A_tuned_ridge")),
            "adaptive_surrogate_valid": bool(adaptive_valid),
            "random_denominator_valid": rand_ok,
            "full_qualification": full_qualified,
            "failure_cells": [f"{r['vmode']}|{r['dgp']}|{r['arm']}|{r['component']}"
                              for r in rows if r["method"] == method and not r["pass"]],
            "label": ("SURROGATE_QUALIFIED" if full_qualified else
                      "SURROGATE_PARTIAL_FIXED_ONLY" if fixed_ok else "SURROGATE_NOT_QUALIFIED"),
        }
    out = {
        "schema": "icme-r12g-t2b-summary-v1", "stage": "ICME-R12G", "created_utc": rc.now_utc(),
        "designs": rc.T2_D_NEST, "h_test": rc.T2_H_TEST, "total_test_draws": rc.T2_D_NEST * rc.T2_H_TEST,
        "s_surrogate": rc.T2_S_SURR, "scenarios": SCENARIOS, "arms": ARMS,
        "methods": ["parametric", "phase"], "labels": labels,
        "criteria": rc.load(HERE / "R12G_FROZEN_CONFIG.json")["frozen_success_criteria"]["task2_surrogate"],
    }
    rc.write_json(HERE / "R12G_T2B_SUMMARY.json", out)
    return out


def analyze_t2c():
    p = rc.PRIV / "t2_known" / "t2_known_private.npz"
    if not p.is_file():
        return None
    with np.load(p, allow_pickle=True) as z:
        surr_p = np.asarray(z["surr_param"], dtype=np.float64)  # D,ncond,S,arms,comps
        surr_h = np.asarray(z["surr_phase"], dtype=np.float64)
        test = np.asarray(z["test_vals"], dtype=np.float64)  # D,ncond,H,arms,comps
        shift = np.asarray(z["oracle_shift"], dtype=np.float64)  # D,ncond,2fixed,3(total,energy,align)
    D, ncond, S, nA, nC = surr_p.shape
    H = test.shape[2]
    fixed_arms = list(rc.T2_FIXED_ARMS)
    rows = []
    for method, surr in (("parametric", surr_p), ("phase", surr_h)):
        for ci, cond in enumerate(COND_NAMES):
            for ai, arm in enumerate(ARMS):
                for comp_i, comp in enumerate(COMP_NAMES):
                    # map fixed arm index
                    fi = fixed_arms.index(arm) if arm in fixed_arms else None
                    # comp order in arrays = [energy, alignment, total]
                    rej = np.zeros(D); dir_ok = np.zeros(D); dir_n = np.zeros(D)
                    for d in range(D):
                        sv = surr[d, ci, :, ai, comp_i]
                        m = float(sv.mean()); v = float(sv.var(ddof=1))
                        q025, q975 = np.percentile(sv, [2.5, 97.5])
                        for h in range(H):
                            x = float(test[d, ci, h, ai, comp_i])
                            p_le = (1 + np.sum(sv <= x)) / (S + 1)
                            p_ge = (1 + np.sum(sv >= x)) / (S + 1)
                            pv = min(1.0, 2.0 * min(p_le, p_ge))
                            rej[d] += float(pv <= 0.05)
                            if comp == "total" and fi is not None and cond != "no_benefit_zero":
                                sh = float(shift[d, ci, fi, 0])
                                if abs(sh) > 1e-18:
                                    dir_n[d] += 1
                                    dir_ok[d] += float(np.sign(x) == np.sign(sh))
                    rej /= H
                    pow_mean = float(rej.mean())
                    se_pow, lo_pow, hi_pow = _boot_ci_design(rej, B=1000)
                    dir_acc = float(dir_ok.sum() / dir_n.sum()) if dir_n.sum() > 0 else float("nan")
                    # design cluster bootstrap for direction over designs with denominator
                    if dir_n.sum() > 0:
                        b_den = int(dir_n.sum()); b_num = float(dir_ok.sum())
                        dir_acc_val = b_num / b_den
                    else:
                        dir_acc_val = float("nan")
                    row = {
                        "method": method, "condition": cond, "arm": arm, "component": comp,
                        "n_designs": int(D), "n_tests": int(D * H),
                        "rejection_power_005": pow_mean,
                        "cluster_bootstrap_se_power": float(se_pow[0]),
                        "cluster_bootstrap_ci_power": [float(lo_pow[0]), float(hi_pow[0])],
                        "direction_accuracy_vs_oracle_shift": dir_acc_val,
                        "n_direction_tests": int(dir_n.sum()),
                        "mean_oracle_shift": float(np.mean(shift[:, ci, fi, 0])) if fi is not None else float("nan"),
                        "mean_abs_oracle_shift": float(np.mean(np.abs(shift[:, ci, fi, 0]))) if fi is not None else float("nan"),
                    }
                    rows.append(row)
    _write_csv(HERE / "R12G_T2C_KNOWN_METRICS.csv", rows)
    # qualification evaluation
    labels = {}
    for method in ("parametric", "phase"):
        rr = [r for r in rows if r["method"] == method]
        def get(cond, arm, comp): return next(r for r in rr if r["condition"] == cond and r["arm"] == arm and r["component"] == comp)
        no_ben_ok = (get("no_benefit_zero", "A_tuned_ridge", "total")["rejection_power_005"] <= 0.10
                     and get("no_benefit_zero", "fixed_df_0.01", "total")["rejection_power_005"] <= 0.10)
        moderate_power_ok = all(
            get(cond, arm, "total")["rejection_power_005"] >= 0.80
            for cond in ("benefit_pos_snr1p0", "benefit_neg_snr1p0")
            for arm in ("A_tuned_ridge", "fixed_df_0.01"))
        dir_vals = []
        for cond in ("benefit_pos_snr1p0", "benefit_neg_snr1p0"):
            for arm in fixed_arms:
                d = get(cond, arm, "total")["direction_accuracy_vs_oracle_shift"]
                if np.isfinite(d):
                    dir_vals.append(d)
        dir_ok = bool(len(dir_vals) > 0 and min(dir_vals) >= 0.80)
        low_power = {f"{cond}|{arm}": get(cond, arm, "total")["rejection_power_005"]
                     for cond in ("benefit_pos_snr0p25", "benefit_neg_snr0p25")
                     for arm in ("A_tuned_ridge", "fixed_df_0.01")}
        qualified = bool(no_ben_ok and moderate_power_ok and dir_ok)
        labels[method] = {
            "no_benefit_control_pass": no_ben_ok, "moderate_snr_power_pass": moderate_power_ok,
            "direction_accuracy_pass": dir_ok,
            "direction_accuracies_moderate": dir_vals,
            "low_snr_descriptive_power": low_power,
            "label": "KNOWN_SIGNAL_DISCRIMINATION_VALID" if qualified else "KNOWN_SIGNAL_DISCRIMINATION_NOT_VALID",
            "qualified": qualified,
        }
    out = {
        "schema": "icme-r12g-t2c-summary-v1", "stage": "ICME-R12G", "created_utc": rc.now_utc(),
        "designs": rc.T2_KNOWN_D, "h_test": rc.T2_KNOWN_H, "s_surrogate": rc.T2_KNOWN_S,
        "conditions": COND_NAMES, "arms": ARMS, "methods": ["parametric", "phase"],
        "labels": labels,
    }
    rc.write_json(HERE / "R12G_T2C_SUMMARY.json", out)
    return out


def main() -> int:
    a = analyze_t2a()
    b = analyze_t2b()
    c = analyze_t2c()
    print("T2A", None if a is None else {k: a[k] for k in ("oracle_fixed_arm_valid", "unlabeled_eval_geometry_conditional_valid")})
    print("T2B", None if b is None else {m: b["labels"][m]["label"] for m in b["labels"]})
    print("T2C", None if c is None else {m: c["labels"][m]["label"] for m in c["labels"]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
