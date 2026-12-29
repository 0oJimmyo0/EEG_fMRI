#!/usr/bin/env python3
"""R12F-C aggregation/calibration analysis for null covariance diagnostics and surrogate null."""
from __future__ import annotations

import csv
import math
import pathlib
import sys
from typing import Any

import numpy as np
from scipy import stats

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12f_common as rc  # noqa: E402

Z95 = 1.959963984540054
T975_12 = 2.1788128296634177
METRIC_KEYS = ("nmse", "energy_nmse", "alignment_nmse", "zero_nmse", "pearson_r", "r2_eval")
MI = {k: i for i, k in enumerate(METRIC_KEYS)}
COMPS = ("energy", "alignment", "total")


def _write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _mean_ci(x):
    x = np.asarray(x, dtype=np.float64); n = x.size
    m = float(np.mean(x)); sd = float(np.std(x, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else float("nan")
    return {"n": n, "mean": m, "sd_sample": sd, "se": se,
            "ci95_low": m - 1.959963984540054 * se if n > 1 else float("nan"),
            "ci95_high": m + 1.959963984540054 * se if n > 1 else float("nan")}


def _spearman(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    if x.size < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(stats.spearmanr(x, y).statistic)


def load_null():
    p = rc.PRIV / "diag_null" / "diag_null_private.npz"
    if not p.is_file():
        return None
    with np.load(p, allow_pickle=True) as z:
        d = {k: np.asarray(z[k]) for k in ("obs", "obs_alt", "obs_alphas", "diag", "strict")}
        d["scenarios"] = [str(x) for x in z["scenarios"].tolist()]
        d["pairs"] = [str(x) for x in z["pairs"].tolist()]
        d["arms"] = [str(x) for x in z["arms"].tolist()]
        d["fixed_arms"] = [str(x) for x in z["fixed_arms"].tolist()]
        d["methods"] = [str(x) for x in z["methods"].tolist()]
        d["strict_methods"] = [str(x) for x in z["strict_methods"].tolist()]
        d["max_closure"] = float(z["max_closure"])
    return d


def observed_interactions(obs, scenarios, pairs, arms):
    """Return participant-level dict component->(R,pairs,arms,13) for energy/alignment/total."""
    si = {s: i for i, s in enumerate(scenarios)}
    R = obs.shape[0]; A = len(arms); P = len(pairs)
    out = {c: np.zeros((R, P, A, rc.EVAL_PARTICIPANTS), dtype=np.float64) for c in COMPS}
    # obs shape R,scen,2alloc,arms,13,6
    for pi, pr in enumerate(pairs):
        rn, fn = pr.split("|")
        ir, jf = si[rn], si[fn]
        for ai in range(A):
            for comp, key in (("energy", "energy_nmse"), ("alignment", "alignment_nmse"), ("total", "nmse")):
                k = MI[key]
                Gr = obs[:, ir, 0, ai, :, k] - obs[:, ir, 1, ai, :, k]
                Gf = obs[:, jf, 0, ai, :, k] - obs[:, jf, 1, ai, :, k]
                out[comp][:, pi, ai, :] = Gr - Gf
    return out


def analyze_null():
    d = load_null()
    if d is None:
        return None
    obs = d["obs"]; diag = d["diag"]; strict = d["strict"]
    scenarios = d["scenarios"]; pairs = d["pairs"]; arms = d["arms"]; fixed = d["fixed_arms"]
    methods = d["methods"]; smethods = d["strict_methods"]
    R = obs.shape[0]
    comps = observed_interactions(obs, scenarios, pairs, arms)
    # fields diag: energy_mean,energy_var,alignment_mean,alignment_var,total_mean,total_var
    mu_fields = {"energy": 0, "alignment": 2, "total": 4}
    var_fields = {"energy": 1, "alignment": 3, "total": 5}
    arm_idx = {a: i for i, a in enumerate(arms)}
    fix_idx = {a: i for i, a in enumerate(fixed)}
    oracle_mi = methods.index("oracle_cov")
    iid_mi = methods.index("iid_proxy")
    # Evaluate methods
    method_rows = []
    summary_cells = []
    for pi, pair in enumerate(pairs):
        for arm in arms:
            ai = arm_idx[arm]
            is_fixed = arm in fixed
            oracle_mu = {c: diag[:, pi, ai, oracle_mi, mu_fields[c]] for c in COMPS}
            oracle_var = {c: diag[:, pi, ai, oracle_mi, var_fields[c]] for c in COMPS}
            for mi, meth in enumerate(methods):
                # skip iid/oracle? include all for all arms; for Arm A label plug-in outcome-dependent
                rowbase = {"pair": pair, "arm": arm, "method": meth,
                           "arm_type": "feature_only_fixed" if is_fixed else "outcome_adaptive",
                           "dependency": (
                               "outcome_dependent_plugin_oracle_covariance" if (meth == "oracle_cov" and not is_fixed) else
                               "oracle_covariance_known_eval_features_benchmark" if meth == "oracle_cov" else
                               "unlabeled_eval_features_plug_in_outcome_dependent" if not is_fixed else
                               "unlabeled_eval_features_inductive_covariance")}
                for comp in COMPS:
                    x = comps[comp][:, pi, ai, :].mean(axis=1)  # observed participant-average
                    mu = diag[:, pi, ai, mi, mu_fields[comp]]
                    var = np.maximum(diag[:, pi, ai, mi, var_fields[comp]], 0.0)
                    lo = mu - Z95 * np.sqrt(var); hi = mu + Z95 * np.sqrt(var)
                    cover = (x >= lo) & (x <= hi)
                    row = dict(rowbase); row["component"] = comp
                    row["obs_mean"] = float(np.mean(x)); row["obs_var"] = float(np.var(x, ddof=1))
                    row["pred_mean_mean"] = float(np.mean(mu)); row["pred_var_mean"] = float(np.mean(var))
                    row["interval_coverage"] = float(np.mean(cover))
                    row["predicted_rejection_rate"] = float(1.0 - np.mean(cover))
                    if is_fixed and meth == "oracle_cov":
                        tau = oracle_mu[comp]; vtrue = np.maximum(oracle_var[comp], 0.0)
                        row["truth_mean"] = float(np.mean(tau))
                        row["truth_var_mean"] = float(np.mean(vtrue))
                        row["spearman_mu_vs_tau"] = 1.0
                        row["mae_mu_vs_tau"] = 0.0
                        row["signed_bias_mu_vs_tau"] = 0.0
                        row["normalized_bias"] = 0.0
                        row["rms_tau"] = float(np.sqrt(np.mean(tau ** 2)))
                        row["variance_ratio_median"] = 1.0
                        row["ensemble_variance_ratio"] = float(np.mean(var) / max(np.var(x, ddof=1), 1e-30))
                    elif is_fixed:
                        tau = oracle_mu[comp]; vtrue = np.maximum(oracle_var[comp], 0.0)
                        err = mu - tau
                        row["truth_mean"] = float(np.mean(tau))
                        row["truth_var_mean"] = float(np.mean(vtrue))
                        row["spearman_mu_vs_tau"] = _spearman(mu, tau)
                        row["mae_mu_vs_tau"] = float(np.mean(np.abs(err)))
                        row["signed_bias_mu_vs_tau"] = float(np.mean(err))
                        rms_tau = float(np.sqrt(np.mean(tau ** 2)))
                        row["rms_tau"] = rms_tau
                        row["normalized_bias"] = float(abs(np.mean(err)) / max(rms_tau, 1e-30))
                        ratio = var / np.maximum(vtrue, 1e-30)
                        row["variance_ratio_median"] = float(np.median(ratio))
                        row["ensemble_variance_ratio"] = float(np.mean(var) / max(np.var(x, ddof=1), 1e-30))
                    else:
                        row["truth_mean"] = float(np.mean(x))
                        row["truth_var_mean"] = float(np.var(x, ddof=1))
                        row["spearman_mu_vs_obs"] = _spearman(mu, x)
                        row["mae_mu_vs_obs"] = float(np.mean(np.abs(x - mu)))
                        row["signed_bias_mu_vs_obs"] = float(np.mean(mu - x))
                        row["normalized_bias"] = float(abs(np.mean(mu - x)) / max(float(np.std(x, ddof=1)), 1e-30))
                        row["rms_tau"] = float(np.sqrt(np.mean(x ** 2)))
                        row["variance_ratio_median"] = float(np.mean(var) / max(np.var(x, ddof=1), 1e-30))
                        row["ensemble_variance_ratio"] = float(np.mean(var) / max(np.var(x, ddof=1), 1e-30))
                    method_rows.append(row)
                    summary_cells.append(row)
    _write_csv(HERE / "R12F_C_DIAGNOSTIC_METHODS.csv", method_rows)

    # Aggregate metrics for decisions
    def agg_method(arm_names, meth):
        rows = [r for r in method_rows if r["arm"] in arm_names and r["method"] == meth]
        out = {}
        for comp in ("energy", "total"):
            rr = [r for r in rows if r["component"] == comp]
            out[comp] = {
                "mean_predicted_coverage": float(np.mean([r["interval_coverage"] for r in rr])),
                "median_variance_ratio": float(np.median([r["variance_ratio_median"] for r in rr])),
                "mean_abs_normalized_bias": float(np.mean([r["normalized_bias"] for r in rr])),
                "mean_spearman_mu_tau": float(np.nanmean([r.get("spearman_mu_vs_tau", np.nan) for r in rr])),
                "mean_mae_mu_tau": float(np.nanmean([r.get("mae_mu_vs_tau", np.nan) for r in rr])),
                "mean_ensemble_variance_ratio": float(np.mean([r["ensemble_variance_ratio"] for r in rr])),
                "mean_interval_coverage": float(np.mean([r["interval_coverage"] for r in rr])),
            }
        return out

    oracle_metrics = agg_method(fixed, "oracle_cov")
    iid_metrics = agg_method(fixed, "iid_proxy")
    ar_metrics = agg_method(fixed, "ar1_cov_train")
    emp_metrics = agg_method(fixed, "emp_taper_cov_train")
    oracle_cov_valid = True
    for comp in ("energy", "total"):
        m = oracle_metrics[comp]
        if not (m["mean_abs_normalized_bias"] <= 0.02 or m["mean_mae_mu_tau"] <= 1e-8):
            oracle_cov_valid = False
        if not (0.85 <= m["median_variance_ratio"] <= 1.15):
            oracle_cov_valid = False
        if not (0.90 <= m["mean_interval_coverage"] <= 0.98):
            oracle_cov_valid = False
    # train-only cov valid criteria for both AR and emp
    train_only_results = {}
    for name, mm in (("ar1_cov_train", ar_metrics), ("emp_taper_cov_train", emp_metrics)):
        ok = True
        detail = {}
        for comp in ("energy", "total"):
            m = mm[comp]; im = iid_metrics[comp]
            c1 = m["mean_mae_mu_tau"] <= 0.5 * im["mean_mae_mu_tau"] if np.isfinite(im["mean_mae_mu_tau"]) else False
            c2 = m["mean_spearman_mu_tau"] >= 0.85
            c3 = 0.5 <= m["median_variance_ratio"] <= 2.0
            c4 = 0.85 <= m["mean_interval_coverage"] <= 0.98
            detail[comp] = {"mae_reduction_vs_iid": c1, "spearman_ge_0.85": c2,
                            "var_ratio_in_range": c3, "coverage_in_range": c4,
                            "mae": m["mean_mae_mu_tau"], "iid_mae": im["mean_mae_mu_tau"],
                            "spearman": m["mean_spearman_mu_tau"],
                            "var_ratio_median": m["median_variance_ratio"],
                            "coverage": m["mean_interval_coverage"]}
            ok = ok and c1 and c2 and c3 and c4
        train_only_results[name] = {"pass": bool(ok), "detail": detail}

    # Strict train-only CV analysis: strict shape R,pairs,fixed3,methods4,fields(obs,pred_mean,pred_var)
    strict_rows = []
    for pi, pair in enumerate(pairs):
        for fi, arm in enumerate(fixed):
            obs_cv = strict[:, pi, fi, smethods.index("oracle_cv"), 0]
            oracle_mu = strict[:, pi, fi, smethods.index("oracle_cv"), 1]
            oracle_var = strict[:, pi, fi, smethods.index("oracle_cv"), 2]
            for mi, meth in enumerate(smethods):
                mu = strict[:, pi, fi, mi, 1]; var = np.maximum(strict[:, pi, fi, mi, 2], 0.0)
                lo = mu - Z95 * np.sqrt(var); hi = mu + Z95 * np.sqrt(var)
                cov = np.mean((obs_cv >= lo) & (obs_cv <= hi))
                strict_rows.append({
                    "pair": pair, "arm": arm, "method": meth,
                    "obs_cv_energy_mean": float(np.mean(obs_cv)),
                    "pred_mean": float(np.mean(mu)), "pred_var_mean": float(np.mean(var)),
                    "mae_mu_vs_oracle": float(np.mean(np.abs(mu - oracle_mu))),
                    "signed_bias_vs_oracle": float(np.mean(mu - oracle_mu)),
                    "interval_coverage_obs_cv": float(cov),
                    "predicted_rejection_rate": float(1.0 - cov),
                    "spearman_mu_vs_oracle": _spearman(mu, oracle_mu),
                    "variance_ratio_vs_oracle": float(np.mean(var) / max(float(np.mean(oracle_var)), 1e-30)),
                    "ensemble_bias_vs_obs": float(np.mean(mu - obs_cv)),
                })
    _write_csv(HERE / "R12F_C_STRICT_TRAINONLY_CV.csv", strict_rows)
    strict_metrics = {}
    for meth in ("iid_cv", "ar1_cv", "emp_cv"):
        rr = [r for r in strict_rows if r["method"] == meth]
        strict_metrics[meth] = {
            "mean_mae_mu_vs_oracle": float(np.mean([r["mae_mu_vs_oracle"] for r in rr])),
            "mean_interval_coverage": float(np.mean([r["interval_coverage_obs_cv"] for r in rr])),
            "mean_spearman": float(np.nanmean([r["spearman_mu_vs_oracle"] for r in rr])),
        }
    strict_valid = {}
    for meth in ("ar1_cv", "emp_cv"):
        im = strict_metrics["iid_cv"]
        m = strict_metrics[meth]
        strict_valid[meth] = bool(m["mean_mae_mu_vs_oracle"] <= 0.5 * im["mean_mae_mu_vs_oracle"]
                                  and 0.85 <= m["mean_interval_coverage"] <= 0.98)

    # Participant-t coverage of tau_cond (fixed arms, energy and total)
    pt_rows = []
    for pi, pair in enumerate(pairs):
        for arm in fixed:
            ai = arm_idx[arm]
            for comp in ("energy", "total"):
                xpart = comps[comp][:, pi, ai, :]  # R,13
                mu_i = xpart.mean(axis=1); sd_i = xpart.std(axis=1, ddof=1); se_i = sd_i / math.sqrt(xpart.shape[1])
                lo = mu_i - T975_12 * se_i; hi = mu_i + T975_12 * se_i
                tau = diag[:, pi, ai, oracle_mi, mu_fields[comp]]
                cov = np.mean((tau >= lo) & (tau <= hi))
                zero_rej = np.mean((mu_i - T975_12 * se_i > 0) | (mu_i + T975_12 * se_i < 0))
                centered_rej = 1.0 - cov
                pt_rows.append({"pair": pair, "arm": arm, "component": comp,
                                "participant_t_coverage_tau_cond": float(cov),
                                "centered_rejection_rate": float(centered_rej),
                                "zero_rejection_rate": float(zero_rej),
                                "mean_tau_cond": float(np.mean(tau)),
                                "mean_obs_I": float(np.mean(mu_i))})
    _write_csv(HERE / "R12F_C_PARTICIPANT_T_COVERAGE.csv", pt_rows)
    pt_cov_energy = float(np.mean([r["participant_t_coverage_tau_cond"] for r in pt_rows if r["component"] == "energy"]))
    pt_cov_total = float(np.mean([r["participant_t_coverage_tau_cond"] for r in pt_rows if r["component"] == "total"]))
    pt_centered_energy = float(np.mean([r["centered_rejection_rate"] for r in pt_rows if r["component"] == "energy"]))
    pt_centered_total = float(np.mean([r["centered_rejection_rate"] for r in pt_rows if r["component"] == "total"]))
    participant_t_miscal = bool(pt_cov_energy < 0.85 or pt_cov_total < 0.85
                                or pt_centered_energy > 0.10 or pt_centered_total > 0.10)

    # Sign / reversal prediction accuracy for fixed arms from oracle/train-only means
    sign_rows = []
    for pi, pair in enumerate(pairs):
        for arm in fixed:
            ai = arm_idx[arm]
            for comp in ("energy", "total"):
                tau = diag[:, pi, ai, oracle_mi, mu_fields[comp]]
                mask = np.abs(tau) > 2.0 * np.maximum(np.sqrt(np.maximum(diag[:, pi, ai, oracle_mi, var_fields[comp]], 0.0)) / math.sqrt(R), 1e-12)
                for mi, meth in enumerate(methods):
                    mu = diag[:, pi, ai, mi, mu_fields[comp]]
                    acc = float(np.mean(np.sign(mu[mask]) == np.sign(tau[mask]))) if np.any(mask) else float("nan")
                    sign_rows.append({"pair": pair, "arm": arm, "component": comp, "method": meth,
                                      "n_nontrivial": int(np.sum(mask)), "sign_accuracy": acc})
    _write_csv(HERE / "R12F_C_SIGN_ACCURACY.csv", sign_rows)
    # readout reversal prediction (pair/component, across fixed arms pairs)
    reversal_rows = []
    for pi, pair in enumerate(pairs):
        for comp in ("energy", "total"):
            means_true = {a: float(np.mean(diag[:, pi, arm_idx[a], oracle_mi, mu_fields[comp]])) for a in fixed}
            for m1 in fixed:
                for m2 in fixed:
                    if m1 >= m2:
                        continue
                    for mi, meth in enumerate(methods):
                        means_hat = {a: float(np.mean(diag[:, pi, arm_idx[a], mi, mu_fields[comp]])) for a in fixed}
                        true_rev = np.sign(means_true[m1]) != np.sign(means_true[m2])
                        pred_rev = np.sign(means_hat[m1]) != np.sign(means_hat[m2])
                        reversal_rows.append({"pair": pair, "component": comp, "arm1": m1, "arm2": m2,
                                              "method": meth, "true_reversal": bool(true_rev),
                                              "predicted_reversal": bool(pred_rev),
                                              "match": bool(true_rev == pred_rev)})
    _write_csv(HERE / "R12F_C_REVERSAL_PREDICTION.csv", reversal_rows)
    # Aggregate sign/reversal metrics for reporting
    sign_summary = {}
    for meth in methods:
        mi = methods.index(meth)
        rr = [r for r in sign_rows if r["method"] == meth and np.isfinite(r["sign_accuracy"])]
        sign_summary[meth] = {
            "n_cells": len(rr),
            "pooled_nontrivial_reps": int(sum(r["n_nontrivial"] for r in rr)),
            "mean_sign_accuracy_nontrivial": float(np.mean([r["sign_accuracy"] for r in rr])) if rr else float("nan"),
        }
        # all-600-rep sign agreement including near-zero conditional means (descriptive)
        all_sign = []
        for pi, pair in enumerate(pairs):
            for arm in fixed:
                ai = arm_idx[arm]
                for comp in ("energy", "total"):
                    tau = diag[:, pi, ai, oracle_mi, mu_fields[comp]]
                    mu = diag[:, pi, ai, mi, mu_fields[comp]]
                    all_sign.extend((np.sign(mu) == np.sign(tau)).tolist())
        sign_summary[meth]["all_rep_sign_accuracy"] = float(np.mean(all_sign))
    reversal_summary = {}
    for meth in methods:
        rr = [r for r in reversal_rows if r["method"] == meth]
        reversal_summary[meth] = {
            "n_cells": len(rr),
            "n_true_reversals": int(sum(r["true_reversal"] for r in rr)),
            "pattern_match_accuracy": float(np.mean([r["match"] for r in rr])) if rr else float("nan"),
        }
    reversal_pattern_ok = all(v["pattern_match_accuracy"] >= 0.75 for v in reversal_summary.values())
    out = {
        "schema": "icme-r12f-c-null-analysis-v1", "stage": "ICME-R12F-C",
        "created_utc": rc.now_utc(), "n_reps": int(R),
        "max_closure": d["max_closure"],
        "oracle_metrics": oracle_metrics, "iid_metrics": iid_metrics,
        "ar1_metrics": ar_metrics, "emp_metrics": emp_metrics,
        "oracle_cov_valid": bool(oracle_cov_valid),
        "train_only_results": train_only_results,
        "train_only_cov_valid": bool(all(v["pass"] for v in train_only_results.values())),
        "strict_metrics": strict_metrics, "strict_valid": strict_valid,
        "strict_trainonly_valid": bool(all(strict_valid.values())),
        "participant_t_coverage_energy": pt_cov_energy,
        "participant_t_coverage_total": pt_cov_total,
        "participant_t_centered_rejection_energy": pt_centered_energy,
        "participant_t_centered_rejection_total": pt_centered_total,
        "participant_t_miscalibrated": participant_t_miscal,
        "participant_t_rows": pt_rows,
        "sign_summary": sign_summary,
        "reversal_summary": reversal_summary,
        "reversal_pattern_supported": bool(reversal_pattern_ok),
    }
    rc.write_json(HERE / "R12F_C_NULL_ANALYSIS.json", out)
    return out


def analyze_surrogate():
    p = rc.PRIV / "surrogate_null" / "surrogate_null_private.npz"
    if not p.is_file():
        return None
    with np.load(p, allow_pickle=True) as z:
        surr = np.asarray(z["surr_I"], dtype=np.float64)  # D,S,pairs,arms,comps
        test = np.asarray(z["test_I"], dtype=np.float64)  # D,H,pairs,arms,comps
        pairs = [str(x) for x in z["pairs"].tolist()]
        arms = [str(x) for x in z["arms"].tolist()]
        comps = [str(x) for x in z["comps"].tolist()]
    D, S, P, A, C = surr.shape
    H = test.shape[1]
    rows = []
    for d in range(D):
        for pi in range(P):
            for ai in range(A):
                for ci in range(C):
                    sv = surr[d, :, pi, ai, ci]
                    sm = float(np.mean(sv)); svar = float(np.var(sv, ddof=1))
                    qlo, qhi = np.percentile(sv, [2.5, 97.5])
                    for h in range(H):
                        x = float(test[d, h, pi, ai, ci])
                        p_le = (1.0 + np.sum(sv <= x)) / (S + 1.0)
                        p_ge = (1.0 + np.sum(sv >= x)) / (S + 1.0)
                        pval = float(min(1.0, 2.0 * min(p_le, p_ge)))
                        rows.append({"design": d, "h": h, "pair": pairs[pi], "arm": arms[ai],
                                     "component": comps[ci], "obs_I": x,
                                     "surr_mean": sm, "surr_var": svar,
                                     "surr_q025": float(qlo), "surr_q975": float(qhi),
                                     "p_two_sided_add1": pval,
                                     "reject_005": bool(pval <= 0.05),
                                     "covered_95": bool(qlo <= x <= qhi)})
    _write_csv(HERE / "R12F_C_SURROGATE_CALIBRATION.csv", rows)
    agg = {}
    for comp in comps:
        for arm in arms:
            rr = [r for r in rows if r["component"] == comp and r["arm"] == arm]
            if not rr:
                continue
            obs = np.array([r["obs_I"] for r in rr]); sm = np.array([r["surr_mean"] for r in rr])
            sv = np.array([r["surr_var"] for r in rr])
            rej = float(np.mean([r["reject_005"] for r in rr]))
            cov = float(np.mean([r["covered_95"] for r in rr]))
            bias_scaled = float(abs(np.mean(sm) - np.mean(obs)) / max(float(np.std(obs, ddof=1)), 1e-30))
            var_ratio = float(np.mean(sv) / max(float(np.var(obs, ddof=1)), 1e-30))
            agg[f"{comp}|{arm}"] = {
                "n_tests": len(rr), "rejection_rate_005": rej, "coverage_95": cov,
                "mean_obs": float(np.mean(obs)), "mean_surr_mean": float(np.mean(sm)),
                "surr_mean_bias_scaled_by_obs_sd": bias_scaled,
                "surr_var_over_obs_var": var_ratio,
                "mc_se_rejection": float(math.sqrt(max(rej * (1 - rej), 0.0) / len(rr))),
                "mc_se_coverage": float(math.sqrt(max(cov * (1 - cov), 0.0) / len(rr))),
            }
    # overall calibration across all arms/components (primary criteria total & energy)
    def comp_ok(comp):
        rr = [r for r in rows if r["component"] == comp]
        rej = float(np.mean([r["reject_005"] for r in rr]))
        cov = float(np.mean([r["covered_95"] for r in rr]))
        obs = np.array([r["obs_I"] for r in rr]); sm = np.array([r["surr_mean"] for r in rr])
        sv = np.array([r["surr_var"] for r in rr])
        bias_scaled = float(abs(np.mean(sm) - np.mean(obs)) / max(float(np.std(obs, ddof=1)), 1e-30))
        var_ratio = float(np.mean(sv) / max(float(np.var(obs, ddof=1)), 1e-30))
        ok = (0.015 <= rej <= 0.085) and (0.90 <= cov <= 0.98) and bias_scaled <= 0.10 and 0.80 <= var_ratio <= 1.25
        return {"rejection_rate_005": rej, "coverage_95": cov,
                "bias_scaled": bias_scaled, "var_ratio": var_ratio, "pass": bool(ok),
                "mc_se_rejection": float(math.sqrt(max(rej * (1 - rej), 0.0) / len(rr)))}
    name_map = {"nmse": "total", "energy_nmse": "energy", "alignment_nmse": "alignment"}
    surr_var_global = np.var(surr, axis=1, ddof=1)  # D,P,A,C conditional variance
    test_var_global = np.var(test, axis=1, ddof=1)  # D,P,A,C
    comp_alt = {}
    for ci_, cname in enumerate(comps):
        sv_all = surr[..., ci_].reshape(-1); tf_all = test[..., ci_].reshape(-1)
        pooled_ratio = float(np.var(sv_all, ddof=1) / max(float(np.var(tf_all, ddof=1)), 1e-30))
        sm_ = surr[..., ci_].mean(axis=1)  # D,P,A
        resid_ = test[..., ci_] - sm_[:, None, :, :]
        resid_ratio = float(np.mean(surr_var_global[..., ci_]) / max(float(np.var(resid_.reshape(-1), ddof=1)), 1e-30))
        comp_alt[name_map.get(cname, cname)] = {
            "conditional_var_over_unconditional_obs_var": float(
                np.mean(surr_var_global[..., ci_]) / max(float(np.var(tf_all, ddof=1)), 1e-30)),
            "pooled_mixture_surrogate_var_over_test_var": pooled_ratio,
            "mean_conditional_var_over_residual_test_var": resid_ratio,
        }
    comp_results = {name_map.get(c, c): comp_ok(c) for c in comps}
    for cname, alt in comp_alt.items():
        comp_results[cname]["alt_variance_ratios_sensitivity"] = alt
    calibrated = all(comp_results[c]["pass"] for c in ("total", "energy", "alignment"))
    out = {"schema": "icme-r12f-c-surrogate-analysis-v1", "stage": "ICME-R12F-C",
           "created_utc": rc.now_utc(), "designs": int(D), "s_draws": int(S), "h_draws": int(H),
           "by_component_arm": agg, "by_component": comp_results,
           "surrogate_null_calibrated": bool(calibrated),
           "label": "SURROGATE_NULL_CALIBRATED" if calibrated else "SURROGATE_NULL_MISCALIBRATED"}
    rc.write_json(HERE / "R12F_C_SURROGATE_ANALYSIS.json", out)
    return out


def main() -> int:
    import json
    n = analyze_null()
    s = analyze_surrogate()
    print(json.dumps({"null": None if n is None else {
        "oracle_cov_valid": n["oracle_cov_valid"],
        "train_only_cov_valid": n["train_only_cov_valid"],
        "strict_trainonly_valid": n["strict_trainonly_valid"],
        "participant_t_miscalibrated": n["participant_t_miscalibrated"],
    }, "surrogate": None if s is None else {"label": s["label"],
                                              "components": {k: {kk: vv for kk, vv in v.items() if kk != "pass"} for k, v in s["by_component"].items()}}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
