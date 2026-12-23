"""A2-S7B Task 3: finite-sample synthetic validation of fitted additive/bilinear learners."""

from __future__ import annotations

import collections
import json
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import t as tdist
from scipy.stats import pearsonr, spearmanr

from acmmm.paper_a import a2s7b_common as c
from acmmm.paper_a import a2s7b_core as core
from acmmm.paper_a import a2s7b_population as pop

SCORING_SEED_BASE = 20261223
LEARNER_KEYS = [
    "L_D2", "L_D2I", "L_D2S", "L_D3", "U", "U_oracle",
    "G_D2", "G_D3", "D3_minus_D2_risk",
    "R_B", "R_A", "R_D2", "R_D2I", "R_D2S", "R_D3",
    "teacher_excess_risk", "teacher_logit_rmse",
    "additive_excess_risk", "logit_rms_D3_D2",
    "logit_est_error_D2", "logit_est_error_D3",
    "hat_Eh", "hat_slope_x", "hat_slope_z", "hat_slope_norm",
    "hat_cov_XZ", "hat_E_X2Z", "train_logit_RMS_D3_D2",
    "strict_reversal", "practical_reversal", "opposite_sign_any",
    "sel_lambda_add", "sel_lambda_bilin",
    "fallback_add", "fallback_bilin", "projection_identity_error",
    "grad_inf_add", "grad_inf_bilin",
]
FIXED_KEYS = [
    "L_D2", "L_D2I", "L_D2S", "L_D3", "U_fixed", "G_D2", "G_D3",
    "D3_minus_D2_risk", "logit_rms_D3_D2", "logit_error_D2", "logit_error_D3",
    "risk_error_D3_D2", "logit_error_D3_D2", "strict_reversal", "practical_reversal",
    "R_D2", "R_D3", "R_f", "R_Astar",
]


def _fit_and_metrics_one_draw(cond: dict[str, Any], seed_base: int, ci: int, n: int,
                              draw_index: int, lam_grid: list[float],
                              astar_cells: np.ndarray, probs: np.ndarray,
                              true_cells: np.ndarray, p_y: np.ndarray,
                              fixed_flag: bool, fixed_beta: float,
                              include_paths: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
    dist = cond["distribution"]; gt = cond["ground_truth"]
    a = float(dist["a"]); b = float(dist["b"])
    rng = np.random.default_rng([seed_base, ci, n, draw_index])
    x, z = core.sample_features(rng, n, a, b)
    y = core.sample_labels(rng, x, z, gt)
    fit_a = core.fit_with_tuning(x, z, y, "additive", lam_grid)
    fit_b = core.fit_with_tuning(x, z, y, "bilinear", lam_grid)
    wA = np.asarray(fit_a["w"], dtype=np.float64)
    wB = np.asarray(fit_b["w"], dtype=np.float64)
    A_cells = core.pred_cells(wA, "additive")
    B_cells = core.pred_cells(wB, "bilinear")
    proj = core.training_projections_bilinear(wB, x, z, a, b, gt)
    R_B = core.risk_cells(B_cells, probs, gt)
    R_A = core.risk_cells(A_cells, probs, gt)
    R_Astar = core.risk_cells(astar_cells, probs, gt)
    R_true = core.risk_cells(true_cells, probs, gt)
    Ris = {k: core.risk_cells(proj[f"{k}_cells"], probs, gt) for k in ("D2", "D2I", "D2S", "D3")}
    L = {k: Ris[k] - R_B for k in Ris}
    U = R_A - R_B
    U_oracle = R_Astar - R_B
    G = {k: L[k] - U for k in Ris}
    D3D2 = Ris["D3"] - Ris["D2"]
    logit_rms = core.logit_rmse_cells(proj["D3_cells"], proj["D2_cells"], probs)
    err_D2 = core.logit_rmse_cells(proj["D2_cells"], proj["D2_pop_cells"], probs)
    err_D3 = core.logit_rmse_cells(proj["D3_cells"], proj["D3_pop_cells"], probs)
    # Training-only moment quantities from the fitted bilinear interaction.
    h = wB[3] * x * z
    xbar = proj["xbar"]; zbar = proj["zbar"]
    xc = x - xbar; zc = z - zbar
    Sigma_hat = np.asarray([[np.mean(xc * xc), np.mean(xc * zc)],
                            [np.mean(xc * zc), np.mean(zc * zc)]], dtype=np.float64)
    EXh_hat = np.asarray([np.mean(xc * h), np.mean(zc * h)], dtype=np.float64)
    slope_hat = np.linalg.pinv(Sigma_hat, rcond=1e-12, hermitian=True) @ EXh_hat
    Ucent = np.column_stack([np.ones(x.size), xc, zc])
    train_logit_diff = Ucent @ (proj["D3_coef"] - proj["D2_coef"])
    train_rms = float(np.sqrt(np.mean(train_logit_diff ** 2)))
    identity_err = float(np.max(np.abs(
        proj["D3_cells"] - (proj["D2I_cells"] + proj["D2S_cells"] - proj["D2_cells"]))))
    learner = np.asarray([
        L["D2"], L["D2I"], L["D2S"], L["D3"], U, U_oracle,
        G["D2"], G["D3"], D3D2,
        R_B, R_A, Ris["D2"], Ris["D2I"], Ris["D2S"], Ris["D3"],
        R_B - R_true, core.logit_rmse_cells(B_cells, true_cells, probs),
        R_A - R_Astar, logit_rms, err_D2, err_D3,
        float(np.mean(h)), float(slope_hat[0]), float(slope_hat[1]),
        float(np.linalg.norm(slope_hat)), float(np.mean(xc * zc)),
        float(np.mean(x * x * z)), train_rms,
        float(L["D2"] > 0.0 and L["D3"] < 0.0),
        float(L["D2"] >= c.PRACTICAL and L["D3"] <= -c.PRACTICAL),
        float(L["D2"] * L["D3"] < 0.0),
        float(fit_a["selected_lambda"]), float(fit_b["selected_lambda"]),
        float(fit_a["fallback_constant_labels"]), float(fit_b["fallback_constant_labels"]),
        identity_err,
        float(fit_a["fit"]["grad_inf"]), float(fit_b["fit"]["grad_inf"]),
    ], dtype=np.float64)
    fixed_arr = None
    if fixed_flag:
        wf = np.asarray([0.0, 0.0, 0.0, fixed_beta], dtype=np.float64)
        pf = core.training_projections_bilinear(wf, x, z, a, b, gt)
        Rf = core.risk_cells(core.pred_cells(wf, "bilinear"), probs, gt)
        Rf_D2 = core.risk_cells(pf["D2_cells"], probs, gt)
        Rf_D2I = core.risk_cells(pf["D2I_cells"], probs, gt)
        Rf_D2S = core.risk_cells(pf["D2S_cells"], probs, gt)
        Rf_D3 = core.risk_cells(pf["D3_cells"], probs, gt)
        Rf_D2pop = core.risk_cells(pf["D2_pop_cells"], probs, gt)
        Rf_D3pop = core.risk_cells(pf["D3_pop_cells"], probs, gt)
        Uf = R_Astar - Rf
        Lf_D2 = Rf_D2 - Rf; Lf_D2I = Rf_D2I - Rf; Lf_D2S = Rf_D2S - Rf; Lf_D3 = Rf_D3 - Rf
        logit_rms_f = core.logit_rmse_cells(pf["D3_cells"], pf["D2_cells"], probs)
        logit_err_D2 = core.logit_rmse_cells(pf["D2_cells"], pf["D2_pop_cells"], probs)
        logit_err_D3 = core.logit_rmse_cells(pf["D3_cells"], pf["D3_pop_cells"], probs)
        risk_err = (Rf_D3 - Rf_D2) - (Rf_D3pop - Rf_D2pop)
        fixed_arr = np.asarray([
            Lf_D2, Lf_D2I, Lf_D2S, Lf_D3, Uf, Lf_D2 - Uf, Lf_D3 - Uf,
            Rf_D3 - Rf_D2, logit_rms_f, logit_err_D2, logit_err_D3, risk_err,
            logit_rms_f, float(Lf_D2 > 0 and Lf_D3 < 0),
            float(Lf_D2 >= c.PRACTICAL and Lf_D3 <= -c.PRACTICAL),
            Rf_D2, Rf_D3, Rf, R_Astar,
        ], dtype=np.float64)
    return learner, fixed_arr


def worker(args):
    ci, cond, n, R, lam_grid, seed_base, fixed_flag, fixed_beta = args
    dist = cond["distribution"]; gt = cond["ground_truth"]
    a = float(dist["a"]); b = float(dist["b"])
    probs = core.dist_probs(a, b)
    true_cells = core.true_logit_cells(gt)
    p_y = np.exp(-np.logaddexp(0.0, -true_cells))  # unused, candidate only; p_y computed inside risk
    p_y = np.asarray([float(np.exp(-np.logaddexp(0.0, -v))) for v in true_cells], dtype=np.float64)
    # Population A*
    B_BASIS = pop.B_BASIS
    A_fit = pop.fit_population_soft_logistic(B_BASIS, probs, p_y)
    astar_cells = B_BASIS @ A_fit["w"]
    learner_rows = np.empty((R, len(LEARNER_KEYS)), dtype=np.float64)
    fixed_rows = np.empty((R, len(FIXED_KEYS)), dtype=np.float64) if fixed_flag else None
    for di in range(R):
        lr, fr = _fit_and_metrics_one_draw(cond, seed_base, ci, n, di, lam_grid, astar_cells,
                                           probs, true_cells, p_y, fixed_flag, fixed_beta)
        learner_rows[di] = lr
        if fixed_flag:
            fixed_rows[di] = fr
    return {"ci": ci, "condition_id": cond["id"], "n": int(n),
            "learner": learner_rows, "fixed": fixed_rows,
            "fixed_flag": bool(fixed_flag)}


def _t_ci(v: np.ndarray, M: int | None = None) -> dict[str, Any]:
    v = np.asarray(v, dtype=np.float64); n = v.size; df = n - 1
    mean = float(np.mean(v)); sd = float(np.std(v, ddof=1)); se = sd / math_sqrt(n)
    tc = float(tdist.ppf(0.975, df))
    ci_un = [mean - tc * se, mean + tc * se]
    out = {"n": int(n), "df": int(df), "mean": mean, "sd": sd, "se": se,
           "ci95_unadjusted": ci_un}
    if M is not None:
        ta = float(tdist.ppf(1.0 - 0.05 / (2.0 * M), df))
        ci_adj = [mean - ta * se, mean + ta * se]
        out.update({"M": int(M), "t_critical_adjusted": ta, "ci95_adjusted": ci_adj})
        lo, hi = ci_adj
        out["decision"] = ("SIGN_SUPPORTED_POSITIVE" if lo > 0 else
                           "SIGN_SUPPORTED_NEGATIVE" if hi < 0 else "INCONCLUSIVE")
        out["sign_positive_supported"] = bool(lo > 0)
        out["sign_negative_supported"] = bool(hi < 0)
        out["practical_positive_supported"] = bool(mean >= c.PRACTICAL and lo > 0)
        out["practical_negative_supported"] = bool(mean <= -c.PRACTICAL and hi < 0)
    return out


def math_sqrt(x: float) -> float:
    return float(np.sqrt(x))


def _cp_interval(k: int, n: int, M: int | None = None) -> dict[str, Any]:
    p = float(k) / float(n)
    def interval(alpha):
        lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
        hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
        return [lo, hi]
    out = {"n": int(n), "count": int(k), "proportion": p,
           "ci95_unadjusted": interval(0.05)}
    if M is not None:
        out.update({"M": int(M), "ci95_adjusted": interval(0.05 / float(M))})
        out["support_positive_frequency"] = bool(out["ci95_adjusted"][0] > 0.0)
    return out


def _oos_regression(features: np.ndarray, target: np.ndarray) -> dict[str, Any]:
    R = target.size
    half = R // 2
    Xfit = np.column_stack([np.ones(half), features[:half]])
    Xev = np.column_stack([np.ones(R - half), features[half:]])
    coef, *_ = np.linalg.lstsq(Xfit, target[:half], rcond=None)
    pred = Xev @ coef
    actual = target[half:]
    resid = actual - pred
    sse = float(np.sum(resid ** 2)); sst = float(np.sum((actual - np.mean(actual)) ** 2))
    r2 = float(1.0 - sse / sst) if sst > 0 else None
    pear = float(pearsonr(pred, actual)[0]) if np.std(pred) > 0 and np.std(actual) > 0 else None
    spear = float(spearmanr(pred, actual).statistic) if np.std(pred) > 0 and np.std(actual) > 0 else None
    return {"n_fit": int(half), "n_eval": int(R - half), "holdout_r2": r2,
            "holdout_mae": float(np.mean(np.abs(resid))),
            "holdout_pearson": pear, "holdout_spearman": spear,
            "coefficients": coef.tolist()}


def main() -> None:
    t0 = time.time()
    cfg = c.read_json(c.config_path())
    pfreeze = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S7B_PROTOCOL_FREEZE_RECEIPT.json")
    rfreeze = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S7B_REPETITION_FREEZE_RECEIPT.json")
    if pfreeze.get("status") != "A2S7B_PROTOCOL_FROZEN_BEFORE_OUTCOME_ANALYSIS":
        raise RuntimeError("protocol not frozen")
    if rfreeze.get("status") != "A2S7B_REPETITIONS_FROZEN_BEFORE_SCORING":
        raise RuntimeError("repetitions not frozen")
    if c.sha_file(c.config_path()) != pfreeze["frozen_config_sha256"]:
        raise RuntimeError("config hash mismatch")
    fs = cfg["finite_sample_design"]
    conditions = fs["conditions"]
    n_grid = [int(v) for v in fs["n_grid"]]
    R = int(rfreeze["repetitions_per_condition_n"])
    lam_grid = [float(v) for v in fs["models"]["lambda_grid"]]
    fixed_conditions = fs["fixed_teacher_auxiliary_track"]["conditions"]

    def fixed_lookup(cond: dict[str, Any]) -> tuple[bool, float]:
        d = cond["distribution"]; g = cond["ground_truth"]
        for fc in fixed_conditions:
            fd = fc["distribution"]; fg = fc["ground_truth"]
            if (abs(float(d["a"]) - float(fd["a"])) <= 1e-12
                    and abs(float(d["b"]) - float(fd["b"])) <= 1e-12
                    and abs(float(g["gamma"]) - float(fg["gamma"])) <= 1e-12
                    and abs(float(g.get("delta", 0.0)) - float(fg.get("delta", 0.0))) <= 1e-12
                    and bool(g.get("pure_interaction", False)) == bool(fg.get("pure_interaction", False))):
                return True, float(fc["fixed_teacher"]["beta"])
        return False, 1.0

    tasks = []
    for ci, cond in enumerate(conditions):
        fixed_flag, fixed_beta = fixed_lookup(cond)
        for n in n_grid:
            tasks.append((ci, cond, n, R, lam_grid, SCORING_SEED_BASE, fixed_flag, fixed_beta))
    workers = int(os.environ.get("A2S7B_WORKERS", "4"))
    workers = max(1, min(workers, len(tasks)))
    # Use fork context (Linux) for deterministic process-local computation; each task is independent.
    ctx = mp.get_context("fork")
    results = []
    if workers == 1:
        results = [worker(t) for t in tasks]
    else:
        with ctx.Pool(processes=workers) as pool:
            for res in pool.imap_unordered(worker, tasks, chunksize=1):
                results.append(res)
                print(json.dumps({"completed_task": res["condition_id"], "n": res["n"],
                                  "elapsed_s": float(time.time() - t0)}), flush=True)
    results_by_key = {(r["condition_id"], int(r["n"])): r for r in results}
    if len(results_by_key) != len(tasks):
        raise RuntimeError("missing task results")

    # Save private draw arrays.
    stage = c.stage(); exp_dir = stage / "experiments_v1"; exp_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    for ci, cond in enumerate(conditions):
        cid = cond["id"]
        for n in n_grid:
            rr = results_by_key[(cid, n)]
            arrays[f"learner__{cid}__n{n}"] = rr["learner"]
            if rr["fixed"] is not None:
                arrays[f"fixed__{cid}__n{n}"] = rr["fixed"]
    draws_path = exp_dir / "finite_sample_draws_private_v1.npz"
    np.savez(draws_path, **arrays)

    # Primary mean family: 12 conditions x 4 n x 6 endpoints = 288.
    primary_endpoints = ["L_D2", "L_D3", "U", "G_D2", "G_D3", "D3_minus_D2_risk"]
    M_primary = len(conditions) * len(n_grid) * len(primary_endpoints)
    primary_rows = []
    cond_summary_rows = []
    for cond in conditions:
        cid = cond["id"]
        for n in n_grid:
            rr = results_by_key[(cid, n)]
            mat = rr["learner"]
            idx = {k: i for i, k in enumerate(LEARNER_KEYS)}
            for ep in primary_endpoints:
                vec = mat[:, idx[ep]]
                row = _t_ci(vec, M_primary)
                row.update({"condition_id": cid, "distribution_id": cond["distribution"]["id"],
                            "gt_id": cond["ground_truth"]["id"], "n": int(n),
                            "estimand": ep, "family": "finite_sample_primary_means", "M": int(M_primary)})
                primary_rows.append(row)
            # compact condition summary of all key means and normalized SDs
            summary = {"condition_id": cid, "n": int(n)}
            for k in LEARNER_KEYS:
                vec = mat[:, idx[k]]
                if k in ("strict_reversal", "practical_reversal", "opposite_sign_any", "fallback_add", "fallback_bilin"):
                    summary[f"mean_{k}"] = float(np.mean(vec))
                else:
                    summary[f"mean_{k}"] = float(np.mean(vec))
                    summary[f"sd_{k}"] = float(np.std(vec, ddof=1))
            cond_summary_rows.append(summary)

    # Reversal frequencies (strict and practical), CP adjusted within M=48 each.
    strict_rows = []; practical_rows = []
    for cond in conditions:
        for n in n_grid:
            mat = results_by_key[(cond["id"], n)]["learner"]
            idx = {k: i for i, k in enumerate(LEARNER_KEYS)}
            k_strict = int(np.sum(mat[:, idx["strict_reversal"]]))
            k_prac = int(np.sum(mat[:, idx["practical_reversal"]]))
            sr = _cp_interval(k_strict, R, M=len(conditions) * len(n_grid))
            sr.update({"condition_id": cond["id"], "n": int(n), "definition": "strict L_D2>0 and L_D3<0",
                       "family": "finite_sample_strict_reversal_frequency", "M": len(conditions) * len(n_grid)})
            pr = _cp_interval(k_prac, R, M=len(conditions) * len(n_grid))
            pr.update({"condition_id": cond["id"], "n": int(n),
                       "definition": "practical L_D2>=0.005 and L_D3<=-0.005",
                       "family": "finite_sample_practical_reversal_frequency", "M": len(conditions) * len(n_grid)})
            strict_rows.append(sr); practical_rows.append(pr)

    # Out-of-sample moment predictor evaluation per condition x n.
    feature_names = fs["moment_predictor_analysis"]["training_only_moment_features"]
    # Map frozen names to LEARNER_KEYS columns.
    feature_cols = ["hat_Eh", "hat_slope_x", "hat_slope_z", "hat_cov_XZ", "hat_E_X2Z", "train_logit_RMS_D3_D2"]
    moment_rows = []
    idx = {k: i for i, k in enumerate(LEARNER_KEYS)}
    for cond in conditions:
        for n in n_grid:
            mat = results_by_key[(cond["id"], n)]["learner"]
            feats = mat[:, [idx[k] for k in feature_cols]]
            risk_target = mat[:, idx["D3_minus_D2_risk"]]
            logit_target = mat[:, idx["logit_rms_D3_D2"]]
            reg_risk = _oos_regression(feats, risk_target)
            reg_logit = _oos_regression(feats, logit_target)
            # full-sample descriptive correlations
            full_risk_corr = float(pearsonr(feats[:, 1], risk_target)[0]) if np.std(feats[:, 1]) > 0 and np.std(risk_target) > 0 else None
            full_logit_corr = float(pearsonr(feats[:, 1], logit_target)[0]) if np.std(feats[:, 1]) > 0 and np.std(logit_target) > 0 else None
            moment_rows.append({"condition_id": cond["id"], "n": int(n),
                                "feature_names": feature_names, "feature_columns": feature_cols,
                                "n_fit_half": R // 2, "n_eval_half": R - R // 2,
                                "risk_discrepancy_oos": reg_risk,
                                "logit_discrepancy_oos": reg_logit,
                                "full_sample_pearson_slope_x_risk": full_risk_corr,
                                "full_sample_pearson_slope_x_logit": full_logit_corr})

    # Auxiliary fixed-teacher track family: 2 fixed conditions x 4 n x 5 endpoints = 40.
    fixed_conditions_found = []
    for fc in fixed_conditions:
        # Match a learner condition to reuse its fixed-track draws.
        found = None
        for cond in conditions:
            d = cond["distribution"]; g = cond["ground_truth"]
            fd = fc["distribution"]; fg = fc["ground_truth"]
            if (abs(float(d["a"]) - float(fd["a"])) <= 1e-12
                    and abs(float(d["b"]) - float(fd["b"])) <= 1e-12
                    and abs(float(g["gamma"]) - float(fg["gamma"])) <= 1e-12
                    and abs(float(g.get("delta", 0.0)) - float(fg.get("delta", 0.0))) <= 1e-12):
                found = cond["id"]; break
        if found is None:
            raise RuntimeError(f"missing learner condition for fixed track {fc['id']}")
        fixed_conditions_found.append((fc["id"], found))
    # Add risk_error_D3_D2 already in fixed keys; use requested endpoint names.
    fixed_endpoints = ["L_D2", "L_D3", "D3_minus_D2_risk", "logit_error_D3_D2", "risk_error_D3_D2"]
    M_fixed = len(fixed_conditions_found) * len(n_grid) * len(fixed_endpoints)
    fixed_primary_rows = []
    fixed_summary_rows = []
    fidx = {k: i for i, k in enumerate(FIXED_KEYS)}
    for fixed_id, cid in fixed_conditions_found:
        for n in n_grid:
            farr = results_by_key[(cid, n)]["fixed"]
            if farr is None:
                raise RuntimeError(f"missing fixed track array {fixed_id} n{n}")
            for ep in fixed_endpoints:
                vec = farr[:, fidx[ep]]
                row = _t_ci(vec, M_fixed)
                row.update({"fixed_condition_id": fixed_id, "learner_condition_id": cid, "n": int(n),
                            "estimand": ep, "family": "fixed_teacher_auxiliary", "M": int(M_fixed)})
                fixed_primary_rows.append(row)
            fixed_summary_rows.append({
                "fixed_condition_id": fixed_id, "learner_condition_id": cid, "n": int(n),
                "strict_reversal_frequency": float(np.mean(farr[:, fidx["strict_reversal"]])),
                "practical_reversal_frequency": float(np.mean(farr[:, fidx["practical_reversal"]])),
                "mean_L_D2": float(np.mean(farr[:, fidx["L_D2"]])),
                "mean_L_D3": float(np.mean(farr[:, fidx["L_D3"]])),
                "mean_D3_minus_D2_risk": float(np.mean(farr[:, fidx["D3_minus_D2_risk"]])),
                "mean_logit_error_D3": float(np.mean(farr[:, fidx["logit_error_D3"]])),
                "mean_logit_error_D2": float(np.mean(farr[:, fidx["logit_error_D2"]])),
                "mean_risk_error_D3_D2": float(np.mean(farr[:, fidx["risk_error_D3_D2"]])),
                "mean_U_fixed": float(np.mean(farr[:, fidx["U_fixed"]])),
            })

    # Checks
    all_finite = True
    total_fallback = {"additive": 0, "bilinear": 0}
    max_identity = 0.0; max_grad = 0.0
    for cond in conditions:
        for n in n_grid:
            mat = results_by_key[(cond["id"], n)]["learner"]
            if not np.all(np.isfinite(mat)):
                all_finite = False
            total_fallback["additive"] += int(np.sum(mat[:, idx["fallback_add"]]))
            total_fallback["bilinear"] += int(np.sum(mat[:, idx["fallback_bilin"]]))
            max_identity = max(max_identity, float(np.max(mat[:, idx["projection_identity_error"]])))
            max_grad = max(max_grad, float(np.max(mat[:, idx["grad_inf_add"]])),
                           float(np.max(mat[:, idx["grad_inf_bilin"]])))
    # population A* verification for all conditions
    max_pop_grad = 0.0; max_pop_true_diff = 0.0
    for cond in conditions:
        a = float(cond["distribution"]["a"]); b = float(cond["distribution"]["b"])
        probs = core.dist_probs(a, b); true_cells = core.true_logit_cells(cond["ground_truth"])
        p_y = np.exp(-np.logaddexp(0.0, -true_cells))
        Af = pop.fit_population_soft_logistic(pop.B_BASIS, probs, p_y)
        max_pop_grad = max(max_pop_grad, Af["grad_inf"])
        if cond["ground_truth"]["type"] == "additive":
            max_pop_true_diff = max(max_pop_true_diff, float(np.max(np.abs(Af["cells"] - true_cells))))
    oos_finite = all(
        all(v is None or np.isfinite(v) for v in [row["risk_discrepancy_oos"]["holdout_r2"],
                                                  row["risk_discrepancy_oos"]["holdout_mae"],
                                                  row["logit_discrepancy_oos"]["holdout_r2"],
                                                  row["logit_discrepancy_oos"]["holdout_mae"]])
        for row in moment_rows)
    checks = {
        "all_500_draws_completed_finite": all_finite and len(results_by_key) == len(conditions) * len(n_grid),
        "primary_family_row_count_288": len(primary_rows) == M_primary == 288,
        "reversal_frequency_rows_48_each": len(strict_rows) == 48 and len(practical_rows) == 48,
        "moment_predictor_rows_48": len(moment_rows) == 48 and oos_finite,
        "fixed_teacher_family_rows_40": len(fixed_primary_rows) == M_fixed == 40,
        "projection_identity_exact": max_identity <= 1e-9,
        "solver_gradients_within_tolerance": max_grad <= 1e-6,
        "population_A_star_verified": max_pop_grad <= 1e-8 and max_pop_true_diff <= 1e-7,
        "all_condition_n_cells_present": len(results_by_key) == 48,
    }
    all_ok = all(checks.values())
    receipt = {
        "schema_version": "paper_a_a2s7b_finite_sample_results_receipt_v1",
        "status": "A2S7B_FINITE_SAMPLE_RESULTS_COMPUTED" if all_ok else "A2S7B_FINITE_SAMPLE_RESULTS_FAILED",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "protocol_config_sha256": pfreeze["frozen_config_sha256"],
        "protocol_freeze_receipt_sha256": c.sha_file(c.PUBLIC_RECEIPT_DIR / "A2S7B_PROTOCOL_FREEZE_RECEIPT.json"),
        "repetition_freeze_receipt_sha256": c.sha_file(c.PUBLIC_RECEIPT_DIR / "A2S7B_REPETITION_FREEZE_RECEIPT.json"),
        "scoring_seed_base": SCORING_SEED_BASE,
        "conditions": [cond["id"] for cond in conditions],
        "n_grid": n_grid, "repetitions_per_condition_n": R,
        "workers_used": workers,
        "private_draw_arrays_sha256": c.sha_file(draws_path),
        "private_draw_array_keys": sorted(arrays.keys()),
        "learner_metric_keys": LEARNER_KEYS, "fixed_metric_keys": FIXED_KEYS,
        "primary_endpoint_family": {"endpoints": primary_endpoints, "M": M_primary},
        "condition_summary_rows": cond_summary_rows,
        "primary_mean_rows": primary_rows,
        "strict_reversal_frequency_rows": strict_rows,
        "practical_reversal_frequency_rows": practical_rows,
        "moment_predictor_rows": moment_rows,
        "fixed_teacher_primary_rows": fixed_primary_rows,
        "fixed_teacher_summary_rows": fixed_summary_rows,
        "all_checks": checks, "checks_total": len(checks),
        "checks_passed": sum(1 for v in checks.values() if v), "all_checks_passed": bool(all_ok),
        "fallback_counts": total_fallback,
        "max_projection_identity_error": max_identity,
        "max_solver_grad_inf": max_grad,
        "max_population_A_grad_inf": max_pop_grad,
        "max_population_additive_true_diff": max_pop_true_diff,
        "timing": {"finite_sample_cpu_s": float(c.process_cpu_seconds() + c.children_cpu_seconds()),
                   "parent_cpu_s": float(c.process_cpu_seconds()), "children_cpu_s": float(c.children_cpu_seconds()),
                   "finite_sample_wall_s": float(time.time() - t0)},
        "stop_boundary": cfg["stop_boundary"],
    }
    out = c.PUBLIC_RECEIPT_DIR / "A2S7B_FINITE_SAMPLE_RESULTS_RECEIPT.json"
    c.write_json(out, receipt)
    print(json.dumps({"status": receipt["status"], "checks": receipt["checks_passed"],
                      "total": receipt["checks_total"],
                      "failed": [k for k, v in checks.items() if not v],
                      "max_identity": max_identity, "fallback_counts": total_fallback,
                      "cpu_s": receipt["timing"]["finite_sample_cpu_s"],
                      "wall_s": receipt["timing"]["finite_sample_wall_s"],
                      "receipt_sha256": c.sha_file(out)}, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
