"""A2-S3R reusable per-draw fitting/evaluation pipeline.

Shared by the runtime pilot, formal experiment, and rotation-subset checks.
Implements frozen expanded-grid A/B tuning, original-A2S3 paired reference
tuning, full separate-penalty C grid search with exact caching/warm starts,
selected refits, common independent evaluation, coefficient norms and
effective degrees of freedom. Synthetic-only.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from acmmm.paper_a import a2s3r_common as r


def select_reference_subset(cv_result: dict[str, Any]) -> dict[str, Any]:
    """Select original A2-S3 reference lambda from cached expanded CV NLL subset."""
    lambdas = list(cv_result["lambda_grid_sorted"])
    cv_vals = np.asarray(cv_result["cv_nll_by_lambda_sorted"], dtype=np.float64)
    ref_lams = sorted(float(x) for x in r.LAM_GRID_REFERENCE)
    subset = []
    for lam in ref_lams:
        if lam not in lambdas:
            raise RuntimeError("Reference lambda absent from expanded grid")
        subset.append(float(cv_vals[lambdas.index(lam)]))
    arr = np.asarray(subset, dtype=np.float64)
    best = int(np.argmin(arr))  # exact tie -> smallest lambda
    return {
        "selected_lambda": float(ref_lams[best]),
        "best_index": best,
        "cv_nll_by_lambda_sorted": subset,
        "lambda_grid_sorted": ref_lams,
    }


def _eval_loss(design: np.ndarray, y: np.ndarray, fit: dict[str, Any], *, additive_only: bool = False) -> tuple[np.ndarray, np.ndarray, float, float]:
    coef = np.asarray(fit["coef_add"] if additive_only else fit["coef"], dtype=np.float64)
    eta = float(fit["intercept"]) + np.asarray(design, dtype=np.float64) @ coef
    loss = np.logaddexp(0.0, eta) - np.asarray(y, dtype=np.float64) * eta
    return loss, eta, float(np.mean(loss)), float(np.var(loss, ddof=1))


def process_draw(
    XA: np.ndarray, XB: np.ndarray,
    EA: np.ndarray, EB: np.ndarray,
    y: np.ndarray, ye: np.ndarray, fold: np.ndarray, d: int,
    base_context: dict[str, Any] | None = None,
    fallback_records: list[dict[str, Any]] | None = None,
    *,
    compute_aux: bool = True,
) -> dict[str, Any]:
    """Run the frozen A/B/C/reference pipeline for one paired draw."""
    timings: dict[str, float] = {}
    stats: dict[str, dict[str, Any]] = {
        "A_cv": r.new_stats(), "B_cv": r.new_stats(), "C_cv": r.new_stats(include_warm=True),
        "A_refit": r.new_stats(), "B_refit": r.new_stats(), "C_refit": r.new_stats(),
        "A_ref_reference_refit": r.new_stats(), "B_ref_reference_refit": r.new_stats(),
    }
    if fallback_records is None:
        fallback_records = []
    ctx0 = dict(base_context or {})

    # 1) A/B expanded CV (fold fits retained for exact C caching).
    t0 = time.process_time_ns()
    selA = r.select_lambda_cv_ab(
        XA, y, fold, r.LAM_GRID_EXPANDED, "A", stats["A_cv"], fallback_records,
        dict(ctx0), return_fold_fits=True,
    )
    selB = r.select_lambda_cv_ab(
        XB, y, fold, r.LAM_GRID_EXPANDED, "B", stats["B_cv"], fallback_records,
        dict(ctx0), return_fold_fits=True,
    )
    t1 = time.process_time_ns(); timings["A_B_cv_cpu_s"] = (t1 - t0) / 1e9

    # 2) Original A2-S3 reference selection from cached subset CV NLL.
    selA_ref = select_reference_subset(selA)
    selB_ref = select_reference_subset(selB)

    # 3) Full C grid search with exact infinity/diagonal caching and warm starts.
    t0 = time.process_time_ns()
    selC = r.select_c_cv(
        XA, XB, y, fold, r.LAM_GRID_EXPANDED, stats["C_cv"], fallback_records,
        dict(ctx0), a_fold_fits=selA["fold_fits"], b_fold_fits=selB["fold_fits"],
    )
    t1 = time.process_time_ns(); timings["C_cv_cpu_s"] = (t1 - t0) / 1e9

    # 4) Selected refits on full training draw.
    t0 = time.process_time_ns()
    fit_A = r.fit_ab_stable(
        XA, y, selA["selected_lambda"], stats["A_refit"], fallback_records,
        {**ctx0, "stage": "refit", "family": "A_expanded", "lambda_selected": float(selA["selected_lambda"])},
    )
    fit_B = r.fit_ab_stable(
        XB, y, selB["selected_lambda"], stats["B_refit"], fallback_records,
        {**ctx0, "stage": "refit", "family": "B_expanded", "lambda_selected": float(selB["selected_lambda"])},
    )
    fit_C = r.fit_c_stable(
        XA, XB, y, selC["selected_lambda_add"], selC["selected_lambda_int"],
        stats["C_refit"], fallback_records,
        {**ctx0, "stage": "refit", "family": "C_separate", "lambda_add_selected": float(selC["selected_lambda_add"]),
         "lambda_int_selected": "inf" if math.isinf(selC["selected_lambda_int"]) else float(selC["selected_lambda_int"])},
    )
    fit_A_ref = r.fit_ab_stable(
        XA, y, selA_ref["selected_lambda"], stats["A_ref_reference_refit"], fallback_records,
        {**ctx0, "stage": "reference_refit", "family": "A_reference", "lambda_selected": float(selA_ref["selected_lambda"])},
    )
    fit_B_ref = r.fit_ab_stable(
        XB, y, selB_ref["selected_lambda"], stats["B_ref_reference_refit"], fallback_records,
        {**ctx0, "stage": "reference_refit", "family": "B_reference", "lambda_selected": float(selB_ref["selected_lambda"])},
    )
    t1 = time.process_time_ns(); timings["refit_cpu_s"] = (t1 - t0) / 1e9

    # 5) Common independent evaluation and paired contrasts.
    t0 = time.process_time_ns()
    loss_A, eta_A, mean_A, var_A = _eval_loss(EA, ye, fit_A)
    loss_B, eta_B, mean_B, var_B = _eval_loss(EB, ye, fit_B)
    c_inf = bool(math.isinf(float(selC["selected_lambda_int"])))
    loss_C, eta_C, mean_C, var_C = _eval_loss(EA if c_inf else EB, ye, fit_C, additive_only=c_inf)
    loss_AR, eta_AR, mean_AR, var_AR = _eval_loss(EA, ye, fit_A_ref)
    loss_BR, eta_BR, mean_BR, var_BR = _eval_loss(EB, ye, fit_B_ref)

    def _diff_stats(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
        diff = a - b
        return {"mean": float(np.mean(diff)), "var": float(np.var(diff, ddof=1))}

    diffs = {
        "primary_A_exp_minus_B_exp": _diff_stats(loss_A, loss_B),
        "secondary_A_exp_minus_C": _diff_stats(loss_A, loss_C),
        "reference_A_ref_minus_B_ref": _diff_stats(loss_AR, loss_BR),
    }
    diff_obs = {
        "primary_A_exp_minus_B_exp": loss_A - loss_B,
        "secondary_A_exp_minus_C": loss_A - loss_C,
        "reference_A_ref_minus_B_ref": loss_AR - loss_BR,
    }
    risks = {
        "A_expanded": {"mean": mean_A, "var": var_A},
        "B_expanded": {"mean": mean_B, "var": var_B},
        "C_separate": {"mean": mean_C, "var": var_C},
        "A_reference": {"mean": mean_AR, "var": var_AR},
        "B_reference": {"mean": mean_BR, "var": var_BR},
    }
    eta = {"A_expanded": eta_A, "B_expanded": eta_B, "C_separate": eta_C, "A_reference": eta_AR, "B_reference": eta_BR}
    t1 = time.process_time_ns(); timings["evaluation_cpu_s"] = (t1 - t0) / 1e9

    # 6) Coefficient norms and effective df on selected full-training models.
    norms: dict[str, dict[str, float]] = {}
    eff_df: dict[str, float] = {}
    if compute_aux:
        t0 = time.process_time_ns()
        norms["A_expanded"] = r.coefficient_norms(np.asarray(fit_A["coef"]), d, "A")
        norms["B_expanded"] = r.coefficient_norms(np.asarray(fit_B["coef"]), d, "B")
        norms["C_separate"] = r.coefficient_norms(np.asarray(fit_C["coef"]), d, "C")
        norms["A_reference"] = r.coefficient_norms(np.asarray(fit_A_ref["coef"]), d, "A")
        norms["B_reference"] = r.coefficient_norms(np.asarray(fit_B_ref["coef"]), d, "B")
        eff_df["A_expanded"] = r.effective_df(XA, fit_A["intercept"], fit_A["coef"], r.slope_penalty_vector(d, "A", float(selA["selected_lambda"])))
        eff_df["B_expanded"] = r.effective_df(XB, fit_B["intercept"], fit_B["coef"], r.slope_penalty_vector(d, "B", float(selB["selected_lambda"])))
        if c_inf:
            eff_df["C_separate"] = r.effective_df(XA, fit_C["intercept"], fit_C["coef_add"], r.slope_penalty_vector(d, "C", float(selC["selected_lambda_add"]), math.inf))
        else:
            eff_df["C_separate"] = r.effective_df(XB, fit_C["intercept"], fit_C["coef"], r.slope_penalty_vector(d, "C", float(selC["selected_lambda_add"]), float(selC["selected_lambda_int"])))
        t1 = time.process_time_ns(); timings["aux_norms_effective_df_cpu_s"] = (t1 - t0) / 1e9

    return {
        "d": int(d),
        "selected": {
            "A_expanded_lambda": float(selA["selected_lambda"]),
            "B_expanded_lambda": float(selB["selected_lambda"]),
            "C_separate_lambda_add": float(selC["selected_lambda_add"]),
            "C_separate_lambda_int": math.inf if c_inf else float(selC["selected_lambda_int"]),
            "C_is_infinity_fallback": c_inf,
            "C_is_diagonal_equal_penalty": bool((not c_inf) and selC["selected_lambda_add"] == selC["selected_lambda_int"]),
            "A_reference_lambda": float(selA_ref["selected_lambda"]),
            "B_reference_lambda": float(selB_ref["selected_lambda"]),
        },
        "fits": {"A_expanded": fit_A, "B_expanded": fit_B, "C_separate": fit_C, "A_reference": fit_A_ref, "B_reference": fit_B_ref},
        "risks": risks,
        "diffs": diffs,
        "diff_obs": diff_obs,
        "eta": eta,
        "norms": norms,
        "eff_df": eff_df,
        "cv_nll": {
            "A_expanded": np.asarray(selA["cv_nll_by_lambda_sorted"], dtype=np.float64),
            "B_expanded": np.asarray(selB["cv_nll_by_lambda_sorted"], dtype=np.float64),
            "A_reference": np.asarray(selA_ref["cv_nll_by_lambda_sorted"], dtype=np.float64),
            "B_reference": np.asarray(selB_ref["cv_nll_by_lambda_sorted"], dtype=np.float64),
            "C_separate_matrix": np.asarray(selC["cv_nll_matrix_by_add_rows_int_cols_inf_last"], dtype=np.float64),
        },
        "stats": stats,
        "timings": timings,
        "n_fits_total": int(sum(int(v.get("n_fits", 0)) for v in stats.values())),
        "fallback_records_count": len(fallback_records),
    }
