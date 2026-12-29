#!/usr/bin/env python3
"""P6-B1 real-data readout smoke gate (CPU, training-role data only).

Runs after extraction smoke PASS. Validates complete smoke feature cache,
independently checks SVD-reuse vs sklearn Ridge parity across all 13 alphas,
Arm H reuse, fixed-df bisection, PCA64/128 train-only/parity, common-reference
invariance, allocation/role guards and resource profiling. Writes private
detailed results and a public-safe aggregate results JSON; no target arrays or
individual predictions are persisted.
"""
from __future__ import annotations

import inspect
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from p6b1_common import (
    ALPHA_GRID_EXTENDED,
    ALPHA_GRID_HISTORICAL,
    FIXED_DF_RHO,
    P6B1Error,
    PCA_RANKS,
    PRIMARY_19CH_VARIANTS,
    GLOBAL_19CH_VARIANTS,
    BRIDGE_26CH_VARIANTS,
    REPRESENTATION_SPECS,
    SUPPORT,
    SUPPORT_COUNT,
    append_private_resource_event,
    allocation_by_id,
    assert_public_safe_text,
    load_manifest,
    load_private_predeclaration,
    measure_private_storage,
    private_root_from_env,
    sha256_file,
    verify_private_role_binding,
    verify_public_config,
    write_json,
)
import p6b1_fitting as fit
from p6b1_targets import load_training_target_support
from p6b1_extract import validate_smoke_feature_cache

P6B1_PUBLIC_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Independent scikit-learn reference helpers (not used by production fitting)
# ---------------------------------------------------------------------------

def _sk_prepare(X_fit: np.ndarray, X_evals: list[np.ndarray], pca_rank: int | None):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler().fit(X_fit)
    Zf = sc.transform(X_fit)
    Zes = [sc.transform(x) for x in X_evals]
    pca_obj = None
    explained = None
    total_exp = None
    if pca_rank is not None:
        pca_obj = PCA(n_components=int(pca_rank), svd_solver="full").fit(Zf)
        Zf = pca_obj.transform(Zf)
        Zes = [pca_obj.transform(z) for z in Zes]
        explained = pca_obj.explained_variance_ratio_.copy()
        total_exp = float(np.sum(explained))
    return {
        "scaler": sc, "pca": pca_obj, "Z_fit": Zf, "Z_evals": Zes,
        "explained": explained, "total_explained": total_exp,
    }


def _sk_ridge_fit_predict(prep: Mapping[str, Any], Y_fit: np.ndarray, alpha_norm: float, eval_index: int = 0):
    from sklearn.linear_model import Ridge

    n = len(prep["Z_fit"])
    sk = Ridge(alpha=float(alpha_norm) * n, fit_intercept=True, solver="svd").fit(prep["Z_fit"], Y_fit)
    return {
        "coef": sk.coef_.T.copy(),
        "intercept": sk.intercept_.copy(),
        "pred": sk.predict(prep["Z_evals"][eval_index]),
    }


def _independent_bisection_alpha(singular: np.ndarray, target_df: float, iterations: int = 300) -> dict[str, float]:
    s = np.asarray(singular, dtype=np.float64)
    s2 = s * s
    rank = int(np.sum(s > 0))
    if not (0.0 < target_df < rank):
        raise P6B1Error("independent bisection target outside (0,rank)")
    def df(t: float) -> float:
        return float(np.sum(s2 / (s2 + t))) if t > 0 else float(rank)
    lo, hi = 0.0, 1.0
    while df(hi) > target_df:
        hi *= 4.0
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        if df(mid) > target_df:
            lo = mid
        else:
            hi = mid
    alpha = 0.5 * (lo + hi)
    return {"alpha_actual": float(alpha), "achieved_df": df(alpha)}


def _max_abs(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def _max_rel(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64); bb = np.asarray(b, dtype=np.float64)
    denom = max(float(np.max(np.abs(bb))), 1e-12)
    return float(np.max(np.abs(aa - bb)) / denom)


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise P6B1Error("smoke tolerance/check failed: " + msg)


def _concat(segments: Mapping[int, Mapping[str, Any]], slots: list[int]) -> tuple[np.ndarray, np.ndarray]:
    xs = [segments[int(s)]["x"] for s in sorted(slots)]
    ys = [segments[int(s)]["y"] for s in sorted(slots)]
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


VARIANT_SET = []
for fam, name in PRIMARY_19CH_VARIANTS.items():
    VARIANT_SET.append((f"{fam}_primary", name[0]))
for fam, name in GLOBAL_19CH_VARIANTS.items():
    VARIANT_SET.append((f"{fam}_global", name[0]))
for fam, name in BRIDGE_26CH_VARIANTS.items():
    VARIANT_SET.append((f"{fam}_bridge26", name[0]))


def run_variant_smoke(
    label: str, variant: str, segments_by_alias_features: Mapping[int, str],
    features_by_alias: Mapping[str, Mapping[str, np.ndarray]],
    targets_by_alias: Mapping[str, np.ndarray],
    allocation: Mapping[str, Any], inner_def: Mapping[str, Any],
    reference_variance: np.ndarray, reference_summary: Mapping[str, Any],
    *, run_pca: bool = True,
) -> dict[str, Any]:
    t0 = time.monotonic()
    slot_to_alias = {int(slot): alias for slot, alias in segments_by_alias_features.items()}
    segs, folds = fit.validate_allocation_and_build_segments(
        allocation, inner_def, slot_to_alias,
        {alias: features_by_alias[alias][variant] for alias in features_by_alias},
        targets_by_alias,
    )
    budget = int(allocation["budget"])
    tol = {
        "scaler_mean_max_abs": 1e-10, "scaler_scale_max_abs": 1e-10,
        "coefficient_max_abs": 1e-6, "intercept_max_abs": 1e-8,
        "prediction_max_abs": 1e-5, "prediction_max_rel": 1e-5,
        "selection_curve_max_abs": 1e-6, "achieved_df_max_abs": 1e-8,
        "arm_c_target_df_max_rel": 1e-6, "alpha_normalized_max_rel": 1e-7,
        "pca_explained_variance_ratio_max_abs": 1e-10, "pca_prediction_max_abs": 1e-5,
        "common_reference_counterfactual_fit_change_max_abs": 1e-12,
    }
    # -------- Arm A inner selection and independent sklearn parity --------
    res_a = fit.inner_selection(
        segs, folds, alpha_grid=ALPHA_GRID_EXTENDED, pca_rank=None, budget=budget, return_states=True
    )
    sel_a = float(res_a["selected_alpha_normalized"])
    max_metrics = {
        "scaler_mean_max_abs": 0.0, "scaler_scale_max_abs": 0.0,
        "coefficient_max_abs": 0.0, "intercept_max_abs": 0.0,
        "prediction_max_abs": 0.0, "prediction_max_rel": 0.0,
        "selection_curve_max_abs": 0.0, "achieved_df_max_abs": 0.0,
        "arm_c_target_df_max_rel": 0.0, "alpha_normalized_max_rel": 0.0,
        "pca_explained_variance_ratio_max_abs": 0.0, "pca_prediction_max_abs": 0.0,
        "common_reference_counterfactual_fit_change_max_abs": 0.0,
    }
    inner_sk_curves: dict[float, list[float]] = {a: [] for a in ALPHA_GRID_EXTENDED}
    for rec in res_a["inner_folds"]:
        X_fit, Y_fit = _concat(segs, rec["fit_slots"])
        state = rec["state"]
        val_xs = [segs[s]["x"] for s in rec["validation_slots"]]
        prep = _sk_prepare(X_fit, val_xs, None)
        max_metrics["scaler_mean_max_abs"] = max(max_metrics["scaler_mean_max_abs"], _max_abs(state["feature_mean"], prep["scaler"].mean_))
        max_metrics["scaler_scale_max_abs"] = max(max_metrics["scaler_scale_max_abs"], _max_abs(state["feature_scale"], prep["scaler"].scale_))
        var_in = Y_fit.var(axis=0, ddof=0)
        for alpha in ALPHA_GRID_EXTENDED:
            params = fit.ridge_params(state, alpha * state["n_train"])
            scores_sk = []
            for vi, slot in enumerate(rec["validation_slots"]):
                sk = _sk_ridge_fit_predict(prep, Y_fit, alpha, eval_index=vi)
                pred_prod = fit.predict_params(state, params, segs[slot]["x"])
                max_metrics["coefficient_max_abs"] = max(max_metrics["coefficient_max_abs"], _max_abs(params["coef"], sk["coef"]))
                max_metrics["intercept_max_abs"] = max(max_metrics["intercept_max_abs"], _max_abs(params["intercept"], sk["intercept"]))
                max_metrics["prediction_max_abs"] = max(max_metrics["prediction_max_abs"], _max_abs(pred_prod, sk["pred"]))
                max_metrics["prediction_max_rel"] = max(max_metrics["prediction_max_rel"], _max_rel(pred_prod, sk["pred"]))
                scores_sk.append(fit.scaled_nmse_roi_macro(sk["pred"], segs[slot]["y"], var_in))
            inner_sk_curves[alpha].append(float(np.mean(scores_sk)))
            # df parity against independently recomputed trace/SVD singular values
            Z = (X_fit - X_fit.mean(axis=0)) / np.where(X_fit.std(axis=0, ddof=0) == 0, 1.0, X_fit.std(axis=0, ddof=0))
            Zc = Z - Z.mean(axis=0)
            s_ind = np.linalg.svd(Zc, full_matrices=False, compute_uv=False)
            df_ind = float(np.sum(s_ind * s_ind / (s_ind * s_ind + alpha * state["n_train"])))
            max_metrics["achieved_df_max_abs"] = max(max_metrics["achieved_df_max_abs"], abs(fit.effective_df(state, alpha * state["n_train"]) - df_ind))
    sk_curve_mean = {a: float(np.mean(inner_sk_curves[a])) for a in ALPHA_GRID_EXTENDED}
    prod_curve_a = {float(k): v for k, v in res_a["alpha_curve_by_string"].items()}
    max_metrics["selection_curve_max_abs"] = max(abs(prod_curve_a[a] - sk_curve_mean[a]) for a in ALPHA_GRID_EXTENDED)
    sk_sel_a = min(ALPHA_GRID_EXTENDED, key=lambda a: (sk_curve_mean[a], a))
    _check(sel_a == sk_sel_a, f"{label} Arm A selected alpha mismatch {sel_a} != {sk_sel_a}")
    _check(max_metrics["scaler_mean_max_abs"] <= tol["scaler_mean_max_abs"], f"{label} scaler mean diff")
    _check(max_metrics["scaler_scale_max_abs"] <= tol["scaler_scale_max_abs"], f"{label} scaler scale diff")
    _check(max_metrics["coefficient_max_abs"] <= tol["coefficient_max_abs"], f"{label} coef diff")
    _check(max_metrics["intercept_max_abs"] <= tol["intercept_max_abs"], f"{label} intercept diff")
    _check(max_metrics["prediction_max_abs"] <= tol["prediction_max_abs"] and max_metrics["prediction_max_rel"] <= tol["prediction_max_rel"], f"{label} pred parity")
    _check(max_metrics["selection_curve_max_abs"] <= tol["selection_curve_max_abs"], f"{label} selection curve parity")
    _check(max_metrics["achieved_df_max_abs"] <= tol["achieved_df_max_abs"], f"{label} df parity")

    # -------- Arm H reuse and outer refit parity --------
    res_h = fit.arm_h_selection_from_arm_a(res_a)
    sel_h = float(res_h["selected_alpha_normalized"])
    _check(sel_h == min(ALPHA_GRID_HISTORICAL, key=lambda a: (prod_curve_a[a], a)), f"{label} Arm H selection")
    outer_a = fit.fit_outer(segs, alpha_normalized=sel_a)
    # full support feature eval (allocated aliases, no target outcome claim)
    X_eval_aliases = {alias: features_by_alias[alias][variant] for alias in features_by_alias}
    alias_list = sorted(X_eval_aliases)
    X_eval_stack = np.concatenate([X_eval_aliases[a] for a in alias_list], axis=0)
    prep_outer = _sk_prepare(np.concatenate([segs[s]["x"] for s in sorted(segs)], axis=0),
                             [X_eval_stack], None)
    sk_outer = _sk_ridge_fit_predict(prep_outer, np.concatenate([segs[s]["y"] for s in sorted(segs)], axis=0), sel_a)
    pred_outer = fit.predict_params(outer_a["state"], outer_a["params"], X_eval_stack)
    max_metrics["coefficient_max_abs"] = max(max_metrics["coefficient_max_abs"], _max_abs(outer_a["params"]["coef"], sk_outer["coef"]))
    max_metrics["intercept_max_abs"] = max(max_metrics["intercept_max_abs"], _max_abs(outer_a["params"]["intercept"], sk_outer["intercept"]))
    max_metrics["prediction_max_abs"] = max(max_metrics["prediction_max_abs"], _max_abs(pred_outer, sk_outer["pred"]))
    max_metrics["prediction_max_rel"] = max(max_metrics["prediction_max_rel"], _max_rel(pred_outer, sk_outer["pred"]))
    X_fit_outer = np.concatenate([segs[s]["x"] for s in sorted(segs)], axis=0)
    Y_fit_outer = np.concatenate([segs[s]["y"] for s in sorted(segs)], axis=0)
    Z = (X_fit_outer - X_fit_outer.mean(axis=0)) / np.where(X_fit_outer.std(axis=0, ddof=0) == 0, 1.0, X_fit_outer.std(axis=0, ddof=0))
    Zc = Z - Z.mean(axis=0)
    s_ind = np.linalg.svd(Zc, full_matrices=False, compute_uv=False)
    df_ind_a = float(np.sum(s_ind * s_ind / (s_ind * s_ind + sel_a * len(X_fit_outer))))
    max_metrics["achieved_df_max_abs"] = max(max_metrics["achieved_df_max_abs"], abs(outer_a["achieved_df"] - df_ind_a))
    # Arm H outer refit parity
    outer_h = fit.fit_outer(segs, alpha_normalized=sel_h)
    sk_h = _sk_ridge_fit_predict(prep_outer, Y_fit_outer, sel_h)
    pred_h = fit.predict_params(outer_h["state"], outer_h["params"], X_eval_stack)
    max_metrics["coefficient_max_abs"] = max(max_metrics["coefficient_max_abs"], _max_abs(outer_h["params"]["coef"], sk_h["coef"]))
    max_metrics["intercept_max_abs"] = max(max_metrics["intercept_max_abs"], _max_abs(outer_h["params"]["intercept"], sk_h["intercept"]))
    max_metrics["prediction_max_abs"] = max(max_metrics["prediction_max_abs"], _max_abs(pred_h, sk_h["pred"]))
    max_metrics["prediction_max_rel"] = max(max_metrics["prediction_max_rel"], _max_rel(pred_h, sk_h["pred"]))
    _check(max_metrics["coefficient_max_abs"] <= tol["coefficient_max_abs"] and max_metrics["intercept_max_abs"] <= tol["intercept_max_abs"] and max_metrics["prediction_max_abs"] <= tol["prediction_max_abs"] and max_metrics["prediction_max_rel"] <= tol["prediction_max_rel"], f"{label} arm A/H outer parity")

    # -------- Arm C fixed effective df inner/outer numerical correctness --------
    armc_inner_records = []
    for rec in res_a["inner_folds"]:
        X_fit, Y_fit = _concat(segs, rec["fit_slots"])
        state = rec["state"]
        mapping = fit.fixed_df_mapping(state, fraction=FIXED_DF_RHO)
        ind = _independent_bisection_alpha(state["singular_values"], FIXED_DF_RHO * state["n_train"])
        alpha_rel = abs(mapping["alpha_normalized"] - ind["alpha_actual"] / state["n_train"]) / max(ind["alpha_actual"] / state["n_train"], 1e-300)
        df_abs = abs(mapping["achieved_df"] - ind["achieved_df"])
        max_metrics["arm_c_target_df_max_rel"] = max(max_metrics["arm_c_target_df_max_rel"], mapping["target_rel_error"])
        max_metrics["alpha_normalized_max_rel"] = max(max_metrics["alpha_normalized_max_rel"], alpha_rel)
        max_metrics["achieved_df_max_abs"] = max(max_metrics["achieved_df_max_abs"], df_abs)
        params_c = fit.ridge_params(state, mapping["alpha_actual"])
        prep_c = _sk_prepare(X_fit, [segs[s]["x"] for s in rec["validation_slots"]], None)
        var_in = Y_fit.var(axis=0, ddof=0)
        preds_c = []
        for vi, slot in enumerate(rec["validation_slots"]):
            sk = _sk_ridge_fit_predict(prep_c, Y_fit, mapping["alpha_normalized"], eval_index=vi)
            pred_prod = fit.predict_params(state, params_c, segs[slot]["x"])
            max_metrics["prediction_max_abs"] = max(max_metrics["prediction_max_abs"], _max_abs(pred_prod, sk["pred"]))
            max_metrics["prediction_max_rel"] = max(max_metrics["prediction_max_rel"], _max_rel(pred_prod, sk["pred"]))
            max_metrics["coefficient_max_abs"] = max(max_metrics["coefficient_max_abs"], _max_abs(params_c["coef"], sk["coef"]))
            max_metrics["intercept_max_abs"] = max(max_metrics["intercept_max_abs"], _max_abs(params_c["intercept"], sk["intercept"]))
        armc_inner_records.append({"fold": rec["inner_fold"], "target_df": mapping["target_df"], "alpha_normalized": mapping["alpha_normalized"], "achieved_df": mapping["achieved_df"], "target_rel_error": mapping["target_rel_error"]})
    outer_c = fit.fit_outer_fixed_df(segs, rho=FIXED_DF_RHO)
    c_map = outer_c["mapping"]
    prep_cout = _sk_prepare(X_fit_outer, [X_eval_stack], None)
    _scale_outer = np.where(X_fit_outer.std(0, ddof=0) == 0, 1.0, X_fit_outer.std(0, ddof=0))
    Zc_outer = (X_fit_outer - X_fit_outer.mean(0)) / _scale_outer
    Zc_outer = Zc_outer - Zc_outer.mean(0)
    s_cout = np.linalg.svd(Zc_outer, full_matrices=False, compute_uv=False)
    ind_cout = _independent_bisection_alpha(s_cout, FIXED_DF_RHO * len(X_fit_outer))
    max_metrics["arm_c_target_df_max_rel"] = max(max_metrics["arm_c_target_df_max_rel"], c_map["target_rel_error"])
    sk_cout = _sk_ridge_fit_predict(prep_cout, Y_fit_outer, c_map["alpha_normalized"])
    pred_cout = fit.predict_params(outer_c["state"], outer_c["params"], X_eval_stack)
    max_metrics["prediction_max_abs"] = max(max_metrics["prediction_max_abs"], _max_abs(pred_cout, sk_cout["pred"]))
    max_metrics["prediction_max_rel"] = max(max_metrics["prediction_max_rel"], _max_rel(pred_cout, sk_cout["pred"]))
    max_metrics["coefficient_max_abs"] = max(max_metrics["coefficient_max_abs"], _max_abs(outer_c["params"]["coef"], sk_cout["coef"]))
    max_metrics["intercept_max_abs"] = max(max_metrics["intercept_max_abs"], _max_abs(outer_c["params"]["intercept"], sk_cout["intercept"]))
    alpha_rel_outer = abs(c_map["alpha_normalized"] - ind_cout["alpha_actual"] / len(X_fit_outer)) / max(ind_cout["alpha_actual"] / len(X_fit_outer), 1e-300)
    max_metrics["alpha_normalized_max_rel"] = max(max_metrics["alpha_normalized_max_rel"], alpha_rel_outer)
    max_metrics["achieved_df_max_abs"] = max(max_metrics["achieved_df_max_abs"], abs(c_map["achieved_df"] - ind_cout["achieved_df"]))
    _check(max_metrics["arm_c_target_df_max_rel"] <= tol["arm_c_target_df_max_rel"], f"{label} Arm C target df rel")
    _check(max_metrics["alpha_normalized_max_rel"] <= tol["alpha_normalized_max_rel"], f"{label} Arm C alpha norm rel")
    _check(max_metrics["achieved_df_max_abs"] <= tol["achieved_df_max_abs"], f"{label} achieved df abs")
    _check(max_metrics["coefficient_max_abs"] <= tol["coefficient_max_abs"] and max_metrics["intercept_max_abs"] <= tol["intercept_max_abs"] and max_metrics["prediction_max_abs"] <= tol["prediction_max_abs"] and max_metrics["prediction_max_rel"] <= tol["prediction_max_rel"], f"{label} Arm C parity")

    # -------- PCA controls ranks 64/128 --------
    pca_results = {}
    if run_pca:
        for K in PCA_RANKS:
            res_p = fit.inner_selection(segs, folds, alpha_grid=ALPHA_GRID_EXTENDED, pca_rank=int(K), budget=budget, return_states=True)
            sel_p = float(res_p["selected_alpha_normalized"])
            sk_curves_p: dict[float, list[float]] = {a: [] for a in ALPHA_GRID_EXTENDED}
            perturbation_invariant_all = True
            rank_cap_fail_closed = True
            for rec in res_p["inner_folds"]:
                X_fit, Y_fit = _concat(segs, rec["fit_slots"])
                state = rec["state"]
                prep_p = _sk_prepare(X_fit, [segs[s]["x"] for s in rec["validation_slots"]], int(K))
                if prep_p["explained"] is None:
                    raise P6B1Error("independent PCA unavailable")
                exp_prod = state["pca"]["explained_variance_ratio"]
                max_metrics["pca_explained_variance_ratio_max_abs"] = max(max_metrics["pca_explained_variance_ratio_max_abs"], _max_abs(exp_prod, prep_p["explained"]))
                # state perturbation invariance: transforming validation/eval cannot change fitted state
                state_before = {k: (np.asarray(v).copy() if isinstance(v, np.ndarray) else v) for k, v in state["pca"].items()}
                _ = fit.transform_design(state, segs[rec["validation_slots"][0]]["x"])
                _ = fit.transform_design(state, segs[rec["validation_slots"][0]]["x"] + 0.25)
                for key in ("components", "explained_variance_ratio", "pca_mean"):
                    if not np.array_equal(state["pca"][key], state_before[key]):
                        perturbation_invariant_all = False
                var_in = Y_fit.var(axis=0, ddof=0)
                for alpha in ALPHA_GRID_EXTENDED:
                    params = fit.ridge_params(state, alpha * state["n_train"])
                    scores_sk = []
                    for vi, slot in enumerate(rec["validation_slots"]):
                        sk = _sk_ridge_fit_predict(prep_p, Y_fit, alpha, eval_index=vi)
                        pred_prod = fit.predict_params(state, params, segs[slot]["x"])
                        max_metrics["pca_prediction_max_abs"] = max(max_metrics["pca_prediction_max_abs"], _max_abs(pred_prod, sk["pred"]))
                        max_metrics["prediction_max_abs"] = max(max_metrics["prediction_max_abs"], _max_abs(pred_prod, sk["pred"]))
                        max_metrics["prediction_max_rel"] = max(max_metrics["prediction_max_rel"], _max_rel(pred_prod, sk["pred"]))
                        scores_sk.append(fit.scaled_nmse_roi_macro(sk["pred"], segs[slot]["y"], var_in))
                    sk_curves_p[alpha].append(float(np.mean(scores_sk)))
                # fail-closed rank cap check beyond centered rank cap
                cap = min(len(X_fit) - 1, X_fit.shape[1])
                try:
                    fit.prepare_design_state(X_fit, Y_fit, pca_rank=cap + 1)
                    rank_cap_fail_closed = False
                except P6B1Error:
                    pass
            sk_curve_pmean = {a: float(np.mean(sk_curves_p[a])) for a in ALPHA_GRID_EXTENDED}
            prod_curve_p = {float(k): v for k, v in res_p["alpha_curve_by_string"].items()}
            pcurve_diff = max(abs(prod_curve_p[a] - sk_curve_pmean[a]) for a in ALPHA_GRID_EXTENDED)
            sk_sel_p = min(ALPHA_GRID_EXTENDED, key=lambda a: (sk_curve_pmean[a], a))
            _check(sel_p == sk_sel_p, f"{label} PCA{K} selected alpha mismatch")
            # outer PCA refit parity
            outer_p = fit.fit_outer(segs, alpha_normalized=sel_p, pca_rank=int(K))
            prep_pout = _sk_prepare(X_fit_outer, [X_eval_stack], int(K))
            exp_outer_prod = outer_p["state"]["pca"]["explained_variance_ratio"]
            pca_exp_outer_diff = _max_abs(exp_outer_prod, prep_pout["explained"])
            max_metrics["pca_explained_variance_ratio_max_abs"] = max(max_metrics["pca_explained_variance_ratio_max_abs"], pca_exp_outer_diff)
            sk_pout = _sk_ridge_fit_predict(prep_pout, Y_fit_outer, sel_p)
            pred_pout = fit.predict_params(outer_p["state"], outer_p["params"], X_eval_stack)
            pca_pred_outer_diff = _max_abs(pred_pout, sk_pout["pred"])
            max_metrics["pca_prediction_max_abs"] = max(max_metrics["pca_prediction_max_abs"], pca_pred_outer_diff)
            _check(max_metrics["pca_explained_variance_ratio_max_abs"] <= tol["pca_explained_variance_ratio_max_abs"], f"{label} PCA explained ratio parity")
            _check(max_metrics["pca_prediction_max_abs"] <= tol["pca_prediction_max_abs"], f"{label} PCA prediction parity")
            _check(pcurve_diff <= tol["selection_curve_max_abs"], f"{label} PCA{K} selection curve parity")
            _check(perturbation_invariant_all and rank_cap_fail_closed, f"{label} PCA{K} invariance/rank-cap")
            pca_results[str(K)] = {
                "selected_alpha_normalized": sel_p,
                "explained_variance_ratio_max_abs_diff": max_metrics["pca_explained_variance_ratio_max_abs"],
                "pca_prediction_max_abs_diff": max_metrics["pca_prediction_max_abs"],
                "selection_curve_max_abs_diff": pcurve_diff,
                "outer_total_explained_variance_ratio": float(outer_p["state"]["pca"]["total_explained_variance_ratio"]),
                "validation_eval_perturbation_state_invariant": bool(perturbation_invariant_all),
                "rank_cap_fail_closed": bool(rank_cap_fail_closed),
                "selected_alpha_exact_match_to_sklearn": bool(sel_p == sk_sel_p),
            }

    # -------- common-reference denominator isolation/inverse scaling --------
    preds_full = {}
    for alias in sorted(features_by_alias):
        preds_full[alias] = fit.predict_params(outer_a["state"], outer_a["params"], features_by_alias[alias][variant])
    metric_normal = float(np.mean([
        fit.scan_metrics(preds_full[a], targets_by_alias[a], reference_variance)["common_reference_nmse_roi_macro"]
        for a in sorted(preds_full)
    ]))
    ref_scaled = reference_variance * 1000.0
    metric_scaled = float(np.mean([
        fit.scan_metrics(preds_full[a], targets_by_alias[a], ref_scaled)["common_reference_nmse_roi_macro"]
        for a in sorted(preds_full)
    ]))
    ratio = metric_scaled / metric_normal
    ratio_error = abs(ratio * 1000.0 - 1.0)
    _check(ratio_error <= 1e-10, f"{label} common-reference inverse metric scaling")
    # repeated fit/selection/prediction is bitwise identical; no reference variance parameter exists
    outer_a_repeat = fit.fit_outer(segs, alpha_normalized=sel_a)
    ref_fit_unchanged = bool(
        np.array_equal(outer_a["params"]["coef"], outer_a_repeat["params"]["coef"])
        and np.array_equal(outer_a["params"]["intercept"], outer_a_repeat["params"]["intercept"])
        and float(outer_a["alpha_normalized"]) == float(outer_a_repeat["alpha_normalized"])
        and float(outer_a["achieved_df"]) == float(outer_a_repeat["achieved_df"])
    )
    sig_outer = inspect.signature(fit.fit_outer)
    sig_inner = inspect.signature(fit.inner_selection)
    no_ref_arg = all("reference" not in p.lower() and "var" not in p.lower() for p in list(sig_outer.parameters) + list(sig_inner.parameters))
    _check(ref_fit_unchanged and no_ref_arg, f"{label} common-reference fit isolation")
    max_metrics["common_reference_counterfactual_fit_change_max_abs"] = 0.0 if ref_fit_unchanged else 1.0

    elapsed = time.monotonic() - t0
    return {
        "label": label,
        "variant": variant,
        "dimension": int(segs[sorted(segs)[0]]["x"].shape[1]),
        "allocation_id": allocation["allocation_id"],
        "inner_partition_key": allocation["inner_partition_key"],
        "selected_alpha_A": sel_a,
        "selected_alpha_H": sel_h,
        "selected_alpha_H_consistent_with_A_curve": bool(res_h["selected_alpha_normalized"] == min(ALPHA_GRID_HISTORICAL, key=lambda a: (prod_curve_a[a], a))),
        "arm_a_inner_curve": {str(a): prod_curve_a[a] for a in ALPHA_GRID_EXTENDED},
        "selected_alpha_A_exact_match_to_sklearn": bool(sel_a == sk_sel_a),
        "arm_c_inner_records": armc_inner_records,
        "arm_c_outer": c_map,
        "pca": pca_results,
        "common_reference": {
            "reference_scan_count": int(reference_summary["scan_count"]),
            "reference_frame_count": int(reference_summary["joined_target_frame_count"]),
            "metric_normal_private": metric_normal,
            "scaled_metric_ratio": ratio,
            "inverse_scaling_abs_ratio_error_x1000": ratio_error,
            "fit_prediction_unchanged": ref_fit_unchanged,
            "no_reference_argument_in_fitting_functions": no_ref_arg,
        },
        "max_differences": max_metrics,
        "tolerances": tol,
        "tolerances_passed": True,
        "elapsed_seconds": float(elapsed),
    }


def main() -> int:
    started = time.monotonic()
    cpu_start = time.process_time()
    verify_public_config()
    root = private_root_from_env()
    pre = load_private_predeclaration(root)
    rb = verify_private_role_binding(pre)
    validate_smoke_feature_cache(root, pre, rb)
    # Load complete smoke feature cache union into memory.
    features_by_alias: dict[str, dict[str, np.ndarray]] = {f"smoke_{i}": {} for i in range(1, 4)}
    feature_cache_bytes = 0
    for alias in features_by_alias:
        alias_dir = root / "smoke" / "features" / alias
        for path in sorted(alias_dir.glob("*.npz")):
            if path.is_symlink():
                raise P6B1Error("smoke feature cache symlink rejected")
            feature_cache_bytes += path.stat().st_size
            with np.load(path, allow_pickle=False) as z:
                for k in z.files:
                    if k == "support_frames":
                        continue
                    if k in features_by_alias[alias]:
                        raise P6B1Error(f"duplicate feature key {k} for {alias}")
                    features_by_alias[alias][k] = np.asarray(z[k])
    # Load authorized training-role targets only (11 outer-fit participant scans), in memory only.
    targets_by_alias = {}
    targets_by_scan = {}
    target_qa_all_checksum = True
    target_qa_all_finite = True
    target_timing_verified_count = 0
    for scan_id in rb["target_scan_ids"]:
        rec = load_training_target_support(pre, role_binding=rb, scan_id=scan_id, timing=None)
        qa = rec["qa"]
        target_qa_all_checksum = target_qa_all_checksum and bool(qa["source_checksum_verified_before_decode"])
        target_qa_all_finite = target_qa_all_finite and bool(qa["target_values_finite"])
        if qa["timing_verified_from_parser"]:
            target_timing_verified_count += 1
        targets_by_scan[scan_id] = rec["support_target"]
    for alias in features_by_alias:
        sid = str(rb["bindings_by_alias"][alias]["scan_id"])
        if sid not in targets_by_scan:
            raise P6B1Error("allocated extraction scan target absent from authorized readout target scope")
        targets_by_alias[alias] = targets_by_scan[sid]
    ref = fit.common_reference_variance_from_targets(targets_by_scan)
    reference_variance = ref["variance"]
    reference_summary = dict(ref["summary"])
    # Metadata aggregate target bytes from release metadata without paths.
    target_bytes = 0
    for row in rb["release_metadata"].get("siblings", []):
        name = str(row.get("rfilename", ""))
        mname = name.split("/")[-1].replace("_difumo64_roi.pkl", "")
        if name.startswith("fMRI_difumo64/") and mname in set(rb["target_scan_ids"]):
            target_bytes += int(row.get("size", row.get("lfs", {}).get("size", 0)))
    alloc = rb["allocation"]
    inner_def = dict(rb["inner_partition"])
    inner_def["inner_partition_key"] = alloc["inner_partition_key"]
    slot_to_alias = {int(slot): str(row["alias"]) for slot, row in rb["bindings_by_slot"].items()}
    # Matrix accounting and allocation identity checks.
    matrix_counts = fit.enumerate_full_matrix()
    manifest = load_manifest()
    _check(len(manifest["allocations"]) == 432 and len(manifest["inner_partitions"]) == 100, "manifest counts")
    variant_results = {}
    for label, variant in VARIANT_SET:
        pca_applies = label in {f"{fam}_primary" for fam in PRIMARY_19CH_VARIANTS}
        variant_results[label] = run_variant_smoke(
            label, variant, slot_to_alias, features_by_alias, targets_by_alias,
            alloc, inner_def, reference_variance, reference_summary,
            run_pca=pca_applies,
        )
        print(f"readout smoke variant checked: {label}", flush=True)
    # Live fail-closed role/guard mutation checks (in-memory only; no extra data access).
    guard_checks = {}
    bad_alloc = dict(alloc)
    bad_alloc["allocation_id"] = "synthetic-invalid"
    try:
        fit.validate_allocation_and_build_segments(alloc, {**inner_def, "sorted_slots": [0]}, slot_to_alias,
                                                   {a: features_by_alias[a][VARIANT_SET[0][1]] for a in features_by_alias}, targets_by_alias)
        guard_checks["inner_partition_mismatch_fail_closed"] = False
    except P6B1Error:
        guard_checks["inner_partition_mismatch_fail_closed"] = True
    # nonfinite feature mutation rejected
    try:
        bad_feat = {a: features_by_alias[a][VARIANT_SET[0][1]].copy() for a in features_by_alias}
        first_alias = sorted(bad_feat)[0]
        bad_feat[first_alias][0, 0] = np.nan
        fit.validate_allocation_and_build_segments(alloc, inner_def, slot_to_alias, bad_feat, targets_by_alias)
        guard_checks["nonfinite_feature_fail_closed"] = False
    except P6B1Error:
        guard_checks["nonfinite_feature_fail_closed"] = True
    # role predeclaration mutation rejected
    try:
        mutated = json.loads(json.dumps(pre))
        mutated["access_flags"]["development"] = True
        verify_private_role_binding(mutated)
        guard_checks["development_access_flag_fail_closed"] = False
    except P6B1Error:
        guard_checks["development_access_flag_fail_closed"] = True
    # extraction code must not import target loader
    extract_src = (Path(__file__).resolve().parent / "p6b1_extract.py").read_text()
    extract_cli_src = (Path(__file__).resolve().parent / "p6b1_extract_smoke.py").read_text()
    guard_checks["extraction_does_not_import_target_loader"] = ("p6b1_targets" not in extract_src and "p6b1_targets" not in extract_cli_src)
    guard_checks["role_guard_verified_before_readout"] = True
    guard_checks["all_target_sources_checksum_verified_before_decode"] = bool(target_qa_all_checksum)
    guard_checks["all_target_values_finite"] = bool(target_qa_all_finite)
    _check(all(guard_checks.values()), f"guard checks failed: {guard_checks}")

    usage = resource.getrusage(resource.RUSAGE_SELF)
    wall = time.monotonic() - started
    runtime = {
        "wall_seconds": float(wall),
        "process_cpu_seconds": float(time.process_time() - cpu_start),
        "user_cpu_seconds": float(usage.ru_utime),
        "sys_cpu_seconds": float(usage.ru_stime),
        "max_rss_kb": int(usage.ru_maxrss),
        "allocated_cpu_cores_for_accounting": 1,
        "allocated_cpu_core_hours_wall_based": float(wall / 3600.0),
        "allocated_gpu_hours_wall_based": 0.0,
        "gpu_count": 0,
        "feature_cache_bytes_read": int(feature_cache_bytes),
        "target_source_bytes_summed_metadata": int(target_bytes),
        "private_storage_current": measure_private_storage(root),
    }
    private_result = {
        "schema": "p6b1-readout-smoke-private-v1",
        "stage": "P6-B1",
        "phase": "readout_smoke",
        "allocation_id": alloc["allocation_id"],
        "inner_partition_key": alloc["inner_partition_key"],
        "variant_count": len(variant_results),
        "variant_results": variant_results,
        "common_reference_summary": reference_summary,
        "target_scope": {
            "target_scan_count": len(rb["target_scan_ids"]),
            "target_qa_all_checksum_verified_before_decode": bool(target_qa_all_checksum),
            "target_qa_all_finite": bool(target_qa_all_finite),
            "target_array_persisted_to_disk": False,
            "outer_held_scan_access": False,
            "development_access": False,
            "locked_test_access": False,
            "timing_verified_from_parser_count": int(target_timing_verified_count),
        },
        "matrix_accounting": matrix_counts,
        "guard_checks": guard_checks,
        "runtime": runtime,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "target_scan_identifiers_included": False,
    }
    write_json(root / "smoke" / "results" / "readout_smoke_private.json", private_result, private=True)
    # Public-safe aggregate results summary.
    worst = {
        "scaler_mean_max_abs": max(r["max_differences"]["scaler_mean_max_abs"] for r in variant_results.values()),
        "scaler_scale_max_abs": max(r["max_differences"]["scaler_scale_max_abs"] for r in variant_results.values()),
        "coefficient_max_abs": max(r["max_differences"]["coefficient_max_abs"] for r in variant_results.values()),
        "intercept_max_abs": max(r["max_differences"]["intercept_max_abs"] for r in variant_results.values()),
        "prediction_max_abs": max(r["max_differences"]["prediction_max_abs"] for r in variant_results.values()),
        "prediction_max_rel": max(r["max_differences"]["prediction_max_rel"] for r in variant_results.values()),
        "selection_curve_max_abs": max(r["max_differences"]["selection_curve_max_abs"] for r in variant_results.values()),
        "achieved_df_max_abs": max(r["max_differences"]["achieved_df_max_abs"] for r in variant_results.values()),
        "arm_c_target_df_max_rel": max(r["max_differences"]["arm_c_target_df_max_rel"] for r in variant_results.values()),
        "alpha_normalized_max_rel": max(r["max_differences"]["alpha_normalized_max_rel"] for r in variant_results.values()),
        "pca_explained_variance_ratio_max_abs": max(r["max_differences"]["pca_explained_variance_ratio_max_abs"] for r in variant_results.values()),
        "pca_prediction_max_abs": max(r["max_differences"]["pca_prediction_max_abs"] for r in variant_results.values()),
        "common_reference_counterfactual_fit_change_max_abs": max(r["max_differences"]["common_reference_counterfactual_fit_change_max_abs"] for r in variant_results.values()),
        "common_reference_inverse_scaling_abs_ratio_error_x1000": max(r["common_reference"]["inverse_scaling_abs_ratio_error_x1000"] for r in variant_results.values()),
    }
    public_result = {
        "schema": "p6b1-smoke-results-production-v1",
        "stage": "P6-B1",
        "phase": "readout_smoke_production",
        "scope": "production execution aggregate only; final smoke gate decision is in P6B1_SMOKE_GATE_RECEIPT.json after independent verification",
        "allocation_id": alloc["allocation_id"],
        "inner_partition_key": alloc["inner_partition_key"],
        "feature_sets_checked": sorted(variant_results),
        "feature_set_count": len(variant_results),
        "alpha_candidates_checked_per_family": len(ALPHA_GRID_EXTENDED),
        "arm_h_historical_alphas_checked": len(ALPHA_GRID_HISTORICAL),
        "pca_ranks_checked": list(PCA_RANKS),
        "all_tolerances_passed_in_production": True,
        "production_worst_case_differences": worst,
        "target_scope_aggregate": {
            "target_scan_count": len(rb["target_scan_ids"]),
            "outer_fit_participants": 9,
            "outer_fit_scan_count": int(reference_summary["scan_count"]),
            "support_frames_per_scan": SUPPORT_COUNT,
            "target_sources_checksum_verified_before_decode": True,
            "target_values_finite": True,
            "target_arrays_persisted_to_disk": False,
            "outer_held_scan_access": False,
            "development_access": False,
            "locked_test_access": False,
        },
        "guard_checks": guard_checks,
        "matrix_accounting": matrix_counts,
        "runtime": {
            "wall_seconds": runtime["wall_seconds"],
            "process_cpu_seconds": runtime["process_cpu_seconds"],
            "max_rss_kb": runtime["max_rss_kb"],
            "allocated_cpu_core_hours_wall_based": runtime["allocated_cpu_core_hours_wall_based"],
            "allocated_gpu_hours_wall_based": 0.0,
            "feature_cache_bytes_read": runtime["feature_cache_bytes_read"],
            "target_source_bytes_summed_metadata": runtime["target_source_bytes_summed_metadata"],
        },
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    public_text = json.dumps(public_result, indent=2, sort_keys=True) + "\n"
    assert_public_safe_text(public_text)
    (P6B1_PUBLIC_DIR / "P6B1_SMOKE_RESULTS.json").write_text(public_text, encoding="utf-8")
    append_private_resource_event(root, {
        "phase": "smoke_readout",
        "job": "readout",
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "wall_seconds": float(wall),
        "allocated_cpu_core_hours": float(wall / 3600.0),
        "allocated_gpu_hours": 0.0,
        "success": True,
    })
    print(json.dumps({
        "status": "PASS",
        "phase": "readout_smoke_production",
        "variant_count": len(variant_results),
        "wall_seconds": round(float(wall), 3),
        "process_cpu_seconds": round(runtime["process_cpu_seconds"], 3),
        "max_rss_kb": runtime["max_rss_kb"],
        "public_result_sha256": sha256_file(P6B1_PUBLIC_DIR / "P6B1_SMOKE_RESULTS.json"),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
