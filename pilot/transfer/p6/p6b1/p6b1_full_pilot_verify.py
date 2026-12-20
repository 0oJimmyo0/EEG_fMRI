#!/usr/bin/env python3
"""Representative pre-scaling verification for full P6-B1 (larger budgets, N6/N9).

Runs production fitting functions and the independently implemented replay math
on four representative allocations spanning B1440/B720 and N6/N9, all 21 tasks /
15 feature variants / Arms A,H,C / PCA64+128 / 26ch bridge, using the complete
real training-role caches after independent cache verification. Includes
sklearn spot-checks and scan-metric parity checks. Writes private detailed
evidence and public-safe receipt/report; full production scaling requires PASS.
"""
from __future__ import annotations

import datetime
import inspect
import json
import os
import resource
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from p6b1_full_common import (
    ALL_VARIANTS,
    EXPECTED_COUNTS,
    FULL_CONFIG_PATH,
    HERE,
    MANIFEST_PATH,
    TASK_BY_ID,
    TASK_SPECS,
    FullContractError,
    append_full_resource_event,
    load_full_predeclaration,
    load_json,
    measure_private_storage,
    sha256_file,
    verify_full_config,
    verify_full_preaccess_freeze,
    verify_full_role_binding,
    write_json,
)
import p6b1_fitting as fit
import p6b1_full_replay as rp
from p6b1_common import ALPHA_GRID_EXTENDED, ALPHA_GRID_HISTORICAL, FIXED_DF_RHO, SUPPORT_COUNT

SELECTED_ALLOCATIONS = [
    "u0-d00-B1440-N9",
    "u1-d01-B1440-N6",
    "u2-d02-B720-N9",
    "u3-d03-B720-N6",
]


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _max_abs(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def _max_rel(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64); bb = np.asarray(b, dtype=np.float64)
    denom = max(float(np.max(np.abs(bb))), 1e-12)
    return float(np.max(np.abs(aa - bb)) / denom)


def _sk_prepare(X_fit: np.ndarray, X_eval: np.ndarray, pca_rank: int | None):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X_fit)
    Zf = sc.transform(X_fit); Ze = sc.transform(X_eval)
    pca_obj = None; explained = None
    if pca_rank is not None:
        pca_obj = PCA(n_components=int(pca_rank), svd_solver="full").fit(Zf)
        Zf = pca_obj.transform(Zf); Ze = pca_obj.transform(Ze)
        explained = pca_obj.explained_variance_ratio_.copy()
    return {"Z_fit": Zf, "Z_eval": Ze, "pca": pca_obj, "explained": explained}


def _sk_ridge(prep: Mapping[str, Any], Y_fit: np.ndarray, alpha_norm: float):
    from sklearn.linear_model import Ridge
    n = len(prep["Z_fit"])
    sk = Ridge(alpha=float(alpha_norm) * n, fit_intercept=True, solver="svd").fit(prep["Z_fit"], Y_fit)
    return {"coef": sk.coef_.T.copy(), "intercept": sk.intercept_.copy(), "pred": sk.predict(prep["Z_eval"])}


def main() -> int:
    started = time.monotonic(); cpu_start = time.process_time()
    verify_full_config()
    verify_full_preaccess_freeze()
    root = Path(os.environ["P6B1_PRIVATE_ROOT"]).resolve()
    pre = load_full_predeclaration(root)
    rb = verify_full_role_binding(pre)
    cfg = load_json(FULL_CONFIG_PATH)
    raw_tol = cfg["verification_tolerances"]
    TOL = {k: float(raw_tol[k]) for k in (
        "coefficient_max_abs", "intercept_max_abs", "prediction_max_abs", "prediction_max_rel",
        "selection_curve_max_abs", "achieved_df_max_abs", "arm_c_target_df_max_rel",
        "alpha_normalized_max_rel", "pca_explained_variance_ratio_max_abs", "pca_prediction_max_abs",
        "scaler_mean_max_abs", "scaler_scale_max_abs",
    )}
    cache_rcpt_path = HERE / "P6B1_FULL_CACHE_VERIFICATION_RECEIPT.json"
    if not cache_rcpt_path.is_file() or cache_rcpt_path.is_symlink():
        raise FullContractError("full cache verification receipt missing before pilot verification")
    cache_rcpt = load_json(cache_rcpt_path)
    if (cache_rcpt.get("schema") != "p6b1-full-cache-verification-receipt-v1"
            or cache_rcpt.get("verification_passed") is not True
            or cache_rcpt.get("decision") != "FULL_CACHE_VERIFICATION_PASS"
            or cache_rcpt.get("config_sha256") != sha256_file(FULL_CONFIG_PATH)):
        raise FullContractError("full cache verification receipt is not PASS")
    manifest = load_json(MANIFEST_PATH)
    alloc_by_id = {str(a["allocation_id"]): a for a in manifest["allocations"]}
    for aid in SELECTED_ALLOCATIONS:
        if aid not in alloc_by_id:
            raise FullContractError(f"selected allocation missing: {aid}")
    features = rp.rp_load_features(root, rb)
    targets = rp.rp_load_targets(pre, rb)
    if ALPHA_GRID_EXTENDED != tuple(rp.ALPHAS_EXT) or ALPHA_GRID_HISTORICAL != tuple(rp.ALPHAS_HIST):
        raise FullContractError("alpha grid constants differ between production/replay")
    if FIXED_DF_RHO != 0.01:
        raise FullContractError("fixed df rho mismatch")
    # Compute evaluator-only reference variances lazily for metric parity spot checks.
    ref_var_by_u: dict[int, np.ndarray] = {}
    failures: list[str] = []
    maxd: dict[str, float] = {k: 0.0 for k in (
        "scaler_mean_max_abs", "scaler_scale_max_abs", "singular_values_max_abs",
        "coefficient_max_abs", "intercept_max_abs", "prediction_max_abs", "prediction_max_rel",
        "selection_curve_max_abs", "achieved_df_max_abs", "arm_c_target_df_max_rel",
        "alpha_normalized_max_rel", "pca_explained_variance_ratio_max_abs",
        "pca_component_max_abs", "pca_mean_max_abs", "pca_prediction_max_abs",
        "sklearn_coef_max_abs", "sklearn_intercept_max_abs", "sklearn_prediction_max_abs",
        "sklearn_pca_explained_max_abs", "inner_fixed_df_target_rel_max",
        "inner_fixed_df_alpha_norm_rel_max", "inner_fixed_df_achieved_df_max_abs",
        "metric_common_reference_nmse_abs", "metric_raw_mse_abs", "metric_pearson_r_abs",
        "metric_r2_eval_abs", "metric_bias_abs", "metric_prediction_variance_abs", "metric_target_variance_abs",
    )}
    counts = {"selected_allocations": 0, "tasks_checked": 0, "outer_configurations_checked": 0,
              "inner_selection_calls_checked": 0, "inner_fold_partitions_checked": 0,
              "pca_outer_checks": 0, "arm_c_checks": 0, "curve_elements_checked": 0,
              "prediction_objects_checked": 0, "sklearn_checks": 0, "metric_spot_checks": 0,
              "selected_alpha_exact_matches": 0, "selected_alpha_total": 0}
    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)
    slot_maps = {u: {int(si["slot"]): str(si["fit_scan_alias"]) for si in rb["slot_by_universe"][str(u)]} for u in range(4)}
    for aid in SELECTED_ALLOCATIONS:
        counts["selected_allocations"] += 1
        alloc = alloc_by_id[aid]
        u = int(alloc["universe"]); budget = int(alloc["budget"]); npart = int(alloc["n_participants"])
        hold = rb["folds_by_universe"][str(u)]
        held_aliases = list(hold["held_scans"])
        alloc_slots = [int(s) for s in alloc["sorted_slots"]]
        slot_map = {s: slot_maps[u][s] for s in alloc_slots}
        if any(rb["scan_alias_to_participant_alias"][slot_map[s]] not in set(hold["fit_participants"]) for s in alloc_slots):
            failures.append(f"allocation slot participant not outer-fit {aid}")
        inner_def = manifest["inner_partitions"][alloc["inner_partition_key"]]
        folds = [{"inner_fold": int(f.get("inner_fold", i)),
                  "fit_slots": [int(s) for s in f["fit_slots"]],
                  "validation_slots": [int(s) for s in f["validation_slots"]]} for i, f in enumerate(inner_def["folds"])]
        seg_by_slot = {int(s["slot"]): s for s in alloc["slot_segments"]}
        # Held targets are available for prediction/metric parity only; never passed to fitting.
        for task_spec in TASK_SPECS:
            tid = task_spec["task_id"]; variant = task_spec["variant"]; group = task_spec["group"]
            counts["tasks_checked"] += 1
            # Build segments per variant.
            segments = {}
            for slot in alloc_slots:
                alias = slot_map[slot]; seg = seg_by_slot[slot]
                st, en, L = int(seg["start"]), int(seg["end_exclusive"]), int(seg["length"])
                x = features[alias][variant][st:en].astype(np.float64, copy=False)
                y = targets[alias][st:en].astype(np.float64, copy=False)
                if x.shape != (L, ALL_VARIANTS[variant][2]) or y.shape != (L, 64) or not (np.isfinite(x).all() and np.isfinite(y).all()):
                    failures.append(f"segment invalid {aid}/{tid}/{slot}")
                segments[slot] = {"x": x, "y": y, "length": L}
            # Production allocation validator parity against manifest.
            segs_prod, folds_prod = fit.validate_allocation_and_build_segments(
                alloc, inner_def, slot_map,
                {a: features[a][variant] for a in rb["all_scan_aliases"]},
                {slot_map[s]: targets[slot_map[s]] for s in alloc_slots},
            )
            if sorted(segs_prod) != sorted(segments) or len(folds_prod) != 3:
                failures.append(f"production allocation validator mismatch {aid}/{tid}")
            ranks = [None] if group != "pca" else [int(k) for k in task_spec["pca_ranks"]]
            for K in ranks:
                counts["inner_selection_calls_checked"] += 1
                prod_inner = fit.inner_selection(segments, folds, alpha_grid=ALPHA_GRID_EXTENDED, pca_rank=K, budget=budget, return_states=True)
                own_inner = rp.rp_inner_select(segments, folds, budget, K)
                counts["inner_fold_partitions_checked"] += len(prod_inner["inner_folds"])
                prod_sel = float(prod_inner["selected_alpha_normalized"]); own_sel = float(own_inner["selected_alpha_normalized"])
                counts["selected_alpha_total"] += 1
                if prod_sel == own_sel:
                    counts["selected_alpha_exact_matches"] += 1
                else:
                    failures.append(f"selected alpha mismatch {aid}/{tid}/K{K}: {prod_sel} vs {own_sel}")
                prod_curve = {float(k): float(v) for k, v in prod_inner["alpha_curve_by_string"].items()}
                own_curve = own_inner["curve"]
                for a in rp.ALPHAS_EXT:
                    d = abs(prod_curve[float(a)] - own_curve[float(a)])
                    maxd["selection_curve_max_abs"] = max(maxd["selection_curve_max_abs"], d)
                    counts["curve_elements_checked"] += 1
                    check(d <= TOL["selection_curve_max_abs"], f"selection curve tolerance {aid}/{tid}/K{K}/{a}")
                if abs(float(prod_inner["inner_fold_best_agrees_fraction"]) - float(own_inner["inner_fold_best_agrees_fraction"])) > 1e-15:
                    failures.append(f"inner fold agreement mismatch {aid}/{tid}/K{K}")
                # Representative inner fixed-df checks (required targets 2B/3*0.01 = 9.6/4.8).
                for rec in prod_inner["inner_folds"]:
                    st_in = rec["state"]
                    prod_map = fit.fixed_df_mapping(st_in, FIXED_DF_RHO)
                    own_map = rp.rp_bisect_fixed_df(st_in["singular_values"], st_in["n_train"], FIXED_DF_RHO)
                    target_expected = 0.01 * (2 * budget / 3.0)
                    if abs(float(prod_map["target_df"]) - target_expected) > 1e-9 or abs(float(own_map["target_df"]) - target_expected) > 1e-9:
                        failures.append(f"inner fixed-df target mismatch {aid}/{tid}/K{K}")
                    maxd["inner_fixed_df_target_rel_max"] = max(maxd["inner_fixed_df_target_rel_max"], abs(float(prod_map["target_rel_error"])))
                    check(float(prod_map["target_rel_error"]) <= TOL["arm_c_target_df_max_rel"], f"inner fixed-df target rel {aid}/{tid}/K{K}")
                    rel_alpha = abs(float(prod_map["alpha_actual"]) - float(own_map["alpha_actual"])) / max(own_map["alpha_actual"], 1e-300)
                    maxd["inner_fixed_df_alpha_norm_rel_max"] = max(maxd["inner_fixed_df_alpha_norm_rel_max"], rel_alpha)
                    check(rel_alpha <= TOL["alpha_normalized_max_rel"], f"inner fixed-df alpha rel {aid}/{tid}/K{K}")
                    df_abs = abs(float(prod_map["achieved_df"]) - float(own_map["achieved_df"]))
                    maxd["inner_fixed_df_achieved_df_max_abs"] = max(maxd["inner_fixed_df_achieved_df_max_abs"], df_abs)
                    check(df_abs <= TOL["achieved_df_max_abs"], f"inner fixed-df achieved df {aid}/{tid}/K{K}")
                # Outer production state/params vs independent replay math.
                Xo = np.concatenate([segments[s]["x"] for s in sorted(segments)], axis=0)
                Yo = np.concatenate([segments[s]["y"] for s in sorted(segments)], axis=0)
                own_state = rp.rp_prepare(Xo, Yo, K)
                if K is not None:
                    counts["pca_outer_checks"] += 1
                # Arm loop mirrors frozen scope.
                if group == "pca":
                    arms = [("A", K, prod_sel, prod_inner, own_inner)]
                else:
                    prod_h = fit.arm_h_selection_from_arm_a(prod_inner)
                    sel_h = float(prod_h["selected_alpha_normalized"])
                    own_h = min(rp.ALPHAS_HIST, key=lambda a: (own_curve[float(a)], float(a)))
                    if float(sel_h) != float(own_h):
                        failures.append(f"Arm H selected alpha mismatch {aid}/{tid}: {sel_h} vs {own_h}")
                    arms = []
                    for arm in task_spec["arms"]:
                        if arm == "A":
                            arms.append(("A", None, prod_sel, prod_inner, own_inner))
                        elif arm == "H":
                            arms.append(("H", None, sel_h, prod_inner, own_inner))
                        else:
                            arms.append(("C", None, None, prod_inner, own_inner))
                # Determine Arm C mapping once outer.
                prod_outer_alpha = fit.fit_outer(segments, alpha_normalized=prod_sel, pca_rank=K)
                prod_state = prod_outer_alpha["state"]
                prod_arms_params: dict[str, dict[str, Any]] = {}
                for arm, arm_rank, arm_sel, _, _ in arms:
                    if arm == "A":
                        params = prod_outer_alpha["params"]; alpha_norm = prod_sel; df_val = prod_outer_alpha["achieved_df"]
                        own_params = rp.rp_params(own_state, own_sel * own_state["n_train"]); own_alpha_norm = own_sel
                        own_df = rp.rp_df(own_state["singular_values"], own_sel * own_state["n_train"])
                    elif arm == "H":
                        params = fit.ridge_params(prod_state, arm_sel * prod_state["n_train"]); alpha_norm = arm_sel
                        df_val = fit.effective_df(prod_state, arm_sel * prod_state["n_train"])
                        own_params = rp.rp_params(own_state, own_h * own_state["n_train"]); own_alpha_norm = own_h
                        own_df = rp.rp_df(own_state["singular_values"], own_h * own_state["n_train"])
                    else:
                        pm = fit.fixed_df_mapping(prod_state, FIXED_DF_RHO)
                        params = fit.ridge_params(prod_state, float(pm["alpha_actual"])); alpha_norm = float(pm["alpha_normalized"])
                        df_val = float(pm["achieved_df"])
                        om = rp.rp_bisect_fixed_df(own_state["singular_values"], own_state["n_train"], FIXED_DF_RHO)
                        own_params = rp.rp_params(own_state, float(om["alpha_actual"])); own_alpha_norm = float(om["alpha_normalized"])
                        own_df = float(om["achieved_df"])
                        counts["arm_c_checks"] += 1
                        if abs(float(pm["target_df"]) - 0.01 * prod_state["n_train"]) > 1e-12:
                            failures.append(f"outer fixed-df target mismatch {aid}/{tid}/{arm}")
                        maxd["arm_c_target_df_max_rel"] = max(maxd["arm_c_target_df_max_rel"], abs(float(pm["target_rel_error"])))
                        check(float(pm["target_rel_error"]) <= TOL["arm_c_target_df_max_rel"], f"outer Arm C target rel {aid}/{tid}")
                        rel_alpha = abs(float(pm["alpha_actual"]) - float(om["alpha_actual"])) / max(float(om["alpha_actual"]), 1e-300)
                        maxd["alpha_normalized_max_rel"] = max(maxd["alpha_normalized_max_rel"], rel_alpha)
                        check(rel_alpha <= TOL["alpha_normalized_max_rel"], f"outer Arm C alpha rel {aid}/{tid}")
                        df_abs_c = abs(float(pm["achieved_df"]) - float(om["achieved_df"]))
                        maxd["achieved_df_max_abs"] = max(maxd["achieved_df_max_abs"], df_abs_c)
                        check(df_abs_c <= TOL["achieved_df_max_abs"], f"outer Arm C df {aid}/{tid}")
                    counts["outer_configurations_checked"] += 1
                    if arm == "C":
                        pass
                    # Compare params/state scaler/singular values for all arms.
                    maxd["scaler_mean_max_abs"] = max(maxd["scaler_mean_max_abs"], _max_abs(prod_state["feature_mean"], own_state["feature_mean"]))
                    maxd["scaler_scale_max_abs"] = max(maxd["scaler_scale_max_abs"], _max_abs(prod_state["feature_scale"], own_state["feature_scale"]))
                    maxd["singular_values_max_abs"] = max(maxd["singular_values_max_abs"], _max_abs(prod_state["singular_values"], own_state["singular_values"]))
                    maxd["coefficient_max_abs"] = max(maxd["coefficient_max_abs"], _max_abs(params["coef"], own_params["coef"]))
                    maxd["intercept_max_abs"] = max(maxd["intercept_max_abs"], _max_abs(params["intercept"], own_params["intercept"]))
                    if K is not None:
                        maxd["pca_explained_variance_ratio_max_abs"] = max(maxd["pca_explained_variance_ratio_max_abs"], _max_abs(prod_state["pca"]["explained_variance_ratio"], own_state["pca"]["explained_variance_ratio"]))
                        maxd["pca_component_max_abs"] = max(maxd["pca_component_max_abs"], _max_abs(prod_state["pca"]["components"], own_state["pca"]["components"]))
                        maxd["pca_mean_max_abs"] = max(maxd["pca_mean_max_abs"], _max_abs(prod_state["pca"]["pca_mean"], own_state["pca"]["pca_mean"]))
                    prod_arms_params[arm] = {"params": params, "own_params": own_params, "alpha_norm": alpha_norm, "own_alpha_norm": own_alpha_norm, "df": df_val, "own_df": own_df}
                    # Prediction parity for all outer-held scans.
                    for h_alias in held_aliases:
                        X_eval = features[h_alias][variant]
                        prod_pred = fit.predict_params(prod_state, params, X_eval)
                        own_pred = rp.rp_predict(own_state, own_params, X_eval)
                        d_abs = _max_abs(prod_pred, own_pred); d_rel = _max_rel(prod_pred, own_pred)
                        maxd["prediction_max_abs"] = max(maxd["prediction_max_abs"], d_abs)
                        maxd["prediction_max_rel"] = max(maxd["prediction_max_rel"], d_rel)
                        if K is not None:
                            maxd["pca_prediction_max_abs"] = max(maxd["pca_prediction_max_abs"], d_abs)
                        counts["prediction_objects_checked"] += 1
                        check(d_abs <= TOL["prediction_max_abs"] and d_rel <= TOL["prediction_max_rel"], f"prediction parity {aid}/{tid}/{arm}")
                    # Metric spot check (first held scan, Arm A, primary C1_ordered only).
                    if task_spec["task_id"] == "C1_ordered" and arm == "A":
                        h_alias = held_aliases[0]
                        if u not in ref_var_by_u:
                            joined_ref = np.concatenate([targets[a] for a in hold["fit_scans"]], axis=0)
                            ref_var_by_u[u] = joined_ref.var(axis=0, ddof=0)
                        joined_fit = np.concatenate([targets[slot_map[s]][int(seg_by_slot[s]["start"]):int(seg_by_slot[s]["end_exclusive"])] for s in alloc_slots], axis=0)
                        fit_var = joined_fit.var(axis=0, ddof=0)
                        pred_both = fit.predict_params(prod_state, params, features[h_alias][variant])
                        pm = fit.scan_metrics(pred_both, targets[h_alias], ref_var_by_u[u])
                        om, _ = rp.rp_metrics(pred_both, targets[h_alias], ref_var_by_u[u], fit_var)
                        mapping_keys = [("common_reference_nmse", "common_reference_nmse_roi_macro", "metric_common_reference_nmse_abs"),
                                        ("raw_mse", "raw_mse", "metric_raw_mse_abs"),
                                        ("pearson_r", "pearson_r_roi_macro", "metric_pearson_r_abs"),
                                        ("r2_eval", "r2_eval_roi_macro", "metric_r2_eval_abs"),
                                        ("bias", "bias", "metric_bias_abs"),
                                        ("prediction_variance", "prediction_variance", "metric_prediction_variance_abs"),
                                        ("target_variance", "target_variance", "metric_target_variance_abs")]
                        for ok, pk, dk in mapping_keys:
                            dd = abs(float(om[ok]) - float(pm[pk]))
                            maxd[dk] = max(maxd[dk], dd)
                            check(dd <= 1e-12, f"metric parity {aid}/{ok}")
                        counts["metric_spot_checks"] += 1
                # sklearn spot-check for C2_ordered primary Arm A/C and C2_ordered_pca K128 outer.
                if (tid == "C2_ordered" and arm in ("A", "C")) or (tid == "C2_ordered_pca" and K == 128):
                    sk_rank = K if tid == "C2_ordered_pca" else None
                    prep = _sk_prepare(Xo, features[held_aliases[0]][variant], sk_rank)
                    prod_state_arm = prod_state
                    # choose Arm A or Arm C parameters accordingly
                    if tid == "C2_ordered_pca":
                        chosen = prod_arms_params["A"]; chosen_own = chosen
                        p_alpha = chosen["alpha_norm"]; prod_p = chosen["params"]; own_p = chosen["own_params"]
                    elif arm == "A":
                        chosen = prod_arms_params["A"]
                        p_alpha = chosen["alpha_norm"]; prod_p = chosen["params"]; own_p = chosen["own_params"]
                    else:
                        chosen = prod_arms_params["C"]
                        p_alpha = chosen["alpha_norm"]; prod_p = chosen["params"]; own_p = chosen["own_params"]
                    sk = _sk_ridge(prep, Yo, p_alpha)
                    maxd["sklearn_coef_max_abs"] = max(maxd["sklearn_coef_max_abs"], _max_abs(prod_p["coef"], sk["coef"]), _max_abs(own_p["coef"], sk["coef"]))
                    maxd["sklearn_intercept_max_abs"] = max(maxd["sklearn_intercept_max_abs"], _max_abs(prod_p["intercept"], sk["intercept"]), _max_abs(own_p["intercept"], sk["intercept"]))
                    prod_pred = fit.predict_params(prod_state_arm, prod_p, features[held_aliases[0]][variant])
                    own_pred = rp.rp_predict(own_state, own_p, features[held_aliases[0]][variant])
                    maxd["sklearn_prediction_max_abs"] = max(maxd["sklearn_prediction_max_abs"], _max_abs(prod_pred, sk["pred"]), _max_abs(own_pred, sk["pred"]))
                    if sk_rank is not None and prep["explained"] is not None:
                        maxd["sklearn_pca_explained_max_abs"] = max(maxd["sklearn_pca_explained_max_abs"], _max_abs(prod_state_arm["pca"]["explained_variance_ratio"], prep["explained"]), _max_abs(own_state["pca"]["explained_variance_ratio"], prep["explained"]))
                    counts["sklearn_checks"] += 1
                # Check tolerance maxima after each task.
                check(maxd["scaler_mean_max_abs"] <= TOL["scaler_mean_max_abs"], "scaler mean tolerance")
                check(maxd["scaler_scale_max_abs"] <= TOL["scaler_scale_max_abs"], "scaler scale tolerance")
                check(maxd["coefficient_max_abs"] <= TOL["coefficient_max_abs"], "coefficient tolerance")
                check(maxd["intercept_max_abs"] <= TOL["intercept_max_abs"], "intercept tolerance")
                check(maxd["prediction_max_abs"] <= TOL["prediction_max_abs"] and maxd["prediction_max_rel"] <= TOL["prediction_max_rel"], "prediction tolerance")
                check(maxd["pca_explained_variance_ratio_max_abs"] <= TOL["pca_explained_variance_ratio_max_abs"], "PCA explained tolerance")
                check(maxd["pca_component_max_abs"] <= TOL["coefficient_max_abs"], "PCA components tolerance")
                check(maxd["pca_mean_max_abs"] <= TOL["scaler_mean_max_abs"], "PCA mean tolerance")
                check(maxd["pca_prediction_max_abs"] <= TOL["pca_prediction_max_abs"], "PCA prediction tolerance")
                check(maxd["sklearn_coef_max_abs"] <= TOL["coefficient_max_abs"], "sklearn coef tolerance")
                check(maxd["sklearn_intercept_max_abs"] <= TOL["intercept_max_abs"], "sklearn intercept tolerance")
                check(maxd["sklearn_prediction_max_abs"] <= TOL["prediction_max_abs"], "sklearn prediction tolerance")
                check(maxd["sklearn_pca_explained_max_abs"] <= TOL["pca_explained_variance_ratio_max_abs"], "sklearn PCA explained tolerance")
        print(f"pilot representative allocation complete: {aid}", flush=True)
    # Unique failures only, cap message length.
    failures_unique = list(dict.fromkeys(failures))
    check(counts["selected_allocations"] == 4 and counts["tasks_checked"] == 4 * len(TASK_SPECS), "pilot allocation/task count mismatch")
    check(counts["outer_configurations_checked"] == 4 * 48, f"pilot outer configurations count {counts['outer_configurations_checked']}")
    check(counts["inner_selection_calls_checked"] == 4 * 27, f"pilot inner selection call count {counts['inner_selection_calls_checked']}")
    check(counts["inner_fold_partitions_checked"] == 4 * 81, f"pilot inner fold count {counts['inner_fold_partitions_checked']}")
    check(counts["pca_outer_checks"] == 4 * 12, f"pilot PCA outer count {counts['pca_outer_checks']}")
    check(counts["arm_c_checks"] == 4 * (6 + 5 + 4), f"pilot Arm C count {counts['arm_c_checks']}")
    check(counts["selected_alpha_exact_matches"] == counts["selected_alpha_total"], "pilot selected alpha exact mismatch")
    check(counts["sklearn_checks"] > 0 and counts["metric_spot_checks"] == 4, "pilot sklearn/metric spot counts")
    passed = len(failures_unique) == 0
    decision = "FULL_PILOT_VERIFICATION_PASS" if passed else "FULL_PILOT_VERIFICATION_FAIL_STOP"
    wall = time.monotonic() - started
    storage = measure_private_storage(root)
    ledger = append_full_resource_event(root, {
        "phase": "full_pilot_verification", "job": "full_pilot_verify", "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "wall_seconds": float(wall), "allocated_cpu_core_hours": float(wall / 3600.0),
        "allocated_gpu_hours": 0.0, "success": bool(passed),
    })
    if not ledger["cumulative_cpu_core_hours_within_cap_24"]:
        failures_unique.append("cumulative CPU cap exceeded after pilot verification")
        passed = False; decision = "FULL_PILOT_VERIFICATION_FAIL_STOP"
    private_receipt = {
        "schema": "p6b1-full-pilot-verification-private-v1",
        "stage": "P6-B1", "phase": "representative_larger_budget_N6_N9_verification", "created_utc": _now(),
        "verification_passed": bool(passed), "decision": decision,
        "config_sha256": sha256_file(FULL_CONFIG_PATH),
        "full_preaccess_freeze_sha256": sha256_file(HERE / "P6B1_FULL_PREACCESS_FREEZE.json"),
        "cache_verification_receipt_sha256": sha256_file(cache_rcpt_path),
        "selected_allocation_ids_public_manifest": SELECTED_ALLOCATIONS,
        "coverage": {"budgets": [1440, 720], "n_participants": [6, 9], "tasks": len(TASK_SPECS),
                     "feature_variants": len(ALL_VARIANTS), "arms": ["A", "H", "C"], "pca_ranks": [64, 128],
                     "bridge_26ch": True, "representative_outer_fit_configurations": counts["outer_configurations_checked"],
                     "representative_inner_fold_partitions": counts["inner_fold_partitions_checked"]},
        "counts": counts, "tolerances": TOL, "max_differences": maxd,
        "failures": failures_unique[:100],
        "runtime": {"wall_seconds": float(wall), "process_cpu_seconds": float(time.process_time() - cpu_start),
                    "max_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                    "private_storage_current_full_root": storage},
        "resource_ledger_after": ledger,
        "development_access": False, "locked_test_access": False,
    }
    priv_out = root / "full" / "pilot_verification_private.json"
    if priv_out.exists():
        raise FullContractError("pilot verification private receipt already exists")
    write_json(priv_out, private_receipt, private=True)
    public_receipt = {
        "schema": "p6b1-full-pilot-verification-receipt-v1",
        "stage": "P6-B1", "phase": "representative_larger_budget_N6_N9_verification", "created_utc": _now(),
        "verification_passed": bool(passed), "decision": decision,
        "config_sha256": sha256_file(FULL_CONFIG_PATH),
        "full_preaccess_freeze_sha256": sha256_file(HERE / "P6B1_FULL_PREACCESS_FREEZE.json"),
        "cache_verification_receipt_sha256": sha256_file(cache_rcpt_path),
        "selected_allocation_ids_public_manifest": SELECTED_ALLOCATIONS,
        "coverage": private_receipt["coverage"],
        "counts": counts, "tolerances": TOL, "max_differences": maxd,
        "failures_count": len(failures_unique), "failures": failures_unique[:20],
        "resource_accounting": {
            "pilot_phase_cpu_core_hours": float(wall / 3600.0),
            "cumulative_cpu_core_hours_incl_smoke": float(ledger["cumulative_reported_cpu_core_hours"]),
            "cumulative_gpu_hours_incl_smoke": float(ledger["cumulative_reported_gpu_hours"]),
            "private_storage_apparent_bytes": int(storage["apparent_bytes"]),
            "caps": {"cpu_core_hours": 24.0, "gpu_hours_a6000": 6.0, "peak_private_storage_bytes": 40000000000},
            "within_caps": bool(ledger["cumulative_cpu_core_hours_within_cap_24"] and ledger["cumulative_gpu_hours_within_cap_6"] and storage["apparent_bytes"] <= 40000000000),
        },
        "public_safe_receipt": True,
    }
    pub_out = HERE / "P6B1_FULL_PILOT_VERIFICATION_RECEIPT.json"
    if pub_out.exists():
        raise FullContractError("public pilot verification receipt already exists")
    write_json(pub_out, public_receipt, private=False)
    report = f"""# P6-B1 Full Representative Pre-Scaling Verification Report

Status: **{'PASS' if passed else 'FAIL'} — decision `{decision}`**. Representative real-cache checks completed after independent full-cache verification and before scaling the 20,736-fit full matrix. Scope: four representative allocations spanning B1440/B720 and N6/N9 (`{', '.join(SELECTED_ALLOCATIONS)}`), all 21 tasks / {len(ALL_VARIANTS)} feature variants / Arms A,H,C / PCA64 & PCA128 / 26ch bridge. Coverage: {counts['tasks_checked']} task-allocation configurations, {counts['inner_selection_calls_checked']} outer-task inner-selection calls covering {counts['inner_fold_partitions_checked']} inner fold partitions, {counts['outer_configurations_checked']} outer fit configurations (including Arm A/H/C and PCA ranks), {counts['prediction_objects_checked']} prediction objects, {counts['pca_outer_checks']} PCA outer checks, {counts['arm_c_checks']} Arm C fixed-df checks, {counts['sklearn_checks']} sklearn spot-checks, {counts['metric_spot_checks']} scan-metric parity spot-checks. All selected alphas matched exactly (`{counts['selected_alpha_exact_matches']}/{counts['selected_alpha_total']}`).

## Worst-case production-vs-independent-replay parity

- scaler mean / scale max abs: `{maxd['scaler_mean_max_abs']:.3g}` / `{maxd['scaler_scale_max_abs']:.3g}` (tolerances 1e-10 / 1e-10).
- singular values max abs: `{maxd['singular_values_max_abs']:.3g}`; coefficients `{maxd['coefficient_max_abs']:.3g}` (≤1e-6); intercepts `{maxd['intercept_max_abs']:.3g}` (≤1e-8).
- prediction max abs / rel: `{maxd['prediction_max_abs']:.3g}` / `{maxd['prediction_max_rel']:.3g}` (≤1e-5 / 1e-5).
- selection curves max abs: `{maxd['selection_curve_max_abs']:.3g}` (≤1e-6); achieved df max abs `{maxd['achieved_df_max_abs']:.3g}` (≤1e-8).
- Arm C fixed-df target rel max `{maxd['arm_c_target_df_max_rel']:.3g}` (≤1e-6); alpha normalized rel max `{maxd['alpha_normalized_max_rel']:.3g}` (≤1e-7); inner fixed-df target rel max `{maxd['inner_fixed_df_target_rel_max']:.3g}`, inner alpha rel max `{maxd['inner_fixed_df_alpha_norm_rel_max']:.3g}`, inner achieved df abs max `{maxd['inner_fixed_df_achieved_df_max_abs']:.3g}`.
- PCA explained variance ratio max abs `{maxd['pca_explained_variance_ratio_max_abs']:.3g}` (≤1e-10); components `{maxd['pca_component_max_abs']:.3g}` (≤1e-6); PCA mean `{maxd['pca_mean_max_abs']:.3g}` (≤1e-10); PCA prediction `{maxd['pca_prediction_max_abs']:.3g}` (≤1e-5).
- sklearn outer spot-checks: coef max abs `{maxd['sklearn_coef_max_abs']:.3g}` (≤1e-6), intercept `{maxd['sklearn_intercept_max_abs']:.3g}` (≤1e-8), prediction `{maxd['sklearn_prediction_max_abs']:.3g}` (≤1e-5), PCA explained `{maxd['sklearn_pca_explained_max_abs']:.3g}` (≤1e-10).
- scan-metric parity max abs: common-reference NMSE `{maxd['metric_common_reference_nmse_abs']:.3g}`, raw MSE `{maxd['metric_raw_mse_abs']:.3g}`, Pearson r `{maxd['metric_pearson_r_abs']:.3g}`, R² `{maxd['metric_r2_eval_abs']:.3g}`, bias `{maxd['metric_bias_abs']:.3g}`, prediction variance `{maxd['metric_prediction_variance_abs']:.3g}`, target variance `{maxd['metric_target_variance_abs']:.3g}` (all ≤1e-12).

## Resource and continuation

- Pilot phase CPU `{wall / 3600.0:.4f}` allocated core-h; cumulative incl smoke `{ledger['cumulative_reported_cpu_core_hours']:.4f}` CPU core-h / `{ledger['cumulative_reported_gpu_hours']:.4f}` GPU-h; private storage `{storage['apparent_bytes']:,}` B; within caps: `{public_receipt['resource_accounting']['within_caps']}`.
- Failures: {len(failures_unique)}. Full production scaling is permitted only if this pilot PASS receipt and full cache verification PASS receipt remain fresh; no methodology changes.
"""
    (HERE / "P6B1_FULL_PILOT_VERIFICATION_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps({"status": "PASS" if passed else "FAIL", "decision": decision,
                      "failures": len(failures_unique), "wall_seconds": round(float(wall), 3),
                      "cumulative_cpu_core_hours": round(float(ledger["cumulative_reported_cpu_core_hours"]), 4)}, sort_keys=True))
    if failures_unique:
        for f in failures_unique[:40]:
            print("FAIL:", f)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
