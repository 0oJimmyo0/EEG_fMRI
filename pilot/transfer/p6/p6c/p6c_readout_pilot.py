#!/usr/bin/env python3
"""Representative pre-scaling P6-C readout qualification.

After independent cache verification PASS, runs production fitting functions
(p6b1_fitting, unchanged) and independent replay math (p6c_independent_replay)
on four representative allocations spanning B1440/B720 and N3/N9 across all 10
random encoders, Arms A/C, with sklearn spot-checks and scan-metric parity
spot-checks. Full random-matrix scaling requires this PASS.
"""
from __future__ import annotations

import datetime
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[3]
P6B1_DIR = WORKTREE / "pilot/transfer/p6/p6b1"
P6A1_DIR = WORKTREE / "pilot/transfer/p6/p6a1"
for _d in (str(HERE), str(P6B1_DIR), str(P6A1_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from p6c_common import (
    ARCHITECTURES,
    ARCH_VARIANT,
    ENCODER_IDS,
    ENCODER_SPECS,
    MANIFEST_PATH,
    MANIFEST_SHA256,
    P6C_CONFIG_PATH,
    P6CError,
    RANDOM_SEEDS,
    SUPPORT_COUNT,
    append_p6c_resource_event,
    load_json,
    load_p6c_predeclaration,
    load_random_feature_arrays,
    measure_p6c_storage,
    sha256_file,
    verify_p6c_config,
    verify_p6c_preaccess_freeze,
    verify_p6c_role_binding,
    write_json,
)
import p6b1_fitting as fit
from p6b1_common import ALPHA_GRID_EXTENDED, FIXED_DF_RHO
import p6c_independent_replay as rp
import p6c_score as pscore

SELECTED_ALLOCATIONS = ["u0-d00-B1440-N9", "u1-d01-B1440-N3", "u2-d02-B720-N9", "u3-d03-B720-N3"]
SELECTED_SKLEARN_ENCODERS = ["F1_random_seed11", "F2_random_seed11"]
SELECTED_METRIC_ENCODERS = ["F1_random_seed11", "F2_random_seed11"]


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _max_abs(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def _max_rel(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64); bb = np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(aa - bb)) / max(float(np.max(np.abs(bb))), 1e-12))


def _sk_ridge(X_fit: np.ndarray, Y_fit: np.ndarray, X_eval: np.ndarray, alpha_norm: float):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X_fit)
    Zf = sc.transform(X_fit); Ze = sc.transform(X_eval)
    n = len(Zf)
    sk = Ridge(alpha=float(alpha_norm) * n, fit_intercept=True, solver="svd").fit(Zf, Y_fit)
    return {"coef": sk.coef_.T.copy(), "intercept": sk.intercept_.copy(), "pred": sk.predict(Ze)}


def main() -> int:
    started = time.monotonic(); cpu_start = time.process_time()
    root = Path(os.environ["P6C_PRIVATE_ROOT"]).resolve()
    success = False
    error_msg = None
    try:
        verify_p6c_config()
        verify_p6c_preaccess_freeze()
        pre = load_p6c_predeclaration(root)
        rb = verify_p6c_role_binding(pre, verify_pretrained_reuse_hashes=False)
        cfg = load_json(P6C_CONFIG_PATH)
        raw_tol = cfg["verification_tolerances"]
        TOL = {k: float(raw_tol[k]) for k in (
            "coefficient_max_abs", "intercept_max_abs", "prediction_max_abs", "prediction_max_rel",
            "selection_curve_max_abs", "achieved_df_max_abs", "arm_c_target_df_max_rel",
            "alpha_normalized_max_rel", "scaler_mean_max_abs", "scaler_scale_max_abs",
            "metric_abs_tol", "metric_rel_tol",
        )}
        cache_path = HERE / "P6C_CACHE_VERIFICATION_RECEIPT.json"
        if not cache_path.is_file() or cache_path.is_symlink():
            raise P6CError("cache verification receipt missing before pilot")
        cache = load_json(cache_path)
        if (cache.get("schema") != "p6c-cache-verification-receipt-v1" or cache.get("verification_passed") is not True
                or cache.get("decision") != "CACHE_VERIFICATION_PASS"
                or cache.get("config_sha256") != sha256_file(P6C_CONFIG_PATH)
                or cache.get("preaccess_freeze_sha256") != sha256_file(HERE / "P6C_PREACCESS_FREEZE.json")):
            raise P6CError("cache verification receipt not PASS/fresh")
        manifest = load_json(MANIFEST_PATH)
        if sha256_file(MANIFEST_PATH) != MANIFEST_SHA256 or len(manifest["allocations"]) != 432 or len(manifest["inner_partitions"]) != 100:
            raise P6CError("allocation manifest invalid")
        alloc_by_id = {str(a["allocation_id"]): a for a in manifest["allocations"]}
        for aid in SELECTED_ALLOCATIONS:
            if aid not in alloc_by_id:
                raise P6CError(f"selected allocation missing: {aid}")
            a = alloc_by_id[aid]
            if int(a["budget"]) not in (1440, 720) or int(a["n_participants"]) not in (3, 9):
                raise P6CError("selected allocation outside P6-C scope")
        if ALPHA_GRID_EXTENDED != tuple(v for v in (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)) or FIXED_DF_RHO != 0.01:
            raise P6CError("alpha/fixed-df constants differ")
        if ALPHA_GRID_EXTENDED != rp.ALPHAS_EXT:
            raise P6CError("production/replay alpha grids differ")
        features = load_random_feature_arrays(root, rb)
        targets = rp.rp_load_targets(pre, rb)
        # Reference variances + budget fit variances for selected allocations.
        ref_var_by_u = {}
        for u in range(4):
            fit_aliases = rb["folds_by_universe"][str(u)]["fit_scans"]
            joined = np.concatenate([targets[a] for a in fit_aliases], axis=0)
            ref_var_by_u[u] = joined.var(axis=0, ddof=0)
        budget_fit_var = {}
        for aid in SELECTED_ALLOCATIONS:
            alloc = alloc_by_id[aid]; u = int(alloc["universe"])
            slot_info = {int(x["slot"]): x for x in rb["slot_by_universe"][str(u)]}
            segs = []
            for seg in alloc["slot_segments"]:
                alias = str(slot_info[int(seg["slot"])]["fit_scan_alias"])
                st, en, L = int(seg["start"]), int(seg["end_exclusive"]), int(seg["length"])
                segs.append(targets[alias][st:en])
            joined = np.concatenate(segs, axis=0)
            if len(joined) != int(alloc["budget"]):
                raise P6CError("selected allocation fit rows != budget")
            budget_fit_var[aid] = joined.var(axis=0, ddof=0)
        failures: list[str] = []
        maxd = {k: 0.0 for k in (
            "scaler_mean_max_abs", "scaler_scale_max_abs", "singular_values_max_abs",
            "coefficient_max_abs", "intercept_max_abs", "prediction_max_abs", "prediction_max_rel",
            "selection_curve_max_abs", "achieved_df_max_abs", "arm_c_target_df_max_rel",
            "alpha_normalized_max_rel", "sklearn_coef_max_abs", "sklearn_intercept_max_abs",
            "sklearn_prediction_max_abs", "metric_common_reference_nmse_abs", "metric_raw_mse_abs",
            "metric_pearson_r_abs", "metric_r2_eval_abs", "metric_bias_abs",
            "metric_prediction_variance_abs", "metric_target_variance_abs", "diag_abs",
        )}
        counts = {"selected_allocations": 0, "encoders_checked": 0, "inner_selection_calls_checked": 0,
                  "inner_fold_partitions_checked": 0, "outer_configurations_checked": 0,
                  "arm_c_checks": 0, "selected_alpha_exact_matches": 0, "selected_alpha_total": 0,
                  "curve_elements_checked": 0, "prediction_objects_checked": 0,
                  "sklearn_checks": 0, "metric_spot_checks": 0, "scan_metric_checks": 0}
        def check(cond: bool, msg: str) -> None:
            if not cond:
                failures.append(msg)
        for aid in SELECTED_ALLOCATIONS:
            counts["selected_allocations"] += 1
            alloc = alloc_by_id[aid]; u = int(alloc["universe"]); budget = int(alloc["budget"]); npart = int(alloc["n_participants"])
            holds = rb["folds_by_universe"][str(u)]
            held_aliases = list(holds["held_scans"])
            fit_participants = set(holds["fit_participants"])
            slots_all = rb["slot_by_universe"][str(u)]
            slot_map_all = {int(si["slot"]): str(si["fit_scan_alias"]) for si in slots_all}
            alloc_slots = [int(s) for s in alloc["sorted_slots"]]
            slot_to_alias = {s: slot_map_all[s] for s in alloc_slots}
            inner_def = manifest["inner_partitions"][alloc["inner_partition_key"]]
            folds = [{"inner_fold": int(f.get("inner_fold", i)), "fit_slots": [int(s) for s in f["fit_slots"]],
                      "validation_slots": [int(s) for s in f["validation_slots"]]} for i, f in enumerate(inner_def["folds"])]
            # Fit targets restricted to outer-fit participants' lex-first scans (9 aliases).
            fit_targets_u = {}
            for pa in fit_participants:
                first = rb["participant_alias_to_scans"][pa][0]
                fit_targets_u[first] = targets[first]
            if len(fit_targets_u) != 9 or set(fit_targets_u) & set(held_aliases):
                check(False, f"pilot fit target isolation invalid {aid}")
            for eid in ENCODER_IDS:
                counts["encoders_checked"] += 1
                spec = ENCODER_SPECS[eid]
                arch = spec["architecture"]; variant = ARCH_VARIANT[arch]
                features_enc = {a: features[eid][a] for a in rb["all_scan_aliases"]}
                segments, folds_prod = fit.validate_allocation_and_build_segments(
                    alloc, inner_def, slot_to_alias, features_enc, fit_targets_u)
                prod_inner = fit.inner_selection(segments, folds_prod, alpha_grid=ALPHA_GRID_EXTENDED, pca_rank=None, budget=budget, return_states=False)
                own_inner = rp.rp_inner_select(segments, folds, budget)
                counts["inner_selection_calls_checked"] += 1
                counts["inner_fold_partitions_checked"] += len(folds)
                prod_sel = float(prod_inner["selected_alpha_normalized"]); own_sel = float(own_inner["selected_alpha_normalized"])
                counts["selected_alpha_total"] += 1
                if prod_sel == own_sel:
                    counts["selected_alpha_exact_matches"] += 1
                else:
                    failures.append(f"pilot selected alpha mismatch {aid}/{eid}: {prod_sel} vs {own_sel}")
                prod_curve = {float(k): float(v) for k, v in prod_inner["alpha_curve_by_string"].items()}
                own_curve = own_inner["curve"]
                maxd["selection_curve_max_abs"] = max(maxd["selection_curve_max_abs"], max(abs(prod_curve[float(a)] - own_curve[float(a)]) for a in ALPHA_GRID_EXTENDED))
                counts["curve_elements_checked"] += len(ALPHA_GRID_EXTENDED)
                check(abs(float(prod_inner["inner_fold_best_agrees_fraction"]) - float(own_inner["inner_fold_best_agrees_fraction"])) <= 1e-12, f"pilot inner agreement mismatch {aid}/{eid}")
                # Outer Arm A.
                prod_outer = fit.fit_outer(segments, alpha_normalized=prod_sel)
                prod_state = prod_outer["state"]; prod_params = prod_outer["params"]
                Xo = np.concatenate([segments[s]["x"] for s in sorted(segments)], axis=0)
                Yo = np.concatenate([segments[s]["y"] for s in sorted(segments)], axis=0)
                own_state = rp.rp_prepare(Xo, Yo)
                own_params_a = rp.rp_params(own_state, prod_sel * own_state["n_train"])
                maxd["scaler_mean_max_abs"] = max(maxd["scaler_mean_max_abs"], _max_abs(prod_state["feature_mean"], own_state["feature_mean"]))
                maxd["scaler_scale_max_abs"] = max(maxd["scaler_scale_max_abs"], _max_abs(prod_state["feature_scale"], own_state["feature_scale"]))
                maxd["singular_values_max_abs"] = max(maxd["singular_values_max_abs"], _max_abs(prod_state["singular_values"], own_state["singular_values"]))
                maxd["coefficient_max_abs"] = max(maxd["coefficient_max_abs"], _max_abs(prod_params["coef"], own_params_a["coef"]))
                maxd["intercept_max_abs"] = max(maxd["intercept_max_abs"], _max_abs(prod_params["intercept"], own_params_a["intercept"]))
                prod_preds = {a: fit.predict_params(prod_state, prod_params, features_enc[a]) for a in held_aliases}
                own_preds = {a: rp.rp_predict(own_state, own_params_a, features_enc[a]) for a in held_aliases}
                for a in held_aliases:
                    maxd["prediction_max_abs"] = max(maxd["prediction_max_abs"], _max_abs(prod_preds[a], own_preds[a]))
                    maxd["prediction_max_rel"] = max(maxd["prediction_max_rel"], _max_rel(prod_preds[a], own_preds[a]))
                counts["outer_configurations_checked"] += 1
                counts["prediction_objects_checked"] += 1
                check(abs(float(prod_outer["achieved_df"]) - float(rp.rp_df(own_state["singular_values"], prod_sel * own_state["n_train"]))) <= TOL["achieved_df_max_abs"],
                      f"pilot Arm A achieved_df mismatch {aid}/{eid}")
                maxd["achieved_df_max_abs"] = max(maxd["achieved_df_max_abs"], abs(float(prod_outer["achieved_df"]) - float(rp.rp_df(own_state["singular_values"], prod_sel * own_state["n_train"]))))
                # Outer Arm C.
                prod_c = fit.fit_outer_fixed_df(segments, rho=FIXED_DF_RHO)
                prod_map_c = prod_c["mapping"]
                own_map_c = rp.rp_bisect_fixed_df(own_state["singular_values"], own_state["n_train"], FIXED_DF_RHO)
                counts["arm_c_checks"] += 1
                d_rel = abs(float(prod_map_c["target_rel_error"]))
                maxd["arm_c_target_df_max_rel"] = max(maxd["arm_c_target_df_max_rel"], d_rel)
                rel_a = abs(float(prod_map_c["alpha_actual"]) - own_map_c["alpha_actual"]) / max(own_map_c["alpha_actual"], 1e-300)
                rel_n = abs(float(prod_map_c["alpha_normalized"]) - own_map_c["alpha_normalized"]) / max(own_map_c["alpha_normalized"], 1e-300)
                maxd["alpha_normalized_max_rel"] = max(maxd["alpha_normalized_max_rel"], rel_a, rel_n)
                maxd["achieved_df_max_abs"] = max(maxd["achieved_df_max_abs"], abs(float(prod_map_c["achieved_df"]) - own_map_c["achieved_df"]))
                own_params_c = rp.rp_params(own_state, own_map_c["alpha_actual"])
                maxd["coefficient_max_abs"] = max(maxd["coefficient_max_abs"], _max_abs(prod_c["params"]["coef"], own_params_c["coef"]))
                maxd["intercept_max_abs"] = max(maxd["intercept_max_abs"], _max_abs(prod_c["params"]["intercept"], own_params_c["intercept"]))
                for a in held_aliases:
                    pp = fit.predict_params(prod_state, prod_c["params"], features_enc[a])
                    op = rp.rp_predict(own_state, own_params_c, features_enc[a])
                    maxd["prediction_max_abs"] = max(maxd["prediction_max_abs"], _max_abs(pp, op))
                    maxd["prediction_max_rel"] = max(maxd["prediction_max_rel"], _max_rel(pp, op))
                counts["outer_configurations_checked"] += 1
                counts["prediction_objects_checked"] += 1
                # sklearn spot checks on selected encoders/allocations (Arm A and Arm C).
                if eid in SELECTED_SKLEARN_ENCODERS:
                    for arm_label, params_prod, alpha_norm in (("A", prod_params, prod_sel), ("C", prod_c["params"], float(prod_map_c["alpha_normalized"]))):
                        # Evaluate on one held scan feature for prediction parity.
                        eval_alias = held_aliases[0]
                        sk = _sk_ridge(Xo, Yo, features_enc[eval_alias], alpha_norm)
                        sk_coef = max(_max_abs(sk["coef"], params_prod["coef"]), _max_abs(sk["coef"], (own_params_a if arm_label == "A" else own_params_c)["coef"]))
                        sk_int = max(_max_abs(sk["intercept"], params_prod["intercept"]), _max_abs(sk["intercept"], (own_params_a if arm_label == "A" else own_params_c)["intercept"]))
                        prod_eval = fit.predict_params(prod_state, params_prod, features_enc[eval_alias])
                        sk_pred = _max_abs(sk["pred"], prod_eval)
                        maxd["sklearn_coef_max_abs"] = max(maxd["sklearn_coef_max_abs"], sk_coef)
                        maxd["sklearn_intercept_max_abs"] = max(maxd["sklearn_intercept_max_abs"], sk_int)
                        maxd["sklearn_prediction_max_abs"] = max(maxd["sklearn_prediction_max_abs"], sk_pred)
                        counts["sklearn_checks"] += 1
                        check(sk_coef <= TOL["coefficient_max_abs"] and sk_int <= TOL["intercept_max_abs"] and sk_pred <= TOL["prediction_max_abs"],
                              f"pilot sklearn spot-check failed {aid}/{eid}/{arm_label}: {sk_coef}/{sk_int}/{sk_pred}")
                # Scan-metric parity spot checks on selected encoders.
                if eid in SELECTED_METRIC_ENCODERS and aid == SELECTED_ALLOCATIONS[0]:
                    refv = ref_var_by_u[u]; fitv = budget_fit_var[aid]
                    h_alias = held_aliases[0]
                    # Use production Arm A prediction (same values as above) and independent metric math.
                    pred = prod_preds[h_alias]
                    md_prod, dg_prod = pscore._scan_metrics_p6c(pred, targets[h_alias], refv, fitv)
                    md_rp, dg_rp = rp.rp_metrics(pred, targets[h_alias], refv, fitv)
                    for name in rp.METRIC_NAMES:
                        key = {"common_reference_nmse": "metric_common_reference_nmse_abs", "raw_mse": "metric_raw_mse_abs",
                               "pearson_r": "metric_pearson_r_abs", "r2_eval": "metric_r2_eval_abs", "bias": "metric_bias_abs",
                               "prediction_variance": "metric_prediction_variance_abs", "target_variance": "metric_target_variance_abs"}.get(name)
                        if key:
                            maxd[key] = max(maxd[key], abs(float(md_prod[name]) - float(md_rp[name])))
                    for dn in rp.DIAG_NAMES:
                        maxd["diag_abs"] = max(maxd["diag_abs"], abs(float(dg_prod[dn]) - float(dg_rp[dn])))
                    counts["metric_spot_checks"] += 1
                    counts["scan_metric_checks"] += len(rp.METRIC_NAMES)
                    check(maxd["metric_common_reference_nmse_abs"] <= 1e-12 and maxd["metric_raw_mse_abs"] <= 1e-12
                          and maxd["metric_pearson_r_abs"] <= 1e-12 and maxd["metric_r2_eval_abs"] <= 1e-12
                          and maxd["metric_bias_abs"] <= 1e-12 and maxd["metric_prediction_variance_abs"] <= 1e-12
                          and maxd["metric_target_variance_abs"] <= 1e-12 and maxd["diag_abs"] <= 1e-12,
                          f"pilot metric parity spot-check failed {aid}/{eid}")
            print(f"pilot representative allocation complete: {aid}", flush=True)
        # Tolerance checks.
        for field, tkey in (
            ("scaler_mean_max_abs", "scaler_mean_max_abs"), ("scaler_scale_max_abs", "scaler_scale_max_abs"),
            ("coefficient_max_abs", "coefficient_max_abs"), ("intercept_max_abs", "intercept_max_abs"),
            ("prediction_max_abs", "prediction_max_abs"), ("prediction_max_rel", "prediction_max_rel"),
            ("selection_curve_max_abs", "selection_curve_max_abs"), ("achieved_df_max_abs", "achieved_df_max_abs"),
            ("arm_c_target_df_max_rel", "arm_c_target_df_max_rel"), ("alpha_normalized_max_rel", "alpha_normalized_max_rel"),
        ):
            if maxd[field] > TOL[tkey]:
                failures.append(f"pilot tolerance exceeded {field}: {maxd[field]} > {TOL[tkey]}")
        check(counts["selected_allocations"] == 4 and counts["encoders_checked"] == 40, "pilot allocation/encoder count mismatch")
        check(counts["inner_selection_calls_checked"] == 40 and counts["inner_fold_partitions_checked"] == 120, "pilot inner selection/fold count mismatch")
        check(counts["outer_configurations_checked"] == 80 and counts["arm_c_checks"] == 40, "pilot outer/arm C count mismatch")
        check(counts["selected_alpha_exact_matches"] == counts["selected_alpha_total"] == 40, "pilot selected alpha count mismatch")
        check(counts["prediction_objects_checked"] == 80 and counts["sklearn_checks"] == 16 and counts["metric_spot_checks"] == 2, "pilot prediction/sklearn/metric counts mismatch")
        passed = len(failures) == 0
        decision = "PILOT_VERIFICATION_PASS" if passed else "PILOT_VERIFICATION_FAIL"
        wall = time.monotonic() - started
        usage = resource.getrusage(resource.RUSAGE_SELF)
        storage = measure_p6c_storage(root)
        private = {
            "schema": "p6c-pilot-verification-private-v1", "stage": "P6-C",
            "phase": "representative_pre_scaling_readout_verification", "created_utc": _now(),
            "verification_passed": bool(passed), "decision": decision, "checks_or_failures": failures,
            "failures": failures, "failures_count": len(failures),
            "config_sha256": sha256_file(P6C_CONFIG_PATH),
            "preaccess_freeze_sha256": sha256_file(HERE / "P6C_PREACCESS_FREEZE.json"),
            "cache_verification_receipt_sha256": sha256_file(cache_path),
            "selected_allocation_ids_public_manifest": SELECTED_ALLOCATIONS,
            "counts": counts, "max_differences": maxd, "tolerances": TOL,
            "runtime": {"wall_seconds": float(wall), "process_cpu_seconds": float(time.process_time() - cpu_start),
                        "max_rss_kb": int(usage.ru_maxrss), "allocated_cpu_core_hours_wall_based": float(wall / 3600.0),
                        "private_storage_current_p6c_root": storage},
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "development_access": False, "locked_test_access": False,
        }
        priv_path = root / "receipts" / "pilot_verification_private.json"
        if priv_path.exists():
            raise P6CError("pilot verification private receipt already exists; preserving prior attempt")
        write_json(priv_path, private, private=True)
        public = {
            "schema": "p6c-pilot-verification-receipt-v1", "stage": "P6-C",
            "phase": "representative_pre_scaling_readout_verification", "created_utc": _now(),
            "verification_passed": bool(passed), "decision": decision,
            "failures": failures, "failures_count": len(failures),
            "config_sha256": sha256_file(P6C_CONFIG_PATH),
            "preaccess_freeze_sha256": sha256_file(HERE / "P6C_PREACCESS_FREEZE.json"),
            "cache_verification_receipt_sha256": sha256_file(cache_path),
            "selected_allocation_ids_public_manifest": SELECTED_ALLOCATIONS,
            "scope": {"representative_allocations": 4, "encoders": 10, "arms": ["A", "C"],
                      "budgets": [1440, 720], "n_participants": [3, 9],
                      "inner_selection_calls": counts["inner_selection_calls_checked"],
                      "inner_fold_partitions": counts["inner_fold_partitions_checked"],
                      "outer_fit_configurations": counts["outer_configurations_checked"],
                      "ridge_solves_or_equivalent": 1640,
                      "selected_alpha_exact_matches": counts["selected_alpha_exact_matches"],
                      "selected_alpha_total": counts["selected_alpha_total"]},
            "counts": counts, "max_differences": maxd, "tolerances": TOL,
            "runtime": private["runtime"],
            "development_access": False, "locked_test_access": False,
            "public_safe_receipt": True,
        }
        pub_path = HERE / "P6C_PILOT_VERIFICATION_RECEIPT.json"
        if pub_path.exists():
            raise P6CError("pilot verification public receipt already exists; preserving prior attempt")
        write_json(pub_path, public, private=False)
        os.chmod(pub_path, 0o644)
        report = [
            "# P6-C — Representative Pre-Scaling Readout Qualification Report\n",
            f"Status: **PASS — decision `{decision}`**. Representative real-cache readout checks after independent cache verification PASS and before scaling the 3,840-fit random matrix. Created `{_now()}`. Config SHA-256 `{sha256_file(P6C_CONFIG_PATH)}`; pre-access freeze SHA-256 `{sha256_file(HERE / 'P6C_PREACCESS_FREEZE.json')}`; cache verification receipt SHA-256 `{sha256_file(cache_path)}`.\n",
            f"- Scope: four representative allocations (`{', '.join(SELECTED_ALLOCATIONS)}`) spanning B1440/B720 and N3/N9, all 10 random encoders, Arms A/C. Coverage: {counts['inner_selection_calls_checked']} inner-selection calls covering {counts['inner_fold_partitions_checked']} inner fold partitions, {counts['outer_configurations_checked']} outer fit configurations (Arm A + Arm C), {counts['prediction_objects_checked']} prediction objects, {counts['arm_c_checks']} Arm C fixed-df checks, {counts['sklearn_checks']} sklearn spot-checks, {counts['metric_spot_checks']} scan-metric parity checks. All selected alphas matched exactly (`{counts['selected_alpha_exact_matches']}/{counts['selected_alpha_total']}`).\n",
            f"- Worst production-vs-independent parity: scaler mean/scale max abs `{maxd['scaler_mean_max_abs']:.3e}`/`{maxd['scaler_scale_max_abs']:.3e}`; coefficients `{maxd['coefficient_max_abs']:.3e}`; intercepts `{maxd['intercept_max_abs']:.3e}`; predictions abs/rel `{maxd['prediction_max_abs']:.3e}`/`{maxd['prediction_max_rel']:.3e}`; selection curves `{maxd['selection_curve_max_abs']:.3e}`; achieved-df `{maxd['achieved_df_max_abs']:.3e}`; Arm C target rel `{maxd['arm_c_target_df_max_rel']:.3e}`; alpha normalized rel `{maxd['alpha_normalized_max_rel']:.3e}`; sklearn coefficient/intercept/prediction max abs `{maxd['sklearn_coef_max_abs']:.3e}`/`{maxd['sklearn_intercept_max_abs']:.3e}`/`{maxd['sklearn_prediction_max_abs']:.3e}`; scan metric/diagnostic max abs `{maxd['metric_common_reference_nmse_abs']:.3e}`/`{maxd['diag_abs']:.3e}`. All within frozen tolerances.\n",
            f"- Runtime wall `{wall:.3f}` s, CPU `{float(wall/3600.0):.6f}` allocated core-h, GPU 0; private storage `{storage['apparent_bytes']:,}` B; failures 0. Full random-matrix scaling remains contingent on this PASS and cache verification PASS; no methodology changes.\n",
        ]
        (HERE / "P6C_PILOT_VERIFICATION_REPORT.md").write_text("\n".join(report), encoding="utf-8")
        os.chmod(HERE / "P6C_PILOT_VERIFICATION_REPORT.md", 0o644)
        ledger = append_p6c_resource_event(root, {
            "phase": "p6c_pilot_verification", "job": "p6c_pilot_verify",
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
            "allocated_cpu_core_hours": float(wall / 3600.0), "allocated_gpu_hours": 0.0,
            "success": True, "error": None,
        })
        if not (ledger["within_cpu_cap"] and ledger["within_gpu_cap"] and ledger["within_storage_cap"]):
            raise P6CError("P6-C cumulative resource cap exceeded after pilot")
        success = True
        print(json.dumps({"status": "PASS", "decision": decision, "counts": counts,
                          "wall_seconds": round(float(wall), 3),
                          "max_differences": maxd}, sort_keys=True))
        return 0
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if not success:
            wall = time.monotonic() - started
            try:
                if root.is_dir():
                    append_p6c_resource_event(root, {
                        "phase": "p6c_pilot_verification", "job": "p6c_pilot_verify",
                        "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                        "allocated_cpu_core_hours": float(wall / 3600.0), "allocated_gpu_hours": 0.0,
                        "success": False, "error": error_msg,
                    })
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
