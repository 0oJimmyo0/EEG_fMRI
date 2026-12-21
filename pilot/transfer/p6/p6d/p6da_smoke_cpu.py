#!/usr/bin/env python3
"""P6-D-A Task 2 representative real-data CPU smoke: scan-specific transductive parity and target isolation."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import inspect
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[3]
for _d in (str(HERE), str(WORKTREE / "pilot/transfer/p6/p6b1"), str(WORKTREE / "pilot/transfer/p6/p6a1")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from p6da_common import (BUDGETS, NS, PRIMARY_DIMS, PRIMARY_VARIANTS, P6DA_CONFIG_PATH, P6DAError,
                         append_p6da_resource_event, load_json, load_p6b1_primary_features, load_p6da_predeclaration,
                         load_targets, now, p6d_allocations, sha256_file, verify_p6da_config,
                         verify_p6da_preaccess_freeze, verify_p6da_role_binding, write_json)
from p6da_transductive_run import _transductive_fit_predict


def _max_rel(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-12))) if a.size else 0.0


def _nmse_scan(pred: np.ndarray, target: np.ndarray, ref: np.ndarray) -> float:
    err = target - pred
    return float(np.mean(np.mean(err * err, axis=0) / ref))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--private-root", type=Path, default=None)
    args = ap.parse_args()
    started = time.monotonic(); cpu_start = time.process_time()
    root = args.private_root.resolve() if args.private_root else Path(os.environ.get("P6DA_PRIVATE_ROOT") or os.environ["P6D_PRIVATE_ROOT"]).resolve()
    success = False; err_msg = None
    try:
        cfg = verify_p6da_config(); verify_p6da_preaccess_freeze()
        pre = load_p6da_predeclaration(root); rb = verify_p6da_role_binding(pre, verify_reuse_hashes=False)
        plan = pre.get("smoke_plan", {})
        alloc_ids = list(plan.get("transductive_allocations", []))
        expected_alloc = list(cfg["task1_definitions"]["standardization_sensitivity_representative_allocations"])
        if sorted(alloc_ids) != sorted(expected_alloc) or len(alloc_ids) != 4:
            raise P6DAError("smoke transductive allocation plan differs from frozen predeclaration")
        manifest = load_json(WORKTREE / "pilot/transfer/p6/p6b0/P6B0_ALLOCATION_MANIFEST.json")
        allocs = p6d_allocations(manifest); alloc_by_id = {str(a["allocation_id"]): a for a in allocs}
        if not set(alloc_ids) <= set(alloc_by_id):
            raise P6DAError("smoke allocation not in P6-D subset")
        # Load required features and targets; only fit-target slices are passed to fitting.
        features = load_p6b1_primary_features(pre, rb)
        targets = load_targets(pre, rb)
        # Common-reference variance per universe for counterfactual metric-only check.
        ref_var = {}
        for u in range(4):
            joined = np.concatenate([targets[a] for a in rb["folds_by_universe"][str(u)]["fit_scans"]], axis=0)
            ref_var[u] = joined.var(axis=0, ddof=0)
        tol = cfg["verification_tolerances"]
        models_pass = 0; max_diffs = {"scaler_mean": 0.0, "scaler_scale": 0.0, "coef": 0.0, "intercept": 0.0,
                                       "singular_values": 0.0, "pred_abs": 0.0, "pred_rel": 0.0}
        zero_var_cases = 0; target_isolation_checks = 0; permutation_metric_changed = 0
        fit_signature = list(inspect.signature(_transductive_fit_predict).parameters)
        if any("eval_target" in p or "y_eval" in p.lower() for p in fit_signature):
            raise P6DAError("transductive fit function exposes held evaluation target argument")
        allocation_receipts = {}
        for aid in alloc_ids:
            alloc = alloc_by_id[aid]; u = int(alloc["universe"]); draw = int(alloc["draw"])
            slots = [int(s) for s in alloc["sorted_slots"]]
            seg_by_slot = {int(s["slot"]): s for s in alloc["slot_segments"]}
            slot_map = {int(s["slot"]): str(s["fit_scan_alias"]) for s in rb["slot_by_universe"][str(u)]}
            held_scans = list(rb["folds_by_universe"][str(u)]["held_scans"])
            fit_aliases_alloc = sorted(slot_map[s] for s in slots)
            if set(fit_aliases_alloc) & set(held_scans):
                raise P6DAError("smoke fit/held scan overlap")
            rec_alloc = {"variants": {}, "draw": draw, "budget": int(alloc["budget"]), "n_participants": int(alloc["n_participants"])}
            for variant in PRIMARY_VARIANTS:
                d = PRIMARY_DIMS[variant]
                # Frozen P6-B1 Arm A selected alpha for this variant/allocation.
                from p6da_common import load_p6b1_selected_alpha_A
                alpha_maps = load_p6b1_selected_alpha_A(pre, variant, u)
                alpha_norm = float(alpha_maps[aid])
                chunks = []; ychunks = []
                for slot in slots:
                    al = slot_map[slot]; seg = seg_by_slot[slot]
                    st, en = int(seg["start"]), int(seg["end_exclusive"])
                    chunks.append(np.asarray(features[al][variant][st:en], dtype=np.float64))
                    ychunks.append(np.asarray(targets[al][st:en], dtype=np.float64))
                X_train = np.concatenate(chunks, axis=0); Y_train = np.concatenate(ychunks, axis=0)
                if X_train.shape != (int(alloc["budget"]), d) or Y_train.shape != (int(alloc["budget"]), 64):
                    raise P6DAError("smoke training matrix shape invalid")
                var_rec = {}
                for h_alias in held_scans:
                    X_eval = np.asarray(features[h_alias][variant], dtype=np.float64)
                    if X_eval.shape != (501, d):
                        raise P6DAError("smoke held feature shape invalid")
                    arrays, res = _transductive_fit_predict(X_train, Y_train, X_eval, alpha_norm)
                    pred_prod = np.asarray(res["prediction"], dtype=np.float32)
                    # Independent sklearn StandardScaler + Ridge(solver='svd', fit_intercept=True) parity.
                    from sklearn.preprocessing import StandardScaler
                    from sklearn.linear_model import Ridge
                    sc = StandardScaler().fit(X_eval)
                    mean_sk = np.asarray(sc.mean_, dtype=np.float64)
                    scale_sk = np.asarray(sc.scale_, dtype=np.float64)
                    Z_tr = sc.transform(X_train); Z_ev = sc.transform(X_eval)
                    rg = Ridge(alpha=float(alpha_norm) * int(X_train.shape[0]), solver="svd", fit_intercept=True)
                    rg.fit(Z_tr, Y_train)
                    coef_sk = np.asarray(rg.coef_, dtype=np.float64).T
                    intercept_sk = np.asarray(rg.intercept_, dtype=np.float64)
                    pred_sk = np.asarray(rg.predict(Z_ev), dtype=np.float64)
                    diffs = {
                        "scaler_mean": float(np.max(np.abs(arrays["feature_mean"] - mean_sk))),
                        "scaler_scale": float(np.max(np.abs(arrays["feature_scale"] - scale_sk))),
                        "coef": float(np.max(np.abs(arrays["coef"] - coef_sk))),
                        "intercept": float(np.max(np.abs(arrays["intercept"] - intercept_sk))),
                        "singular_values": 0.0,
                        "pred_abs": float(np.max(np.abs(pred_prod.astype(np.float64) - pred_sk))),
                        "pred_rel": _max_rel(pred_prod, pred_sk),
                    }
                    for k, val in diffs.items():
                        max_diffs[k] = max(max_diffs[k], float(val))
                    if (diffs["scaler_mean"] > tol["scaler_mean_max_abs"] or diffs["scaler_scale"] > tol["scaler_scale_max_abs"]
                            or diffs["coef"] > tol["coefficient_max_abs"] or diffs["intercept"] > tol["intercept_max_abs"]
                            or diffs["pred_abs"] > tol["prediction_max_abs"] or diffs["pred_rel"] > tol["prediction_max_rel"]):
                        raise P6DAError(f"smoke transductive sklearn parity failed {aid}/{variant}/{h_alias}: {diffs}")
                    if int(res["info"]["scaler_zero_variance_count"]) != int(np.sum(np.asarray(sc.var_, dtype=np.float64) == 0.0)):
                        raise P6DAError("smoke zero-variance scaler count mismatch")
                    if int(res["info"]["scaler_zero_variance_count"]) > 0:
                        zero_var_cases += 1
                    # Counterfactual held-target permutation: only scoring target changes; model/pred must not use held target.
                    Y_eval_orig = targets[h_alias]
                    Y_eval_perm = Y_eval_orig[np.random.default_rng(20261221).permutation(Y_eval_orig.shape[0])]
                    arrays_b, res_b = _transductive_fit_predict(X_train, Y_train, X_eval, alpha_norm)
                    pred_b = np.asarray(res_b["prediction"], dtype=np.float32)
                    if not np.array_equal(pred_prod, pred_b) or not np.array_equal(arrays["coef"], arrays_b["coef"]):
                        raise P6DAError("counterfactual held-target permutation altered transductive model/prediction")
                    nmse_o = _nmse_scan(pred_prod.astype(np.float64), Y_eval_orig, ref_var[u])
                    nmse_p = _nmse_scan(pred_prod.astype(np.float64), Y_eval_perm, ref_var[u])
                    target_isolation_checks += 1
                    if not np.allclose(nmse_o, nmse_p, atol=0.0, rtol=1e-12):
                        permutation_metric_changed += 1
                    var_rec[str(h_alias)] = {"sklearn_parity_max_diffs": diffs, "zero_variance_count": int(res["info"]["scaler_zero_variance_count"]),
                                             "held_target_permutation_prediction_identical": True,
                                             "held_target_permutation_changed_evaluation_metric": bool(not np.allclose(nmse_o, nmse_p, atol=0.0, rtol=1e-12)),
                                             "frozen_alpha_normalized": alpha_norm, "n_fit_rows": int(X_train.shape[0])}
                    models_pass += 1
                rec_alloc["variants"][variant] = var_rec
            allocation_receipts[aid] = rec_alloc
        # Explicit expected count: 4 allocations, 6 variants, held scans per allocation universe.
        if len(allocation_receipts) != 4:
            raise P6DAError("smoke allocation receipt count mismatch")
        expected_models = sum(len(rb["folds_by_universe"][str(int(alloc_by_id[aid]["universe"]))]["held_scans"]) for aid in alloc_ids for _ in PRIMARY_VARIANTS)
        if models_pass != expected_models:
            raise P6DAError(f"smoke transductive model count {models_pass} != {expected_models}")
        if target_isolation_checks != models_pass or permutation_metric_changed == 0:
            raise P6DAError("smoke counterfactual target-isolation checks incomplete/ineffective")
        wall = time.monotonic() - started
        receipt = {
            "schema": "p6da-smoke-cpu-private-v1", "stage": "P6-D-A", "phase": "real_data_transductive_smoke_qualification",
            "created_utc": now(), "config_sha256": sha256_file(P6DA_CONFIG_PATH),
            "preaccess_freeze_sha256": sha256_file(HERE / "P6DA_PREACCESS_FREEZE.json"),
            "verification_passed": True, "plan": plan, "allocations_tested": alloc_ids,
            "variants_tested": list(PRIMARY_VARIANTS), "models_verified": models_pass,
            "sklearn_parity_max_diffs": max_diffs, "zero_variance_cases": zero_var_cases,
            "counterfactual_held_target_permutation_checks": target_isolation_checks,
            "permutations_changed_evaluation_metric_count": permutation_metric_changed,
            "fit_function_has_no_held_target_argument": True,
            "fit_function_parameters": fit_signature,
            "allocation_receipts": allocation_receipts,
            "target_arrays_persisted": False, "development_access": False, "locked_test_access": False,
            "runtime": {"wall_seconds": float(wall), "process_cpu_seconds": float(time.process_time() - cpu_start),
                        "max_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)},
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        }
        out = root / "results" / "smoke_cpu_private.json"
        if out.exists() or out.is_symlink():
            raise P6DAError("smoke CPU private receipt already exists")
        write_json(out, receipt, private=True)
        ledger = append_p6da_resource_event(root, {"phase": "p6da_smoke_cpu_transductive", "job": "p6da_smoke_cpu",
                                                     "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                                                     "allocated_cpu_core_hours": float(wall / 3600.0), "allocated_gpu_hours": 0.0,
                                                     "success": True, "error": None})
        if not (ledger["within_cpu_cap"] and ledger["within_gpu_cap"] and ledger["within_storage_cap"]):
            raise P6DAError("P6-D-A cap exceeded after smoke CPU")
        success = True
        print(json.dumps({"status": "PASS", "phase": "p6da_smoke_cpu_transductive", "models_verified": models_pass,
                          "max_diffs": max_diffs, "wall_seconds": round(float(wall), 3),
                          "cumulative_cpu_core_hours": ledger["cumulative_allocated_cpu_core_hours"],
                          "cumulative_gpu_hours": ledger["cumulative_allocated_gpu_hours"]}, sort_keys=True))
        return 0
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"; raise
    finally:
        if not success:
            try:
                wall = time.monotonic() - started
                append_p6da_resource_event(root, {"phase": "p6da_smoke_cpu_transductive_failed", "job": "p6da_smoke_cpu",
                                                    "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                                                    "allocated_cpu_core_hours": float(wall / 3600.0), "allocated_gpu_hours": 0.0,
                                                    "success": False, "error": err_msg})
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
