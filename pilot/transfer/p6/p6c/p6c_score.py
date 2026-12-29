#!/usr/bin/env python3
"""P6-C production scoring, reused P6-B1 pretrained verification and analysis.

Two-pass fail-closed workflow:
1. Verify all 40 random-encoder shard hashes/indexes, all 3,840 artifact and
   prediction arrays, allocation/partition identities and prediction finiteness
   BEFORE loading/using outer-held targets.
2. Load authorized training-role targets; compute evaluator-only common-reference
   denominators (must match reused P6-B1 denominators); independently re-score
   the 768 reused P6-B1 pretrained subset predictions and verify against P6-B1
   scoring arrays; score all 3,840 random records; compute all 96 condition
   groups, required metrics/diagnostics and descriptive G/J analysis.
"""
from __future__ import annotations

import argparse
import datetime
import inspect
import json
import math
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
    measure_p6c_storage,
    sha256_file,
    verify_p6c_config,
    verify_p6c_preaccess_freeze,
    verify_p6c_role_binding,
    write_json,
)
from p6c_analysis import (
    DIAG_NAMES,
    METRIC_NAMES,
    build_group_keys,
    compute_analysis,
    group_key_string,
)
from p6c_store import P6CShardWriter
import p6b1_fitting as fit
from p6b1_common import FIXED_DF_RHO
from p6b1_targets import load_training_target_support

P6C_BUDGETS = (1440, 720)
P6C_NS = (3, 9)
P6C_ARMS = ("A", "C")


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _array_view(mm: np.memmap, entry: Mapping[str, Any], label: str) -> np.ndarray:
    dtype = np.dtype(entry["dtype"])
    shape = tuple(int(x) for x in entry["shape"])
    off = int(entry["offset"]); nb = int(entry["nbytes"])
    if off < 0 or nb <= 0 or off + nb > mm.shape[0] or int(np.prod(shape)) * dtype.itemsize != nb:
        raise P6CError(f"invalid array view for {label}")
    return np.frombuffer(mm[off:off + nb], dtype=dtype, count=int(np.prod(shape))).reshape(shape)


def _summ(v: Any) -> dict[str, Any]:
    arr = np.asarray(v, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)), "sd_population": float(np.std(arr, ddof=0)),
        "sd_sample": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "median": float(np.median(arr)), "min": float(np.min(arr)), "max": float(np.max(arr)),
        "negative_count": int(np.sum(arr < 0.0)), "n": int(len(arr)),
        "sorted_anonymized_values": [float(x) for x in sorted(arr.tolist())],
    }


def _scan_metrics_p6c(P: np.ndarray, Y: np.ndarray, ref_var: np.ndarray, fit_var: np.ndarray) -> tuple[dict[str, float], dict[str, float]]:
    P = np.asarray(P, dtype=np.float64); Y = np.asarray(Y, dtype=np.float64)
    if P.shape != (SUPPORT_COUNT, 64) or Y.shape != (SUPPORT_COUNT, 64) or not (np.isfinite(P).all() and np.isfinite(Y).all()):
        raise P6CError("invalid scan prediction/target")
    ref = np.asarray(ref_var, dtype=np.float64); fitv = np.asarray(fit_var, dtype=np.float64)
    if ref.shape != (64,) or fitv.shape != (64,) or not (np.isfinite(ref).all() and np.isfinite(fitv).all()) or np.any(ref <= 1e-12) or np.any(fitv <= 1e-12):
        raise P6CError("invalid reference or budget-local variance")
    err = Y - P
    mse_roi = np.mean(err * err, axis=0)
    mu_p = P.mean(axis=0); mu_y = Y.mean(axis=0)
    dp = P - mu_p[None, :]; dy = Y - mu_y[None, :]
    var_p = np.mean(dp * dp, axis=0); var_y = np.mean(dy * dy, axis=0)
    if np.any(var_y <= 1e-12):
        raise P6CError("near-constant target ROI fails closed")
    cov = np.mean(dp * dy, axis=0)
    sp = np.sqrt(var_p); sy = np.sqrt(var_y)
    mask = (sp > 0.0) & (sy > 0.0)
    rho = np.zeros(64, dtype=np.float64)
    rho[mask] = cov[mask] / (sp[mask] * sy[mask])
    rho = np.clip(rho, -1.0, 1.0)
    pear = np.where(var_p <= 1e-24, 0.0, np.where(mask, cov / np.where(mask, sp * sy, 1.0), 0.0))
    pear = np.clip(pear, -1.0, 1.0)
    r2 = 1.0 - np.sum(err * err, axis=0) / np.sum(dy * dy, axis=0)
    bias_roi = mu_p - mu_y
    b2 = float(np.mean((bias_roi * bias_roi) / ref))
    a2 = float(np.mean(((sp - rho * sy) ** 2) / ref))
    u = float(np.mean((var_y * (1.0 - rho * rho)) / ref))
    s2 = float(np.mean(((sp - sy) ** 2) / ref))
    rterm = float(np.mean((2.0 * sp * sy * (1.0 - rho)) / ref))
    nmse_roi = mse_roi / ref
    nmse = float(np.mean(nmse_roi))
    if abs((b2 + a2 + u) - nmse) > 1e-8 or abs((b2 + s2 + rterm) - nmse) > 1e-8:
        raise P6CError("decomposition closure failure")
    out = {
        "common_reference_nmse": nmse, "raw_mse": float(np.mean(mse_roi)),
        "pearson_r": float(np.mean(pear)), "r2_eval": float(np.mean(r2)),
        "bias": float(np.mean(bias_roi)), "prediction_variance": float(np.mean(var_p)),
        "target_variance": float(np.mean(var_y)), "budget_local_nmse": float(np.mean(mse_roi / fitv)),
        "B2_var": b2, "A2_var": a2, "U_var": u, "S2_var": s2, "R_var": rterm,
    }
    diag = {
        "constant_prediction_roi_count": float(np.sum(var_p <= 1e-24)),
        "near_constant_prediction_roi_count": float(np.sum(var_p <= 1e-12)),
        "weak_pearson_roi_count": float(np.sum(np.abs(pear) < 0.05)),
    }
    return out, diag


def _diag_summary(arr: np.ndarray) -> dict[str, Any]:
    a = np.asarray(arr, dtype=np.float64)
    if a.shape != (12, 12) or not np.isfinite(a).all():
        raise P6CError("invalid diagnostic array")
    flat = a.reshape(-1); tot = 12 * 12 * 64
    return {
        "mean_per_scan_roi_count": float(np.mean(flat)),
        "sd_population": float(np.std(flat, ddof=0)),
        "median": float(np.median(flat)), "min": float(np.min(flat)), "max": float(np.max(flat)),
        "sum_across_draws_participants": float(np.sum(flat)),
        "possible_scan_roi_total": int(tot),
        "fraction_of_scan_rois": float(np.sum(flat) / float(tot)),
        "participant_condition_entries_gt_zero": int(np.sum(flat > 0.0)),
        "n_entries": int(flat.size),
    }


def _alpha_diag_from_records(recs: list[dict[str, Any]]) -> dict[str, Any]:
    alphas = np.asarray([r["selected_alpha_normalized"] for r in recs], dtype=np.float64)
    dfs = np.asarray([r["achieved_df"] for r in recs], dtype=np.float64)
    fracs = np.asarray([r["achieved_df_fraction"] for r in recs], dtype=np.float64)
    actual = np.asarray([r["alpha_actual"] for r in recs], dtype=np.float64)
    rels = [float(r["arm_c_target_rel_error"]) for r in recs if r.get("arm_c_target_rel_error") is not None]
    return {
        "n_fits": int(len(recs)),
        "selected_alpha_min": float(alphas.min()), "selected_alpha_max": float(alphas.max()),
        "selected_alpha_q25": float(np.percentile(alphas, 25)),
        "selected_alpha_median": float(np.median(alphas)),
        "selected_alpha_q75": float(np.percentile(alphas, 75)),
        "selected_alpha_sorted": [float(x) for x in sorted(alphas.tolist())],
        "boundary_lower_1e-7_count": int(np.sum(alphas == 1e-7)),
        "boundary_historical_upper_1e3_count": int(np.sum(alphas == 1e3)),
        "boundary_intermediate_1e4_count": int(np.sum(alphas == 1e4)),
        "boundary_extended_upper_1e5_count": int(np.sum(alphas == 1e5)),
        "interior_count": int(np.sum((alphas > 1e-7) & (alphas < 1e5))),
        "achieved_df_min": float(dfs.min()), "achieved_df_max": float(dfs.max()),
        "achieved_df_median": float(np.median(dfs)),
        "achieved_df_fraction_min": float(fracs.min()), "achieved_df_fraction_max": float(fracs.max()),
        "alpha_actual_min": float(actual.min()), "alpha_actual_max": float(actual.max()),
        "pca_total_explained_variance_ratio_min": None,
        "pca_total_explained_variance_ratio_max": None,
        "pca_total_explained_variance_ratio_mean": None,
        "arm_c_target_rel_error_max": (max(rels) if rels else None),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--private-root", type=Path, default=None)
    args = ap.parse_args()
    started = time.monotonic(); cpu_start = time.process_time()
    root = args.private_root.resolve() if args.private_root else Path(os.environ["P6C_PRIVATE_ROOT"]).resolve()
    success = False
    error_msg = None
    try:
        verify_p6c_config()
        verify_p6c_preaccess_freeze()
        pre = load_p6c_predeclaration(root)
        rb = verify_p6c_role_binding(pre, verify_pretrained_reuse_hashes=True)
        cfg = load_json(P6C_CONFIG_PATH)
        raw_tol = cfg["verification_tolerances"]
        TOL = {k: float(raw_tol[k]) for k in (
            "coefficient_max_abs", "intercept_max_abs", "prediction_max_abs", "prediction_max_rel",
            "selection_curve_max_abs", "achieved_df_max_abs", "arm_c_target_df_max_rel",
            "alpha_normalized_max_rel", "scaler_mean_max_abs", "scaler_scale_max_abs",
            "metric_abs_tol", "metric_rel_tol", "participant_values_abs_tol", "aggregation_tol",
        )}
        cache_path = HERE / "P6C_CACHE_VERIFICATION_RECEIPT.json"
        pilot_path = HERE / "P6C_PILOT_VERIFICATION_RECEIPT.json"
        for p, schema in ((cache_path, "p6c-cache-verification-receipt-v1"), (pilot_path, "p6c-pilot-verification-receipt-v1")):
            if not p.is_file() or p.is_symlink():
                raise P6CError("required verification receipt missing")
            r = load_json(p)
            if (r.get("schema") != schema or r.get("verification_passed") is not True
                    or r.get("config_sha256") != sha256_file(P6C_CONFIG_PATH)
                    or r.get("preaccess_freeze_sha256") != sha256_file(HERE / "P6C_PREACCESS_FREEZE.json")):
                raise P6CError(f"required verification receipt not PASS/fresh: {p.name}")
        run_path = root / "results" / "production_run_private.json"
        if not run_path.is_file() or run_path.is_symlink():
            raise P6CError("production run receipt missing")
        run = load_json(run_path)
        if (run.get("schema") != "p6c-random-production-run-private-v1"
                or int(run.get("record_count", -1)) != 3840
                or len(run.get("shard_receipts", [])) != 40
                or run.get("preaccess_freeze_sha256") != sha256_file(HERE / "P6C_PREACCESS_FREEZE.json")
                or run.get("config_sha256") != sha256_file(P6C_CONFIG_PATH)):
            raise P6CError("production run receipt invalid/incomplete")
        manifest = load_json(MANIFEST_PATH)
        if sha256_file(MANIFEST_PATH) != MANIFEST_SHA256 or len(manifest.get("allocations", [])) != 432 or len(manifest.get("inner_partitions", {})) != 100:
            raise P6CError("allocation manifest structure invalid")
        alloc_by_id = {str(a["allocation_id"]): a for a in manifest["allocations"]}
        if len(alloc_by_id) != 432:
            raise P6CError("duplicate allocation ids")
        p6c_allocs = [a for a in manifest["allocations"] if int(a["budget"]) in P6C_BUDGETS and int(a["n_participants"]) in P6C_NS]
        if len(p6c_allocs) != 192:
            raise P6CError("P6-C allocation subset != 192")
        p6c_alloc_ids = {str(a["allocation_id"]) for a in p6c_allocs}
        group_keys = build_group_keys()
        gindex = {}
        for i, k in enumerate(group_keys):
            gindex[(str(k["group"]), str(k["variant"]), str(k["arm"]), k.get("pca_rank"), int(k["budget"]), int(k["n_participants"]))] = i
        shard_by = {(str(r["encoder_id"]), int(r["universe"])): r for r in run["shard_receipts"]}
        if len(shard_by) != 40:
            raise P6CError("duplicate/missing shard keys")

        # ---------------- PASS 1: pre-score artifact/prediction validation (no targets) ----------------
        pv = {"shards_verified": 0, "records_checked": 0, "unique_record_keys": 0,
              "prediction_shape_finite_checks": 0, "artifact_array_checks": 0,
              "artifact_binary_hashes_verified": 0, "prediction_binary_hashes_verified": 0,
              "partition_identity_checks": 0, "held_scan_identity_checks": 0,
              "fit_target_isolation_checks": 0, "max_prediction_abs": 0.0,
              "total_artifact_bytes": 0, "total_prediction_bytes": 0}
        unique_keys: set[tuple] = set()
        plans: list[dict[str, Any]] = []
        for eid in ENCODER_IDS:
            spec = ENCODER_SPECS[eid]
            for u in range(4):
                sr = shard_by[(eid, u)]
                rels = [str(sr["artifact_index_relative"]), str(sr["artifact_bin_relative"]),
                        str(sr["prediction_index_relative"]), str(sr["prediction_bin_relative"])]
                for rel in rels:
                    if Path(rel).is_absolute() or ".." in Path(rel).parts:
                        raise P6CError("unsafe shard relative path in run receipt")
                idx_p = root / str(sr["artifact_index_relative"])
                art_p = root / str(sr["artifact_bin_relative"])
                pidx_p = root / str(sr["prediction_index_relative"])
                pbin_p = root / str(sr["prediction_bin_relative"])
                for p in (idx_p, art_p, pidx_p, pbin_p):
                    if not p.is_file() or p.is_symlink():
                        raise P6CError("P6-C shard file missing/symlinked")
                if sha256_file(idx_p) != sr.get("index_sha256") or sha256_file(pidx_p) != sr.get("prediction_index_sha256"):
                    raise P6CError("P6-C shard index hash mismatch")
                if sha256_file(art_p) != sr["artifact_sha256"] or sha256_file(pbin_p) != sr["prediction_sha256"]:
                    raise P6CError("P6-C shard binary hash mismatch")
                pv["artifact_binary_hashes_verified"] += 1; pv["prediction_binary_hashes_verified"] += 1
                idx = load_json(idx_p); pidx = load_json(pidx_p)
                if idx.get("schema") != "p6c-random-artifact-shard-index-v1" or pidx.get("schema") != "p6c-random-prediction-shard-index-v1":
                    raise P6CError("P6-C shard index schema invalid")
                if idx.get("encoder_id") != eid or int(idx.get("universe", -1)) != u or pidx.get("encoder_id") != eid or int(pidx.get("universe", -1)) != u:
                    raise P6CError("P6-C shard index identity mismatch")
                if int(idx.get("artifact_bytes", -1)) != art_p.stat().st_size or int(pidx.get("prediction_bytes", -1)) != pbin_p.stat().st_size:
                    raise P6CError("P6-C shard binary size mismatch")
                if len(idx.get("records", [])) != int(sr["record_count"]) or int(sr.get("record_count", -1)) != len(idx["records"]):
                    raise P6CError("P6-C shard record count mismatch")
                if idx.get("prediction_binary_name") != pbin_p.name or idx.get("artifact_file") != art_p.name:
                    raise P6CError("P6-C shard binary name mismatch")
                pv["shards_verified"] += 1
                pv["total_artifact_bytes"] += int(art_p.stat().st_size)
                pv["total_prediction_bytes"] += int(pbin_p.stat().st_size)
                allocs_u = sorted([a for a in p6c_allocs if int(a["universe"]) == u], key=lambda a: a["allocation_id"])
                if len(allocs_u) != 48:
                    raise P6CError("expected 48 P6-C allocations per universe")
                expected_keys = set()
                for alloc in allocs_u:
                    for arm in P6C_ARMS:
                        expected_keys.add((str(alloc["allocation_id"]), arm))
                art_mm = np.memmap(art_p, dtype=np.uint8, mode="r")
                pred_mm = np.memmap(pbin_p, dtype=np.uint8, mode="r")
                try:
                    a_cov = np.zeros(int(idx["artifact_bytes"]), dtype=np.uint8)
                    p_cov = np.zeros(int(pidx["prediction_bytes"]), dtype=np.uint8)
                    seen_keys = set()
                    held_expected = list(rb["folds_by_universe"][str(u)]["held_scans"])
                    fit_scans_u = set(rb["folds_by_universe"][str(u)]["fit_scans"])
                    fit_parts_u = set(rb["folds_by_universe"][str(u)]["fit_participants"])
                    held_parts_u = set(rb["folds_by_universe"][str(u)]["held_participants"])
                    slot_map_all = {int(si["slot"]): str(si["fit_scan_alias"]) for si in rb["slot_by_universe"][str(u)]}
                    for recmeta in idx["records"]:
                        if recmeta.get("schema") != "p6c-random-fit-record-meta-v1":
                            raise P6CError("P6-C record meta schema invalid")
                        aid = str(recmeta["allocation_id"])
                        if aid not in alloc_by_id or aid not in p6c_alloc_ids:
                            raise P6CError("P6-C record allocation_id unknown/outside P6-C subset")
                        alloc = alloc_by_id[aid]
                        if (int(recmeta["universe"]) != u or int(alloc["universe"]) != u
                                or int(recmeta["draw"]) != int(alloc["draw"])
                                or int(recmeta["budget"]) != int(alloc["budget"])
                                or int(recmeta["n_participants"]) != int(alloc["n_participants"])
                                or int(recmeta["frames_per_participant"]) != int(alloc["frames_per_participant"])
                                or str(recmeta["inner_partition_key"]) != str(alloc["inner_partition_key"])):
                            raise P6CError("P6-C record allocation/partition identity mismatch")
                        if (str(recmeta.get("encoder_id")) != eid or str(recmeta.get("architecture")) != spec["architecture"]
                                or int(recmeta.get("seed", -1)) != spec["seed"]
                                or str(recmeta.get("variant")) != spec["variant"]
                                or recmeta.get("pca_rank") is not None):
                            raise P6CError("P6-C record encoder identity mismatch")
                        arm = str(recmeta.get("arm"))
                        if arm not in P6C_ARMS:
                            raise P6CError("P6-C record arm invalid")
                        key = (aid, arm)
                        if key in seen_keys or key not in expected_keys:
                            raise P6CError("duplicate/unexpected P6-C record key")
                        seen_keys.add(key)
                        if list(recmeta.get("held_scan_aliases", [])) != held_expected:
                            raise P6CError("P6-C record held scan aliases mismatch")
                        alloc_slots = [int(s) for s in alloc["sorted_slots"]]
                        exp_fit_aliases = sorted(slot_map_all[s] for s in alloc_slots)
                        if list(recmeta.get("fit_scan_aliases", [])) != exp_fit_aliases:
                            raise P6CError("P6-C record fit scan aliases mismatch")
                        if set(exp_fit_aliases) & set(held_expected):
                            raise P6CError("P6-C fit/held overlap")
                        if not set(exp_fit_aliases) <= fit_scans_u or any(rb["scan_alias_to_participant_alias"][a] not in fit_parts_u for a in exp_fit_aliases):
                            raise P6CError("P6-C fit scan outside outer-fit participant scope")
                        if any(rb["scan_alias_to_participant_alias"][a] not in held_parts_u for a in held_expected):
                            raise P6CError("P6-C held scan outside outer-held participant scope")
                        pv["partition_identity_checks"] += 1; pv["fit_target_isolation_checks"] += 1; pv["held_scan_identity_checks"] += 1
                        if int(recmeta.get("n_fit_rows", -1)) != int(alloc["budget"]):
                            raise P6CError("P6-C record n_fit_rows != budget")
                        if int(recmeta.get("n_features", -1)) != 800 or int(recmeta.get("design_dimension", -1)) != 800:
                            raise P6CError("P6-C record feature dimension mismatch")
                        rank_val = int(recmeta.get("rank", -1))
                        if rank_val < 0 or rank_val > min(int(alloc["budget"]), 800):
                            raise P6CError("P6-C record rank invalid")
                        sel = float(recmeta.get("selected_alpha_normalized", 0.0))
                        df = float(recmeta.get("achieved_df", -1.0)); alpha_actual = float(recmeta.get("alpha_actual", -1.0))
                        if not np.isfinite(sel) or sel <= 0 or not np.isfinite(df) or df < 0 or not np.isfinite(alpha_actual) or alpha_actual <= 0:
                            raise P6CError("P6-C record alpha/df invalid")
                        if arm == "C":
                            m = recmeta.get("arm_c_mapping")
                            if not isinstance(m, dict) or abs(float(m.get("target_rel_error", 1.0))) > TOL["arm_c_target_df_max_rel"]:
                                raise P6CError("P6-C Arm C mapping invalid")
                            if abs(float(m.get("alpha_normalized", -1.0)) - sel) / max(sel, 1e-300) > TOL["alpha_normalized_max_rel"]:
                                raise P6CError("P6-C Arm C alpha normalized mismatch")
                        else:
                            if float(recmeta.get("selected_alpha_A", -1.0)) != sel:
                                raise P6CError("P6-C Arm A selected alpha identity mismatch")
                        aa = recmeta.get("artifact_arrays", {})
                        if set(aa) != {"feature_mean", "feature_scale", "singular_values", "coef", "intercept"}:
                            raise P6CError("P6-C artifact array set mismatch")
                        for name, entry in aa.items():
                            off = int(entry["offset"]); nb = int(entry["nbytes"])
                            if off < 0 or nb <= 0 or off + nb > len(a_cov) or a_cov[off:off + nb].any():
                                raise P6CError("P6-C artifact array bounds/overlap invalid")
                            a_cov[off:off + nb] = 1
                            arr = _array_view(art_mm, entry, name)
                            if not np.isfinite(arr).all():
                                raise P6CError("P6-C non-finite artifact array")
                            shape = tuple(int(x) for x in entry["shape"])
                            if name in ("feature_mean", "feature_scale") and shape != (800,):
                                raise P6CError("P6-C scaler shape mismatch")
                            if name == "singular_values" and (arr.ndim != 1 or arr.size == 0 or np.any(arr < 0)):
                                raise P6CError("P6-C singular values invalid")
                            if name == "coef" and shape != (800, 64):
                                raise P6CError("P6-C coef shape mismatch")
                            if name == "intercept" and shape != (64,):
                                raise P6CError("P6-C intercept shape mismatch")
                            pv["artifact_array_checks"] += 1
                        pred_entry = recmeta.get("prediction", {})
                        if set(pred_entry) != {"offset", "nbytes", "shape", "dtype"}:
                            raise P6CError("P6-C prediction index entry malformed")
                        poff = int(pred_entry["offset"]); pnb = int(pred_entry["nbytes"])
                        if poff < 0 or pnb <= 0 or poff + pnb > len(p_cov) or p_cov[poff:poff + pnb].any():
                            raise P6CError("P6-C prediction byte bounds/overlap invalid")
                        p_cov[poff:poff + pnb] = 1
                        pred = _array_view(pred_mm, pred_entry, "prediction")
                        if pred.shape != (len(held_expected), SUPPORT_COUNT, 64) or pred.dtype != np.float32 or not np.isfinite(pred).all():
                            raise P6CError("P6-C prediction shape/dtype/finiteness invalid")
                        pv["max_prediction_abs"] = max(pv["max_prediction_abs"], float(np.max(np.abs(pred))))
                        pv["prediction_shape_finite_checks"] += 1; pv["records_checked"] += 1
                    if seen_keys != expected_keys:
                        raise P6CError("P6-C shard record key coverage differs from expected")
                    if not a_cov.all() or not p_cov.all():
                        raise P6CError("P6-C artifact/prediction binary has unconsumed bytes")
                finally:
                    del art_mm, pred_mm
                unique_keys.update((eid, u) + k for k in seen_keys)
                pv["unique_record_keys"] = len(unique_keys)
                plans.append({"encoder_id": eid, "universe": u, "index": idx, "index_path": idx_p,
                              "pred_index_path": pidx_p, "pred_bin_path": pbin_p,
                              "artifact_bin_path": art_p, "shard_receipt": sr})
        if pv["records_checked"] != 3840 or pv["unique_record_keys"] != 3840:
            raise P6CError("P6-C pre-score record validation count mismatch")
        pv["all_passed"] = True
        pv["targets_loaded_before_validation"] = False

        # ---------------- PASS 2: targets, denominators, pretrained reuse, scoring ----------------
        target_role = {"target_scan_ids": rb["allowlist_scans"], "split": rb["split"], "release_metadata": rb["release_metadata"]}
        targets_by_scan_alias: dict[str, np.ndarray] = {}
        target_qa = {"scan_count": 0, "checksum_before_decode": True, "roi_alignment": True, "finite": True,
                     "persisted": False, "frames_51_541": True}
        for alias in rb["all_scan_aliases"]:
            sid = rb["scan_alias_to_id"][alias]
            rec = load_training_target_support(pre, role_binding=target_role, scan_id=sid, timing=None)
            qa = rec["qa"]
            if not (qa["source_checksum_verified_before_decode"] and qa["roi_order_digest_verified"]
                    and qa["support_rows_verified"] and qa["target_values_finite"]
                    and qa["target_array_persisted"] is False and qa["support_frame_labels_first_last"] == [41, 541]):
                raise P6CError("P6-C target QA contract failed")
            arr = np.asarray(rec["support_target"], dtype=np.float64)
            if arr.shape != (SUPPORT_COUNT, 64) or not np.isfinite(arr).all():
                raise P6CError("P6-C support target shape/finiteness invalid")
            targets_by_scan_alias[alias] = arr
            target_qa["scan_count"] += 1
        if target_qa["scan_count"] != 15:
            raise P6CError("expected 15 authorized training-role target scans")
        ref_var_by_u: dict[int, np.ndarray] = {}
        ref_summary: dict[str, Any] = {}
        reuse_ref_hashes = pre["pretrained_reuse"]["p6b1_common_reference_variance_sha256_private"]
        for u in range(4):
            fit_aliases = rb["folds_by_universe"][str(u)]["fit_scans"]
            fit_ps = {rb["scan_alias_to_participant_alias"][a] for a in fit_aliases}
            if len(fit_ps) != 9 or fit_ps != set(rb["folds_by_universe"][str(u)]["fit_participants"]):
                raise P6CError("common-reference participant set mismatch")
            joined = np.concatenate([targets_by_scan_alias[a] for a in fit_aliases], axis=0)
            var = joined.var(axis=0, ddof=0)
            if not np.isfinite(var).all() or np.any(var <= 1e-12):
                raise P6CError("invalid common-reference variance")
            ref_var_by_u[u] = var
            h = __import__("hashlib").sha256(var.tobytes()).hexdigest()
            if h != reuse_ref_hashes[str(u)]:
                raise P6CError("P6-C common-reference denominator differs from reused P6-B1 denominator")
            ref_summary[str(u)] = {"fit_scan_count": len(fit_aliases), "fit_participant_count": 9,
                                   "support_frames": SUPPORT_COUNT, "joined_frames": int(len(joined)),
                                   "variance_ddof": 0, "evaluator_only": True,
                                   "used_for_fitting_or_selection": False, "variance_sha256_private": h}
        budget_fit_var: dict[str, np.ndarray] = {}
        for alloc in p6c_allocs:
            u = int(alloc["universe"])
            slot_info = {int(x["slot"]): x for x in rb["slot_by_universe"][str(u)]}
            segs = []
            for seg in alloc["slot_segments"]:
                alias = str(slot_info[int(seg["slot"])]["fit_scan_alias"])
                st, en, L = int(seg["start"]), int(seg["end_exclusive"]), int(seg["length"])
                if en - st != L or not (0 <= st < en <= SUPPORT_COUNT):
                    raise P6CError("allocation segment bounds invalid")
                segs.append(targets_by_scan_alias[alias][st:en])
            joined = np.concatenate(segs, axis=0)
            if len(joined) != int(alloc["budget"]) or len(joined) != int(alloc["total_frames"]):
                raise P6CError("budget-local fit rows differ from budget")
            var = joined.var(axis=0, ddof=0)
            if not np.isfinite(var).all() or np.any(var <= 1e-12):
                raise P6CError("invalid budget-local variance")
            budget_fit_var[str(alloc["allocation_id"])] = var
        # Reference variance must never enter fitting/selection.
        sigs = [inspect.signature(fit.fit_outer), inspect.signature(fit.inner_selection), inspect.signature(fit.fit_outer_fixed_df)]
        ref_arg_free = all("reference" not in p.lower() and p.lower() != "ref_var" for s in sigs for p in s.parameters)
        if not ref_arg_free:
            raise P6CError("fitting function exposes reference-variance argument")
        p_aliases = sorted(rb["participant_alias_to_id"].keys())
        p_index = {pa: i for i, pa in enumerate(p_aliases)}
        participant_universe: dict[int, int] = {}
        for u in range(4):
            for pa in rb["folds_by_universe"][str(u)]["held_participants"]:
                idx = p_index[pa]
                if idx in participant_universe:
                    raise P6CError("participant assigned to multiple folds")
                participant_universe[idx] = u
        if len(participant_universe) != 12:
            raise P6CError("participant universe mapping incomplete")
        metric_arrays = {name: np.full((96, 12, 12), np.nan, dtype=np.float64) for name in METRIC_NAMES}
        diag_arrays = {name: np.full((96, 12, 12), np.nan, dtype=np.float64) for name in DIAG_NAMES}

        # ---- Reused P6-B1 pretrained identity checks + independent subset rescore ----
        reuse = pre["pretrained_reuse"]
        b1_run = load_json(reuse["p6b1_production_run_receipt"]["path"])
        b1_score = load_json(reuse["p6b1_scoring_results"]["path"])
        b1_arr_path = reuse["p6b1_scoring_arrays"]["path"]
        if b1_score.get("production_run_receipt_sha256") != sha256_file(reuse["p6b1_production_run_receipt"]["path"]):
            raise P6CError("P6-B1 scoring results production run receipt binding mismatch")
        if b1_score.get("scoring_arrays_private_sha256") != sha256_file(b1_arr_path):
            raise P6CError("P6-B1 scoring arrays hash binding mismatch")
        # Verify P6-B1 feature cache content for all 15 aliases (hashes already verified in role binding).
        for alias, info in reuse["p6b1_feature_files"].items():
            with np.load(info["path"], allow_pickle=False) as z:
                for key in ("F1_ordered", "F2_ordered"):
                    a = np.asarray(z[key]) if key in z.files else None
                    if a is None or a.shape != (SUPPORT_COUNT, 800) or a.dtype != np.float32 or not np.isfinite(a).all():
                        raise P6CError("P6-B1 reused feature content invalid")
        b1_group_keys = b1_score["group_keys"]
        if len(b1_group_keys) != 432:
            raise P6CError("P6-B1 group_keys invalid")
        b1_gidx = {}
        for i, k in enumerate(b1_group_keys):
            b1_gidx[(str(k["group"]), str(k["variant"]), str(k["arm"]), k.get("pca_rank"),
                     int(k["budget"]), int(k["n_participants"]))] = i
        with np.load(b1_arr_path, allow_pickle=False) as z:
            b1_arrays = {n: np.asarray(z[n], dtype=np.float64) for n in METRIC_NAMES}
        for n in METRIC_NAMES:
            if b1_arrays[n].shape != (432, 12, 12) or not np.isfinite(b1_arrays[n]).all():
                raise P6CError("P6-B1 scoring array invalid")
        # Denominator match against P6-B1 scoring results summary as well.
        for u in range(4):
            if b1_score["common_reference_summary"][str(u)]["variance_sha256_private"] != ref_summary[str(u)]["variance_sha256_private"]:
                raise P6CError("P6-B1 common-reference denominator hash differs")
        # Extract 16 reused pretrained condition groups.
        reused_groups = 0
        for arch in ("F1", "F2"):
            variant = ARCH_VARIANT[arch]
            for arm in P6C_ARMS:
                for budget in P6C_BUDGETS:
                    for n in P6C_NS:
                        kc = ("pretrained_reused", variant, arm, None, int(budget), int(n))
                        kb = ("primary", variant, arm, None, int(budget), int(n))
                        if kc not in gindex or kb not in b1_gidx:
                            raise P6CError(f"missing reused pretrained group {kc}")
                        ic = gindex[kc]; ib = b1_gidx[kb]
                        for name in METRIC_NAMES:
                            metric_arrays[name][ic] = b1_arrays[name][ib].copy()
                        reused_groups += 1
        if reused_groups != 16:
            raise P6CError("reused condition group count != 16")
        # Independent re-score of P6-B1 prediction subset from bound private shards.
        re_metric = {name: np.full((96, 12, 12), np.nan, dtype=np.float64) for name in METRIC_NAMES}
        re_diag = {name: np.full((96, 12, 12), np.nan, dtype=np.float64) for name in DIAG_NAMES}
        re_max = {"p6b1_metric_abs": 0.0, "p6b1_metric_rel": 0.0}
        reuse_counts = {"records_rescored": 0, "scan_predictions_scored": 0, "condition_groups_verified": 0,
                        "metric_compare_elements": 0}
        for arch in ("F1", "F2"):
            variant = ARCH_VARIANT[arch]
            for u in range(4):
                sinfo = reuse["p6b1_pretrained_prediction_shards"][variant][str(u)]
                aidx_path = Path(sinfo["index_path"]); pidx_path = Path(sinfo["pred_index_path"]); pbin_path = Path(sinfo["pred_bin_path"])
                aidx = load_json(aidx_path); pidx = load_json(pidx_path)
                if aidx.get("schema") != "p6b1-full-artifact-shard-index-v1" or pidx.get("schema") != "p6b1-full-prediction-shard-index-v1" or int(pidx.get("record_count", -1)) != int(aidx.get("record_count", -2)):
                    raise P6CError("P6-B1 prediction shard index schema invalid")
                held_expected = list(rb["folds_by_universe"][str(u)]["held_scans"])
                pmm = np.memmap(pbin_path, dtype=np.uint8, mode="r")
                try:
                    for rec in aidx["records"]:
                        aid = str(rec.get("allocation_id")); arm = str(rec.get("arm"))
                        if aid not in p6c_alloc_ids or arm not in P6C_ARMS or rec.get("group") != "primary" or rec.get("variant") != variant:
                            continue
                        alloc = alloc_by_id[aid]
                        if int(alloc["budget"]) not in P6C_BUDGETS or int(alloc["n_participants"]) not in P6C_NS:
                            continue
                        if list(rec.get("held_scan_aliases", [])) != held_expected:
                            raise P6CError("P6-B1 held scan aliases mismatch in reused record")
                        pred = _array_view(pmm, rec["prediction"], "p6b1_prediction")
                        if pred.shape != (len(held_expected), SUPPORT_COUNT, 64) or pred.dtype != np.float32 or not np.isfinite(pred).all():
                            raise P6CError("P6-B1 reused prediction array invalid")
                        refv = ref_var_by_u[u]; fitv = budget_fit_var[aid]
                        per_p = {}; per_p_diag = {}
                        for hi, h_alias in enumerate(held_expected):
                            p_alias = rb["scan_alias_to_participant_alias"][h_alias]
                            pidx_local = p_index[p_alias]
                            md, dg = _scan_metrics_p6c(pred[hi], targets_by_scan_alias[h_alias], refv, fitv)
                            b = per_p.setdefault(pidx_local, {n_: [] for n_ in METRIC_NAMES})
                            bd = per_p_diag.setdefault(pidx_local, {dn: [] for dn in DIAG_NAMES})
                            for n_ in METRIC_NAMES:
                                b[n_].append(md[n_])
                            for dn in DIAG_NAMES:
                                bd[dn].append(dg[dn])
                            reuse_counts["scan_predictions_scored"] += 1
                        key = ("pretrained_reused", variant, arm, None, int(alloc["budget"]), int(alloc["n_participants"]))
                        if key not in gindex:
                            raise P6CError("missing P6-C pretrained group during rescore")
                        ic = gindex[key]; draw = int(alloc["draw"])
                        for pidx_local, bucket in per_p.items():
                            if not np.isnan(re_metric["common_reference_nmse"][ic, draw, pidx_local]):
                                raise P6CError("duplicate pretrained rescore contribution")
                            for n_ in METRIC_NAMES:
                                re_metric[n_][ic, draw, pidx_local] = float(np.mean(bucket[n_]))
                            for dn in DIAG_NAMES:
                                re_diag[dn][ic, draw, pidx_local] = float(np.mean(per_p_diag[pidx_local][dn]))
                        reuse_counts["records_rescored"] += 1
                finally:
                    del pmm
        if reuse_counts["records_rescored"] != 768:
            raise P6CError(f"reused pretrained records rescored {reuse_counts['records_rescored']} != 768")
        for arch in ("F1", "F2"):
            variant = ARCH_VARIANT[arch]
            for arm in P6C_ARMS:
                for budget in P6C_BUDGETS:
                    for n in P6C_NS:
                        kc = ("pretrained_reused", variant, arm, None, int(budget), int(n))
                        kb = ("primary", variant, arm, None, int(budget), int(n))
                        ic = gindex[kc]; ib = b1_gidx[kb]
                        reuse_counts["condition_groups_verified"] += 1
                        for name in METRIC_NAMES:
                            if np.isnan(re_metric[name][ic]).any():
                                raise P6CError("incomplete reused pretrained rescore")
                            d = np.abs(re_metric[name][ic] - b1_arrays[name][ib])
                            r = d / np.maximum(np.abs(b1_arrays[name][ib]), 1e-12)
                            re_max["p6b1_metric_abs"] = max(re_max["p6b1_metric_abs"], float(np.max(d)))
                            re_max["p6b1_metric_rel"] = max(re_max["p6b1_metric_rel"], float(np.max(r)))
                            reuse_counts["metric_compare_elements"] += int(d.size)
                            if not np.allclose(re_metric[name][ic], b1_arrays[name][ib], atol=TOL["metric_abs_tol"], rtol=TOL["metric_rel_tol"]):
                                raise P6CError(f"reused pretrained rescore differs from P6-B1 metric array {variant}/{arm}/B{budget}/N{n}/{name}")
                            # Ensure copied reused arrays equal independent rescore too.
                            if not np.allclose(metric_arrays[name][ic], re_metric[name][ic], atol=TOL["metric_abs_tol"], rtol=TOL["metric_rel_tol"]):
                                raise P6CError(f"copied P6-B1 array differs from rescore {variant}/{arm}/B{budget}/N{n}/{name}")
                        for dn in DIAG_NAMES:
                            if np.isnan(re_diag[dn][ic]).any():
                                raise P6CError("incomplete reused pretrained diagnostic rescore")
                            diag_arrays[dn][ic] = re_diag[dn][ic].copy()
        if reuse_counts["condition_groups_verified"] != 16:
            raise P6CError("reused condition groups verified != 16")
        alpha_diag: dict[str, Any] = {}
        for arch in ("F1", "F2"):
            variant = ARCH_VARIANT[arch]
            for arm in P6C_ARMS:
                for budget in P6C_BUDGETS:
                    for n in P6C_NS:
                        ckey = group_key_string({"group": "pretrained_reused", "variant": variant, "arm": arm,
                                                 "pca_rank": None, "budget": int(budget), "n_participants": int(n)})
                        bkey = f"primary|{variant}|{arm}|None|B{budget}|N{n}"
                        if bkey not in b1_score.get("alpha_boundary_and_df_diagnostics", {}):
                            raise P6CError("P6-B1 alpha diagnostic missing for reused group")
                        alpha_diag[ckey] = b1_score["alpha_boundary_and_df_diagnostics"][bkey]

        # ---- Score all 3,840 random records ----
        alpha_records_by_group: dict[str, list[dict[str, Any]]] = {}
        scored_records = 0
        for plan in plans:
            eid = plan["encoder_id"]; u = plan["universe"]; idx = plan["index"]
            spec = ENCODER_SPECS[eid]; variant = spec["variant"]; arch = spec["architecture"]; seed = spec["seed"]
            pmm = np.memmap(plan["pred_bin_path"], dtype=np.uint8, mode="r")
            try:
                for recmeta in idx["records"]:
                    aid = str(recmeta["allocation_id"]); alloc = alloc_by_id[aid]
                    pred = _array_view(pmm, recmeta["prediction"], "random_prediction")
                    if pred.shape != (len(recmeta["held_scan_aliases"]), SUPPORT_COUNT, 64) or pred.dtype != np.float32 or not np.isfinite(pred).all():
                        raise P6CError("random prediction re-validation failed")
                    refv = ref_var_by_u[u]; fitv = budget_fit_var[aid]
                    per_p = {}; per_p_diag = {}
                    for hi, h_alias in enumerate(recmeta["held_scan_aliases"]):
                        p_alias = rb["scan_alias_to_participant_alias"][h_alias]
                        if p_alias not in rb["folds_by_universe"][str(u)]["held_participants"]:
                            raise P6CError("held scan participant not outer-held")
                        pidx_local = p_index[p_alias]
                        md, dg = _scan_metrics_p6c(pred[hi], targets_by_scan_alias[h_alias], refv, fitv)
                        b = per_p.setdefault(pidx_local, {n_: [] for n_ in METRIC_NAMES})
                        bd = per_p_diag.setdefault(pidx_local, {dn: [] for dn in DIAG_NAMES})
                        for n_ in METRIC_NAMES:
                            b[n_].append(md[n_])
                        for dn in DIAG_NAMES:
                            bd[dn].append(dg[dn])
                    if len(per_p) != 3:
                        raise P6CError("record must score exactly three outer-held participants")
                    expected_pidx = {p_index[pa] for pa in rb["folds_by_universe"][str(u)]["held_participants"]}
                    if set(per_p) != expected_pidx:
                        raise P6CError("scored participants differ from universe held participants")
                    arm = str(recmeta["arm"])
                    gkey = ("random", variant, arm, None, int(alloc["budget"]), int(alloc["n_participants"]))
                    gidx = gindex[gkey]; draw = int(alloc["draw"])
                    for pidx_local in expected_pidx:
                        if not np.isnan(metric_arrays["common_reference_nmse"][gidx, draw, pidx_local]):
                            raise P6CError("duplicate metric contribution")
                        for n_ in METRIC_NAMES:
                            metric_arrays[n_][gidx, draw, pidx_local] = float(np.mean(per_p[pidx_local][n_]))
                        for dn in DIAG_NAMES:
                            diag_arrays[dn][gidx, draw, pidx_local] = float(np.mean(per_p_diag[pidx_local][dn]))
                    ckey = group_key_string({"group": "random", "variant": eid, "arm": arm, "pca_rank": None,
                                             "budget": int(alloc["budget"]), "n_participants": int(alloc["n_participants"])})
                    alpha_records_by_group.setdefault(ckey, []).append({
                        "selected_alpha_normalized": float(recmeta["selected_alpha_normalized"]),
                        "achieved_df": float(recmeta["achieved_df"]),
                        "alpha_actual": float(recmeta["alpha_actual"]),
                        "n_fit_rows": int(recmeta["n_fit_rows"]),
                        "achieved_df_fraction": float(recmeta["achieved_df"]) / float(recmeta["n_fit_rows"]),
                        "arm_c_target_rel_error": (float(recmeta["arm_c_mapping"]["target_rel_error"]) if recmeta.get("arm_c_mapping") else None),
                    })
                    scored_records += 1
            finally:
                del pmm
        if scored_records != 3840:
            raise P6CError(f"scored record count mismatch {scored_records}")
        for n_ in METRIC_NAMES:
            if np.isnan(metric_arrays[n_]).any():
                raise P6CError(f"metric array incomplete {n_}")
        for dn in DIAG_NAMES:
            if np.isnan(diag_arrays[dn]).any():
                raise P6CError(f"diagnostic array incomplete {dn}")
        for ckey, recs in alpha_records_by_group.items():
            if len(recs) != 48:
                raise P6CError(f"alpha records count != 48 for {ckey}: {len(recs)}")
            alpha_diag[ckey] = _alpha_diag_from_records(recs)
        if len(alpha_diag) != 96:
            raise P6CError("alpha diagnostics coverage != 96")
        # Condition summaries / diagnostics / analysis.
        condition_summaries = {}
        for i, k in enumerate(group_keys):
            ck = group_key_string(k)
            nmse_i = metric_arrays["common_reference_nmse"][i]
            p_vals = nmse_i.mean(axis=0)
            cond = {
                "group": k["group"], "variant": k["variant"], "architecture": k["architecture"],
                "seed": k["seed"], "arm": k["arm"], "pca_rank": k["pca_rank"],
                "budget": k["budget"], "n_participants": k["n_participants"],
                "condition_nmse_mean": float(p_vals.mean()),
                "condition_nmse_participant_sd_sample": float(np.std(p_vals, ddof=1)),
                "condition_nmse_participant_values_sorted_anonymized": [float(x) for x in sorted(p_vals.tolist())],
                "condition_nmse_draw_sd_sample": float(np.std(nmse_i.mean(axis=1), ddof=1)),
                "per_draw_condition_mean": [float(x) for x in nmse_i.mean(axis=1).tolist()],
                "metric_means": {name: float(metric_arrays[name][i].mean()) for name in METRIC_NAMES},
            }
            condition_summaries[ck] = cond
        const_diag_summary = {}
        for i, k in enumerate(group_keys):
            ck = group_key_string(k)
            const_diag_summary[ck] = {dn: _diag_summary(diag_arrays[dn][i]) for dn in DIAG_NAMES}
        analysis_results = compute_analysis(metric_arrays, diag_arrays, group_keys, participant_universe, alpha_diag)
        arrays_path = root / "results" / "scoring_arrays_private.npz"
        if arrays_path.exists() or arrays_path.is_symlink():
            raise P6CError("scoring arrays already exist; refusing overwrite")
        out_path = root / "results" / "scoring_results_private.json"
        if out_path.exists() or out_path.is_symlink():
            raise P6CError("scoring results already exist; refusing overwrite")
        np.savez(arrays_path, **metric_arrays, **diag_arrays)
        os.chmod(arrays_path, 0o600)
        wall = time.monotonic() - started
        usage = resource.getrusage(resource.RUSAGE_SELF)
        storage = measure_p6c_storage(root)
        private_result = {
            "schema": "p6c-scoring-private-v1", "stage": "P6-C", "phase": "random_matrix_production_scoring",
            "created_utc": _now(),
            "config_sha256": sha256_file(P6C_CONFIG_PATH),
            "preaccess_freeze_sha256": sha256_file(HERE / "P6C_PREACCESS_FREEZE.json"),
            "production_run_receipt_sha256": sha256_file(run_path),
            "cache_verification_receipt_sha256": sha256_file(cache_path),
            "pilot_verification_receipt_sha256": sha256_file(pilot_path),
            "matrix_counts_verified": {"outer_fit_configurations": scored_records, "inner_fit_partitions": 5760,
                                       "ridge_solves_or_equivalent": 78720, "condition_groups": 96,
                                       "random_condition_groups": 80, "pretrained_reused_condition_groups": 16,
                                       "draws": 12, "participants": 12, "encoders": 10, "allocations_per_encoder": 192},
            "pre_score_validation": pv, "target_qa": target_qa,
            "common_reference_summary": ref_summary,
            "common_reference_denominator_match_p6b1": True,
            "common_reference_fit_isolation": {"reference_variance_argument_in_fitting_functions": not ref_arg_free,
                                               "reference_variance_persisted_in_shards": False,
                                               "used_for_fitting_or_selection": False},
            "metric_names": METRIC_NAMES, "diagnostic_names": DIAG_NAMES,
            "group_keys": group_keys, "condition_summaries": condition_summaries,
            "alpha_boundary_and_df_diagnostics": alpha_diag,
            "constant_weak_prediction_diagnostics": const_diag_summary,
            "analysis_results": analysis_results,
            "pretrained_reuse_verification": {
                "p6b1_identity_hashes_verified": True,
                "p6b1_feature_caches_verified_aliases": 15,
                "p6b1_common_reference_denominator_match_all_universes": True,
                "p6b1_pretrained_prediction_shards_verified": 8,
                "records_rescored": reuse_counts["records_rescored"],
                "scan_predictions_scored": reuse_counts["scan_predictions_scored"],
                "condition_groups_verified": reuse_counts["condition_groups_verified"],
                "metric_compare_elements": reuse_counts["metric_compare_elements"],
                "rescoring_max_differences": re_max,
                "reused_condition_groups": 16,
                "pretrained_refit_performed": False,
            },
            "scoring_arrays_private_file": "scoring_arrays_private.npz",
            "scoring_arrays_private_sha256": sha256_file(arrays_path),
            "target_arrays_persisted_to_disk_by_scoring": False,
            "development_access": False, "locked_test_access": False,
            "runtime": {"wall_seconds": float(wall), "process_cpu_seconds": float(time.process_time() - cpu_start),
                        "max_rss_kb": int(usage.ru_maxrss), "allocated_cpu_core_hours_wall_based": float(wall / 3600.0),
                        "private_storage_current_p6c_root": storage},
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        }
        write_json(out_path, private_result, private=True)
        ledger = append_p6c_resource_event(root, {
            "phase": "p6c_scoring", "job": "p6c_score", "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "wall_seconds": float(wall), "allocated_cpu_core_hours": float(wall / 3600.0),
            "allocated_gpu_hours": 0.0, "success": True, "error": None,
        })
        if not (ledger["within_cpu_cap"] and ledger["within_gpu_cap"] and ledger["within_storage_cap"]):
            raise P6CError("CUMULATIVE P6-C CPU/GPU/STORAGE CAP EXCEEDED AFTER SCORING; STOP")
        success = True
        print(json.dumps({"status": "PASS", "phase": "p6c_scoring", "condition_groups": 96,
                          "random_condition_groups": 80, "pretrained_reused_groups": 16,
                          "records_scored": scored_records, "pretrained_records_rescored": reuse_counts["records_rescored"],
                          "wall_seconds": round(float(wall), 3),
                          "cumulative_cpu_core_hours": round(ledger["cumulative_allocated_cpu_core_hours"], 4),
                          "cumulative_gpu_hours": round(ledger["cumulative_allocated_gpu_hours"], 4),
                          "private_storage_apparent_bytes": storage["apparent_bytes"]}, sort_keys=True))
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
                        "phase": "p6c_scoring_failed", "job": "p6c_score",
                        "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                        "allocated_cpu_core_hours": float(wall / 3600.0), "allocated_gpu_hours": 0.0,
                        "success": False, "error": error_msg,
                    })
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
