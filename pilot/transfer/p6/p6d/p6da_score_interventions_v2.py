#!/usr/bin/env python3
"""P6-D-A Task 2 production scoring of the amended transductive and UBM-alternative interventions.

Two-pass fail-closed workflow:
1. Validate all sealed transductive (4,320 scan-specific model) and UBM-alternative
   (192 allocation-specific model) shards/metadata/artifacts/predictions without
   reading BOLD targets.
2. Load evaluator-only training-role targets, verify common-reference denominators
   against P6-B1, score all 24 transductive + 4 UBM-alternative condition groups with
   frozen scan->participant->draw->participant aggregation, and compute bounded
   descriptive intervention/decomposition comparisons. Targets are never passed to
   fitting/extraction.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[3]
for _d in (str(HERE), str(WORKTREE / "pilot/transfer/p6/p6b1"), str(WORKTREE / "pilot/transfer/p6/p6c"), str(WORKTREE / "pilot/transfer/p6/p6a1")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from p6da_common import (BUDGETS, NS, PRIMARY_DIMS, PRIMARY_VARIANTS, P6DA_CONFIG_PATH, P6DAError,
                         append_p6da_resource_event, load_json, load_p6b1_selected_alpha_A,
                         load_p6da_predeclaration, load_targets, now, p6b1_shard_paths, p6d_allocations,
                         measure_storage, sha256_file, verify_p6da_config, verify_p6da_preaccess_freeze,
                         verify_p6da_role_binding, verify_reuse_file, write_json)

METRIC_NAMES = ["common_reference_nmse", "raw_mse", "pearson_r", "r2_eval", "bias",
                "prediction_variance", "target_variance", "budget_local_nmse",
                "B2_var", "A2_var", "U_var", "S2_var", "R_var"]
COUNT_DIAG_NAMES = ["constant_prediction_roi_count", "near_constant_prediction_roi_count", "weak_pearson_roi_count"]
CALIB_DIAG_NAMES = ["calibration_slope_pred_on_target", "calibration_intercept_pred_on_target"]
DIAG_NAMES = COUNT_DIAG_NAMES + CALIB_DIAG_NAMES
SUPPORT_COUNT = 501


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _array_view(mm: np.memmap, entry: Mapping[str, Any], label: str) -> np.ndarray:
    dtype = np.dtype(entry["dtype"])
    shape = tuple(int(x) for x in entry["shape"])
    off = int(entry["offset"]); nb = int(entry["nbytes"])
    if off < 0 or nb <= 0 or off + nb > mm.shape[0]:
        raise P6DAError(f"invalid array offset/length for {label}")
    if int(np.prod(shape)) * dtype.itemsize != nb:
        raise P6DAError(f"array shape/bytes mismatch for {label}")
    return np.frombuffer(mm[off:off + nb], dtype=dtype, count=int(np.prod(shape))).reshape(shape)


def _summ(v: Any, include_values: bool = False) -> dict[str, Any]:
    a = np.asarray(v, dtype=np.float64).reshape(-1)
    if a.size == 0:
        return {"mean": None, "sd_population": None, "sd_sample": None, "median": None,
                "min": None, "max": None, "q25": None, "q75": None, "n": 0}
    if not np.isfinite(a).all():
        raise P6DAError("non-finite summary input")
    out = {"mean": float(np.mean(a)), "sd_population": float(np.std(a, ddof=0)),
           "sd_sample": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
           "median": float(np.median(a)), "min": float(np.min(a)), "max": float(np.max(a)),
           "q25": float(np.percentile(a, 25)), "q75": float(np.percentile(a, 75)),
           "negative_count": int(np.sum(a < 0.0)), "positive_count": int(np.sum(a > 0.0)),
           "n": int(a.size)}
    if include_values:
        out["sorted_anonymized_values"] = [float(x) for x in sorted(a.tolist())]
    return out


def _scan_metrics(P: np.ndarray, Y: np.ndarray, ref_var: np.ndarray, fit_var: np.ndarray) -> tuple[dict[str, float], dict[str, float], np.ndarray]:
    P = np.asarray(P, dtype=np.float64); Y = np.asarray(Y, dtype=np.float64)
    if P.shape != (SUPPORT_COUNT, 64) or Y.shape != (SUPPORT_COUNT, 64) or not (np.isfinite(P).all() and np.isfinite(Y).all()):
        raise P6DAError("invalid scan prediction/target")
    ref = np.asarray(ref_var, dtype=np.float64); fitv = np.asarray(fit_var, dtype=np.float64)
    if ref.shape != (64,) or fitv.shape != (64,) or not (np.isfinite(ref).all() and np.isfinite(fitv).all()) or np.any(ref <= 1e-12) or np.any(fitv <= 1e-12):
        raise P6DAError("invalid reference or budget-local variance")
    err = Y - P
    mse_roi = np.mean(err * err, axis=0)
    mu_p = P.mean(axis=0); mu_y = Y.mean(axis=0)
    dp = P - mu_p[None, :]; dy = Y - mu_y[None, :]
    var_p = np.mean(dp * dp, axis=0); var_y = np.mean(dy * dy, axis=0)
    if np.any(var_y <= 1e-12):
        raise P6DAError("near-constant target ROI fails closed")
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
        raise P6DAError("decomposition closure failure")
    out = {
        "common_reference_nmse": nmse, "raw_mse": float(np.mean(mse_roi)),
        "pearson_r": float(np.mean(pear)), "r2_eval": float(np.mean(r2)),
        "bias": float(np.mean(bias_roi)), "prediction_variance": float(np.mean(var_p)),
        "target_variance": float(np.mean(var_y)), "budget_local_nmse": float(np.mean(mse_roi / fitv)),
        "B2_var": b2, "A2_var": a2, "U_var": u, "S2_var": s2, "R_var": rterm,
    }
    cov_py = cov
    var_y_safe = np.where(var_y > 0.0, var_y, 1.0)
    slope_roi = np.where(var_y > 0.0, cov_py / var_y_safe, 0.0)
    intercept_roi = mu_p - slope_roi * mu_y
    diag = {
        "constant_prediction_roi_count": float(np.sum(var_p <= 1e-24)),
        "near_constant_prediction_roi_count": float(np.sum(var_p <= 1e-12)),
        "weak_pearson_roi_count": float(np.sum(np.abs(pear) < 0.05)),
        "calibration_slope_pred_on_target": float(np.mean(slope_roi)),
        "calibration_intercept_pred_on_target": float(np.mean(intercept_roi)),
    }
    return out, diag, nmse_roi


def _diag_summary(arr: np.ndarray, is_calibration: bool = False) -> dict[str, Any]:
    a = np.asarray(arr, dtype=np.float64)
    if a.shape != (12, 12) or not np.isfinite(a).all():
        raise P6DAError("invalid diagnostic array")
    flat = a.reshape(-1)
    if is_calibration:
        return {"mean": float(np.mean(flat)), "sd_population": float(np.std(flat, ddof=0)),
                "sd_sample": float(np.std(flat, ddof=1)), "median": float(np.median(flat)),
                "min": float(np.min(flat)), "max": float(np.max(flat)), "n": int(flat.size)}
    tot = 12 * 12 * 64
    return {"mean_per_scan_roi_count": float(np.mean(flat)), "sd_population": float(np.std(flat, ddof=0)),
            "median": float(np.median(flat)), "min": float(np.min(flat)), "max": float(np.max(flat)),
            "sum_across_draws_participants": float(np.sum(flat)), "possible_scan_roi_total": int(tot),
            "fraction_of_scan_rois": float(np.sum(flat) / float(tot)),
            "participant_condition_entries_gt_zero": int(np.sum(flat > 0.0)), "n_entries": int(flat.size)}


def _condition_metric_key(k: Mapping[str, Any]) -> str:
    return f"{k['group']}|{k['variant']}|{k['arm']}|{k['pca_rank']}|B{k['budget']}|N{k['n_participants']}"


def _fold_draw_I(arr_t: Mapping[str, np.ndarray], arr_c1: Mapping[str, np.ndarray], it3: int, it9: int, ir3: int, ir9: int,
                  participant_universe: Mapping[int, int]) -> dict[str, Any]:
    def _vals(m: str):
        Gt_p = arr_t[m][it3].mean(axis=0) - arr_t[m][it9].mean(axis=0)
        Gc_p = arr_c1[m][ir3].mean(axis=0) - arr_c1[m][ir9].mean(axis=0)
        I_p = Gt_p - Gc_p
        Gt_draw = np.asarray([float(arr_t[m][it3, d].mean() - arr_t[m][it9, d].mean()) for d in range(12)])
        Gc_draw = np.asarray([float(arr_c1[m][ir3, d].mean() - arr_c1[m][ir9, d].mean()) for d in range(12)])
        I_draw = Gt_draw - Gc_draw
        fold_means = [float(np.mean([I_p[p] for p in range(12) if participant_universe[p] == u])) for u in range(4)]
        loo = [float(np.mean(np.delete(I_p, i))) for i in range(12)]
        louo = [float(np.mean([I_p[p] for p in range(12) if participant_universe[p] != u])) for u in range(4)]
        return {"G_target": _summ(Gt_p, include_values=True), "G_ref_C1": _summ(Gc_p, include_values=True),
                "I": _summ(I_p, include_values=True), "I_fold_means_u0_to_u3": fold_means,
                "I_fold_mean_range": [float(min(fold_means)), float(max(fold_means))],
                "I_fold_mean_sd_sample": float(np.std(fold_means, ddof=1)),
                "G_target_per_draw": [float(x) for x in Gt_draw], "G_ref_C1_per_draw": [float(x) for x in Gc_draw],
                "I_per_draw": [float(x) for x in I_draw],
                "I_per_draw_range": [float(min(I_draw)), float(max(I_draw))],
                "I_per_draw_sd_sample": float(np.std(I_draw, ddof=1)),
                "leave_one_participant_out_means": loo,
                "leave_one_universe_out_means_u0_to_u3": louo,
                "negative_participant_count": int(np.sum(I_p < 0.0)),
                "positive_participant_count": int(np.sum(I_p > 0.0)),
                "fold_means_all_negative": bool(all(x < 0.0 for x in fold_means))}
    return {m: _vals(m) for m in METRIC_NAMES}


def _condition_change(metric_arrays: Mapping[str, np.ndarray], arr_t: Mapping[str, np.ndarray], arr_b: Mapping[str, np.ndarray],
                      idx_t: int, idx_b: int) -> dict[str, Any]:
    out = {}
    for m in METRIC_NAMES:
        t_p = arr_t[m][idx_t].mean(axis=0)
        b_p = arr_b[m][idx_b].mean(axis=0)
        delta = t_p - b_p
        out[m] = {"intervention": _summ(t_p), "baseline": _summ(b_p), "delta": _summ(delta, include_values=True)}
    return out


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
        manifest = load_json(WORKTREE / "pilot/transfer/p6/p6b0/P6B0_ALLOCATION_MANIFEST.json")
        allocs = p6d_allocations(manifest); alloc_by_id = {str(a["allocation_id"]): a for a in allocs}
        cfg_sha = sha256_file(P6DA_CONFIG_PATH); freeze_sha = sha256_file(HERE / "P6DA_PREACCESS_FREEZE.json")
        trans_run_path = root / "results" / "transductive_run_private.json"
        ubm_run_path = root / "results" / "ubm_alternative_run_private.json"
        ubm_pre_path = root / "extraction" / "ubm_filtered_base_private.json"
        for p in (trans_run_path, ubm_run_path, ubm_pre_path):
            if not p.is_file() or p.is_symlink():
                raise P6DAError(f"required private Task-2 receipt missing: {p.name}")
        transc = load_json(trans_run_path); ubmr = load_json(ubm_run_path); ubmp = load_json(ubm_pre_path)
        if (transc.get("schema") != "p6da-transductive-run-private-v1" or transc.get("stage") != "P6-D-A"
                or int(transc.get("outer_model_count", -1)) != 4320 or int(transc.get("shard_count", -1)) != 24
                or transc.get("config_sha256") != cfg_sha or transc.get("preaccess_freeze_sha256") != freeze_sha):
            raise P6DAError("transductive run receipt invalid")
        if (ubmr.get("schema") != "p6da-ubm-alternative-run-private-v1" or ubmr.get("stage") != "P6-D-A"
                or int(ubmr.get("outer_model_count", -1)) != 192 or int(ubmr.get("shard_count", -1)) != 192
                or ubmr.get("config_sha256") != cfg_sha or ubmr.get("preaccess_freeze_sha256") != freeze_sha):
            raise P6DAError("UBM alternative run receipt invalid")
        if (ubmp.get("schema") != "p6da-ubm-filtered-base-private-v1" or ubmp.get("config_sha256") != cfg_sha
                or ubmp.get("target_source_opened") is not False or sorted(ubmp.get("aliases", [])) != list(rb["all_scan_aliases"])):
            raise P6DAError("UBM filtered-base private receipt invalid")
        for sr in transc.get("shard_receipts", []):
            if sr.get("schema") != "p6da-shard-receipt-v1" or int(sr.get("record_count", -1)) < 1:
                raise P6DAError("transductive shard receipt malformed")
        if len(transc.get("shard_receipts", [])) != 24:
            raise P6DAError("transductive shard receipt count != 24")
        if len(ubmr.get("shard_receipts", [])) != 192:
            raise P6DAError("UBM alternative shard receipt count != 192")
        out_priv = root / "results" / "task2_interventions_private.json"
        out_arr = root / "results" / "task2_scoring_arrays_private.npz"
        pub_path = HERE / "P6DA_INTERVENTION_RESULTS.json"
        for p in (out_priv, out_arr, pub_path):
            if p.exists() or p.is_symlink():
                raise P6DAError(f"refusing overwrite existing Task-2 scoring artifact {p.name}")

        # Expected condition groups: 24 transductive + 4 UBM alternative = 28.
        trans_group_keys = [{"group": "transductive", "variant": v, "arm": "A", "pca_rank": None,
                             "budget": int(b), "n_participants": int(n)}
                            for v in PRIMARY_VARIANTS for b in BUDGETS for n in NS]
        ubm_group_keys = [{"group": "ubm_alternative", "variant": "M1_ordered", "arm": "A", "pca_rank": None,
                           "budget": int(b), "n_participants": int(n)} for b in BUDGETS for n in NS]
        group_keys = trans_group_keys + ubm_group_keys
        if len(group_keys) != 28:
            raise P6DAError("condition group count != 28")
        gindex = {(k["group"], k["variant"], k["arm"], k["pca_rank"], int(k["budget"]), int(k["n_participants"])): i
                  for i, k in enumerate(group_keys)}
        if len(gindex) != 28:
            raise P6DAError("duplicate condition group key")

        # Frozen P6-B1 Arm A alpha lookup for every primary variant/universe.
        alpha_maps = {v: {} for v in PRIMARY_VARIANTS}
        for v in PRIMARY_VARIANTS:
            for u in range(4):
                alpha_maps[v].update(load_p6b1_selected_alpha_A(pre, v, u))

        # ------------------- PASS 1: sealed artifact/prediction validation (no targets) -------------------
        pv_stats = {"transductive_records_checked": 0, "transductive_arrays_checked": 0, "transductive_predictions_checked": 0,
                    "ubm_alternative_records_checked": 0, "ubm_alternative_arrays_checked": 0, "ubm_alternative_predictions_checked": 0,
                    "transductive_shards_verified": 0, "ubm_alternative_shards_verified": 0,
                    "targets_loaded_before_validation": False, "total_artifact_bytes": 0, "total_prediction_bytes": 0}
        # Build shard plans and validate files/hashes/indexes/records/arrays.
        trans_plans: dict[tuple[str, int], dict[str, Any]] = {}
        expected_trans = set()
        for v in PRIMARY_VARIANTS:
            d = PRIMARY_DIMS[v]
            for u in range(4):
                held_expected = list(rb["folds_by_universe"][str(u)]["held_scans"])
                srlist = [sr for sr in transc["shard_receipts"] if sr.get("variant") == v and int(sr.get("universe", -1)) == u and sr.get("subkind") == "transductive"]
                if len(srlist) != 1:
                    raise P6DAError(f"transductive shard receipt lookup !=1 {v}/u{u}")
                sr = srlist[0]
                rels = {k: str(sr.get(k)) for k in ("artifact_index_relative", "artifact_bin_relative", "prediction_index_relative", "prediction_bin_relative")}
                for rel in rels.values():
                    if Path(rel).is_absolute() or ".." in Path(rel).parts:
                        raise P6DAError("unsafe transductive shard relative path")
                pidx = root / rels["artifact_index_relative"]; pbin = root / rels["artifact_bin_relative"]
                ppidx = root / rels["prediction_index_relative"]; ppbin = root / rels["prediction_bin_relative"]
                for p in (pidx, pbin, ppidx, ppbin):
                    if not p.is_file() or p.is_symlink():
                        raise P6DAError(f"transductive shard file missing/symlinked {v}/u{u}")
                if sha256_file(pidx) != sr.get("index_sha256") or sha256_file(pbin) != sr.get("artifact_sha256"):
                    raise P6DAError(f"transductive artifact shard hash mismatch {v}/u{u}")
                if sha256_file(ppidx) != sr.get("prediction_index_sha256") or sha256_file(ppbin) != sr.get("prediction_sha256"):
                    raise P6DAError(f"transductive prediction shard hash mismatch {v}/u{u}")
                idx = load_json(pidx); pidxobj = load_json(ppidx)
                if (idx.get("schema") != "p6da-fit-artifact-shard-index-v1" or idx.get("subkind") != "transductive"
                        or idx.get("variant") != v or int(idx.get("universe", -1)) != u or pidxobj.get("schema") != "p6da-prediction-shard-index-v1"):
                    raise P6DAError(f"transductive shard index identity invalid {v}/u{u}")
                recs = idx.get("records", [])
                if len(recs) != int(sr["record_count"]) or int(pidxobj.get("record_count", -1)) != len(recs):
                    raise P6DAError(f"transductive shard record count mismatch {v}/u{u}")
                if pbin.stat().st_size != int(sr["artifact_bytes"]) or ppbin.stat().st_size != int(sr["prediction_bytes"]):
                    raise P6DAError(f"transductive shard byte size mismatch {v}/u{u}")
                pv_stats["transductive_shards_verified"] += 1
                pv_stats["total_artifact_bytes"] += int(pbin.stat().st_size); pv_stats["total_prediction_bytes"] += int(ppbin.stat().st_size)
                mm_art = np.memmap(pbin, dtype=np.uint8, mode="r"); mm_pred = np.memmap(ppbin, dtype=np.uint8, mode="r")
                try:
                    art_cov = np.zeros(int(sr["artifact_bytes"]), dtype=np.uint8)
                    pred_cov = np.zeros(int(sr["prediction_bytes"]), dtype=np.uint8)
                    for ridx, rec in enumerate(recs):
                        if rec.get("schema") != "p6da-transductive-scan-fit-record-meta-v1" or rec.get("stage") != "P6-D-A":
                            raise P6DAError("transductive record meta schema invalid")
                        aid = str(rec.get("allocation_id", ""))
                        if aid not in alloc_by_id:
                            raise P6DAError("transductive record allocation unknown")
                        alloc = alloc_by_id[aid]
                        if str(rec.get("variant")) != v or int(rec.get("universe", -1)) != u:
                            raise P6DAError("transductive record representation/universe mismatch")
                        if (int(rec.get("draw", -1)) != int(alloc["draw"]) or int(rec.get("budget", -1)) != int(alloc["budget"])
                                or int(rec.get("n_participants", -1)) != int(alloc["n_participants"])
                                or int(rec.get("frames_per_participant", -1)) != int(alloc["frames_per_participant"])
                                or str(rec.get("inner_partition_key")) != str(alloc["inner_partition_key"])):
                            raise P6DAError("transductive record allocation scalar mismatch")
                        h_alias = str(rec.get("held_scan_alias"))
                        if h_alias not in held_expected:
                            raise P6DAError("transductive record held scan not outer-held")
                        if str(rec.get("held_participant_alias")) != rb["scan_alias_to_participant_alias"][h_alias]:
                            raise P6DAError("transductive record held participant mismatch")
                        slots = [int(s) for s in alloc["sorted_slots"]]
                        seg_by_slot = {int(s["slot"]): s for s in alloc["slot_segments"]}
                        slot_map = {int(s["slot"]): str(s["fit_scan_alias"]) for s in rb["slot_by_universe"][str(u)]}
                        exp_fit_aliases = sorted(slot_map[s] for s in slots)
                        if list(rec.get("fit_scan_aliases", [])) != exp_fit_aliases or set(exp_fit_aliases) & set(held_expected):
                            raise P6DAError("transductive record fit/held scan isolation mismatch")
                        exp_slot_items = [{"slot": int(s), "alias": slot_map[int(s)], "segment": seg_by_slot[int(s)]} for s in slots]
                        if rec.get("slot_items") != exp_slot_items:
                            raise P6DAError("transductive record slot items mismatch")
                        if float(rec.get("selected_alpha_normalized", -1.0)) != float(alpha_maps[v][aid]):
                            raise P6DAError("transductive record frozen alpha mismatch")
                        if (int(rec.get("n_fit_rows", -1)) != int(alloc["budget"]) or int(rec.get("n_features", -1)) != d
                                or int(rec.get("design_dimension", -1)) != d or int(rec.get("eval_scaler_frame_count", -1)) != SUPPORT_COUNT
                                or str(rec.get("eval_scaler_scan_alias")) != h_alias or rec.get("deployable") is not False
                                or rec.get("non_deployable_retrospective_transductive") is not True
                                or rec.get("eval_scaler_fit_on_eeg_features_only") is not True
                                or rec.get("held_target_access_during_scaling_fitting_prediction") is not False
                                or rec.get("amendment") != "P6-D-A A1"):
                            raise P6DAError("transductive record contract metadata mismatch")
                        aa = rec.get("artifact_arrays", {})
                        expected_keys = {"feature_mean", "feature_scale", "singular_values", "coef", "intercept"}
                        if set(aa) != expected_keys:
                            raise P6DAError("transductive artifact array key set mismatch")
                        for name, entry in aa.items():
                            off = int(entry["offset"]); nb = int(entry["nbytes"])
                            if off < 0 or nb <= 0 or off + nb > len(art_cov) or art_cov[off:off + nb].any():
                                raise P6DAError("transductive artifact array bounds/overlap invalid")
                            art_cov[off:off + nb] = 1
                            arr = _array_view(mm_art, entry, f"transductive/{v}/u{u}/{aid}/{name}")
                            if not np.isfinite(arr).all():
                                raise P6DAError("non-finite transductive artifact array")
                            shp = tuple(int(x) for x in entry["shape"])
                            if name in ("feature_mean", "feature_scale") and shp != (d,):
                                raise P6DAError("transductive scaler array shape invalid")
                            if name == "singular_values" and (arr.ndim != 1 or arr.size != min(int(alloc["budget"]), d) or np.any(arr < 0)):
                                raise P6DAError("transductive singular_values invalid")
                            if name == "coef" and shp != (d, 64):
                                raise P6DAError("transductive coef shape invalid")
                            if name == "intercept" and shp != (64,):
                                raise P6DAError("transductive intercept shape invalid")
                            pv_stats["transductive_arrays_checked"] += 1
                        pe = rec.get("prediction", {})
                        if set(pe) != {"offset", "nbytes", "shape", "dtype"}:
                            raise P6DAError("transductive prediction index entry malformed")
                        poff = int(pe["offset"]); pnb = int(pe["nbytes"])
                        if poff < 0 or pnb <= 0 or poff + pnb > len(pred_cov) or pred_cov[poff:poff + pnb].any():
                            raise P6DAError("transductive prediction bounds/overlap invalid")
                        pred_cov[poff:poff + pnb] = 1
                        pred = _array_view(mm_pred, pe, "transductive_prediction")
                        if pred.shape != (SUPPORT_COUNT, 64) or pred.dtype != np.float32 or not np.isfinite(pred).all():
                            raise P6DAError("transductive prediction shape/dtype/finiteness invalid")
                        pv_stats["transductive_predictions_checked"] += 1; pv_stats["transductive_records_checked"] += 1
                        key = (v, aid, h_alias)
                        if key in expected_trans:
                            raise P6DAError("duplicate transductive record key")
                        expected_trans.add(key)
                    if not art_cov.all() or not pred_cov.all():
                        raise P6DAError("transductive shard binary has unconsumed bytes")
                finally:
                    del mm_art, mm_pred
                trans_plans[(v, u)] = {"index": idx, "idx_path": pidx, "art_bin": pbin, "pred_bin": ppbin}
        # Expected transductive record coverage.
        exp_trans = set()
        for v in PRIMARY_VARIANTS:
            for alloc in allocs:
                u = int(alloc["universe"])
                for h in rb["folds_by_universe"][str(u)]["held_scans"]:
                    exp_trans.add((v, str(alloc["allocation_id"]), str(h)))
        if expected_trans != exp_trans or len(expected_trans) != 4320:
            raise P6DAError(f"transductive record coverage mismatch {len(expected_trans)} != 4320")
        if pv_stats["transductive_records_checked"] != 4320:
            raise P6DAError("transductive checked record count != 4320")

        # Validate UBM alternative shards.
        ubm_plans: dict[str, dict[str, Any]] = {}
        expected_ubm = set()
        for sr in ubmr["shard_receipts"]:
            if sr.get("schema") != "p6da-shard-receipt-v1" or sr.get("subkind") != "ubm_alternative":
                raise P6DAError("UBM shard receipt malformed")
            aid = str(sr.get("variant")); u = int(sr.get("universe", -1))
            if aid not in alloc_by_id or u != int(alloc_by_id[aid]["universe"]):
                raise P6DAError("UBM shard receipt allocation identity invalid")
            if aid in ubm_plans:
                raise P6DAError("duplicate UBM shard receipt")
            rels = {k: str(sr.get(k)) for k in ("artifact_index_relative", "artifact_bin_relative", "prediction_index_relative", "prediction_bin_relative")}
            for rel in rels.values():
                if Path(rel).is_absolute() or ".." in Path(rel).parts:
                    raise P6DAError("unsafe UBM shard relative path")
            pidx = root / rels["artifact_index_relative"]; pbin = root / rels["artifact_bin_relative"]
            ppidx = root / rels["prediction_index_relative"]; ppbin = root / rels["prediction_bin_relative"]
            for p in (pidx, pbin, ppidx, ppbin):
                if not p.is_file() or p.is_symlink():
                    raise P6DAError(f"UBM shard file missing/symlinked {aid}")
            if sha256_file(pidx) != sr.get("index_sha256") or sha256_file(pbin) != sr.get("artifact_sha256"):
                raise P6DAError(f"UBM artifact shard hash mismatch {aid}")
            if sha256_file(ppidx) != sr.get("prediction_index_sha256") or sha256_file(ppbin) != sr.get("prediction_sha256"):
                raise P6DAError(f"UBM prediction shard hash mismatch {aid}")
            idx = load_json(pidx); pidxobj = load_json(ppidx)
            if (idx.get("schema") != "p6da-fit-artifact-shard-index-v1" or idx.get("subkind") != "ubm_alternative"
                    or idx.get("variant") != aid or int(idx.get("universe", -1)) != u
                    or pidxobj.get("schema") != "p6da-prediction-shard-index-v1"):
                raise P6DAError(f"UBM shard index identity invalid {aid}")
            recs = idx.get("records", [])
            if len(recs) != 1 or int(sr.get("record_count", -1)) != 1 or int(pidxobj.get("record_count", -1)) != 1:
                raise P6DAError("UBM shard record count != 1")
            if pbin.stat().st_size != int(sr["artifact_bytes"]) or ppbin.stat().st_size != int(sr["prediction_bytes"]):
                raise P6DAError("UBM shard byte size mismatch")
            pv_stats["ubm_alternative_shards_verified"] += 1
            pv_stats["total_artifact_bytes"] += int(pbin.stat().st_size); pv_stats["total_prediction_bytes"] += int(ppbin.stat().st_size)
            rec = recs[0]; alloc = alloc_by_id[aid]
            if rec.get("schema") != "p6da-ubm-alternative-fit-record-meta-v1" or rec.get("stage") != "P6-D-A":
                raise P6DAError("UBM record meta schema invalid")
            held_expected = list(rb["folds_by_universe"][str(u)]["held_scans"])
            slots = [int(s) for s in alloc["sorted_slots"]]
            seg_by_slot = {int(s["slot"]): s for s in alloc["slot_segments"]}
            slot_map = {int(s["slot"]): str(s["fit_scan_alias"]) for s in rb["slot_by_universe"][str(u)]}
            exp_fit_aliases = sorted(slot_map[s] for s in slots)
            exp_slot_items = [{"slot": int(s), "alias": slot_map[int(s)], "start": int(seg_by_slot[int(s)]["start"]),
                               "end": int(seg_by_slot[int(s)]["end_exclusive"])} for s in slots]
            if (str(rec.get("allocation_id")) != aid or str(rec.get("variant")) != "M1_ordered" or int(rec.get("universe", -1)) != u
                    or int(rec.get("draw", -1)) != int(alloc["draw"]) or int(rec.get("budget", -1)) != int(alloc["budget"])
                    or int(rec.get("n_participants", -1)) != int(alloc["n_participants"])
                    or int(rec.get("frames_per_participant", -1)) != int(alloc["frames_per_participant"])
                    or str(rec.get("inner_partition_key")) != str(alloc["inner_partition_key"])
                    or list(rec.get("held_scan_aliases", [])) != held_expected
                    or list(rec.get("fit_scan_aliases", [])) != exp_fit_aliases
                    or rec.get("slot_items") != exp_slot_items
                    or set(exp_fit_aliases) & set(held_expected)
                    or float(rec.get("selected_alpha_normalized", -1.0)) != float(alpha_maps["M1_ordered"][aid])
                    or int(rec.get("n_fit_rows", -1)) != int(alloc["budget"]) or int(rec.get("n_features", -1)) != 1536
                    or int(rec.get("design_dimension", -1)) != 1536
                    or rec.get("deployable") is not False or rec.get("training_only_scaler_sensitivity") is not True
                    or rec.get("universal_full_record_preprocessing_distinguished") is not True
                    or rec.get("target_access_during_scaler_extraction_or_fitting") is not False
                    or rec.get("amendment") != "P6-D-A A2"):
                raise P6DAError("UBM record metadata identity/contract mismatch")
            cache_path = root / "features" / "ubm_alternative" / f"{aid}.npz"
            meta_path = root / "features" / "ubm_alternative" / f"{aid}.meta.json"
            if not cache_path.is_file() or cache_path.is_symlink() or not meta_path.is_file() or meta_path.is_symlink():
                raise P6DAError("UBM alternative feature cache/meta missing")
            fmeta = load_json(meta_path)
            if (fmeta.get("schema") != "p6da-ubm-alternative-feature-cache-v1" or fmeta.get("allocation_id") != aid
                    or fmeta.get("variant") != "M1_ordered" or int(fmeta.get("universe", -1)) != u
                    or fmeta.get("slot_items") != rec.get("slot_items")
                    or list(fmeta.get("held_aliases", [])) != held_expected
                    or fmeta.get("target_source_opened") is not False or fmeta.get("held_target_opened") is not False
                    or sha256_file(cache_path) != fmeta.get("sha256") or cache_path.stat().st_size != int(fmeta.get("bytes", -1))
                    or rec.get("feature_cache_sha256_private") != fmeta.get("sha256")):
                raise P6DAError("UBM feature cache identity/hash mismatch")
            if len(fmeta.get("scaler_center", [])) != 19 or len(fmeta.get("scaler_scale", [])) != 19 or int(fmeta.get("scaler_diagnostics", {}).get("unique_sample_count", -1)) <= 0:
                raise P6DAError("UBM scaler metadata invalid")
            mm_art = np.memmap(pbin, dtype=np.uint8, mode="r"); mm_pred = np.memmap(ppbin, dtype=np.uint8, mode="r")
            try:
                art_cov = np.zeros(int(sr["artifact_bytes"]), dtype=np.uint8); pred_cov = np.zeros(int(sr["prediction_bytes"]), dtype=np.uint8)
                aa = rec.get("artifact_arrays", {})
                if set(aa) != {"feature_mean", "feature_scale", "singular_values", "coef", "intercept"}:
                    raise P6DAError("UBM artifact array keys mismatch")
                for name, entry in aa.items():
                    off = int(entry["offset"]); nb = int(entry["nbytes"])
                    if off < 0 or nb <= 0 or off + nb > len(art_cov) or art_cov[off:off + nb].any():
                        raise P6DAError("UBM artifact array bounds/overlap invalid")
                    art_cov[off:off + nb] = 1
                    arr = _array_view(mm_art, entry, f"ubm_alt/{aid}/{name}")
                    if not np.isfinite(arr).all():
                        raise P6DAError("non-finite UBM artifact array")
                    shp = tuple(int(x) for x in entry["shape"])
                    if name in ("feature_mean", "feature_scale") and shp != (1536,):
                        raise P6DAError("UBM scaler array shape invalid")
                    if name == "singular_values" and (arr.ndim != 1 or arr.size != min(int(alloc["budget"]), 1536) or np.any(arr < 0)):
                        raise P6DAError("UBM singular_values invalid")
                    if name == "coef" and shp != (1536, 64):
                        raise P6DAError("UBM coef shape invalid")
                    if name == "intercept" and shp != (64,):
                        raise P6DAError("UBM intercept shape invalid")
                    pv_stats["ubm_alternative_arrays_checked"] += 1
                pe = rec.get("prediction", {})
                if set(pe) != {"offset", "nbytes", "shape", "dtype"}:
                    raise P6DAError("UBM prediction index entry malformed")
                poff = int(pe["offset"]); pnb = int(pe["nbytes"])
                if poff < 0 or pnb <= 0 or poff + pnb > len(pred_cov) or pred_cov[poff:poff + pnb].any():
                    raise P6DAError("UBM prediction bounds/overlap invalid")
                pred_cov[poff:poff + pnb] = 1
                pred = _array_view(mm_pred, pe, "ubm_prediction")
                if pred.shape != (len(held_expected), SUPPORT_COUNT, 64) or pred.dtype != np.float32 or not np.isfinite(pred).all():
                    raise P6DAError("UBM prediction shape/dtype/finiteness invalid")
                if not art_cov.all() or not pred_cov.all():
                    raise P6DAError("UBM shard binary has unconsumed bytes")
                pv_stats["ubm_alternative_predictions_checked"] += 1; pv_stats["ubm_alternative_records_checked"] += 1
            finally:
                del mm_art, mm_pred
            expected_ubm.add(aid)
            ubm_plans[aid] = {"index": idx, "idx_path": pidx, "art_bin": pbin, "pred_bin": ppbin,
                              "universe": u, "allocation": alloc, "receipt": sr}
        if expected_ubm != set(alloc_by_id) or len(expected_ubm) != 192:
            raise P6DAError("UBM alternative record coverage mismatch")
        if pv_stats["ubm_alternative_records_checked"] != 192:
            raise P6DAError("UBM checked record count != 192")
        pv_stats["all_passed"] = True

        # ------------------- PASS 2: load targets, verify denominators, score -------------------
        targets = load_targets(pre, rb)
        b1_res_path = verify_reuse_file(pre, "scoring_results:p6b1")
        b1_arr_path = verify_reuse_file(pre, "scoring_arrays:p6b1")
        b1_res = load_json(b1_res_path)
        with np.load(b1_arr_path, allow_pickle=False) as z:
            b1_arr = {m: np.asarray(z[m], dtype=np.float64) for m in METRIC_NAMES}
        if b1_res.get("schema") != "p6b1-full-scoring-private-v1" or len(b1_res.get("group_keys", [])) != 432:
            raise P6DAError("P6-B1 scoring baseline structure invalid")
        ref_var_by_u: dict[int, np.ndarray] = {}
        ref_summary: dict[str, Any] = {}
        denom_match: dict[str, bool] = {}
        for u in range(4):
            fit_aliases = rb["folds_by_universe"][str(u)]["fit_scans"]
            joined = np.concatenate([targets[a] for a in fit_aliases], axis=0)
            var = joined.var(axis=0, ddof=0)
            if not np.isfinite(var).all() or np.any(var <= 1e-12):
                raise P6DAError("common-reference variance invalid")
            ref_var_by_u[u] = var
            h = hashlib.sha256(var.tobytes()).hexdigest()
            ref_summary[str(u)] = {"fit_scan_count": len(fit_aliases), "fit_participant_count": 9,
                                   "support_frames": SUPPORT_COUNT, "joined_frames": int(len(joined)),
                                   "variance_ddof": 0, "variance_sha256_private": h}
            denom_match[str(u)] = (h == b1_res["common_reference_summary"][str(u)]["variance_sha256_private"])
            if not denom_match[str(u)]:
                raise P6DAError(f"P6-D-A common-reference denominator mismatch P6-B1 universe {u}")
        budget_fit_var: dict[str, np.ndarray] = {}
        for alloc in allocs:
            u = int(alloc["universe"]); aid = str(alloc["allocation_id"])
            slot_map = {int(s["slot"]): str(s["fit_scan_alias"]) for s in rb["slot_by_universe"][str(u)]}
            segs = []
            for seg in alloc["slot_segments"]:
                alias = slot_map[int(seg["slot"])]
                st, en, L = int(seg["start"]), int(seg["end_exclusive"]), int(seg["length"])
                if en - st != L or not (0 <= st < en <= SUPPORT_COUNT):
                    raise P6DAError("allocation segment bounds invalid")
                segs.append(targets[alias][st:en])
            joined = np.concatenate(segs, axis=0)
            if len(joined) != int(alloc["budget"]):
                raise P6DAError("budget-local fit rows != budget")
            var = joined.var(axis=0, ddof=0)
            if not np.isfinite(var).all() or np.any(var <= 1e-12):
                raise P6DAError("budget-local variance invalid")
            budget_fit_var[aid] = var
        p_index = {pa: i for i, pa in enumerate(sorted(rb["participant_alias_to_id"].keys()))}
        participant_universe: dict[int, int] = {}
        for u in range(4):
            for pa in rb["folds_by_universe"][str(u)]["held_participants"]:
                idxp = p_index[pa]
                if idxp in participant_universe:
                    raise P6DAError("participant assigned to multiple universes")
                participant_universe[idxp] = u
        if len(participant_universe) != 12:
            raise P6DAError("participant universe map incomplete")
        metric_arrays = {m: np.full((28, 12, 12), np.nan, dtype=np.float64) for m in METRIC_NAMES}
        diag_arrays = {d: np.full((28, 12, 12), np.nan, dtype=np.float64) for d in DIAG_NAMES}
        closure_max = 0.0
        # Score transductive shards.
        scored_trans_records = 0
        for v in PRIMARY_VARIANTS:
            for u in range(4):
                plan = trans_plans[(v, u)]
                idx = plan["index"]; mm_pred = np.memmap(plan["pred_bin"], dtype=np.uint8, mode="r")
                held_universe = list(rb["folds_by_universe"][str(u)]["held_scans"])
                expected_pidx = {p_index[pa] for pa in rb["folds_by_universe"][str(u)]["held_participants"]}
                bucket_by_alloc: dict[str, dict[int, dict[str, list[float]]]] = {}
                try:
                    for rec in idx["records"]:
                        aid = str(rec["allocation_id"]); alloc = alloc_by_id[aid]
                        h_alias = str(rec["held_scan_alias"])
                        pred = _array_view(mm_pred, rec["prediction"], "transductive_prediction_score")
                        if pred.shape != (SUPPORT_COUNT, 64) or pred.dtype != np.float32 or not np.isfinite(pred).all():
                            raise P6DAError("transductive prediction re-validation failed")
                        md, dg, _ = _scan_metrics(pred, targets[h_alias], ref_var_by_u[u], budget_fit_var[aid])
                        p_alias = rb["scan_alias_to_participant_alias"][h_alias]
                        if p_alias not in rb["folds_by_universe"][str(u)]["held_participants"]:
                            raise P6DAError("held participant not outer-held")
                        pidx = p_index[p_alias]
                        bkt = bucket_by_alloc.setdefault(aid, {}).setdefault(pidx, {m: [] for m in METRIC_NAMES + DIAG_NAMES})
                        for m in METRIC_NAMES:
                            bkt[m].append(md[m])
                        for dn in DIAG_NAMES:
                            bkt[dn].append(dg[dn])
                        scored_trans_records += 1
                finally:
                    del mm_pred
                for aid, part_buckets in bucket_by_alloc.items():
                    alloc = alloc_by_id[aid]
                    if set(part_buckets) != expected_pidx:
                        raise P6DAError(f"transductive allocation participant coverage mismatch {v}/{aid}")
                    gkey = ("transductive", v, "A", None, int(alloc["budget"]), int(alloc["n_participants"]))
                    gi = gindex[gkey]; draw = int(alloc["draw"])
                    for pidx in expected_pidx:
                        if not np.isnan(metric_arrays["common_reference_nmse"][gi, draw, pidx]):
                            raise P6DAError("duplicate transductive metric contribution")
                        for m in METRIC_NAMES:
                            metric_arrays[m][gi, draw, pidx] = float(np.mean(part_buckets[pidx][m]))
                        for dn in DIAG_NAMES:
                            diag_arrays[dn][gi, draw, pidx] = float(np.mean(part_buckets[pidx][dn]))
        if scored_trans_records != 4320:
            raise P6DAError(f"scored transductive records {scored_trans_records} != 4320")
        # Score UBM alternative shards.
        scored_ubm_records = 0
        for aid, plan in sorted(ubm_plans.items()):
            alloc = plan["allocation"]; u = int(plan["universe"]); idx = plan["index"]; rec = idx["records"][0]
            mm_pred = np.memmap(plan["pred_bin"], dtype=np.uint8, mode="r")
            try:
                pred = _array_view(mm_pred, rec["prediction"], "ubm_prediction_score")
                if pred.shape != (len(rec["held_scan_aliases"]), SUPPORT_COUNT, 64) or pred.dtype != np.float32 or not np.isfinite(pred).all():
                    raise P6DAError("UBM prediction re-validation failed")
                per_p = {}
                for hi, h_alias in enumerate(rec["held_scan_aliases"]):
                    p_alias = rb["scan_alias_to_participant_alias"][h_alias]
                    if p_alias not in rb["folds_by_universe"][str(u)]["held_participants"]:
                        raise P6DAError("UBM held participant not outer-held")
                    pidx = p_index[p_alias]
                    md, dg, _ = _scan_metrics(pred[hi], targets[h_alias], ref_var_by_u[u], budget_fit_var[aid])
                    bkt = per_p.setdefault(pidx, {m: [] for m in METRIC_NAMES + DIAG_NAMES})
                    for m in METRIC_NAMES:
                        bkt[m].append(md[m])
                    for dn in DIAG_NAMES:
                        bkt[dn].append(dg[dn])
                expected_pidx = {p_index[pa] for pa in rb["folds_by_universe"][str(u)]["held_participants"]}
                if set(per_p) != expected_pidx:
                    raise P6DAError("UBM allocation participant coverage mismatch")
                gkey = ("ubm_alternative", "M1_ordered", "A", None, int(alloc["budget"]), int(alloc["n_participants"]))
                gi = gindex[gkey]; draw = int(alloc["draw"])
                for pidx in expected_pidx:
                    if not np.isnan(metric_arrays["common_reference_nmse"][gi, draw, pidx]):
                        raise P6DAError("duplicate UBM metric contribution")
                    for m in METRIC_NAMES:
                        metric_arrays[m][gi, draw, pidx] = float(np.mean(per_p[pidx][m]))
                    for dn in DIAG_NAMES:
                        diag_arrays[dn][gi, draw, pidx] = float(np.mean(per_p[pidx][dn]))
                scored_ubm_records += 1
            finally:
                del mm_pred
        if scored_ubm_records != 192:
            raise P6DAError(f"scored UBM records {scored_ubm_records} != 192")
        for m in METRIC_NAMES:
            if np.isnan(metric_arrays[m]).any():
                raise P6DAError(f"Task-2 metric array incomplete {m}")
            if not np.isfinite(metric_arrays[m]).all():
                raise P6DAError(f"Task-2 metric array nonfinite {m}")
        for dn in DIAG_NAMES:
            if np.isnan(diag_arrays[dn]).any() or not np.isfinite(diag_arrays[dn]).all():
                raise P6DAError(f"Task-2 diagnostic array incomplete/nonfinite {dn}")
        closure_max = max(float(np.max(np.abs(metric_arrays["B2_var"] + metric_arrays["A2_var"] + metric_arrays["U_var"] - metric_arrays["common_reference_nmse"]))),
                          float(np.max(np.abs(metric_arrays["B2_var"] + metric_arrays["S2_var"] + metric_arrays["R_var"] - metric_arrays["common_reference_nmse"]))))
        if closure_max > 1e-8:
            raise P6DAError(f"Task-2 decomposition closure exceeded tolerance: {closure_max}")
        np.savez(out_arr, **metric_arrays, **diag_arrays)
        os.chmod(out_arr, 0o600)

        # Baseline P6-B1 primary group index map.
        b1_gindex = {}
        for i, k in enumerate(b1_res["group_keys"]):
            b1_gindex[(k.get("group"), k.get("variant"), k.get("arm"), k.get("pca_rank"), int(k.get("budget", -1)), int(k.get("n_participants", -1)))] = i
        def b1_idx(variant: str, arm: str, budget: int, n: int) -> int:
            key = ("primary", variant, arm, None, int(budget), int(n))
            if key not in b1_gindex:
                raise P6DAError(f"missing P6-B1 baseline group {key}")
            return b1_gindex[key]
        # Condition summaries for 28 groups.
        condition_summaries = {}
        for i, k in enumerate(group_keys):
            ck = _condition_metric_key(k)
            nmse_i = metric_arrays["common_reference_nmse"][i]
            p_vals = nmse_i.mean(axis=0)
            condition_summaries[ck] = {
                "group": k["group"], "variant": k["variant"], "arm": k["arm"], "pca_rank": k["pca_rank"],
                "budget": k["budget"], "n_participants": k["n_participants"],
                "condition_nmse_mean": float(p_vals.mean()),
                "condition_nmse_participant_sd_sample": float(np.std(p_vals, ddof=1)),
                "condition_nmse_participant_values_sorted_anonymized": [float(x) for x in sorted(p_vals.tolist())],
                "condition_nmse_draw_sd_sample": float(np.std(nmse_i.mean(axis=1), ddof=1)),
                "per_draw_condition_mean": [float(x) for x in nmse_i.mean(axis=1).tolist()],
                "metric_means": {m: float(metric_arrays[m][i].mean()) for m in METRIC_NAMES},
                "diagnostic_summaries": {dn: _diag_summary(diag_arrays[dn][i], is_calibration=(dn in CALIB_DIAG_NAMES)) for dn in DIAG_NAMES},
                "decomposition_closure_max_abs": max(
                    float(np.max(np.abs(metric_arrays["B2_var"][i] + metric_arrays["A2_var"][i] + metric_arrays["U_var"][i] - nmse_i))),
                    float(np.max(np.abs(metric_arrays["B2_var"][i] + metric_arrays["S2_var"][i] + metric_arrays["R_var"][i] - nmse_i)))),
            }
        # Transductive analysis.
        trans_change = {}
        for v in PRIMARY_VARIANTS:
            for b in BUDGETS:
                for n in NS:
                    gi = gindex[("transductive", v, "A", None, int(b), int(n))]
                    bi = b1_idx(v, "A", int(b), int(n))
                    trans_change[f"{v}|B{b}|N{n}"] = _condition_change(metric_arrays, metric_arrays, b1_arr, gi, bi)
        trans_interactions = {}
        for fam in ("C2", "F1", "F2", "M1", "M2"):
            rvar = next(v for v in PRIMARY_VARIANTS if v.startswith(fam))
            for b in (1440, 720):
                it3 = gindex[("transductive", rvar, "A", None, int(b), 3)]; it9 = gindex[("transductive", rvar, "A", None, int(b), 9)]
                ic3 = gindex[("transductive", "C1_ordered", "A", None, int(b), 3)]; ic9 = gindex[("transductive", "C1_ordered", "A", None, int(b), 9)]
                ib_t3 = b1_idx(rvar, "A", int(b), 3); ib_t9 = b1_idx(rvar, "A", int(b), 9)
                ib_c3 = b1_idx("C1_ordered", "A", int(b), 3); ib_c9 = b1_idx("C1_ordered", "A", int(b), 9)
                within = _fold_draw_I(metric_arrays, metric_arrays, it3, it9, ic3, ic9, participant_universe)
                baseline = _fold_draw_I({m: b1_arr[m] for m in METRIC_NAMES}, {m: b1_arr[m] for m in METRIC_NAMES}, ib_t3, ib_t9, ib_c3, ib_c9, participant_universe)
                # Cross-reference and delta summaries per metric.
                extra = {}
                for m in METRIC_NAMES:
                    Gt_b_p = b1_arr[m][ib_t3].mean(0) - b1_arr[m][ib_t9].mean(0)
                    Gc_b_p = b1_arr[m][ib_c3].mean(0) - b1_arr[m][ib_c9].mean(0)
                    Gt_t_p = metric_arrays[m][it3].mean(0) - metric_arrays[m][it9].mean(0)
                    Gc_t_p = metric_arrays[m][ic3].mean(0) - metric_arrays[m][ic9].mean(0)
                    I_b_p = Gt_b_p - Gc_b_p; I_t_p = Gt_t_p - Gc_t_p
                    I_cross_p = Gt_t_p - Gc_b_p
                    extra[m] = {
                        "baseline_G_target": _summ(Gt_b_p, include_values=True), "baseline_G_ref_C1": _summ(Gc_b_p, include_values=True),
                        "transductive_G_target": _summ(Gt_t_p, include_values=True), "transductive_G_ref_C1": _summ(Gc_t_p, include_values=True),
                        "baseline_I": _summ(I_b_p, include_values=True), "transductive_I": _summ(I_t_p, include_values=True),
                        "delta_G_target": _summ(Gt_t_p - Gt_b_p, include_values=True),
                        "delta_G_ref_C1": _summ(Gc_t_p - Gc_b_p, include_values=True),
                        "delta_I_within_regime": _summ(I_t_p - I_b_p, include_values=True),
                        "cross_reference_transductive_target_vs_baseline_C1": _summ(I_cross_p, include_values=True),
                        "delta_I_sign_flip_count": int(np.sum(np.sign(I_t_p) != np.sign(I_b_p))),
                    }
                trans_interactions[f"{fam}|B{b}"] = {"baseline": baseline, "transductive": within, "delta_and_reference_sensitivity": extra}
        # UBM alternative analysis.
        ubm_change = {}
        for b in BUDGETS:
            for n in NS:
                gi = gindex[("ubm_alternative", "M1_ordered", "A", None, int(b), int(n))]
                bi = b1_idx("M1_ordered", "A", int(b), int(n))
                ci = b1_idx("C1_ordered", "A", int(b), int(n))
                ubm_change[f"M1_ordered|B{b}|N{n}"] = {
                    "vs_baseline_M1_ordered": _condition_change(metric_arrays, metric_arrays, b1_arr, gi, bi),
                    "vs_baseline_C1_ordered": _condition_change(metric_arrays, metric_arrays, b1_arr, gi, ci),
                }
        ubm_interactions = {}
        for b in (1440, 720):
            it3 = gindex[("ubm_alternative", "M1_ordered", "A", None, int(b), 3)]; it9 = gindex[("ubm_alternative", "M1_ordered", "A", None, int(b), 9)]
            ib_t3 = b1_idx("M1_ordered", "A", int(b), 3); ib_t9 = b1_idx("M1_ordered", "A", int(b), 9)
            ib_c3 = b1_idx("C1_ordered", "A", int(b), 3); ib_c9 = b1_idx("C1_ordered", "A", int(b), 9)
            alt_I = _fold_draw_I(metric_arrays, {m: b1_arr[m] for m in METRIC_NAMES}, it3, it9, ib_c3, ib_c9, participant_universe)
            base_I = _fold_draw_I({m: b1_arr[m] for m in METRIC_NAMES}, {m: b1_arr[m] for m in METRIC_NAMES}, ib_t3, ib_t9, ib_c3, ib_c9, participant_universe)
            extra = {}
            for m in METRIC_NAMES:
                Gt_b_p = b1_arr[m][ib_t3].mean(0) - b1_arr[m][ib_t9].mean(0)
                Gc_b_p = b1_arr[m][ib_c3].mean(0) - b1_arr[m][ib_c9].mean(0)
                Gt_a_p = metric_arrays[m][it3].mean(0) - metric_arrays[m][it9].mean(0)
                I_b_p = Gt_b_p - Gc_b_p; I_a_p = Gt_a_p - Gc_b_p
                extra[m] = {"baseline_G_target": _summ(Gt_b_p, include_values=True), "baseline_G_ref_C1": _summ(Gc_b_p, include_values=True),
                            "ubm_alternative_G_target": _summ(Gt_a_p, include_values=True),
                            "baseline_I": _summ(I_b_p, include_values=True), "ubm_alternative_I": _summ(I_a_p, include_values=True),
                            "delta_G_target": _summ(Gt_a_p - Gt_b_p, include_values=True),
                            "delta_I_within_fixed_C1_reference": _summ(I_a_p - I_b_p, include_values=True),
                            "delta_I_sign_flip_count": int(np.sum(np.sign(I_a_p) != np.sign(I_b_p)))}
            ubm_interactions[f"M1_ordered|B{b}"] = {"baseline": base_I, "ubm_alternative": alt_I, "delta_and_reference_sensitivity": extra}
        # Diagnostic summaries across groups.
        diag_summary = {}
        for i, k in enumerate(group_keys):
            ck = _condition_metric_key(k)
            diag_summary[ck] = {dn: _diag_summary(diag_arrays[dn][i], is_calibration=(dn in CALIB_DIAG_NAMES)) for dn in DIAG_NAMES}
        analysis_results = {
            "labels_and_scope": {
                "transductive_regime": "scan_specific_transductive_full501_non_deployable_retrospective_diagnostic",
                "transductive_models": 4320, "transductive_outer_conditions": 24,
                "ubm_alternative_regime": "UBM_fullrecord_vs_training_scaler_allocation_specific",
                "ubm_alternative_models": 192, "ubm_alternative_outer_conditions": 4,
                "ubm_non_primary_non_deployable_training_only_scaler_sensitivity": True,
                "ubm_training_only_scaler_access_distinguished_from_full_record_preprocessing": True,
                "no_held_target_access_during_scaling_fitting_prediction": True,
                "no_outcome_tuning_or_exclusions": True,
                "descriptive_only_no_confirmatory_causal_external_claim": True,
            },
            "fixed_alpha_reuse_audit": {"transductive_records_checked": 4320, "ubm_alternative_records_checked": 192,
                                          "all_exact_match_frozen_p6b1_ArmA_selected_alpha": True,
                                          "no_alpha_reselection": True},
            "common_reference_denominator_match_p6b1": denom_match,
            "decomposition_closure_max_abs": closure_max,
            "condition_summaries": condition_summaries,
            "transductive_condition_change_vs_baseline_ArmA": trans_change,
            "transductive_interaction_contrasts_vs_C1": trans_interactions,
            "ubm_alternative_condition_change_vs_baseline_ArmA": ubm_change,
            "ubm_alternative_interaction_contrasts_vs_C1": ubm_interactions,
            "diagnostic_summaries_by_condition": diag_summary,
        }
        wall = time.monotonic() - started
        priv = {
            "schema": "p6da-task2-scoring-private-v1", "stage": "P6-D-A", "phase": "amended_intervention_scoring",
            "created_utc": _now(), "config_sha256": cfg_sha, "preaccess_freeze_sha256": freeze_sha,
            "transductive_run_receipt_sha256": sha256_file(trans_run_path),
            "ubm_alternative_run_receipt_sha256": sha256_file(ubm_run_path),
            "ubm_filtered_base_receipt_sha256": sha256_file(ubm_pre_path),
            "scoring_arrays_private_file": out_arr.name, "scoring_arrays_private_sha256": sha256_file(out_arr),
            "metric_names": METRIC_NAMES, "diagnostic_names": DIAG_NAMES, "group_keys": group_keys,
            "pre_score_validation": pv_stats, "common_reference_summary": ref_summary,
            "analysis_results": analysis_results,
            "target_arrays_persisted_to_disk_by_scoring": False,
            "held_target_access_during_fitting_or_extraction": False,
            "runtime": {"wall_seconds": float(wall), "process_cpu_seconds": float(time.process_time() - cpu_start),
                        "max_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)},
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "development_access": False, "locked_test_access": False,
        }
        write_json(out_priv, priv, private=True)
        public = {
            "schema": "p6da-intervention-results-v1", "stage": "P6-D-A",
            "created_utc": _now(), "config_sha256": cfg_sha, "preaccess_freeze_sha256": freeze_sha,
            "public_safe_results": True, "status": "PENDING_INDEPENDENT_REPLAY",
            "metric_names": METRIC_NAMES, "diagnostic_names": DIAG_NAMES, "group_keys": group_keys,
            "pre_score_validation": {k: v for k, v in pv_stats.items() if k not in ("total_artifact_bytes", "total_prediction_bytes")},
            "analysis_results": analysis_results,
            "note": "Public-safe aggregate/descriptive summaries only; no private paths, private hashes, raw signals, targets or predictions.",
        }
        from p6da_common import assert_public_safe_text
        assert_public_safe_text(json.dumps(public, sort_keys=True))
        write_json(pub_path, public, private=False); os.chmod(pub_path, 0o644)
        ledger = append_p6da_resource_event(root, {"phase": "p6da_task2_intervention_scoring", "job": "p6da_score_interventions",
                                                     "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                                                     "allocated_cpu_core_hours": float(wall / 3600.0), "allocated_gpu_hours": 0.0,
                                                     "success": True, "error": None})
        if not (ledger["within_cpu_cap"] and ledger["within_gpu_cap"] and ledger["within_storage_cap"]):
            raise P6DAError("P6-D-A cap exceeded after Task-2 scoring")
        success = True
        print(json.dumps({"status": "PASS", "phase": "p6da_task2_intervention_scoring",
                          "transductive_records": 4320, "ubm_alternative_records": 192,
                          "condition_groups": 28, "closure_max_abs": closure_max,
                          "wall_seconds": round(float(wall), 3),
                          "cumulative_cpu_core_hours": ledger["cumulative_allocated_cpu_core_hours"],
                          "cumulative_gpu_hours": ledger["cumulative_allocated_gpu_hours"],
                          "private_storage_bytes": ledger["storage_current_p6da_root"]["apparent_bytes"]}, sort_keys=True))
        return 0
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"; raise
    finally:
        if not success:
            try:
                wall = time.monotonic() - started
                append_p6da_resource_event(root, {"phase": "p6da_task2_intervention_scoring_failed", "job": "p6da_score_interventions",
                                                    "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                                                    "allocated_cpu_core_hours": float(wall / 3600.0), "allocated_gpu_hours": 0.0,
                                                    "success": False, "error": err_msg})
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
