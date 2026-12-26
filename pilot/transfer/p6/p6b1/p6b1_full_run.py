#!/usr/bin/env python3
"""P6-B1 full scientific matrix production driver (private artifacts/predictions).

Executes exactly 20,736 outer fit configurations / 34,992 inner partition folds
/ 475,632 Ridge solves-or-equivalent across the unchanged 432 allocations
using SVD reuse:
- primary ordered 19ch: arms A/H/C share one outer SVD state and one inner A curve
- supporting global/native 19ch: arms A/C share one outer SVD state
- PCA64/128 controls on six primary families (Arm A)
- historical 26ch bridge C1/C2/F1/F2: arms A/C share one outer SVD state
Writes private artifact/prediction binary shard stores plus receipts.
"""
from __future__ import annotations

import argparse
import datetime
import json
import multiprocessing as mp
import os
import resource
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from p6b1_full_common import (
    ALL_VARIANTS,
    EXPECTED_COUNTS,
    FULL_CONFIG_PATH,
    HERE,
    MANIFEST_PATH,
    PRIMARY_VARIANTS,
    TASK_BY_ID,
    TASK_SPECS,
    FullContractError,
    append_full_resource_event,
    load_full_feature_arrays,
    load_full_predeclaration,
    load_json,
    measure_private_storage,
    sha256_file,
    verify_full_config,
    verify_full_preaccess_freeze,
    verify_full_role_binding,
    write_json,
)
from p6b1_full_store import ShardWriter
import p6b1_fitting as fit
from p6b1_common import ALPHA_GRID_EXTENDED, ALPHA_GRID_HISTORICAL, FIXED_DF_RHO, SUPPORT_COUNT
from p6b1_targets import load_training_target_support

_G_FEATURES: dict[str, dict[str, np.ndarray]] = {}
_G_FIT_TARGETS: dict[str, np.ndarray] = {}
_G_MANIFEST: dict[str, Any] = {}
_G_RB: dict[str, Any] = {}
_G_ROOT: str = ""


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _artifact_arrays(state: Mapping[str, Any], params: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    arrays = {
        "feature_mean": np.asarray(state["feature_mean"], dtype=np.float64),
        "feature_scale": np.asarray(state["feature_scale"], dtype=np.float64),
        "singular_values": np.asarray(state["singular_values"], dtype=np.float64),
        "coef": np.asarray(params["coef"], dtype=np.float64),
        "intercept": np.asarray(params["intercept"], dtype=np.float64),
    }
    pca = state.get("pca")
    if pca is not None:
        arrays["pca_mean"] = np.asarray(pca["pca_mean"], dtype=np.float64)
        arrays["pca_components"] = np.asarray(pca["components"], dtype=np.float64)
        arrays["pca_explained_variance_ratio"] = np.asarray(pca["explained_variance_ratio"], dtype=np.float64)
    return arrays


def _predict_held(state: Mapping[str, Any], params: Mapping[str, np.ndarray], variant: str, held_aliases: list[str]) -> np.ndarray:
    preds = []
    for alias in held_aliases:
        p = fit.predict_params(state, params, _G_FEATURES[alias][variant])
        if p.shape != (SUPPORT_COUNT, 64) or not np.isfinite(p).all():
            raise FullContractError(f"invalid held prediction {alias}")
        preds.append(np.asarray(p, dtype=np.float32))
    out = np.stack(preds, axis=0)
    if out.shape != (len(held_aliases), SUPPORT_COUNT, 64) or out.dtype != np.float32 or not np.isfinite(out).all():
        raise FullContractError("held prediction stack invalid")
    return out


def _base_meta(alloc: Mapping[str, Any], variant: str, group: str, base_family: str, universe: int,
               held_aliases: list[str], fit_scan_aliases: list[str]) -> dict[str, Any]:
    return {
        "schema": "p6b1-full-fit-record-meta-v1",
        "variant": variant, "group": group, "base_family": base_family,
        "allocation_id": str(alloc["allocation_id"]),
        "universe": int(universe), "draw": int(alloc["draw"]), "budget": int(alloc["budget"]),
        "n_participants": int(alloc["n_participants"]),
        "frames_per_participant": int(alloc["frames_per_participant"]),
        "inner_partition_key": str(alloc["inner_partition_key"]),
        "held_scan_aliases": list(held_aliases),
        "fit_scan_aliases": list(fit_scan_aliases),
    }


def _add_arm_record(
    writer: ShardWriter, base: dict[str, Any], arm: str, pca_rank: int | None,
    state: Mapping[str, Any], params: Mapping[str, np.ndarray], variant: str, held_aliases: list[str],
    *, selected_alpha_normalized: float, selected_alpha_A: float, selected_alpha_H: float | None,
    achieved_df: float, alpha_actual: float, inner_curves_extended: Mapping[str, float],
    inner_curves_historical: Mapping[str, float] | None, inner_fold_best_agrees_fraction: float,
    inner_fold_count: int, tie_rule: str, arm_c_mapping: Mapping[str, Any] | None = None,
) -> None:
    meta = dict(base)
    meta.update({
        "arm": arm, "pca_rank": pca_rank,
        "selected_alpha_normalized": float(selected_alpha_normalized),
        "selected_alpha_A": float(selected_alpha_A),
        "selected_alpha_H": (float(selected_alpha_H) if selected_alpha_H is not None else None),
        "achieved_df": float(achieved_df),
        "alpha_actual": float(alpha_actual),
        "n_fit_rows": int(state["n_train"]),
        "n_features": int(state["n_features"]),
        "design_dimension": int(state["design_dimension"]),
        "rank": int(state["rank"]),
        "feature_zero_variance_count": int(np.sum(state["zero_variance_columns"])),
        "inner_curves_extended": {str(a): float(inner_curves_extended[str(a)]) for a in ALPHA_GRID_EXTENDED},
        "inner_curves_historical": ({str(a): float(inner_curves_historical[str(a)]) for a in ALPHA_GRID_HISTORICAL}
                                    if inner_curves_historical is not None else None),
        "inner_fold_best_agrees_fraction": float(inner_fold_best_agrees_fraction),
        "inner_fold_count": int(inner_fold_count),
        "tie_rule": str(tie_rule),
    })
    if arm_c_mapping is not None:
        meta["arm_c_mapping"] = {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v) for k, v in arm_c_mapping.items()}
    pca = state.get("pca")
    if pca is not None:
        meta["pca_rank_cap"] = int(pca["rank_cap"])
        meta["pca_n_components"] = int(pca["n_components"])
        meta["pca_total_explained_variance_ratio"] = float(pca["total_explained_variance_ratio"])
        meta["pca_total_explained_variance_ratio_sum_check"] = float(np.sum(pca["explained_variance_ratio"]))
    arrays = _artifact_arrays(state, params)
    preds = _predict_held(state, params, variant, held_aliases)
    writer.add_record(meta, arrays, preds)


def _process_allocation(
    writer: ShardWriter, spec: Mapping[str, Any], universe: int, alloc: Mapping[str, Any],
    held_aliases: list[str], slot_to_alias: Mapping[int, str], inner_def: Mapping[str, Any],
    var_features: Mapping[str, np.ndarray], fit_targets_u: Mapping[str, np.ndarray],
) -> None:
    variant = spec["variant"]; group = spec["group"]; base_family = ALL_VARIANTS[variant][0]
    budget = int(alloc["budget"])
    if int(alloc["universe"]) != int(universe):
        raise FullContractError("allocation universe mismatch")
    alloc_slots = [int(s) for s in alloc["sorted_slots"]]
    fit_scan_aliases = sorted(str(slot_to_alias[s]) for s in alloc_slots)
    if set(fit_scan_aliases) & set(held_aliases):
        raise FullContractError("allocation includes outer-held scan alias")
    if any(a not in fit_targets_u for a in fit_scan_aliases):
        raise FullContractError("allocation fit targets include non-universe-fit scan")
    # Pass only the nine outer-fit participant target arrays present in fit_targets_u (12 scans minus held).
    segments, folds = fit.validate_allocation_and_build_segments(
        alloc, inner_def, dict(slot_to_alias), dict(var_features), dict(fit_targets_u)
    )
    if len(folds) != 3:
        raise FullContractError("inner selection must have exactly three folds")
    base = _base_meta(alloc, variant, group, base_family, universe, held_aliases, fit_scan_aliases)
    if group == "pca":
        for K in spec["pca_ranks"]:
            inner = fit.inner_selection(segments, folds, alpha_grid=ALPHA_GRID_EXTENDED, pca_rank=int(K), budget=budget, return_states=False)
            sel = float(inner["selected_alpha_normalized"])
            outer = fit.fit_outer(segments, alpha_normalized=sel, pca_rank=int(K))
            state = outer["state"]; params = outer["params"]
            if state["pca"]["n_components"] != int(K):
                raise FullContractError("PCA component count mismatch")
            _add_arm_record(
                writer, base, "A", int(K), state, params, variant, held_aliases,
                selected_alpha_normalized=sel, selected_alpha_A=sel, selected_alpha_H=None,
                achieved_df=float(outer["achieved_df"]), alpha_actual=float(outer["alpha_actual"]),
                inner_curves_extended=inner["alpha_curve_by_string"],
                inner_curves_historical=None,
                inner_fold_best_agrees_fraction=float(inner["inner_fold_best_agrees_fraction"]),
                inner_fold_count=int(len(inner["inner_folds"])), tie_rule=str(inner["tie_rule"]),
            )
        return
    inner = fit.inner_selection(segments, folds, alpha_grid=ALPHA_GRID_EXTENDED, pca_rank=None, budget=budget, return_states=False)
    sel_a = float(inner["selected_alpha_normalized"])
    curve_ext = dict(inner["alpha_curve_by_string"])
    hres = fit.arm_h_selection_from_arm_a(inner)
    sel_h = float(hres["selected_alpha_normalized"])
    curve_hist = dict(hres["alpha_curve_by_string"]) if "H" in spec["arms"] else None
    outer = fit.fit_outer(segments, alpha_normalized=sel_a)
    state = outer["state"]; n_train = int(state["n_train"])
    common = dict(
        inner_curves_extended=curve_ext,
        inner_curves_historical=({str(a): float(curve_ext[str(a)]) for a in ALPHA_GRID_HISTORICAL} if "H" in spec["arms"] else None),
        inner_fold_best_agrees_fraction=float(inner["inner_fold_best_agrees_fraction"]),
        inner_fold_count=int(len(inner["inner_folds"])), tie_rule=str(inner["tie_rule"]),
    )
    # Arm A
    if "A" in spec["arms"]:
        _add_arm_record(
            writer, base, "A", None, state, outer["params"], variant, held_aliases,
            selected_alpha_normalized=sel_a, selected_alpha_A=sel_a,
            selected_alpha_H=(sel_h if "H" in spec["arms"] else None),
            achieved_df=float(outer["achieved_df"]), alpha_actual=float(sel_a * n_train),
            **common,
        )
    # Arm H (reuses Arm A inner curves since outer refit at historical selected alpha)
    if "H" in spec["arms"]:
        params_h = fit.ridge_params(state, sel_h * n_train)
        _add_arm_record(
            writer, base, "H", None, state, params_h, variant, held_aliases,
            selected_alpha_normalized=sel_h, selected_alpha_A=sel_a, selected_alpha_H=sel_h,
            achieved_df=fit.effective_df(state, sel_h * n_train), alpha_actual=float(sel_h * n_train),
            **common,
        )
    # Arm C independent outer fixed effective df mapping; outer refit at mapped alpha
    if "C" in spec["arms"]:
        mapping_c = fit.fixed_df_mapping(state, FIXED_DF_RHO)
        params_c = fit.ridge_params(state, float(mapping_c["alpha_actual"]))
        _add_arm_record(
            writer, base, "C", None, state, params_c, variant, held_aliases,
            selected_alpha_normalized=float(mapping_c["alpha_normalized"]), selected_alpha_A=sel_a,
            selected_alpha_H=(sel_h if "H" in spec["arms"] else None),
            achieved_df=float(mapping_c["achieved_df"]), alpha_actual=float(mapping_c["alpha_actual"]),
            arm_c_mapping=mapping_c,
            **{**common, "inner_curves_historical": common["inner_curves_historical"]},
        )


def _unit_worker(task_id: str, universe: int) -> dict[str, Any]:
    spec = TASK_BY_ID[task_id]; variant = spec["variant"]; group = spec["group"]
    root = Path(_G_ROOT)
    aliases = _G_RB["all_scan_aliases"]
    holds = _G_RB["folds_by_universe"][str(universe)]
    held_aliases = list(holds["held_scans"])
    held_participants = set(holds["held_participants"])
    fit_participants = set(holds["fit_participants"])
    if held_participants & fit_participants:
        raise FullContractError("outer fit/held participant overlap")
    slots_all = _G_RB["slot_by_universe"][str(universe)]
    slot_map_all = {int(si["slot"]): str(si["fit_scan_alias"]) for si in slots_all}
    if sorted(slot_map_all) != list(range(9)):
        raise FullContractError("slot mapping must cover 0..8")
    # Universe-specific target mapping: only outer-fit participants' fitting scans.
    fit_targets_u: dict[str, np.ndarray] = {}
    for pa, scans in _G_RB["participant_alias_to_scans"].items():
        if pa in fit_participants:
            first = scans[0]
            if first not in _G_FIT_TARGETS:
                raise FullContractError("missing fit target for outer-fit participant")
            fit_targets_u[first] = _G_FIT_TARGETS[first]
    if len(fit_targets_u) != 9:
        raise FullContractError("expected nine outer-fit participant target scans")
    if set(fit_targets_u) & set(held_aliases):
        raise FullContractError("fit targets include outer-held scan aliases")
    if any(_G_RB["scan_alias_to_participant_alias"][a] not in fit_participants for a in fit_targets_u):
        raise FullContractError("fit target belongs to non-fit participant")
    var_features = {a: _G_FEATURES[a][variant] for a in aliases}
    writer = ShardWriter(root, task_id, universe)
    allocations = sorted([a for a in _G_MANIFEST["allocations"] if int(a["universe"]) == int(universe)], key=lambda a: a["allocation_id"])
    if len(allocations) != 108:
        raise FullContractError("expected 108 allocations per universe")
    seen_alloc = set()
    for alloc in allocations:
        aid = str(alloc["allocation_id"])
        if aid in seen_alloc:
            raise FullContractError("duplicate allocation id")
        seen_alloc.add(aid)
        alloc_slots = [int(s) for s in alloc["sorted_slots"]]
        if not alloc_slots or alloc_slots != sorted(set(alloc_slots)) or not set(alloc_slots) <= set(slot_map_all):
            raise FullContractError("allocation slots invalid")
        slot_to_alias = {s: slot_map_all[s] for s in alloc_slots}
        # verify every selected slot's participant is outer-fit and alias is its lex-first training scan
        for s in alloc_slots:
            pa = _G_RB["scan_alias_to_participant_alias"][slot_to_alias[s]]
            if pa not in fit_participants:
                raise FullContractError("allocation slot participant not outer-fit")
            if _G_RB["participant_alias_to_scans"][pa][0] != slot_to_alias[s]:
                raise FullContractError("allocation slot does not use lex-first training scan")
        inner_key = str(alloc["inner_partition_key"])
        if inner_key not in _G_MANIFEST["inner_partitions"]:
            raise FullContractError("allocation inner partition key missing")
        inner_def = _G_MANIFEST["inner_partitions"][inner_key]
        if [int(x) for x in inner_def["sorted_slots"]] != alloc_slots or int(inner_def["n_participants"]) != int(alloc["n_participants"]):
            raise FullContractError("inner partition definition differs from allocation")
        _process_allocation(writer, spec, universe, alloc, held_aliases, slot_to_alias, inner_def, var_features, fit_targets_u)
    receipt = writer.finalize()
    return receipt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--private-root", type=Path, default=None)
    args = ap.parse_args()
    if args.workers < 1:
        raise FullContractError("workers must be >= 1")
    started = time.monotonic()
    cpu_start = time.process_time()
    verify_full_config()
    verify_full_preaccess_freeze()
    root = args.private_root.resolve() if args.private_root else Path(os.environ["P6B1_PRIVATE_ROOT"]).resolve()
    pre = load_full_predeclaration(root)
    rb = verify_full_role_binding(pre)
    if sha256_file(MANIFEST_PATH) != pre["allocation_manifest_sha256"]:
        raise FullContractError("allocation manifest binding mismatch with private predeclaration")
    if ALPHA_GRID_EXTENDED != tuple(v for v in (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)):
        raise FullContractError("extended alpha grid mismatch")
    if ALPHA_GRID_HISTORICAL != ALPHA_GRID_EXTENDED[:11] or FIXED_DF_RHO != 0.01:
        raise FullContractError("historical grid/fixed-df constants mismatch")
    cache_receipt_path = HERE / "P6B1_FULL_CACHE_VERIFICATION_RECEIPT.json"
    if not cache_receipt_path.is_file() or cache_receipt_path.is_symlink():
        raise FullContractError("full cache verification receipt missing before fitting")
    cache_receipt = load_json(cache_receipt_path)
    if cache_receipt.get("schema") != "p6b1-full-cache-verification-receipt-v1" or cache_receipt.get("verification_passed") is not True or cache_receipt.get("decision") != "FULL_CACHE_VERIFICATION_PASS":
        raise FullContractError("full cache verification receipt is not PASS")
    if cache_receipt.get("config_sha256") != sha256_file(FULL_CONFIG_PATH):
        raise FullContractError("full cache verification receipt config hash mismatch")
    pilot_path = HERE / "P6B1_FULL_PILOT_VERIFICATION_RECEIPT.json"
    if not pilot_path.is_file() or pilot_path.is_symlink():
        raise FullContractError("representative pilot verification receipt missing before full scaling")
    pilot_receipt = load_json(pilot_path)
    if (pilot_receipt.get("schema") != "p6b1-full-pilot-verification-receipt-v1"
            or pilot_receipt.get("verification_passed") is not True
            or pilot_receipt.get("decision") != "FULL_PILOT_VERIFICATION_PASS"):
        raise FullContractError("representative pilot verification receipt is not PASS")
    if pilot_receipt.get("config_sha256") != sha256_file(FULL_CONFIG_PATH) or pilot_receipt.get("cache_verification_receipt_sha256") != sha256_file(cache_receipt_path):
        raise FullContractError("representative pilot verification receipt binding mismatch")
    manifest = load_json(MANIFEST_PATH)
    if len(manifest.get("allocations", [])) != 432 or len(manifest.get("inner_partitions", {})) != 100:
        raise FullContractError("allocation manifest structure invalid")
    counts = fit.enumerate_full_matrix()
    if (counts["bridge_inclusive_outer_fits"], counts["bridge_inclusive_inner_partitions"], counts["bridge_inclusive_ridge_solves_or_equivalent"]) != (20736, 34992, 475632):
        raise FullContractError("frozen matrix accounting mismatch")
    # Engineered preflight: refuse to overwrite existing shard files in the artifact/prediction stores.
    for spec in TASK_SPECS:
        for u in range(4):
            for p in (root / "full" / "artifacts" / spec["task_id"] / f"u{u}.bin",
                      root / "full" / "predictions" / spec["task_id"] / f"u{u}.bin",
                      root / "full" / "artifacts" / spec["task_id"] / f"u{u}.index.json",
                      root / "full" / "predictions" / spec["task_id"] / f"u{u}.index.json"):
                if p.exists():
                    raise FullContractError(f"refusing to overwrite existing full shard file {p.name}")
    # Load complete verified caches; parent loads fit targets only for 12 lex-first training scans.
    features = load_full_feature_arrays(root, pre, rb)
    target_role = {"target_scan_ids": rb["allowlist_scans"], "split": rb["split"], "release_metadata": rb["release_metadata"]}
    fit_targets: dict[str, np.ndarray] = {}
    for pa, scans in rb["participant_alias_to_scans"].items():
        first_alias = scans[0]
        sid = rb["scan_alias_to_id"][first_alias]
        rec = load_training_target_support(pre, role_binding=target_role, scan_id=sid, timing=None)
        qa = rec["qa"]
        if not (qa["source_checksum_verified_before_decode"] and qa["target_values_finite"] and qa["roi_order_digest_verified"] and qa["support_rows_verified"] and qa["target_array_persisted"] is False):
            raise FullContractError("fit-target QA/role contract failed")
        fit_targets[first_alias] = np.asarray(rec["support_target"], dtype=np.float64)
    if len(fit_targets) != 12:
        raise FullContractError("expected exactly 12 lex-first fit target scans")
    global _G_FEATURES, _G_FIT_TARGETS, _G_MANIFEST, _G_RB, _G_ROOT
    _G_FEATURES = features; _G_FIT_TARGETS = fit_targets; _G_MANIFEST = manifest; _G_RB = rb; _G_ROOT = str(root)
    units = [(t["task_id"], u) for t in TASK_SPECS for u in range(4)]
    if len(units) != EXPECTED_COUNTS["task_universe_shards"]:
        raise FullContractError("expected 84 task/universe shards")
    shard_receipts: list[dict[str, Any]] = []
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=ctx) as ex:
        futs = {ex.submit(_unit_worker, tid, u): (tid, u) for tid, u in units}
        for fut in as_completed(futs):
            tid, u = futs[fut]
            res = fut.result()
            shard_receipts.append(res)
            print(f"shard complete task={tid} universe={u} records={res['record_count']} artifact_bytes={res['artifact_bytes']} pred_bytes={res['prediction_bytes']}", flush=True)
    shard_receipts.sort(key=lambda r: (r["task_id"], r["universe"]))
    if len(shard_receipts) != 84:
        raise FullContractError("shard receipt count mismatch")
    seen_shards = set()
    for r in shard_receipts:
        key = (r["task_id"], int(r["universe"]))
        if key in seen_shards:
            raise FullContractError("duplicate shard receipt key")
        seen_shards.add(key)
        spec = TASK_BY_ID[r["task_id"]]
        expected_units = len(spec["arms"]) * (len(spec["pca_ranks"]) if spec["group"] == "pca" else 1)
        if int(r["record_count"]) != 108 * expected_units:
            raise FullContractError(f"shard record count mismatch {key}: {r['record_count']} != {108*expected_units}")
    total_records = int(sum(int(r["record_count"]) for r in shard_receipts))
    if total_records != EXPECTED_COUNTS["outer_fit_configurations"]:
        raise FullContractError(f"full matrix record count mismatch {total_records}")
    total_artifact_bytes = int(sum(int(r["artifact_bytes"]) for r in shard_receipts))
    total_prediction_bytes = int(sum(int(r["prediction_bytes"]) for r in shard_receipts))
    wall = time.monotonic() - started
    usage = resource.getrusage(resource.RUSAGE_SELF)
    storage = measure_private_storage(root)
    allocated_cpu_hours = float(wall * int(args.workers) / 3600.0)
    receipt = {
        "schema": "p6b1-full-production-run-private-v1",
        "stage": "P6-B1", "phase": "full_matrix_production", "created_utc": _now(),
        "config_sha256": sha256_file(FULL_CONFIG_PATH),
        "full_preaccess_freeze_sha256": sha256_file(HERE / "P6B1_FULL_PREACCESS_FREEZE.json"),
        "cache_verification_receipt_sha256": sha256_file(cache_receipt_path),
        "pilot_verification_receipt_sha256": sha256_file(pilot_path),
        "task_count": len(TASK_SPECS), "unit_count": len(units), "record_count": total_records,
        "expected_full_record_count": EXPECTED_COUNTS["outer_fit_configurations"],
        "matrix_counts_verified": {"outer_fit_configurations": total_records, "inner_fit_partitions": EXPECTED_COUNTS["inner_fit_partitions"], "ridge_solves_or_equivalent": EXPECTED_COUNTS["ridge_solves_or_equivalent"]},
        "artifact_bytes": total_artifact_bytes, "prediction_bytes": total_prediction_bytes,
        "workers": int(args.workers),
        "shard_receipts": shard_receipts,
        "runtime": {
            "wall_seconds": float(wall), "process_cpu_seconds": float(time.process_time() - cpu_start),
            "max_rss_kb": int(usage.ru_maxrss), "workers": int(args.workers),
            "allocated_cpu_core_hours_wall_times_workers": allocated_cpu_hours,
            "allocated_gpu_hours": 0.0, "gpu_count": 0,
            "private_storage_current_full_root": storage,
        },
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "fit_target_scope": "training-role fit targets only for 12 lex-first scan aliases; each universe worker uses only its 9 outer-fit participant targets; held-scan target arrays not loaded in production fitting",
        "held_scan_predictions_use_targets": False,
        "development_access": False, "locked_test_access": False,
    }
    out_path = root / "full" / "results" / "production_run_private.json"
    if out_path.exists():
        raise FullContractError("production run receipt already exists; refusing overwrite")
    write_json(out_path, receipt, private=True)
    ledger = append_full_resource_event(root, {
        "phase": "full_matrix_production", "job": f"full_run_w{int(args.workers)}",
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
        "workers": int(args.workers), "allocated_cpu_core_hours": allocated_cpu_hours,
        "allocated_gpu_hours": 0.0, "success": True, "record_count": total_records,
    })
    if not (ledger["cumulative_cpu_core_hours_within_cap_24"] and ledger["cumulative_gpu_hours_within_cap_6"]):
        raise FullContractError("CUMULATIVE RESOURCE CAP EXCEEDED AFTER FULL MATRIX; STOP")
    if storage["apparent_bytes"] > 40000000000:
        raise FullContractError("PRIVATE STORAGE CAP EXCEEDED; STOP")
    print(json.dumps({
        "status": "PASS", "record_count": total_records, "task_count": len(TASK_SPECS), "unit_count": len(units),
        "wall_seconds": round(float(wall), 3), "workers": int(args.workers),
        "allocated_cpu_core_hours_wall_times_workers": round(allocated_cpu_hours, 4),
        "artifact_bytes": total_artifact_bytes, "prediction_bytes": total_prediction_bytes,
        "private_storage_apparent_bytes": storage["apparent_bytes"],
        "cumulative_cpu_core_hours": round(ledger["cumulative_reported_cpu_core_hours"], 4),
        "cumulative_gpu_hours": round(ledger["cumulative_reported_gpu_hours"], 4),
        "receipt_path_relative": str(out_path.relative_to(root)),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
