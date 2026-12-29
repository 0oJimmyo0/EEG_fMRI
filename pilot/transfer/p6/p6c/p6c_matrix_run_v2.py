#!/usr/bin/env python3
"""P6-C random-encoder matrix production driver (private artifacts/predictions).

Executes exactly 3,840 outer fit configurations / 5,760 inner fold partitions /
78,720 Ridge solves-or-equivalent for 10 random encoders x 192 P6-C allocations
(4 universes x 12 draws x budgets B1440/B720 x N3/N9) x Arms A/C using the
verified P6-B1 fitting contract (p6b1_fitting, unchanged). Target access is
restricted to the 12 lex-first training-role fit scans; held predictions are
target-free. Refuses to overwrite existing shard files/receipts.
"""
from __future__ import annotations

import argparse
import datetime
import json
import multiprocessing as mp
import os
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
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
from p6c_store import P6CShardWriter
import p6b1_fitting as fit
from p6b1_common import ALPHA_GRID_EXTENDED, FIXED_DF_RHO
from p6b1_targets import load_training_target_support

_G_FEATURES: dict[str, dict[str, np.ndarray]] = {}
_G_FIT_TARGETS: dict[str, np.ndarray] = {}
_G_MANIFEST: dict[str, Any] = {}
_G_RB: dict[str, Any] = {}
_G_ROOT: str = ""


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _artifact_arrays(state: Mapping[str, Any], params: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {
        "feature_mean": np.asarray(state["feature_mean"], dtype=np.float64),
        "feature_scale": np.asarray(state["feature_scale"], dtype=np.float64),
        "singular_values": np.asarray(state["singular_values"], dtype=np.float64),
        "coef": np.asarray(params["coef"], dtype=np.float64),
        "intercept": np.asarray(params["intercept"], dtype=np.float64),
    }


def _predict_held(state: Mapping[str, Any], params: Mapping[str, np.ndarray],
                  features_enc: Mapping[str, Mapping[str, np.ndarray]], variant: str,
                  held_aliases: list[str]) -> np.ndarray:
    preds = []
    for alias in held_aliases:
        p = fit.predict_params(state, params, features_enc[alias])
        if p.shape != (SUPPORT_COUNT, 64) or not np.isfinite(p).all():
            raise P6CError("invalid held prediction")
        preds.append(np.asarray(p, dtype=np.float32))
    out = np.stack(preds, axis=0)
    if out.shape != (len(held_aliases), SUPPORT_COUNT, 64) or out.dtype != np.float32 or not np.isfinite(out).all():
        raise P6CError("held prediction stack invalid")
    return out


def _process_allocation(
    writer: P6CShardWriter, encoder_id: str, arch: str, seed: int, variant: str,
    universe: int, alloc: Mapping[str, Any], held_aliases: list[str],
    slot_to_alias: Mapping[int, str], inner_def: Mapping[str, Any],
    features_enc: Mapping[str, Mapping[str, np.ndarray]], fit_targets_u: Mapping[str, np.ndarray],
) -> None:
    budget = int(alloc["budget"])
    if int(alloc["universe"]) != int(universe):
        raise P6CError("allocation universe mismatch")
    alloc_slots = [int(s) for s in alloc["sorted_slots"]]
    fit_scan_aliases = sorted(str(slot_to_alias[s]) for s in alloc_slots)
    if set(fit_scan_aliases) & set(held_aliases):
        raise P6CError("allocation includes outer-held scan alias")
    if any(a not in fit_targets_u for a in fit_scan_aliases):
        raise P6CError("allocation fit targets include non-universe-fit scan")
    segments, folds = fit.validate_allocation_and_build_segments(
        alloc, inner_def, dict(slot_to_alias), dict(features_enc), dict(fit_targets_u)
    )
    if len(folds) != 3:
        raise P6CError("inner selection must have exactly three folds")
    base = {
        "schema": "p6c-random-fit-record-meta-v1",
        "encoder_id": encoder_id, "architecture": arch, "seed": int(seed), "variant": variant,
        "allocation_id": str(alloc["allocation_id"]), "universe": int(universe),
        "draw": int(alloc["draw"]), "budget": budget,
        "n_participants": int(alloc["n_participants"]),
        "frames_per_participant": int(alloc["frames_per_participant"]),
        "inner_partition_key": str(alloc["inner_partition_key"]),
        "held_scan_aliases": list(held_aliases), "fit_scan_aliases": fit_scan_aliases,
    }
    inner = fit.inner_selection(segments, folds, alpha_grid=ALPHA_GRID_EXTENDED, pca_rank=None,
                                budget=budget, return_states=False)
    sel_a = float(inner["selected_alpha_normalized"])
    curve_ext = {str(a): float(inner["alpha_curve_by_string"][str(a)]) for a in ALPHA_GRID_EXTENDED}
    for a in ALPHA_GRID_EXTENDED:
        if str(a) not in inner["alpha_curve_by_string"]:
            raise P6CError("inner curve missing extended alpha key")
    outer = fit.fit_outer(segments, alpha_normalized=sel_a)
    state = outer["state"]; n_train = int(state["n_train"])
    if n_train != budget:
        raise P6CError("outer fit n_train differs from budget")
    if int(state["n_features"]) != 800:
        raise P6CError("random feature dimension != 800")
    common_meta = {
        "pca_rank": None,
        "selected_alpha_A": sel_a,
        "selected_alpha_H": None,
        "n_fit_rows": n_train, "n_features": int(state["n_features"]),
        "design_dimension": int(state["design_dimension"]), "rank": int(state["rank"]),
        "feature_zero_variance_count": int(np.sum(state["zero_variance_columns"])),
        "inner_curves_extended": curve_ext,
        "inner_fold_best_agrees_fraction": float(inner["inner_fold_best_agrees_fraction"]),
        "inner_fold_count": int(len(inner["inner_folds"])), "tie_rule": str(inner["tie_rule"]),
    }
    # Arm A
    meta_a = dict(base); meta_a.update(common_meta)
    meta_a.update({
        "arm": "A", "selected_alpha_normalized": sel_a,
        "achieved_df": float(outer["achieved_df"]), "alpha_actual": float(outer["alpha_actual"]),
        "arm_c_mapping": None,
    })
    writer.add_record(meta_a, _artifact_arrays(state, outer["params"]),
                      _predict_held(state, outer["params"], features_enc, variant, held_aliases))
    # Arm C fixed effective df rho=0.01
    mapping_c = fit.fixed_df_mapping(state, FIXED_DF_RHO)
    params_c = fit.ridge_params(state, float(mapping_c["alpha_actual"]))
    meta_c = dict(base); meta_c.update(common_meta)
    meta_c.update({
        "arm": "C", "selected_alpha_normalized": float(mapping_c["alpha_normalized"]),
        "achieved_df": float(mapping_c["achieved_df"]), "alpha_actual": float(mapping_c["alpha_actual"]),
        "arm_c_mapping": {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
                          for k, v in mapping_c.items()},
    })
    writer.add_record(meta_c, _artifact_arrays(state, params_c),
                      _predict_held(state, params_c, features_enc, variant, held_aliases))


def _unit_worker(encoder_id: str, universe: int) -> dict[str, Any]:
    spec = ENCODER_SPECS[encoder_id]
    arch = spec["architecture"]; seed = spec["seed"]; variant = ARCH_VARIANT[arch]
    root = Path(_G_ROOT); rb = _G_RB
    aliases = rb["all_scan_aliases"]
    holds = rb["folds_by_universe"][str(universe)]
    held_aliases = list(holds["held_scans"])
    held_participants = set(holds["held_participants"])
    fit_participants = set(holds["fit_participants"])
    if held_participants & fit_participants:
        raise P6CError("outer fit/held participant overlap")
    slots_all = rb["slot_by_universe"][str(universe)]
    slot_map_all = {int(si["slot"]): str(si["fit_scan_alias"]) for si in slots_all}
    if sorted(slot_map_all) != list(range(9)):
        raise P6CError("slot mapping must cover 0..8")
    fit_targets_u: dict[str, np.ndarray] = {}
    for pa, scans in rb["participant_alias_to_scans"].items():
        if pa in fit_participants:
            first = scans[0]
            if first not in _G_FIT_TARGETS:
                raise P6CError("missing fit target for outer-fit participant")
            fit_targets_u[first] = _G_FIT_TARGETS[first]
    if len(fit_targets_u) != 9:
        raise P6CError("expected nine outer-fit participant targets")
    if set(fit_targets_u) & set(held_aliases):
        raise P6CError("fit targets include outer-held scan aliases")
    if any(rb["scan_alias_to_participant_alias"][a] not in fit_participants for a in fit_targets_u):
        raise P6CError("fit target belongs to non-fit participant")
    features_enc = {a: _G_FEATURES[encoder_id][a] for a in aliases}
    writer = P6CShardWriter(root, encoder_id, universe)
    allocations = sorted([a for a in _G_MANIFEST["allocations"]
                          if int(a["universe"]) == int(universe)
                          and int(a["budget"]) in (1440, 720) and int(a["n_participants"]) in (3, 9)],
                         key=lambda a: a["allocation_id"])
    if len(allocations) != 48:
        raise P6CError("expected 48 P6-C allocations per universe")
    seen_alloc = set()
    for alloc in allocations:
        aid = str(alloc["allocation_id"])
        if aid in seen_alloc:
            raise P6CError("duplicate allocation id")
        seen_alloc.add(aid)
        alloc_slots = [int(s) for s in alloc["sorted_slots"]]
        if not alloc_slots or alloc_slots != sorted(set(alloc_slots)) or not set(alloc_slots) <= set(slot_map_all):
            raise P6CError("allocation slots invalid")
        slot_to_alias = {s: slot_map_all[s] for s in alloc_slots}
        for s in alloc_slots:
            pa = rb["scan_alias_to_participant_alias"][slot_to_alias[s]]
            if pa not in fit_participants:
                raise P6CError("allocation slot participant not outer-fit")
            if rb["participant_alias_to_scans"][pa][0] != slot_to_alias[s]:
                raise P6CError("allocation slot does not use lex-first training scan")
        inner_key = str(alloc["inner_partition_key"])
        if inner_key not in _G_MANIFEST["inner_partitions"]:
            raise P6CError("allocation inner partition key missing")
        inner_def = _G_MANIFEST["inner_partitions"][inner_key]
        if [int(x) for x in inner_def["sorted_slots"]] != alloc_slots or int(inner_def["n_participants"]) != int(alloc["n_participants"]):
            raise P6CError("inner partition definition differs from allocation")
        _process_allocation(writer, encoder_id, arch, seed, variant, universe, alloc, held_aliases,
                            slot_to_alias, inner_def, features_enc, fit_targets_u)
    receipt = writer.finalize()
    if int(receipt["record_count"]) != 96:
        raise P6CError(f"expected 96 records per P6-C shard, got {receipt['record_count']}")
    return receipt


def _run_once() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--private-root", type=Path, default=None)
    args = ap.parse_args()
    if args.workers < 1:
        raise P6CError("workers must be >= 1")
    started = time.monotonic(); cpu_start = time.process_time()
    verify_p6c_config()
    verify_p6c_preaccess_freeze()
    root = args.private_root.resolve() if args.private_root else Path(os.environ["P6C_PRIVATE_ROOT"]).resolve()
    pre = load_p6c_predeclaration(root)
    rb = verify_p6c_role_binding(pre, verify_pretrained_reuse_hashes=False)
    if sha256_file(MANIFEST_PATH) != pre["allocation_manifest_sha256"]:
        raise P6CError("allocation manifest binding mismatch")
    if ALPHA_GRID_EXTENDED != tuple(v for v in (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)):
        raise P6CError("extended alpha grid mismatch")
    if FIXED_DF_RHO != 0.01:
        raise P6CError("fixed-df rho mismatch")
    cache_path = HERE / "P6C_CACHE_VERIFICATION_RECEIPT.json"
    pilot_path = HERE / "P6C_PILOT_VERIFICATION_RECEIPT.json"
    if not cache_path.is_file() or not pilot_path.is_file():
        raise P6CError("cache verification or pilot verification receipt missing before matrix scaling")
    cache = load_json(cache_path); pilot = load_json(pilot_path)
    if (cache.get("schema") != "p6c-cache-verification-receipt-v1" or cache.get("verification_passed") is not True
            or cache.get("decision") != "CACHE_VERIFICATION_PASS"
            or cache.get("config_sha256") != sha256_file(P6C_CONFIG_PATH)
            or cache.get("preaccess_freeze_sha256") != sha256_file(HERE / "P6C_PREACCESS_FREEZE.json")):
        raise P6CError("P6-C cache verification receipt not PASS/fresh")
    if (pilot.get("schema") != "p6c-pilot-verification-receipt-v1" or pilot.get("verification_passed") is not True
            or pilot.get("decision") != "PILOT_VERIFICATION_PASS"
            or pilot.get("config_sha256") != sha256_file(P6C_CONFIG_PATH)
            or pilot.get("preaccess_freeze_sha256") != sha256_file(HERE / "P6C_PREACCESS_FREEZE.json")
            or pilot.get("cache_verification_receipt_sha256") != sha256_file(cache_path)):
        raise P6CError("P6-C pilot verification receipt not PASS/fresh")
    manifest = load_json(MANIFEST_PATH)
    if len(manifest.get("allocations", [])) != 432 or len(manifest.get("inner_partitions", {})) != 100:
        raise P6CError("allocation manifest structure invalid")
    p6c_allocs = [a for a in manifest["allocations"] if int(a["budget"]) in (1440, 720) and int(a["n_participants"]) in (3, 9)]
    if len(p6c_allocs) != 192:
        raise P6CError(f"expected 192 P6-C allocations, got {len(p6c_allocs)}")
    per_u = {u: sum(1 for a in p6c_allocs if int(a["universe"]) == u) for u in range(4)}
    if any(v != 48 for v in per_u.values()):
        raise P6CError("expected 48 P6-C allocations per universe")
    # Refuse overwrite existing shards/receipts.
    for eid in ENCODER_IDS:
        for u in range(4):
            for p in (root / "artifacts" / eid / f"u{u}.bin", root / "artifacts" / eid / f"u{u}.index.json",
                      root / "predictions" / eid / f"u{u}.bin", root / "predictions" / eid / f"u{u}.index.json"):
                if p.exists() or p.is_symlink():
                    raise P6CError(f"refusing to overwrite existing P6-C shard file {p.name}")
    out_path = root / "results" / "production_run_private.json"
    if out_path.exists() or out_path.is_symlink():
        raise P6CError("production run receipt already exists; refusing overwrite")
    features = load_random_feature_arrays(root, rb)
    target_role = {"target_scan_ids": rb["allowlist_scans"], "split": rb["split"], "release_metadata": rb["release_metadata"]}
    fit_targets: dict[str, np.ndarray] = {}
    for pa, scans in rb["participant_alias_to_scans"].items():
        first_alias = scans[0]
        sid = rb["scan_alias_to_id"][first_alias]
        rec = load_training_target_support(pre, role_binding=target_role, scan_id=sid, timing=None)
        qa = rec["qa"]
        if not (qa["source_checksum_verified_before_decode"] and qa["target_values_finite"]
                and qa["roi_order_digest_verified"] and qa["support_rows_verified"]
                and qa["target_array_persisted"] is False):
            raise P6CError("fit-target QA/role contract failed")
        fit_targets[first_alias] = np.asarray(rec["support_target"], dtype=np.float64)
    if len(fit_targets) != 12:
        raise P6CError("expected exactly 12 lex-first fit target scans")
    global _G_FEATURES, _G_FIT_TARGETS, _G_MANIFEST, _G_RB, _G_ROOT
    _G_FEATURES = features; _G_FIT_TARGETS = fit_targets; _G_MANIFEST = manifest
    _G_RB = rb; _G_ROOT = str(root)
    units = [(eid, u) for eid in ENCODER_IDS for u in range(4)]
    if len(units) != 40:
        raise P6CError("expected 40 encoder-universe shards")
    shard_receipts: list[dict[str, Any]] = []
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=ctx) as ex:
        futs = {ex.submit(_unit_worker, eid, u): (eid, u) for eid, u in units}
        for fut in as_completed(futs):
            eid, u = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:
                raise P6CError(f"P6-C matrix worker failed for {eid}/u{u}: {type(exc).__name__}: {exc}") from exc
            shard_receipts.append(res)
            print(f"shard complete encoder={eid} universe={u} records={res['record_count']} artifact_bytes={res['artifact_bytes']} pred_bytes={res['prediction_bytes']}", flush=True)
    shard_receipts.sort(key=lambda r: (r["encoder_id"], int(r["universe"])))
    if len(shard_receipts) != 40:
        raise P6CError("shard receipt count mismatch")
    seen = set()
    for r in shard_receipts:
        key = (r["encoder_id"], int(r["universe"]))
        if key in seen:
            raise P6CError("duplicate shard receipt key")
        seen.add(key)
        if int(r["record_count"]) != 96:
            raise P6CError("P6-C shard record count mismatch")
    total_records = int(sum(int(r["record_count"]) for r in shard_receipts))
    if total_records != 3840:
        raise P6CError(f"P6-C matrix record count mismatch {total_records}")
    total_artifact_bytes = int(sum(int(r["artifact_bytes"]) for r in shard_receipts))
    total_prediction_bytes = int(sum(int(r["prediction_bytes"]) for r in shard_receipts))
    wall = time.monotonic() - started
    usage = resource.getrusage(resource.RUSAGE_SELF)
    storage = measure_p6c_storage(root)
    allocated_cpu = float(wall * int(args.workers) / 3600.0)
    receipt = {
        "schema": "p6c-random-production-run-private-v1", "stage": "P6-C",
        "phase": "random_matrix_production", "created_utc": _now(),
        "config_sha256": sha256_file(P6C_CONFIG_PATH),
        "preaccess_freeze_sha256": sha256_file(HERE / "P6C_PREACCESS_FREEZE.json"),
        "cache_verification_receipt_sha256": sha256_file(cache_path),
        "pilot_verification_receipt_sha256": sha256_file(pilot_path),
        "encoder_count": len(ENCODER_IDS), "unit_count": len(units),
        "record_count": total_records, "expected_full_record_count": 3840,
        "matrix_counts_verified": {"outer_fit_configurations": total_records, "inner_fit_partitions": 5760,
                                   "ridge_solves_or_equivalent": 78720,
                                   "condition_groups": 80, "allocations_per_encoder": 192},
        "artifact_bytes": total_artifact_bytes, "prediction_bytes": total_prediction_bytes,
        "workers": int(args.workers), "shard_receipts": shard_receipts,
        "runtime": {"wall_seconds": float(wall), "process_cpu_seconds": float(time.process_time() - cpu_start),
                    "max_rss_kb": int(usage.ru_maxrss), "workers": int(args.workers),
                    "allocated_cpu_core_hours_wall_times_workers": allocated_cpu,
                    "allocated_gpu_hours": 0.0, "gpu_count": 0,
                    "private_storage_current_p6c_root": storage},
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "fit_target_scope": "training-role fit targets only for 12 lex-first scan aliases; each universe worker uses only its 9 outer-fit participant targets; held-scan target arrays not loaded in production fitting",
        "held_scan_predictions_use_targets": False,
        "development_access": False, "locked_test_access": False,
        "pretrained_p6b1_not_refit": True,
    }
    write_json(out_path, receipt, private=True)
    ledger = append_p6c_resource_event(root, {
        "phase": "p6c_random_matrix_production", "job": f"p6c_matrix_w{int(args.workers)}",
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
        "workers": int(args.workers), "allocated_cpu_core_hours": allocated_cpu,
        "allocated_gpu_hours": 0.0, "success": True, "error": None, "record_count": total_records,
    })
    if not (ledger["within_cpu_cap"] and ledger["within_gpu_cap"] and ledger["within_storage_cap"]):
        raise P6CError("CUMULATIVE P6-C RESOURCE CAP EXCEEDED AFTER RANDOM MATRIX; STOP")
    print(json.dumps({
        "status": "PASS", "record_count": total_records, "unit_count": len(units),
        "artifact_bytes": total_artifact_bytes, "prediction_bytes": total_prediction_bytes,
        "wall_seconds": round(float(wall), 3), "workers": int(args.workers),
        "allocated_cpu_core_hours": round(allocated_cpu, 6),
        "cumulative_cpu_core_hours": round(ledger["cumulative_allocated_cpu_core_hours"], 6),
        "cumulative_gpu_hours": round(ledger["cumulative_allocated_gpu_hours"], 6),
        "private_storage_apparent_bytes": storage["apparent_bytes"],
        "integrity": "artifact_bytes=%d prediction_bytes=%d" % (total_artifact_bytes, total_prediction_bytes),
    }, sort_keys=True))
    return 0


def main() -> int:
    started = time.monotonic()
    root_env = os.environ.get("P6C_PRIVATE_ROOT")
    success = False
    error_msg = None
    try:
        rc = _run_once()
        success = True
        return rc
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if not success and root_env:
            workers = 1
            try:
                if "--workers" in sys.argv:
                    workers = int(sys.argv[sys.argv.index("--workers") + 1])
            except Exception:
                pass
            wall = time.monotonic() - started
            try:
                root = Path(root_env).resolve()
                if root.is_dir():
                    append_p6c_resource_event(root, {
                        "phase": "p6c_random_matrix_failed", "job": f"p6c_matrix_w{workers}",
                        "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                        "workers": workers, "allocated_cpu_core_hours": float(wall * workers / 3600.0),
                        "allocated_gpu_hours": 0.0, "success": False, "error": error_msg,
                    })
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
