#!/usr/bin/env python3
"""P6-D-A Amendment A1 production: 4,320 scan-specific transductive_full501 Ridge models.

Four universe workers; each worker loads ONLY its universe's 9 outer-fit participants' lex-first
fit target scans (no held-scan target access in scaling/fitting). For every primary allocation x
held scan: fit per-feature mean/scale on that held scan's 501 features (EEG only), transform
allocated training features and that scan with the same scaler, refit intercept Ridge at the
frozen P6-B1 Arm A selected normalized alpha, predict only that scan. Non-deployable/transductive.
"""
from __future__ import annotations

import argparse
import datetime
import gc
import json
import multiprocessing as mp
import os
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[3]
for _d in (str(HERE), str(WORKTREE / "pilot/transfer/p6/p6b1"), str(WORKTREE / "pilot/transfer/p6/p6a1")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from p6da_common import (ALL_REPS, BUDGETS, CAPS, NS, P6DA_CONFIG_PATH, P6DAError, PRIMARY_DIMS, PRIMARY_VARIANTS,
                         P6DAShardWriter, append_p6da_resource_event, load_json, load_p6b1_primary_features,
                         load_p6da_predeclaration, load_targets, now, p6b1_shard_paths, p6d_allocations,
                         sha256_file, verify_p6da_config, verify_p6da_preaccess_freeze, verify_p6da_role_binding,
                         verify_reuse_file, write_json)

_G_FEATURES: dict[str, dict[str, np.ndarray]] = {}
_G_PRE: dict[str, Any] = {}
_G_RB: dict[str, Any] = {}
_G_MANIFEST: dict[str, Any] = {}
_G_ROOT: str = ""


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _transductive_fit_predict(X_train: np.ndarray, Y_train: np.ndarray, X_eval: np.ndarray,
                              alpha_norm: float) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    X_tr = np.asarray(X_train, dtype=np.float64); Y = np.asarray(Y_train, dtype=np.float64); X_ev = np.asarray(X_eval, dtype=np.float64)
    if X_tr.ndim != 2 or Y.ndim != 2 or X_ev.ndim != 2 or X_tr.shape[0] != Y.shape[0] or X_ev.shape[1] != X_tr.shape[1]:
        raise P6DAError("invalid transductive fit matrices")
    if not (np.isfinite(X_tr).all() and np.isfinite(Y).all() and np.isfinite(X_ev).all()):
        raise P6DAError("nonfinite transductive fit matrices")
    mean_e = X_ev.mean(axis=0); scale_e = X_ev.std(axis=0, ddof=0); zv = scale_e <= 0.0
    scale_e = np.where(zv, 1.0, scale_e)
    if not (np.isfinite(mean_e).all() and np.isfinite(scale_e).all() and np.all(scale_e > 0)):
        raise P6DAError("invalid eval scaler")
    Z = (X_tr - mean_e[None, :]) / scale_e[None, :]
    design_mean = Z.mean(axis=0); target_mean = Y.mean(axis=0)
    Zc = Z - design_mean[None, :]; Yc = Y - target_mean[None, :]
    U, s, vt = np.linalg.svd(Zc, full_matrices=False)
    proj = U.T @ Yc
    n_train = int(X_tr.shape[0]); alpha_actual = float(alpha_norm) * float(n_train)
    if not np.isfinite(alpha_actual) or alpha_actual <= 0:
        raise P6DAError("invalid alpha actual")
    factors = s / (s * s + alpha_actual)
    beta = vt.T @ (factors[:, None] * proj)
    intercept = target_mean - design_mean @ beta
    pred = ((X_ev - mean_e[None, :]) / scale_e[None, :]) @ beta + intercept[None, :]
    if not (np.isfinite(beta).all() and np.isfinite(intercept).all() and np.isfinite(pred).all()):
        raise P6DAError("nonfinite transductive output")
    arrays = {"feature_mean": np.asarray(mean_e, dtype=np.float64), "feature_scale": np.asarray(scale_e, dtype=np.float64),
              "singular_values": np.asarray(s, dtype=np.float64), "coef": np.asarray(beta, dtype=np.float64),
              "intercept": np.asarray(intercept, dtype=np.float64)}
    info = {"n_fit_rows": n_train, "n_features": int(X_tr.shape[1]), "design_dimension": int(X_tr.shape[1]),
            "rank": int(np.sum(s > 0.0)), "scaler_zero_variance_count": int(np.sum(zv)),
            "alpha_actually": alpha_actual, "pred_shape": list(pred.shape)}
    return arrays, {"info": info, "prediction": np.asarray(pred, dtype=np.float32)}


def _universe_worker(u: int) -> dict[str, Any]:
    variant_list = list(PRIMARY_VARIANTS)
    rb = _G_RB; pre = _G_PRE; manifest = _G_MANIFEST; root = Path(_G_ROOT)
    folds = rb["folds_by_universe"][str(u)]
    held_scans = list(folds["held_scans"]); fit_participants = set(folds["fit_participants"]); held_participants = set(folds["held_participants"])
    if fit_participants & held_participants: raise P6DAError("outer participants overlap")
    slot_map = {int(s["slot"]): str(s["fit_scan_alias"]) for s in rb["slot_by_universe"][str(u)]}
    # Strict target isolation: load ONLY 9 outer-fit participants' lex-first fit target scans for this universe.
    fit_aliases = sorted({str(s["fit_scan_alias"]) for s in rb["slot_by_universe"][str(u)]})
    if len(fit_aliases) != 9:
        raise P6DAError("expected nine outer-fit fit target scans")
    if set(fit_aliases) & set(held_scans):
        raise P6DAError("fit target alias intersects outer-held scan")
    fit_targets = load_targets(pre, rb, aliases=fit_aliases)
    if len(fit_targets) != 9:
        raise P6DAError("fit target load count mismatch")
    allocs = sorted([a for a in p6d_allocations(manifest) if int(a["universe"]) == int(u)], key=lambda a: a["allocation_id"])
    if len(allocs) != 48:
        raise P6DAError("expected 48 allocations per universe")
    receipts = []
    for variant in variant_list:
        d = PRIMARY_DIMS[variant]
        # Load frozen P6-B1 Arm A selected alpha per allocation from verified artifact index metadata only.
        idx_path = verify_reuse_file(pre, f"p6b1_shard:{variant}:{u}:artifact_index")
        idx = load_json(idx_path)
        sel_by_alloc = {}
        for rec in idx["records"]:
            if str(rec.get("arm")) != "A" or rec.get("pca_rank") is not None or str(rec.get("variant")) != variant:
                continue
            aid = str(rec["allocation_id"])
            selA = float(rec["selected_alpha_A"]); selN = float(rec["selected_alpha_normalized"])
            if selA != selN: raise P6DAError("P6-B1 Arm A selected alpha mismatch")
            sel_by_alloc[aid] = selN
        if len(sel_by_alloc) != 108:
            raise P6DAError(f"P6-B1 artifact index arm A count unexpected {variant}/u{u}: {len(sel_by_alloc)}")
        writer = P6DAShardWriter(root, "transductive", variant, u)
        records_n = 0
        for alloc in allocs:
            aid = str(alloc["allocation_id"])
            if aid not in sel_by_alloc: raise P6DAError("allocated id missing P6-B1 alpha")
            alpha_norm = float(sel_by_alloc[aid])
            slots = [int(s) for s in alloc["sorted_slots"]]
            seg_by_slot = {int(s["slot"]): s for s in alloc["slot_segments"]}
            chunks = []; y_chunks = []; fit_aliases_alloc = []
            for slot in slots:
                alias = slot_map[slot]; seg = seg_by_slot[slot]
                pa = rb["scan_alias_to_participant_alias"][alias]
                if pa not in fit_participants or rb["participant_alias_to_scans"][pa][0] != alias:
                    raise P6DAError("allocation slot does not use outer-fit lex-first scan")
                if alias in held_scans or alias not in fit_targets:
                    raise P6DAError("held target isolation violation")
                st, en = int(seg["start"]), int(seg["end_exclusive"]); L = int(seg["length"])
                if en - st != L or L != int(alloc["frames_per_participant"]):
                    raise P6DAError("segment bounds invalid")
                chunks.append(_G_FEATURES[alias][variant][st:en].astype(np.float64, copy=False))
                y_chunks.append(fit_targets[alias][st:en])
                fit_aliases_alloc.append(alias)
            X_train = np.concatenate(chunks, axis=0); Y_train = np.concatenate(y_chunks, axis=0)
            if X_train.shape != (int(alloc["budget"]), d) or Y_train.shape != (int(alloc["budget"]), 64):
                raise P6DAError("transductive training matrix shape invalid")
            if not (np.isfinite(X_train).all() and np.isfinite(Y_train).all()):
                raise P6DAError("transductive training matrix nonfinite")
            for h_alias in held_scans:
                pa_h = rb["scan_alias_to_participant_alias"][h_alias]
                if pa_h not in held_participants:
                    raise P6DAError("held scan participant not outer-held")
                X_eval = _G_FEATURES[h_alias][variant]
                if X_eval.shape != (501, d):
                    raise P6DAError("held eval feature shape invalid")
                arrays, res = _transductive_fit_predict(X_train, Y_train, X_eval, alpha_norm)
                meta = {
                    "schema": "p6da-transductive-scan-fit-record-meta-v1", "stage": "P6-D-A",
                    "variant": variant, "family": variant.split("_")[0], "allocation_id": aid,
                    "universe": int(u), "draw": int(alloc["draw"]), "budget": int(alloc["budget"]),
                    "n_participants": int(alloc["n_participants"]),
                    "frames_per_participant": int(alloc["frames_per_participant"]),
                    "inner_partition_key": str(alloc["inner_partition_key"]),
                    "held_scan_alias": h_alias, "held_participant_alias": pa_h,
                    "fit_scan_aliases": sorted(fit_aliases_alloc),
                    "slot_items": [{"slot": int(s), "alias": slot_map[int(s)], "segment": seg_by_slot[int(s)]} for s in slots],
                    "selected_alpha_normalized": alpha_norm, "selected_alpha_source": "frozen P6-B1 Arm A selected_alpha_A for same variant/allocation",
                    "n_fit_rows": int(res["info"]["n_fit_rows"]), "n_features": d, "design_dimension": d,
                    "rank": int(res["info"]["rank"]), "feature_zero_variance_count": int(res["info"]["scaler_zero_variance_count"]),
                    "alpha_actual": float(res["info"]["alpha_actually"]),
                    "eval_scaler_frame_count": 501, "eval_scaler_scan_alias": h_alias,
                    "transductive_regime": "scan_specific_transductive_full501_non_deployable",
                    "deployable": False, "non_deployable_retrospective_transductive": True,
                    "eval_scaler_fit_on_eeg_features_only": True, "held_target_access_during_scaling_fitting_prediction": False,
                    "amendment": "P6-D-A A1",
                }
                writer.add_record(meta, arrays, res["prediction"]); records_n += 1
            del chunks, y_chunks, X_train, Y_train
        rc = writer.finalize()
        if int(rc["record_count"]) != 48 * len(held_scans):
            raise P6DAError(f"transductive shard record count mismatch {variant}/u{u}: {rc['record_count']}")
        receipts.append(rc)
        print(f"transductive shard complete variant={variant} universe={u} records={rc['record_count']}", flush=True)
    return {"universe": u, "shard_receipts": receipts, "fit_target_aliases_count": 9, "fit_target_aliases": fit_aliases,
            "held_target_alias_accessed_in_fit_worker": False}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--private-root", type=Path, default=None)
    args = ap.parse_args()
    if args.workers < 1: raise P6DAError("workers must >=1")
    started = time.monotonic(); cpu_start = time.process_time()
    root = args.private_root.resolve() if args.private_root else Path(os.environ.get("P6DA_PRIVATE_ROOT") or os.environ["P6D_PRIVATE_ROOT"]).resolve()
    success = False; err_msg = None
    try:
        verify_p6da_config(); verify_p6da_preaccess_freeze()
        pre = load_p6da_predeclaration(root); rb = verify_p6da_role_binding(pre, verify_reuse_hashes=False)
        manifest = load_json(WORKTREE / "pilot/transfer/p6/p6b0/P6B0_ALLOCATION_MANIFEST.json")
        # refuse overwrite existing transductive shards/receipt
        for variant in PRIMARY_VARIANTS:
            for u in range(4):
                for p in (root / "artifacts/transductive" / variant / f"u{u}.bin", root / "predictions/transductive" / variant / f"u{u}.bin",
                          root / "artifacts/transductive" / variant / f"u{u}.index.json", root / "predictions/transductive" / variant / f"u{u}.index.json"):
                    if p.exists() or p.is_symlink(): raise P6DAError(f"refusing overwrite transductive shard {p.name}")
        out_path = root / "results" / "transductive_run_private.json"
        if out_path.exists() or out_path.is_symlink(): raise P6DAError("transductive run receipt exists")
        features = load_p6b1_primary_features(pre, rb)
        global _G_FEATURES, _G_PRE, _G_RB, _G_MANIFEST, _G_ROOT
        _G_FEATURES = features; _G_PRE = pre; _G_RB = rb; _G_MANIFEST = manifest; _G_ROOT = str(root)
        worker_results = []
        ctx = mp.get_context("fork")
        with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=ctx) as ex:
            futs = {ex.submit(_universe_worker, u): u for u in range(4)}
            for fut in as_completed(futs):
                u = futs[fut]
                try:
                    worker_results.append(fut.result())
                except Exception as exc:
                    raise P6DAError(f"transductive worker failed universe={u}: {type(exc).__name__}: {exc}") from exc
        worker_results.sort(key=lambda r: r["universe"])
        shard_receipts = [sr for r in worker_results for sr in r["shard_receipts"]]
        if len(shard_receipts) != 24:
            raise P6DAError("transductive shard receipt count !=24")
        total_records = int(sum(int(sr["record_count"]) for sr in shard_receipts))
        if total_records != 4320:
            raise P6DAError(f"transductive record count {total_records} != 4320")
        wall = time.monotonic() - started; usage = resource.getrusage(resource.RUSAGE_SELF)
        private_receipt = {
            "schema": "p6da-transductive-run-private-v1", "stage": "P6-D-A", "phase": "transductive_scan_specific_models",
            "created_utc": _now(), "config_sha256": sha256_file(P6DA_CONFIG_PATH),
            "preaccess_freeze_sha256": sha256_file(HERE / "P6DA_PREACCESS_FREEZE.json"),
            "outer_model_count": 4320, "allocations_representations": 1152, "shard_count": 24,
            "shard_receipts": shard_receipts, "worker_results": worker_results,
            "target_isolation": {"fit_workers_loaded_only_9_universe_outer_fit_lex_first_targets": True,
                                 "held_target_aliases_loaded_in_fit_workers": False,
                                 "held_target_access_during_scaling_fitting_prediction": False},
            "deployable": False, "transductive_non_deployable": True,
            "runtime": {"wall_seconds": float(wall), "process_cpu_seconds": float(time.process_time() - cpu_start),
                        "max_rss_kb": int(usage.ru_maxrss), "workers": int(args.workers),
                        "allocated_cpu_core_hours_wall_times_workers": float(wall * int(args.workers) / 3600.0),
                        "allocated_gpu_hours": 0.0},
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "development_access": False, "locked_test_access": False,
        }
        write_json(out_path, private_receipt, private=True)
        wall_event = append_p6da_resource_event(root, {"phase": "p6da_transductive_fit_predict", "job": f"p6da_transductive_w{int(args.workers)}",
                                                         "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                                                         "allocated_cpu_core_hours": float(wall * int(args.workers) / 3600.0), "allocated_gpu_hours": 0.0,
                                                         "success": True, "error": None, "outer_models": 4320})
        if not (wall_event["within_cpu_cap"] and wall_event["within_gpu_cap"] and wall_event["within_storage_cap"]):
            raise P6DAError("P6-D-A cumulative cap exceeded after transductive phase")
        success = True
        print(json.dumps({"status": "PASS", "phase": "p6da_transductive_fit_predict", "outer_models": 4320,
                          "shards": 24, "wall_seconds": round(float(wall), 3),
                          "cumulative_cpu_core_hours": wall_event["cumulative_allocated_cpu_core_hours"],
                          "cumulative_gpu_hours": wall_event["cumulative_allocated_gpu_hours"],
                          "private_storage_bytes": wall_event["storage_current_p6da_root"]["apparent_bytes"]}, sort_keys=True))
        return 0
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"; raise
    finally:
        if not success:
            try:
                wall = time.monotonic() - started
                append_p6da_resource_event(root, {"phase": "p6da_transductive_fit_predict_failed", "job": f"p6da_transductive_w{int(args.workers)}",
                                                    "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                                                    "allocated_cpu_core_hours": float(wall * int(args.workers) / 3600.0), "allocated_gpu_hours": 0.0,
                                                    "success": False, "error": err_msg})
            except Exception: pass


if __name__ == "__main__":
    raise SystemExit(main())
