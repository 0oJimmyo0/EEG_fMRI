#!/usr/bin/env python3
"""P6-D-A Amendment A2 production: 192 allocation-specific UBM alternative-scaler outer models.

Reads verified target-free UBM alternative feature caches (allocation-specific official RobustScaler
built from deduplicated allocated outer-training sample unions) and refits the original training-only
StandardScaler+Ridge readout at frozen P6-B1 Arm A selected alpha for M1_ordered. Preserves original
readout/scoring contract; non-primary non-deployable training-only scaler-access sensitivity.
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

from p6da_common import (BUDGETS, NS, P6DA_CONFIG_PATH, P6DAError, PRIMARY_DIMS, P6DAShardWriter,
                         append_p6da_resource_event, load_json, load_p6da_predeclaration, load_targets, now,
                         p6d_allocations, sha256_file, verify_p6da_config, verify_p6da_preaccess_freeze,
                         verify_p6da_role_binding, verify_reuse_file, write_json)

_G_PRE: dict[str, Any] = {}
_G_RB: dict[str, Any] = {}
_G_MANIFEST: dict[str, Any] = {}
_G_ROOT: str = ""


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _fit_predict_training_scaler(X_train: np.ndarray, Y_train: np.ndarray, held_features: np.ndarray, alpha_norm: float):
    X_tr = np.asarray(X_train, dtype=np.float64); Y = np.asarray(Y_train, dtype=np.float64); X_ev = np.asarray(held_features, dtype=np.float64)
    if X_tr.ndim != 2 or Y.ndim != 2 or X_ev.ndim != 3 or X_tr.shape[0] != Y.shape[0] or X_ev.shape[1:] != (501, X_tr.shape[1]):
        raise P6DAError("invalid UBM fit matrices")
    if not (np.isfinite(X_tr).all() and np.isfinite(Y).all() and np.isfinite(X_ev).all()):
        raise P6DAError("nonfinite UBM fit matrices")
    mean = X_tr.mean(axis=0); scale = X_tr.std(axis=0, ddof=0); zv = scale <= 0.0; scale = np.where(zv, 1.0, scale)
    Z = (X_tr - mean[None, :]) / scale[None, :]
    design_mean = Z.mean(axis=0); target_mean = Y.mean(axis=0)
    Zc = Z - design_mean[None, :]; Yc = Y - target_mean[None, :]
    U, s, vt = np.linalg.svd(Zc, full_matrices=False)
    proj = U.T @ Yc
    n_train = int(X_tr.shape[0]); alpha_actual = float(alpha_norm) * float(n_train)
    if not np.isfinite(alpha_actual) or alpha_actual <= 0:
        raise P6DAError("invalid UBM alpha actual")
    factors = s / (s * s + alpha_actual)
    beta = vt.T @ (factors[:, None] * proj); intercept = target_mean - design_mean @ beta
    preds = []
    for hi in range(X_ev.shape[0]):
        p = ((X_ev[hi] - mean[None, :]) / scale[None, :]) @ beta + intercept[None, :]
        if not np.isfinite(p).all(): raise P6DAError("nonfinite UBM held prediction")
        preds.append(np.asarray(p, dtype=np.float32))
    pred_stack = np.stack(preds, axis=0)
    arrays = {"feature_mean": mean, "feature_scale": scale, "singular_values": s, "coef": beta, "intercept": intercept}
    return arrays, {"n_fit_rows": n_train, "n_features": int(X_tr.shape[1]), "design_dimension": int(X_tr.shape[1]),
                    "rank": int(np.sum(s > 0.0)), "feature_zero_variance_count": int(np.sum(zv)),
                    "alpha_actual": alpha_actual}, pred_stack


def _universe_worker(u: int) -> dict[str, Any]:
    rb = _G_RB; pre = _G_PRE; manifest = _G_MANIFEST; root = Path(_G_ROOT)
    folds = rb["folds_by_universe"][str(u)]
    held_scans = list(folds["held_scans"]); fit_participants = set(folds["fit_participants"]); held_participants = set(folds["held_participants"])
    if fit_participants & held_participants: raise P6DAError("outer participants overlap")
    slot_map = {int(s["slot"]): str(s["fit_scan_alias"]) for s in rb["slot_by_universe"][str(u)]}
    fit_aliases = sorted({str(s["fit_scan_alias"]) for s in rb["slot_by_universe"][str(u)]})
    if len(fit_aliases) != 9 or set(fit_aliases) & set(held_scans):
        raise P6DAError("fit target isolation invalid")
    fit_targets = load_targets(pre, rb, aliases=fit_aliases)
    if len(fit_targets) != 9: raise P6DAError("fit target load count mismatch")
    # P6-B1 Arm A frozen selected alpha for M1_ordered allocation
    idx_path = verify_reuse_file(pre, f"p6b1_shard:M1_ordered:{u}:artifact_index")
    idx = load_json(idx_path)
    sel_by_alloc = {}
    for rec in idx["records"]:
        if str(rec.get("arm")) != "A" or rec.get("pca_rank") is not None or str(rec.get("variant")) != "M1_ordered":
            continue
        aid = str(rec["allocation_id"]); selA = float(rec["selected_alpha_A"]); selN = float(rec["selected_alpha_normalized"])
        if selA != selN: raise P6DAError("P6-B1 M1 Arm A selected alpha mismatch")
        sel_by_alloc[aid] = selN
    if len(sel_by_alloc) != 108: raise P6DAError("P6-B1 M1 artifact index arm A count unexpected")
    allocs = sorted([a for a in p6d_allocations(manifest) if int(a["universe"]) == int(u)], key=lambda a: a["allocation_id"])
    if len(allocs) != 48: raise P6DAError("expected 48 allocations per universe")
    receipts = []
    feat_dir = root / "features" / "ubm_alternative"
    for alloc in allocs:
        aid = str(alloc["allocation_id"])
        if aid not in sel_by_alloc: raise P6DAError("UBM allocation alpha missing")
        alpha_norm = float(sel_by_alloc[aid])
        npz_path = feat_dir / f"{aid}.npz"; meta_path = feat_dir / f"{aid}.meta.json"
        if not npz_path.is_file() or not meta_path.is_file() or npz_path.is_symlink() or meta_path.is_symlink():
            raise P6DAError(f"UBM alternate features missing {aid}")
        meta = load_json(meta_path)
        if meta.get("schema") != "p6da-ubm-alternative-feature-cache-v1" or meta.get("allocation_id") != aid or meta.get("variant") != "M1_ordered":
            raise P6DAError("UBM feature meta identity invalid")
        if int(meta.get("universe", -1)) != int(u) or int(meta.get("draw", -1)) != int(alloc["draw"]) or int(meta.get("budget", -1)) != int(alloc["budget"]) or int(meta.get("n_participants", -1)) != int(alloc["n_participants"]):
            raise P6DAError("UBM feature meta allocation identity mismatch")
        if meta.get("target_source_opened") is not False or meta.get("held_target_opened") is not False:
            raise P6DAError("UBM feature meta target flags invalid")
        if sha256_file(npz_path) != meta.get("sha256") or npz_path.stat().st_size != int(meta.get("bytes", -1)):
            raise P6DAError("UBM feature npz hash mismatch")
        if list(meta.get("held_aliases", [])) != held_scans:
            raise P6DAError("UBM feature held aliases mismatch")
        slots = [int(s) for s in alloc["sorted_slots"]]
        slot_items = meta.get("slot_items", [])
        if [int(x["slot"]) for x in slot_items] != slots:
            raise P6DAError("UBM feature slot order mismatch")
        seg_by_slot = {int(s["slot"]): s for s in alloc["slot_segments"]}
        y_chunks = []
        for it in slot_items:
            sl = int(it["slot"]); al = str(it["alias"]); seg = seg_by_slot[sl]
            if al != slot_map[sl] or int(it["start"]) != int(seg["start"]) or int(it["end"]) != int(seg["end_exclusive"]):
                raise P6DAError("UBM feature slot/segment mismatch")
            if al not in fit_targets or al in held_scans:
                raise P6DAError("held target isolation violation in UBM fit")
            y_chunks.append(fit_targets[al][int(seg["start"]):int(seg["end_exclusive"])])
        Y_train = np.concatenate(y_chunks, axis=0)
        with np.load(npz_path, allow_pickle=False) as z:
            if set(z.files) != {"train_features", "held_features"}:
                raise P6DAError("UBM feature npz keys invalid")
            X_tr = np.asarray(z["train_features"]); X_he = np.asarray(z["held_features"])
        if X_tr.shape != (int(alloc["budget"]), 1536) or X_he.shape != (len(held_scans), 501, 1536) or X_tr.dtype != np.float32 or X_he.dtype != np.float32:
            raise P6DAError("UBM feature shapes/dtypes invalid")
        if Y_train.shape != (int(alloc["budget"]), 64): raise P6DAError("UBM training target shape invalid")
        arrays, info, pred_stack = _fit_predict_training_scaler(X_tr, Y_train, X_he, alpha_norm)
        writer = P6DAShardWriter(root, "ubm_alternative", aid, u)
        record_meta = {
            "schema": "p6da-ubm-alternative-fit-record-meta-v1", "stage": "P6-D-A", "variant": "M1_ordered", "family": "M1",
            "allocation_id": aid, "universe": int(u), "draw": int(alloc["draw"]), "budget": int(alloc["budget"]),
            "n_participants": int(alloc["n_participants"]), "frames_per_participant": int(alloc["frames_per_participant"]),
            "inner_partition_key": str(alloc["inner_partition_key"]), "held_scan_aliases": held_scans,
            "fit_scan_aliases": sorted(str(it["alias"]) for it in slot_items),
            "slot_items": slot_items, "selected_alpha_normalized": alpha_norm,
            "selected_alpha_source": "frozen P6-B1 Arm A selected_alpha_A for M1_ordered/allocation",
            "n_fit_rows": int(info["n_fit_rows"]), "n_features": 1536, "design_dimension": 1536,
            "rank": int(info["rank"]), "feature_zero_variance_count": int(info["feature_zero_variance_count"]),
            "alpha_actual": float(info["alpha_actual"]),
            "readout_contract": "original P6-B1 training-only StandardScaler+Ridge(svd,fit_intercept=True) at frozen Arm A alpha; alternative scaler is upstream UBM input normalization only",
            "ubm_alternative_regime": "UBM_fullrecord_vs_training_scaler_allocation_specific",
            "non_primary_non_deployable_training_scaler_preserved": False,
            "deployable": False, "training_only_scaler_sensitivity": True,
            "universal_full_record_preprocessing_distinguished": True,
            "feature_cache_sha256_private": meta.get("sha256"),
            "scaler_center": meta.get("scaler_center"), "scaler_scale": meta.get("scaler_scale"),
            "scaler_unique_sample_count": int(meta["scaler_diagnostics"]["unique_sample_count"]),
            "scaler_overlap_duplicates_removed": int(meta["scaler_diagnostics"]["overlap_duplicates_removed"]),
            "target_access_during_scaler_extraction_or_fitting": False,
            "amendment": "P6-D-A A2",
        }
        writer.add_record(record_meta, arrays, pred_stack)
        rc = writer.finalize()
        if int(rc["record_count"]) != 1: raise P6DAError("UBM alt shard record count !=1")
        receipts.append(rc)
        print(f"UBM alt fit complete allocation={aid}", flush=True)
        del X_tr, X_he, Y_train, arrays, pred_stack
        gc.collect()
    return {"universe": u, "shard_receipts": receipts, "fit_target_aliases_count": 9,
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
        allocs = p6d_allocations(manifest)
        for alloc in allocs:
            aid = str(alloc["allocation_id"]); u = int(alloc["universe"])
            for p in (root / "artifacts/ubm_alternative" / aid / f"u{u}.bin", root / "predictions/ubm_alternative" / aid / f"u{u}.bin",
                      root / "artifacts/ubm_alternative" / aid / f"u{u}.index.json", root / "predictions/ubm_alternative" / aid / f"u{u}.index.json"):
                if p.exists() or p.is_symlink(): raise P6DAError(f"refusing overwrite UBM alt shard {p.name}")
        out_path = root / "results" / "ubm_alternative_run_private.json"
        if out_path.exists() or out_path.is_symlink(): raise P6DAError("UBM alt run receipt exists")
        global _G_PRE, _G_RB, _G_MANIFEST, _G_ROOT
        _G_PRE = pre; _G_RB = rb; _G_MANIFEST = manifest; _G_ROOT = str(root)
        worker_results = []
        ctx = mp.get_context("fork")
        with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=ctx) as ex:
            futs = {ex.submit(_universe_worker, u): u for u in range(4)}
            for fut in as_completed(futs):
                u = futs[fut]
                try: worker_results.append(fut.result())
                except Exception as exc:
                    raise P6DAError(f"UBM alt fit worker failed universe={u}: {type(exc).__name__}: {exc}") from exc
        worker_results.sort(key=lambda r: r["universe"])
        shard_receipts = [sr for r in worker_results for sr in r["shard_receipts"]]
        if len(shard_receipts) != 192: raise P6DAError("UBM alt shard receipt count !=192")
        total_records = int(sum(int(sr["record_count"]) for sr in shard_receipts))
        if total_records != 192: raise P6DAError("UBM alt record count !=192")
        wall = time.monotonic() - started; usage = resource.getrusage(resource.RUSAGE_SELF)
        private = {"schema": "p6da-ubm-alternative-run-private-v1", "stage": "P6-D-A", "phase": "ubm_alternative_fixed_alpha_outer_models",
                   "created_utc": _now(), "config_sha256": sha256_file(P6DA_CONFIG_PATH),
                   "preaccess_freeze_sha256": sha256_file(HERE / "P6DA_PREACCESS_FREEZE.json"),
                   "outer_model_count": 192, "shard_count": 192, "shard_receipts": shard_receipts, "worker_results": worker_results,
                   "target_isolation": {"fit_workers_loaded_only_9_universe_outer_fit_lex_first_targets": True,
                                        "held_target_aliases_loaded_in_fit_workers": False,
                                        "held_target_access_during_scaler_extraction_fitting_prediction": False},
                   "non_primary_non_deployable": True, "training_only_scaler_sensitivity": True,
                   "runtime": {"wall_seconds": float(wall), "process_cpu_seconds": float(time.process_time() - cpu_start),
                               "max_rss_kb": int(usage.ru_maxrss), "workers": int(args.workers),
                               "allocated_cpu_core_hours_wall_times_workers": float(wall * int(args.workers) / 3600.0),
                               "allocated_gpu_hours": 0.0}, "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
        write_json(out_path, private, private=True)
        ledger = append_p6da_resource_event(root, {"phase": "p6da_ubm_alternative_fit", "job": f"p6da_ubm_fit_w{int(args.workers)}",
                                                    "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                                                    "allocated_cpu_core_hours": float(wall * int(args.workers) / 3600.0), "allocated_gpu_hours": 0.0,
                                                    "success": True, "error": None, "outer_models": 192})
        if not (ledger["within_cpu_cap"] and ledger["within_gpu_cap"] and ledger["within_storage_cap"]):
            raise P6DAError("P6-D-A cumulative cap exceeded after UBM fit")
        success = True
        print(json.dumps({"status": "PASS", "phase": "p6da_ubm_alternative_fit", "outer_models": 192,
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
                append_p6da_resource_event(root, {"phase": "p6da_ubm_alternative_fit_failed", "job": f"p6da_ubm_fit_w{int(args.workers)}",
                                                    "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                                                    "allocated_cpu_core_hours": float(wall * int(args.workers) / 3600.0), "allocated_gpu_hours": 0.0,
                                                    "success": False, "error": err_msg})
            except Exception: pass


if __name__ == "__main__":
    raise SystemExit(main())
