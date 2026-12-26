#!/usr/bin/env python3
"""ICME-R11 Task 2 fixed effective-df readout sweep on frozen R10 B360 caches.

Runs rho in {0.005,0.01,0.02,0.05,0.10} for all 14 representations and 360
B360 allocations. rho=0.01 metrics are recomputed for cross-check against frozen
R10 Arm C predictions; stored new predictions cover the four non-0.01 values.
No targets are modified; no tuning/outcome-based selection occurs.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pathlib
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np

import r11_common as rc
import r11_engine as eng

_META = None
_TARGETS = None
_PLAN = None
_EVAL_PIDS = None
_FEAT_CACHE = {}
_R10_PRED_CHECK = {}


def _init_worker():
    global _META, _TARGETS, _PLAN, _EVAL_PIDS
    _META = eng.load_meta()
    _TARGETS = eng.load_targets(_META)
    _PLAN = eng.build_plan(_META)
    _EVAL_PIDS = list(_META["eval_pids"])


def _features(rep: str):
    if rep not in _FEAT_CACHE:
        _FEAT_CACHE[rep] = eng.load_features(_META, rep)
    return _FEAT_CACHE[rep]


def _rho_tag(rho: float) -> str:
    return f"{rho:g}"


def run_task(task: dict[str, Any]) -> dict[str, Any]:
    t0 = time.monotonic(); cpu0 = time.process_time()
    rep = task["rep"]; u = int(task["universe"])
    meta = _META; targets = _TARGETS; plan = _PLAN; eval_pids = _EVAL_PIDS
    feats = _features(rep)
    Yev = eng.eval_targets(targets, eval_pids)
    ud = meta["b360"]["universes"][u]
    up = sorted(ud["point_to_participant"].values())
    V = eng.common_ref(targets, up)
    zero_nmse = eng.zero_nmse_for_targets(Yev, V)
    allocs = plan["by_universe"][u]
    if len(allocs) != 36:
        raise RuntimeError("expected 36 allocations")
    scope = rc.PRIV / "sweep"
    out_metrics = scope / "metrics" / rep / f"u{u}.npz"
    out_meta = scope / "meta" / rep / f"u{u}.json"
    pred_dir = scope / "predictions" / rep / f"u{u}"
    if out_metrics.exists() or out_meta.exists() or pred_dir.exists():
        raise RuntimeError(f"refusing overwrite R11 sweep outputs {rep}/u{u}")
    pred_dir.mkdir(parents=True, exist_ok=True)
    rho_list = list(rc.RHO_GRID)
    nrho = len(rho_list)
    metrics = np.zeros((nrho, 36, 13, len(eng.METRIC_NAMES)), dtype=np.float64)
    diag_names = ["selected_alpha_normalized", "alpha_actual", "target_df", "achieved_df",
                  "achieved_df_fraction", "n_fit_rows", "design_rank", "n_features",
                  "min_singular_positive", "max_singular", "cond_ratio"]
    diag = np.zeros((nrho, 36, len(diag_names)), dtype=np.float64)
    pred_store = {rho: np.zeros((36, 13, 120, 64), dtype=np.float32) for rho in rho_list if rho != 0.01}
    records = []
    max_closure = 0.0
    rec_i = 0
    for alloc in allocs:
        records.append({"draw": int(alloc["draw"]), "n_participants": int(alloc["n_participants"]),
                        "budget": 360, "allocation_id": alloc["allocation_id"]})
        res = eng.fit_fixed_multi(alloc, feats, targets, rho_list)
        state = res["state"]; Xall = res["Xtrain"]; Yall = res["Ytrain"]
        for ri, rho in enumerate(rho_list):
            blk = res["by_rho"][float(rho)]
            params = blk["params"]; dd = blk["diag"]
            P = eng.predict_eval(state, params, feats, eval_pids)
            evm, closure = eng.eval_metrics(P, Yev, V, zero_nmse)
            max_closure = max(max_closure, closure)
            tr_nmse = eng.train_nmse(Xall, Yall, state, params, V)
            evm[:, eng.MI["train_common_reference_nmse"]] = tr_nmse
            evm[:, eng.MI["eval_minus_train_gap"]] = evm[:, eng.MI["common_reference_nmse"]] - tr_nmse
            metrics[ri, rec_i] = evm
            for k, name in enumerate(diag_names):
                diag[ri, rec_i, k] = float(dd[name]) if dd[name] is not None else np.nan
            if rho != 0.01:
                pred_store[rho][rec_i] = P
        rec_i += 1
    if rec_i != 36 or max_closure > 1e-10:
        raise RuntimeError(f"sweep shard closure/count failure {rep}/u{u} max_closure={max_closure}")
    out_metrics.parent.mkdir(parents=True, exist_ok=True)
    out_meta.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_metrics, metrics=metrics, diag=diag, rho=np.asarray(rho_list), diag_names=np.asarray(diag_names))
    # save non-0.01 predictions
    for rho, arr in pred_store.items():
        np.save(pred_dir / f"rho_{_rho_tag(rho)}.npy", arr)
    meta_out = {"schema": "r11-sweep-shard-v1", "representation": rep, "universe": u,
                "rho_grid": rho_list, "diag_names": diag_names, "records": records,
                "metric_names": list(eng.METRIC_NAMES), "max_closure_rel_abs_mixed": max_closure,
                "prediction_files_stored_for_rho": sorted(_rho_tag(x) for x in pred_store),
                "rho_0.01_recomputed_not_newly_stored": True,
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    rc.write_json(out_meta, meta_out)
    return {"rep": rep, "universe": u, "n_allocations": 36, "max_closure": max_closure,
            "wall_seconds": time.monotonic() - t0, "cpu_seconds": time.process_time() - cpu0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if not (1 <= args.workers <= 8):
        raise RuntimeError("workers must be 1..8")
    rc.verify_freeze(True)
    tasks = [{"rep": r, "universe": u} for r in rc.REPS for u in range(10)]
    t0 = time.monotonic()
    # refuse overwrite preflight
    for t in tasks:
        d = rc.PRIV / "sweep" / "metrics" / t["rep"] / f"u{t['universe']}.npz"
        if d.exists():
            raise RuntimeError(f"existing sweep shard {d}")
    if args.workers == 1:
        _init_worker()
        receipts = [run_task(t) for t in tasks]
    else:
        ctx = mp.get_context("fork")
        receipts = []
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx, initializer=_init_worker) as ex:
            futs = [ex.submit(run_task, t) for t in tasks]
            for fut in as_completed(futs):
                r = fut.result(); receipts.append(r)
                if len(receipts) % 10 == 0:
                    print(f"sweep shards complete {len(receipts)}/{len(tasks)}", flush=True)
    receipts.sort(key=lambda x: (x["rep"], x["universe"]))
    receipt = {
        "schema": "r11-sweep-run-receipt-v1", "stage": "ICME-R11",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "rho_grid": list(rc.RHO_GRID), "representations": rc.REPS,
        "n_shards": len(receipts), "n_allocations_total": len(receipts) * 36,
        "n_records_total_across_rho": len(receipts) * 36 * len(rc.RHO_GRID),
        "workers": args.workers, "wall_seconds": time.monotonic() - t0,
        "worker_cpu_seconds_sum": sum(x["cpu_seconds"] for x in receipts),
        "max_closure": max(x["max_closure"] for x in receipts),
        "max_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "shards": receipts,
    }
    rc.write_json(rc.PRIV / "receipts/r11_sweep_run_private.json", receipt)
    print(json.dumps({"status": "PASS", "n_shards": len(receipts),
                      "n_records_total_across_rho": receipt["n_records_total_across_rho"],
                      "wall_seconds": receipt["wall_seconds"], "cpu_seconds": receipt["worker_cpu_seconds_sum"],
                      "max_closure": receipt["max_closure"]}, indent=2))


if __name__ == "__main__":
    main()
