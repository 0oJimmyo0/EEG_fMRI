#!/usr/bin/env python3
"""ICME-R10 Task 4/5 production matrix-run driver (private prediction shards).

Executes one frozen (representation, universe) shard at a time for main or
predeclared temporal-shift conditions. Predictions are stored as immutable
private float32 arrays shaped (n_records, 13 eval participants, 120 frames, 64 ROIs)
with JSON metadata; no public artifact contains participant identities/hashes.
"""
from __future__ import annotations

import argparse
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

import r10_common as c
import r10_readout_lib as rl

HERE = c.HERE
P6A1_DIR = c.WT / "pilot/transfer/p6/p6a1"
P6B1_DIR = c.WT / "pilot/transfer/p6/p6b1"
for _d in (str(P6A1_DIR), str(P6B1_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)


def _write_shard(path: Path, arr: np.ndarray, meta: dict[str, Any]) -> dict[str, Any]:
    pred_path = path / "predictions.npy"
    meta_path = path / "records.json"
    if pred_path.exists() or meta_path.exists():
        raise RuntimeError(f"refusing to overwrite existing prediction shard {path.name}")
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path / "predictions.tmp.npy"
    np.save(tmp, np.asarray(arr, dtype=np.float32))
    os.chmod(tmp, 0o600)
    sha = c.sha256_file(tmp)
    size = int(tmp.stat().st_size)
    os.replace(tmp, pred_path)
    c.write_json(meta_path, meta, private=True)
    return {"prediction_sha256": sha, "prediction_bytes": size, "shape": list(arr.shape)}


def run_shard(task: dict[str, Any]) -> dict[str, Any]:
    t0 = time.monotonic()
    cpu0 = time.process_time()
    rep = str(task["rep"])
    u = int(task["universe"])
    mode = str(task["mode"])
    shift = int(task.get("shift_frames", 0))
    arms = tuple(task["arms"])
    features_root = Path(task["features_root"])
    out_root = Path(task["out_root"])
    # Sealed evaluation predictions require a valid pre-outcome freeze manifest.
    c.verify_freeze(require_manifest=True)
    meta = c.load_r9b_metadata()
    targets = rl.load_targets(meta)
    features = rl.load_features(features_root, meta, rep, shift_frames=shift if mode == "shift" else 0)
    ud = meta["b360"]["universes"][u]
    universe_pids = sorted(ud["point_to_participant"].values())
    omitted = ud["omitted_training_core"]
    if sorted(set(meta["train_pids"]) - {omitted}) != universe_pids:
        raise RuntimeError("universe membership differs from training-core leave-one-out")
    if set(universe_pids) & set(meta["eval_pids"]):
        raise RuntimeError("training/evaluation participant leakage")
    ref_var = rl.common_reference_variance(targets, universe_pids)
    plan = rl.build_allocation_plan(meta)
    allocs = plan["by_universe"][u]
    if len(allocs) != 36:
        raise RuntimeError("expected 36 allocations per universe")
    pred_blocks = []
    records = []
    closure_max = 0.0
    rel_closure_max = 0.0
    closure_n = 0
    for alloc in allocs:
        if set(alloc["pids"]) & set(meta["eval_pids"]):
            raise RuntimeError("allocation includes evaluation participant")
        res = rl.predict_allocation(alloc, features, targets, meta["eval_pids"], arms=arms)
        for arm in arms:
            pred = res["predictions"][arm]
            am = res["arm_meta"][arm]
            pred_blocks.append(pred)
            records.append({
                "condition": mode if mode == "main" else f"shift{shift}",
                "shift_frames": 0 if mode == "main" else shift,
                "representation": rep,
                "arm": arm,
                "universe": u,
                "draw": int(alloc["draw"]),
                "n_participants": int(alloc["n_participants"]),
                "frames_per_participant": int(alloc["frames_per_participant"]),
                "budget": 360, "allocation_id": alloc["allocation_id"],
                "selected_alpha_normalized": float(am["selected_alpha_normalized"]),
                "achieved_df": float(am["achieved_df"]),
                "alpha_actual": float(am["alpha_actual"]),
                "n_fit_rows": int(am["n_fit_rows"]),
                "rank": int(am["rank"]),
                "inner_fold_count": int(am.get("inner_fold_count", 0)),
                "inner_fold_best_agrees_fraction": am.get("inner_fold_best_agrees_fraction"),
                "alpha_curve_extended": am.get("alpha_curve_extended"),
                "reuses_arm_a_inner_curves_restricted_historical11": am.get("reuses_arm_a_inner_curves_restricted_historical11"),
                "no_inner_selection": am.get("no_inner_selection"),
            })
            # Production closure audit against targets and common-reference variance.
            for j in range(len(meta["eval_pids"])):
                _, mc, mr = rl.scan_metrics(pred[j], targets[meta["eval_pids"][j]], ref_var)
                closure_max = max(closure_max, mc)
                rel_closure_max = max(rel_closure_max, mr)
                closure_n += 64
    arr = np.stack(pred_blocks, axis=0)
    expected_n = 36 * len(arms)
    if arr.shape != (expected_n, len(meta["eval_pids"]), 120, 64) or not np.isfinite(arr).all():
        raise RuntimeError("prediction shard shape/finiteness invalid")
    out_dir = out_root / rep / f"u{u}"
    shard_meta = {
        "schema": "r10-prediction-shard-meta-v1",
        "condition": mode if mode == "main" else f"shift{shift}",
        "shift_frames": 0 if mode == "main" else shift,
        "representation": rep, "universe": u,
        "n_records": len(records), "arms": list(arms),
        "eval_order": list(meta["eval_pids"]),
        "records": records,
        "closure_scan_roi_max_abs": closure_max,
        "closure_scan_roi_max_rel": rel_closure_max,
        "closure_scan_roi_samples": closure_n,
        "common_reference_variance_summary": {
            "n_fit_participants": 9, "support_frames": 120,
            "min": float(ref_var.min()), "median": float(np.median(ref_var)),
            "max": float(ref_var.max()),
        },
        "created_utc": c.now_utc(),
    }
    info = _write_shard(out_dir, arr, shard_meta)
    return {
        "rep": rep, "universe": u, "mode": mode, "shift_frames": shift,
        "n_records": len(records), "arms": list(arms),
        "prediction_sha256": info["prediction_sha256"],
        "prediction_bytes": info["prediction_bytes"], "shape": info["shape"],
        "closure_scan_roi_max_abs": closure_max,
        "wall_seconds": time.monotonic() - t0,
        "cpu_seconds": time.process_time() - cpu0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True, choices=["main", "shift"])
    ap.add_argument("--shift-frames", type=int, default=0)
    ap.add_argument("--features-root", type=Path, default=None)
    ap.add_argument("--out-root", type=Path, default=None)
    ap.add_argument("--reps", default=",".join(c.ALL_REPS))
    ap.add_argument("--universes", default=",".join(str(i) for i in range(10)))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--arms", default=None)
    ap.add_argument("--tasks-file", type=Path, default=None)
    args = ap.parse_args()
    if args.workers < 1 or args.workers > 8:
        raise RuntimeError("workers must be in 1..8")
    if not c.verify_freeze(require_manifest=True):
        raise RuntimeError("freeze manifest verification failed")
    features_root = (args.features_root if args.features_root is not None else c.PRIV).resolve()
    if args.mode == "shift":
        if int(args.shift_frames) not in c.SHIFT_FRAMES:
            raise RuntimeError("shift frames must be one of predeclared 30 or 60")
        out_root = (args.out_root if args.out_root is not None else (c.PRIV / "shifts" / f"shift{args.shift_frames}")).resolve()
        arms = ("A",)
    else:
        if int(args.shift_frames) != 0:
            raise RuntimeError("main mode requires shift-frames 0")
        out_root = (args.out_root if args.out_root is not None else (c.PRIV / "predictions")).resolve()
        arms = ("A", "H", "C")
    if args.arms:
        arms = tuple(args.arms.split(","))
    reps = [r for r in args.reps.split(",") if r]
    if any(r not in c.ALL_REPS for r in reps):
        raise RuntimeError("unknown representation requested")
    univ = [int(x) for x in args.universes.split(",") if x]
    if any(u < 0 or u > 9 for u in univ):
        raise RuntimeError("universe must be 0..9")
    tasks = []
    if args.tasks_file:
        for line in args.tasks_file.read_text().splitlines():
            if line.strip():
                rep, u = line.strip().split(":")
                tasks.append({"rep": rep, "universe": int(u), "mode": args.mode,
                              "shift_frames": int(args.shift_frames), "arms": arms,
                              "features_root": str(features_root), "out_root": str(out_root)})
    else:
        for rep in reps:
            for u in univ:
                tasks.append({"rep": rep, "universe": u, "mode": args.mode,
                              "shift_frames": int(args.shift_frames), "arms": arms,
                              "features_root": str(features_root), "out_root": str(out_root)})
    # Fail-closed preflight: no output shard may already exist.
    for t in tasks:
        d = out_root / t["rep"] / f"u{t['universe']}"
        if (d / "predictions.npy").exists() or (d / "records.json").exists():
            raise RuntimeError(f"refusing to overwrite existing shard {t['rep']}/u{t['universe']}")
    out_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    started = time.monotonic()
    cpu_start = time.process_time()
    receipts = []
    if args.workers == 1:
        for t in tasks:
            receipts.append(run_shard(t))
    else:
        ctx = mp.get_context("fork")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            futs = {ex.submit(run_shard, t): (t["rep"], t["universe"]) for t in tasks}
            for fut in as_completed(futs):
                r = fut.result()
                receipts.append(r)
                print(f"shard complete rep={r['rep']} universe={r['universe']} records={r['n_records']}", flush=True)
    receipts.sort(key=lambda r: (r["rep"], r["universe"]))
    wall = time.monotonic() - started
    cpu = time.process_time() - cpu_start
    run = {
        "schema": "r10-matrix-run-receipt-private-v1",
        "created_utc": c.now_utc(), "mode": args.mode,
        "shift_frames": int(args.shift_frames), "arms": list(arms),
        "features_root_private": str(features_root), "out_root_private": str(out_root),
        "n_shards": len(receipts), "n_records_total": sum(r["n_records"] for r in receipts),
        "workers": int(args.workers), "wall_seconds": wall,
        "parent_cpu_seconds": cpu,
        "worker_cpu_seconds_measured_sum": sum(r["cpu_seconds"] for r in receipts),
        "shards": receipts,
        "max_closure_scan_roi_max_abs": max(r["closure_scan_roi_max_abs"] for r in receipts),
        "max_rss_kb_parent": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
    }
    tag = f"{args.mode}{'' if args.mode == 'main' else '_' + str(args.shift_frames)}"
    receipt_path = c.PRIV / "receipts" / f"matrix_run_{tag}_private.json"
    c.write_json(receipt_path, run, private=True)
    c.append_resource_event({
        "stage": f"R10-matrix-{tag}", "status": "PASS", "mode": args.mode,
        "shift_frames": int(args.shift_frames), "n_shards": len(receipts),
        "n_records_total": run["n_records_total"], "workers": int(args.workers),
        "wall_seconds": wall, "worker_cpu_seconds_sum": run["worker_cpu_seconds_measured_sum"],
    })
    print(json.dumps({
        "status": "PASS", "mode": args.mode, "shift_frames": int(args.shift_frames),
        "n_shards": len(receipts), "n_records_total": run["n_records_total"],
        "wall_seconds": wall, "workers": int(args.workers),
        "max_closure_scan_roi_max_abs": run["max_closure_scan_roi_max_abs"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
