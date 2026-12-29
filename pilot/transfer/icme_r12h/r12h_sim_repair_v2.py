#!/usr/bin/env python3
"""ICME-R12H-R versioned repaired simulation execution v2 (fast algebraic metrics).

Repairs the confirmed correlated participant-varying indexing defect by explicit
source/destination row separation. Original frozen files, hashes and outputs are
left untouched. Existing C1 task files are logically quarantined: their verified
unaffected arrays are reused verbatim and only the affected sensitivity rows are
recomputed with identical frozen seeds/inputs. Missing tasks are executed with
the corrected full-task path. Outputs go to private repaired_v1/.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import gc
import multiprocessing as mp
import pathlib
import resource
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12h_common as rc  # noqa: E402
import r12h_engine as eng  # noqa: E402
import r12h_generator as gen  # noqa: E402
import r12h_engine_fast as fast  # noqa: E402

REPAIR_ROOT = rc.PRIV / "repaired_v2"
ORIG_TASK_DIR = rc.PRIV / "sim_tasks"
TASK_DIR = REPAIR_ROOT / "tasks"
AGG_DIR = REPAIR_ROOT / "aggregates"
PD_DIR = REPAIR_ROOT / "per_draw"

BUNDLE = None
SIGNALS = None
E_TEST_CORR = None
E_TEST_IID = None
E_REF_CORR = None

VAR_CORR_NAMES = [n for n in rc.SENSITIVITY_COND_NAMES if rc.COND_BY_NAME[n]["residual"] == "correlated"]
IID_NAMES = [n for n in rc.SENSITIVITY_COND_NAMES if rc.COND_BY_NAME[n]["residual"] == "iid"]
SENS_ROW = {n: i for i, n in enumerate(rc.SENSITIVITY_COND_NAMES)}
VAR_CORR_DEST_ROWS = [SENS_ROW[n] for n in VAR_CORR_NAMES]
VAR_CORR_SOURCE_ROWS = [len(rc.PRIMARY_COND_NAMES) + j for j in range(len(VAR_CORR_NAMES))]
if len(VAR_CORR_NAMES) != 9 or len(IID_NAMES) != 19:
    raise RuntimeError("unexpected sensitivity partition")
if VAR_CORR_DEST_ROWS != list(range(1, 10)) or VAR_CORR_SOURCE_ROWS != list(range(10, 19)):
    raise RuntimeError("unexpected explicit source/destination row mapping")


def _init_arrays(nC, D):
    return {
        "per_draw": np.zeros((nC, D, len(rc.ARMS), len(rc.METRICS)), dtype=np.float32),
        "alpha_norm": np.zeros((nC, D, len(rc.ARMS)), dtype=np.float32),
        "sums": np.zeros((nC, len(rc.ARMS), len(rc.METRICS)), dtype=np.float64),
        "sumsq": np.zeros((nC, len(rc.ARMS), len(rc.METRICS)), dtype=np.float64),
        "counts": np.zeros(nC, dtype=np.int64),
    }


def _store_eval(out, grid, active_names, E_tensor, draw_index, row_indices, precomp, pstats, signals):
    active = [rc.COND_BY_NAME[n] for n in active_names]
    folds = eng.compute_inner_curves(precomp, E_tensor, active)
    res = fast.evaluate_draw_metrics_fast(precomp, pstats, E_tensor, active, signals, fold_scores=folds)
    met = res["metrics"]
    alpha_norm = np.asarray([precomp["candidates"][int(x)] for x in res["alpha_idx"].ravel()],
                            dtype=np.float32).reshape(res["alpha_idx"].shape)
    rows = np.asarray(row_indices, dtype=np.int64)
    g = out[grid]
    g["per_draw"][rows, int(draw_index), :, :] = met.astype(np.float32)
    g["alpha_norm"][rows, int(draw_index), :] = alpha_norm
    g["sums"][rows] += met
    g["sumsq"][rows] += met * met
    g["counts"][rows] += 1
    return float(res["max_closure"])


def _run_existing_c1(ai: int):
    """Recompute only affected correlated-varying rows; reuse verified arrays."""
    src_path = ORIG_TASK_DIR / f"task_C1_{ai:03d}.npz"
    dst_path = TASK_DIR / f"task_C1_{ai:03d}.npz"
    if dst_path.is_file():
        return {"rep": "C1", "alloc": ai, "kind": "repair_existing", "skipped": True}
    t0 = time.process_time()
    try:
        with np.load(src_path, allow_pickle=True) as z:
            payload = {k: np.array(z[k]) for k in z.files}
        alloc = BUNDLE["allocations"][ai]
        sig_keys = sorted(SIGNALS.keys())
        pc = eng.precompute_allocation(
            alloc, BUNDLE["features"]["C1"], BUNDLE["eval_indices"],
            SIGNALS, sig_keys, BUNDLE["universe_core"],
        )
        pstats = fast.add_sufficient_stats(pc, SIGNALS)
        active = [rc.COND_BY_NAME[n] for n in VAR_CORR_NAMES]
        dest = np.asarray(VAR_CORR_DEST_ROWS, dtype=np.int64)
        g = {
            "per_draw": payload["sensitivity_mechanism__per_draw"],
            "alpha_norm": payload["sensitivity_mechanism__alpha_norm"],
            "sums": payload["sensitivity_mechanism__sums"],
            "sumsq": payload["sensitivity_mechanism__sumsq"],
            "counts": payload["sensitivity_mechanism__counts"],
        }
        # Reset affected destination row accumulators before exact recomputation.
        g["sums"][dest] = 0.0
        g["sumsq"][dest] = 0.0
        g["counts"][dest] = 0
        max_cl = float(payload["max_closure"])
        for d in range(rc.D_SENSITIVITY):
            folds = eng.compute_inner_curves(pc, E_TEST_CORR[d], active)
            res = fast.evaluate_draw_metrics_fast(pc, pstats, E_TEST_CORR[d], active, SIGNALS, fold_scores=folds)
            met = res["metrics"]
            alpha_norm = np.asarray([pc["candidates"][int(x)] for x in res["alpha_idx"].ravel()],
                                    dtype=np.float32).reshape(res["alpha_idx"].shape)
            g["per_draw"][dest, d, :, :] = met.astype(np.float32)
            g["alpha_norm"][dest, d, :] = alpha_norm
            g["sums"][dest] += met
            g["sumsq"][dest] += met * met
            g["counts"][dest] += 1
            max_cl = max(max_cl, float(res["max_closure"]))
        payload["sensitivity_mechanism__per_draw"] = g["per_draw"]
        payload["sensitivity_mechanism__alpha_norm"] = g["alpha_norm"]
        payload["sensitivity_mechanism__sums"] = g["sums"]
        payload["sensitivity_mechanism__sumsq"] = g["sumsq"]
        payload["sensitivity_mechanism__counts"] = g["counts"]
        payload["max_closure"] = np.float64(max_cl)
        tmp = dst_path.with_suffix(".tmp.npz")
        np.savez(tmp, **payload)
        os.replace(tmp, dst_path)
        cpu = float(time.process_time() - t0)
        del pc, pstats, payload
        gc.collect()
        return {"rep": "C1", "alloc": ai, "kind": "repair_existing", "skipped": False,
                "cpu_s": cpu, "max_closure": max_cl, "file_bytes": dst_path.stat().st_size}
    except Exception as exc:
        return {"rep": "C1", "alloc": ai, "kind": "repair_existing", "error": repr(exc),
                "cpu_s": float(time.process_time() - t0)}


def _run_full_task(args):
    rep, ai = args
    dst_path = TASK_DIR / f"task_{rep}_{ai:03d}.npz"
    if dst_path.is_file():
        return {"rep": rep, "alloc": ai, "kind": "full_repaired", "skipped": True}
    t0 = time.process_time()
    try:
        alloc = BUNDLE["allocations"][ai]
        is_primary_rep = rep in rc.PRIMARY_REPS
        if is_primary_rep:
            sig_keys = sorted(SIGNALS.keys())
            grids = ("primary", "sensitivity_mechanism", "reference")
        else:
            sig_keys = [k for k in sorted(SIGNALS.keys()) if k.endswith("|shared")]
            grids = ("sensitivity_rep",)
        pc = eng.precompute_allocation(
            alloc, BUNDLE["features"][rep], BUNDLE["eval_indices"],
            SIGNALS, sig_keys, BUNDLE["universe_core"],
        )
        pstats = fast.add_sufficient_stats(pc, SIGNALS)
        out = {g: _init_arrays(len(rc.GRIDS[g]["conditions"]), int(rc.GRIDS[g]["draws"])) for g in grids}
        max_cl = 0.0
        if is_primary_rep:
            for d in range(rc.D_PRIMARY):
                if d < rc.D_SENSITIVITY:
                    names = list(rc.PRIMARY_COND_NAMES) + list(VAR_CORR_NAMES)
                    active = [rc.COND_BY_NAME[n] for n in names]
                    folds = eng.compute_inner_curves(pc, E_TEST_CORR[d], active)
                    res = fast.evaluate_draw_metrics_fast(pc, pstats, E_TEST_CORR[d], active, SIGNALS, fold_scores=folds)
                    met = res["metrics"]
                    alpha_norm = np.asarray([pc["candidates"][int(x)] for x in res["alpha_idx"].ravel()],
                                            dtype=np.float32).reshape(res["alpha_idx"].shape)
                    nP = len(rc.PRIMARY_COND_NAMES)
                    primary_rows = list(range(nP))
                    primary_sub = met[primary_rows]
                    var_sub = met[VAR_CORR_SOURCE_ROWS]
                    var_alpha = alpha_norm[VAR_CORR_SOURCE_ROWS]
                    dest_rows = VAR_CORR_DEST_ROWS
                    # Primary grid slice
                    gp = out["primary"]
                    gp["per_draw"][primary_rows, d, :, :] = primary_sub.astype(np.float32)
                    gp["alpha_norm"][primary_rows, d, :] = alpha_norm[primary_rows]
                    gp["sums"][primary_rows] += primary_sub
                    gp["sumsq"][primary_rows] += primary_sub * primary_sub
                    gp["counts"][primary_rows] += 1
                    # Sensitivity mechanism affected rows: explicit source -> destination
                    gs = out["sensitivity_mechanism"]
                    gs["per_draw"][dest_rows, d, :, :] = var_sub.astype(np.float32)
                    gs["alpha_norm"][dest_rows, d, :] = var_alpha
                    gs["sums"][dest_rows] += var_sub
                    gs["sumsq"][dest_rows] += var_sub * var_sub
                    gs["counts"][dest_rows] += 1
                    max_cl = max(max_cl, float(res["max_closure"]))
                else:
                    max_cl = max(max_cl, _store_eval(
                        out, "primary", list(rc.PRIMARY_COND_NAMES), E_TEST_CORR[d], d,
                        list(range(len(rc.PRIMARY_COND_NAMES))), pc, pstats, SIGNALS))
            for d in range(rc.D_SENSITIVITY):
                rows = [SENS_ROW[n] for n in IID_NAMES]
                max_cl = max(max_cl, _store_eval(
                    out, "sensitivity_mechanism", list(IID_NAMES), E_TEST_IID[d], d,
                    rows, pc, pstats, SIGNALS))
            for d in range(rc.D_REFERENCE):
                max_cl = max(max_cl, _store_eval(
                    out, "reference", list(rc.PRIMARY_COND_NAMES), E_REF_CORR[d], d,
                    list(range(len(rc.PRIMARY_COND_NAMES))), pc, pstats, SIGNALS))
        else:
            for d in range(rc.D_SENSITIVITY):
                max_cl = max(max_cl, _store_eval(
                    out, "sensitivity_rep", list(rc.PRIMARY_COND_NAMES), E_TEST_CORR[d], d,
                    list(range(len(rc.PRIMARY_COND_NAMES))), pc, pstats, SIGNALS))
        payload = {"rep": np.asarray(rep), "alloc_index": np.int64(ai),
                   "label": np.asarray(alloc["label"]), "universe": np.int64(alloc["universe"]),
                   "max_closure": np.float64(max_cl)}
        for gname in grids:
            for key, arr in out[gname].items():
                payload[f"{gname}__{key}"] = arr
        tmp = dst_path.with_suffix(".tmp.npz")
        np.savez(tmp, **payload)
        os.replace(tmp, dst_path)
        cpu = float(time.process_time() - t0)
        del pc, pstats, out
        gc.collect()
        return {"rep": rep, "alloc": ai, "kind": "full_repaired", "skipped": False,
                "cpu_s": cpu, "max_closure": max_cl, "file_bytes": dst_path.stat().st_size}
    except Exception as exc:
        return {"rep": rep, "alloc": ai, "kind": "full_repaired", "error": repr(exc),
                "cpu_s": float(time.process_time() - t0)}


def _run_task_dispatch(args):
    kind, rep, ai = args
    if kind == "repair_existing":
        return _run_existing_c1(ai)
    return _run_full_task((rep, ai))


def _assemble(grid_name, rep, n_alloc=360):
    cfg = rc.GRIDS[grid_name]
    nC = len(cfg["conditions"]); D = int(cfg["draws"])
    sums = np.zeros((nC, len(rc.ARMS), len(rc.METRICS)), dtype=np.float64)
    sumsq = np.zeros_like(sums)
    counts = np.zeros(nC, dtype=np.int64)
    alpha_sum = np.zeros((nC, D, len(rc.ARMS)), dtype=np.float64)
    alpha_count = np.zeros((nC, D), dtype=np.int64)
    max_cl = 0.0
    for ai in range(n_alloc):
        p = TASK_DIR / f"task_{rep}_{ai:03d}.npz"
        if not p.is_file():
            raise RuntimeError(f"missing repaired task file {grid_name}/{rep}/{ai}")
        with np.load(p, allow_pickle=True) as z:
            max_cl = max(max_cl, float(z["max_closure"]))
            sums += np.asarray(z[f"{grid_name}__sums"], dtype=np.float64)
            sumsq += np.asarray(z[f"{grid_name}__sumsq"], dtype=np.float64)
            counts += np.asarray(z[f"{grid_name}__counts"], dtype=np.int64)
            alpha_sum += np.asarray(z[f"{grid_name}__alpha_norm"], dtype=np.float64)
            alpha_count += 1
    means = sums / counts[:, None, None]
    var = np.maximum(sumsq / counts[:, None, None] - means * means, 0.0)
    AGG_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(AGG_DIR / f"agg_{grid_name}_{rep}.npz",
             alloc_sums=sums, alloc_sumsq=sumsq, alloc_counts=counts,
             alloc_means=means, alloc_var=var, alpha_sum=alpha_sum,
             alpha_count=alpha_count, max_closure=np.float64(max_cl),
             conditions=np.asarray(cfg["conditions"]),
             arms=np.asarray(rc.ARMS), metrics=np.asarray(rc.METRICS))
    return {"grid": grid_name, "rep": rep, "n_alloc": n_alloc, "max_closure": max_cl}


def _aggregate_per_draw(grid_name, rep, n_alloc=360):
    cfg = rc.GRIDS[grid_name]
    nC = len(cfg["conditions"]); D = int(cfg["draws"])
    PD_DIR.mkdir(parents=True, exist_ok=True)
    by_label = {lab: np.zeros((nC, D, len(rc.ARMS), len(rc.METRICS)), dtype=np.float64)
                for lab in rc.ALLOC_LABELS}
    counts = {lab: 0 for lab in rc.ALLOC_LABELS}
    max_cl = 0.0
    for ai in range(n_alloc):
        p = TASK_DIR / f"task_{rep}_{ai:03d}.npz"
        with np.load(p, allow_pickle=True) as z:
            lab = str(z["label"])
            by_label[lab] += np.asarray(z[f"{grid_name}__per_draw"], dtype=np.float64)
            counts[lab] += 1
            max_cl = max(max_cl, float(z["max_closure"]))
    for lab in rc.ALLOC_LABELS:
        if counts[lab] <= 0:
            raise RuntimeError("empty label count")
        by_label[lab] /= float(counts[lab])
    payload = {f"label_{lab}": by_label[lab].astype(np.float32) for lab in rc.ALLOC_LABELS}
    payload.update({
        "conditions": np.asarray(cfg["conditions"]),
        "arms": np.asarray(rc.ARMS),
        "metrics": np.asarray(rc.METRICS),
        "counts": np.asarray([counts[l] for l in rc.ALLOC_LABELS], dtype=np.int64),
        "max_closure": np.float64(max_cl),
    })
    np.savez(PD_DIR / f"per_draw_{grid_name}_{rep}.npz", **payload)
    return {"grid": grid_name, "rep": rep, "counts": counts, "max_closure": max_cl}


def main() -> int:
    import argparse
    global BUNDLE, SIGNALS, E_TEST_CORR, E_TEST_IID, E_REF_CORR
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--mode", choices=("all", "repair-existing", "missing"), default="all")
    ap.add_argument("--skip-aggregate", action="store_true")
    args = ap.parse_args()
    if args.workers < 1 or args.workers > 8:
        raise SystemExit("workers must be 1..8")
    TASK_DIR.mkdir(parents=True, exist_ok=True)
    AGG_DIR.mkdir(parents=True, exist_ok=True)
    PD_DIR.mkdir(parents=True, exist_ok=True)
    # Reuse verified completed repaired_v1 task files (hardlink when possible)
    v1_tasks = rc.PRIV / "repaired_v1" / "tasks"
    reused_v1 = 0
    if v1_tasks.is_dir():
        for p in sorted(v1_tasks.glob("task_*.npz")):
            dst = TASK_DIR / p.name
            if not dst.exists():
                try:
                    os.link(p, dst)
                except OSError:
                    import shutil
                    shutil.copy2(p, dst)
                reused_v1 += 1
    print(f"[repair_v2] reused completed repaired_v1 tasks={reused_v1}", flush=True)
    t_load = time.time()
    print("[repair_v2] loading bundle/signals/residuals", flush=True)
    BUNDLE = gen.load_bundle()
    SIGNALS = gen.build_teacher_signals(BUNDLE["features"])
    E_TEST_CORR = gen.generate_residual_draws("correlated", rc.D_PRIMARY, "test")
    E_TEST_IID = gen.generate_residual_draws("iid", rc.D_SENSITIVITY, "test")
    E_REF_CORR = gen.generate_residual_draws("correlated", rc.D_REFERENCE, "reference")
    print(f"[repair_v2] preload done wall={time.time()-t_load:.1f}s", flush=True)
    existing_indices = sorted(int(p.stem.split("_")[-1]) for p in ORIG_TASK_DIR.glob("task_C1_*.npz"))
    existing_set = set(existing_indices)
    tasks = []
    if args.mode in ("all", "repair-existing"):
        for ai in existing_indices:
            tasks.append(("repair_existing", "C1", ai))
    if args.mode in ("all", "missing"):
        for rep in rc.REPS:
            for ai in range(360):
                if rep == "C1" and ai in existing_set:
                    continue
                tasks.append(("full_repaired", rep, ai))
    print(f"[repair_v2] tasks={len(tasks)} existing_c1={len(existing_indices)} workers={args.workers}", flush=True)
    t0 = time.time()
    ctx = mp.get_context("fork")
    total_cpu = 0.0; done = 0; errors = []; max_cl = 0.0; bytes_written = 0
    with ctx.Pool(processes=int(args.workers)) as pool:
        for r in pool.imap_unordered(_run_task_dispatch, tasks, chunksize=1):
            done += 1
            total_cpu += float(r.get("cpu_s", 0.0))
            max_cl = max(max_cl, float(r.get("max_closure", 0.0)))
            bytes_written += int(r.get("file_bytes", 0))
            if "error" in r:
                errors.append(r)
                print(f"[repair_v2] ERROR {r}", flush=True)
            if done % 10 == 0 or done == len(tasks):
                print(f"[repair_v2] done {done}/{len(tasks)} elapsed={time.time()-t0:.1f}s "
                      f"task_cpu={total_cpu:.1f}s errors={len(errors)} closure={max_cl:.1e}", flush=True)
    ru_self = resource.getrusage(resource.RUSAGE_SELF)
    ru_child = resource.getrusage(resource.RUSAGE_CHILDREN)
    rec = {
        "schema": "icme-r12h-r-repair-run-receipt-v2", "stage": "ICME-R12H-R",
        "created_utc": rc.now_utc(), "mode": args.mode,
        "n_tasks": len(tasks), "n_existing_c1_repaired": len(existing_indices) if args.mode in ("all", "repair-existing") else 0,
        "workers": int(args.workers), "n_errors": len(errors), "errors": errors[:10],
        "wall_s": float(time.time() - t0), "worker_cpu_s": float(total_cpu),
        "max_closure": float(max_cl), "bytes_written": int(bytes_written),
        "parent_max_rss_kb": int(ru_self.ru_maxrss), "child_max_rss_kb": int(ru_child.ru_maxrss),
        "completed_tasks": int(done),
    }
    rc.write_json(REPAIR_ROOT / "receipts" / "repair_run_receipt.json", rec, private=True)
    rc.append_resource_event("repair_run", {k: rec[k] for k in
                            ("n_tasks", "workers", "n_errors", "wall_s", "worker_cpu_s",
                             "parent_max_rss_kb", "child_max_rss_kb", "bytes_written")})
    print(f"[repair_v2] finished tasks={done}/{len(tasks)} wall={rec['wall_s']:.1f}s "
          f"cpu={rec['worker_cpu_s']:.1f}s errors={len(errors)}", flush=True)
    if errors:
        raise SystemExit(2)
    if not args.skip_aggregate:
        recs = []
        for gname, cfg in rc.GRIDS.items():
            for rep in cfg["reps"]:
                r1 = _assemble(gname, rep)
                r2 = _aggregate_per_draw(gname, rep)
                recs.append({"assemble": r1, "per_draw": r2})
                print(f"[repair_v2 agg] {gname}/{rep} closure={max(r1['max_closure'], r2['max_closure']):.1e}", flush=True)
        rc.write_json(REPAIR_ROOT / "receipts" / "aggregate_receipt.json",
                      {"schema": "icme-r12h-r-aggregate-receipt-v2", "stage": "ICME-R12H-R",
                       "created_utc": rc.now_utc(), "grids": recs}, private=True)
        rc.append_resource_event("repair_aggregate", {"n_grid_reps": len(recs)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
