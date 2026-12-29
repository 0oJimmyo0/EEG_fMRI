#!/usr/bin/env python3
"""ICME-R12H full simulation runner (Task 2/3 execution on synthetic targets).

Read-only feature geometry: frozen R10 ds007216 B360 feature caches/manifests.
Target draws are synthetic and frozen by SHA-256 seed labels. Outputs are
private full-precision per-draw arrays and per-allocation sums; public
aggregates are produced separately from these private arrays.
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
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import r12h_common as rc  # noqa: E402
import r12h_engine as eng  # noqa: E402
import r12h_generator as gen  # noqa: E402

OUT_DIR = rc.PRIV / "sim_tasks"
BUNDLE = None
SIGNALS = None
E_TEST_CORR = None
E_TEST_IID = None
E_REF_CORR = None

VAR_CORR_NAMES = [n for n in rc.SENSITIVITY_COND_NAMES
                  if rc.COND_BY_NAME[n]["residual"] == "correlated"]
IID_NAMES = [n for n in rc.SENSITIVITY_COND_NAMES
             if rc.COND_BY_NAME[n]["residual"] == "iid"]
if len(VAR_CORR_NAMES) != 9 or len(IID_NAMES) != 19:
    raise RuntimeError("unexpected sensitivity condition partition")
SENS_ROW = {n: i for i, n in enumerate(rc.SENSITIVITY_COND_NAMES)}
PRIM_ROW = {n: i for i, n in enumerate(rc.PRIMARY_COND_NAMES)}


def _init_arrays(nC, D):
    return {
        "per_draw": np.zeros((nC, D, len(rc.ARMS), len(rc.METRICS)), dtype=np.float32),
        "alpha_norm": np.zeros((nC, D, len(rc.ARMS)), dtype=np.float32),
        "sums": np.zeros((nC, len(rc.ARMS), len(rc.METRICS)), dtype=np.float64),
        "sumsq": np.zeros((nC, len(rc.ARMS), len(rc.METRICS)), dtype=np.float64),
        "counts": np.zeros(nC, dtype=np.int64),
    }


def _store_eval(out, grid, active_names, E_tensor, draw_index, row_indices, precomp, signals):
    active = [rc.COND_BY_NAME[n] for n in active_names]
    folds = eng.compute_inner_curves(precomp, E_tensor, active)
    res = eng.evaluate_draw_metrics(precomp, E_tensor, active, signals, fold_scores=folds)
    met = res["metrics"]                        # (C,5,11) float64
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


def _run_task(args):
    rep, ai = args
    path = OUT_DIR / f"task_{rep}_{ai:03d}.npz"
    if path.is_file():
        return {"rep": rep, "alloc": ai, "skipped": True}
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
        out = {}
        for gname in grids:
            cfg = rc.GRIDS[gname]
            out[gname] = _init_arrays(len(cfg["conditions"]), int(cfg["draws"]))
        max_cl = 0.0
        if is_primary_rep:
            # Correlated test draws: primary 500; sensitivity correlated-varying for d<100
            for d in range(rc.D_PRIMARY):
                if d < rc.D_SENSITIVITY:
                    names = list(rc.PRIMARY_COND_NAMES) + list(VAR_CORR_NAMES)
                    rows = list(range(len(rc.PRIMARY_COND_NAMES))) + [SENS_ROW[n] for n in VAR_CORR_NAMES]
                    # primary rows need separate grid store; evaluate once then split
                    active = [rc.COND_BY_NAME[n] for n in names]
                    folds = eng.compute_inner_curves(pc, E_TEST_CORR[d], active)
                    res = eng.evaluate_draw_metrics(pc, E_TEST_CORR[d], active, SIGNALS, fold_scores=folds)
                    met = res["metrics"]
                    alpha_norm = np.asarray([pc["candidates"][int(x)] for x in res["alpha_idx"].ravel()],
                                            dtype=np.float32).reshape(res["alpha_idx"].shape)
                    npC = len(rc.PRIMARY_COND_NAMES)
                    for gname, sl_rows in (
                        ("primary", list(range(npC))),
                        ("sensitivity_mechanism", [SENS_ROW[n] for n in VAR_CORR_NAMES]),
                    ):
                        sub = met[sl_rows]
                        g = out[gname]
                        g["per_draw"][sl_rows, d, :, :] = sub.astype(np.float32)
                        g["alpha_norm"][sl_rows, d, :] = alpha_norm[sl_rows]
                        g["sums"][sl_rows] += sub
                        g["sumsq"][sl_rows] += sub * sub
                        g["counts"][sl_rows] += 1
                    max_cl = max(max_cl, float(res["max_closure"]))
                else:
                    max_cl = max(max_cl, _store_eval(
                        out, "primary", list(rc.PRIMARY_COND_NAMES), E_TEST_CORR[d], d,
                        list(range(len(rc.PRIMARY_COND_NAMES))), pc, SIGNALS))
            # IID sensitivity draws d<100, 19 conditions (null_iid + shared/varying teachers)
            for d in range(rc.D_SENSITIVITY):
                rows = [SENS_ROW[n] for n in IID_NAMES]
                max_cl = max(max_cl, _store_eval(
                    out, "sensitivity_mechanism", list(IID_NAMES), E_TEST_IID[d], d,
                    rows, pc, SIGNALS))
            # Independent reference draws for expected-risk allocation preference
            for d in range(rc.D_REFERENCE):
                max_cl = max(max_cl, _store_eval(
                    out, "reference", list(rc.PRIMARY_COND_NAMES), E_REF_CORR[d], d,
                    list(range(len(rc.PRIMARY_COND_NAMES))), pc, SIGNALS))
        else:
            for d in range(rc.D_SENSITIVITY):
                max_cl = max(max_cl, _store_eval(
                    out, "sensitivity_rep", list(rc.PRIMARY_COND_NAMES), E_TEST_CORR[d], d,
                    list(range(len(rc.PRIMARY_COND_NAMES))), pc, SIGNALS))
        payload = {"rep": np.asarray(rep), "alloc_index": np.int64(ai),
                   "label": np.asarray(alloc["label"]), "universe": np.int64(alloc["universe"]),
                   "max_closure": np.float64(max_cl)}
        for gname in grids:
            for key, arr in out[gname].items():
                payload[f"{gname}__{key}"] = arr
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **payload)
        os.replace(tmp, path)
        cpu = float(time.process_time() - t0)
        del pc, out
        gc.collect()
        return {"rep": rep, "alloc": ai, "skipped": False, "cpu_s": cpu,
                "max_closure": max_cl, "file_bytes": path.stat().st_size}
    except Exception as exc:  # preserve failure in return; parent records
        return {"rep": rep, "alloc": ai, "skipped": False, "error": repr(exc),
                "cpu_s": float(time.process_time() - t0)}


def _assemble(grid_name, rep, n_alloc=360):
    """Sum task arrays across all allocations for one grid/rep; write aggregate."""
    cfg = rc.GRIDS[grid_name]
    nC = len(cfg["conditions"]); D = int(cfg["draws"])
    sums = np.zeros((nC, len(rc.ARMS), len(rc.METRICS)), dtype=np.float64)
    sumsq = np.zeros_like(sums)
    counts = np.zeros(nC, dtype=np.int64)
    alpha_sum = np.zeros((nC, D, len(rc.ARMS)), dtype=np.float64)
    alpha_count = np.zeros((nC, D), dtype=np.int64)
    max_cl = 0.0
    files = [OUT_DIR / f"task_{rep}_{ai:03d}.npz" for ai in range(n_alloc)]
    for p in files:
        if not p.is_file():
            raise RuntimeError(f"missing task file for {grid_name}/{rep}")
        with np.load(p, allow_pickle=True) as z:
            max_cl = max(max_cl, float(z["max_closure"]))
            if f"{grid_name}__sums" not in z:
                continue
            sums += np.asarray(z[f"{grid_name}__sums"], dtype=np.float64)
            sumsq += np.asarray(z[f"{grid_name}__sumsq"], dtype=np.float64)
            counts += np.asarray(z[f"{grid_name}__counts"], dtype=np.int64)
            alpha_sum += np.asarray(z[f"{grid_name}__alpha_norm"], dtype=np.float64)
            alpha_count += 1
    means = sums / counts[:, None, None]
    var = np.maximum(sumsq / counts[:, None, None] - means * means, 0.0)
    out = rc.PRIV / "aggregates"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"agg_{grid_name}_{rep}.npz",
             alloc_sums=sums, alloc_sumsq=sumsq, alloc_counts=counts,
             alloc_means=means, alloc_var=var, alpha_sum=alpha_sum,
             alpha_count=alpha_count, max_closure=np.float64(max_cl),
             conditions=np.asarray(cfg["conditions"]),
             arms=np.asarray(rc.ARMS), metrics=np.asarray(rc.METRICS))
    return {"grid": grid_name, "rep": rep, "n_alloc": n_alloc,
            "max_closure": max_cl, "alloc_sum_abs_mean": float(np.mean(np.abs(means))),
            "files": len(files)}


def _aggregate_per_draw(grid_name, rep, n_alloc=360):
    """Stream task per-draw arrays into label-level per-draw means (360 allocs)."""
    cfg = rc.GRIDS[grid_name]
    nC = len(cfg["conditions"]); D = int(cfg["draws"])
    # per-label sum then divide by 120 allocations per label
    out_dir = rc.PRIV / "per_draw"
    out_dir.mkdir(parents=True, exist_ok=True)
    by_label = {lab: np.zeros((nC, D, len(rc.ARMS), len(rc.METRICS)), dtype=np.float64)
                for lab in rc.ALLOC_LABELS}
    counts = {lab: 0 for lab in rc.ALLOC_LABELS}
    max_cl = 0.0
    for ai in range(n_alloc):
        p = OUT_DIR / f"task_{rep}_{ai:03d}.npz"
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
    np.savez(out_dir / f"per_draw_{grid_name}_{rep}.npz", **payload)
    return {"grid": grid_name, "rep": rep, "counts": counts, "max_closure": max_cl}


def main():
    import argparse
    global BUNDLE, SIGNALS, E_TEST_CORR, E_TEST_IID, E_REF_CORR
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only-reps", type=str, default="all")
    ap.add_argument("--skip-sim", action="store_true")
    ap.add_argument("--skip-aggregate", action="store_true")
    args = ap.parse_args()
    if args.workers > 8 or args.workers < 1:
        raise SystemExit("workers must be 1..8")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (rc.PRIV / "aggregates").mkdir(parents=True, exist_ok=True)
    t_wall0 = time.time()
    if not args.skip_sim:
        print("[sim] loading bundle/signals/residuals", flush=True)
        BUNDLE = gen.load_bundle()
        SIGNALS = gen.build_teacher_signals(BUNDLE["features"])
        E_TEST_CORR = gen.generate_residual_draws("correlated", rc.D_PRIMARY, "test")
        E_TEST_IID = gen.generate_residual_draws("iid", rc.D_SENSITIVITY, "test")
        E_REF_CORR = gen.generate_residual_draws("correlated", rc.D_REFERENCE, "reference")
        print(f"[sim] loaded preload cpu={time.process_time():.1f}s wall={time.time()-t_wall0:.1f}s", flush=True)
        reps = list(rc.REPS) if args.only_reps == "all" else args.only_reps.split(",")
        tasks = [(rep, ai) for rep in reps for ai in range(360)]
        t0 = time.time()
        ctx = mp.get_context("fork")
        done = 0
        total_cpu = 0.0
        errors = []
        max_task_cl = 0.0
        with ctx.Pool(processes=int(args.workers)) as pool:
            for r in pool.imap_unordered(_run_task, tasks, chunksize=1):
                done += 1
                total_cpu += float(r.get("cpu_s", 0.0))
                max_task_cl = max(max_task_cl, float(r.get("max_closure", 0.0)))
                if "error" in r:
                    errors.append(r)
                    print(f"[sim] ERROR {r}", flush=True)
                if done % 10 == 0 or done == len(tasks):
                    print(f"[sim] done {done}/{len(tasks)} elapsed={time.time()-t0:.1f}s "
                          f"task_cpu={total_cpu:.1f}s errors={len(errors)} closure={max_task_cl:.1e}",
                          flush=True)
        ru_self = resource.getrusage(resource.RUSAGE_SELF)
        ru_child = resource.getrusage(resource.RUSAGE_CHILDREN)
        rec = {
            "schema": "icme-r12h-sim-receipt-v1", "stage": rc.STAGE,
            "created_utc": rc.now_utc(), "n_tasks": len(tasks), "n_errors": len(errors),
            "errors": errors[:10], "workers": int(args.workers),
            "wall_s": float(time.time() - t0), "worker_cpu_s": float(total_cpu),
            "max_closure": float(max_task_cl),
            "parent_max_rss_kb": int(ru_self.ru_maxrss),
            "child_max_rss_kb": int(ru_child.ru_maxrss),
            "completed_tasks": int(done),
        }
        rc.write_json(rc.PRIV / "receipts" / "sim_run_receipt.json", rec, private=True)
        rc.append_resource_event("sim_run", {k: rec[k] for k in
                                ("n_tasks", "n_errors", "workers", "wall_s", "worker_cpu_s",
                                 "parent_max_rss_kb", "child_max_rss_kb")})
        print(f"[sim] finished wall={rec['wall_s']:.1f}s worker_cpu={total_cpu:.1f}s errors={len(errors)}", flush=True)
        if errors:
            raise SystemExit(2)
    if not args.skip_aggregate:
        # Verify all task files exist before aggregation
        for rep in rc.REPS:
            missing = [ai for ai in range(360) if not (OUT_DIR / f"task_{rep}_{ai:03d}.npz").is_file()]
            if missing:
                raise SystemExit(f"missing tasks for {rep}: {len(missing)}")
        recs = []
        for gname, cfg in rc.GRIDS.items():
            for rep in cfg["reps"]:
                r1 = _assemble(gname, rep)
                r2 = _aggregate_per_draw(gname, rep)
                recs.append({"assemble": r1, "per_draw": r2})
                print(f"[agg] {gname}/{rep} closure={max(r1['max_closure'], r2['max_closure']):.1e}", flush=True)
        rc.write_json(rc.PRIV / "receipts" / "aggregate_receipt.json",
                      {"schema": "icme-r12h-aggregate-receipt-v1", "stage": rc.STAGE,
                       "created_utc": rc.now_utc(), "grids": recs}, private=True)
        rc.append_resource_event("aggregate", {"n_grid_reps": len(recs),
                                               "wall_s_self": float(time.time() - t_wall0)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
