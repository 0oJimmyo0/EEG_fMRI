#!/usr/bin/env python3
"""R12F-D retrospective ds007216 full-pipeline phase-randomized surrogate null refits."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import json
import math
import multiprocessing as mp
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "icme_r12"))
sys.path.insert(0, str(HERE.parent / "icme_r10"))
sys.path.insert(0, str(HERE.parent / "p6/p6b1"))
sys.path.insert(0, str(HERE.parent / "p6/p6a1"))
import r12f_common as rc  # noqa: E402
import r12f_diag_engine as de  # noqa: E402
import r12_synthetic as syn  # noqa: E402
import r10_common as c10  # noqa: E402
import r10_readout_lib as rl  # noqa: E402

S_DRAWS = 199
PRIMARY_REPS = ("F1", "C1")
SENS_REPS = ("C2", "F2")
VARIANTS = ("mean_preserved", "centered")
OUT_DIR = rc.PRIV / "retro_phase" / "tasks"
DIAG_ARMS = ("A_tuned_ridge", "fixed_df_0.01", "fixed_norm_100")
DIAG_IDX = {a: i for i, a in enumerate(DIAG_ARMS)}
METRIC_KEYS = tuple(syn.METRIC_KEYS)
MI = {k: i for i, k in enumerate(METRIC_KEYS)}

_META = None
_TARGETS = None
_PLAN = None


def _init():
    global _META, _TARGETS, _PLAN
    if _META is None:
        _META = c10.load_r9b_metadata()
        _TARGETS = rl.load_targets(_META)
        _PLAN = rl.build_allocation_plan(_META)
    return _META, _TARGETS, _PLAN


def _phase_target(Ypool: np.ndarray, s: int, variant: str) -> np.ndarray:
    rng = np.random.default_rng(rc.hash_u64(f"r12f-retro-phase|{variant}|{s}") & ((1 << 63) - 1))
    return de.phase_surrogate_multivariate(Ypool, rng, center=(variant == "centered"))


def _run_task(args):
    rep, u, variant = args
    path = OUT_DIR / f"{variant}_{rep}_u{u:02d}.npz"
    if path.exists():
        return {"skip": True, "path": str(path)}
    meta, targets, plan = _init()
    pids_all = sorted(meta["alias_by_pid"])
    Ypool = np.stack([np.asarray(targets[p], dtype=np.float64) for p in pids_all], axis=0)
    pid_to_idx = {p: i for i, p in enumerate(pids_all)}
    feats = rl.load_features(rc.R10_PRIV, meta, rep)
    eval_pids = list(meta["eval_pids"])
    Xe_flat = np.concatenate([np.asarray(feats[p], dtype=np.float64) for p in eval_pids], axis=0)
    ud = meta["b360"]["universes"][int(u)]
    up = sorted(ud["point_to_participant"].values())
    V = rl.common_reference_variance(targets, up)
    allocs = [a for a in plan["by_universe"][int(u)] if int(a["n_participants"]) in (3, 9)]
    if len(allocs) != 24:
        raise RuntimeError("expected 24 N3/N9 allocations per universe")
    # build feature caches once
    caches = []
    for alloc in allocs:
        pids = sorted(alloc["pids"])
        Xseg = {}
        for slot, pid in enumerate(pids):
            seg = alloc["segments"][pid]
            off = int(seg["offset_in_support"]); L = int(seg["length"])
            Xseg[slot] = np.asarray(feats[pid][off:off + L], dtype=np.float64)
        folds = rl.inner_folds_for_universe(int(u), pids)
        cache = syn.build_feature_cache(Xseg, folds, Xe_flat)
        caches.append({"alloc": alloc, "pids": pids, "cache": cache})
    # indices by N label
    idx_N3 = [i for i, c in enumerate(caches) if int(c["alloc"]["n_participants"]) == 3]
    idx_N9 = [i for i, c in enumerate(caches) if int(c["alloc"]["n_participants"]) == 9]
    # observed G on real targets using same caches for parity
    Yev_real = np.stack([np.asarray(targets[p], dtype=np.float64) for p in eval_pids], axis=0)
    Yev_real_flat = Yev_real.reshape(-1, rc.Q_ROIS)
    met_N3 = np.zeros((len(DIAG_ARMS), rc.EVAL_PARTICIPANTS, len(METRIC_KEYS)), dtype=np.float64)
    met_N9 = np.zeros_like(met_N3)
    for i, c in enumerate(caches):
        pids = c["pids"]
        Yseg = {}
        for slot, pid in enumerate(pids):
            seg = c["alloc"]["segments"][pid]
            off = int(seg["offset_in_support"]); L = int(seg["length"])
            Yseg[slot] = np.asarray(targets[pid][off:off + L], dtype=np.float64)
        m_arr, _, _, _ = de.fast_eval_target(c["cache"], Yseg, Yev_real_flat, V, arms=DIAG_ARMS)
        if int(c["alloc"]["n_participants"]) == 3:
            met_N3 += m_arr
        else:
            met_N9 += m_arr
    met_N3 /= 12.0; met_N9 /= 12.0
    G_obs = met_N3 - met_N9  # arms,13,6
    G_surr = np.zeros((S_DRAWS, len(DIAG_ARMS), rc.EVAL_PARTICIPANTS, len(METRIC_KEYS)), dtype=np.float64)
    t0 = time.process_time()
    for s in range(S_DRAWS):
        Ys = _phase_target(Ypool, s, variant)
        Ymap = {p: Ys[pid_to_idx[p]] for p in pids_all}
        Yev = np.stack([Ymap[p] for p in eval_pids], axis=0)
        Yev_flat = Yev.reshape(-1, rc.Q_ROIS)
        mean_N3 = np.zeros((len(DIAG_ARMS), rc.EVAL_PARTICIPANTS, len(METRIC_KEYS)), dtype=np.float64)
        mean_N9 = np.zeros_like(mean_N3)
        for i, c in enumerate(caches):
            pids = c["pids"]
            Yseg = {}
            for slot, pid in enumerate(pids):
                seg = c["alloc"]["segments"][pid]
                off = int(seg["offset_in_support"]); L = int(seg["length"])
                Yseg[slot] = Ymap[pid][off:off + L, :]
            m_arr, _, _, _ = de.fast_eval_target(c["cache"], Yseg, Yev_flat, V, arms=DIAG_ARMS)
            if int(c["alloc"]["n_participants"]) == 3:
                mean_N3 += m_arr
            else:
                mean_N9 += m_arr
        mean_N3 /= 12.0; mean_N9 /= 12.0
        G_surr[s] = mean_N3 - mean_N9
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUT_DIR / f"{variant}_{rep}_u{u:02d}.tmp.npz"
    np.savez_compressed(tmp, G_surr=G_surr, G_obs=G_obs, rep=rep, universe=u, variant=variant,
                        arms=np.asarray(DIAG_ARMS), metric_keys=np.asarray(METRIC_KEYS))
    os.replace(tmp, path)
    return {"skip": False, "path": str(path), "cpu_s": float(time.process_time() - t0),
            "rep": rep, "universe": u, "variant": variant}


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--reps", type=str, default="all")
    ap.add_argument("--variants", type=str, default="all")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=10000)
    args = ap.parse_args()
    if args.workers > 8:
        raise SystemExit("workers cap is 8")
    reps = list(PRIMARY_REPS + SENS_REPS) if args.reps == "all" else args.reps.split(",")
    variants = list(VARIANTS) if args.variants == "all" else args.variants.split(",")
    tasks = []
    for v in variants:
        for rep in reps:
            for u in range(10):
                tasks.append((rep, u, v))
    tasks = tasks[args.start:args.end]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _init()
    t0 = time.time()
    ctx = mp.get_context("fork")
    res = []
    with ctx.Pool(processes=int(args.workers)) as pool:
        for r in pool.imap_unordered(_run_task, tasks):
            res.append(r)
            if not r.get("skip"):
                print(f"[retro {r['variant']} {r['rep']} u{r['universe']:02d}] cpu={r['cpu_s']:.1f}s", flush=True)
    rec = {"schema": "icme-r12f-retro-phase-partial-receipt-v1",
           "created_utc": rc.now_utc(), "n_tasks": len(tasks),
           "n_skipped": int(sum(1 for r in res if r.get("skip"))),
           "cpu_worker_s_this_invocation": float(sum(r.get("cpu_s", 0.0) for r in res)),
           "wall_s_this_invocation": float(time.time() - t0),
           "reps": reps, "variants": variants, "range": [args.start, args.end]}
    rc.write_json(rc.PRIV / "retro_phase" / "last_invocation_receipt.json", rec, private=True)
    rc.append_resource_event("retro_phase_invocation", rec)
    print(f"retro phase invoked {len(tasks)} tasks; skipped {rec['n_skipped']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
