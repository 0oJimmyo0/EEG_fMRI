#!/usr/bin/env python3
"""ICME-R12E retrospective diagnostic application to frozen ds007216 caches.

Read-only inputs: frozen R10 ds007216 feature/target caches and allocation
plan; frozen R11 synthetic-null control metrics/diagnostics for validation.
No third-dataset worktree/outcomes are accessed. Outputs are private arrays;
public aggregates are emitted by the analysis/report scripts.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("ICME_R10_PRIVATE_ROOT", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/runs/icme-r10-internal")
os.environ.setdefault("ICME_R11_PRIVATE_ROOT", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/runs/icme-r11-internal")
os.environ.setdefault("ICME_R9B_PRIVATE_ROOT", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/runs/icme-r9b-internal")

import json
import math
import multiprocessing as mp
import pathlib
import resource
import sys
import time
from typing import Any

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "icme_r10"))
sys.path.insert(0, str(HERE.parent / "p6/p6b1"))
sys.path.insert(0, str(HERE.parent / "p6/p6a1"))
import r12_common as rc  # noqa: E402
import r12_engine as eng  # noqa: E402
import r12_synthetic as syn  # noqa: E402
import r10_common as c10  # noqa: E402
import r10_readout_lib as rl  # noqa: E402

_META = None
_TARGETS = None
_PLAN = None


def _init_globals():
    global _META, _TARGETS, _PLAN
    if _META is None:
        _META = c10.load_r9b_metadata()
        _TARGETS = rl.load_targets(_META)
        _PLAN = rl.build_allocation_plan(_META)
    return _META


def _load_synth_null_shard(rep: str, u: int):
    base = rc.R11_PRIV / "controls/synth_null"
    meta = json.loads((base / "meta" / rep / f"u{u}.json").read_text())
    npz = np.load(base / "metrics" / rep / f"u{u}.npz")
    m = npz["metrics"]
    d = npz["diag"]
    if meta["metric_names"][9] != "energy_nmse" or meta["metric_names"][10] != "alignment_nmse":
        raise RuntimeError("unexpected R11 metric ordering")
    records = meta["records"]
    if len(records) != 36:
        raise RuntimeError("expected 36 allocations in R11 synth-null shard")
    idmap = {str(r["allocation_id"]): i for i, r in enumerate(records)}
    return meta, m, d, idmap


def _k_exact(cache: dict[str, Any], alpha_norm: float) -> float:
    n = int(cache["outer_state"]["n_train"])
    alpha_actual = float(alpha_norm) * float(n)
    s2 = cache["s2_outer"]
    pos = cache["pos_outer"]
    term = np.zeros_like(s2)
    term[pos] = s2[pos] / (s2[pos] + alpha_actual) ** 2
    return float(1.0 / n + np.sum(cache["q2_eval"] * term) / cache["n_eval_rows"])


def _k_train(cache: dict[str, Any], alpha_norm: float) -> float:
    n = int(cache["outer_state"]["n_train"])
    return float(1.0 / n + eng.fold_geometry_energy(cache["fold_cache"], alpha_norm))


def _retro_task(args):
    rep, universes = args
    meta = _init_globals()
    targets = _TARGETS
    plan = _PLAN
    feats = rl.load_features(rc.R10_PRIV, meta, rep)
    eval_pids = list(meta["eval_pids"])
    X_eval_flat = np.concatenate([np.asarray(feats[p], dtype=np.float64) for p in eval_pids], axis=0)
    Y_eval = np.stack([np.asarray(targets[p], dtype=np.float64) for p in eval_pids], axis=0)
    Y_eval_flat = Y_eval.reshape(-1, 64)
    n_alloc = 36
    n_arms = len(syn.ARMS)
    n_part = len(eval_pids)
    nM = len(syn.METRIC_KEYS)
    nD = len(syn.DIAG_KEYS)
    real_metrics = np.zeros((len(universes), n_alloc, n_arms, n_part, nM), dtype=np.float64)
    real_diag = np.zeros((len(universes), n_alloc, n_arms, nD), dtype=np.float64)
    null_obs_energy = np.zeros((len(universes), n_alloc, 2, 10), dtype=np.float64)
    null_obs_align = np.zeros((len(universes), n_alloc, 2, 10), dtype=np.float64)
    null_k_exact = np.zeros((len(universes), n_alloc, 2, 10), dtype=np.float64)
    null_k_train = np.zeros((len(universes), n_alloc, 2, 10), dtype=np.float64)
    null_alpha_norm = np.zeros((len(universes), n_alloc, 2, 10), dtype=np.float64)
    alloc_N = np.zeros((len(universes), n_alloc), dtype=np.int16)
    alloc_draw = np.zeros((len(universes), n_alloc), dtype=np.int16)
    alloc_ids = np.empty((len(universes), n_alloc), dtype=object)
    max_closure = 0.0
    t0 = time.process_time()
    for ui, u in enumerate(universes):
        ud = meta["b360"]["universes"][u]
        up = sorted(ud["point_to_participant"].values())
        V = rl.common_reference_variance(targets, up)
        _, r11_m, r11_d, idmap = _load_synth_null_shard(rep, int(u))
        allocs = plan["by_universe"][int(u)]
        if len(allocs) != 36:
            raise RuntimeError("expected 36 allocations per universe")
        for ai, alloc in enumerate(allocs):
            pids = sorted(alloc["pids"])
            Xseg = {}
            Yseg = {}
            for slot, pid in enumerate(pids):
                seg = alloc["segments"][pid]
                off = int(seg["offset_in_support"]); L = int(seg["length"])
                Xseg[slot] = np.asarray(feats[pid][off:off + L], dtype=np.float64)
                Yseg[slot] = np.asarray(targets[pid][off:off + L], dtype=np.float64)
            folds = rl.inner_folds_for_universe(int(u), pids)
            cache = syn.build_feature_cache(Xseg, folds, X_eval_flat)
            m_arr, d_arr, cl = syn.evaluate_target(cache, Yseg, Y_eval_flat, V)
            max_closure = max(max_closure, cl)
            real_metrics[ui, ai] = m_arr
            real_diag[ui, ai] = d_arr
            alloc_N[ui, ai] = int(alloc["n_participants"])
            alloc_draw[ui, ai] = int(alloc["draw"])
            alloc_ids[ui, ai] = str(alloc["allocation_id"])
            ridx = idmap[str(alloc["allocation_id"])]
            for arm_i in range(2):
                obs_e = r11_m[:, arm_i, ridx, :, 9].mean(axis=1)
                obs_a = r11_m[:, arm_i, ridx, :, 10].mean(axis=1)
                alpha_norms = r11_d[:, arm_i, ridx, 0]
                kex = np.array([_k_exact(cache, float(a)) for a in alpha_norms], dtype=np.float64)
                ktr = np.array([_k_train(cache, float(a)) for a in alpha_norms], dtype=np.float64)
                null_obs_energy[ui, ai, arm_i] = obs_e
                null_obs_align[ui, ai, arm_i] = obs_a
                null_k_exact[ui, ai, arm_i] = kex
                null_k_train[ui, ai, arm_i] = ktr
                null_alpha_norm[ui, ai, arm_i] = alpha_norms
        if max_closure > 1e-8:
            raise RuntimeError(f"real metric closure failure {max_closure}")
    cpu = time.process_time() - t0
    return {
        "rep": rep, "universes": list(universes),
        "real_metrics": real_metrics, "real_diag": real_diag,
        "null_obs_energy": null_obs_energy, "null_obs_align": null_obs_align,
        "null_k_exact": null_k_exact, "null_k_train": null_k_train,
        "null_alpha_norm": null_alpha_norm,
        "alloc_N": alloc_N, "alloc_draw": alloc_draw, "alloc_ids": alloc_ids,
        "max_closure": max_closure, "cpu_s": cpu,
    }


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.workers > 8:
        raise SystemExit("workers cap is 8")
    _init_globals()
    out_path = rc.PRIV / "retrospective" / "retro_private.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path = rc.PRIV / "receipts" / "R12_RETROSPECTIVE_RUN_RECEIPT.json"
    if out_path.exists() and not args.resume:
        raise RuntimeError(f"refusing overwrite existing {out_path}; use --resume only for verified shard reuse")
    # Split by rep and half-universe sets for load balance (28 tasks).
    tasks = [(rep, list(range(0, 5))) for rep in rc.REPS] + [(rep, list(range(5, 10))) for rep in rc.REPS]
    t0 = time.time()
    c0 = time.process_time()
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=int(args.workers)) as pool:
        results = list(pool.imap_unordered(_retro_task, tasks))
    # Assemble arrays.
    nU, nA = 10, 36
    n_arms = len(syn.ARMS)
    n_part = 13
    nM, nD = len(syn.METRIC_KEYS), len(syn.DIAG_KEYS)
    real_metrics = np.zeros((len(rc.REPS), nU, nA, n_arms, n_part, nM), dtype=np.float64)
    real_diag = np.zeros((len(rc.REPS), nU, nA, n_arms, nD), dtype=np.float64)
    null_obs_energy = np.zeros((len(rc.REPS), nU, nA, 2, 10), dtype=np.float64)
    null_obs_align = np.zeros((len(rc.REPS), nU, nA, 2, 10), dtype=np.float64)
    null_k_exact = np.zeros((len(rc.REPS), nU, nA, 2, 10), dtype=np.float64)
    null_k_train = np.zeros((len(rc.REPS), nU, nA, 2, 10), dtype=np.float64)
    null_alpha_norm = np.zeros((len(rc.REPS), nU, nA, 2, 10), dtype=np.float64)
    alloc_N = np.zeros((nU, nA), dtype=np.int16)
    alloc_draw = np.zeros((nU, nA), dtype=np.int16)
    alloc_ids = np.empty((nU, nA), dtype=object)
    max_closure = 0.0
    cpu_workers = 0.0
    rep_idx = {r: i for i, r in enumerate(rc.REPS)}
    for res in results:
        ri = rep_idx[res["rep"]]
        us = res["universes"]
        for k, u in enumerate(us):
            real_metrics[ri, u] = res["real_metrics"][k]
            real_diag[ri, u] = res["real_diag"][k]
            null_obs_energy[ri, u] = res["null_obs_energy"][k]
            null_obs_align[ri, u] = res["null_obs_align"][k]
            null_k_exact[ri, u] = res["null_k_exact"][k]
            null_k_train[ri, u] = res["null_k_train"][k]
            null_alpha_norm[ri, u] = res["null_alpha_norm"][k]
            alloc_N[u] = res["alloc_N"][k]
            alloc_draw[u] = res["alloc_draw"][k]
            alloc_ids[u] = res["alloc_ids"][k]
        max_closure = max(max_closure, float(res["max_closure"]))
        cpu_workers += float(res["cpu_s"])
    np.savez_compressed(
        out_path,
        real_metrics=real_metrics, real_diag=real_diag,
        null_obs_energy=null_obs_energy, null_obs_align=null_obs_align,
        null_k_exact=null_k_exact, null_k_train=null_k_train,
        null_alpha_norm=null_alpha_norm,
        alloc_N=alloc_N, alloc_draw=alloc_draw, alloc_ids=alloc_ids.astype(str),
        reps=np.asarray(rc.REPS), arms=np.asarray(syn.ARMS),
        metric_keys=np.asarray(syn.METRIC_KEYS), diag_keys=np.asarray(syn.DIAG_KEYS),
        max_closure=max_closure,
    )
    wall = time.time() - t0
    receipt = {
        "schema": "icme-r12-retrospective-run-receipt-v1",
        "stage": "ICME-R12E",
        "created_utc": rc.now_utc(),
        "workers": int(args.workers),
        "n_reps": len(rc.REPS), "n_universes": nU, "n_allocations": nA,
        "shape_real_metrics": list(real_metrics.shape),
        "shape_real_diag": list(real_diag.shape),
        "shape_null_validation": list(null_k_exact.shape),
        "max_closure": float(max_closure),
        "wall_s": float(wall),
        "cpu_worker_s": float(cpu_workers),
        "cpu_parent_s": float(time.process_time() - c0),
        "wall_x_workers_upper_s": float(wall * args.workers),
        "max_rss_children_gb": float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / (1024.0 * 1024.0)),
        "private_output": str(out_path.relative_to(rc.WT.parent)),
    }
    rc.write_json(receipt_path, receipt, private=True)
    rc.append_resource_event("retrospective_run", receipt)
    print(json.dumps({k: v for k, v in receipt.items() if k != "private_output"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
