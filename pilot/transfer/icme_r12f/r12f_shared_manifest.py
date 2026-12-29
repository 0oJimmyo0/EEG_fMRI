#!/usr/bin/env python3
"""R12F-A additive shared-manifest synthetic sensitivity (checkpointed chunks)."""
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
import r12f_common as rc  # noqa: E402
import r12f_analytical as an  # noqa: E402
import r12_common as r12c  # noqa: E402
import r12_synthetic as syn  # noqa: E402

CHUNK = 10
N_REPS = rc.SHARED_MANIFEST_REPS
CHUNK_DIR = rc.PRIV / "shared" / "chunks"


def _chunk_path(cid: int) -> pathlib.Path:
    return CHUNK_DIR / f"chunk_{cid:03d}.npz"


def _run_chunk(args):
    cid, start, end = args
    path = _chunk_path(cid)
    if path.exists():
        return {"chunk": cid, "skipped": True, "start": start, "end": end}
    nrep = end - start
    scen_names = [s["name"] for s in rc.R12_SCENARIOS]
    n_sc = len(scen_names); n_arms = len(rc.SHARED_MANIFEST_ARMS)
    metrics = np.zeros((nrep, n_sc, 2, n_arms, rc.EVAL_PARTICIPANTS, 6), dtype=np.float64)
    max_closure = 0.0
    t0 = time.process_time()
    for k, rep in enumerate(range(start, end)):
        # targets per group (identical to frozen R12 seeds)
        targets_by_group = {}
        V_by_group = {}
        for group, phi_y in (("iid", 0.0), ("ar", 0.7)):
            Ytr, Yev = syn.generate_null_targets(group, rep, phi_y)
            targets_by_group[group] = (Ytr, Yev)
            V_by_group[group] = Ytr.reshape(-1, rc.Q_ROIS).var(axis=0, ddof=0)
        manifest = an.make_manifest_from_seed(r12c.hash_u64(f"r12f-shared-alloc|{rep}"))
        for si, spec in enumerate(rc.R12_SCENARIOS):
            X = syn.generate_features(spec, r12c.hash_u64(f"r12-synth-feat|{spec['name']}|{rep}"))
            X_pool = X[:rc.TRAIN_POOL]
            X_eval_flat = X[rc.TRAIN_POOL:].reshape(-1, X.shape[2])
            Ytr, Yev = targets_by_group[spec["group"]]
            V = V_by_group[spec["group"]]
            Yev_flat = Yev.reshape(-1, rc.Q_ROIS)
            for ai_alloc, alloc in enumerate(("N3", "N9")):
                Xseg, Yseg, folds = an.segments_from_manifest(X_pool, Ytr, manifest, alloc)
                cache = syn.build_feature_cache(Xseg, folds, X_eval_flat)
                m_arr, d_arr, cl = syn.evaluate_target(cache, Yseg, Yev_flat, V)
                max_closure = max(max_closure, cl)
                metrics[k, si, ai_alloc] = m_arr
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    tmp = CHUNK_DIR / f"chunk_{cid:03d}.tmp.npz"
    np.savez_compressed(tmp, metrics=metrics, start=start, end=end, chunk=cid,
                        scenarios=np.asarray(scen_names),
                        arms=np.asarray(rc.SHARED_MANIFEST_ARMS),
                        metric_keys=np.asarray(syn.METRIC_KEYS),
                        max_closure=max_closure)
    os.replace(tmp, path)
    return {"chunk": cid, "skipped": False, "start": start, "end": end,
            "cpu_s": float(time.process_time() - t0), "max_closure": float(max_closure)}


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=CHUNK)
    args = ap.parse_args()
    if args.workers > 8:
        raise SystemExit("workers cap is 8")
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    tasks = []
    cid = 0
    for st in range(0, N_REPS, args.chunk):
        en = min(N_REPS, st + args.chunk)
        tasks.append((cid, st, en)); cid += 1
    t0 = time.time()
    ctx = mp.get_context("fork")
    res_all = []
    with ctx.Pool(processes=int(args.workers)) as pool:
        for res in pool.imap_unordered(_run_chunk, tasks):
            res_all.append(res)
            if not res.get("skipped"):
                print(f"[chunk {res['chunk']:03d}] reps {res['start']}-{res['end']-1} "
                      f"cpu={res.get('cpu_s', 0):.1f}s closure={res.get('max_closure', 0):.1e}", flush=True)
    # assemble if all chunks exist
    paths = [_chunk_path(i) for i in range(cid)]
    if all(p.is_file() for p in paths):
        # collect in chunk order
        arrs = []
        for p in paths:
            with np.load(p, allow_pickle=True) as z:
                arrs.append(np.asarray(z["metrics"], dtype=np.float64))
        metrics = np.concatenate(arrs, axis=0)
        if metrics.shape[0] != N_REPS:
            raise RuntimeError("assembled shared metrics row count mismatch")
        out = rc.PRIV / "shared" / "shared_null_private.npz"
        np.savez_compressed(out, metrics=metrics,
                            scenarios=np.asarray([s["name"] for s in rc.R12_SCENARIOS]),
                            arms=np.asarray(rc.SHARED_MANIFEST_ARMS),
                            metric_keys=np.asarray(syn.METRIC_KEYS),
                            allocs=np.asarray(["N3", "N9"]),
                            n_reps=N_REPS, max_closure=float(max(r.get("max_closure", 0.0) for r in res_all)))
        receipt = {
            "schema": "icme-r12f-shared-manifest-receipt-v1", "stage": "ICME-R12F-A",
            "created_utc": rc.now_utc(), "n_reps": N_REPS,
            "scenarios": [s["name"] for s in rc.R12_SCENARIOS],
            "arms": list(rc.SHARED_MANIFEST_ARMS),
            "chunks": cid, "workers": int(args.workers),
            "n_chunks_skipped": int(sum(1 for r in res_all if r.get("skipped"))),
            "cpu_worker_s_this_invocation": float(sum(r.get("cpu_s", 0.0) for r in res_all)),
            "wall_s_this_invocation": float(time.time() - t0),
            "max_closure": float(max(r.get("max_closure", 0.0) for r in res_all)),
            "allocation_seed_scheme": "manifest = make_manifest_from_seed(hash_u64('r12f-shared-alloc|rep')) shared by all scenarios/allocations for each rep; feature seeds identical to R12 r12-synth-feat|scenario|rep; target seeds identical to R12 r12-synth-target|group|rep",
        }
        rc.write_json(out.parent / "shared_manifest_receipt.json", receipt, private=True)
        rc.append_resource_event("shared_manifest", receipt)
        print(json.dumps({k: receipt[k] for k in ("n_reps", "chunks", "n_chunks_skipped",
                                                  "cpu_worker_s_this_invocation", "max_closure")}, indent=2))
    else:
        missing = [p.name for p in paths if not p.is_file()]
        print(f"Incomplete chunks ({len(missing)} missing); rerun with resume.", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
