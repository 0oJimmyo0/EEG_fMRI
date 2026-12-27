#!/usr/bin/env python3
"""PB-P1B implementation audit: full-grid zero-norm/retrieval-tie diagnostics.

Read-only on frozen system outputs: regenerates deterministic systems and
recomputes frozen method W predictions to measure zero norm, NaNs, rank ties
and top-margin diagnostics without modifying private scoring files.
"""
from __future__ import annotations

import argparse
import json
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbp1b_core as C


def diag_tie_stats(S, dg, tol_list=(0.0, 1e-12, 1e-8)):
    n = len(dg)
    out = {}
    eq = (S == dg[:, None])
    np.fill_diagonal(eq, False)
    out["exact_diag_tie_rows"] = int(np.count_nonzero(np.any(eq, axis=1)))
    out["exact_diag_tie_pairs"] = int(np.count_nonzero(eq))
    for tol in tol_list:
        if tol == 0.0:
            continue
        close = (np.abs(S - dg[:, None]) <= tol)
        np.fill_diagonal(close, False)
        out[f"diag_tie_rows_tol_{tol:g}"] = int(np.count_nonzero(np.any(close, axis=1)))
        out[f"diag_tie_pairs_tol_{tol:g}"] = int(np.count_nonzero(close))
    Sadd = S.copy()
    np.fill_diagonal(Sadd, -np.inf)
    best_other = np.max(Sadd, axis=1)
    margin = dg - best_other
    out["min_top_margin"] = float(np.min(margin))
    out["max_top_margin"] = float(np.max(margin))
    out["n_negative_margin"] = int(np.count_nonzero(margin < 0))
    out["n_zero_margin"] = int(np.count_nonzero(margin == 0))
    return out


def run_system(cond, seed, draw, out_dir):
    C.verify_protocol()
    cs = C.CONDITIONS[cond]
    path = os.path.join(out_dir, f"{cond}_seed{seed}_draw{draw}.json")
    if os.path.isfile(path):
        return {"skipped": True, "path": path}
    t0 = time.perf_counter()
    base = C.make_base_system(cond, int(seed), int(draw))
    S = C.preprocess_system(base)
    torch.set_num_threads(1)
    saved_path = os.path.join(C.PRIVATE_ROOT, "systems", f"{cond}_seed{seed}_draw{draw}.json")
    saved = json.load(open(saved_path, encoding="utf-8"))
    L = S["L"]
    rec = {
        "schema": "cmj-pbp1b-tie-zero-audit-v1",
        "protocol_sha256": C.PROTOCOL_SHA256,
        "condition": cond, "seed": int(seed), "draw": int(draw), "L": int(L),
        "results": {},
        "max_recall_recompute_diff": 0.0,
        "frozen_outputs_modified": False,
    }
    for m in [int(x) for x in cs["m_values"]]:
        arms = C.fit_all_methods_for_m(S, m)
        Xa, Ya = S["anchors_std"][m]
        Yn = S["eval_y_std"]
        Ynorm = Yn / np.maximum(np.linalg.norm(Yn, axis=1, keepdims=True), 1e-12)
        mrec = {}
        for arm in C.METHODS:
            W = arms[arm]["W"]; b = arms[arm]["b"]
            if b is None:
                b = np.zeros(L)
            M = S["eval_x_std"] @ W.T + b[None, :]
            norms = np.linalg.norm(M, axis=1)
            n_nan = int(np.count_nonzero(~np.isfinite(M)))
            Mn = M / np.maximum(norms[:, None], 1e-12)
            Sim = Mn @ Ynorm.T
            n_bad_sim = int(np.count_nonzero(~np.isfinite(Sim)))
            dg = np.diag(Sim)
            ranks = 1 + np.count_nonzero(Sim > dg[:, None], axis=1)
            r1 = float(np.mean(ranks == 1)); r5 = float(np.mean(ranks <= 5)); mrr = float(np.mean(1.0 / ranks))
            saved_md = saved["results"][str(m)][arm]
            d1 = abs(r1 - float(saved_md["recall_at_1"]))
            d5 = abs(r5 - float(saved_md["recall_at_5"]))
            dm = abs(mrr - float(saved_md["mrr"]))
            rec["max_recall_recompute_diff"] = max(rec["max_recall_recompute_diff"], d1, d5, dm)
            tstats = diag_tie_stats(Sim, dg)
            mrec[arm] = {
                "min_prediction_norm": float(np.min(norms)),
                "max_prediction_norm": float(np.max(norms)),
                "zero_norm_rows_le_1e-12": int(np.count_nonzero(norms <= 1e-12)),
                "near_zero_rows_le_1e-8": int(np.count_nonzero(norms <= 1e-8)),
                "near_zero_rows_le_1e-6": int(np.count_nonzero(norms <= 1e-6)),
                "nan_or_inf_prediction_entries": n_nan,
                "nan_or_inf_similarity_entries": n_bad_sim,
                "recall_recompute_abs_diff_vs_frozen": float(max(d1, d5, dm)),
                **tstats,
            }
        rec["results"][str(m)] = mrec
    rec["elapsed_seconds"] = float(time.perf_counter() - t0)
    C.save_json_atomic(path, rec)
    return {"skipped": False, "path": path, "elapsed_seconds": rec["elapsed_seconds"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--draw-start", type=int, default=0)
    ap.add_argument("--draw-end", type=int, default=C.DRAWS_PER_SEED)
    ap.add_argument("--out-dir", default=os.path.join(C.PRIVATE_ROOT, "audit", "tiezero"))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    C.verify_protocol()
    if args.condition not in C.CONDITIONS:
        raise SystemExit("unknown condition")
    if args.seed not in C.SEEDS:
        raise SystemExit("non-frozen seed")
    if args.overwrite:
        for d in range(args.draw_start, args.draw_end):
            p = os.path.join(args.out_dir, f"{args.condition}_seed{args.seed}_draw{d}.json")
            if os.path.exists(p):
                os.remove(p)
    t0 = time.perf_counter()
    for d in range(args.draw_start, args.draw_end):
        r = run_system(args.condition, args.seed, d, args.out_dir)
    print(f"PBP1B_TIEZERO_DONE condition={args.condition} seed={args.seed} "
          f"draws={args.draw_end-args.draw_start} elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
