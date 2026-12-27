#!/usr/bin/env python3
"""PB-P1 controlled synthetic feasibility runner.

Persists atomic per-(condition,seed,draw) private metric files with resume-skip.
"""
from __future__ import annotations

import argparse
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbp_core as C

PROTO = json.load(open(C.PROTOCOL_PATH, encoding="utf-8"))
CONDITIONS = PROTO["PB_P1_controlled_synthetic_feasibility"]["conditions"]


def result_path(out_dir: str, condition: str, seed: int, draw: int) -> str:
    return os.path.join(out_dir, f"{condition}_seed{seed}_draw{draw}.json")


def run_one(condition: str, seed: int, draw: int, out_dir: str, overwrite: bool = False) -> dict:
    path = result_path(out_dir, condition, seed, draw)
    if os.path.isfile(path) and not overwrite:
        return {"skipped": True, "path": path}
    cfg = CONDITIONS[condition]
    t0 = time.perf_counter()
    base = C.make_base_system(condition, cfg, int(seed), int(draw))
    sys = C.preprocess_system(base)
    t_prep = time.perf_counter() - t0
    t1 = time.perf_counter()
    torch.set_num_threads(1)
    results, conv = C.evaluate_system_condition(sys)
    t_eval = time.perf_counter() - t1
    doc = {
        "schema": "cmj-pbp1-system-metrics-v1",
        "protocol_sha256": C.PROTOCOL_SHA256,
        "condition": condition,
        "condition_cfg": cfg,
        "seed": int(seed), "draw": int(draw),
        "train_stats": {"mu_x": float(sys["mu_x"]), "std_x": float(sys["std_x"]),
                        "mu_y": float(sys["mu_y"]), "std_y": float(sys["std_y"]),
                        "feature_mean_x": sys["train_feature_mean_x"].tolist(),
                        "feature_mean_y": sys["train_feature_mean_y"].tolist()},
        "results": {str(m): {arm: {k: (None if v is None else float(v)) for k, v in md.items()}
                              for arm, md in arms.items()}
                    for m, arms in results.items()},
        "convergence_H": {str(m): {k: float(v) for k, v in cv.items()} for m, cv in conv.items()},
        "elapsed_seconds": {"preprocess": float(t_prep), "evaluate": float(t_eval),
                            "total": float(time.perf_counter() - t0)},
    }
    C.save_json_atomic(path, doc)
    return {"skipped": False, "path": path, "elapsed_seconds": doc["elapsed_seconds"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--draw-start", type=int, default=0)
    ap.add_argument("--draw-end", type=int, default=C.DRAWS_PER_SEED)
    ap.add_argument("--out-dir", default=os.path.join(C.PRIVATE_ROOT, "pbp1", "systems"))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    C.verify_protocol()
    if args.condition not in CONDITIONS:
        raise SystemExit(f"unknown condition {args.condition}")
    if args.seed not in C.SEEDS:
        raise SystemExit(f"seed {args.seed} not in frozen seeds {C.SEEDS}")
    t0 = time.perf_counter()
    n = 0
    for draw in range(int(args.draw_start), int(args.draw_end)):
        r = run_one(args.condition, args.seed, draw, args.out_dir, overwrite=args.overwrite)
        n += 1
        if not r.get("skipped"):
            print(f"PBP1_DONE condition={args.condition} seed={args.seed} draw={draw} "
                  f"eval={r['elapsed_seconds']['evaluate']:.2f}s", flush=True)
    print(f"PBP1_TASK_DONE condition={args.condition} seed={args.seed} draws={n} "
          f"elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
