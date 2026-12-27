#!/usr/bin/env python3
"""PB-P1B production runner: per-system atomic metrics with resume-skip.

Covers conditions 1-10, methods A-L at every condition/m, anchor-constrained
DSA-style controls (powered/direct/lag-2 delay block) and lambda grid.
"""
from __future__ import annotations

import argparse
import hashlib
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import resource
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbp1b_core as C


def array_sha256(a: np.ndarray) -> str:
    arr = np.ascontiguousarray(np.asarray(a, dtype=np.float64))
    return hashlib.sha256(arr.tobytes()).hexdigest()


def rss_bytes() -> dict:
    cur = None
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    cur = int(line.split()[1]) * 1024
                elif line.startswith("VmHWM:"):
                    hwm = int(line.split()[1]) * 1024
        if cur is None:
            cur = hwm
    except Exception:
        hwm = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
        cur = hwm
    return {"ru_maxrss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
            "vm_rss_bytes": int(cur), "vm_hwm_bytes": int(hwm)}


def system_path(out_dir: str, condition: str, seed: int, draw: int) -> str:
    return os.path.join(out_dir, f"{condition}_seed{int(seed)}_draw{int(draw)}.json")


def run_system(condition: str, seed: int, draw: int, out_dir: str,
               overwrite: bool = False, verbose: bool = True) -> dict:
    C.verify_protocol()
    if condition not in C.CONDITIONS:
        raise ValueError(f"unknown condition {condition}")
    path = system_path(out_dir, condition, seed, draw)
    if os.path.isfile(path) and not overwrite:
        return {"skipped": True, "path": path}
    cs = C.CONDITIONS[condition]
    t_start = time.perf_counter()

    t0 = time.perf_counter()
    base = C.make_base_system(condition, int(seed), int(draw))
    t_gen = time.perf_counter() - t0
    t0 = time.perf_counter()
    S = C.preprocess_system(base)
    t_prep = time.perf_counter() - t0
    torch.set_num_threads(1)

    results = {}
    dsa_controls = {}
    lambda_grid = {}
    timing = {"generate": float(t_gen), "preprocess": float(t_prep), "methods": {}, "dsa_controls": {}, "lambda_grid": {}}

    for m in [int(x) for x in cs["m_values"]]:
        t0 = time.perf_counter()
        arms = C.fit_all_methods_for_m(S, m)
        timing["methods"][f"m{m}"] = float(time.perf_counter() - t0)
        results[str(m)] = {arm: arms[arm]["metrics"] for arm in C.METHODS}
        # free raw W arrays for this m (metrics retained)
        del arms
        if condition in C.DSA_CONDITIONS and m in C.DSA_M:
            t0 = time.perf_counter()
            dsa_controls[str(m)] = C.run_dsa_controls(S, m)
            timing["dsa_controls"][f"m{m}"] = float(time.perf_counter() - t0)
        if condition in C.LAMBDA_GRID_CONDITIONS and m in C.DSA_M:
            t0 = time.perf_counter()
            lambda_grid[str(m)] = C.run_lambda_grid(S, m)
            timing["lambda_grid"][f"m{m}"] = float(time.perf_counter() - t0)

    data_hashes = {
        "raw_x": array_sha256(S["raw_x"]), "raw_y": array_sha256(S["raw_y"]),
        "anchors_raw_x_max32": array_sha256(S["anchors_raw32"][0]),
        "anchors_raw_y_max32": array_sha256(S["anchors_raw32"][1]),
        "eval_x_raw": array_sha256(S["x_eval_raw"]), "eval_y_raw": array_sha256(S["y_eval_raw"]),
        "eval_z": array_sha256(S["z_eval"]),
        "unpaired_std_x": array_sha256(S["unpaired_std_x"]),
        "unpaired_std_y": array_sha256(S["unpaired_std_y"]),
        "O_x": array_sha256(S["O_x"]), "O_y": array_sha256(S["O_y"]),
    }
    total = time.perf_counter() - t_start
    doc = {
        "schema": "cmj-pbp1b-system-metrics-v1",
        "protocol_sha256": C.PROTOCOL_SHA256,
        "condition": condition,
        "condition_cfg": cs,
        "seed": int(seed), "draw": int(draw),
        "dimensions": {"L": int(S["L"]), "shared_dim": int(S["shared_dim"]),
                       "private_dim": int(S["private_dim"]), "noise_sd": float(S["noise_sd"])},
        "train_stats": {
            "mu_x_per_feature": S["mu_x"].tolist(), "scale_x_per_feature": S["sx"].tolist(),
            "mu_y_per_feature": S["mu_y"].tolist(), "scale_y_per_feature": S["sy"].tolist(),
            "feature_mean_x_std": S["feature_mean_x_std"].tolist(),
            "feature_mean_y_std": S["feature_mean_y_std"].tolist(),
            "standardization_rows_source": "unpaired_only_per_feature_ddof0_clip1e-12",
        },
        "data_hashes_sha256": data_hashes,
        "operator_estimation_errors": S["operator_estimation_errors"],
        "results": results,
        "dsa_controls": dsa_controls,
        "lambda_grid": lambda_grid,
        "elapsed_seconds": {"generate": float(t_gen), "preprocess": float(t_prep),
                            **{"methods_" + k: v for k, v in timing["methods"].items()},
                            **{"dsa_" + k: v for k, v in timing["dsa_controls"].items()},
                            **{"lambda_" + k: v for k, v in timing["lambda_grid"].items()},
                            "total": float(total)},
        "memory": rss_bytes(),
    }
    C.save_json_atomic(path, doc)
    if verbose:
        print(f"PBP1B_DONE condition={condition} seed={seed} draw={draw} total={total:.2f}s "
              f"bytes={os.path.getsize(path)}", flush=True)
    return {"skipped": False, "path": path, "elapsed_seconds": float(total)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--draw-start", type=int, default=0)
    ap.add_argument("--draw-end", type=int, default=C.DRAWS_PER_SEED)
    ap.add_argument("--out-dir", default=os.path.join(C.PRIVATE_ROOT, "systems"))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--allow-profile-seed", action="store_true")
    args = ap.parse_args()
    C.verify_protocol()
    if args.condition not in C.CONDITIONS:
        raise SystemExit(f"unknown condition {args.condition}")
    if not args.allow_profile_seed and args.seed not in C.SEEDS:
        raise SystemExit(f"seed {args.seed} not in frozen seeds {C.SEEDS}")
    t0 = time.perf_counter()
    n = 0
    for draw in range(int(args.draw_start), int(args.draw_end)):
        run_system(args.condition, args.seed, draw, args.out_dir, overwrite=args.overwrite)
        n += 1
    print(f"PBP1B_TASK_DONE condition={args.condition} seed={args.seed} draws={n} "
          f"elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
