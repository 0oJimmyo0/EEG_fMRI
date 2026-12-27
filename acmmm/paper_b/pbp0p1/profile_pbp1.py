#!/usr/bin/env python3
"""PB-P1 one-system-per-condition CPU profile before scaling."""
from __future__ import annotations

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
PROFILE_SEED = 987654  # outside frozen evaluation seeds; profile only


def main():
    C.verify_protocol()
    torch.set_num_threads(1)
    t_all = time.perf_counter()
    rows = {}
    total_proj_s = 0.0
    max_fits = 0
    for name, cfg in CONDITIONS.items():
        t0 = time.perf_counter()
        base = C.make_base_system(name, cfg, PROFILE_SEED, 0)
        t_gen = time.perf_counter() - t0
        t1 = time.perf_counter()
        sys = C.preprocess_system(base)
        t_prep = time.perf_counter() - t1
        t2 = time.perf_counter()
        results, conv = C.evaluate_system_condition(sys)
        t_eval = time.perf_counter() - t2
        n_fits = sum(len(v) for m in range(1) for v in results.values())
        rows[name] = {"L": int(sys["L"]), "m_values": cfg["m_values"],
                      "fits_one_system": int(n_fits), "seconds_generate": float(t_gen),
                      "seconds_preprocess": float(t_prep), "seconds_evaluate": float(t_eval),
                      "seconds_total": float(t_gen + t_prep + t_eval)}
        # per condition 100 systems = 5 seeds x20 draws
        total_proj_s += (t_gen + t_prep + t_eval) * 100.0
        max_fits = max(max_fits, n_fits)
        print(f"PBP1_PROFILE condition={name} L={sys['L']} fits={n_fits} gen={t_gen:.2f}s "
              f"prep={t_prep:.2f}s eval={t_eval:.2f}s", flush=True)
        # sanity: finite primary metrics
        for m, arms in results.items():
            for arm, md in arms.items():
                for k in ("recall_at_1", "recall_at_5", "mrr", "test_prediction_mse",
                          "anchor_residual_mse", "operator_residual_mse_common_est",
                          "ridge_norm_sq", "smallest_singular_value"):
                    v = md[k]
                    if not (isinstance(v, float) and v == v):
                        raise RuntimeError(f"nonfinite profile metric {name} {m} {arm} {k}={v}")
    total_proj_s *= 1.5  # conservative 50% safety for H/optimizer/IO variance
    receipt = {
        "schema": "cmj-pbp1-profile-receipt-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": C.PROTOCOL_SHA256,
        "profile_seed_outside_scoring": PROFILE_SEED,
        "conditions": rows,
        "projected_total_cpu_seconds_with_1p5_safety": float(total_proj_s),
        "projected_total_cpu_core_hours_with_1p5_safety": float(total_proj_s / 3600.0),
        "cpu_core_hours_cap": 30.0,
        "projection_within_limit": bool(total_proj_s / 3600.0 < 30.0),
        "estimated_private_bytes_full_grid": int(100 * sum(
            50000 for _ in CONDITIONS)),
        "private_storage_cap_bytes": 3000000000,
        "notes": "One separate-seed system per condition (13 systems, all arms/m/variants) profiled on CPU single thread; full grid 100 systems/condition; profile seed outside frozen scoring seeds.",
        "elapsed_seconds_profile": float(time.perf_counter() - t_all),
    }
    C.save_json_atomic(os.path.join(HERE, "CMJ_PBP1_PROFILE_RECEIPT.json"), receipt)
    print("PBP1_PROFILE_DONE", json.dumps({
        "projected_cpu_core_hours_with_1p5_safety": receipt["projected_total_cpu_core_hours_with_1p5_safety"],
        "projection_within_limit": receipt["projection_within_limit"],
        "elapsed_seconds_profile": receipt["elapsed_seconds_profile"]}), flush=True)


if __name__ == "__main__":
    main()
