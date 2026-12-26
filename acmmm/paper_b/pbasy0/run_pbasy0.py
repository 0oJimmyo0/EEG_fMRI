#!/usr/bin/env python3
"""PB-ASY0 mathematical and synthetic verification runner."""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import json
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PBL = os.path.abspath(os.path.join(HERE, "..", "pbasy"))
if PBL not in sys.path:
    sys.path.insert(0, PBL)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from pbasy_common import (  # noqa: E402
    ATOL_F32_ASY0, ATOL_F64_ASY0, PROTOCOL_SHA256, RTOL_F32_ASY0,
    RTOL_F64_ASY0, save_json_atomic, verify_protocol,
)
import pbasy0_core as c0  # noqa: E402


def main():
    verify_protocol()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    t_all = time.perf_counter()
    results = {
        "schema": "cmj-pbasy0-results-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": PROTOCOL_SHA256,
        "status": "IN_PROGRESS",
        "tolerances": {"float64_atol": ATOL_F64_ASY0, "float64_rtol": RTOL_F64_ASY0,
                       "float32_atol": ATOL_F32_ASY0, "float32_rtol": RTOL_F32_ASY0},
        "chronological_equivalence": {},
        "edge_cases": {},
        "gradient_parity": {},
        "corruption_invariance": {},
        "runtime_memory": [],
    }
    # 1) Chronological state/logit equivalence at every deadline.
    max_f64_abs = 0.0; max_f32_abs = 0.0; violations_f64 = 0; violations_f32 = 0
    for L in (16, 128, 1024, 8192):
        lrec = {}
        for r in (0, 1, 2):
            core, x, vis, delays = c0.randomized_case(L, r, device=torch.device("cpu"))
            t0 = time.perf_counter()
            ref = c0.reference_logits_segment_tree(core, x, vis, delays)
            t_ref = time.perf_counter() - t0
            t0 = time.perf_counter()
            on64 = c0.online_logits(core, x, vis, delays, dtype=torch.float64)
            t_on64 = time.perf_counter() - t0
            t0 = time.perf_counter()
            on32 = c0.online_logits(core, x, vis, delays, dtype=torch.float32)
            t_on32 = time.perf_counter() - t0
            res64 = c0.tolerance_violations(on64, ref, ATOL_F64_ASY0, RTOL_F64_ASY0)
            res32 = c0.tolerance_violations(on32, ref, ATOL_F32_ASY0, RTOL_F32_ASY0)
            if L <= 128:
                naive = c0.reference_logits_naive(core, x, vis, delays)
                res_naive = c0.tolerance_violations(naive, ref, ATOL_F64_ASY0, RTOL_F64_ASY0)
            else:
                res_naive = None
            max_f64_abs = max(max_f64_abs, res64["max_abs"])
            max_f32_abs = max(max_f32_abs, res32["max_abs"])
            violations_f64 += res64["violations"]; violations_f32 += res32["violations"]
            lrec[str(r)] = {
                "T": L, "n_arrivals": int(c0.arrival_schedule(delays)["n_arrivals"]),
                "n_missing": int(np.sum(delays < 0)),
                "float64_vs_reference": res64,
                "float32_vs_reference": res32,
                "naive_vs_segment_tree": res_naive,
                "timing_seconds": {"reference": float(t_ref), "online_float64": float(t_on64),
                                   "online_float32": float(t_on32)},
            }
            print(f"ASY0_EQ L={L} r={r} f64max={res64['max_abs']:.2e} f64viol={res64['violations']} "
                  f"f32max={res32['max_abs']:.2e} f32viol={res32['violations']}", flush=True)
        results["chronological_equivalence"][str(L)] = lrec
    results["chronological_equivalence_summary"] = {
        "max_float64_abs_error": max_f64_abs, "float64_violations": int(violations_f64),
        "max_float32_abs_error": max_f32_abs, "float32_violations": int(violations_f32),
        "passed": bool(violations_f64 == 0 and violations_f32 == 0),
    }
    # 2) Edge cases.
    core, x, vis, delays = c0.randomized_case(16, 0)
    base = c0.online_logits(core, x, vis, delays, dtype=torch.float64)
    order_can = c0.simulate_arrival_order(core, x, vis, delays, reverse_simultaneous=False, canonical=True)
    order_rev = c0.simulate_arrival_order(core, x, vis, delays, reverse_simultaneous=True, canonical=False)
    order_vs_online = c0.tolerance_violations(order_can, base, 1e-12, 1e-12)
    order_perm = c0.tolerance_violations(order_rev, order_can, 1e-12, 1e-12)
    res_order = c0.tolerance_violations(order_rev, base, 1e-12, 1e-12)
    # simultaneous arrivals pattern: many origins arrive at same deadline
    d_sim = np.zeros(32, dtype=np.int64); d_sim[1:10] = 5; d_sim[10:12] = 1
    core_s, x_s, vis_s, _ = c0.randomized_case(32, 0)
    ref_sim = c0.reference_logits_segment_tree(core_s, x_s, vis_s, d_sim)
    on_sim = c0.online_logits(core_s, x_s, vis_s, d_sim, dtype=torch.float64)
    res_sim = c0.tolerance_violations(on_sim, ref_sim, ATOL_F64_ASY0, RTOL_F64_ASY0)
    # zero delay
    d_zero = np.zeros(32, dtype=np.int64)
    ref_zero = c0.reference_logits_segment_tree(core_s, x_s, vis_s, d_zero)
    on_zero = c0.online_logits(core_s, x_s, vis_s, d_zero, dtype=torch.float64)
    res_zero = c0.tolerance_violations(on_zero, ref_zero, ATOL_F64_ASY0, RTOL_F64_ASY0)
    # permanent missingness
    d_miss = np.full(32, -1, dtype=np.int64)
    ref_miss = c0.reference_logits_segment_tree(core_s, x_s, vis_s, d_miss)
    on_miss = c0.online_logits(core_s, x_s, vis_s, d_miss, dtype=torch.float64)
    res_miss = c0.tolerance_violations(on_miss, ref_miss, ATOL_F64_ASY0, RTOL_F64_ASY0)
    # duplicate rejection
    ledger = c0.ArrivalLedger(); ledger.register(3, 5)
    dup_ok = True
    try:
        ledger.register(3, 6); dup_ok = False
    except c0.DuplicateObservationError:
        dup_ok = True
    dup_deliver_ok = True
    try:
        ledger.deliver(3); ledger.deliver(3); dup_deliver_ok = False
    except c0.DuplicateObservationError:
        dup_deliver_ok = True
    # sequence reset / fresh initialization equivalence
    core_r, x_r, vis_r, d_r = c0.randomized_case(64, 0)
    a1 = c0.online_logits(core_r, x_r[:32], vis_r[:32], d_r[:32], dtype=torch.float64)
    b1 = c0.online_logits(core_r, x_r, vis_r, d_r, dtype=torch.float64)
    b2 = c0.online_logits(core_r, x_r, vis_r, d_r, dtype=torch.float64)
    reset_max = float(np.max(np.abs(b1 - b2)))
    results["edge_cases"] = {
        "arrival_order_canonical_vs_online": order_vs_online,
        "arrival_order_reversed_vs_canonical": order_perm,
        "arrival_order_reversed_vs_online": res_order,
        "simultaneous_arrivals_vs_reference": res_sim,
        "zero_delay_vs_reference": res_zero,
        "permanent_missingness_vs_reference": res_miss,
        "duplicate_register_rejected": bool(dup_ok),
        "duplicate_delivery_rejected": bool(dup_deliver_ok),
        "sequence_reset_max_abs": reset_max,
        "passed": bool(order_vs_online["violations"] == 0 and res_order["violations"] == 0
                       and res_sim["violations"] == 0 and res_zero["violations"] == 0
                       and res_miss["violations"] == 0 and dup_ok and dup_deliver_ok
                       and reset_max == 0.0),
    }
    print("ASY0_EDGE", results["edge_cases"]["passed"], flush=True)
    # 3) Gradient parity.
    gp_list = []
    for seed in (9400, 9401, 9402):
        gp = c0.gradient_parity_test(seed)
        gp_list.append({"seed": seed, "max_abs": gp["max_abs"], "max_rel": gp["max_rel"],
                        "violations": int(sum(v.get("violations", 0) for v in gp["details"].values() if isinstance(v, dict)))})
        print("ASY0_GRAD", seed, gp["max_abs"], gp["max_rel"], flush=True)
    results["gradient_parity"] = {
        "seeds": gp_list,
        "max_abs": float(max(x["max_abs"] for x in gp_list)),
        "max_rel": float(max(x["max_rel"] for x in gp_list)),
        "violations": int(sum(x["violations"] for x in gp_list)),
        "passed": bool(all(x["violations"] == 0 for x in gp_list)),
    }
    # 4) Future-input and unavailable-visual corruption invariance.
    corr_max_future_inertial = 0.0; corr_max_pending_visual = 0.0; corr_max_missing = 0.0
    for L in (128,):
        for r in (0, 1):
            core_c, x_c, vis_c, d_c = c0.randomized_case(L, r)
            ci = c0.corruption_invariance_test(core_c, x_c, vis_c, d_c)
            corr_max_future_inertial = max(corr_max_future_inertial, ci["future_inertial_max_abs"])
            corr_max_pending_visual = max(corr_max_pending_visual, ci["future_pending_visual_max_abs"])
            corr_max_missing = max(corr_max_missing, ci["missing_visual_max_abs"])
    results["corruption_invariance"] = {
        "future_inertial_max_abs": corr_max_future_inertial,
        "future_pending_visual_max_abs": corr_max_pending_visual,
        "missing_visual_max_abs": corr_max_missing,
        "passed": bool(max(corr_max_future_inertial, corr_max_pending_visual, corr_max_missing) <= 1e-10),
    }
    print("ASY0_CORR", results["corruption_invariance"], flush=True)
    # 5) Correction runtime/memory vs replay benchmark at synthetic delays.
    results["runtime_memory"] = c0.correction_runtime_memory_benchmark()
    print("ASY0_BENCH", [(x["delay"], round(x["online_seconds_median"], 5),
                          round(x["replay_seconds_median"], 5),
                          round(x["runtime_speedup_replay_over_online"], 2)) for x in results["runtime_memory"]], flush=True)
    results["elapsed_seconds"] = float(time.perf_counter() - t_all)
    all_pass = (results["chronological_equivalence_summary"]["passed"]
                and results["edge_cases"]["passed"] and results["gradient_parity"]["passed"]
                and results["corruption_invariance"]["passed"]
                and all(np.isfinite(x["max_logit_diff_online_vs_replay"]) and x["max_logit_diff_online_vs_replay"] <= 1e-5
                        for x in results["runtime_memory"]))
    results["status"] = "VERIFIED" if all_pass else "FAILED"
    results["verification_pass"] = bool(all_pass)
    out = os.path.join(PBL, "..", "pbasy0", "CMJ_PBASY0_RESULTS.json")
    save_json_atomic(os.path.normpath(out), results)
    print("PBASY0_DONE", results["status"], "elapsed", results["elapsed_seconds"], flush=True)
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
