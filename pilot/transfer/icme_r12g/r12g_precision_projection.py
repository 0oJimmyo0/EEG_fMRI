#!/usr/bin/env python3
"""Prospective Monte Carlo precision and runtime projection for R12G (pre-freeze)."""
from __future__ import annotations

import json
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12g_common as rc  # noqa: E402


def main() -> int:
    # Deterministic benchmark constants measured on this same CPU environment before freeze
    t_cache = 0.873       # 2 feature designs x 2 R12F-style allocations, fixed arms only
    t_fast = 0.02936      # one fast_eval_target call (3 arms incl adaptive CV, 13 eval)
    t_moment = 0.0624     # one general Gaussian moment call, union 600
    # Task 2-A
    t2a_cpu = rc.T2_D_REPS * (t_cache + 5 * 2 * 4 * t_moment * 0.5 + 0.8)
    # Task 2-B: per design caches + 5 DGPs*(test H*4 calls + 2 methods*S*4 calls) + generation overhead
    t2b_per_design = t_cache + 5 * ((rc.T2_H_TEST * 4 + 2 * rc.T2_S_SURR * 4) * t_fast + 2.5)
    t2b_cpu = rc.T2_D_NEST * t2b_per_design
    # Task 2-C: 5 conditions; per condition H*4 test + 2 methods*S*4 surrogate calls
    t2c_per_design = t_cache + 5 * ((rc.T2_KNOWN_H * 4 + 2 * rc.T2_KNOWN_S * 4) * t_fast + 2.0)
    t2c_cpu = rc.T2_KNOWN_D * t2c_per_design
    # Task 3: 2 B270-like configs (3 allocs) and 2 B360-like configs (2 allocs)
    t3_cpu = 0.0
    for cfg in rc.T3_CONFIGS:
        nalloc = len(cfg["allocs"])
        calls_per_draw = 2 * nalloc
        per_design = nalloc * 0.15 + (cfg["h_draws"] if "h_draws" in cfg else rc.T3_H_TEST) * calls_per_draw * t_fast \
                     + 2 * rc.T3_S_SURR * calls_per_draw * t_fast + 1.0
        t3_cpu += rc.T3_D_SIM * per_design
    allowance = 3600.0  # 1.0 core-hour for Task1/4, fixtures, analysis, figures, verifier
    total_cpu = (t2a_cpu + t2b_cpu + t2c_cpu + t3_cpu + allowance) / 3600.0
    # Prospective design-level cluster precision (worst-case cluster correlation)
    def cluster_se(p, D): return math.sqrt(p * (1.0 - p) / D)
    proj = {
        "schema": "icme-r12g-precision-runtime-projection-v1", "stage": "ICME-R12G",
        "created_utc": rc.now_utc(),
        "benchmark_constants_seconds": {"cache_build": t_cache, "fast_eval_call": t_fast,
                                        "general_moment_call": t_moment},
        "designs": {
            "task2_analytic": {"designs": rc.T2_D_REPS, "target_dgps": 5, "fixed_arms": 2},
            "task2_nested_surrogate": {"designs": rc.T2_D_NEST, "test_draws_per_design": rc.T2_H_TEST,
                                       "total_test_draws": rc.T2_D_NEST * rc.T2_H_TEST,
                                       "surrogate_draws": rc.T2_S_SURR, "dgps": 5, "methods": 2,
                                       "arms": 3, "components": 3, "denominator_modes": 2},
            "task2_known_signal": {"designs": rc.T2_KNOWN_D, "test_draws_per_design": rc.T2_KNOWN_H,
                                   "total_test_draws": rc.T2_KNOWN_D * rc.T2_KNOWN_H,
                                   "surrogate_draws": rc.T2_KNOWN_S, "conditions": 5,
                                   "methods": 2, "arms": 3, "components": 3},
            "task3_transferability": {"designs_per_config": rc.T3_D_SIM,
                                      "test_draws_per_design": rc.T3_H_TEST,
                                      "surrogate_draws": rc.T3_S_SURR,
                                      "total_test_draws_per_config": rc.T3_D_SIM * rc.T3_H_TEST},
        },
        "prospective_cluster_se_worst_case": {
            "task2_nested_coverage_true_0.95_D150": cluster_se(0.95, rc.T2_D_NEST),
            "task2_nested_rejection_true_0.05_D150": cluster_se(0.05, rc.T2_D_NEST),
            "task2_known_power_true_0.80_D60": cluster_se(0.80, rc.T2_KNOWN_D),
            "task2_known_false_positive_true_0.05_D60": cluster_se(0.05, rc.T2_KNOWN_D),
            "task3_coverage_true_0.95_D80": cluster_se(0.95, rc.T3_D_SIM),
        },
        "projected_cpu_core_hours": {
            "task2_analytic": t2a_cpu / 3600.0,
            "task2_nested_surrogate": t2b_cpu / 3600.0,
            "task2_known_signal": t2c_cpu / 3600.0,
            "task3_transferability": t3_cpu / 3600.0,
            "analysis_allowance": allowance / 3600.0,
            "total": total_cpu,
        },
        "cap_cpu_core_hours": rc.R12G_CAPS["cpu_core_hours_max"],
        "caps_pass_projection": bool(total_cpu < rc.R12G_CAPS["cpu_core_hours_max"]),
        "rationale": (
            "D_nested=150,H=4 gives 600 independent primary test draws per scenario/component and 150 design clusters; "
            "worst-case design-cluster SE for coverage is 0.0178 and for rejection(0.05) is 0.0178, so thresholds "
            "coverage [0.90,0.985] and rejection(0.05) [0.015,0.085] are practically attainable with design-cluster "
            "uncertainty reported. S=99 resolves tail ranks to ~0.01 add-one floor and empirical quantiles near 2.5%/97.5% "
            "with rank uncertainty. D=600 fixed-arm analytic draws give design-independent replication. Known-signal "
            "D=60,H=3 gives 180 tests per condition with design-cluster SE ~0.05 for power near 0.8. Task3 D=80,H=2,S=49 "
            "provides 160 tests per config/contrast with wider design-level uncertainty reported as a small-cohort limitation."
        ),
    }
    rc.write_json(HERE / "R12G_PRECISION_RUNTIME_PROJECTION.json", proj)
    print(json.dumps(proj["projected_cpu_core_hours"], indent=2))
    print("caps pass", proj["caps_pass_projection"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
