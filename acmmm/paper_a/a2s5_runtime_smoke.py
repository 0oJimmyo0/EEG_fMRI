"""A2-S5 Task 2 runtime smoke profile on separate synthetic smoke inputs.

No real development outcomes are scored. Used only to project full vs reduced
design CPU needs against the 48 CPU-core-hour cap before design freeze.
"""

from __future__ import annotations

import json
import math
import time
from typing import Any

import numpy as np

from acmmm.paper_a import a2s5_common as c
from acmmm.paper_a import a2s4_models as m

# Approximate sample counts at inner-training budget100 by dataset-task, from split sizes.
# These are only shapes for separate synthetic smoke inputs.
SMOKE_SHAPES = {
    "mosi_lv": {"K": 2, "n_inner": 800},
    "mosi_la": {"K": 2, "n_inner": 800},
    "enrico_sw": {"K": 20, "n_inner": 620},
    "har_ag": {"K": 6, "n_inner": 3900},
}


def main() -> None:
    t0 = time.time(); cpu0 = time.process_time()
    rng = np.random.default_rng(20261222)
    smoke: dict[str, Any] = {}
    for task, spec in SMOKE_SHAPES.items():
        K = spec["K"]; n = spec["n_inner"]
        smoke[task] = {}
        y = np.arange(n, dtype=np.int64) % K if K > 2 else (np.arange(n, dtype=np.int64) % 2)
        rng.shuffle(y)
        for d in c.FULL_DIMS:
            Xd = rng.normal(size=(n, d))
            X2 = rng.normal(size=(n, 2 * d))
            Xb = rng.normal(size=(n, 2 * d + d * d))
            rec = {}
            # Warm small fit only once per shape? Measure actual repeated 2x.
            for label, X, kind in (
                ("shared_d", Xd, "shared"),
                ("shared_2d", X2, "shared"),
                ("shared_full", Xb, "shared"),
                ("separate_full", Xb, "separate"),
            ):
                times = []
                for _ in range(2):
                    tc = time.process_time()
                    if kind == "shared":
                        m.fit_shared_model(X, y, 1000.0, K)
                    else:
                        m.fit_separate_model(X[:, :2 * d], X[:, 2 * d:], y, 10.0, 1000.0, K)
                    times.append(float(time.process_time() - tc))
                rec[label] = float(min(times))
            smoke[task][str(d)] = rec
        print(f"smoke {task} done", flush=True)

    def base_condition_cost(task: str, d: int) -> float:
        s = smoke[task][str(d)]
        inner = 3.0 * (8 * s["shared_2d"] + 8 * s["shared_full"] + 16 * s["shared_d"] + 56 * s["separate_full"])
        outer = 6 * s["shared_full"]
        return inner + outer

    def matched_extra_cost(task: str, d: int) -> float:
        s = smoke[task][str(d)]
        return 3.0 * (28 * s["shared_2d"] + 28 * s["shared_full"])

    projections = {}
    for design_name, dims, budgets in (
        ("full", c.FULL_DIMS, c.FULL_BUDGET_PCTS),
        ("reduced", c.REDUCED_DIMS, c.REDUCED_BUDGET_PCTS),
    ):
        by_task = {}
        total = 0.0
        for task in c.DATASET_TASKS:
            tsum = 0.0
            for d in dims:
                base = base_condition_cost(task, d)
                # primary: folds 5 x budgets x dims
                tsum += 5 * len(budgets) * base
                # normalization sensitivity at budget 100%: 5 folds x dims
                tsum += 5 * base
                # matched search sensitivity at budget 100%: 5 folds x dims
                tsum += 5 * matched_extra_cost(task, d)
            # 10% data/preprocessing/python overhead margin, plus 5% conservative solver slack
            tsum *= 1.10 * 1.05
            by_task[task] = float(tsum / 3600.0)
            total += tsum / 3600.0
        projections[design_name] = {"by_task_cpu_hours": by_task, "total_cpu_hours": float(total),
                                    "dims": list(dims), "budget_pcts": list(budgets),
                                    "conditions_primary": 4 * 5 * len(dims) * len(budgets),
                                    "conditions_norm_sensitivity": 4 * 5 * len(dims),
                                    "conditions_matched_sensitivity": 4 * 5 * len(dims)}
    cap = c.RESOURCE_CAPS["cpu_core_hours"]
    # Reserve 12 CPU hours for verification/closeout; if full exceeds remaining, select reduced.
    reserve_hours = 12.0
    full_feasible = projections["full"]["total_cpu_hours"] + reserve_hours <= cap
    selected = "FULL" if full_feasible else "REDUCED"
    receipt = {
        "schema_version": "paper_a_a2s5_runtime_smoke_receipt_v1",
        "status": "A2S5_RUNTIME_SMOKE_COMPLETE",
        "date": "2026-12-22",
        "starting_head": c.EXPECTED_HEAD,
        "smoke_inputs": "separate synthetic random arrays; no real features or labels used",
        "shapes": SMOKE_SHAPES,
        "fit_times_cpu_s": smoke,
        "projection_method": "per-condition fit counts: inner 3 folds x (8 A + 8 B + 16 U + 56 C/D finite separate) + outer 6; normalization sensitivity at budget100 reruns base; matched search at budget100 adds 56 shared fits/inner fold; 10% orchestration x 1.05 solver conservative factor",
        "projections": projections,
        "cpu_cap_hours": cap,
        "reserve_cpu_hours_for_verification_closeout": reserve_hours,
        "full_feasible_with_reserve": bool(full_feasible),
        "selected_design": selected,
        "smoke_wall_s": float(time.time() - t0), "smoke_cpu_s": float(time.process_time() - cpu0),
    }
    out = c.PUBLIC_RECEIPT_DIR / "A2S5_RUNTIME_SMOKE_RECEIPT.json"
    c.write_json(out, receipt)
    print(json.dumps({"status": receipt["status"], "full_cpu_hours": projections["full"]["total_cpu_hours"],
                      "reduced_cpu_hours": projections["reduced"]["total_cpu_hours"],
                      "full_feasible_with_reserve": full_feasible, "selected_design": selected,
                      "smoke_cpu_s": receipt["smoke_cpu_s"], "receipt_sha256": c.sha_file(out)}, indent=2))


if __name__ == "__main__":
    main()
