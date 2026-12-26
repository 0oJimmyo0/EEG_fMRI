#!/usr/bin/env python3
"""ICME-R12H pre-freeze precision/runtime/resource projection (no full grids)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12h_common as rc  # noqa: E402
import r12h_generator as gen  # noqa: E402
import r12h_engine as eng  # noqa: E402


def main() -> int:
    bundle = gen.load_bundle()
    signals = gen.build_teacher_signals(bundle["features"])
    alloc = bundle["allocations"][0]
    E = gen.generate_residual_draws("correlated", 1, "test")[0]
    var_corr = [n for n in rc.SENSITIVITY_COND_NAMES
                if rc.COND_BY_NAME[n]["residual"] == "correlated"]
    iid_names = [n for n in rc.SENSITIVITY_COND_NAMES
                 if rc.COND_BY_NAME[n]["residual"] == "iid"]
    primary = [rc.COND_BY_NAME[n] for n in rc.PRIMARY_COND_NAMES]
    active10 = primary
    active19 = primary + [rc.COND_BY_NAME[n] for n in var_corr]
    active_iid19 = [rc.COND_BY_NAME[n] for n in iid_names]
    t0 = time.process_time()
    pc = eng.precompute_allocation(alloc, bundle["features"]["C1"], bundle["eval_indices"],
                                   signals, sorted(signals.keys()), bundle["universe_core"])
    precomp_s = time.process_time() - t0
    # Warm-up then measure each draw-evaluation class on one draw.
    for name, act in (("active10", active10), ("active19", active19), ("iid19", active_iid19)):
        f = eng.compute_inner_curves(pc, E, act)
        eng.evaluate_draw_metrics(pc, E, act, signals, fold_scores=f)
        tt = time.process_time()
        for _ in range(2):
            f = eng.compute_inner_curves(pc, E, act)
            eng.evaluate_draw_metrics(pc, E, act, signals, fold_scores=f)
        dt = (time.process_time() - tt) / 2.0
        if name == "active10":
            t10 = dt
        elif name == "active19":
            t19 = dt
        else:
            tiid19 = dt
    # Light rep precomp uses shared signals only
    shared_keys = [k for k in sorted(signals) if k.endswith("|shared")]
    t_light = time.process_time()
    _ = eng.precompute_allocation(alloc, bundle["features"]["C2"], bundle["eval_indices"],
                                  signals, shared_keys, bundle["universe_core"])
    precomp_light_s = time.process_time() - t_light
    # Heavy task projection: 100 active19 corr + 400 active10 corr + 100 active19 iid + 200 active10 ref
    heavy_s = precomp_s + rc.D_SENSITIVITY * t19 + (rc.D_PRIMARY - rc.D_SENSITIVITY) * t10 \
              + rc.D_SENSITIVITY * tiid19 + rc.D_REFERENCE * t10
    light_s = precomp_light_s + rc.D_SENSITIVITY * t10
    n_heavy = 360 * len(rc.PRIMARY_REPS)
    n_light = 360 * len(rc.SENS_REPS)
    worker_core_s = n_heavy * heavy_s + n_light * light_s
    project_core_h = worker_core_s / 3600.0
    prep_allowance_h = 2.0
    total_core_h = project_core_h + prep_allowance_h
    wall_h = total_core_h / min(8, 8)
    # Storage projection (uncompressed task files, float32 per-draw + float64 accumulators)
    per_heavy_bytes = (
        len(rc.PRIMARY_COND_NAMES) * rc.D_PRIMARY * len(rc.ARMS) * len(rc.METRICS) * 4
        + len(rc.PRIMARY_COND_NAMES) * rc.D_PRIMARY * len(rc.ARMS) * 4
        + len(rc.SENSITIVITY_COND_NAMES) * rc.D_SENSITIVITY * len(rc.ARMS) * len(rc.METRICS) * 4
        + len(rc.SENSITIVITY_COND_NAMES) * rc.D_SENSITIVITY * len(rc.ARMS) * 4
        + len(rc.PRIMARY_COND_NAMES) * rc.D_REFERENCE * len(rc.ARMS) * len(rc.METRICS) * 4
        + len(rc.PRIMARY_COND_NAMES) * rc.D_REFERENCE * len(rc.ARMS) * 4
    )
    per_light_bytes = (
        len(rc.PRIMARY_COND_NAMES) * rc.D_SENSITIVITY * len(rc.ARMS) * len(rc.METRICS) * 4
        + len(rc.PRIMARY_COND_NAMES) * rc.D_SENSITIVITY * len(rc.ARMS) * 4
    )
    task_storage_gb = (n_heavy * per_heavy_bytes + n_light * per_light_bytes) / 1e9
    aggregate_storage_gb = 0.15
    projected_storage_gb = task_storage_gb + aggregate_storage_gb
    out = {
        "schema": "icme-r12h-precision-runtime-projection-v1",
        "stage": rc.STAGE, "created_utc": rc.now_utc(),
        "config": {
            "primary_reps": list(rc.PRIMARY_REPS), "sensitivity_reps": list(rc.SENS_REPS),
            "primary_conditions": len(rc.PRIMARY_COND_NAMES),
            "sensitivity_conditions": len(rc.SENSITIVITY_COND_NAMES),
            "D_primary": rc.D_PRIMARY, "D_sensitivity": rc.D_SENSITIVITY,
            "D_reference": rc.D_REFERENCE, "bootstrap_reps": rc.REF_BOOT_REPS,
        },
        "measured_benchmark_one_allocation": {
            "precomp_heavy_s": precomp_s, "precomp_light_s": precomp_light_s,
            "per_draw_active10_s": t10, "per_draw_active19_s": t19,
            "per_draw_iid19_s": tiid19,
        },
        "projection": {
            "heavy_task_s": heavy_s, "light_task_s": light_s,
            "n_heavy_tasks": n_heavy, "n_light_tasks": n_light,
            "worker_core_hours_projected": project_core_h,
            "prep_analysis_verifier_allowance_core_hours": prep_allowance_h,
            "total_core_hours_projected_conservative": total_core_h,
            "wall_hours_projected_8_workers": wall_h,
            "projected_private_storage_gb": projected_storage_gb,
            "projected_peak_ram_gb_per_worker_conservative": 1.5,
            "projected_peak_ram_gb_total_workers_conservative": 12.0,
            "projected_gpu_hours": 0.0,
            "projected_downloads_bytes": 0,
        },
        "caps": rc.R12H_CAPS,
        "within_caps": bool(
            total_core_h <= rc.R12H_CAPS["cpu_core_hours_max"]
            and projected_storage_gb <= rc.R12H_CAPS["additional_private_storage_bytes_max"] / 1e9
            and 12.0 <= rc.R12H_CAPS["ram_gb_max"]
        ),
        "precision_rationale": {
            "primary_condition_mean_mc_se_relative_sd": round(1.0 / np.sqrt(rc.D_PRIMARY), 4),
            "sensitivity_condition_mean_mc_se_relative_sd": round(1.0 / np.sqrt(rc.D_SENSITIVITY), 4),
            "reference_condition_mean_mc_se_relative_sd": round(1.0 / np.sqrt(rc.D_REFERENCE), 4),
            "paired_arm_differences": "paired over identical target draws; MC SE computed from paired per-draw differences",
            "primary_sufficient": rc.D_PRIMARY >= 500,
            "sensitivity_disclosure": "sensitivity grids use D=100 independent draws (predeclared lower precision) to fit the 150 core-hour and bounded-wall budget; primary grids use D=500.",
        },
    }
    rc.write_json(HERE / "R12H_PRECISION_RUNTIME_PROJECTION.json", out)
    md = [
        "# ICME-R12H Precision, Runtime and Resource Projection (pre-freeze)\n",
        f"- Projected conservative CPU: **{total_core_h:.2f} core-hours** (cap 150); 8 workers wall ~**{wall_h:.2f} h**.\n",
        f"- Projected incremental private storage: **{projected_storage_gb:.2f} GB** (cap 12 GB); conservative peak RAM ~12 GB for 8 workers (<48 GB); GPU 0; downloads 0.\n",
        f"- Primary grids: D={rc.D_PRIMARY} (MC SE ~1/sqrt(D)=0.045 for condition means; paired differences lower). Sensitivity grids: D={rc.D_SENSITIVITY} (predeclared lower precision); reference expected-risk grids: D={rc.D_REFERENCE}.\n",
        "| Measured microbenchmark (one allocation) | seconds |\n|---|---:|\n",
        f"| Heavy precompute | {precomp_s:.3f} |\n",
        f"| Light precompute | {precomp_light_s:.3f} |\n",
        f"| Per draw active10 | {t10:.3f} |\n",
        f"| Per draw active19 | {t19:.3f} |\n",
        f"| Per draw iid19 | {tiid19:.3f} |\n",
        f"\n| Projected task | seconds | count |\n|---|---:|---:|\n| Heavy representation | {heavy_s:.1f} | {n_heavy} |\n| Light representation | {light_s:.1f} | {n_light} |\n",
        "\nFrozen grids, seeds, conditions and thresholds are in `R12H_FROZEN_CONFIG.json` and `R12H_PROTOCOL.md`; no full simulation outcomes existed at projection/freeze time.\n",
    ]
    (HERE / "R12H_PRECISION_RUNTIME_PROJECTION.md").write_text("".join(md), encoding="utf-8")
    print(f"projection core_h={total_core_h:.2f} wall_h={wall_h:.2f} storage_gb={projected_storage_gb:.2f} within={out['within_caps']}")
    return 0 if out["within_caps"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
