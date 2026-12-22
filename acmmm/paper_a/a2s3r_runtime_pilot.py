"""A2-S3R runtime pilot on separate synthetic Gaussian smoke inputs.

Runs the full frozen primary/secondary/reference per-draw pipeline on three
frozen smoke cells using independent synthetic Gaussian features/labels
(never scoring distributions/outcomes), measures CPU/wall/fit counts and
resource use, and checks conservative feasibility bounds before substantive
scoring. Synthetic-only.
"""

from __future__ import annotations

import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import collections
import json
import math
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2s3r_common as r  # noqa: E402
from acmmm.paper_a import a2s3r_pipeline as pipe  # noqa: E402


def run(stage: Path, public_receipt: Path) -> dict[str, Any]:
    t0 = time.time()
    r.require_scope(stage)
    historical = r.verify_preserved()
    cfg_path = WORKTREE / "acmmm/paper_a/A2S3R_FROZEN_EXPERIMENT_CONFIG.json"
    freeze_path = r.PUBLIC_RECEIPT_DIR / "A2S3R_PROTOCOL_FREEZE_RECEIPT.json"
    task1_path = r.PUBLIC_RECEIPT_DIR / "A2S3R_TASK1_VERIFICATION_RECEIPT.json"
    for p in (cfg_path, freeze_path, task1_path):
        if not p.is_file():
            raise FileNotFoundError(f"Required frozen artifact missing: {p.name}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    task1 = json.loads(task1_path.read_text(encoding="utf-8"))
    if freeze.get("status") != "A2S3R_TASK2_PROTOCOL_FROZEN_BEFORE_SUBSTANTIVE_SCORING" or not freeze.get("all_validation_checks_passed"):
        raise ValueError("Protocol freeze receipt invalid")
    if freeze.get("public_config_sha256") != r.sha256_file(cfg_path) or r.canonical_sha(cfg) != freeze.get("config_canonical_sha256"):
        raise ValueError("Frozen config hash mismatch")
    if task1.get("status") != "A2S3R_TASK1_LEARNERS_VERIFIED_BEFORE_FREEZE" or not task1.get("all_checks_passed"):
        raise ValueError("Task 1 verification not passed before runtime pilot")
    if task1.get("frozen_config_sha256") not in (None, r.sha256_file(cfg_path)):
        raise ValueError("Task 1 verification unexpected config binding")
    pilot_cfg = cfg["task2_prospective_experiment"]["runtime_pilot"]
    cells = pilot_cfg["smoke_cells"]
    if len(cells) != 3:
        raise ValueError("Frozen pilot cell count mismatch")
    records = []
    max_cell_cpu = 0.0
    max_cell_wall = 0.0
    for ci, cell in enumerate(cells):
        d = int(cell["d"]); n = int(cell["n"])
        seed = int(r.PILOT_SEED_BASE) + 1000 * ci + d
        rng = np.random.default_rng(seed)
        z1 = rng.standard_normal((n, d)); z2 = rng.standard_normal((n, d))
        y = rng.integers(0, 2, size=n).astype(np.int64)
        ze1 = rng.standard_normal((r.N_EVAL, d)); ze2 = rng.standard_normal((r.N_EVAL, d))
        ye = rng.integers(0, 2, size=r.N_EVAL).astype(np.int64)
        tc0 = time.process_time_ns(); tw0 = time.perf_counter_ns()
        XA, XB, Xint = r.build_designs(z1, z2, d)
        EA, EB, Eint = r.build_designs(ze1, ze2, d)
        fold = r.stratified_fold_ids(y, rng, 3)
        build_cpu = (time.process_time_ns() - tc0) / 1e9
        fb_records: list[dict[str, Any]] = []
        out = pipe.process_draw(
            XA, XB, EA, EB, y, ye, fold, d,
            base_context={"stage": "runtime_pilot", "cell_index": ci, "d": d, "n": n},
            fallback_records=fb_records, compute_aux=True,
        )
        tc1 = time.process_time_ns(); tw1 = time.perf_counter_ns()
        rec = {
            "d": d, "n": n, "smoke_seed": seed, "n_eval": r.N_EVAL,
            "build_cpu_s": float(build_cpu),
            "pipeline_cpu_s": float((tc1 - tc0) / 1e9 - build_cpu),
            "pipeline_wall_s": float((tw1 - tw0) / 1e9),
            "total_draw_cpu_s": float((tc1 - tc0) / 1e9),
            "total_draw_wall_s": float((tw1 - tw0) / 1e9),
            "phase_timings_cpu_s": out["timings"],
            "n_fits_total": int(out["n_fits_total"]),
            "selected": out["selected"],
            "max_grad_inf": float(max(float(st.get("max_grad_inf", 0.0)) for st in out["stats"].values())),
            "max_iterations": int(max(int(st.get("max_iterations", 0)) for st in out["stats"].values())),
            "fallback_or_retry_records": len(fb_records),
            "fallback_types": dict(collections.Counter(str(x["type"]) for x in fb_records)),
            "effective_df": out["eff_df"],
            "additive_norm_A": out["norms"]["A_expanded"]["additive_l2_norm"],
            "additive_norm_B": out["norms"]["B_expanded"]["additive_l2_norm"],
            "interaction_norm_B": out["norms"]["B_expanded"]["interaction_l2_norm"],
            "additive_norm_C": out["norms"]["C_separate"]["additive_l2_norm"],
            "interaction_norm_C": out["norms"]["C_separate"]["interaction_l2_norm"],
            "smoke_risks": {k: v["mean"] for k, v in out["risks"].items()},
            "smoke_D_primary": out["diffs"]["primary_A_exp_minus_B_exp"]["mean"],
            "smoke_D_secondary": out["diffs"]["secondary_A_exp_minus_C"]["mean"],
            "smoke_D_reference": out["diffs"]["reference_A_ref_minus_B_ref"]["mean"],
        }
        records.append(rec)
        max_cell_cpu = max(max_cell_cpu, rec["total_draw_cpu_s"])
        max_cell_wall = max(max_cell_wall, rec["total_draw_wall_s"])

    total_draws = int(cfg["task2_prospective_experiment"]["total_scored_draws"])
    # Conservative projection using only the three frozen smoke cells:
    # mean smoke-cell CPU x 2.0 safety factor across all 3750 draws, then main
    # + independent replay at same projected cost + 1800s conservative tests/closeout.
    mean_smoke_cpu = float(np.mean([x["total_draw_cpu_s"] for x in records]))
    projected_full_grid_cpu_s = float(total_draws * mean_smoke_cpu * 2.0)
    conservative_with_replay_tests_cpu_s = float(projected_full_grid_cpu_s * 2.0 + 1800.0)
    projected_storage_bytes = 500_000_000
    caps = cfg["resource_scope"]
    expected_fits = 221  # 24 A CV + 24 B CV + 168 off-diag C CV + 5 selected refits
    feasible = bool(
        conservative_with_replay_tests_cpu_s / 3600.0 < float(caps["cpu_core_hours_max"])
        and projected_storage_bytes < int(caps["new_storage_bytes_max"])
        and all(x["n_fits_total"] == expected_fits for x in records)
        and all(x["max_grad_inf"] <= r.GRAD_VALID_TOL for x in records)
        and all(math.isfinite(x["total_draw_cpu_s"]) and x["total_draw_cpu_s"] > 0.0 for x in records)
    )
    if not feasible:
        raise RuntimeError(
            "Runtime pilot feasibility gate failed; stop before formal scoring: "
            f"projected_cpu_hours={conservative_with_replay_tests_cpu_s / 3600.0}, fits={[x['n_fits_total'] for x in records]}"
        )
    private = {
        "schema_version": "paper_a_a2s3r_runtime_pilot_private_v1",
        "status": "A2S3R_TASK2_RUNTIME_PILOT_FEASIBLE",
        "date": "2026-12-21",
        "synthetic_only": True,
        "smoke_inputs_are_separate_from_scoring_distributions": True,
        "frozen_config_sha256": r.sha256_file(cfg_path),
        "protocol_freeze_receipt_sha256": r.sha256_file(freeze_path),
        "task1_verification_receipt_sha256": r.sha256_file(task1_path),
        "records": records,
        "max_smoke_cell_draw_cpu_s": max_cell_cpu,
        "max_smoke_cell_draw_wall_s": max_cell_wall,
        "mean_smoke_cell_draw_cpu_s": mean_smoke_cpu,
        "projection_formula": "projected_full_grid_cpu_s = total_draws(3750) * mean_smoke_cell_draw_cpu_s * 2.0; conservative_with_replay_tests_cpu_s = projected_full_grid_cpu_s * 2.0 + 1800s",
        "projected_full_grid_cpu_s": projected_full_grid_cpu_s,
        "projected_full_grid_cpu_hours": projected_full_grid_cpu_s / 3600.0,
        "conservative_with_replay_tests_closeout_cpu_s": conservative_with_replay_tests_cpu_s,
        "conservative_with_replay_tests_closeout_cpu_hours": conservative_with_replay_tests_cpu_s / 3600.0,
        "projected_storage_bytes": projected_storage_bytes,
        "cpu_cap_hours": float(caps["cpu_core_hours_max"]),
        "storage_cap_bytes": int(caps["new_storage_bytes_max"]),
        "gpu_hours": 0.0,
        "expected_fits_per_smoke_draw": expected_fits,
        "cpu_seconds_process_self": float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime),
        "max_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "wall_seconds": float(time.time() - t0),
    }
    priv_path = stage / "runtime_pilot_v1/runtime_pilot_private_v1.json"
    if priv_path.exists() or public_receipt.exists():
        raise FileExistsError("Refusing to overwrite runtime pilot outputs")
    r.write_json(priv_path, private)
    public = dict(private)
    public["schema_version"] = "paper_a_a2s3r_runtime_pilot_receipt_v1"
    public["private_results_file_sha256"] = r.sha256_file(priv_path)
    public["pilot_summary"] = {
        "smoke_cells": cells,
        "records": records,
        "max_smoke_cell_draw_cpu_s": max_cell_cpu,
        "max_smoke_cell_draw_wall_s": max_cell_wall,
        "mean_smoke_cell_draw_cpu_s": mean_smoke_cpu,
        "expected_fits_per_smoke_draw": expected_fits,
        "total_scored_draws_frozen": total_draws,
        "projected_full_grid_cpu_s": projected_full_grid_cpu_s,
        "projected_full_grid_cpu_hours": projected_full_grid_cpu_s / 3600.0,
        "conservative_with_replay_tests_closeout_cpu_hours": conservative_with_replay_tests_cpu_s / 3600.0,
        "cpu_cap_hours": float(caps["cpu_core_hours_max"]),
        "projected_storage_bytes": projected_storage_bytes,
        "storage_cap_bytes": int(caps["new_storage_bytes_max"]),
        "within_resource_caps": True,
    }
    r.write_json(public_receipt, public)
    r.write_versioned_log(stage / "logs_v1", "a2s3r_runtime_pilot_formal_run", json.dumps({
        "status": public["status"], "max_cell_cpu_s": max_cell_cpu, "mean_cell_cpu_s": mean_smoke_cpu,
        "projected_full_grid_cpu_hours": projected_full_grid_cpu_s / 3600.0,
        "conservative_cpu_hours": conservative_with_replay_tests_cpu_s / 3600.0,
        "cpu_seconds_self": private["cpu_seconds_process_self"], "wall_seconds": private["wall_seconds"],
        "receipt_sha256": r.sha256_file(public_receipt),
    }, indent=2))
    return public


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=r.STAGE_ROOT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=r.PUBLIC_RECEIPT_DIR / "A2S3R_RUNTIME_PILOT_RECEIPT.json")
    args = parser.parse_args()
    try:
        out = run(args.stage_root, args.public_receipt)
        print(json.dumps({
            "status": out["status"],
            "max_cell_cpu_s": out["pilot_summary"]["max_smoke_cell_draw_cpu_s"],
            "mean_cell_cpu_s": out["pilot_summary"]["mean_smoke_cell_draw_cpu_s"],
            "projected_full_grid_cpu_hours": out["pilot_summary"]["projected_full_grid_cpu_hours"],
            "conservative_cpu_hours": out["pilot_summary"]["conservative_with_replay_tests_closeout_cpu_hours"],
            "receipt_sha256": r.sha256_file(args.public_receipt),
        }, indent=2))
    except Exception:
        log = r.write_versioned_log(args.stage_root / "logs_v1", "a2s3r_runtime_pilot_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": log.name}))
        raise


if __name__ == "__main__":
    main()
