"""A2-S4 bounded pre-score runtime/memory pilot on synthetic smoke inputs.

Measures full nested-CV pipeline cost for 4 synthetic smoke cells (d={8,32} x
budget=256 x K={2,10}) with matched-search sensitivity included, then applies
the frozen projection rule to select FULL or REDUCED design before scoring.
No scoring distributions/outcomes are touched.

The four independent synthetic smoke cells may execute in parallel worker
processes; each cell's CPU cost is measured with process_time inside its worker
so the frozen projection uses per-cell CPU seconds independent of host load.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2s4_common as c  # noqa: E402
from acmmm.paper_a import a2s4_models as m  # noqa: E402
from acmmm.paper_a import a2s4_pipeline as p  # noqa: E402


def _synthetic_cell(d: int, budget: int, K: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    ntr, nval, nev = int(budget), 64, 64

    def mk(n: int) -> dict[str, np.ndarray]:
        z1 = rng.standard_normal((n, d)); z2 = rng.standard_normal((n, d))
        return p.build_design(d, z1, z2)

    folds = [{"train": mk(ntr), "val": mk(nval), "n_train": ntr, "n_val": nval} for _ in range(c.CV_FOLDS)]
    outer = {"train": mk(ntr), "eval": mk(nev), "n_train": ntr, "n_eval": nev}
    dp = {"folds": folds, "outer": outer, "dim": int(d), "budget": int(ntr)}
    ytr = rng.integers(0, K, ntr); yev = rng.integers(0, K, nev)
    yfo = [rng.integers(0, K, ntr) for _ in range(c.CV_FOLDS)]
    yfv = [rng.integers(0, K, nval) for _ in range(c.CV_FOLDS)]
    return {"design": dp, "ytr": ytr, "yev": yev, "yfo": yfo, "yfv": yfv}


def _run_smoke_cell(task: tuple[int, dict[str, Any], int]) -> dict[str, Any]:
    ci, cell, cell_seed = task
    d = int(cell["dim"]); budget = int(cell["budget"]); K = int(cell["K"])
    data = _synthetic_cell(d, budget, K, int(cell_seed))
    stats = m._new_stats(); fallback_records: list[dict[str, Any]] = []
    tc0 = time.process_time_ns(); tw0 = time.perf_counter_ns()
    out = p.evaluate_condition(
        data["design"], "share" if K == 10 else "synergy",
        data["ytr"], data["yev"], data["yfo"], data["yfv"],
        base_context={"generation_seed": 0, "task": "synthetic", "dim": d, "budget": budget},
        stats=stats, fallback_records=fallback_records, include_matched_search=True,
    )
    tc1 = time.process_time_ns(); tw1 = time.perf_counter_ns()
    cpu = (tc1 - tc0) / 1e9; wall = (tw1 - tw0) / 1e9
    return {
        "cell_index": int(ci), "dim": d, "budget": budget, "K": K, "smoke_seed": int(cell_seed),
        "task_type": cell["task_type"], "total_draw_cpu_s": float(cpu), "total_draw_wall_s": float(wall),
        "n_fits": int(stats["n_fits"]), "max_grad_inf": float(stats["max_grad_inf"]),
        "single_class_fallbacks": int(stats["single_class_fallbacks"]),
        "solver_fallbacks": int(stats["solver_fallbacks"]),
        "rank_init_svd_chosen": int(stats.get("rank_init_svd_chosen", 0)),
        "rank_init_random_chosen": int(stats.get("rank_init_random_chosen", 0)),
        "fallback_records_count": len(fallback_records),
        "selection_C_inf": bool(out["selection"]["C"]["is_infinity_fallback"]),
        "models_present": sorted(out["models"].keys()),
        "cell_max_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
    }


def run(stage: Path, public_receipt: Path) -> dict[str, Any]:
    t0 = time.time()
    c.require_scope(stage)
    historical = c.verify_historical()
    cfg_path = WORKTREE / "acmmm/paper_a/A2S4_FROZEN_EXPERIMENT_CONFIG.json"
    freeze_path = c.PUBLIC_RECEIPT_DIR / "A2S4_PROTOCOL_FREEZE_RECEIPT.json"
    t1_path = c.PUBLIC_RECEIPT_DIR / "A2S4_TASK1_FIDELITY_RECEIPT.json"
    t2_path = c.PUBLIC_RECEIPT_DIR / "A2S4_TASK2_VERIFICATION_RECEIPT.json"
    for pth in (cfg_path, freeze_path, t1_path, t2_path):
        if not pth.is_file():
            raise FileNotFoundError(f"Required frozen/verification artifact missing: {pth.name}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    t1 = json.loads(t1_path.read_text(encoding="utf-8")); t2 = json.loads(t2_path.read_text(encoding="utf-8"))
    if freeze.get("status") != "A2S4_TASK2_PROTOCOL_FROZEN_BEFORE_PILOT_AND_EVALUATION" or not freeze.get("all_validation_checks_passed"):
        raise ValueError("Freeze receipt invalid")
    if freeze.get("public_config_sha256") != c.sha256_file(cfg_path) or c.canonical_sha(cfg) != freeze.get("config_canonical_sha256"):
        raise ValueError("Frozen config hash mismatch")
    if t1.get("status") != "A2S4_TASK1_OFFICIAL_BENCHMARK_FIDELITY_VERIFIED" or not t1.get("all_checks_passed"):
        raise ValueError("Task1 fidelity not passed")
    if t2.get("status") != "A2S4_TASK2_MODELS_SELECTION_VERIFIED_BEFORE_FREEZE" or not t2.get("all_checks_passed"):
        raise ValueError("Task2 verification not passed")
    if cfg.get("task1_fidelity_receipt_sha256") != c.sha256_file(t1_path) or cfg.get("task2_verification_receipt_sha256") != c.sha256_file(t2_path):
        raise ValueError("Verification receipt hash mismatch with frozen config")
    smoke_cfg = cfg["task3_prospective_experiment"]["design_selection_rule"]["pilot_smoke_cells"]
    base_seed = int(cfg["task3_prospective_experiment"]["runtime_pilot"]["smoke_seed_base"])
    tasks = []
    for ci, cell in enumerate(smoke_cfg):
        d = int(cell["dim"]); K = int(cell["K"])
        tasks.append((ci, dict(cell), base_seed + 1000 * ci + 10 * d + K))
    with ProcessPoolExecutor(max_workers=min(4, len(tasks))) as ex:
        records = list(ex.map(_run_smoke_cell, tasks))
    records.sort(key=lambda r: int(r["cell_index"]))
    measured: dict[tuple[int, int, int], float] = {
        (int(r["dim"]), int(r["budget"]), int(r["K"])): float(r["total_draw_cpu_s"]) for r in records
    }
    if set(measured.keys()) != {(d, 256, k) for d in (8, 32) for k in (2, 10)}:
        raise RuntimeError(f"Pilot smoke cells incomplete: {sorted(measured.keys())}")

    def cost_est(d: int, budget: int, K: int) -> float:
        return float(measured[(d, 256, K)] * (float(budget) / 256.0) * 1.15)

    def design_experiment_cpu(design: dict[str, Any]) -> float:
        tot = 0.0
        for _seed in design["generation_seeds"]:
            for task in design["tasks"]:
                K = 2 if task == "synergy" else 10
                for d in design["dims"]:
                    for b in design["budgets"]:
                        tot += cost_est(int(d), int(b), int(K))
        return float(tot)

    exp_cpu_full = design_experiment_cpu(c.FULL_DESIGN)
    exp_cpu_reduced = design_experiment_cpu(c.REDUCED_DESIGN)
    prior_cpu_hours = 0.0
    for rec in (t1, t2):
        cpu_self = float(rec.get("resource_summary", {}).get("cpu_seconds_self", 0.0))
        prior_cpu_hours += cpu_self / 3600.0
    ru_self = resource.getrusage(resource.RUSAGE_SELF)
    ru_child = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_self = float(ru_self.ru_utime + ru_self.ru_stime)
    cpu_children = float(ru_child.ru_utime + ru_child.ru_stime)
    pilot_cpu_total = float(cpu_self + cpu_children)
    pilot_cpu_hours = pilot_cpu_total / 3600.0
    overhead_hours = 0.5  # tests/closeout conservative allocation

    def total_projected_hours(exp_cpu_s: float) -> float:
        return float(prior_cpu_hours + pilot_cpu_hours + exp_cpu_s / 3600.0 + 1.25 * exp_cpu_s / 3600.0 + overhead_hours)

    proj_full = total_projected_hours(exp_cpu_full)
    proj_reduced = total_projected_hours(exp_cpu_reduced)
    threshold = float(cfg["task3_prospective_experiment"]["design_selection_rule"]["full_selected_if_total_projected_cpu_hours_le"])
    selected_design = "FULL" if proj_full <= threshold else "REDUCED"
    selected_proj = proj_full if selected_design == "FULL" else proj_reduced
    if selected_proj > c.CPU_CAP_HOURS:
        raise RuntimeError(f"Selected design {selected_design} projected CPU {selected_proj:.3f}h exceeds 24h cap")
    wall = time.time() - t0
    resource_summary = {
        "cpu_seconds_self": pilot_cpu_total,
        "cpu_seconds_parent_self_only": cpu_self,
        "cpu_seconds_children": cpu_children,
        "wall_seconds": wall,
        "gpu_hours": 0.0,
        "cells_parallel_workers": min(4, len(tasks)),
    }
    private = {
        "schema_version": "paper_a_a2s4_runtime_pilot_private_v1",
        "status": "A2S4_TASK3_RUNTIME_PILOT_COMPLETED",
        "date": "2026-12-22",
        "synthetic_smoke_only": True,
        "no_scoring_outcomes_used": True,
        "selected_design": selected_design,
        "projected_total_cpu_hours_full": proj_full,
        "projected_total_cpu_hours_reduced": proj_reduced,
        "selected_projected_total_cpu_hours": selected_proj,
        "prior_task1_task2_cpu_hours": prior_cpu_hours,
        "pilot_cpu_hours": pilot_cpu_hours,
        "experiment_cpu_estimate_hours_full": exp_cpu_full / 3600.0,
        "experiment_cpu_estimate_hours_reduced": exp_cpu_reduced / 3600.0,
        "records": records,
        "frozen_config_sha256": c.sha256_file(cfg_path),
        "record_count": len(records),
        "projected_storage_bytes": 1_000_000_000,
        "storage_cap_bytes": c.STORAGE_CAP_BYTES,
        "cpu_cap_hours": c.CPU_CAP_HOURS,
        "gpu_hours": 0.0,
        "cpu_seconds_process_self": cpu_self,
        "cpu_seconds_children": cpu_children,
        "cpu_seconds_total": pilot_cpu_total,
        "wall_seconds": wall,
        "max_rss_kib": int(ru_self.ru_maxrss),
        "max_smoke_cell_rss_kib": int(max(int(r.get("cell_max_rss_kib", 0)) for r in records)),
        "cells_executed_in_parallel_measurement_note": "Four independent synthetic smoke cells run in separate worker processes; each cell CPU cost measured by process_time inside its worker; projection uses per-cell CPU, not wall.",
    }
    priv_path = Path(stage) / "runtime_pilot_v1/runtime_pilot_private_v1.json"
    if priv_path.exists() or public_receipt.exists():
        raise FileExistsError("Refusing to overwrite runtime pilot outputs")
    c.write_json(priv_path, private)
    public = {
        "schema_version": "paper_a_a2s4_runtime_pilot_receipt_v1",
        "status": "A2S4_TASK3_RUNTIME_PILOT_COMPLETED",
        "date": "2026-12-22",
        "synthetic_smoke_only": True,
        "no_scoring_outcomes_used": True,
        "selected_design": selected_design,
        "projected_total_cpu_hours_full": proj_full,
        "projected_total_cpu_hours_reduced": proj_reduced,
        "selected_projected_total_cpu_hours": selected_proj,
        "prior_task1_task2_cpu_hours": prior_cpu_hours,
        "pilot_cpu_hours": pilot_cpu_hours,
        "experiment_cpu_estimate_hours_full": exp_cpu_full / 3600.0,
        "experiment_cpu_estimate_hours_reduced": exp_cpu_reduced / 3600.0,
        "pilot_summary": {
            "smoke_cells": smoke_cfg,
            "records": records,
            "condition_cost_estimate_formula": "measured_pilot_cpu(d,256,K) * (budget/256) * 1.15",
            "projection_rule": "prior_task1_task2_cpu + pilot_cpu + experiment_est + 1.25*experiment_est + 0.5h tests/closeout; FULL iff <=20.0h else REDUCED",
            "selected_design": selected_design,
            "selected_projected_total_cpu_hours": selected_proj,
            "within_24h_cap": bool(selected_proj <= c.CPU_CAP_HOURS),
            "projected_storage_bytes": 1_000_000_000,
            "within_5gib_storage_cap": bool(1_000_000_000 < c.STORAGE_CAP_BYTES),
        },
        "frozen_config_sha256": c.sha256_file(cfg_path),
        "protocol_freeze_receipt_sha256": c.sha256_file(freeze_path),
        "task1_fidelity_receipt_sha256": c.sha256_file(t1_path),
        "task2_verification_receipt_sha256": c.sha256_file(t2_path),
        "historical_status_preserved": {"a2s3r_classification": "REGULARIZATION_DEPENDENT", "a2s3r_status": "A2_S3R_COMPLETE_VERIFIED_STOP_AFTER_A2S3R"},
        "resource_summary": resource_summary,
        "private_results_file_sha256": c.sha256_file(priv_path),
        "stop_boundary": "STOP after A2-S4; no A2-S5, external real data, backbone retraining, CoMM pretraining, LSMI, confirmation, selector revival or historical protocol modification.",
    }
    c.write_json(public_receipt, public)
    c.write_versioned_log(Path(stage) / "logs_v1", "a2s4_runtime_pilot_formal_run", json.dumps({
        "status": public["status"], "selected_design": selected_design,
        "projected_full_h": proj_full, "projected_reduced_h": proj_reduced,
        "selected_projected_h": selected_proj, "cpu_seconds": pilot_cpu_total,
        "wall_seconds": wall, "receipt_sha256": c.sha256_file(public_receipt),
    }, indent=2))
    return public


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=c.STAGE_ROOT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=c.PUBLIC_RECEIPT_DIR / "A2S4_RUNTIME_PILOT_RECEIPT.json")
    args = parser.parse_args()
    try:
        out = run(args.stage_root, args.public_receipt)
        print(json.dumps({"status": out["status"], "selected_design": out["selected_design"],
                          "projected_full_h": out["projected_total_cpu_hours_full"],
                          "projected_reduced_h": out["projected_total_cpu_hours_reduced"],
                          "selected_projected_h": out["selected_projected_total_cpu_hours"],
                          "receipt_sha256": c.sha256_file(args.public_receipt)}, indent=2))
    except Exception:
        log = c.write_versioned_log(Path(args.stage_root) / "logs_v1", "a2s4_runtime_pilot_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": log.name}))
        raise


if __name__ == "__main__":
    main()
