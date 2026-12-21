"""A2-S3 Task 3 bounded runtime pilot on separate synthetic smoke inputs.

Runs the full fixed-lambda + tuned 3-fold CV + refit + evaluation pipeline on
three frozen smoke cells using independent synthetic Gaussian features/labels
(never scoring distributions/outcomes), measures resource use, and checks
feasibility against frozen caps before substantive scoring.
"""

from __future__ import annotations

import argparse
import json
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
from acmmm.paper_a import a2s3_common as c3  # noqa: E402


def _smoke_loss(X: np.ndarray, y: np.ndarray, fit: dict[str, Any]) -> float:
    eta = fit["intercept"] + X @ fit["coef"]
    return float(np.mean(np.logaddexp(0.0, eta) - y * eta))


def run(stage: Path, public_receipt: Path) -> dict[str, Any]:
    t0 = time.time()
    c3.require_scope(stage)
    historical = c3.verify_preserved()
    cfg_path = WORKTREE / "acmmm/paper_a/A2S3_FROZEN_EXPERIMENT_CONFIG.json"
    freeze_path = c3.PUBLIC_RECEIPT_DIR / "A2S3_PROTOCOL_FREEZE_RECEIPT.json"
    learner_path = c3.PUBLIC_RECEIPT_DIR / "A2S3_LEARNER_VERIFICATION_RECEIPT.json"
    for p in (cfg_path, freeze_path, learner_path):
        if not p.is_file():
            raise FileNotFoundError(f"Required frozen artifact missing: {p.name}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    learner = json.loads(learner_path.read_text(encoding="utf-8"))
    if freeze.get("status") != "A2S3_TASK2_PROTOCOL_FROZEN_BEFORE_SUBSTANTIVE_SCORING" or not freeze.get("all_validation_checks_passed"):
        raise ValueError("Protocol freeze receipt invalid")
    if freeze.get("public_config_sha256") != c3.sha256_file(cfg_path) or c3.canonical_sha(cfg) != freeze.get("config_canonical_sha256"):
        raise ValueError("Frozen config hash mismatch")
    if learner.get("status") != "A2S3_TASK2_LEARNERS_VERIFIED_BEFORE_SCORING" or not learner.get("all_checks_passed"):
        raise ValueError("Learner verification not passed before runtime pilot")
    if learner.get("frozen_config_sha256") != c3.sha256_file(cfg_path):
        raise ValueError("Learner verification config hash mismatch")
    pilot_cfg = cfg["task3_prospective_experiment"]["runtime_pilot"]
    cells = pilot_cfg["smoke_cells"]
    if len(cells) != 3:
        raise ValueError("Frozen pilot cell count mismatch")
    records = []
    max_cell_cpu = 0.0
    max_cell_wall = 0.0
    for ci, cell in enumerate(cells):
        d = int(cell["d"]); n = int(cell["n"])
        seed = int(c3.PILOT_SEED_BASE) + 1000 * ci + d
        rng = np.random.default_rng(seed)
        tc0 = time.process_time_ns(); tw0 = time.perf_counter_ns()
        z1 = rng.standard_normal((n, d))
        z2 = rng.standard_normal((n, d))
        y = rng.integers(0, 2, size=n).astype(np.int64)
        xe1 = rng.standard_normal((c3.N_EVAL, d))
        xe2 = rng.standard_normal((c3.N_EVAL, d))
        ye = rng.integers(0, 2, size=c3.N_EVAL).astype(np.int64)
        tc0 = time.process_time_ns(); tw0 = time.perf_counter_ns()
        XA = c3.build_slope_design(z1, z2, "A"); XB = c3.build_slope_design(z1, z2, "B")
        EA = c3.build_slope_design(xe1, xe2, "A"); EB = c3.build_slope_design(xe1, xe2, "B")
        fold = c3.stratified_fold_ids(y, rng, 3)
        t_build_end_c = time.process_time_ns(); t_build_end_w = time.perf_counter_ns()
        stats: dict[str, Any] = {}
        fA = c3.fit_logistic(XA, y, c3.PRIMARY_LAMBDA, stats)
        fB = c3.fit_logistic(XB, y, c3.PRIMARY_LAMBDA, stats)
        t_fixed_c = time.process_time_ns(); t_fixed_w = time.perf_counter_ns()
        selA = c3.select_lambda_cv(XA, y, fold, c3.LAM_GRID, stats)
        selB = c3.select_lambda_cv(XB, y, fold, c3.LAM_GRID, stats)
        tfA = c3.fit_logistic(XA, y, selA["selected_lambda"], stats)
        tfB = c3.fit_logistic(XB, y, selB["selected_lambda"], stats)
        t_tuned_c = time.process_time_ns(); t_tuned_w = time.perf_counter_ns()
        erA = _smoke_loss(EA, ye, fA); erB = _smoke_loss(EB, ye, fB)
        etA = _smoke_loss(EA, ye, tfA); etB = _smoke_loss(EB, ye, tfB)
        t_eval_c = time.process_time_ns(); t_eval_w = time.perf_counter_ns()
        rec = {
            "d": d, "n": n, "smoke_seed": seed, "n_eval": c3.N_EVAL,
            "build_cpu_s": float((t_build_end_c - tc0) / 1e9),
            "fixed_cpu_s": float((t_fixed_c - t_build_end_c) / 1e9),
            "tuned_cv_and_refit_cpu_s": float((t_tuned_c - t_fixed_c) / 1e9),
            "eval_cpu_s": float((t_eval_c - t_tuned_c) / 1e9),
            "total_draw_cpu_s": float((t_eval_c - tc0) / 1e9),
            "total_draw_wall_s": float((t_eval_w - tw0) / 1e9),
            "n_fits_total": int(stats.get("n_fits", 0)),
            "max_grad_inf": float(stats.get("max_grad_inf", 0.0)),
            "max_iterations": int(stats.get("max_iterations", 0)),
            "selected_lambda_A": selA["selected_lambda"], "selected_lambda_B": selB["selected_lambda"],
            "smoke_risks": {"fixed_A": erA, "fixed_B": erB, "tuned_A": etA, "tuned_B": etB},
        }
        records.append(rec)
        max_cell_cpu = max(max_cell_cpu, rec["total_draw_cpu_s"])
        max_cell_wall = max(max_cell_wall, rec["total_draw_wall_s"])
    total_draws = int(cfg["task3_prospective_experiment"]["total_scored_draws"])
    worst_case_full_grid_cpu_s = float(total_draws * max_cell_cpu)
    conservative_with_replay_tests_cpu_s = float(worst_case_full_grid_cpu_s * 3.0 + 1200.0)
    # Storage projection is a conservative bound: private summary arrays + rotation results ~ under 200 MB.
    projected_storage_bytes = 200_000_000
    caps = cfg["resource_scope"]
    feasible = bool(
        conservative_with_replay_tests_cpu_s / 3600.0 < float(caps["cpu_core_hours_max"])
        and projected_storage_bytes < int(caps["new_storage_bytes_max"])
        and records[0]["n_fits_total"] == 28 and all(r["n_fits_total"] == 28 for r in records)
        and all(r["max_grad_inf"] <= c3.GRAD_VALID_TOL for r in records)
    )
    if not feasible:
        raise RuntimeError("Runtime pilot feasibility gate failed; stop before formal scoring")
    private = {
        "schema_version": "paper_a_a2s3_runtime_pilot_private_v1",
        "status": "A2S3_TASK3_RUNTIME_PILOT_FEASIBLE",
        "synthetic_only": True,
        "smoke_inputs_are_separate_from_scoring_distributions": True,
        "frozen_config_sha256": c3.sha256_file(cfg_path),
        "learner_verification_receipt_sha256": c3.sha256_file(learner_path),
        "records": records,
        "max_smoke_cell_draw_cpu_s": max_cell_cpu,
        "max_smoke_cell_draw_wall_s": max_cell_wall,
        "worst_case_full_grid_cpu_s": worst_case_full_grid_cpu_s,
        "conservative_with_replay_tests_closeout_cpu_s": conservative_with_replay_tests_cpu_s,
        "projected_storage_bytes": projected_storage_bytes,
        "cpu_cap_hours": float(caps["cpu_core_hours_max"]),
        "storage_cap_bytes": int(caps["new_storage_bytes_max"]),
        "gpu_hours": 0.0,
        "cpu_seconds_process_self": float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime),
        "wall_seconds": float(time.time() - t0),
    }
    priv_path = stage / "runtime_pilot_v1/runtime_pilot_private_v1.json"
    priv_path.parent.mkdir(parents=True, exist_ok=True)
    if priv_path.exists():
        raise FileExistsError("Refusing to overwrite runtime pilot private result")
    c3.write_json(priv_path, private)
    public = {
        "schema_version": "paper_a_a2s3_runtime_pilot_receipt_v1",
        "status": "A2S3_TASK3_RUNTIME_PILOT_FEASIBLE",
        "date": "2026-12-20",
        "synthetic_only": True,
        "smoke_inputs_are_separate_from_scoring_distributions": True,
        "no_scoring_outcomes_generated_or_used": True,
        "frozen_config_sha256": c3.sha256_file(cfg_path),
        "protocol_freeze_receipt_sha256": c3.sha256_file(freeze_path),
        "learner_verification_receipt_sha256": c3.sha256_file(learner_path),
        "starting_head": c3.EXPECTED_START_HEAD,
        "scope_preflight_sha256": c3.EXPECTED_SCOPE_SHA,
        "historical_status_preserved": {
            "gate_i": "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET", "gate_d_scientifically_established": False,
            "a2l_final_classification": "NOT_QUALIFIED", "a2m_classification": "PARTIALLY_READY",
            "a2h_classification": "PARTIALLY_READY", "a2s1_status": "A2_S1_COMPLETE_VERIFIED_STOP_AFTER_A2S1",
            "a2s2_status": "A2_S2_COMPLETE_VERIFIED_STOP_AFTER_A2S2", "a2s2_decision": "SCREENING_DOES_NOT_PROGRESS",
            "preserved_receipt_hashes": historical,
        },
        "pilot_summary": {
            "smoke_cells": cells,
            "records": records,
            "max_smoke_cell_draw_cpu_s": max_cell_cpu,
            "max_smoke_cell_draw_wall_s": max_cell_wall,
            "total_scored_draws_frozen": total_draws,
            "worst_case_full_grid_cpu_s": worst_case_full_grid_cpu_s,
            "worst_case_full_grid_cpu_hours": worst_case_full_grid_cpu_s / 3600.0,
            "conservative_with_replay_tests_closeout_cpu_hours": conservative_with_replay_tests_cpu_s / 3600.0,
            "cpu_cap_hours": float(caps["cpu_core_hours_max"]),
            "projected_storage_bytes": projected_storage_bytes,
            "storage_cap_bytes": int(caps["new_storage_bytes_max"]),
            "within_resource_caps": True,
        },
        "resource_summary": {"cpu_seconds_self": private["cpu_seconds_process_self"], "wall_seconds": private["wall_seconds"], "gpu_hours": 0.0},
        "private_results_file_sha256": c3.sha256_file(priv_path),
        "stop_boundary": "STOP after A2-S3; no A2-S4, real data, checkpoints, packages, GPU training, LSMI, confirmation, selector development or historical protocol modification.",
    }
    if public_receipt.exists():
        raise FileExistsError("Refusing to overwrite public runtime pilot receipt")
    c3.write_json(public_receipt, public)
    c3.write_versioned_log(stage / "logs_v1", "a2s3_runtime_pilot_formal_run", json.dumps({
        "status": public["status"], "max_cell_cpu_s": max_cell_cpu,
        "conservative_cpu_hours": conservative_with_replay_tests_cpu_s / 3600.0,
        "cpu_seconds_self": private["cpu_seconds_process_self"], "wall_seconds": private["wall_seconds"],
        "receipt_sha256": c3.sha256_file(public_receipt),
    }, indent=2))
    return public


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=c3.STAGE_ROOT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=c3.PUBLIC_RECEIPT_DIR / "A2S3_RUNTIME_PILOT_RECEIPT.json")
    args = parser.parse_args()
    try:
        out = run(args.stage_root, args.public_receipt)
        print(json.dumps({"status": out["status"], "max_cell_cpu_s": out["pilot_summary"]["max_smoke_cell_draw_cpu_s"], "conservative_cpu_hours": out["pilot_summary"]["conservative_with_replay_tests_closeout_cpu_hours"], "receipt_sha256": c3.sha256_file(args.public_receipt)}, indent=2))
    except Exception:
        log = c3.write_versioned_log(args.stage_root / "logs_v1", "a2s3_runtime_pilot_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": log.name}))
        raise


if __name__ == "__main__":
    main()
