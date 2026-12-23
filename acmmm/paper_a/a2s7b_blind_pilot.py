"""A2-S7B blind timing pilot (no outcome metrics are computed or written)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from acmmm.paper_a import a2s7b_common as c
from acmmm.paper_a import a2s7b_core as core


def main() -> None:
    t0 = time.time()
    cfg = c.read_json(c.config_path())
    freeze = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S7B_PROTOCOL_FREEZE_RECEIPT.json")
    if freeze.get("status") != "A2S7B_PROTOCOL_FROZEN_BEFORE_OUTCOME_ANALYSIS" or not freeze.get("all_checks_passed"):
        raise RuntimeError("protocol not frozen")
    if c.sha_file(c.config_path()) != freeze["frozen_config_sha256"]:
        raise RuntimeError("frozen config hash mismatch")
    pilot = cfg["blind_pilot"]
    if not pilot.get("timing_only") or not pilot.get("outcome_metrics_not_computed_or_written"):
        raise RuntimeError("pilot must be blind timing-only")
    seed_base = int(pilot["seed_base"])
    draws_per = int(pilot["draws_per_condition_n"])
    lam_grid = [float(v) for v in cfg["finite_sample_design"]["models"]["lambda_grid"]]
    conditions = cfg["finite_sample_design"]["conditions"]
    n_grid = [int(v) for v in cfg["finite_sample_design"]["n_grid"]]
    pilot_copy = cfg["finite_sample_design"]["fixed_teacher_auxiliary_track"]["conditions"]
    fixed_dist_gt = {(float(x["distribution"]["a"]), float(x["distribution"]["b"]),
                      float(x["ground_truth"]["gamma"]), float(x["ground_truth"]["delta"]))
                     for x in pilot_copy}
    fixed_w = np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    total_draws = 0
    cpu0 = c.process_cpu_seconds()
    for ci, cond in enumerate(conditions):
        dist = cond["distribution"]; gt = cond["ground_truth"]
        a = float(dist["a"]); b = float(dist["b"])
        for n in n_grid:
            for di in range(draws_per):
                rng = np.random.default_rng([seed_base, ci, n, di])
                x, z = core.sample_features(rng, n, a, b)
                y = core.sample_labels(rng, x, z, gt)
                fit_a = core.fit_with_tuning(x, z, y, "additive", lam_grid)
                fit_b = core.fit_with_tuning(x, z, y, "bilinear", lam_grid)
                # Time training-projection computation path without computing any outcome metrics.
                _ = core.training_projections_bilinear(fit_b["w"], x, z, a, b, gt)
                key = (a, b, float(gt["gamma"]), float(gt.get("delta", 0.0)))
                if key in fixed_dist_gt:
                    _ = core.training_projections_bilinear(fixed_w, x, z, a, b, gt)
                total_draws += 1
    wall = float(time.time() - t0)
    cpu = float(c.process_cpu_seconds() - cpu0)
    measured_s = max(wall, cpu)
    projected_500 = measured_s * (500.0 / float(draws_per)) * 1.10
    projected_hours = projected_500 / 3600.0
    feasible = bool(projected_hours <= 6.0)
    receipt: dict[str, Any] = {
        "schema_version": "paper_a_a2s7b_blind_pilot_receipt_v1",
        "status": "A2S7B_BLIND_PILOT_COMPLETED" if feasible else "A2S7B_BLIND_PILOT_INFEASIBLE",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "protocol_config_sha256": freeze["frozen_config_sha256"],
        "pilot_seed_base": seed_base,
        "condition_count": len(conditions), "n_grid": n_grid,
        "draws_per_condition_n": draws_per, "total_pilot_draws": total_draws,
        "timing_only": True, "outcome_metrics_computed_or_written": False,
        "pilot_wall_s": wall, "pilot_cpu_s": cpu,
        "conservative_measured_s": measured_s,
        "projected_cpu_seconds_for_500_repetitions": float(projected_500),
        "projected_cpu_hours_for_500_repetitions": float(projected_hours),
        "feasibility_threshold_cpu_hours": 6.0,
        "feasible_500_repetitions": feasible,
        "timing": {"pilot_script_cpu_s": c.process_cpu_seconds(), "pilot_script_wall_s": float(time.time() - t0)},
        "stop_boundary": cfg["stop_boundary"],
    }
    out = c.PUBLIC_RECEIPT_DIR / "A2S7B_BLIND_PILOT_RECEIPT.json"
    c.write_json(out, receipt)
    print({"status": receipt["status"], "total_pilot_draws": total_draws,
           "pilot_cpu_s": cpu, "projected_cpu_hours_500": projected_hours,
           "feasible": feasible, "receipt_sha256": c.sha_file(out)})


if __name__ == "__main__":
    main()
