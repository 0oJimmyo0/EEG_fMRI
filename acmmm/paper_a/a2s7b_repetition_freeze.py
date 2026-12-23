"""Freeze feasible finite-sample repetitions after blind timing pilot, before scoring."""

from __future__ import annotations

import time

from acmmm.paper_a import a2s7b_common as c


def main() -> None:
    t0 = time.time()
    cfg = c.read_json(c.config_path())
    pfreeze = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S7B_PROTOCOL_FREEZE_RECEIPT.json")
    pilot = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S7B_BLIND_PILOT_RECEIPT.json")
    if pfreeze.get("status") != "A2S7B_PROTOCOL_FROZEN_BEFORE_OUTCOME_ANALYSIS" or not pfreeze.get("all_checks_passed"):
        raise RuntimeError("protocol not frozen")
    if c.sha_file(c.config_path()) != pfreeze["frozen_config_sha256"]:
        raise RuntimeError("protocol config mismatch")
    if pilot.get("status") != "A2S7B_BLIND_PILOT_COMPLETED" or not pilot.get("feasible_500_repetitions"):
        raise RuntimeError("pilot did not establish feasibility for >=500 repetitions")
    if not pilot.get("timing_only") or pilot.get("outcome_metrics_computed_or_written"):
        raise RuntimeError("pilot was not blind timing-only")
    repetitions = int(cfg["finite_sample_design"]["planned_min_repetitions_per_condition_n"])
    if repetitions < 500:
        raise RuntimeError("repetitions below required target")
    receipt = {
        "schema_version": "paper_a_a2s7b_repetition_freeze_receipt_v1",
        "status": "A2S7B_REPETITIONS_FROZEN_BEFORE_SCORING",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "protocol_freeze_receipt_sha256": c.sha_file(c.PUBLIC_RECEIPT_DIR / "A2S7B_PROTOCOL_FREEZE_RECEIPT.json"),
        "protocol_config_sha256": pfreeze["frozen_config_sha256"],
        "blind_pilot_receipt_sha256": c.sha_file(c.PUBLIC_RECEIPT_DIR / "A2S7B_BLIND_PILOT_RECEIPT.json"),
        "repetitions_per_condition_n": repetitions,
        "n_grid": list(cfg["finite_sample_design"]["n_grid"]),
        "condition_count": len(cfg["finite_sample_design"]["conditions"]),
        "projected_cpu_hours_for_500": pilot["projected_cpu_hours_for_500_repetitions"],
        "feasibility_threshold_cpu_hours": 6.0,
        "scoring_outcomes_computed_before_freeze": False,
        "all_checks_passed": True,
        "timing": {"repetition_freeze_cpu_s": c.process_cpu_seconds(), "repetition_freeze_wall_s": float(time.time() - t0)},
        "stop_boundary": "STOP after A2-S7B; no A2-S7C or additional experiments.",
    }
    out = c.PUBLIC_RECEIPT_DIR / "A2S7B_REPETITION_FREEZE_RECEIPT.json"
    c.write_json(out, receipt)
    print({"status": receipt["status"], "repetitions": repetitions, "receipt_sha256": c.sha_file(out)})


if __name__ == "__main__":
    main()
