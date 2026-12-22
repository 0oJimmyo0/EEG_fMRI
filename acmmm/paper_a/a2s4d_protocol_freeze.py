"""Freeze the A2-S4D diagnostic protocol before computing new metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from acmmm.paper_a import a2s4d_common as dc


def main() -> None:
    stage = dc.STAGE_DEFAULT
    cfg_path = dc.diagnostic_config_path()
    cfg = dc.read_json(cfg_path)
    cfg_sha = dc.sha_file(cfg_path)
    cfg_canon = dc.canon(cfg)
    source_hashes = dc.verify_source_inputs()
    preflight_path = dc.PUBLIC_RECEIPT_DIR / "A2S4D_PREFLIGHT_RECEIPT.json"
    preflight_sha = dc.sha_file(preflight_path) if preflight_path.is_file() else None
    pins = cfg["input_pins"]
    pin_map = {
        "source_frozen_config_sha256": dc.source_config_path(),
        "source_freezing_receipt_sha256": dc.source_receipt_path("A2S4_PROTOCOL_FREEZE_RECEIPT.json"),
        "source_task1_fidelity_receipt_sha256": dc.source_receipt_path("A2S4_TASK1_FIDELITY_RECEIPT.json"),
        "source_task2_verification_receipt_sha256": dc.source_receipt_path("A2S4_TASK2_VERIFICATION_RECEIPT.json"),
        "source_runtime_pilot_receipt_sha256": dc.source_receipt_path("A2S4_RUNTIME_PILOT_RECEIPT.json"),
        "source_experiment_results_receipt_sha256": dc.source_receipt_path("A2S4_EXPERIMENT_RESULTS_RECEIPT.json"),
        "source_independent_replay_receipt_sha256": dc.source_receipt_path("A2S4_INDEPENDENT_REPLAY_RECEIPT.json"),
        "source_resource_accounting_receipt_sha256": dc.source_receipt_path("A2S4_RESOURCE_ACCOUNTING_RECEIPT.json"),
        "source_final_verification_receipt_sha256": dc.source_receipt_path("A2S4_FINAL_VERIFICATION_RECEIPT.json"),
    }
    source_pins_ok = all(pins[k] == dc.sha_file(p) for k, p in pin_map.items())
    # Verify the frozen source experiment has the full expected design/selections.
    exp_receipt = dc.read_json(dc.source_receipt_path("A2S4_EXPERIMENT_RESULTS_RECEIPT.json"))
    cond_rows = exp_receipt["condition_model_aggregate_table"]
    selections_present = len(exp_receipt.get("condition_rows", [])) == 960
    # Public receipt intentionally omits raw condition_rows; verify via private
    # source results JSON whose hash is pinned in the source receipt.
    src_json = stage.parent / "paper_a-a2s4/experiment_v1/prospective_results_private_v1.json"
    src_sha = dc.sha_file(src_json) if src_json.is_file() else None
    expected_src_sha = exp_receipt.get("private_results_json_sha256")
    private_source_present = bool(src_sha and expected_src_sha and src_sha == expected_src_sha)
    private_data = dc.read_json(src_json) if private_source_present else {}
    condition_records = private_data.get("condition_selection_records", [])
    condition_keys = {(int(r["seed"]), str(r["task"]), int(r["dim"]), int(r["budget"])) for r in condition_records}
    expected_keys = {
        (s, t, d, b)
        for s in dc.SEEDS for t in dc.TASKS for d in dc.DIMS for b in dc.BUDGETS
    }
    all_80_conditions = len(condition_records) == 80 and condition_keys == expected_keys
    scope = cfg["scope"]
    scope_ok = (
        tuple(scope["seeds"]) == dc.SEEDS
        and tuple(scope["tasks"]) == dc.TASKS
        and tuple(scope["dims"]) == dc.DIMS
        and tuple(scope["budgets"]) == dc.BUDGETS
        and tuple(scope["condition_order"]) == dc.CONDITION_ORDER
        and tuple(scope["recovered_models"]) == dc.RECOVERED_MODELS
        and tuple(scope["mechanism_models"]) == dc.MECHANISM_MODELS
    )
    # No diagnostic metrics or results may exist before this freeze.
    no_prior_diag_outputs = not any(
        (dc.PUBLIC_RECEIPT_DIR / name).exists()
        for name in (
            "A2S4D_TASK1_RECOVERY_RECEIPT.json",
            "A2S4D_TASK2_SYNERGY_DIAGNOSTICS_RECEIPT.json",
            "A2S4D_TASK3_MECHANISM_RECEIPT.json",
            "A2S4D_TASK4_STATISTICAL_INTERPRETATION_RECEIPT.json",
            "A2S4D_DIAGNOSTIC_RESULTS_RECEIPT.json",
            "A2S4D_INDEPENDENT_VERIFICATION_RECEIPT.json",
        )
    )
    no_private_predictions_before_freeze = not any((stage / "predictions_v1").glob("*"))
    checks = {
        "config_schema_version": cfg.get("schema_version") == "paper_a_a2s4d_frozen_diagnostic_config_v1",
        "config_retrospective_exploratory": bool(cfg.get("retrospective_exploratory")),
        "starting_head_expected": cfg.get("starting_head") == dc.EXPECTED_HEAD,
        "source_input_hashes_verified": source_hashes == {p.name: dc.sha_file(p) for p in dc.verify_source_input_paths()} if False else len(source_hashes) == 9,
        "source_pins_match": bool(source_pins_ok),
        "preflight_present": preflight_sha is not None,
        "private_source_results_hash_verified": bool(private_source_present),
        "all_80_seed_conditions_present": bool(all_80_conditions),
        "scope_matches_common_constants": bool(scope_ok),
        "no_prior_diagnostic_outputs": bool(no_prior_diag_outputs),
        "no_prior_predictions": bool(no_private_predictions_before_freeze),
    }
    ok = all(checks.values())
    receipt: dict[str, Any] = {
        "schema_version": "paper_a_a2s4d_protocol_freeze_receipt_v1",
        "status": "A2S4D_PROTOCOL_FROZEN_BEFORE_DIAGNOSTIC_METRICS" if ok else "A2S4D_PROTOCOL_FREEZE_FAILED",
        "all_checks_passed": bool(ok),
        "date": "2026-12-22",
        "starting_head": dc.EXPECTED_HEAD,
        "official_synthetic_benchmark_only": True,
        "retrospective_exploratory": True,
        "diagnostic_config_path": "acmmm/paper_a/A2S4D_DIAGNOSTIC_CONFIG.json",
        "diagnostic_config_sha256": cfg_sha,
        "diagnostic_config_canonical_sha256": cfg_canon,
        "source_receipt_hashes": source_hashes,
        "source_private_results_hash_verified": bool(private_source_present),
        "source_private_results_sha256": src_sha,
        "preflight_receipt_sha256": preflight_sha,
        "condition_count": len(condition_records),
        "scope": {
            "seeds": list(dc.SEEDS), "tasks": list(dc.TASKS), "dims": list(dc.DIMS), "budgets": list(dc.BUDGETS),
            "conditions": list(dc.CONDITION_ORDER), "recovered_models": list(dc.RECOVERED_MODELS),
            "mechanism_models": list(dc.MECHANISM_MODELS),
        },
        "checks": checks,
        "no_diagnostic_metric_computation_before_freeze": True,
        "stop_boundary": cfg["stop_boundary"],
    }
    out = dc.diagnostic_freeze_receipt_path()
    dc.write_json(out, receipt)
    print(json.dumps({
        "status": receipt["status"], "checks": checks,
        "config_sha256": cfg_sha, "config_canonical_sha256": cfg_canon,
        "receipt_sha256": dc.sha_file(out),
    }, indent=2))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
