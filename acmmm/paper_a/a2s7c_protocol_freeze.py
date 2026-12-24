"""A2-S7C protocol freeze: validate frozen config and absence of outcomes before scoring."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from acmmm.paper_a import a2s7c_common as c
from acmmm.paper_a import a2s7c_models as M


def _dir_has_files(path: Path) -> bool:
    return path.exists() and any(p.is_file() for p in path.rglob("*"))


def main() -> None:
    t0 = time.time()
    P = c.PUBLIC_RECEIPT_DIR
    cfg_path = c.config_path()
    if not cfg_path.is_file():
        raise SystemExit("missing frozen config")
    cfg = c.read_json(cfg_path)
    stage = c.stage()
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}

    checks["schema_version_ok"] = cfg.get("schema_version") == "paper_a_a2s7c_frozen_experiment_config_v1"
    checks["starting_head_recorded"] = cfg.get("starting_head") == c.EXPECTED_HEAD
    checks["branch_recorded"] = cfg.get("branch") == c.BRANCH

    # Required receipt evidence before freeze
    req = {
        "preflight": P / "A2S7C_PREFLIGHT_RECEIPT.json",
        "math": P / "A2S7C_MATH_VERIFICATION_RECEIPT.json",
        "controls": P / "A2S7C_ARCHITECTURE_CONTROLS_RECEIPT.json",
        "pilot": P / "A2S7C_BLIND_PILOT_RECEIPT.json",
    }
    recs = {}
    for name, p in req.items():
        recs[name] = c.read_json(p) if p.is_file() else None
    inputs = cfg.get("input_pins", {})
    checks["preflight_passed"] = bool(recs["preflight"] and recs["preflight"].get("all_checks_passed") and
                                      recs["preflight"].get("status") == "A2S7C_PREFLIGHT_VERIFIED")
    checks["math_verified"] = bool(recs["math"] and recs["math"].get("all_checks_passed") and
                                   recs["math"].get("status") == "A2S7C_MATH_VERIFIED")
    checks["architecture_controls_passed"] = bool(recs["controls"] and recs["controls"].get("all_checks_passed") and
                                                  recs["controls"].get("status") == "A2S7C_ARCHITECTURE_CONTROLS_PASSED")
    checks["blind_pilot_passed"] = bool(recs["pilot"] and recs["pilot"].get("all_checks_passed") and
                                        recs["pilot"].get("status") == "A2S7C_BLIND_PILOT_COMPLETED")
    checks["input_pin_hashes_match_receipts"] = bool(
        inputs.get("preflight_receipt_sha256") == c.sha_file(req["preflight"]) and
        inputs.get("math_verification_receipt_sha256") == c.sha_file(req["math"]) and
        inputs.get("architecture_controls_receipt_sha256") == c.sha_file(req["controls"]) and
        inputs.get("blind_pilot_receipt_sha256") == c.sha_file(req["pilot"]))
    checks["historical_public_pins_match"] = all(
        c.sha_file(c.WORKTREE / "acmmm/paper_a" / rel) == exp
        for rel, exp in c.PINNED_HISTORICAL_PUBLIC.items())
    checks["official_reference_pins_match"] = all(
        c.sha_file(c.SOURCE_A2S6B_REFS / rel) == exp
        for rel, exp in c.PINNED_OFFICIAL_FILES.items())

    # Architecture specs embedded in config match deterministic constructor
    arch_specs = cfg.get("architectures", {}).get("architecture_specs", {})
    expected_specs = {f"d32_K{K}": M.choose_architecture_spec(32, K) for K in (2, 6, 10, 20)}
    checks["architecture_specs_match_constructor"] = bool(arch_specs == expected_specs)
    checks["all_encoder_widths_11"] = all(int(s["encoder_width"]) == 11 for s in arch_specs.values())
    checks["capacity_within_10pct"] = all(
        abs(float(v)) <= 0.10 + 1e-12 for s in arch_specs.values()
        for k, v in s["relative_param_deviation"].items() if k not in ("U1", "U2"))

    design = cfg.get("design", {})
    checks["design_fields_ok"] = bool(
        design.get("primary_dim") == 32 and
        design.get("tasks") == list(c.ALL_TASKS) and
        design.get("a2s5_outer_folds") == 5 and
        design.get("a2s5_budget_pct") == 100 and
        design.get("comm_budget_pairs") == 1024 and
        design.get("comm_generation_seeds") == list(c.COMM_GENERATION_SEEDS) and
        design.get("init_seeds") == list(c.INIT_SEEDS) and
        design.get("inner_folds") == 3)
    checks["projections_defined"] = set(cfg.get("projections", {}).keys()) >= set(c.PROJECTIONS)
    checks["estimands_defined"] = set(cfg.get("estimands_and_inference", {}).get("families", {}).keys()) >= {
        "primary_simultaneous_disagreement_M192",
        "primary_projection_retraining_gap_M96",
        "d4_gap_contrasts_M72",
        "kl_components_M192",
        "teacher_quality_strata_exploratory_M384",
    }
    checks["teacher_quality_rule_defined"] = "competitive" in cfg.get("teacher_quality", {}) and \
        "unstable" in cfg.get("teacher_quality", {})
    checks["resource_caps_match"] = cfg.get("resource_caps") == c.RESOURCE_CAPS
    checks["prohibitions_recorded"] = len(cfg.get("prohibitions", [])) >= 5
    checks["stop_boundary_recorded"] = "STOP after A2-S7C" in str(cfg.get("stop_boundary", ""))

    # No learning/projection outcomes existing before freeze
    no_outcomes = not any([
        _dir_has_files(stage / "models_v1"),
        _dir_has_files(stage / "experiments_v1"),
        _dir_has_files(stage / "projection_cases_v1"),
        _dir_has_files(stage / "projection_meta_v1"),
        (P / "A2S7C_ARCHITECTURE_TRAINING_RECEIPT.json").exists(),
        (P / "A2S7C_PROJECTION_COMPUTATION_RECEIPT.json").exists(),
        (P / "A2S7C_STATISTICAL_RESULTS_RECEIPT.json").exists(),
    ])
    checks["no_training_or_projection_outcomes_before_freeze"] = bool(no_outcomes)
    checks["pilot_projected_within_caps"] = bool(
        recs["pilot"] and recs["pilot"]["projected_worst_case_gpu_hours"] <= c.RESOURCE_CAPS["gpu_hours"] and
        recs["pilot"]["projected_cpu_core_hours"] <= c.RESOURCE_CAPS["cpu_core_hours"] and
        recs["pilot"]["projected_storage_bytes"] <= c.RESOURCE_CAPS["storage_bytes"])

    ok = all(checks.values())
    receipt = {
        "schema_version": "paper_a_a2s7c_protocol_freeze_receipt_v1",
        "status": "A2S7C_PROTOCOL_FROZEN_BEFORE_TRAINING_OR_PROJECTION_OUTCOMES" if ok else "A2S7C_PROTOCOL_FREEZE_FAILED",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "frozen_config_sha256": c.sha_file(cfg_path),
        "input_receipt_sha256": {k: c.sha_file(p) for k, p in req.items()},
        "new_training_or_projection_outcomes_computed_before_freeze": not no_outcomes,
        "all_checks_passed": bool(ok), "checks": checks, "details": details,
        "timing": {"protocol_freeze_cpu_s": c.process_cpu_seconds(),
                   "protocol_freeze_wall_s": float(time.time() - t0)},
        "stop_boundary": "STOP after A2-S7C; no sealed evaluation or additional experiments.",
    }
    out = P / "A2S7C_PROTOCOL_FREEZE_RECEIPT.json"
    c.write_json(out, receipt)
    print(json.dumps({"status": receipt["status"], "checks": checks,
                      "frozen_config_sha256": receipt["frozen_config_sha256"],
                      "receipt_sha256": c.sha_file(out)}, indent=2))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
