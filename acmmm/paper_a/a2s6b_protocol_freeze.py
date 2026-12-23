"""Freeze A2-S6B protocol before training or projection outcomes."""

from __future__ import annotations

import json
from pathlib import Path

from acmmm.paper_a import a2s6b_common as c

CORE_CODE = ("a2s6b_common.py", "a2s6b_models.py", "a2s6b_core.py", "a2s6b_train.py",
             "a2s6b_project.py", "a2s6b_preflight.py", "a2s6b_protocol_freeze.py",
             "a2s6b_official_common_fusions.py", "A2S6B_FROZEN_EXPERIMENT_CONFIG.json")


def main() -> None:
    cfg = c.read_json(c.config_path()); pub = c.PUBLIC_RECEIPT_DIR
    pre = c.read_json(pub / "A2S6B_PREFLIGHT_RECEIPT.json")
    checks: dict[str, bool] = {}
    checks["preflight_passed"] = pre.get("status") == "A2S6B_PREFLIGHT_PASS" and bool(pre.get("all_checks_passed"))
    checks["config_schema"] = cfg.get("schema_version") == "paper_a_a2s6b_frozen_experiment_config_v1"
    checks["starting_head"] = cfg.get("starting_head") == c.EXPECTED_HEAD and pre.get("starting_head") == c.EXPECTED_HEAD
    checks["preflight_config_hash"] = pre.get("frozen_config_sha256") == c.sha_file(c.config_path())
    checks["runtime_estimate_frozen"] = "runtime_estimates" in cfg and cfg["runtime_estimates"]["estimated_total_training_projection_gpu_hours"] < 12.0
    checks["no_training_or_projection_outcomes_yet"] = not any(
        (pub / n).exists() for n in ("A2S6B_ARCHITECTURE_TRAINING_RECEIPT.json",
                                      "A2S6B_PROJECTION_COMPUTATION_RECEIPT.json",
                                      "A2S6B_STATISTICAL_RESULTS_RECEIPT.json",
                                      "A2S6B_INDEPENDENT_VERIFICATION_RECEIPT.json")
    ) and not any((c.stage() / "models_v1").rglob("*.pt"))
    checks["all_families_frozen"] = (
        cfg["estimands_and_inference"]["families"]["primary_simultaneous_neural_d32"]["M"] == 96
        and cfg["estimands_and_inference"]["families"]["G_positive_neural_d32"]["M"] == 48
        and cfg["estimands_and_inference"]["families"]["projection_D4_gap_contrast_d32"]["M"] == 24
    )
    checks["all_core_code_present"] = all((c.WORKTREE / "acmmm/paper_a" / f).is_file() for f in CORE_CODE)
    checks["resource_caps_frozen"] = cfg["resource_caps"] == c.RESOURCE_CAPS
    code_hashes = {f: c.sha_file(c.WORKTREE / "acmmm/paper_a" / f) for f in CORE_CODE if (c.WORKTREE / "acmmm/paper_a" / f).is_file()}
    all_ok = all(checks.values())
    receipt = {
        "schema_version": "paper_a_a2s6b_protocol_freeze_receipt_v1",
        "status": "A2S6B_PROTOCOL_FROZEN_BEFORE_TRAINING_OR_PROJECTION_OUTCOMES" if all_ok else "A2S6B_PROTOCOL_FREEZE_FAILED",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "frozen_config_sha256": c.sha_file(c.config_path()),
        "preflight_receipt_sha256": c.sha_file(pub / "A2S6B_PREFLIGHT_RECEIPT.json"),
        "code_hashes": code_hashes,
        "checks_total": len(checks), "checks_passed": sum(1 for v in checks.values() if v),
        "all_checks_passed": all_ok, "checks": checks,
        "no_training_or_projection_outcomes_analyzed_before_freeze": True,
        "stop_boundary": cfg["stop_boundary"],
    }
    out = pub / "A2S6B_PROTOCOL_FREEZE_RECEIPT.json"; c.write_json(out, receipt)
    print(json.dumps({"status": receipt["status"], "checks": checks,
                      "config_sha256": receipt["frozen_config_sha256"], "receipt_sha256": c.sha_file(out)}, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
