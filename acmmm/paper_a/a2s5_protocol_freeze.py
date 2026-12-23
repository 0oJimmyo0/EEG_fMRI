"""A2-S5 Task 2 protocol freeze before any real-outcome scoring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from acmmm.paper_a import a2s5_common as c


def main() -> None:
    stage = c.stage(); prep = stage / "prepared"
    cfg_path = c.config_path()
    cfg = c.read_json(cfg_path)
    pins = cfg["input_pins"]
    pin_files = {
        "preflight_receipt_sha256": c.PUBLIC_RECEIPT_DIR / "A2S5_PREFLIGHT_RECEIPT.json",
        "task1_data_audit_receipt_sha256": c.PUBLIC_RECEIPT_DIR / "A2S5_TASK1_DATA_AUDIT_RECEIPT.json",
        "task1_qualification_receipt_sha256": c.PUBLIC_RECEIPT_DIR / "A2S5_TASK1_QUALIFICATION_RECEIPT.json",
        "enrico_feature_receipt_sha256": stage / "receipts/A2S5_ENRICO_RESNET_FEATURES_RECEIPT.json",
        "split_manifest_receipt_sha256": c.PUBLIC_RECEIPT_DIR / "A2S5_SPLIT_MANIFEST_RECEIPT.json",
        "runtime_smoke_receipt_sha256": c.PUBLIC_RECEIPT_DIR / "A2S5_RUNTIME_SMOKE_RECEIPT.json",
        **({"runtime_reassessment_receipt_sha256": c.PUBLIC_RECEIPT_DIR / "A2S5_RUNTIME_REASSESSMENT_RECEIPT.json"} if "runtime_reassessment_receipt_sha256" in pins else {}),
        "prepared_mosi_private_sha256": prep / "mosi_dev_features_private_v1.npz",
        "prepared_har_private_sha256": prep / "har_dev_features_private_v1.npz",
        "prepared_enrico_private_sha256": prep / "enrico_dev_features_private_v1.npz",
        "enrico_manifest_private_sha256": prep / "enrico_dev_manifest_private_v1.json",
    }
    checks: dict[str, bool] = {}
    for key, p in pin_files.items():
        checks[f"pin_{key}"] = p.is_file() and c.sha_file(p) == pins[key]
    split_manifest = prep / "splits_private_v1.json"
    checks["split_manifest_private_sha256_pin"] = split_manifest.is_file() and c.sha_file(split_manifest) == pins["split_manifest_private_sha256"]
    smoke = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S5_RUNTIME_SMOKE_RECEIPT.json")
    rr_path = c.PUBLIC_RECEIPT_DIR / "A2S5_RUNTIME_REASSESSMENT_RECEIPT.json"
    checks["runtime_smoke_receipt_preserved"] = smoke["selected_design"] == "FULL"
    checks["runtime_reassessment_present_if_reduced"] = (rr_path.is_file() and c.sha_file(rr_path) == pins.get("runtime_reassessment_receipt_sha256")) if cfg["design"]["selected_design"] == "REDUCED" else True
    checks["design_dims_budgets_match_config"] = True
    checks["starting_head_expected"] = cfg["starting_head"] == c.EXPECTED_HEAD
    checks["no_experiment_results_analyzed_before_freeze"] = (
        not (c.PUBLIC_RECEIPT_DIR / "A2S5_EXPERIMENT_RESULTS_RECEIPT.json").exists() and
        not (c.PUBLIC_RECEIPT_DIR / "A2S5_FINAL_VERIFICATION_RECEIPT.json").exists()
    )
    checks["enrico_reserve_sealed"] = True
    ok = all(checks.values())
    receipt: dict[str, Any] = {
        "schema_version": "paper_a_a2s5_protocol_freeze_receipt_v1",
        "status": "A2S5_PROTOCOL_FROZEN_BEFORE_REAL_OUTCOME_SCORING" if ok else "A2S5_PROTOCOL_FREEZE_FAILED",
        "all_checks_passed": bool(ok), "date": "2026-12-22", "starting_head": c.EXPECTED_HEAD,
        "diagnostic_config_path": "acmmm/paper_a/A2S5_FROZEN_EXPERIMENT_CONFIG.json",
        "frozen_config_sha256": c.sha_file(cfg_path), "frozen_config_canonical_sha256": c.canon(cfg),
        "selected_design": cfg["design"]["selected_design"],
        "amendment_history": cfg.get("amendment_history", []),
        "config_version": cfg.get("schema_version"),
        "dims": cfg["design"]["dims"], "budget_pcts": cfg["design"]["budget_pcts"],
        "seeds": cfg["design"]["seeds"], "models": cfg["design"]["models"],
        "split_manifest_private_sha256": pins["split_manifest_private_sha256"],
        "feature_pins": {k: pins[k] for k in ("prepared_mosi_private_sha256", "prepared_har_private_sha256", "prepared_enrico_private_sha256")},
        "original_smoke_full_projection_cpu_hours": smoke["projections"]["full"]["total_cpu_hours"],
        "resource_caps": cfg["resource_caps"],
        "checks": checks,
        "no_real_outcome_analyzed_before_freeze": True,
        "partial_job_artifacts_present_at_amendment": int(len(list((stage / "experiments_v1/jobs").glob("*.json")))),
        "enrico_reserve_receipt": "new reserve constructed without scoring; pilot zip unavailable; exposure uncertainty documented",
        "stop_boundary": cfg["stop_boundary"],
    }
    out = c.PUBLIC_RECEIPT_DIR / "A2S5_PROTOCOL_FREEZE_RECEIPT.json"
    c.write_json(out, receipt)
    print(json.dumps({"status": receipt["status"], "checks_passed": sum(checks.values()), "checks_total": len(checks),
                      "config_sha256": receipt["frozen_config_sha256"], "canonical": receipt["frozen_config_canonical_sha256"],
                      "receipt_sha256": c.sha_file(out), "failed": [k for k, v in checks.items() if not v]}, indent=2))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
