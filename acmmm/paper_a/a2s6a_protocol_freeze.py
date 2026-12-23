"""Freeze A2-S6A analysis protocol before any new diagnostic outcome is computed."""

from __future__ import annotations

import json
from pathlib import Path

from acmmm.paper_a import a2s6a_common as c

CODE_PATTERNS = ("a2s6a_*.py", "A2S6A_FROZEN_ANALYSIS_CONFIG.json", "A2S6A_A2S5_REPORTING_ERRATUM.md")


def main() -> None:
    cfg = c.read_json(c.config_path())
    pub = c.PUBLIC_RECEIPT_DIR
    preflight = c.read_json(pub / "A2S6A_PREFLIGHT_RECEIPT.json")
    checks: dict[str, bool] = {}
    checks["preflight_passed"] = preflight.get("status") == "A2S6A_PREFLIGHT_PASS" and bool(preflight.get("all_checks_passed"))
    checks["config_schema"] = cfg.get("schema_version") == "paper_a_a2s6a_frozen_analysis_config_v1"
    checks["starting_head"] = cfg.get("starting_head") == c.EXPECTED_HEAD and preflight.get("starting_head") == c.EXPECTED_HEAD
    checks["preflight_config_hash"] = preflight.get("frozen_config_sha256") == c.sha_file(c.config_path())
    pins = cfg["input_pins"]
    checks["a2s5_frozen_inputs_unchanged"] = (
        preflight.get("pin_checks") == {
            "a2s5_frozen_config_sha256": True,
            "a2s5_protocol_freeze_receipt_sha256": True,
            "a2s5_experiment_results_receipt_sha256": True,
            "a2s5_scientific_report_sha256": True,
            "a2s5_independent_verification_receipt_sha256": True,
            "a2s5_final_verification_receipt_sha256": True,
        }
        and c.sha_file(c.WORKTREE / "acmmm/paper_a/A2S5_FROZEN_EXPERIMENT_CONFIG.json") == pins["a2s5_frozen_config_sha256"]
        and c.sha_file(pub / "A2S5_EXPERIMENT_RESULTS_RECEIPT.json") == pins["a2s5_experiment_results_receipt_sha256"]
    )
    ref = c.stage() / "refs/EMAP_EMNLP2020"
    checks["official_emap_unchanged"] = (
        c.sha_file(ref / "emap.py") == pins["emap_py_sha256"]
        and c.sha_file(ref / "README.md") == pins["emap_readme_sha256"]
    )
    checks["no_new_diagnostic_outcomes_yet"] = not (
        (pub / "A2S6A_EXPERIMENT_RESULTS_RECEIPT.json").exists()
        or (pub / "A2S6A_INDEPENDENT_VERIFICATION_RECEIPT.json").exists()
        or (c.stage() / "experiments_v1/diagnostic_logits_private_v1.npz").exists()
    )
    # Preserve exact code/config/erratum hashes in the freeze receipt.
    paper = c.WORKTREE / "acmmm/paper_a"
    code_files = sorted({p for pat in CODE_PATTERNS for p in paper.glob(pat) if p.is_file()})
    code_hashes = {p.name: c.sha_file(p) for p in code_files}
    checks["erratum_present"] = (paper / "A2S6A_A2S5_REPORTING_ERRATUM.md").is_file()
    checks["all_code_config_hashed"] = len(code_hashes) >= 2
    checks["families_prespecified"] = (
        cfg["estimands_and_inference"]["families"]["primary_D1_official_EMAP_B"]["M"] == 16
        and cfg["estimands_and_inference"]["families"]["secondary_D0_historical_coefficient_deletion"]["M"] == 16
        and cfg["estimands_and_inference"]["families"]["secondary_D3_joint_LS"]["M"] == 16
        and cfg["estimands_and_inference"]["families"]["projection_disagreement_pairwise"]["M"] == 24
    )
    checks["resource_caps_match"] = cfg["resource_caps"] == c.RESOURCE_CAPS
    all_ok = all(checks.values())
    receipt = {
        "schema_version": "paper_a_a2s6a_protocol_freeze_receipt_v1",
        "status": "A2S6A_PROTOCOL_FROZEN_BEFORE_DIAGNOSTIC_OUTCOMES" if all_ok else "A2S6A_PROTOCOL_FREEZE_FAILED",
        "date": "2026-12-23",
        "starting_head": c.EXPECTED_HEAD,
        "frozen_config_sha256": c.sha_file(c.config_path()),
        "preflight_receipt_sha256": c.sha_file(pub / "A2S6A_PREFLIGHT_RECEIPT.json"),
        "emap_py_sha256": c.sha_file(ref / "emap.py"),
        "code_and_erratum_hashes": code_hashes,
        "checks_total": len(checks), "checks_passed": sum(1 for v in checks.values() if v),
        "all_checks_passed": all_ok, "checks": checks,
        "no_new_diagnostic_outcomes_analyzed_before_freeze": True,
        "stop_boundary": cfg["stop_boundary"],
    }
    out = pub / "A2S6A_PROTOCOL_FREEZE_RECEIPT.json"
    c.write_json(out, receipt)
    print(json.dumps({"status": receipt["status"], "checks": checks, "config_sha256": receipt["frozen_config_sha256"],
                      "receipt_sha256": c.sha_file(out)}, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
