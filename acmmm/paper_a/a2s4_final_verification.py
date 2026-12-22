"""A2-S4 final public closeout verification receipt.

Verifies all public receipt links/statuses, frozen config integrity, replay
verification, resource ceilings, closeout tests summary, scientific report and
planning-doc update markers, then writes the final public verification receipt.
No new scoring or data access is performed.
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

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2s4_common as c  # noqa: E402


def _load(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


def run(stage: Path, public_receipt: Path, tests_summary: Path, report_path: Path) -> dict[str, Any]:
    t0 = time.time()
    c.require_scope(stage)
    historical = c.verify_historical()
    receipts = c.PUBLIC_RECEIPT_DIR
    names = [
        "A2S4_TASK1_FIDELITY_RECEIPT.json",
        "A2S4_TASK2_VERIFICATION_RECEIPT.json",
        "A2S4_PROTOCOL_FREEZE_RECEIPT.json",
        "A2S4_RUNTIME_PILOT_RECEIPT.json",
        "A2S4_EXPERIMENT_RESULTS_RECEIPT.json",
        "A2S4_INDEPENDENT_REPLAY_RECEIPT.json",
        "A2S4_RESOURCE_ACCOUNTING_RECEIPT.json",
    ]
    paths = {n: receipts / n for n in names}
    for n, p in paths.items():
        if not p.is_file():
            raise FileNotFoundError(f"Required public receipt missing: {n}")
    obj = {n: _load(p) for n, p in paths.items()}
    cfg_path = WORKTREE / "acmmm/paper_a/A2S4_FROZEN_EXPERIMENT_CONFIG.json"
    cfg = _load(cfg_path)
    t1 = obj["A2S4_TASK1_FIDELITY_RECEIPT.json"]
    t2 = obj["A2S4_TASK2_VERIFICATION_RECEIPT.json"]
    fr = obj["A2S4_PROTOCOL_FREEZE_RECEIPT.json"]
    pilot = obj["A2S4_RUNTIME_PILOT_RECEIPT.json"]
    exp = obj["A2S4_EXPERIMENT_RESULTS_RECEIPT.json"]
    replay = obj["A2S4_INDEPENDENT_REPLAY_RECEIPT.json"]
    res = obj["A2S4_RESOURCE_ACCOUNTING_RECEIPT.json"]
    ts = _load(tests_summary)
    report_txt = report_path.read_text(encoding="utf-8")
    planning_texts = {
        "MEMORY.md": (WORKTREE / "MEMORY.md").read_text(encoding="utf-8"),
        "HANDOFF.md": (WORKTREE / "acmmm/planning/HANDOFF.md").read_text(encoding="utf-8"),
        "DECISION_LOG.md": (WORKTREE / "acmmm/planning/DECISION_LOG.md").read_text(encoding="utf-8"),
        "PROGRESS_TRACKER.md": (WORKTREE / "acmmm/planning/PROGRESS_TRACKER.md").read_text(encoding="utf-8"),
        "DATA_STORAGE_LEDGER.md": (WORKTREE / "acmmm/planning/DATA_STORAGE_LEDGER.md").read_text(encoding="utf-8"),
    }
    checks: dict[str, bool] = {
        "task1_fidelity_verified": t1.get("status") == "A2S4_TASK1_OFFICIAL_BENCHMARK_FIDELITY_VERIFIED" and t1.get("all_checks_passed") is True,
        "task2_models_verified": t2.get("status") == "A2S4_TASK2_MODELS_SELECTION_VERIFIED_BEFORE_FREEZE" and t2.get("all_checks_passed") is True,
        "protocol_frozen_config_sha": fr.get("status") == "A2S4_TASK2_PROTOCOL_FROZEN_BEFORE_PILOT_AND_EVALUATION" and fr.get("public_config_sha256") == c.sha256_file(cfg_path) and fr.get("config_canonical_sha256") == c.canonical_sha(cfg),
        "task2_receipt_pin_current": cfg["task2_verification_receipt_sha256"] == c.sha256_file(paths["A2S4_TASK2_VERIFICATION_RECEIPT.json"]),
        "task1_receipt_pin_current": cfg["task1_fidelity_receipt_sha256"] == c.sha256_file(paths["A2S4_TASK1_FIDELITY_RECEIPT.json"]),
        "pilot_completed_before_scoring": pilot.get("status") == "A2S4_TASK3_RUNTIME_PILOT_COMPLETED" and pilot.get("no_scoring_outcomes_used") is True and pilot.get("frozen_config_sha256") == c.sha256_file(cfg_path),
        "experiment_executed_matching_design": exp.get("status") == "A2S4_TASK3_EXPERIMENT_COMPLETED_PENDING_INDEPENDENT_REPLAY" and exp.get("executed_design") == pilot.get("selected_design") and exp.get("runtime_pilot_receipt_sha256") == c.sha256_file(paths["A2S4_RUNTIME_PILOT_RECEIPT.json"]),
        "independent_replay_verified": replay.get("status") == "VERIFIED" and replay.get("all_checks_passed") is True and int(replay.get("fail_closed_checks", 0)) >= 30 and replay.get("receipt_links", {}).get("experiment_results_receipt_sha256") == c.sha256_file(paths["A2S4_EXPERIMENT_RESULTS_RECEIPT.json"]),
        "resource_accounting_caps_or_overrun_disclosed": (
            (res.get("status") == "WITHIN_A2S4_CEILINGS" and res.get("all_caps_passed") is True and all(bool(v) for v in res.get("checks", {}).values()) and float(res["totals"]["cpu_core_hours"]) <= c.CPU_CAP_HOURS)
            or
            (res.get("status") == "A2S4_CPU_CEILING_ESTIMATE_OVERRUN_DISCLOSED_OTHER_CAPS_WITHIN"
             and res.get("all_non_cpu_caps_passed") is True and res.get("cpu_overrun_disclosed") is True
             and res.get("all_caps_passed") is False and res.get("checks", {}).get("cpu_within_24h_cap") is False
             and all(bool(v) for k, v in res.get("checks", {}).items() if k != "cpu_within_24h_cap")
             and float(res["totals"]["cpu_overrun_hours_estimated"]) > 0.0)
        ) and float(res["totals"]["gpu_a6000_hours"]) <= c.GPU_CAP_HOURS and int(res["totals"]["stage_root_apparent_bytes_at_accounting"]) <= c.STORAGE_CAP_BYTES and int(res["totals"]["official_source_weight_transfer_bytes"]) <= c.SOURCE_WEIGHT_TRANSFER_CAP_BYTES,
        "closeout_tests_all_passed": ts.get("all_passed") is True and int(ts.get("total_tests_run", 0)) > 0 and int(ts.get("total_failures", 1)) == 0 and int(ts.get("total_errors", 1)) == 0,
        "scientific_report_present_and_substantive": report_path.is_file() and len(report_txt) >= 8000 and "A2-S4" in report_txt and "STOP after A2-S4" in report_txt,
        "planning_docs_updated_all_five": all("A2-S4" in txt or "A2S4" in txt for txt in planning_texts.values()) and "STOP after A2-S4" in planning_texts["MEMORY.md"],
        "historical_statuses_preserved": historical.get("A2S3R_FINAL_VERIFICATION_RECEIPT.json") == c.EXPECTED_A2S3R_FINAL_SHA and t1.get("historical_status_preserved", {}).get("a2s3r_classification") == "REGULARIZATION_DEPENDENT" and exp.get("historical_status_preserved", {}).get("a2s3r_classification") == "REGULARIZATION_DEPENDENT" and exp.get("historical_status_preserved", {}).get("a2s2_decision") == "SCREENING_DOES_NOT_PROGRESS",
        "public_safe_no_raw_or_private_payload_paths": all(
            (".png" not in json.dumps(x, sort_keys=True)) and (".npz" not in json.dumps(x, sort_keys=True)) and ("weights/torch/hub" not in json.dumps(x, sort_keys=True))
            for x in [cfg, t1, t2, fr, pilot, exp, replay, res]) and len(json.dumps(ts)) < 100_000,
        "stop_boundary_a2s4_only": str(cfg.get("stop_boundary", "")).startswith("STOP after A2-S4"),
    }
    failed = [k for k, v in checks.items() if not v]
    if failed:
        raise RuntimeError(f"Final verification checks failed: {failed}")
    if public_receipt.exists():
        raise FileExistsError("Refusing to overwrite final verification receipt")
    cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    wall = float(time.time() - t0)
    receipt_hashes = {n: c.sha256_file(p) for n, p in paths.items()}
    summary = {
        "schema_version": "paper_a_a2s4_final_verification_receipt_v1",
        "status": ("A2_S4_COMPLETE_VERIFIED_WITH_DISCLOSED_CPU_ESTIMATE_OVERRUN_STOP_AFTER_A2S4"
                   if res.get("status") != "WITHIN_A2S4_CEILINGS" else "A2_S4_COMPLETE_VERIFIED_STOP_AFTER_A2S4"),
        "date": "2026-12-22",
        "all_checks_passed": True,
        "checks_total": len(checks),
        "checks_passed": int(sum(bool(v) for v in checks.values())),
        "checks": checks,
        "starting_head": c.EXPECTED_START_HEAD,
        "scope_preflight_sha256": c.EXPECTED_SCOPE_SHA,
        "official_synthetic_benchmark_only": True,
        "frozen_config_path": "acmmm/paper_a/A2S4_FROZEN_EXPERIMENT_CONFIG.json",
        "frozen_config_sha256": c.sha256_file(cfg_path),
        "frozen_config_canonical_sha256": c.canonical_sha(cfg),
        "executed_design": exp["executed_design"],
        "receipt_hashes": receipt_hashes,
        "scientific_report": {"relative_path": "acmmm/paper_a/A2S4_SCIENTIFIC_REPORT.md",
                              "sha256": c.sha256_file(report_path), "bytes": int(report_path.stat().st_size)},
        "closeout_tests": {"private_summary_sha256": c.sha256_file(tests_summary),
                           "all_passed": ts.get("all_passed"), "total_tests_run": ts.get("total_tests_run"),
                           "total_failures": ts.get("total_failures"), "total_errors": ts.get("total_errors")},
        "resource_summary": {"cpu_core_hours_at_accounting_estimate": res["totals"]["cpu_core_hours"],
                             "cpu_overrun_disclosed": bool(res.get("cpu_overrun_disclosed", False)),
                             "cpu_overrun_hours_estimated": float(res["totals"].get("cpu_overrun_hours_estimated", 0.0)),
                             "gpu_a6000_hours": res["totals"]["gpu_a6000_hours"],
                             "stage_root_apparent_bytes_at_accounting": res["totals"]["stage_root_apparent_bytes_at_accounting"],
                             "attempts_count": res["totals"]["attempts_count"],
                             "attempts_non_completed_included": res["totals"]["attempts_non_completed_included"]},
        "historical_status_preserved": {
            "gate_i": "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET",
            "gate_d_scientifically_established": False,
            "a2l_final_classification": "NOT_QUALIFIED",
            "a2s2_status": "A2_S2_COMPLETE_VERIFIED_STOP_AFTER_A2S2",
            "a2s2_decision": "SCREENING_DOES_NOT_PROGRESS",
            "a2s3_status": "A2_S3_COMPLETE_VERIFIED_STOP_AFTER_A2S3",
            "a2s3r_status": "A2_S3R_COMPLETE_VERIFIED_STOP_AFTER_A2S3R",
            "a2s3r_classification": "REGULARIZATION_DEPENDENT",
            "a2s3r_final_receipt_sha256": c.EXPECTED_A2S3R_FINAL_SHA,
        },
        "resource_summary_self": {"cpu_seconds_self": cpu_self, "wall_seconds": wall, "gpu_hours": 0.0},
        "stop_boundary": "STOP after A2-S4; no A2-S5, external real data, backbone retraining, CoMM pretraining, LSMI, confirmation access, historical protocol modification, selector revival or unrelated branches.",
    }
    c.write_json(public_receipt, summary)
    c.write_versioned_log(Path(stage) / "logs_v1", "a2s4_final_verification_formal_run", json.dumps({
        "status": summary["status"], "checks_total": len(checks),
        "all_checks_passed": True, "report_sha256": summary["scientific_report"]["sha256"],
        "receipt_sha256": c.sha256_file(public_receipt),
    }, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=c.STAGE_ROOT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=c.PUBLIC_RECEIPT_DIR / "A2S4_FINAL_VERIFICATION_RECEIPT.json")
    parser.add_argument("--tests-summary", type=Path, default=c.STAGE_ROOT_DEFAULT / "tests_v1/a2s4_final_tests_private_v1.json")
    parser.add_argument("--report-path", type=Path, default=WORKTREE / "acmmm/paper_a/A2S4_SCIENTIFIC_REPORT.md")
    args = parser.parse_args()
    try:
        out = run(args.stage_root, args.public_receipt, args.tests_summary, args.report_path)
        print(json.dumps({"status": out["status"], "checks": out["checks_total"],
                          "all_checks_passed": out["all_checks_passed"],
                          "receipt_sha256": c.sha256_file(args.public_receipt)}, indent=2))
    except Exception:
        log = c.write_versioned_log(Path(args.stage_root) / "logs_v1", "a2s4_final_verification_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": log.name}))
        raise


if __name__ == "__main__":
    main()
