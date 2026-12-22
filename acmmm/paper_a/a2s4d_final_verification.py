"""A2-S4D final closeout verification and public-safe receipt writer."""

from __future__ import annotations

import hashlib
import json
import os
import resource
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "acmmm/paper_a"
RECEIPTS = PAPER / "receipts"
STAGE = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s4d")
EXPECTED_HEAD = "3e3f9970fe017c6893fcb17b175f780e3b831994"
FORBIDDEN_PUBLIC_TOKENS = (".npz", ".png", ".pth", "weights/torch/hub")


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    t0 = time.time()
    checks: list[dict[str, Any]] = []

    def check(name: str, cond: bool, detail: Any = None) -> None:
        checks.append({"check": name, "passed": bool(cond), "detail": detail})

    pre = load(RECEIPTS / "A2S4D_PREFLIGHT_RECEIPT.json")
    cfg_path = PAPER / "A2S4D_DIAGNOSTIC_CONFIG.json"
    cfg = load(cfg_path)
    freeze = load(RECEIPTS / "A2S4D_PROTOCOL_FREEZE_RECEIPT.json")
    task1 = load(RECEIPTS / "A2S4D_TASK1_RECOVERY_RECEIPT.json")
    task2 = load(RECEIPTS / "A2S4D_TASK2_SYNERGY_DIAGNOSTICS_RECEIPT.json")
    task3 = load(RECEIPTS / "A2S4D_TASK3_MECHANISM_RECEIPT.json")
    task4 = load(RECEIPTS / "A2S4D_TASK4_STATISTICAL_INTERPRETATION_RECEIPT.json")
    iv = load(RECEIPTS / "A2S4D_INDEPENDENT_VERIFICATION_RECEIPT.json")
    res = load(RECEIPTS / "A2S4D_RESOURCE_ACCOUNTING_RECEIPT.json")
    tests = load(STAGE / "tests_v1/a2s4d_final_tests_private_v1.json")
    report_path = PAPER / "A2S4D_SCIENTIFIC_REPORT.md"

    check("preflight_pass", pre.get("status") == "A2S4D_PREFLIGHT_PASS" and bool(pre.get("all_checks_passed")))
    check("starting_head_expected", pre.get("starting_head") == EXPECTED_HEAD and cfg.get("starting_head") == EXPECTED_HEAD)
    check("config_hash_matches_freeze", sha(cfg_path) == freeze["diagnostic_config_sha256"])
    check("freeze_verified_before_metrics", freeze.get("status") == "A2S4D_PROTOCOL_FROZEN_BEFORE_DIAGNOSTIC_METRICS" and bool(freeze.get("all_checks_passed")))
    check("task1_recovery_verified", task1.get("status") == "A2S4D_TASK1_RECOVERY_PARITY_VERIFIED" and bool(task1.get("all_checks_passed")))
    check("task1_parity_zero_diffs", max(task1["max_abs_diff_per_seed_vs_original_results"].values()) <= 1e-9 and task1["max_abs_diff_public_aggregate_vs_original_receipt"] <= 1e-9)
    check("task2_computed", task2.get("status") == "A2S4D_TASK2_SYNERGY_DIAGNOSTICS_COMPUTED")
    check("task3_computed", task3.get("status") == "A2S4D_TASK3_MECHANISM_COMPUTED")
    check("task4_computed", task4.get("status") == "A2S4D_TASK4_STATISTICAL_INTERPRETATION_COMPUTED")
    check("independent_verification_verified", iv.get("status") == "A2S4D_INDEPENDENT_VERIFICATION_VERIFIED" and bool(iv.get("all_checks_passed")))
    check("independent_verification_zero_production_imports", iv.get("independent_production_imports") == 0 and not iv.get("production_modules_loaded_at_exit"))
    check("independent_verification_controls_pass", all(c["detected"] for c in iv.get("fail_closed_checks", [])) and len(iv.get("fail_closed_checks", [])) >= 2)
    check("independent_verification_receipt_hashes_current",
          iv.get("diagnostic_config_sha256") == sha(cfg_path) and
          iv.get("protocol_freeze_receipt_sha256") == sha(RECEIPTS / "A2S4D_PROTOCOL_FREEZE_RECEIPT.json") and
          iv.get("task1_recovery_receipt_sha256") == sha(RECEIPTS / "A2S4D_TASK1_RECOVERY_RECEIPT.json") and
          iv.get("task2_receipt_sha256") == sha(RECEIPTS / "A2S4D_TASK2_SYNERGY_DIAGNOSTICS_RECEIPT.json") and
          iv.get("task3_receipt_sha256") == sha(RECEIPTS / "A2S4D_TASK3_MECHANISM_RECEIPT.json") and
          iv.get("task4_receipt_sha256") == sha(RECEIPTS / "A2S4D_TASK4_STATISTICAL_INTERPRETATION_RECEIPT.json"))
    check("resource_all_caps_within", res.get("status") == "A2S4D_ALL_AUTHORIZED_CAPS_WITHIN" and bool(res.get("all_caps_within")))
    check("resource_checks_pass", all(bool(v) for v in res.get("checks", {}).values()) and len(res.get("checks", {})) >= 6)
    st = res["storage"]; cpu = res["cpu_seconds"]
    check("resource_caps_within_numeric", cpu["total_cpu_hours"] <= 4.0 and res.get("gpu_hours", 0.0) <= 0.0 and st["new_storage_gib_total"] <= 1.0 and res.get("source_weight_transfer_bytes", 0) == 0)
    check("failed_attempts_disclosed_counted", res.get("failed_attempts_count", 0) >= 1 and res.get("attempts_count", 0) >= res.get("failed_attempts_count", 1))
    check("tests_a2s4d_pass", tests["a2s4d_suite"]["tests"] == 7 and tests["a2s4d_suite"]["passed"] == 7 and tests["a2s4d_suite"]["failed"] == 0)
    check("tests_paper_a_complete_pass", tests["paper_a_complete_suite"]["tests"] == 132 and tests["paper_a_complete_suite"]["passed"] == 132 and tests["paper_a_complete_suite"]["failed"] == 0)
    test_logs_ok = True
    for key in ("a2s4d_suite", "paper_a_complete_suite"):
        lp = STAGE / tests[key]["log_path"]
        if not lp.is_file() or sha(lp) != tests[key]["log_sha256"]:
            test_logs_ok = False
    check("test_logs_preserved_and_hashed", test_logs_ok)
    report_text = report_path.read_text(encoding="utf-8") if report_path.is_file() else ""
    check("scientific_report_present", report_path.is_file() and len(report_text) > 10000)
    for phrase in ("Task 1", "Task 2", "Task 3", "Task 4", "equivalence", "STOP after A2-S4D"):
        check(f"report_contains_{phrase.replace(' ', '_')}", phrase.lower() in report_text.lower())
    check("report_and_config_public_safe_no_payload_tokens", not any(tok in report_text or tok in cfg_path.read_text(encoding="utf-8") for tok in FORBIDDEN_PUBLIC_TOKENS))
    public_receipt_files = sorted(RECEIPTS.glob("A2S4D_*.json"))
    bad_receipts = []
    for p in public_receipt_files:
        txt = p.read_text(encoding="utf-8")
        if any(tok in txt for tok in FORBIDDEN_PUBLIC_TOKENS):
            bad_receipts.append(p.name)
    check("public_A2S4D_receipts_safe_no_payload_tokens", len(bad_receipts) == 0, bad_receipts)
    public_artifacts = [p for p in PAPER.glob("A2S4D*")] + [p for p in PAPER.glob("a2s4d*")] + [PAPER / "tests/test_a2s4d_diagnostics.py"] + public_receipt_files
    check("no_raw_private_extensions_in_public_A2S4D_files",
          all(p.suffix.lower() not in (".npz", ".png", ".pth", ".pt", ".npy", ".npz") for p in public_artifacts if p.is_file()))
    docs = {
        "MEMORY.md": ROOT / "MEMORY.md",
        "AGENTS.md": ROOT / "AGENTS.md",
        "HANDOFF.md": ROOT / "acmmm/planning/HANDOFF.md",
        "DECISION_LOG.md": ROOT / "acmmm/planning/DECISION_LOG.md",
        "PROGRESS_TRACKER.md": ROOT / "acmmm/planning/PROGRESS_TRACKER.md",
        "DATA_STORAGE_LEDGER.md": ROOT / "acmmm/planning/DATA_STORAGE_LEDGER.md",
    }
    docs_ok = True; docs_missing = []
    for name, p in docs.items():
        txt = p.read_text(encoding="utf-8") if p.is_file() else ""
        if "A2-S4D" not in txt and "A2S4D" not in txt:
            docs_ok = False; docs_missing.append(name)
    check("planning_and_agent_docs_updated_with_A2S4D", docs_ok, docs_missing)
    check("memory_has_stop_after_A2S4D", "STOP after A2-S4D" in (ROOT / "MEMORY.md").read_text(encoding="utf-8"))
    # Historical source receipts unchanged.
    source_pins_ok = True
    for fname, expected in cfg["input_pins"].items():
        if fname == "source_frozen_config_sha256":
            p = PAPER / "A2S4_FROZEN_EXPERIMENT_CONFIG.json"
        else:
            map_name = {
                "source_freezing_receipt_sha256": "A2S4_PROTOCOL_FREEZE_RECEIPT.json",
                "source_task1_fidelity_receipt_sha256": "A2S4_TASK1_FIDELITY_RECEIPT.json",
                "source_task2_verification_receipt_sha256": "A2S4_TASK2_VERIFICATION_RECEIPT.json",
                "source_runtime_pilot_receipt_sha256": "A2S4_RUNTIME_PILOT_RECEIPT.json",
                "source_experiment_results_receipt_sha256": "A2S4_EXPERIMENT_RESULTS_RECEIPT.json",
                "source_independent_replay_receipt_sha256": "A2S4_INDEPENDENT_REPLAY_RECEIPT.json",
                "source_resource_accounting_receipt_sha256": "A2S4_RESOURCE_ACCOUNTING_RECEIPT.json",
                "source_final_verification_receipt_sha256": "A2S4_FINAL_VERIFICATION_RECEIPT.json",
            }[fname]
            p = RECEIPTS / map_name
        if not p.is_file() or sha(p) != expected:
            source_pins_ok = False
    check("historical_source_receipts_unchanged", source_pins_ok)
    # Stop boundary statement.
    check("stop_boundary_A2S4D_present", "STOP after A2-S4D" in cfg.get("stop_boundary", ""))

    all_passed = all(c["passed"] for c in checks)
    self_cpu = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    receipt = {
        "schema_version": "paper_a_a2s4d_final_verification_receipt_v1",
        "status": "A2_S4D_COMPLETE_VERIFIED_STOP_AFTER_A2S4D" if all_passed else "A2S4D_FINAL_VERIFICATION_FAILED",
        "all_checks_passed": bool(all_passed),
        "date": "2026-12-22",
        "starting_head": EXPECTED_HEAD,
        "official_synthetic_benchmark_only": True,
        "retrospective_exploratory": True,
        "checks_total": len(checks),
        "checks_passed": sum(1 for c in checks if c["passed"]),
        "checks": checks,
        "diagnostic_config_sha256": sha(cfg_path),
        "receipt_hashes": {
            "preflight": sha(RECEIPTS / "A2S4D_PREFLIGHT_RECEIPT.json"),
            "protocol_freeze": sha(RECEIPTS / "A2S4D_PROTOCOL_FREEZE_RECEIPT.json"),
            "task1_recovery": sha(RECEIPTS / "A2S4D_TASK1_RECOVERY_RECEIPT.json"),
            "task2_synergy_diagnostics": sha(RECEIPTS / "A2S4D_TASK2_SYNERGY_DIAGNOSTICS_RECEIPT.json"),
            "task3_mechanism": sha(RECEIPTS / "A2S4D_TASK3_MECHANISM_RECEIPT.json"),
            "task4_statistical_interpretation": sha(RECEIPTS / "A2S4D_TASK4_STATISTICAL_INTERPRETATION_RECEIPT.json"),
            "independent_verification": sha(RECEIPTS / "A2S4D_INDEPENDENT_VERIFICATION_RECEIPT.json"),
            "resource_accounting": sha(RECEIPTS / "A2S4D_RESOURCE_ACCOUNTING_RECEIPT.json"),
        },
        "scientific_report": {"path": "acmmm/paper_a/A2S4D_SCIENTIFIC_REPORT.md", "sha256": sha(report_path), "bytes": report_path.stat().st_size},
        "closeout_tests": {
            "a2s4d_tests": tests["a2s4d_suite"], "paper_a_complete_suite": tests["paper_a_complete_suite"],
            "tests_summary_private_sha256": sha(STAGE / "tests_v1/a2s4d_final_tests_private_v1.json"),
        },
        "resource_summary": {
            "status": res["status"], "total_cpu_hours": cpu["total_cpu_hours"], "cpu_cap_hours": 4.0,
            "gpu_hours": 0.0, "new_storage_gib": st["new_storage_gib_total"], "storage_cap_gib": 1.0,
            "attempts_count": res["attempts_count"], "failed_attempts_count": res["failed_attempts_count"],
        },
        "planning_doc_hashes": {name: sha(p) for name, p in docs.items()},
        "final_verification_self_cpu_s": self_cpu,
        "final_verification_wall_s": float(time.time() - t0),
        "note": "Final verification receipt self CPU is reported here; the resource accounting receipt covers all prior measured attempts and its own accounting script. This final check is stop-boundary closeout only.",
        "stop_boundary": "STOP after A2-S4D. No A2-S5, external/real data, new downloads, backbone or CoMM training, package installs, LSMI, selector revival, historical protocol modification, unrelated branches, or TIL-2 without separate explicit approval.",
    }
    out = RECEIPTS / "A2S4D_FINAL_VERIFICATION_RECEIPT.json"
    out.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": receipt["status"], "checks_passed": receipt["checks_passed"], "checks_total": receipt["checks_total"],
        "receipt_sha256": sha(out), "failed_checks": [c["check"] for c in checks if not c["passed"]],
        "self_cpu_s": self_cpu,
    }, indent=2))
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
