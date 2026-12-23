"""A2-S5 final verification and closeout receipt."""

from __future__ import annotations

import hashlib
import json
import resource
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "acmmm/paper_a"
RECEIPTS = PAPER / "receipts"
STAGE = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s5")
EXPECTED_HEAD = "cb7bf98c01a6d8a2b02c934d11893f6f90b7a122"
FORBIDDEN_PUBLIC_TOKENS = (".npz", ".png", ".pth", "weights/torch/hub")


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    t0 = time.time(); checks: list[dict[str, Any]] = []
    def check(name: str, cond: bool, detail: Any = None) -> None:
        checks.append({"check": name, "passed": bool(cond), "detail": detail})
    pre = load(RECEIPTS / "A2S5_PREFLIGHT_RECEIPT.json")
    cfg_p = PAPER / "A2S5_FROZEN_EXPERIMENT_CONFIG.json"; cfg = load(cfg_p)
    freeze = load(RECEIPTS / "A2S5_PROTOCOL_FREEZE_RECEIPT.json")
    audit = load(RECEIPTS / "A2S5_TASK1_DATA_AUDIT_RECEIPT.json")
    qual = load(RECEIPTS / "A2S5_TASK1_QUALIFICATION_RECEIPT.json")
    split = load(RECEIPTS / "A2S5_SPLIT_MANIFEST_RECEIPT.json")
    smoke = load(RECEIPTS / "A2S5_RUNTIME_SMOKE_RECEIPT.json")
    results = load(RECEIPTS / "A2S5_EXPERIMENT_RESULTS_RECEIPT.json")
    iv = load(RECEIPTS / "A2S5_INDEPENDENT_VERIFICATION_RECEIPT.json")
    res = load(RECEIPTS / "A2S5_RESOURCE_ACCOUNTING_RECEIPT.json")
    report_p = PAPER / "A2S5_SCIENTIFIC_REPORT.md"
    test_summary_p = STAGE / "tests_v1/a2s5_final_tests_private_v1.json"

    check("preflight_pass", pre.get("status") == "A2S5_PREFLIGHT_PASS" and bool(pre.get("all_checks_passed")))
    check("starting_head_matches", cfg.get("starting_head") == EXPECTED_HEAD)
    check("freeze_v2_verified", freeze.get("status") == "A2S5_PROTOCOL_FROZEN_BEFORE_REAL_OUTCOME_SCORING" and
          bool(freeze.get("all_checks_passed")) and freeze.get("frozen_config_sha256") == sha(cfg_p))
    check("reduced_design_v7_frozen", cfg["design"]["selected_design"] == "REDUCED" and
          cfg["design"]["dims"] == [8, 32] and cfg["design"]["budget_pcts"] == [50, 100])
    check("pre_analysis_amendment_history_preserved", len(cfg.get("amendment_history", [])) == 6 and
          all(a.get("status", "").startswith("pre_") or a.get("status", "").startswith("pre_score") for a in cfg["amendment_history"]))
    check("task1_audit_and_qualification", audit.get("status") == "A2S5_TASK1_DATA_AUDIT_COMPLETED_PENDING_ENRICO_FEATURES" and
          qual.get("status") == "A2S5_TASK1_QUALIFICATION_COMPLETE" and bool(qual.get("all_checks_passed")))
    check("split_manifest_verified", split.get("status") == "A2S5_SPLIT_MANIFEST_COMPLETE" and bool(split.get("all_checks_passed")) and
          split.get("private_split_manifest_sha256") == cfg["input_pins"]["split_manifest_private_sha256"])
    check("runtime_smoke_full_selected", smoke.get("selected_design") == "FULL" and bool(smoke.get("full_feasible_with_reserve")))
    check("experiment_jobs_complete", results.get("status") == "A2S5_EXPERIMENT_RESULTS_COMPUTED" and
          results["job_validation"]["cells"] == 24 and results["job_validation"]["jobs"] == 120 and
          results["job_validation"]["bad"] == [])
    check("results_structure_complete", len(results["condition_model_metrics"]) == 272 and
          len(results["primary_inference_B_L"]) == 24 and len(results["primary_inference_B_U"]) == 24 and
          len(results["sensitivity_matched"]) == 40 and len(results["sensitivity_block_zscore_primary"]) == 16)
    check("independent_verification_verified", iv.get("status") == "A2S5_INDEPENDENT_VERIFICATION_VERIFIED" and
          bool(iv.get("all_checks_passed")) and iv.get("independent_production_imports") == 0 and
          iv.get("production_modules_at_exit") == [])
    check("independent_verification_hashes_current",
          iv.get("frozen_config_sha256") == sha(cfg_p) and
          iv.get("experiment_results_receipt_sha256") == sha(RECEIPTS / "A2S5_EXPERIMENT_RESULTS_RECEIPT.json") and
          iv.get("task1_qualification_receipt_sha256") == sha(RECEIPTS / "A2S5_TASK1_QUALIFICATION_RECEIPT.json"))
    check("independent_refits_and_selection_checks", all(x.get("match") for x in iv.get("selected_penalty_parity", [])) and
          all(x.get("all_success") and x.get("max_abs_prob_diff", 1) <= 2e-4 for x in iv.get("representative_outer_refit_parity", [])))
    check("independent_controls", all(c.get("passed") for c in iv.get("controls_and_negative_controls", [])) and
          all(c.get("detected") for c in iv.get("fail_closed_checks", [])))
    check("resource_all_caps_within", res.get("status") == "A2S5_ALL_AUTHORIZED_CAPS_WITHIN" and bool(res.get("all_caps_within")) and
          all(bool(v) for v in res.get("checks", {}).values()))
    check("resource_caps_numeric", res["cpu_seconds"]["total_cpu_hours"] <= 48.0 and res.get("gpu_hours", 0.0) <= 4.0 and
          res.get("transfer_bytes", 0) <= 2_000_000_000 and res["storage"]["new_storage_gib_total"] <= 8.0)
    check("all_failed_attempts_preserved", res.get("all_caps_within") and res.get("attempts_count", 0) >= res.get("failed_attempts_count", 0))
    check("tests_summary_present", test_summary_p.is_file())
    if test_summary_p.is_file():
        ts = load(test_summary_p)
        check("a2s5_tests_passed", ts["a2s5_suite"]["tests"] > 0 and ts["a2s5_suite"]["passed"] == ts["a2s5_suite"]["tests"] and ts["a2s5_suite"]["failed"] == 0)
        check("paper_a_complete_suite_passed", ts["paper_a_complete_suite"]["failed"] == 0 and
              ts["paper_a_complete_suite"]["passed"] == ts["paper_a_complete_suite"]["tests"])
        logs_ok = True
        for key in ("a2s5_suite", "paper_a_complete_suite"):
            lp = STAGE / ts[key]["log_path"]
            if not lp.is_file() or sha(lp) != ts[key]["log_sha256"]:
                logs_ok = False
        check("test_logs_hashed_and_present", logs_ok)
    report_text = report_p.read_text(encoding="utf-8") if report_p.is_file() else ""
    check("scientific_report_present", report_p.is_file() and len(report_text) > 15000, len(report_text))
    for phrase in ("CMU-MOSI", "Enrico", "UCI HAR", "reliance", "utility",
                   "limitations", "resource", "STOP after A2-S5"):
        check(f"report_contains_{phrase.replace(' ', '_')}", phrase.lower() in report_text.lower())
    check("report_and_receipts_public_safe_tokens",
          not any(tok in report_text or tok in cfg_p.read_text(encoding="utf-8") for tok in FORBIDDEN_PUBLIC_TOKENS))
    safe_bad = []
    for p in list(RECEIPTS.glob("A2S5_*.json")) + [PAPER / "A2S5_FROZEN_EXPERIMENT_CONFIG.json"]:
        txt = p.read_text(encoding="utf-8")
        if any(tok in txt for tok in FORBIDDEN_PUBLIC_TOKENS):
            safe_bad.append(p.name)
    check("public_receipts_no_payload_paths", len(safe_bad) == 0, safe_bad)
    pub_files = [p for p in PAPER.glob("A2S5*")] + [p for p in PAPER.glob("a2s5*")] + [PAPER / "tests/test_a2s5_qualification.py"]
    pub_files += list(RECEIPTS.glob("A2S5_*.json"))
    figdir = PAPER / "figures"
    if figdir.exists():
        pub_files += list(figdir.glob("A2S5_*"))
    check("no_raw_private_extensions_in_public_A2S5_files",
          all(p.suffix.lower() not in (".npz", ".png", ".pth", ".pt", ".npy") for p in pub_files if p.is_file()))
    check("figures_present_pdf_or_svg", figdir.exists() and len(list(figdir.glob("A2S5_*.pdf"))) >= 3)
    docs = {
        "MEMORY.md": ROOT / "MEMORY.md", "AGENTS.md": ROOT / "AGENTS.md",
        "HANDOFF.md": ROOT / "acmmm/planning/HANDOFF.md", "DECISION_LOG.md": ROOT / "acmmm/planning/DECISION_LOG.md",
        "PROGRESS_TRACKER.md": ROOT / "acmmm/planning/PROGRESS_TRACKER.md",
        "DATA_STORAGE_LEDGER.md": ROOT / "acmmm/planning/DATA_STORAGE_LEDGER.md",
    }
    docs_ok = True; missing_docs = []
    for name, p in docs.items():
        txt = p.read_text(encoding="utf-8") if p.is_file() else ""
        if "A2-S5" not in txt and "A2S5" not in txt:
            docs_ok = False; missing_docs.append(name)
    check("planning_docs_updated", docs_ok, missing_docs)
    check("memory_stop_after_A2S5", "STOP after A2-S5" in docs["MEMORY.md"].read_text(encoding="utf-8"))
    # Historical A2-S4D / A2-S4 final receipts unchanged
    check("historical_receipts_preserved",
          sha(RECEIPTS / "A2S4D_FINAL_VERIFICATION_RECEIPT.json") == "3fee1337d5c4c2e94d65858c452351f4a50d13fc8c9a43d8b2c72f8d4c953eab" and
          sha(RECEIPTS / "A2S4_FINAL_VERIFICATION_RECEIPT.json") == "e9660da355b03eeec31e2072b4c7661a953b834fa855b4b326ad145d9ca2e995")
    all_ok = all(c["passed"] for c in checks)
    self_cpu = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    receipt = {
        "schema_version": "paper_a_a2s5_final_verification_receipt_v1",
        "status": "A2_S5_COMPLETE_VERIFIED_STOP_AFTER_A2S5" if all_ok else "A2S5_FINAL_VERIFICATION_FAILED",
        "all_checks_passed": bool(all_ok), "date": "2026-12-22", "starting_head": EXPECTED_HEAD,
        "real_dataset_scope": True,
        "checks_total": len(checks), "checks_passed": sum(1 for c in checks if c["passed"]), "checks": checks,
        "frozen_config_sha256": sha(cfg_p),
        "receipt_hashes": {name: sha(RECEIPTS / f"A2S5_{name}_RECEIPT.json") for name in (
            "PREFLIGHT", "TASK1_DATA_AUDIT", "TASK1_QUALIFICATION", "SPLIT_MANIFEST", "RUNTIME_SMOKE",
            "PROTOCOL_FREEZE", "EXPERIMENT_RESULTS", "INDEPENDENT_VERIFICATION", "RESOURCE_ACCOUNTING")},
        "scientific_report": {"path": "acmmm/paper_a/A2S5_SCIENTIFIC_REPORT.md", "sha256": sha(report_p), "bytes": report_p.stat().st_size},
        "resource_summary": {"status": res["status"], "total_cpu_hours": res["cpu_seconds"]["total_cpu_hours"],
                             "gpu_hours": res["gpu_hours"], "transfer_bytes": res["transfer_bytes"],
                             "new_storage_gib": res["storage"]["new_storage_gib_total"]},
        "figures": [str(p.relative_to(ROOT)) for p in sorted((PAPER / "figures").glob("A2S5_*.pdf"))],
        "final_verification_self_cpu_s": self_cpu,
        "final_verification_wall_s": float(time.time() - t0),
        "stop_boundary": "STOP after A2-S5. No A2-S6, additional data, sealed-test scoring, backbone training, LSMI, selector revival, or historical protocol modification without separate approval.",
    }
    out = RECEIPTS / "A2S5_FINAL_VERIFICATION_RECEIPT.json"
    out.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps({"status": receipt["status"], "checks_passed": receipt["checks_passed"],
                      "checks_total": receipt["checks_total"], "receipt_sha256": sha(out),
                      "failed_checks": [c["check"] for c in checks if not c["passed"]][:10]}, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
