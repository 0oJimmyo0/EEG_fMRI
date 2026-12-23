"""A2-S6A final verification and closeout receipt."""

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
STAGE = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s6a")
EXPECTED_HEAD = "1a3a87bdd94a89f04502c5c1fff504246f47ba00"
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
    cfg_p = PAPER / "A2S6A_FROZEN_ANALYSIS_CONFIG.json"; cfg = load(cfg_p)
    pre = load(RECEIPTS / "A2S6A_PREFLIGHT_RECEIPT.json")
    freeze = load(RECEIPTS / "A2S6A_PROTOCOL_FREEZE_RECEIPT.json")
    erratum = load(RECEIPTS / "A2S6A_ERRATUM_AUDIT_RECEIPT.json")
    mathrcpt = load(RECEIPTS / "A2S6A_MATH_VERIFICATION_RECEIPT.json")
    recovery = load(RECEIPTS / "A2S6A_RECOVERY_RECEIPT.json")
    results = load(RECEIPTS / "A2S6A_DIAGNOSTICS_RESULTS_RECEIPT.json")
    iv = load(RECEIPTS / "A2S6A_INDEPENDENT_VERIFICATION_RECEIPT.json")
    res = load(RECEIPTS / "A2S6A_RESOURCE_ACCOUNTING_RECEIPT.json")
    report_p = PAPER / "A2S6A_SCIENTIFIC_REPORT.md"
    erratum_p = PAPER / "A2S6A_A2S5_REPORTING_ERRATUM.md"
    test_summary_p = STAGE / "tests_v1/a2s6a_final_tests_private_v1.json"

    check("preflight_passed", pre.get("status") == "A2S6A_PREFLIGHT_PASS" and bool(pre.get("all_checks_passed")))
    check("starting_head_matches", cfg.get("starting_head") == EXPECTED_HEAD and pre.get("starting_head") == EXPECTED_HEAD)
    check("protocol_freeze_verified", freeze.get("status") == "A2S6A_PROTOCOL_FROZEN_BEFORE_DIAGNOSTIC_OUTCOMES"
          and bool(freeze.get("all_checks_passed")) and freeze.get("frozen_config_sha256") == sha(cfg_p))
    check("erratum_audit_passed", erratum.get("status") == "A2S6A_ERRATUM_AUDITED" and bool(erratum.get("all_checks_passed")))
    check("historical_a2s5_hashes_unchanged", all(v.get("matches_pin") for v in erratum.get("historical_artifacts", {}).values()))
    check("math_verification_passed", mathrcpt.get("status") == "A2S6A_MATH_VERIFIED" and bool(mathrcpt.get("all_checks_passed")))
    check("recovery_passed_full_folds", recovery.get("status") == "A2S6A_FROZEN_RECOVERY_VERIFIED"
          and bool(recovery.get("all_checks_passed")) and recovery.get("folds_recovered") == 40
          and recovery.get("global_max_abs_diffs", {}).get("eta_B", 1.0) <= float(recovery.get("tolerance_eta", 5e-5)))
    check("diagnostics_completed_full_structure", results.get("status") == "A2S6A_DIAGNOSTICS_COMPLETED"
          and len(results.get("condition_model_metrics", [])) == 48
          and len(results.get("diagnostic_inference_rows", [])) == 64
          and len(results.get("pairwise_projection_disagreement", [])) == 24
          and len(results.get("cell_diagnostic_classification", [])) == 8
          and results.get("max_abs_D2_minus_D0_logit_across_all_folds", 1.0) <= 1e-8)
    check("primary_diagnostic_classification_present", results.get("primary_across_dataset_classification") in {
        "SUPPORTED_IN_ALL_FOUR_DATASET_TASKS", "SUPPORTED_IN_MULTIPLE_DATASET_TASKS",
        "SUPPORTED_IN_ONE_DATASET_TASK", "NOT_SUPPORTED"})
    check("independent_verification_passed", iv.get("status") == "A2S6A_INDEPENDENT_VERIFICATION_VERIFIED"
          and bool(iv.get("all_checks_passed")) and iv.get("independent_production_imports") == 0
          and iv.get("production_modules_at_exit") == [])
    check("independent_verification_hashes_current",
          iv.get("frozen_config_sha256") == sha(cfg_p)
          and iv.get("recovery_receipt_sha256") == sha(RECEIPTS / "A2S6A_RECOVERY_RECEIPT.json")
          and iv.get("diagnostics_results_receipt_sha256") == sha(RECEIPTS / "A2S6A_DIAGNOSTICS_RESULTS_RECEIPT.json"))
    check("independent_representative_refits_and_controls",
          all(r.get("all_success") and r.get("max_abs_prob_diff", 1.0) <= 2e-4 for r in iv.get("representative_refits", []))
          and all(c.get("passed") for c in iv.get("controls_and_negative_controls", []))
          and all(c.get("detected") for c in iv.get("fail_closed_checks", [])))
    check("resource_all_caps_within", res.get("status") == "A2S6A_ALL_AUTHORIZED_CAPS_WITHIN" and bool(res.get("all_caps_within"))
          and all(bool(v) for v in res.get("checks", {}).values()))
    check("resource_caps_numeric", res["cpu_seconds"]["total_cpu_hours"] <= 12.0
          and res.get("gpu_hours", 1.0) == 0.0 and res.get("transfer_bytes", 10**12) <= 100_000_000
          and res["storage"]["new_storage_gib_total"] <= 2.0)
    check("failed_attempts_counted", res.get("attempts_count", 0) >= res.get("failed_attempts_count", 0))
    check("tests_summary_present", test_summary_p.is_file())
    if test_summary_p.is_file():
        ts = load(test_summary_p)
        check("a2s6a_tests_passed", ts["a2s6a_suite"]["tests"] > 0 and ts["a2s6a_suite"]["passed"] == ts["a2s6a_suite"]["tests"]
              and ts["a2s6a_suite"]["failed"] == 0)
        check("paper_a_complete_suite_passed", ts["paper_a_complete_suite"]["failed"] == 0
              and ts["paper_a_complete_suite"]["passed"] == ts["paper_a_complete_suite"]["tests"])
        logs_ok = True
        for key in ("a2s6a_suite", "paper_a_complete_suite"):
            lp = STAGE / ts[key]["log_path"]
            if not lp.is_file() or sha(lp) != ts[key]["log_sha256"]:
                logs_ok = False
        check("test_logs_hashed_and_present", logs_ok)
    report_text = report_p.read_text(encoding="utf-8") if report_p.is_file() else ""
    check("scientific_report_present", report_p.is_file() and len(report_text) > 15000, len(report_text))
    for phrase in ("CMU-MOSI", "Enrico", "UCI HAR", "erratum", "coefficient deletion", "product-marginal", "joint-distribution",
                   "limitations", "resource", "STOP after A2-S6A", "U < 0", "A performs better"):
        check(f"report_contains_{phrase.replace(' ', '_').replace('<','lt').replace('>','gt')}", phrase.lower() in report_text.lower())
    check("erratum_present_and_substantive", erratum_p.is_file() and len(erratum_p.read_text(encoding="utf-8")) > 2500)
    pub_files = [p for p in PAPER.glob("A2S6A*")] + [p for p in PAPER.glob("a2s6a*")] + [PAPER / "tests/test_a2s6a_qualification.py"]
    pub_files += list(RECEIPTS.glob("A2S6A_*.json"))
    figdir = PAPER / "figures"
    if figdir.exists():
        pub_files += list(figdir.glob("A2S6A_*"))
    check("no_raw_private_extensions_in_public_A2S6A_files",
          all(p.suffix.lower() not in (".npz", ".png", ".pth", ".pt", ".npy") for p in pub_files if p.is_file()))
    bad_tok = []
    for p in list(RECEIPTS.glob("A2S6A_*.json")) + [cfg_p, report_p, erratum_p]:
        if p.is_file():
            txt = p.read_text(encoding="utf-8")
            if any(tok in txt for tok in FORBIDDEN_PUBLIC_TOKENS):
                bad_tok.append(p.name)
    check("public_receipts_report_erratum_no_forbidden_tokens", len(bad_tok) == 0, bad_tok)
    check("figures_present_pdf", figdir.exists() and len(list(figdir.glob("A2S6A_*.pdf"))) >= 3)
    docs = {
        "MEMORY.md": ROOT / "MEMORY.md", "AGENTS.md": ROOT / "AGENTS.md",
        "HANDOFF.md": ROOT / "acmmm/planning/HANDOFF.md", "DECISION_LOG.md": ROOT / "acmmm/planning/DECISION_LOG.md",
        "PROGRESS_TRACKER.md": ROOT / "acmmm/planning/PROGRESS_TRACKER.md",
        "DATA_STORAGE_LEDGER.md": ROOT / "acmmm/planning/DATA_STORAGE_LEDGER.md",
    }
    docs_ok = True; missing_docs = []
    for name, p in docs.items():
        txt = p.read_text(encoding="utf-8") if p.is_file() else ""
        if "A2-S6A" not in txt and "A2S6A" not in txt:
            docs_ok = False; missing_docs.append(name)
    check("planning_docs_updated", docs_ok, missing_docs)
    check("memory_stop_after_A2S6A", "STOP after A2-S6A" in docs["MEMORY.md"].read_text(encoding="utf-8"))
    check("historical_a2s5_receipts_unchanged",
          sha(PAPER / "A2S5_FROZEN_EXPERIMENT_CONFIG.json") == cfg["input_pins"]["a2s5_frozen_config_sha256"]
          and sha(PAPER / "A2S5_SCIENTIFIC_REPORT.md") == cfg["input_pins"]["a2s5_scientific_report_sha256"]
          and sha(RECEIPTS / "A2S5_EXPERIMENT_RESULTS_RECEIPT.json") == cfg["input_pins"]["a2s5_experiment_results_receipt_sha256"])
    all_ok = all(c["passed"] for c in checks)
    self_cpu = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    receipt = {
        "schema_version": "paper_a_a2s6a_final_verification_receipt_v1",
        "status": "A2_S6A_COMPLETE_VERIFIED_STOP_AFTER_A2S6A" if all_ok else "A2S6A_FINAL_VERIFICATION_FAILED",
        "all_checks_passed": bool(all_ok), "date": "2026-12-23", "starting_head": EXPECTED_HEAD,
        "checks_total": len(checks), "checks_passed": sum(1 for c in checks if c["passed"]), "checks": checks,
        "frozen_config_sha256": sha(cfg_p),
        "receipt_hashes": {name: sha(RECEIPTS / f"A2S6A_{name}_RECEIPT.json") for name in (
            "PREFLIGHT", "PROTOCOL_FREEZE", "ERRATUM_AUDIT", "MATH_VERIFICATION", "RECOVERY",
            "DIAGNOSTICS_RESULTS", "INDEPENDENT_VERIFICATION", "RESOURCE_ACCOUNTING")},
        "scientific_report": {"path": "acmmm/paper_a/A2S6A_SCIENTIFIC_REPORT.md", "sha256": sha(report_p), "bytes": report_p.stat().st_size},
        "erratum": {"path": "acmmm/paper_a/A2S6A_A2S5_REPORTING_ERRATUM.md", "sha256": sha(erratum_p)},
        "resource_summary": {"status": res["status"], "total_cpu_hours": res["cpu_seconds"]["total_cpu_hours"],
                             "gpu_hours": res["gpu_hours"], "transfer_bytes": res["transfer_bytes"],
                             "new_storage_gib": res["storage"]["new_storage_gib_total"]},
        "figures": [str(p.relative_to(ROOT)) for p in sorted((PAPER / "figures").glob("A2S6A_*.pdf"))],
        "final_verification_self_cpu_s": self_cpu,
        "final_verification_wall_s": float(time.time() - t0),
        "stop_boundary": "STOP after A2-S6A. No A2-S6B, extra data, sealed scoring, training, or historical protocol modification without separate approval.",
    }
    out = RECEIPTS / "A2S6A_FINAL_VERIFICATION_RECEIPT.json"
    out.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps({"status": receipt["status"], "checks_passed": receipt["checks_passed"],
                      "checks_total": receipt["checks_total"], "receipt_sha256": sha(out),
                      "failed_checks": [c["check"] for c in checks if not c["passed"]][:10]}, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
