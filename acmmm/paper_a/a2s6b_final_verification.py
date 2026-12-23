"""A2-S6B final verification and closeout receipt."""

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
STAGE = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s6b")
EXPECTED_HEAD = "92c76d52518dffee9996c3ab4593c1cae3a484af"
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
    cfg_p = PAPER / "A2S6B_FROZEN_EXPERIMENT_CONFIG.json"; cfg = load(cfg_p)
    pre = load(RECEIPTS / "A2S6B_PREFLIGHT_RECEIPT.json")
    freeze = load(RECEIPTS / "A2S6B_PROTOCOL_FREEZE_RECEIPT.json")
    controls = load(RECEIPTS / "A2S6B_SYNTHETIC_CONTROLS_RECEIPT.json")
    train = load(RECEIPTS / "A2S6B_ARCHITECTURE_TRAINING_RECEIPT.json")
    proj = load(RECEIPTS / "A2S6B_PROJECTION_COMPUTATION_RECEIPT.json")
    stats = load(RECEIPTS / "A2S6B_STATISTICAL_RESULTS_RECEIPT.json")
    iv = load(RECEIPTS / "A2S6B_INDEPENDENT_VERIFICATION_RECEIPT.json")
    res = load(RECEIPTS / "A2S6B_RESOURCE_ACCOUNTING_RECEIPT.json")
    report_p = PAPER / "A2S6B_SCIENTIFIC_REPORT.md"
    test_summary_p = STAGE / "tests_v1/a2s6b_final_tests_private_v1.json"

    check("preflight_passed", pre.get("status") == "A2S6B_PREFLIGHT_PASS" and bool(pre.get("all_checks_passed")))
    check("starting_head_matches", cfg.get("starting_head") == EXPECTED_HEAD and pre.get("starting_head") == EXPECTED_HEAD)
    check("protocol_freeze_verified", freeze.get("status") == "A2S6B_PROTOCOL_FROZEN_BEFORE_TRAINING_OR_PROJECTION_OUTCOMES"
          and bool(freeze.get("all_checks_passed")) and freeze.get("frozen_config_sha256") == sha(cfg_p))
    check("synthetic_controls_passed", controls.get("status") == "A2S6B_SYNTHETIC_CONTROLS_PASSED" and bool(controls.get("all_checks_passed")))
    check("training_complete", train.get("status") == "A2S6B_ARCHITECTURES_TRAINED" and bool(train.get("all_checks_passed"))
          and train.get("selection_cases") == 240 and train.get("outer_model_cases") == 720)
    check("projection_computation_verified", proj.get("status") == "A2S6B_PROJECTIONS_COMPUTED" and bool(proj.get("all_checks_passed"))
          and proj.get("cases") == 480 and proj.get("d4_training_uses_labels") is False
          and proj.get("max_abs_ADD_D1_minus_teacher", 1.0) <= 1e-5)
    check("statistical_results_computed", stats.get("status") == "A2S6B_STATISTICAL_RESULTS_COMPUTED" and bool(stats.get("all_checks_passed"))
          and stats.get("G_identity_max_abs_error", 1.0) <= 1e-12
          and len(stats.get("condition_metrics", [])) > 100
          and len(stats.get("primary_family_rows_d32", [])) == 96
          and len(stats.get("G_family_rows_d32", [])) == 48
          and len(stats.get("D4_gap_contrast_rows_d32", [])) == 24)
    check("primary_classifications_present", "architecture_survival_classification" in stats.get("primary_classification_d32", {})
          and "dataset_transfer_classification" in stats.get("primary_classification_d32", {})
          and "projection_survival_classification" in stats.get("primary_classification_d32", {}))
    check("independent_verification_passed", iv.get("status") == "A2S6B_INDEPENDENT_VERIFICATION_VERIFIED"
          and bool(iv.get("all_checks_passed")) and iv.get("independent_production_imports") == 0
          and iv.get("production_modules_at_exit") == [])
    check("independent_hashes_current", iv.get("frozen_config_sha256") == sha(cfg_p)
          and iv.get("statistical_results_receipt_sha256") == sha(RECEIPTS / "A2S6B_STATISTICAL_RESULTS_RECEIPT.json")
          and iv.get("training_receipt_sha256") == sha(RECEIPTS / "A2S6B_ARCHITECTURE_TRAINING_RECEIPT.json"))
    check("independent_refits_and_controls",
          all(r.get("passed") for r in iv.get("representative_checks", []))
          and all(c.get("passed") for c in iv.get("controls_and_negative_controls", []))
          and all(c.get("detected") for c in iv.get("fail_closed_checks", []))
          and len(iv.get("fail_closed_checks", [])) >= 2)
    check("resource_all_caps_within", res.get("status") == "A2S6B_ALL_AUTHORIZED_CAPS_WITHIN" and bool(res.get("all_caps_within"))
          and all(bool(v) for v in res.get("checks", {}).values()))
    check("resource_caps_numeric", res.get("cpu_core_hours", {}).get("total_cpu_core_hours", 1e9) <= 24.0
          and res.get("gpu_hours", 1e9) <= 12.0 and res.get("max_gpus_per_attempt", 99) <= 2
          and res.get("transfer_bytes", 10**12) <= 200_000_000
          and res.get("storage", {}).get("new_storage_gib_total", 1e9) <= 4.0)
    check("failed_attempts_counted", res.get("attempts_count", 0) >= res.get("failed_attempts_count", 0))
    check("tests_summary_present", test_summary_p.is_file())
    if test_summary_p.is_file():
        ts = load(test_summary_p)
        check("a2s6b_tests_passed", ts["a2s6b_suite"]["tests"] > 0 and ts["a2s6b_suite"]["passed"] == ts["a2s6b_suite"]["tests"]
              and ts["a2s6b_suite"]["failed"] == 0)
        check("paper_a_complete_suite_passed", ts["paper_a_complete_suite"]["failed"] == 0
              and ts["paper_a_complete_suite"]["passed"] == ts["paper_a_complete_suite"]["tests"])
        logs_ok = True
        for key in ("a2s6b_suite", "paper_a_complete_suite"):
            lp = STAGE / ts[key]["log_path"]
            if not lp.is_file() or sha(lp) != ts[key]["log_sha256"]:
                logs_ok = False
        check("test_logs_hashed_and_present", logs_ok)
    report_text = report_p.read_text(encoding="utf-8") if report_p.is_file() else ""
    check("scientific_report_present", report_p.is_file() and len(report_text) > 18000, len(report_text))
    for phrase in ("CMU-MOSI", "Enrico", "UCI HAR", "CONCAT", "LRTF", "MIF", "EMAP", "D4",
                   "projection gap", "Limitations", "resource", "STOP after A2-S6B", "U < 0"):
        check(f"report_contains_{phrase.replace(' ', '_').replace('<','lt')}", phrase.lower() in report_text.lower())
    check("no_forbidden_public_tokens",
          not any(tok in cfg_p.read_text(encoding="utf-8") or tok in report_text for tok in FORBIDDEN_PUBLIC_TOKENS))
    bad_tok = []
    for p in list(RECEIPTS.glob("A2S6B_*.json")):
        txt = p.read_text(encoding="utf-8")
        if any(tok in txt for tok in FORBIDDEN_PUBLIC_TOKENS):
            bad_tok.append(p.name)
    check("public_receipts_no_forbidden_tokens", len(bad_tok) == 0, bad_tok)
    pub_files = [p for p in PAPER.glob("A2S6B*")] + [p for p in PAPER.glob("a2s6b*")] + [PAPER / "tests/test_a2s6b_qualification.py"]
    pub_files += list(RECEIPTS.glob("A2S6B_*.json"))
    figdir = PAPER / "figures"
    if figdir.exists():
        pub_files += list(figdir.glob("A2S6B_*"))
    check("no_raw_private_extensions_public_A2S6B",
          all(p.suffix.lower() not in (".npz", ".png", ".pth", ".pt", ".npy") for p in pub_files if p.is_file()))
    check("figures_present_pdf", figdir.exists() and len(list(figdir.glob("A2S6B_*.pdf"))) >= 3)
    docs = {
        "MEMORY.md": ROOT / "MEMORY.md", "AGENTS.md": ROOT / "AGENTS.md",
        "HANDOFF.md": ROOT / "acmmm/planning/HANDOFF.md", "DECISION_LOG.md": ROOT / "acmmm/planning/DECISION_LOG.md",
        "PROGRESS_TRACKER.md": ROOT / "acmmm/planning/PROGRESS_TRACKER.md",
        "DATA_STORAGE_LEDGER.md": ROOT / "acmmm/planning/DATA_STORAGE_LEDGER.md",
    }
    docs_ok = True; missing = []
    for name, p in docs.items():
        txt = p.read_text(encoding="utf-8") if p.is_file() else ""
        if "A2-S6B" not in txt and "A2S6B" not in txt:
            docs_ok = False; missing.append(name)
    check("planning_docs_updated", docs_ok, missing)
    check("memory_stop_after_A2S6B", "STOP after A2-S6B" in docs["MEMORY.md"].read_text(encoding="utf-8"))
    check("historical_receipts_unchanged",
          sha(PAPER / "A2S5_FROZEN_EXPERIMENT_CONFIG.json") == cfg["input_pins"]["a2s5_frozen_config_sha256"]
          and sha(PAPER / "A2S5_SCIENTIFIC_REPORT.md") == "f95fbcb9f52b164876b03c100f6c990495aa2ce92c037b9f7522ad3d760f60d5"
          and sha(RECEIPTS / "A2S6A_FINAL_VERIFICATION_RECEIPT.json") == cfg["input_pins"]["a2s6a_final_verification_receipt_sha256"]
          and sha(PAPER / "A2S6A_A2S5_REPORTING_ERRATUM.md") == cfg["input_pins"]["a2s6a_errata_sha256"])
    all_ok = all(c["passed"] for c in checks)
    self_cpu = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    receipt = {
        "schema_version": "paper_a_a2s6b_final_verification_receipt_v1",
        "status": "A2_S6B_COMPLETE_VERIFIED_STOP_AFTER_A2S6B" if all_ok else "A2S6B_FINAL_VERIFICATION_FAILED",
        "all_checks_passed": bool(all_ok), "date": "2026-12-23", "starting_head": EXPECTED_HEAD,
        "checks_total": len(checks), "checks_passed": sum(1 for c in checks if c["passed"]), "checks": checks,
        "frozen_config_sha256": sha(cfg_p),
        "receipt_hashes": {name: sha(RECEIPTS / f"A2S6B_{name}_RECEIPT.json") for name in (
            "PREFLIGHT", "PROTOCOL_FREEZE", "SYNTHETIC_CONTROLS", "ARCHITECTURE_TRAINING",
            "PROJECTION_COMPUTATION", "STATISTICAL_RESULTS", "INDEPENDENT_VERIFICATION", "RESOURCE_ACCOUNTING")},
        "scientific_report": {"path": "acmmm/paper_a/A2S6B_SCIENTIFIC_REPORT.md", "sha256": sha(report_p), "bytes": report_p.stat().st_size},
        "resource_summary": {"status": res["status"], "cpu_core_hours": res["cpu_core_hours"]["total_cpu_core_hours"],
                             "gpu_hours": res["gpu_hours"], "max_gpus": res["max_gpus_per_attempt"],
                             "transfer_bytes": res["transfer_bytes"],
                             "new_storage_gib": res["storage"]["new_storage_gib_total"]},
        "figures": [str(p.relative_to(ROOT)) for p in sorted((PAPER / "figures").glob("A2S6B_*.pdf"))],
        "final_verification_self_cpu_s": self_cpu,
        "final_verification_wall_s": float(time.time() - t0),
        "stop_boundary": "STOP after A2-S6B. No A2-S7, sealed evaluation, new datasets, training/backbone pretraining, LSMI, selector revival, or historical protocol modification without separate explicit approval.",
    }
    out = RECEIPTS / "A2S6B_FINAL_VERIFICATION_RECEIPT.json"; out.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps({"status": receipt["status"], "checks_passed": receipt["checks_passed"],
                      "checks_total": receipt["checks_total"], "receipt_sha256": sha(out),
                      "failed_checks": [c["check"] for c in checks if not c["passed"]][:10]}, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
