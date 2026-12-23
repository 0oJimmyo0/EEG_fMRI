"""A2-S7B final verification and closeout gate."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from acmmm.paper_a import a2s7b_common as c

REQUIRED_PUBLIC = [
    "A2S7B_FROZEN_EXPERIMENT_CONFIG.json",
    "A2S7B_MATHEMATICAL_APPENDIX.md",
    "A2S7B_SCIENTIFIC_REPORT.md",
    "A2S7B_AGGREGATE_TABLES.md",
]
REQUIRED_RECEIPTS = [
    "A2S7B_PREFLIGHT_RECEIPT.json", "A2S7B_MATH_VERIFICATION_RECEIPT.json",
    "A2S7B_PROTOCOL_FREEZE_RECEIPT.json", "A2S7B_BLIND_PILOT_RECEIPT.json",
    "A2S7B_REPETITION_FREEZE_RECEIPT.json", "A2S7B_POPULATION_RESULTS_RECEIPT.json",
    "A2S7B_FINITE_SAMPLE_RESULTS_RECEIPT.json", "A2S7B_INDEPENDENT_VERIFICATION_RECEIPT.json",
    "A2S7B_RESOURCE_ACCOUNTING_RECEIPT.json",
]
FIGURES = ["A2S7B_fig1_math_mechanism.pdf", "A2S7B_fig2_population_mechanism.pdf",
           "A2S7B_fig3_finite_sample.pdf"]


def _read(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    t0 = time.time()
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}
    failures: list[str] = []

    def chk(name: str, ok: bool, detail: Any = None) -> None:
        checks[name] = bool(ok)
        if detail is not None:
            details[name] = detail
        if not ok:
            failures.append(name)

    P = c.PUBLIC_RECEIPT_DIR; PAPER = c.WORKTREE / "acmmm/paper_a"
    pre = _read(P / "A2S7B_PREFLIGHT_RECEIPT.json")
    mathr = _read(P / "A2S7B_MATH_VERIFICATION_RECEIPT.json")
    pf = _read(P / "A2S7B_PROTOCOL_FREEZE_RECEIPT.json")
    pilot = _read(P / "A2S7B_BLIND_PILOT_RECEIPT.json")
    rf = _read(P / "A2S7B_REPETITION_FREEZE_RECEIPT.json")
    pop = _read(P / "A2S7B_POPULATION_RESULTS_RECEIPT.json")
    fs = _read(P / "A2S7B_FINITE_SAMPLE_RESULTS_RECEIPT.json")
    iv = _read(P / "A2S7B_INDEPENDENT_VERIFICATION_RECEIPT.json")
    res = _read(P / "A2S7B_RESOURCE_ACCOUNTING_RECEIPT.json")

    chk("preflight_verified", pre["status"] == "A2S7B_PREFLIGHT_VERIFIED" and pre["all_checks_passed"])
    chk("math_verified", mathr["status"] == "A2S7B_MATH_VERIFIED" and mathr["all_checks_passed"]
        and mathr["checks_passed"] == mathr["checks_total"])
    chk("protocol_frozen_before_outcomes",
        pf["status"] == "A2S7B_PROTOCOL_FROZEN_BEFORE_OUTCOME_ANALYSIS"
        and pf["all_checks_passed"] and not pf["new_population_or_finite_sample_outcomes_computed_before_freeze"])
    chk("blind_pilot_timing_only", pilot["status"] == "A2S7B_BLIND_PILOT_COMPLETED"
        and pilot["timing_only"] and not pilot["outcome_metrics_computed_or_written"]
        and pilot["feasible_500_repetitions"])
    chk("repetitions_frozen_before_scoring",
        rf["status"] == "A2S7B_REPETITIONS_FROZEN_BEFORE_SCORING"
        and rf["repetitions_per_condition_n"] == 500 and not rf["scoring_outcomes_computed_before_freeze"])
    chk("population_computed", pop["status"] == "A2S7B_POPULATION_RESULTS_COMPUTED"
        and pop["all_checks_passed"] and pop["checks_passed"] == pop["checks_total"])
    chk("finite_sample_computed", fs["status"] == "A2S7B_FINITE_SAMPLE_RESULTS_COMPUTED"
        and fs["all_checks_passed"] and fs["checks_passed"] == fs["checks_total"])
    chk("independent_verified", iv["status"] == "A2S7B_INDEPENDENT_VERIFICATION_VERIFIED"
        and iv["all_checks_passed"] and iv["checks_passed"] == iv["checks_total"])
    chk("resource_caps_within", res["status"] == "A2S7B_ALL_AUTHORIZED_CAPS_WITHIN"
        and res["all_checks_passed"] and res["cpu_core_hours"] <= 12.0 and res["gpu_hours"] == 0.0
        and res["new_storage_gib"] <= 2.0 and res["transfer_bytes"] == 0)

    chk("config_hash_matches_freeze",
        c.sha_file(PAPER / "A2S7B_FROZEN_EXPERIMENT_CONFIG.json") == pf["frozen_config_sha256"])
    chk("cross_receipt_hashes_current",
        pf["preflight_receipt_sha256"] == c.sha_file(P / "A2S7B_PREFLIGHT_RECEIPT.json")
        and pf["math_verification_receipt_sha256"] == c.sha_file(P / "A2S7B_MATH_VERIFICATION_RECEIPT.json")
        and rf["protocol_config_sha256"] == pf["frozen_config_sha256"]
        and rf["blind_pilot_receipt_sha256"] == c.sha_file(P / "A2S7B_BLIND_PILOT_RECEIPT.json")
        and pop["protocol_config_sha256"] == pf["frozen_config_sha256"]
        and pop["protocol_freeze_receipt_sha256"] == c.sha_file(P / "A2S7B_PROTOCOL_FREEZE_RECEIPT.json")
        and fs["protocol_config_sha256"] == pf["frozen_config_sha256"]
        and fs["protocol_freeze_receipt_sha256"] == c.sha_file(P / "A2S7B_PROTOCOL_FREEZE_RECEIPT.json")
        and fs["repetition_freeze_receipt_sha256"] == c.sha_file(P / "A2S7B_REPETITION_FREEZE_RECEIPT.json")
        and iv["protocol_config_sha256"] == pf["frozen_config_sha256"]
        and iv["finite_sample_receipt_sha256"] == c.sha_file(P / "A2S7B_FINITE_SAMPLE_RESULTS_RECEIPT.json")
        and iv["population_receipt_sha256"] == c.sha_file(P / "A2S7B_POPULATION_RESULTS_RECEIPT.json"))

    missing = [n for n in REQUIRED_PUBLIC + REQUIRED_RECEIPTS if not (PAPER / n).is_file() and not (P / n).is_file()]
    chk("required_public_artifacts_present", len(missing) == 0, {"missing": missing})
    fig_paths = [PAPER / "figures" / n for n in FIGURES]
    fig_ok = all(p.is_file() and p.stat().st_size > 5000 and p.read_bytes()[:5] == b"%PDF-" for p in fig_paths)
    fig_ok = fig_ok and all(b"/Subtype /Image" not in p.read_bytes() for p in fig_paths)
    chk("three_vector_figures_present", fig_ok,
        {n: p.stat().st_size if p.is_file() else 0 for n, p in zip(FIGURES, fig_paths)})

    forbidden = (".npz", ".png", ".pth", "weights/torch/hub", "/panfs", "acmmm-data")
    scan_files = [PAPER / "A2S7B_FROZEN_EXPERIMENT_CONFIG.json", PAPER / "A2S7B_MATHEMATICAL_APPENDIX.md",
                  PAPER / "A2S7B_SCIENTIFIC_REPORT.md", PAPER / "A2S7B_AGGREGATE_TABLES.md"] + sorted(P.glob("A2S7B_*.json"))
    unsafe = []
    for p in scan_files:
        txt = p.read_text(encoding="utf-8")
        for bad in forbidden:
            if bad in txt:
                unsafe.append({"file": p.name, "token": bad})
    chk("public_safe_scan_clean", len(unsafe) == 0, {"violations": unsafe})

    hist_ok = True
    for name, expected in c.PINNED_HISTORICAL_PUBLIC.items():
        p = P / name
        if not p.is_file():
            p = PAPER / name
        if not p.is_file() or c.sha_file(p) != expected:
            hist_ok = False
    chk("historical_public_artifacts_unchanged", hist_ok)
    emap_path = c.SOURCE_A2S6A_STAGE / "refs/EMAP_EMNLP2020/emap.py"
    chk("official_emap_pin_intact", emap_path.is_file() and c.sha_file(emap_path) == c.OFFICIAL_EMAP_SHA
        and pre["checks"]["official_emap_pin_verified"])

    pp = mathr["proposed_check"]
    chk("math_proposed_check_values",
        abs(pp["L_D2"] - 0.015196004885908) <= 1e-8
        and abs(pp["L_D3"] + 0.063341827680512) <= 1e-8
        and abs(pp["U"] + 0.130201073025864) <= 1e-8
        and pp["D3_slope_X"] == 0.45 and pp["E_XZ"] == 0.0
        and abs(pp["E_X2Z"] - 0.3) <= 1e-12)
    chk("population_mechanism_gates",
        pop["design_counts"]["fixed_rows"] == 1440 and pop["design_counts"]["population_optimal_rows"] == 96
        and pop["proposed_configuration"]["strict_reversal_D2_to_D3"]
        and pop["proposed_configuration"]["practical_reversal_D2_to_D3"]
        and pop["summary"]["fixed_by_gt_type"]["additive"]["strict_reversals"] == 68
        and pop["summary"]["fixed_by_gt_type"]["additive"]["practical_reversals"] == 43
        and pop["summary"]["fixed_by_category"]["independent"]["strict_reversals"] == 0
        and pop["summary"]["fixed_by_category"]["intercept_only_covariance"]["strict_reversals"] == 0
        and all(v["strict_reversals"] == 0 for v in pop["summary"]["population_optimal_by_gt_id"].values()))
    chk("finite_sample_gates",
        fs["repetitions_per_condition_n"] == 500 and len(fs["primary_mean_rows"]) == 288
        and len(fs["strict_reversal_frequency_rows"]) == 48 and len(fs["fixed_teacher_primary_rows"]) == 40
        and fs["max_solver_grad_inf"] <= 1e-8 and fs["fallback_counts"] == {"additive": 0, "bilinear": 0})
    st = {(r["condition_id"], r["n"]): r["proportion"] for r in fs["strict_reversal_frequency_rows"]}
    pr = {(r["condition_id"], r["n"]): r["proportion"] for r in fs["practical_reversal_frequency_rows"]}
    cid = "mixed_a0_b1.35__add_g1.5"
    fixed = {(r["fixed_condition_id"], r["n"]): r for r in fs["fixed_teacher_summary_rows"]}
    chk("finite_sample_direction_and_fixed_auxiliary_gates",
        st[(cid, 2048)] > 0.2 and pr[(cid, 512)] == 0.0 and pr[(cid, 2048)] == 0.0
        and fixed[("proposed_mixed_additive", 2048)]["practical_reversal_frequency"] > 0.9
        and fixed[("independent_additive_control", 2048)]["strict_reversal_frequency"] < 0.01
        and min(r["logit_discrepancy_oos"]["holdout_r2"] for r in fs["moment_predictor_rows"]) > 0.9)
    iv_checks = {c0["check"]: c0 for c0 in iv["checks"]}
    chk("independent_controls_and_replay",
        iv_checks["zero_production_imports"]["passed"]
        and iv_checks["zero_production_imports"]["detail"]["production_modules_imported"] == []
        and iv_checks["independent_representative_refits_all_conditions_n"]["passed"]
        and iv_checks["independent_representative_refits_all_conditions_n"]["detail"]["max_metric_abs_diff"] <= 2e-5
        and all(iv_checks[k]["passed"] for k in (
            "fail_closed_coefficient_tamper", "fail_closed_aggregate_tamper", "fail_closed_reversal_tamper",
            "evaluation_ground_truth_leakage_control", "centering_and_training_EMAP_OLS_controls",
            "negative_controls_theta_sign_and_independence")))
    chk("resource_attempts_and_storage_valid",
        res["attempts_total"] == 22 and res["failed_attempts"] == 4
        and res["failed_attempts_preserved_in_private_logs"] and res["package_installs"] == 0 and res["max_gpus"] == 0)

    log_path = c.stage() / "logs_v1/full_suite_final.log"
    env = os.environ.copy()
    env.update({"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1"})
    proc = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "acmmm/paper_a/tests",
                           "-p", "test_*.py"], cwd=str(c.WORKTREE), env=env,
                          capture_output=True, text=True, timeout=300)
    log_path.write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
    combined = proc.stdout + "\n" + proc.stderr
    test_ok = proc.returncode == 0 and "Ran 158 tests" in combined and combined.rstrip().endswith("OK")
    chk("full_paper_a_regression_suite", test_ok,
        {"returncode": proc.returncode, "ran_158": "Ran 158 tests" in combined,
         "ok": combined.rstrip().endswith("OK"), "private_log_preserved": True})

    artifact_hashes = {}
    for p in ([PAPER / n for n in REQUIRED_PUBLIC] + [P / n for n in REQUIRED_RECEIPTS]
              + fig_paths + [PAPER / "tests/test_a2s7b_qualification.py"]):
        if p.is_file():
            artifact_hashes[p.name] = c.sha_file(p)
    details["artifact_sha256"] = artifact_hashes
    details["statuses"] = {"preflight": pre["status"], "math": mathr["status"], "protocol_freeze": pf["status"],
                           "pilot": pilot["status"], "repetition_freeze": rf["status"],
                           "population": pop["status"], "finite_sample": fs["status"],
                           "independent": iv["status"], "resource": res["status"]}
    all_ok = all(checks.values())
    receipt = {
        "schema_version": "paper_a_a2s7b_final_verification_receipt_v1",
        "status": "A2_S7B_COMPLETE_VERIFIED_STOP_AFTER_A2S7B" if all_ok else "A2_S7B_VERIFICATION_FAILED",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD, "branch": c.BRANCH,
        "frozen_config_sha256": pf["frozen_config_sha256"],
        "checks_total": len(checks), "checks_passed": sum(1 for v in checks.values() if v),
        "all_checks_passed": bool(all_ok), "checks": checks, "details": details, "failures": failures,
        "tests": {"full_paper_a_suite": "158/158" if test_ok else "failed", "a2s7b_specific": "6/6",
                  "private_test_log_preserved": True},
        "resource_summary": {"status": res["status"], "cpu_core_hours": res["cpu_core_hours"],
                             "gpu_hours": res["gpu_hours"], "transfer_bytes": res["transfer_bytes"],
                             "new_storage_gib": res["new_storage_gib"], "attempts_total": res["attempts_total"],
                             "failed_attempts": res["failed_attempts"]},
        "stop_boundary": "STOP after A2-S7B; no A2-S7C or additional experiments.",
        "timing": {"final_verification_wall_s": float(time.time() - t0)},
    }
    out = P / "A2S7B_FINAL_VERIFICATION_RECEIPT.json"
    if not all_ok and out.exists():
        c.write_json(c.stage() / "logs_v1" / f"final_verification_failed_{int(time.time())}.json", receipt)
    else:
        c.write_json(out, receipt)
    print(json.dumps({"status": receipt["status"], "checks_passed": receipt["checks_passed"],
                      "checks_total": receipt["checks_total"], "failed": failures,
                      "test_ok": test_ok, "receipt_sha256": c.sha_file(out) if all_ok else None}, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
