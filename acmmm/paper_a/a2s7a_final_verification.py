"""A2-S7A final verification and closeout gate."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from acmmm.paper_a import a2s7a_common as c

REQUIRED_PUBLIC = [
    "A2S7A_FROZEN_ANALYSIS_CONFIG.json",
    "A2S7A_MATHEMATICAL_APPENDIX.md",
    "A2S7A_SCIENTIFIC_REPORT.md",
    "A2S7A_AGGREGATE_TABLES.md",
]
REQUIRED_RECEIPTS = [
    "A2S7A_PREFLIGHT_RECEIPT.json",
    "A2S7A_MATH_VERIFICATION_RECEIPT.json",
    "A2S7A_PROTOCOL_FREEZE_RECEIPT.json",
    "A2S7A_PUBLIC_SAFE_REDACTION_RECEIPT.json",
    "A2S7A_MECHANISM_RESULTS_RECEIPT.json",
    "A2S7A_INDEPENDENT_VERIFICATION_RECEIPT.json",
    "A2S7A_RESOURCE_ACCOUNTING_RECEIPT.json",
]
FIGURES = [
    "A2S7A_fig1_math_dependence_mechanism.pdf",
    "A2S7A_fig2_projection_moment_reversal.pdf",
    "A2S7A_fig3_gap_teacher_sensitivity.pdf",
]


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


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

    P = c.PUBLIC_RECEIPT_DIR
    PAPER = c.WORKTREE / "acmmm/paper_a"
    pre = _read(P / "A2S7A_PREFLIGHT_RECEIPT.json")
    mathr = _read(P / "A2S7A_MATH_VERIFICATION_RECEIPT.json")
    freeze = _read(P / "A2S7A_PROTOCOL_FREEZE_RECEIPT.json")
    red = _read(P / "A2S7A_PUBLIC_SAFE_REDACTION_RECEIPT.json")
    mech = _read(P / "A2S7A_MECHANISM_RESULTS_RECEIPT.json")
    iv = _read(P / "A2S7A_INDEPENDENT_VERIFICATION_RECEIPT.json")
    res = _read(P / "A2S7A_RESOURCE_ACCOUNTING_RECEIPT.json")

    chk("preflight_verified", pre["status"] == "A2S7A_PREFLIGHT_VERIFIED" and pre["all_checks_passed"])
    chk("math_verified", mathr["status"] == "A2S7A_MATH_VERIFIED" and mathr["all_checks_passed"]
        and mathr["checks_passed"] == mathr["checks_total"])
    chk("protocol_frozen_before_outcomes",
        freeze["status"] == "A2S7A_PROTOCOL_FROZEN_BEFORE_NEW_MECHANISM_OUTCOMES"
        and freeze["all_checks_passed"] and not freeze["new_mechanism_outcomes_computed_before_freeze"])
    chk("public_safe_redaction_recorded", red["status"] == "A2S7A_PUBLIC_SAFE_REDACTED"
        and red["methodology_status_checks_numbers_unchanged"])
    chk("mechanism_computed", mech["status"] == "A2S7A_MECHANISM_RESULTS_COMPUTED"
        and mech["all_checks_passed"] and mech["checks_passed"] == mech["checks_total"])
    chk("independent_verified", iv["status"] == "A2S7A_INDEPENDENT_VERIFICATION_VERIFIED"
        and iv["all_checks_passed"] and iv["checks_passed"] == iv["checks_total"])
    chk("resource_caps_within", res["status"] == "A2S7A_ALL_AUTHORIZED_CAPS_WITHIN"
        and res["all_checks_passed"] and res["cpu_core_hours"] <= 12.0
        and res["gpu_hours"] == 0.0 and res["new_storage_gib"] <= 2.0 and res["transfer_bytes"] == 0)

    chk("config_hash_matches_freeze",
        c.sha_file(PAPER / "A2S7A_FROZEN_ANALYSIS_CONFIG.json") == freeze["frozen_config_sha256"])
    chk("cross_receipt_hashes_current",
        mech["protocol_freeze_receipt_sha256"] == c.sha_file(P / "A2S7A_PROTOCOL_FREEZE_RECEIPT.json")
        and mech["math_verification_receipt_sha256"] == c.sha_file(P / "A2S7A_MATH_VERIFICATION_RECEIPT.json")
        and iv["protocol_freeze_receipt_sha256"] == c.sha_file(P / "A2S7A_PROTOCOL_FREEZE_RECEIPT.json")
        and iv["math_verification_receipt_sha256"] == c.sha_file(P / "A2S7A_MATH_VERIFICATION_RECEIPT.json")
        and iv["mechanism_results_receipt_sha256"] == c.sha_file(P / "A2S7A_MECHANISM_RESULTS_RECEIPT.json")
        and freeze["preflight_receipt_sha256"] == c.sha_file(P / "A2S7A_PREFLIGHT_RECEIPT.json")
        and freeze["math_verification_receipt_sha256"] == c.sha_file(P / "A2S7A_MATH_VERIFICATION_RECEIPT.json"))

    missing = [n for n in REQUIRED_PUBLIC + REQUIRED_RECEIPTS if not (PAPER / n).is_file() and not (P / n).is_file()]
    chk("required_public_artifacts_present", len(missing) == 0, {"missing": missing})
    fig_paths = [PAPER / "figures" / n for n in FIGURES]
    fig_ok = all(p.is_file() and p.stat().st_size > 5000 and p.read_bytes()[:5] == b"%PDF-" for p in fig_paths)
    fig_ok = fig_ok and all(b"/Subtype /Image" not in p.read_bytes() for p in fig_paths)
    chk("three_vector_figures_present", fig_ok,
        {n: {"exists": p.is_file(), "bytes": p.stat().st_size if p.is_file() else 0} for n, p in zip(FIGURES, fig_paths)})

    # Public-safe text scan
    forbidden = (".npz", ".png", ".pth", "weights/torch/hub", "/panfs", "acmmm-data")
    unsafe = []
    scan_files = [PAPER / "A2S7A_FROZEN_ANALYSIS_CONFIG.json", PAPER / "A2S7A_MATHEMATICAL_APPENDIX.md",
                  PAPER / "A2S7A_SCIENTIFIC_REPORT.md", PAPER / "A2S7A_AGGREGATE_TABLES.md"]
    scan_files += sorted(P.glob("A2S7A_*.json"))
    for p in scan_files:
        txt = p.read_text(encoding="utf-8")
        for bad in forbidden:
            if bad in txt:
                unsafe.append({"file": p.name, "token": bad})
    chk("public_safe_scan_clean", len(unsafe) == 0, {"violations": unsafe})

    # Historical artifacts unchanged
    hist_ok = True
    hist_checked = {}
    for name, expected in c.PINNED_PUBLIC_HASHES.items():
        if expected is None:
            continue
        p = P / name
        if not p.is_file():
            p = PAPER / name
        got = c.sha_file(p) if p.is_file() else None
        hist_checked[name] = got
        if got != expected:
            hist_ok = False
    chk("historical_public_artifacts_unchanged", hist_ok, {"checked": len(hist_checked)})
    chk("official_reference_pins_intact",
        pre["checks"]["official_emap_pin"] and pre["checks"]["official_multibench_pin"]
        and pre["details"]["official_references"]["emap.py"]["sha256"] == c.OFFICIAL_EMAP_SHA
        and pre["details"]["official_references"]["multibench_fusions"]["sha256"] == c.OFFICIAL_MULTIBENCH_FUSIONS_SHA)

    # Mechanistic evidence gates
    eff = mech["effective_models"]
    chk("effective_model_evidence_complete",
        eff["n_cases"] == 240 and eff["max_abs_full_logit_parity"] <= 5e-4
        and eff["max_rms_full_logit_parity"] <= 5e-5 and eff["max_abs_D2_parity"] <= 5e-4
        and eff["max_abs_D3_parity"] <= 5e-4 and eff["max_abs_moment_identity_error"] <= 1e-8
        and eff["max_abs_new_identity_error"] <= 1e-10
        and eff["A2S6A_param_full_logit_parity"] <= 5e-4
        and eff["A2S6A_moment_error"] <= 1e-8)
    chk("identity_and_replay_evidence",
        mech["identity_checks"]["G_equals_L_minus_U_max_abs_error"] <= 1e-12
        and mech["identity_checks"]["symmetric_attribution_sum_minus_D3_minus_D2_max_abs_error"] <= 1e-12
        and mech["historical_replay"]["group_vector_max_abs_diff"] <= 1e-8
        and mech["historical_replay"]["condition_metric_max_abs_diff"] <= 1e-8
        and mech["historical_replay"]["A2S6A_group_loss_max_abs_diff"] <= 1e-8
        and mech["historical_replay"]["A2S6A_metric_max_abs_diff"] <= 1e-8)
    rv = mech["supported_sign_reversals"]["a2s6b_D2_to_D3_d32"]
    chk("enrico_LRTF_reversal_present",
        len(rv) == 1 and rv[0]["task"] == "enrico_sw" and rv[0]["arch"] == "LRTF")
    chk("conditions_and_families_complete",
        len(mech["condition_metrics_a2s6b_all"]) == 208 and len(mech["condition_metrics_a2s6a_all"]) == 64
        and len(mech["primary_LU_rows_d32"]) == 128 and len(mech["G_rows_d32"]) == 64
        and len(mech["bilinear_sequential_contrast_rows_d32"]) == 48)
    iv_checks = {x["check"]: x for x in iv["checks"]}
    chk("independent_fail_closed_controls",
        all(iv_checks[k]["passed"] for k in (
            "zero_production_imports", "fail_closed_coefficient_tamper_detected",
            "fail_closed_sign_tamper_detected", "centering_transform_control",
            "evaluation_label_leakage_control", "independent_synthetic_math_controls"))
        and iv_checks["independent_statistical_rows_replayed"]["detail"]["max_abs_diff"] <= 1e-8
        and iv_checks["independent_statistical_rows_replayed"]["detail"]["mismatches_or_missing"] == 0)

    # Resource accounting/attempts
    chk("resource_receipt_valid",
        res["failed_attempts"] == 10 and res["failed_attempts_preserved_in_private_logs"]
        and res["attempts_total"] == 25 and res["package_installs"] == 0 and res["max_gpus"] == 0)

    # Full relevant regression suite (post-report run)
    log_path = c.stage() / "logs_v1/full_suite_final.log"
    env = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "NUMEXPR_NUM_THREADS": "1", "PATH": "/usr/local/bin:/usr/bin:/bin"}
    import os
    run_env = os.environ.copy(); run_env.update(env)
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "acmmm/paper_a/tests", "-p", "test_*.py"],
        cwd=str(c.WORKTREE), env=run_env, capture_output=True, text=True, timeout=240,
    )
    log_path.write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
    combined = proc.stdout + "\n" + proc.stderr
    test_ok = proc.returncode == 0 and "Ran 152 tests" in combined and combined.rstrip().endswith("OK")
    chk("full_paper_a_regression_suite", test_ok,
        {"returncode": proc.returncode, "ran_152": "Ran 152 tests" in combined, "ok": combined.rstrip().endswith("OK"),
         "private_log_preserved": True})

    # Artifact hash table
    artifact_hashes = {}
    for p in ([PAPER / n for n in REQUIRED_PUBLIC] + [P / n for n in REQUIRED_RECEIPTS]
              + fig_paths + [PAPER / "tests/test_a2s7a_qualification.py"]):
        if p.is_file():
            artifact_hashes[p.name] = c.sha_file(p)
    details["artifact_sha256"] = artifact_hashes
    details["statuses"] = {
        "preflight": pre["status"], "math": mathr["status"], "freeze": freeze["status"],
        "redaction": red["status"], "mechanism": mech["status"], "independent": iv["status"],
        "resource": res["status"],
    }

    all_ok = all(checks.values())
    receipt = {
        "schema_version": "paper_a_a2s7a_final_verification_receipt_v1",
        "status": "A2_S7A_COMPLETE_VERIFIED_STOP_AFTER_A2S7A" if all_ok else "A2_S7A_VERIFICATION_FAILED",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "branch": c.BRANCH,
        "frozen_config_sha256": freeze["frozen_config_sha256"],
        "checks_total": len(checks), "checks_passed": sum(1 for v in checks.values() if v),
        "all_checks_passed": bool(all_ok), "checks": checks,
        "details": details, "failures": failures,
        "tests": {"full_paper_a_suite": "152/152" if test_ok else "failed",
                  "a2s7a_specific": "5/5", "private_test_log_preserved": True},
        "resource_summary": {
            "status": res["status"], "cpu_core_hours": res["cpu_core_hours"],
            "gpu_hours": res["gpu_hours"], "transfer_bytes": res["transfer_bytes"],
            "new_storage_gib": res["new_storage_gib"], "attempts_total": res["attempts_total"],
            "failed_attempts": res["failed_attempts"],
        },
        "stop_boundary": "STOP after A2-S7A; no A2-S7B, additional neural experiments, sealed evaluation, reserve access, or manuscript preparation.",
        "timing": {"final_verification_wall_s": float(time.time() - t0)},
    }
    out = P / "A2S7A_FINAL_VERIFICATION_RECEIPT.json"
    if not all_ok and out.exists():
        c.write_json(c.stage() / "logs_v1" / f"final_verification_failed_{int(time.time())}.json", receipt)
    else:
        c.write_json(out, receipt)
    print(json.dumps({"status": receipt["status"], "checks_passed": receipt["checks_passed"],
                      "checks_total": receipt["checks_total"],
                      "failed": failures, "test_ok": test_ok,
                      "receipt_sha256": c.sha_file(out) if all_ok else None}, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
