"""A2-S7C final verification and stop-boundary receipt."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import os
import time
from pathlib import Path
from typing import Any

from acmmm.paper_a import a2s7c_common as c

P = c.PUBLIC_RECEIPT_DIR
PAPER = c.WORKTREE / "acmmm/paper_a"

REQUIRED_PUBLIC = [
    "A2S7C_FROZEN_EXPERIMENT_CONFIG.json",
    "A2S7C_SCIENTIFIC_REPORT.md",
    "A2S7C_MATHEMATICAL_APPENDIX.md",
    "A2S7C_AGGREGATE_TABLES.md",
    "A2S7C_OFFICIAL_SOURCE_PROVENANCE.md",
]
REQUIRED_RECEIPTS = [
    "A2S7C_PREFLIGHT_RECEIPT.json",
    "A2S7C_MATH_VERIFICATION_RECEIPT.json",
    "A2S7C_ARCHITECTURE_CONTROLS_RECEIPT.json",
    "A2S7C_BLIND_PILOT_RECEIPT.json",
    "A2S7C_PROTOCOL_FREEZE_RECEIPT.json",
    "A2S7C_ARCHITECTURE_TRAINING_RECEIPT.json",
    "A2S7C_PROJECTION_COMPUTATION_RECEIPT.json",
    "A2S7C_STATISTICAL_RESULTS_RECEIPT.json",
    "A2S7C_INDEPENDENT_VERIFICATION_RECEIPT.json",
    "A2S7C_RESOURCE_ACCOUNTING_RECEIPT.json",
    "A2S7C_VISUALIZATION_RECEIPT.json",
    "A2S7C_REPORT_GENERATION_RECEIPT.json",
]
FIGURES = [
    "A2S7C_fig1_kl_alignment.pdf",
    "A2S7C_fig2_LUG_cells.pdf",
    "A2S7C_fig3_teacher_quality_strata.pdf",
]


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    t0 = time.time()
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}
    failures: list[str] = []
    pre = _read(P / "A2S7C_PREFLIGHT_RECEIPT.json")
    mathr = _read(P / "A2S7C_MATH_VERIFICATION_RECEIPT.json")
    ctrl = _read(P / "A2S7C_ARCHITECTURE_CONTROLS_RECEIPT.json")
    pilot = _read(P / "A2S7C_BLIND_PILOT_RECEIPT.json")
    freeze = _read(P / "A2S7C_PROTOCOL_FREEZE_RECEIPT.json")
    trainr = _read(P / "A2S7C_ARCHITECTURE_TRAINING_RECEIPT.json")
    projr = _read(P / "A2S7C_PROJECTION_COMPUTATION_RECEIPT.json")
    stats = _read(P / "A2S7C_STATISTICAL_RESULTS_RECEIPT.json")
    indep = _read(P / "A2S7C_INDEPENDENT_VERIFICATION_RECEIPT.json")
    res = _read(P / "A2S7C_RESOURCE_ACCOUNTING_RECEIPT.json")
    viz = _read(P / "A2S7C_VISUALIZATION_RECEIPT.json")
    repgen = _read(P / "A2S7C_REPORT_GENERATION_RECEIPT.json")
    cfg_path = PAPER / "A2S7C_FROZEN_EXPERIMENT_CONFIG.json"

    checks["preflight_verified"] = bool(pre.get("status") == "A2S7C_PREFLIGHT_VERIFIED" and pre.get("all_checks_passed"))
    checks["math_verified"] = bool(mathr.get("status") == "A2S7C_MATH_VERIFIED" and mathr.get("all_checks_passed"))
    checks["architecture_controls_passed"] = bool(ctrl.get("status") == "A2S7C_ARCHITECTURE_CONTROLS_PASSED" and ctrl.get("all_checks_passed"))
    checks["blind_pilot_passed_before_freeze"] = bool(pilot.get("status") == "A2S7C_BLIND_PILOT_COMPLETED" and pilot.get("all_checks_passed"))
    checks["protocol_frozen_before_outcomes"] = bool(
        freeze.get("status") == "A2S7C_PROTOCOL_FROZEN_BEFORE_TRAINING_OR_PROJECTION_OUTCOMES" and
        freeze.get("all_checks_passed") and freeze.get("new_training_or_projection_outcomes_computed_before_freeze") is False)
    checks["architecture_training_complete"] = bool(
        trainr.get("status") == "A2S7C_ARCHITECTURES_TRAINED" and trainr.get("all_checks_passed") and
        trainr.get("n_outer_models") == (4 * 5 + 2 * 10) * 7 * 3)
    checks["projections_complete"] = bool(
        projr.get("status") == "A2S7C_PROJECTIONS_COMPUTED" and projr.get("all_checks_passed") and
        projr.get("cases_completed") == projr.get("cases_expected"))
    checks["statistical_analysis_complete"] = bool(
        stats.get("status") == "A2S7C_STATISTICAL_ANALYSIS_COMPLETED" and stats.get("all_checks_passed") and
        stats["global"]["primary_cells_total"] == 96 and
        len([r for r in stats["cell_rows"] if r["arch"] in c.INTERACTION_ARCHS]) == 96 and
        len(stats["teacher_quality_strata_LG_rows"]) == 384)
    checks["independent_verification_passed"] = bool(
        indep.get("status") == "A2S7C_INDEPENDENT_VERIFICATION_VERIFIED" and indep.get("all_checks_passed") and
        indep.get("checks_passed") == indep.get("checks_total") and indep.get("zero_production_imports") is True)
    checks["resource_caps_within"] = bool(
        res.get("status") == "A2S7C_ALL_AUTHORIZED_CAPS_WITHIN" and res.get("all_checks_passed") and
        res.get("cpu_core_hours", 99) <= c.RESOURCE_CAPS["cpu_core_hours"] and
        res.get("gpu_hours", 99) <= c.RESOURCE_CAPS["gpu_hours"] and
        res.get("max_gpus_concurrent_or_allocated", 99) <= c.RESOURCE_CAPS["gpu_count_max"] and
        res.get("new_storage_bytes_accounted", 10**18) <= c.RESOURCE_CAPS["storage_bytes"])
    cfg_sha = c.sha_file(cfg_path)
    checks["config_hash_matches_freeze_and_receipts"] = bool(
        cfg_sha == freeze.get("frozen_config_sha256") == trainr.get("frozen_config_sha256") ==
        projr.get("frozen_config_sha256") == stats.get("frozen_config_sha256") == indep.get("config_sha256"))
    # cross-receipt hashes
    cross_ok = True
    pins = _read(cfg_path).get("input_pins", {})
    for key, fname in (("preflight_receipt_sha256", "A2S7C_PREFLIGHT_RECEIPT.json"),
                       ("math_verification_receipt_sha256", "A2S7C_MATH_VERIFICATION_RECEIPT.json"),
                       ("architecture_controls_receipt_sha256", "A2S7C_ARCHITECTURE_CONTROLS_RECEIPT.json"),
                       ("blind_pilot_receipt_sha256", "A2S7C_BLIND_PILOT_RECEIPT.json")):
        if pins.get(key) != c.sha_file(P / fname):
            cross_ok = False
    art = repgen.get("artifacts", {})
    for name, h in art.items():
        if not (PAPER / name).is_file() or c.sha_file(PAPER / name) != h:
            cross_ok = False
    for f in viz.get("figures", []):
        if not (PAPER / "figures" / f["file"]).is_file() or c.sha_file(PAPER / "figures" / f["file"]) != f["sha256"]:
            cross_ok = False
    if indep.get("config_sha256") != cfg_sha:
        cross_ok = False
    checks["cross_receipt_hashes_current"] = bool(cross_ok)

    missing = [n for n in REQUIRED_PUBLIC if not (PAPER / n).is_file()] + \
              [n for n in REQUIRED_RECEIPTS if not (P / n).is_file()] + \
              [n for n in ["tests/test_a2s7c_qualification.py"] if not (PAPER / n).is_file()]
    checks["required_public_artifacts_present"] = len(missing) == 0
    if missing:
        failures.append(f"missing artifacts: {missing}")
    fig_paths = [PAPER / "figures" / n for n in FIGURES]
    fig_ok = all(p.is_file() and p.stat().st_size > 5000 and p.read_bytes()[:5] == b"%PDF-" for p in fig_paths)
    fig_ok = fig_ok and all(b"/Subtype /Image" not in p.read_bytes() for p in fig_paths)
    checks["three_vector_figures_present"] = bool(fig_ok)
    details["figure_bytes"] = {n: (p.stat().st_size if p.is_file() else 0) for n, p in zip(FIGURES, fig_paths)}

    forbidden = (".png", ".pth", "weights/torch/hub", "/panfs", "acmmm-data", "home/jiangm5")
    scan_files = [cfg_path, PAPER / "A2S7C_MATHEMATICAL_APPENDIX.md", PAPER / "A2S7C_SCIENTIFIC_REPORT.md",
                  PAPER / "A2S7C_AGGREGATE_TABLES.md", PAPER / "A2S7C_OFFICIAL_SOURCE_PROVENANCE.md"] + \
                 sorted(P.glob("A2S7C_*.json"))
    unsafe = []
    for p in scan_files:
        txt = p.read_text(encoding="utf-8")
        for bad in forbidden:
            if bad in txt:
                unsafe.append({"file": p.name, "token": bad})
    checks["public_safe_scan_clean"] = len(unsafe) == 0
    if unsafe:
        failures.append(f"public_safe_scan violations: {unsafe[:5]}")
    details["public_safe_violations"] = unsafe

    hist_ok = all((PAPER / rel).is_file() and c.sha_file(PAPER / rel) == exp
                  for rel, exp in c.PINNED_HISTORICAL_PUBLIC.items())
    checks["historical_public_artifacts_unchanged"] = bool(hist_ok)
    refs_ok = all((c.SOURCE_A2S6B_REFS / rel).is_file() and c.sha_file(c.SOURCE_A2S6B_REFS / rel) == exp
                  for rel, exp in c.PINNED_OFFICIAL_FILES.items())
    checks["official_reference_pins_intact"] = bool(refs_ok and pre["checks"]["official_reference_pins_verified"])
    checks["math_key_checks_all_true"] = bool(all(mathr["checks"].values()) and
                                              mathr["details"]["oracle"]["oracle_inequality_holds"] and
                                              mathr["details"]["kl"]["onehot_estimator_unbiased"])

    # Private artifact hygiene in public tree
    ext_bad = []
    for p in PAPER.rglob("*"):
        if p.is_file() and p.suffix in (".pt", ".pth", ".npz", ".npy", ".pkl"):
            ext_bad.append(str(p.relative_to(PAPER)))
    checks["no_private_data_artifacts_in_public_tree"] = len(ext_bad) == 0
    details["private_extension_files_in_public"] = ext_bad

    # Full regression suite
    logs_dir = c.stage() / "logs_v1"; logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / "full_suite_final.log"
    env = os.environ.copy()
    env.update({"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1"})
    proc = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "acmmm/paper_a/tests",
                           "-p", "test_*.py"], cwd=str(c.WORKTREE), env=env,
                          capture_output=True, text=True, timeout=600)
    log_path.write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
    combined = proc.stdout + "\n" + proc.stderr
    m = re.search(r"Ran (\d+) tests", combined)
    n_tests = int(m.group(1)) if m else 0
    test_ok = proc.returncode == 0 and m is not None and combined.rstrip().endswith("OK")
    checks["full_paper_a_regression_suite"] = bool(test_ok)
    details["tests"] = {"ran": n_tests, "ok": test_ok, "returncode": proc.returncode}
    if not test_ok:
        failures.append("full Paper A unittest suite failed")

    checks["stop_boundary_recorded"] = all(
        "STOP after A2-S7C" in str(x.get("stop_boundary", ""))
        for x in (freeze, trainr, projr, stats, indep, res))

    all_ok = all(checks.values())
    artifact_hashes = {}
    for p in ([PAPER / n for n in REQUIRED_PUBLIC] + [P / n for n in REQUIRED_RECEIPTS] + fig_paths +
              [PAPER / "tests/test_a2s7c_qualification.py"]):
        if p.is_file():
            artifact_hashes[p.name] = c.sha_file(p)
    details["artifact_sha256"] = artifact_hashes
    details["statuses"] = {
        "preflight": pre["status"], "math": mathr["status"], "controls": ctrl["status"],
        "pilot": pilot["status"], "protocol_freeze": freeze["status"],
        "training": trainr["status"], "projections": projr["status"],
        "analysis": stats["status"], "independent": indep["status"], "resource": res["status"],
        "visualization": viz["status"], "report": repgen["status"],
    }
    receipt = {
        "schema_version": "paper_a_a2s7c_final_verification_receipt_v1",
        "status": "A2_S7C_COMPLETE_VERIFIED_STOP_AFTER_A2S7C" if all_ok else "A2_S7C_FINAL_VERIFICATION_FAILED",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD, "branch": c.BRANCH,
        "frozen_config_sha256": cfg_sha,
        "checks_total": len(checks), "checks_passed": sum(1 for v in checks.values() if v),
        "all_checks_passed": bool(all_ok), "checks": checks, "details": details,
        "failures": failures,
        "tests": {"full_paper_a_suite": f"{n_tests}/{n_tests}" if test_ok else "failed",
                  "a2s7c_specific_file": "tests/test_a2s7c_qualification.py"},
        "resource_summary": {k: res.get(k) for k in (
            "cpu_core_hours", "gpu_hours", "max_gpus_concurrent_or_allocated", "transfer_bytes",
            "new_storage_gib", "attempts_total", "attempts_failed", "package_installs")},
        "stop_boundary": "STOP after A2-S7C; no sealed evaluation, reserve access, additional experiments, new data/backbones, or manuscript preparation without separate explicit approval.",
        "timing": {"final_verification_cpu_s": c.process_cpu_seconds(),
                   "final_verification_wall_s": float(time.time() - t0)},
    }
    out = P / "A2S7C_FINAL_VERIFICATION_RECEIPT.json"
    c.write_json(out, receipt)
    print(json.dumps({"status": receipt["status"],
                      "checks_passed": receipt["checks_passed"], "checks_total": receipt["checks_total"],
                      "failed": [k for k, v in checks.items() if not v],
                      "tests_ran": n_tests, "receipt_sha256": c.sha_file(out)}, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
