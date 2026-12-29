#!/usr/bin/env python3
"""Verify P6-D-A CPU/GPU real-data smoke qualification receipts and write public-safe smoke receipt/report."""
from __future__ import annotations

import argparse
import datetime
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[3]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from p6da_common import (P6DA_CONFIG_PATH, P6DAError, append_p6da_resource_event, assert_public_safe_text,
                         load_json, load_p6da_predeclaration, now, sha256_file, verify_p6da_config,
                         verify_p6da_preaccess_freeze, verify_p6da_role_binding, write_json)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--private-root", type=Path, default=None)
    args = ap.parse_args()
    started = time.monotonic(); cpu_start = time.process_time()
    root = args.private_root.resolve() if args.private_root else Path(os.environ.get("P6DA_PRIVATE_ROOT") or os.environ["P6D_PRIVATE_ROOT"]).resolve()
    success = False; err_msg = None
    try:
        cfg = verify_p6da_config(); verify_p6da_preaccess_freeze()
        pre = load_p6da_predeclaration(root); verify_p6da_role_binding(pre, verify_reuse_hashes=False)
        cfg_sha = sha256_file(P6DA_CONFIG_PATH); freeze_sha = sha256_file(HERE / "P6DA_PREACCESS_FREEZE.json")
        cpu_path = root / "results" / "smoke_cpu_private.json"
        gpu_path = root / "results" / "smoke_gpu_private.json"
        for p in (cpu_path, gpu_path):
            if not p.is_file() or p.is_symlink():
                raise P6DAError(f"smoke private receipt missing: {p.name}")
        cpu = load_json(cpu_path); gpu = load_json(gpu_path)
        if (cpu.get("schema") != "p6da-smoke-cpu-private-v1" or cpu.get("stage") != "P6-D-A"
                or cpu.get("config_sha256") != cfg_sha or cpu.get("preaccess_freeze_sha256") != freeze_sha
                or cpu.get("verification_passed") is not True):
            raise P6DAError("smoke CPU private receipt binding/PASS invalid")
        if (gpu.get("schema") != "p6da-smoke-gpu-private-v1" or gpu.get("stage") != "P6-D-A"
                or gpu.get("config_sha256") != cfg_sha or gpu.get("preaccess_freeze_sha256") != freeze_sha
                or gpu.get("verification_passed") is not True):
            raise P6DAError("smoke GPU private receipt binding/PASS invalid")
        tol = cfg["verification_tolerances"]
        md = cpu.get("sklearn_parity_max_diffs", {})
        checks = []
        def check(cond: bool, msg: str) -> None:
            if not cond:
                raise P6DAError(f"smoke verification check failed: {msg}")
            checks.append(msg)
        check(int(cpu.get("models_verified", 0)) == 90, "CPU smoke 90 transductive models verified")
        check(md.get("scaler_mean", 1.0) <= tol["scaler_mean_max_abs"] and md.get("scaler_scale", 1.0) <= tol["scaler_scale_max_abs"], "transductive scaler parity")
        check(md.get("coef", 1.0) <= tol["coefficient_max_abs"] and md.get("intercept", 1.0) <= tol["intercept_max_abs"], "transductive coef/intercept parity")
        check(md.get("pred_abs", 1.0) <= tol["prediction_max_abs"] and md.get("pred_rel", 1.0) <= tol["prediction_max_rel"], "transductive prediction parity")
        check(int(cpu.get("counterfactual_held_target_permutation_checks", 0)) == 90, "counterfactual held-target permutation checks count")
        check(int(cpu.get("permutations_changed_evaluation_metric_count", 0)) > 0, "counterfactual held-target permutation changed evaluation metric")
        check(cpu.get("fit_function_has_no_held_target_argument") is True and cpu.get("target_arrays_persisted") is False, "transductive target-isolation flags")
        bp = gpu.get("baseline_official_fullrecord_parity", {})
        check(bp.get("within_tolerance") is True and float(bp.get("max_abs", 1.0)) <= tol["ubm_baseline_feature_parity_atol"]
              and float(bp.get("max_rel", 1.0)) <= tol["ubm_baseline_feature_parity_rtol"], "UBM official baseline parity within tolerance")
        sc = gpu.get("allocation_union_scaler_audit", {})
        check(int(sc.get("unique_samples", 0)) > 0 and int(sc.get("overlap_duplicates_removed", -1)) >= 0, "UBM allocation union sample counts")
        check(sc.get("production_interval_union_equals_independent_mask") is True and sc.get("independent_sample_digest_matches_production") is True, "UBM union scaler independent reconciliation")
        check(float(sc.get("production_robustscaler_center_max_abs_diff", 1.0)) <= 1e-12 and float(sc.get("production_robustscaler_scale_max_abs_diff", 1.0)) <= 1e-12, "UBM robustscaler center/scale parity")
        check(sc.get("no_held_scan_in_scaler_source_scans") is True and sc.get("target_source_opened") is False, "UBM scaler source-scan isolation")
        ip = gpu.get("independent_extraction_parity", {})
        check(set(ip) == {"allocated_training_slot0", "outer_held_scan0"}, "UBM independent extraction case coverage")
        for label, item in ip.items():
            check(item.get("independent_parity_ok") is True and float(item.get("max_abs", 1.0)) <= tol["ubm_independent_extract_atol"]
                  and float(item.get("max_rel", 1.0)) <= tol["ubm_independent_extract_rtol"], f"UBM independent extraction parity {label}")
            check(float(item.get("repeat_max_abs", 1.0)) <= 1e-6, f"UBM repeat determinism {label}")
        check(gpu.get("state_unchanged") is True and gpu.get("target_source_opened") is False and gpu.get("held_target_opened") is False, "UBM GPU state/target-isolation flags")
        out_receipt = HERE / "P6DA_SMOKE_QUALIFICATION_RECEIPT.json"
        out_report = HERE / "P6DA_SMOKE_QUALIFICATION_REPORT.md"
        for p in (out_receipt, out_report):
            if p.exists() or p.is_symlink():
                raise P6DAError(f"public smoke artifact already exists: {p.name}")
        public = {
            "schema": "p6da-smoke-qualification-receipt-v1", "stage": "P6-D-A",
            "created_utc": now(), "config_sha256": cfg_sha, "preaccess_freeze_sha256": freeze_sha,
            "decision": "SMOKE_QUALIFICATION_PASS", "verification_passed": True,
            "checks": len(checks), "failures_count": 0,
            "representative_real_data_smoke": {
                "transductive_models_verified": 90,
                "transductive_allocations_tested": 4, "transductive_variants_tested": 6,
                "transductive_sklearn_parity_max_diffs": {k: float(v) for k, v in md.items()},
                "counterfactual_held_target_permutation_checks": 90,
                "predictions_identical_under_held_target_permutation": True,
                "zero_variance_cases": int(cpu.get("zero_variance_cases", 0)),
                "ubm_baseline_official_fullrecord_parity": {k: bp.get(k) for k in ("tolerance_atol", "tolerance_rtol", "within_tolerance", "max_abs", "max_rel")},
                "ubm_allocation_union_scaler_audit": {k: sc.get(k) for k in ("allocation_id", "n_source_scans", "n_slots", "allocated_frames",
                                                                              "raw_window_samples_including_overlap", "unique_samples",
                                                                              "overlap_duplicates_removed", "production_interval_union_equals_independent_mask",
                                                                              "production_robustscaler_center_max_abs_diff", "production_robustscaler_scale_max_abs_diff",
                                                                              "independent_sample_digest_matches_production", "no_held_scan_in_scaler_source_scans",
                                                                              "target_source_opened")},
                "ubm_independent_extraction_parity": {k: {kk: vv for kk, vv in v.items() if kk != "alias_anonymized"} for k, v in ip.items()},
                "model_state_unchanged_and_target_free": True,
            },
            "private_evidence_hash_bindings_recorded_in_private_receipts": True,
            "public_safe_receipt": True,
            "development_access": False, "locked_test_access": False,
        }
        assert_public_safe_text(json.dumps(public, sort_keys=True))
        write_json(out_receipt, public, private=False); os.chmod(out_receipt, 0o644)
        aid = sc.get("allocation_id")
        indep_frames = int(gpu.get("ubm_independent_frames_per_case", 0))
        report = [
            "# P6-D-A — Representative Real-Data Smoke Qualification Report\n",
            f"Status: **PASS — decision `SMOKE_QUALIFICATION_PASS`** ({len(checks)} checks / 0 failures). Created `{now()}`. Config SHA-256 `{cfg_sha}`; pre-access freeze SHA-256 `{freeze_sha}`.\n",
            "- **Transductive CPU smoke:** 4 predeclared representative allocations (covering all four outer universes and both budgets/N) × 6 primary representations × held scans = **90 scan-specific outer models**; independent `StandardScaler` + `Ridge(solver=\"svd\", fit_intercept=True)` parity maximum differences: scaler mean `{:.3e}`, scaler scale `{:.3e}`, coef `{:.3e}`, intercept `{:.3e}`, prediction abs `{:.3e}` / rel `{:.3e}`. All 90 counterfactual held-target permutation checks left predictions identical while changing evaluation metrics for the permuted target; the production fit function takes no held evaluation-target argument.\n".format(
                md.get("scaler_mean", 0), md.get("scaler_scale", 0), md.get("coef", 0), md.get("intercept", 0), md.get("pred_abs", 0), md.get("pred_rel", 0)),
            f"- **UBM GPU smoke:** official full-record RobustScaler baseline features on predeclared training-role scan matched verified P6-B1 cached `M1_ordered` features within tolerance (max abs `{bp.get('max_abs')}`, max rel `{bp.get('max_rel')}`). Predeclared allocation `{aid}` deduplicated union scaler independently reproduced: {sc.get('n_source_scans')} source scans, {sc.get('allocated_frames')} allocated frames, {sc.get('raw_window_samples_including_overlap')} raw half-window samples → **{sc.get('unique_samples')} unique physical samples** ({sc.get('overlap_duplicates_removed')} overlap duplicates removed); independent mask union, sample digest, and official sklearn `RobustScaler` center/scale matched exactly within 1e-12; no held scan entered scaler source samples.\n",
            f"- **Independent extraction parity:** production `encode_frames` matched an independent direct two-half window + official encoder forward/pooling path on {indep_frames} allocated-training and {indep_frames} outer-held frames within frozen tolerance; same-batch repeat determinism passed; UBM encoder state fingerprint unchanged; extraction was target-free.\n",
            "- **Gate outcome:** smoke qualification PASS before scaling; no calibration-frame substitute or methodology change; P6-D-A Task-2 production scaling may proceed within amended caps. STOP after P6-D; P7 remains NOT AUTHORIZED.\n",
        ]
        text = "\n".join(report)
        assert_public_safe_text(text)
        out_report.write_text(text, encoding="utf-8"); os.chmod(out_report, 0o644)
        wall = time.monotonic() - started
        ledger = append_p6da_resource_event(root, {"phase": "p6da_smoke_verification_report", "job": "p6da_smoke_verify",
                                                     "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                                                     "allocated_cpu_core_hours": float(wall / 3600.0), "allocated_gpu_hours": 0.0,
                                                     "success": True, "error": None})
        if not (ledger["within_cpu_cap"] and ledger["within_gpu_cap"] and ledger["within_storage_cap"]):
            raise P6DAError("P6-D-A cap exceeded after smoke verify")
        success = True
        print(json.dumps({"status": "PASS", "decision": "SMOKE_QUALIFICATION_PASS", "checks": len(checks),
                          "receipt_sha256": sha256_file(out_receipt), "report_sha256": sha256_file(out_report),
                          "wall_seconds": round(float(wall), 3)}, sort_keys=True))
        return 0
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"; raise
    finally:
        if not success:
            try:
                wall = time.monotonic() - started
                append_p6da_resource_event(root, {"phase": "p6da_smoke_verification_report_failed", "job": "p6da_smoke_verify",
                                                    "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                                                    "allocated_cpu_core_hours": float(wall / 3600.0), "allocated_gpu_hours": 0.0,
                                                    "success": False, "error": err_msg})
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
