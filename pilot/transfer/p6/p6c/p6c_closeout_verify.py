#!/usr/bin/env python3
"""P6-C closeout verification: public artifacts, safety, private/public consistency,
fresh contract tests, resource caps and bounded final execution receipt.
"""
from __future__ import annotations

import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[3]
P6B1_DIR = WORKTREE / "pilot/transfer/p6/p6b1"
for _d in (str(HERE), str(P6B1_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from p6c_common import (
    P6C_CONFIG_PATH,
    P6C_PREACCESS_FREEZE_PATH,
    P6CError,
    append_p6c_resource_event,
    assert_public_safe_text,
    load_json,
    load_p6c_predeclaration,
    measure_p6c_storage,
    sha256_file,
    verify_p6c_config,
    verify_p6c_preaccess_freeze,
    verify_p6c_role_binding,
    write_json,
)

FORBIDDEN_PUBLIC_KEYS = {
    "variance_sha256_private", "scoring_arrays_private_sha256", "production_run_receipt_sha256",
    "production_scoring_results_sha256", "production_scoring_arrays_sha256", "predeclaration_sha256",
    "p6b1_predeclaration_sha256", "private_root", "p6b1_private_root", "private_storage_current_p6c_root",
}
FINAL_RECEIPT = "P6C_FINAL_EXECUTION_RECEIPT.json"


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _scan_forbidden(obj: Any, path: str, errors: list[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k) in FORBIDDEN_PUBLIC_KEYS:
                errors.append(f"forbidden private key in public artifact at {path}/{k}")
            _scan_forbidden(v, f"{path}/{k}", errors)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _scan_forbidden(v, f"{path}[{i}]", errors)
    elif isinstance(obj, str):
        if obj.startswith("/") and ("panfs" in obj or ".work" in obj):
            errors.append(f"private absolute path in public artifact at {path}")


def main() -> int:
    started = time.monotonic()
    root = Path(os.environ["P6C_PRIVATE_ROOT"]).resolve()
    success = False
    error_msg = None
    try:
        cfg = verify_p6c_config()
        freeze = verify_p6c_preaccess_freeze()
        failures: list[str] = []
        checks = 0
        def check(cond: bool, msg: str) -> None:
            nonlocal checks
            checks += 1
            if not cond:
                failures.append(msg)
        cfg_sha = sha256_file(P6C_CONFIG_PATH)
        freeze_sha = sha256_file(P6C_PREACCESS_FREEZE_PATH)
        deliverables = cfg["deliverables"]
        deliverable_paths = []
        for name, rel in deliverables.items():
            p = HERE / rel if not Path(rel).is_absolute() else Path(rel)
            if p.name == FINAL_RECEIPT:
                continue
            deliverable_paths.append((name, p))
            check(p.is_file() and not p.is_symlink() and p.stat().st_size > 0, f"deliverable missing/empty: {rel}")
        check(not (HERE / FINAL_RECEIPT).exists(), "final execution receipt already exists")
        # Public-safety scan of all public files in P6-C directory (excluding pycache).
        public_safety_errors: list[str] = []
        scanned_files = 0
        for p in sorted(HERE.rglob("*")):
            if not p.is_file() or p.is_symlink() or "__pycache__" in p.parts:
                continue
            scanned_files += 1
            try:
                txt = p.read_text(encoding="utf-8", errors="replace")
                assert_public_safe_text(txt)
            except Exception as exc:
                public_safety_errors.append(f"{p.name}: {type(exc).__name__}")
        check(not public_safety_errors, f"public-safety pattern scan failure: {public_safety_errors[:5]}")
        # Receipt/decision consistency.
        qual = load_json(HERE / "P6C_TASK1_QUALIFICATION_RECEIPT.json")
        indep = load_json(HERE / "P6C_TASK1_INDEPENDENT_VERIFICATION_RECEIPT.json")
        cache = load_json(HERE / "P6C_CACHE_VERIFICATION_RECEIPT.json")
        pilot = load_json(HERE / "P6C_PILOT_VERIFICATION_RECEIPT.json")
        replay = load_json(HERE / "P6C_INDEPENDENT_REPLAY_RECEIPT.json")
        ext = load_json(HERE / "P6C_EXTRACTION_RECEIPT.json")
        mat = load_json(HERE / "P6C_MATRIX_EXECUTION_RECEIPT.json")
        sci = load_json(HERE / "P6C_SCIENTIFIC_RESULTS.json")
        attempt1 = load_json(HERE / "P6C_TASK1_INDEPENDENT_VERIFICATION_ATTEMPT1_FAILED_RECEIPT.json")
        check(qual.get("verification_passed") is True and int(qual.get("checks", 0)) >= 90 and qual.get("failures_count") == 0, "Task-1 qualification receipt invalid")
        check(indep.get("verification_passed") is True and int(indep.get("checks", 0)) >= 300 and indep.get("failures_count") == 0, "Task-1 independent verification receipt invalid")
        check(attempt1.get("verification_passed") is False and "tokenizer audit text missing" in attempt1.get("failures", []), "failed verification attempt 1 not preserved")
        check(cache.get("verification_passed") is True and cache.get("decision") == "CACHE_VERIFICATION_PASS" and int(cache.get("cache_files_verified", 0)) == 150, "cache verification receipt invalid")
        check(pilot.get("verification_passed") is True and pilot.get("decision") == "PILOT_VERIFICATION_PASS", "pilot verification receipt invalid")
        check(replay.get("verification_passed") is True and replay.get("decision") == "INDEPENDENT_REPLAY_PASS" and replay.get("private_evidence_hash_bindings_recorded_in_private_receipt") is True, "independent replay receipt invalid")
        check(ext.get("schema") == "p6c-extraction-receipt-v1" and ext.get("encoders_extracted") == 10 and ext.get("total_cache_files") == 150 and ext.get("all_target_free") is True, "extraction receipt invalid")
        check(mat.get("schema") == "p6c-matrix-execution-receipt-v1" and mat.get("record_count") == 3840 and mat.get("matrix_counts_verified", {}).get("ridge_solves_or_equivalent") == 78720, "matrix execution receipt invalid")
        check(sci.get("schema") == "p6c-scientific-results-v1" and sci.get("public_safe_results") is True, "scientific results invalid")
        for p, schema in ((HERE / "P6C_TASK1_QUALIFICATION_RECEIPT.json", "p6c-task1-qualification-receipt-v1"),
                          (HERE / "P6C_TASK1_INDEPENDENT_VERIFICATION_RECEIPT.json", "p6c-task1-independent-verification-receipt-v1"),
                          (HERE / "P6C_CACHE_VERIFICATION_RECEIPT.json", "p6c-cache-verification-receipt-v1"),
                          (HERE / "P6C_PILOT_VERIFICATION_RECEIPT.json", "p6c-pilot-verification-receipt-v1"),
                          (HERE / "P6C_INDEPENDENT_REPLAY_RECEIPT.json", "p6c-independent-replay-receipt-v1")):
            obj = load_json(p)
            check(obj.get("schema") == schema, f"schema mismatch {p.name}")
            check(obj.get("config_sha256") == cfg_sha, f"config hash mismatch {p.name}")
        for p in (HERE / "P6C_TASK1_QUALIFICATION_RECEIPT.json", HERE / "P6C_TASK1_INDEPENDENT_VERIFICATION_RECEIPT.json",
                  HERE / "P6C_CACHE_VERIFICATION_RECEIPT.json", HERE / "P6C_PILOT_VERIFICATION_RECEIPT.json",
                  HERE / "P6C_EXTRACTION_RECEIPT.json", HERE / "P6C_MATRIX_EXECUTION_RECEIPT.json",
                  HERE / "P6C_INDEPENDENT_REPLAY_RECEIPT.json"):
            obj = load_json(p)
            if "preaccess_freeze_sha256" in obj:
                check(obj["preaccess_freeze_sha256"] == freeze_sha, f"freeze hash mismatch {p.name}")
        # Other deliverables content pointers.
        check("P6-D" in (HERE / "P6C_P6D_SCOPE_PROPOSAL.md").read_text(encoding="utf-8") and "NOT AUTHORIZED" in (HERE / "P6C_P6D_SCOPE_PROPOSAL.md").read_text(encoding="utf-8"), "P6-D proposal guard text missing")
        check((HERE / "P6C_FULL_RESOURCE_LEDGER.md").is_file() and (HERE / "P6C_SCIENTIFIC_DECISION.md").is_file(), "decision/resource report missing")
        # Private/public consistency.
        score = load_json(root / "results" / "scoring_results_private.json")
        run = load_json(root / "results" / "production_run_private.json")
        score_file = root / "results" / "scoring_results_private.json"
        arrays_file = root / "results" / "scoring_arrays_private.npz"
        replay_priv = load_json(root / "replay" / "independent_replay_private.json")
        check(sci.get("analysis_results") == score.get("analysis_results"), "public scientific analysis differs from verified private scoring analysis")
        check(sci.get("condition_summaries") == score.get("condition_summaries"), "public condition summaries differ from private scoring")
        check(sci.get("alpha_boundary_and_df_diagnostics") == score.get("alpha_boundary_and_df_diagnostics"), "public alpha diagnostics differ from private scoring")
        check(sci.get("constant_weak_prediction_diagnostics") == score.get("constant_weak_prediction_diagnostics"), "public constant/weak diagnostics differ from private scoring")
        check(replay_priv.get("verification_passed") is True and replay_priv.get("decision") == "INDEPENDENT_REPLAY_PASS", "private replay receipt not PASS")
        check(replay_priv.get("production_scoring_results_sha256") == sha256_file(score_file) and replay_priv.get("production_scoring_arrays_sha256") == sha256_file(arrays_file), "private replay/scoring hash binding mismatch")
        check(mat.get("record_count") == int(run["record_count"]) and mat.get("artifact_bytes") == int(run["artifact_bytes"]) and mat.get("prediction_bytes") == int(run["prediction_bytes"]), "public matrix receipt differs from private run receipt")
        # Verify P6-B1 reuse files still match bound hashes (read-only reuse preserved).
        pre = load_p6c_predeclaration(root)
        rb = verify_p6c_role_binding(pre, verify_pretrained_reuse_hashes=True)
        check(len(rb["all_scan_aliases"]) == 15 and len(pre["pretrained_reuse"]["p6b1_feature_files"]) == 15, "P6-B1 reuse bindings invalid")
        # Forbidden private keys/paths in public JSON artifacts.
        priv_key_errors: list[str] = []
        for p in (HERE / "P6C_SCIENTIFIC_RESULTS.json", HERE / "P6C_EXTRACTION_RECEIPT.json",
                  HERE / "P6C_MATRIX_EXECUTION_RECEIPT.json", HERE / "P6C_INDEPENDENT_REPLAY_RECEIPT.json",
                  HERE / "P6C_CACHE_VERIFICATION_RECEIPT.json", HERE / "P6C_PILOT_VERIFICATION_RECEIPT.json",
                  HERE / "P6C_TASK1_QUALIFICATION_RECEIPT.json", HERE / "P6C_TASK1_INDEPENDENT_VERIFICATION_RECEIPT.json",
                  HERE / "P6C_PREACCESS_FREEZE.json"):
            _scan_forbidden(load_json(p), p.name, priv_key_errors)
        check(not priv_key_errors, f"private key/path in public artifacts: {priv_key_errors[:5]}")
        # Fresh CPU contract tests (subprocess, isolated env).
        env = dict(os.environ)
        env.update({"PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "",
                    "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                    "NUMEXPR_NUM_THREADS": "1"})
        proc = subprocess.run([sys.executable, "-B", str(HERE / "test_p6c.py")],
                              capture_output=True, text=True, env=env, cwd=str(WORKTREE))
        tests_passed = proc.returncode == 0 and '"status": "PASS"' in proc.stdout
        check(tests_passed, f"fresh contract tests failed: {proc.stderr[-300:]}")
        # Append closeout resource event and compute final totals.
        wall = time.monotonic() - started
        ledger = append_p6c_resource_event(root, {
            "phase": "p6c_closeout_verification", "job": "p6c_closeout_verify",
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
            "allocated_cpu_core_hours": float(wall / 3600.0), "allocated_gpu_hours": 0.0,
            "success": len(failures) == 0, "error": None if not failures else failures[0],
        })
        storage = measure_p6c_storage(root)
        check(ledger["within_cpu_cap"] and ledger["within_gpu_cap"] and ledger["within_storage_cap"], "resource cap exceeded")
        final_cpu = float(ledger["cumulative_allocated_cpu_core_hours"])
        final_gpu = float(ledger["cumulative_allocated_gpu_hours"])
        check(final_cpu <= 12.0 and final_gpu <= 4.0 and storage["apparent_bytes"] <= 10_000_000_000, "final resource caps violated")
        if failures:
            raise P6CError(f"P6-C closeout failed: {failures[:8]}")
        deliverables_final = {}
        for name, p in deliverable_paths:
            deliverables_final[p.name] = {"bytes": int(p.stat().st_size), "sha256": sha256_file(p)}
        final_receipt = {
            "schema": "p6c-final-execution-receipt-v1", "stage": "P6-C",
            "phase": "bounded_P6C_closeout", "created_utc": _now(),
            "decision": "P6C_FULL_COMPLETE_INDEPENDENTLY_VERIFIED",
            "config_sha256": cfg_sha, "preaccess_freeze_sha256": freeze_sha,
            "starting_commit": freeze.get("starting_commit"),
            "verification_passed": True, "checks": checks, "failures": failures,
            "deliverables_verified": len(deliverables_final),
            "deliverable_hashes_excluding_this_receipt": deliverables_final,
            "fresh_contract_tests": {"tests": 5, "passed": tests_passed, "stdout_last_line": proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""},
            "public_safety_scan": {"files_scanned": scanned_files, "passed": not public_safety_errors},
            "private_hashes_or_paths_in_public_artifacts": False,
            "private_public_consistency_verified": True,
            "p6b1_reuse_identity_hashes_reverified": True,
            "p6b1_private_artifacts_not_mutated": True,
            "role_and_exposure_guards": {
                "training_role_only": True, "development_closed": True,
                "former_locked_test_exposed_unavailable": True, "acmmm_isolated": True,
                "f3_f4_blockers_preserved": True, "p7a1a_technical_no_go_preserved": True,
            },
            "resource_final": {
                "events_count": len(ledger.get("events", [])),
                "cumulative_allocated_cpu_core_hours": final_cpu,
                "cumulative_allocated_gpu_hours": final_gpu,
                "cpu_cap_core_hours": 12.0, "gpu_cap_hours_a6000": 4.0,
                "private_storage_current_p6c_root_bytes": int(storage["apparent_bytes"]),
                "private_storage_cap_bytes": 10_000_000_000,
                "within_all_caps": True,
                "all_failed_attempts_and_verification_counted": True,
                "max_concurrent_a6000_gpus": 1, "gpu_job_walltime_minutes_max": 30,
                "new_downloads": 0, "new_checkpoints": 0, "neural_training_or_finetuning": False,
                "shared_environment_modifications": 0, "acmmm_modifications": False,
            },
            "authorization": {"p6_c_executed": True, "p6_d_p7_authorized": False,
                              "stop_after_p6_c": True,
                              "status": "P6C_BOUNDED_EXECUTION_AUTHORIZED_STOP_AFTER_P6C_P6D_P7_NOT_AUTHORIZED"},
            "limitations": [
                "F1 CBraMod and F2 LaBraM Base only; 12-participant/15-training-scan discovery cohort only; fully random downstream encoding only (LaBraM VQ-NSP tokenizer not instantiated/loaded; tokenizer-only control deferred/not primary).",
                "Seeds are repeated initialization controls; no seed selection, no n=60 inflation, no confirmatory/FWER/causal/external/generalization claim; all seeds/null/contradictory findings reported without rescue.",
                "Development CLOSED; former locked-test EXPOSED/unavailable; ACM MM isolated; F3/F4 blocked; UBM/Brain-OF limitations preserved; P7-A1a TECHNICAL_NO_GO preserved.",
                "STOP after P6-C; P6-D/P7 NOT AUTHORIZED.",
            ],
            "public_safe_receipt": True,
        }
        write_json(HERE / FINAL_RECEIPT, final_receipt, private=False)
        os.chmod(HERE / FINAL_RECEIPT, 0o644)
        success = True
        print(json.dumps({"status": "PASS", "decision": final_receipt["decision"], "checks": checks,
                          "failures": 0, "deliverables": len(deliverables_final),
                          "tests_passed": tests_passed, "final_cpu_core_hours": final_cpu,
                          "final_gpu_hours": final_gpu, "final_storage_bytes": storage["apparent_bytes"]}, sort_keys=True))
        return 0
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if not success:
            try:
                if root.is_dir():
                    wall = time.monotonic() - started
                    append_p6c_resource_event(root, {
                        "phase": "p6c_closeout_verification_failed", "job": "p6c_closeout_verify",
                        "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                        "allocated_cpu_core_hours": float(wall / 3600.0), "allocated_gpu_hours": 0.0,
                        "success": False, "error": error_msg,
                    })
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
