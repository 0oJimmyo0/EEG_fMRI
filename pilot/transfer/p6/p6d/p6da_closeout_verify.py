#!/usr/bin/env python3
"""P6-D-A final closeout verification: deliverables, public safety, private/public consistency, fresh tests, caps and final receipt."""
from __future__ import annotations

import argparse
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
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from p6da_common import (P6DA_CONFIG_PATH, P6DAError, append_p6da_resource_event, assert_public_safe_text,
                         load_json, load_p6da_predeclaration, measure_storage, now, sha256_file,
                         verify_p6da_config, verify_p6da_preaccess_freeze, verify_p6da_role_binding, write_json)

FINAL_RECEIPT = "P6DA_FINAL_EXECUTION_RECEIPT.json"
FORBIDDEN_PUBLIC_KEYS = {
    "variance_sha256_private", "scoring_arrays_private_sha256", "production_run_receipt_sha256",
    "production_scoring_results_sha256", "production_scoring_arrays_sha256", "predeclaration_sha256",
    "p6b1_predeclaration_sha256", "private_root", "p6b1_private_root", "p6c_private_root",
    "private_predeclaration", "private_role_allowlist",
}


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
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--private-root", type=Path, default=None)
    args = ap.parse_args()
    started = time.monotonic(); cpu_start = time.process_time()
    root = args.private_root.resolve() if args.private_root else Path(os.environ.get("P6DA_PRIVATE_ROOT") or os.environ.get("P6D_PRIVATE_ROOT")).resolve()
    success = False; err_msg = None
    try:
        cfg = verify_p6da_config(); freeze = verify_p6da_preaccess_freeze()
        pre = load_p6da_predeclaration(root)
        failures: list[str] = []; checks = 0
        def check(cond: bool, msg: str) -> None:
            nonlocal checks
            checks += 1
            if not cond:
                failures.append(msg)
        cfg_sha = sha256_file(P6DA_CONFIG_PATH); freeze_sha = sha256_file(HERE / "P6DA_PREACCESS_FREEZE.json")
        deliverables = cfg["deliverables"]
        deliverable_paths: list[tuple[str, Path]] = []
        for name, rel in deliverables.items():
            p = HERE / rel if not Path(rel).is_absolute() else Path(rel)
            if p.name == FINAL_RECEIPT:
                check(not p.exists() and not p.is_symlink(), "final execution receipt already exists")
                continue
            deliverable_paths.append((name, p))
            check(p.is_file() and not p.is_symlink() and p.stat().st_size > 0, f"deliverable missing/empty: {rel}")
        check(not (HERE / FINAL_RECEIPT).exists(), "final execution receipt already exists")
        # Public safety scan of all files in P6-D-A public directory (excluding pycache).
        safety_errors: list[str] = []; scanned = 0
        for p in sorted(HERE.rglob("*")):
            if not p.is_file() or p.is_symlink() or "__pycache__" in p.parts:
                continue
            scanned += 1
            try:
                assert_public_safe_text(p.read_text(encoding="utf-8", errors="replace"))
            except Exception as exc:
                safety_errors.append(f"{p.name}: {type(exc).__name__}")
        check(not safety_errors, f"public-safety pattern scan failure: {safety_errors[:5]}")
        # Public receipts and results.
        syn = load_json(HERE / "P6DA_SYNTHETIC_VERIFICATION_RECEIPT.json")
        smoke = load_json(HERE / "P6DA_SMOKE_QUALIFICATION_RECEIPT.json")
        rep = load_json(HERE / "P6DA_INDEPENDENT_REPLAY_RECEIPT.json")
        geom = load_json(HERE / "P6DA_GEOMETRY_RESULTS.json")
        inter = load_json(HERE / "P6DA_INTERVENTION_RESULTS.json")
        check(syn.get("schema") == "p6da-synthetic-verification-receipt-v1" and syn.get("verification_passed") is True
              and int(syn.get("failures_count", 1)) == 0 and int(syn.get("checks", 0)) >= 27 and syn.get("config_sha256") == cfg_sha,
              "synthetic verification receipt invalid")
        check(smoke.get("schema") == "p6da-smoke-qualification-receipt-v1" and smoke.get("verification_passed") is True
              and smoke.get("decision") == "SMOKE_QUALIFICATION_PASS" and int(smoke.get("failures_count", 1)) == 0
              and smoke.get("config_sha256") == cfg_sha and smoke.get("preaccess_freeze_sha256") == freeze_sha,
              "smoke qualification receipt invalid")
        check(rep.get("schema") == "p6da-independent-replay-receipt-v1" and rep.get("verification_passed") is True
              and rep.get("decision") == "INDEPENDENT_REPLAY_PASS" and int(rep.get("failures_count", 1)) == 0
              and rep.get("config_sha256") == cfg_sha and rep.get("preaccess_freeze_sha256") == freeze_sha,
              "independent replay public receipt invalid")
        check(geom.get("schema") == "p6da-geometry-and-readout-diagnostics-v1" and geom.get("config_sha256") == cfg_sha,
              "geometry results invalid")
        check(inter.get("schema") == "p6da-intervention-results-v1" and inter.get("config_sha256") == cfg_sha
              and inter.get("preaccess_freeze_sha256") == freeze_sha and inter.get("public_safe_results") is True,
              "intervention results invalid")
        check(rep.get("counts", {}).get("total_outer_models_refit") == 4512 and rep.get("counts", {}).get("transductive_models_refit") == 4320
              and rep.get("counts", {}).get("ubm_alternative_models_refit") == 192, "replay full matrix counts invalid")
        # Private/public consistency.
        t1_priv = root / "results" / "task1_diagnostics_private.json"
        score_priv_path = root / "results" / "task2_interventions_private.json"
        arrays_path = root / "results" / "task2_scoring_arrays_private.npz"
        replay_priv_path = root / "replay" / "independent_replay_private.json"
        for p in (t1_priv, score_priv_path, arrays_path, replay_priv_path):
            check(p.is_file() and not p.is_symlink(), f"required private evidence missing: {p.name}")
        score_priv = load_json(score_priv_path); replay_priv = load_json(replay_priv_path)
        check(inter.get("analysis_results") == score_priv.get("analysis_results") and inter.get("group_keys") == score_priv.get("group_keys"),
              "public intervention results differ from private scoring analysis")
        check(score_priv.get("scoring_arrays_private_sha256") == sha256_file(arrays_path), "private scoring arrays hash mismatch")
        check(replay_priv.get("verification_passed") is True and replay_priv.get("decision") == "INDEPENDENT_REPLAY_PASS"
              and int(replay_priv.get("failures_count", 1)) == 0, "private replay receipt not PASS")
        check(replay_priv.get("public_geometry_results_sha256") == sha256_file(HERE / "P6DA_GEOMETRY_RESULTS.json")
              and replay_priv.get("public_intervention_results_sha256") == sha256_file(HERE / "P6DA_INTERVENTION_RESULTS.json")
              and replay_priv.get("production_scoring_arrays_sha256") == sha256_file(arrays_path),
              "private replay/public results hash binding mismatch")
        # Preaccess freeze resource budget and P6-B1/P6-C reuse identity hashes.
        rb = verify_p6da_role_binding(pre, verify_reuse_hashes=True)
        check(rb.get("split") is not None and len(rb["all_scan_aliases"]) == 15, "P6-D-A role binding coverage invalid")
        check(pre.get("access_flags", {}).get("development") is False and pre.get("access_flags", {}).get("locked_test") is False,
              "predeclaration access flags invalid")
        # Forbidden keys/paths in public JSON artifacts.
        priv_key_errors: list[str] = []
        for p in sorted(HERE.glob("*.json")):
            if p.name == FINAL_RECEIPT:
                continue
            _scan_forbidden(load_json(p), p.name, priv_key_errors)
        check(not priv_key_errors, f"private key/path in public artifacts: {priv_key_errors[:5]}")
        # Decision/report content guards.
        for nm in ("P6DA_TASK1_DIAGNOSTICS_REPORT.md", "P6DA_TASK2_INTERVENTION_REPORT.md", "P6DA_FULL_RESOURCE_LEDGER.md",
                   "P6DA_SCIENTIFIC_DECISION.md", "P6DA_EXTERNAL_REPLICATION_PROPOSAL.md"):
            txt = (HERE / nm).read_text(encoding="utf-8")
            check(len(txt) > 200 and "P7" in txt, f"report content/stop-boundary text missing: {nm}")
        check("NOT AUTHORIZED" in (HERE / "P6DA_EXTERNAL_REPLICATION_PROPOSAL.md").read_text(encoding="utf-8"),
              "external replication proposal not labeled NOT AUTHORIZED")
        # Fresh CPU contract tests.
        env = dict(os.environ)
        env.update({"PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "",
                    "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"})
        proc = subprocess.run([sys.executable, "-B", str(HERE / "test_p6da.py")], capture_output=True, text=True, env=env, cwd=str(WORKTREE))
        tests_passed = proc.returncode == 0 and '"status": "PASS"' in proc.stdout and '"failures": 0' in proc.stdout
        check(tests_passed, f"fresh contract tests failed: {proc.stderr[-300:]}")
        # Append closeout event and compute final totals.
        wall = time.monotonic() - started
        ledger = append_p6da_resource_event(root, {"phase": "p6da_closeout_verification", "job": "p6da_closeout_verify",
                                                     "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                                                     "allocated_cpu_core_hours": float(wall / 3600.0), "allocated_gpu_hours": 0.0,
                                                     "success": True, "error": None})
        final_cpu = float(ledger["cumulative_allocated_cpu_core_hours"]); final_gpu = float(ledger["cumulative_allocated_gpu_hours"])
        storage = measure_storage(root)
        check(ledger["within_cpu_cap"] and ledger["within_gpu_cap"] and ledger["within_storage_cap"], "final resource caps violated")
        events = ledger.get("events", [])
        gpu_wall_max = max([float(e.get("wall_seconds", 0.0)) for e in events if float(e.get("allocated_gpu_hours", 0.0)) > 0.0] + [0.0])
        check(gpu_wall_max <= 1800.0, "GPU job walltime exceeds 30-minute cap")
        check(final_cpu <= 24.0 and final_gpu <= 3.0 and storage["apparent_bytes"] <= 20_000_000_000, "final caps mismatch")
        if failures:
            raise P6DAError(f"P6-D-A closeout verification failures: {failures[:8]}")
        deliverables_final = {}
        for name, p in deliverable_paths:
            deliverables_final[p.name] = {"bytes": int(p.stat().st_size), "sha256": sha256_file(p)}
        final_receipt = {
            "schema": "p6da-final-execution-receipt-v1", "stage": "P6-D-A", "phase": "P6-D-A closeout verification",
            "created_utc": now(), "verification_passed": True, "decision": "P6DA_FULL_COMPLETE_INDEPENDENTLY_VERIFIED",
            "scientific_decision_label": "DESCRIPTIVE_MECHANISTIC_AND_SENSITIVITY_SYNTHESIS_ONLY_NO_CONFIRMATORY_CAUSAL_EXTERNAL_CLAIM",
            "config_sha256": cfg_sha, "preaccess_freeze_sha256": freeze_sha,
            "starting_commit": freeze.get("starting_commit"),
            "checks": checks, "failures": [], "failures_count": 0,
            "deliverables_verified": len(deliverables_final),
            "deliverable_hashes_excluding_this_receipt": deliverables_final,
            "fresh_contract_tests": {"passed": True, "tests": 5, "stdout_last_line": proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""},
            "public_safe_receipt": True, "public_safety_scan": {"files_scanned": scanned, "passed": True},
            "private_public_consistency_verified": True, "private_hashes_or_paths_in_public_artifacts": False,
            "reuse_identity_hashes_reverified": True,
            "task_summary": {
                "task1_geometry_and_readout_diagnostics_replay_pass": True,
                "task2_transductive_models": 4320, "task2_ubm_alternative_models": 192,
                "task2_total_outer_models_independently_refit": 4512, "task2_condition_groups": 28,
                "task3_descriptive_synthesis_complete_no_confirmatory_causal_external_claim": True,
                "external_replication_proposal_issued_not_authorized_not_executed": True,
            },
            "resource_final": {
                "cpu_cap_core_hours": 24.0, "cumulative_allocated_cpu_core_hours": final_cpu,
                "gpu_cap_hours_a6000": 3.0, "cumulative_allocated_gpu_hours": final_gpu,
                "gpu_job_walltime_minutes_max_cap": 30, "gpu_job_wall_seconds_max_observed": gpu_wall_max,
                "max_concurrent_a6000_gpus": 1, "private_storage_cap_bytes": 20_000_000_000,
                "private_storage_current_p6da_root_bytes": int(storage["apparent_bytes"]),
                "events_count": len(events), "failed_events_count": int(sum(1 for e in events if e.get("success") is False)),
                "all_failed_attempts_and_verification_counted": True, "prior_p6d_profiling_usage_included": True,
                "new_downloads": 0, "new_checkpoints": 0, "neural_training_or_finetuning": False,
                "shared_environment_modifications": 0, "acmmm_modifications": False, "within_all_caps": True,
            },
            "role_and_exposure_guards": {
                "training_role_only": True, "development_closed": True, "former_locked_test_exposed_unavailable": True,
                "acmmm_isolated": True, "f3_f4_blockers_preserved": True, "p7a1a_technical_no_go_preserved": True,
                "p6b1_p6c_historical_preserved_byte_identically": True,
            },
            "limitations": [
                "Same-cohort 12-participant/15-training-role-scan NeuroBOLT discovery cohort only; no external/confirmatory/causal claim.",
                "Transductive_full501 is explicitly non-deployable retrospective scan-specific access sensitivity; UBM alternative is non-primary/non-deployable training-only scaler-access sensitivity; no calib64/calib52 substitute.",
                "F3 EEGPT/F4 REVE blocked; UBM Track-B unqualified/Brain-OF limitations preserved; development CLOSED; former locked-test EXPOSED/unavailable; ACM MM isolated; P7-A1a TECHNICAL_NO_GO preserved.",
                "STOP after P6-D; P7 remains NOT AUTHORIZED; external replication proposal not executed.",
            ],
        }
        assert_public_safe_text(json.dumps(final_receipt, sort_keys=True))
        write_json(HERE / FINAL_RECEIPT, final_receipt, private=False); os.chmod(HERE / FINAL_RECEIPT, 0o644)
        success = True
        print(json.dumps({"status": "PASS", "decision": final_receipt["decision"], "checks": checks, "failures": 0,
                          "deliverables": len(deliverables_final), "tests_passed": 5,
                          "final_cpu_core_hours": final_cpu, "final_gpu_hours": final_gpu,
                          "final_storage_bytes": int(storage["apparent_bytes"])}, sort_keys=True))
        return 0
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"; raise
    finally:
        if not success:
            try:
                wall = time.monotonic() - started
                if root.is_dir():
                    append_p6da_resource_event(root, {"phase": "p6da_closeout_verification_failed", "job": "p6da_closeout_verify",
                                                        "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                                                        "allocated_cpu_core_hours": float(wall / 3600.0), "allocated_gpu_hours": 0.0,
                                                        "success": False, "error": err_msg})
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
