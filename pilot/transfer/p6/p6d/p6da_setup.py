#!/usr/bin/env python3
"""Create P6-D-A private predeclaration/allow-list and public pre-access freeze.

Must run before any P6-D-A real-data access/execution. Binds the 15-scan
training-only role guard, deterministic aliases, verified P6-B1/P6-C read-only
feature/shard/scoring reuse hashes, all P6-D-A code hashes, config/amendment/
audit/synthetic receipts, authorization caps and prior P6-D resource baseline.
Fails closed; refuses overwrite; preserves P6-B1/P6-C and historical artifacts.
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

import numpy as np

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[3]
for _d in (str(HERE), str(WORKTREE / "pilot/transfer/p6/p6b1"), str(WORKTREE / "pilot/transfer/p6/p6c"), str(WORKTREE / "pilot/transfer/p6/p6a1")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from p6da_common import (BUDGETS, CAPS, MANIFEST_PATH, MANIFEST_SHA256, NS, P6DA_CONFIG_PATH, P6DA_PREACCESS_FREEZE_PATH,
                         PRIMARY_VARIANTS, RANDOM_IDS, REP_DIMS, TRAINING_RELEASE_METADATA_SHA256, IMMUTABLE_SPLIT_SHA256,
                         P6DAError, append_p6da_resource_event, load_json, measure_storage, now, p6d_allocations,
                         sha256_file, verify_p6da_config, verify_p6da_role_binding, write_json)


def _sha_entry(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise P6DAError(f"required file missing/symlinked: {path.name}")
    return {"path": str(path.resolve()), "sha256": sha256_file(path), "bytes": int(path.stat().st_size)}


def main() -> int:
    started = time.monotonic(); cpu_start = time.process_time()
    root_val = os.environ.get("P6DA_PRIVATE_ROOT") or os.environ.get("P6D_PRIVATE_ROOT")
    root = Path(root_val).resolve() if root_val else None
    success = False; err_msg = None
    try:
        cfg = verify_p6da_config()
        if root is None or not root.is_dir() or root.is_symlink():
            raise P6DAError("P6DA_PRIVATE_ROOT/P6D_PRIVATE_ROOT existing non-symlink directory required")
        b1_env = os.environ.get("P6B1_PRIVATE_ROOT"); c_env = os.environ.get("P6C_PRIVATE_ROOT")
        if not b1_env or not c_env:
            raise P6DAError("P6B1_PRIVATE_ROOT and P6C_PRIVATE_ROOT required for read-only reuse bindings")
        b1_root = Path(b1_env).resolve(); c_root = Path(c_env).resolve()
        if not b1_root.is_dir() or b1_root.is_symlink() or not c_root.is_dir() or c_root.is_symlink():
            raise P6DAError("P6-B1/P6-C private roots missing/symlinked")
        if P6DA_PREACCESS_FREEZE_PATH.exists() or P6DA_PREACCESS_FREEZE_PATH.is_symlink():
            raise P6DAError("P6-D-A public pre-access freeze already exists; refusing overwrite")
        pre_path = root / "p6da_predeclaration.json"
        allow_path = root / "role_allowlist_p6da.json"
        for p in (pre_path, allow_path):
            if p.exists() or p.is_symlink():
                raise P6DAError(f"P6-D-A private setup artifact already exists: {p.name}")
        for sub in ("features", "extraction", "artifacts", "predictions", "results", "replay", "receipts", "logs", "tmp", "attempts"):
            (root / sub).mkdir(parents=True, exist_ok=True, mode=0o700)
        # Verify synthetic contract verification receipt before freeze.
        syn_path = HERE / "P6DA_SYNTHETIC_VERIFICATION_RECEIPT.json"
        if not syn_path.is_file() or syn_path.is_symlink():
            raise P6DAError("synthetic verification receipt missing before pre-access freeze")
        syn = load_json(syn_path); cfg_sha = sha256_file(P6DA_CONFIG_PATH)
        if (syn.get("schema") != "p6da-synthetic-verification-receipt-v1" or syn.get("verification_passed") is not True
                or int(syn.get("failures_count", 1)) != 0 or syn.get("config_sha256") != cfg_sha
                or syn.get("official_ubm_synthetic_processor_parity", {}).get("executed") is not True):
            raise P6DAError("synthetic verification receipt not PASS/fresh")
        # Read P6-B1/P6-C private predeclarations for identity/alias alignment (metadata only).
        b1_pre_path = b1_root / "full_predeclaration.json"; c_pre_path = c_root / "p6c_predeclaration.json"
        for p in (b1_pre_path, c_pre_path):
            if not p.is_file() or p.is_symlink():
                raise P6DAError("P6-B1/P6-C private predeclaration missing/symlinked")
        b1_pre = load_json(b1_pre_path); c_pre = load_json(c_pre_path)
        if (b1_pre.get("schema") != "p6b1-full-private-predeclaration-v1" or b1_pre.get("phase") != "FULL_EXECUTION"
                or b1_pre.get("role") != "training-only"):
            raise P6DAError("P6-B1 private predeclaration schema/role invalid")
        if (c_pre.get("schema") != "p6c-private-predeclaration-v1" or c_pre.get("phase") != "FULL_EXECUTION"
                or c_pre.get("role") != "training-only" or c_pre.get("access_flags", {}).get("development") is not False
                or c_pre.get("access_flags", {}).get("locked_test") is not False):
            raise P6DAError("P6-C private predeclaration schema/role invalid")
        immutable_split = dict(c_pre["immutable_split"]); training_manifest = dict(c_pre["training_manifest"]); release_metadata = dict(c_pre["release_metadata"])
        if immutable_split.get("sha256") != IMMUTABLE_SPLIT_SHA256 or release_metadata.get("sha256") != TRAINING_RELEASE_METADATA_SHA256:
            raise P6DAError("immutable split/release metadata frozen hash mismatch")
        for label, info in (("immutable split", immutable_split), ("training manifest", training_manifest), ("release metadata", release_metadata)):
            p = Path(info["path"])
            if p.is_symlink() or not p.is_file() or sha256_file(p) != info["sha256"]:
                raise P6DAError(f"{label} file missing/changed")
        split = load_json(Path(immutable_split["path"])); tm = load_json(Path(training_manifest["path"]))
        train = list(split["train"]); sorted_train = sorted(train)
        if len(train) != 15 or len(set(train)) != 15 or len({s.split("-scan")[0] for s in train}) != 12 or set(train) != set(tm["records"]):
            raise P6DAError("training role metadata counts invalid")
        if set(train) & (set(split["dev"]) | set(split["test"])):
            raise P6DAError("training split intersects closed/exposed roles")
        if len(split["dev"]) != 6 or len(split["test"]) != 8:
            raise P6DAError("closed/exposed split counts unexpected")
        # Deterministic anonymous alias bindings; must match verified P6-B1/P6-C aliases for read-only reuse.
        people_sorted = sorted({s.split("-scan")[0] for s in train})
        p_alias_by_id = {pid: f"participant_{idx:03d}" for idx, pid in enumerate(people_sorted)}
        scan_bindings = []
        for idx, sid in enumerate(sorted_train, 1):
            pid = sid.split("-scan")[0]
            scan_bindings.append({"alias": f"scan_{idx:03d}", "scan_id": sid, "participant_id": pid, "participant_alias": p_alias_by_id[pid]})
        participant_aliases = [{"participant_id": pid, "alias": p_alias_by_id[pid]} for pid in people_sorted]
        for label, obj in (("P6-B1", b1_pre), ("P6-C", c_pre)):
            if sorted(obj["scan_bindings"], key=lambda r: r["alias"]) != scan_bindings or sorted(obj["participant_aliases"], key=lambda r: r["alias"]) != participant_aliases:
                raise P6DAError(f"deterministic aliases differ from {label}; read-only reuse alignment impossible")
        aliases = [r["alias"] for r in scan_bindings]
        # Build P6-D-A private allow-list and predeclaration with verified read-only reuse roles.
        allowlist = {
            "schema": "p6da-training-scan-allowlist-private-v1", "stage": "P6-D-A", "created_utc": now(),
            "role": "training-only", "scan_ids": sorted_train, "development_access": False, "locked_test_access": False,
            "target_array_persistence": False, "extraction_target_free": True,
            "scope": "P6-D-A authorized 12-participant/15-training-scan NeuroBOLT discovery cohort only; development CLOSED; former locked-test EXPOSED/unavailable; ACM MM isolated; no external data",
        }
        write_json(allow_path, allowlist, private=True); allow_sha = sha256_file(allow_path)
        files: dict[str, dict[str, Any]] = {}
        # P6-B1 feature caches (read-only, target-free).
        b1_feat_root = b1_root / "full" / "features"
        for alias in aliases:
            for job in ("conventional", "f1f2", "m1", "m2"):
                p = b1_feat_root / alias / f"{job}.npz"
                e = _sha_entry(p); e["role"] = f"p6b1_feature:{alias}:{job}"
                files[f"p6b1_feature:{alias}:{job}"] = e
        # P6-C random feature caches (read-only, target-free).
        c_feat_root = c_root / "features"
        for alias in aliases:
            for eid in RANDOM_IDS:
                p = c_feat_root / alias / f"{eid}.npz"
                e = _sha_entry(p); e["role"] = f"p6c_feature:{alias}:{eid}"
                files[f"p6c_feature:{alias}:{eid}"] = e
        # Read-only verified P6-B1/P6-C shard files and scoring results/arrays.
        for rep in PRIMARY_VARIANTS:
            for u in range(4):
                base_a = b1_root / "full" / "artifacts" / rep; base_p = b1_root / "full" / "predictions" / rep
                for key, p in (("artifact_index", base_a / f"u{u}.index.json"), ("artifact_bin", base_a / f"u{u}.bin"),
                               ("pred_index", base_p / f"u{u}.index.json"), ("pred_bin", base_p / f"u{u}.bin")):
                    role = f"p6b1_shard:{rep}:{u}:{key}"; files[role] = _sha_entry(p)
        for eid in RANDOM_IDS:
            for u in range(4):
                base_a = c_root / "artifacts" / eid; base_p = c_root / "predictions" / eid
                for key, p in (("artifact_index", base_a / f"u{u}.index.json"), ("artifact_bin", base_a / f"u{u}.bin"),
                               ("pred_index", base_p / f"u{u}.index.json"), ("pred_bin", base_p / f"u{u}.bin")):
                    role = f"p6c_shard:{eid}:{u}:{key}"; files[role] = _sha_entry(p)
        for prefix, base in (("p6b1", b1_root / "full" / "results"), ("p6c", c_root / "results")):
            for role, p in ((f"scoring_results:{prefix}", base / "scoring_results_private.json"),
                            (f"scoring_arrays:{prefix}", base / "scoring_arrays_private.npz")):
                files[role] = _sha_entry(p)
        # Validate P6-D allocation subset and smoke plan smoke allocation membership.
        manifest = load_json(MANIFEST_PATH)
        allocs = p6d_allocations(manifest); alloc_ids = {str(a["allocation_id"]) for a in allocs}
        smoke_alloc_ids = list(cfg["task1_definitions"]["standardization_sensitivity_representative_allocations"])
        smoke_ubm_aid = "u1-d00-B1440-N3"
        if len(allocs) != 192 or not set(smoke_alloc_ids) <= alloc_ids or smoke_ubm_aid not in alloc_ids:
            raise P6DAError("P6-D allocation subset or predeclared smoke plan membership invalid")
        pretrained_reuse = {
            "p6b1_private_root": str(b1_root), "p6c_private_root": str(c_root),
            "p6b1_feature_root": str(b1_feat_root), "p6c_feature_root": str(c_feat_root),
            "files": files, "read_only": True, "reuse_only_no_refit_or_reextraction": True,
            "p6b1_primary_variants": list(PRIMARY_VARIANTS), "p6c_random_encoder_ids": list(RANDOM_IDS),
        }
        smoke_plan = {
            "transductive_allocations": smoke_alloc_ids,
            "ubm_baseline_scan_alias": "scan_001",
            "ubm_allocation_id": smoke_ubm_aid,
            "ubm_independent_frames_per_case": 8,
            "purpose": "predeclared representative real-data smoke qualification before Task-2 scaling: scan-specific transductive sklearn parity/target isolation and UBM official baseline/allocated-union scaler/independent extraction parity",
        }
        predecl = {
            "schema": "p6da-private-predeclaration-v1", "stage": "P6-D-A", "phase": "FULL_EXECUTION",
            "created_utc": now(), "role": "training-only",
            "scope": "P6-D-A Tasks 0-3 authorized amended mechanistic and normalization-sensitivity investigation on existing 12-participant/15-training-scan NeuroBOLT discovery cohort; STOP after P6-D; P7 NOT AUTHORIZED",
            "access_flags": {"development": False, "locked_test": False, "extraction_target_access": False,
                             "authorized_p6da_bounded_execution": True},
            "p6da_frozen_config_sha256": cfg_sha, "allocation_manifest_sha256": MANIFEST_SHA256,
            "immutable_split": immutable_split, "training_manifest": training_manifest, "release_metadata": release_metadata,
            "role_allowlist": {"path": str(allow_path.resolve()), "sha256": allow_sha},
            "participant_aliases": participant_aliases, "scan_bindings": scan_bindings, "target_scan_ids": sorted_train,
            "model_paths": b1_pre["model_paths"],
            "expected_p6c_encoder_fingerprints": c_pre.get("expected_encoder_fingerprints", {}),
            "smoke_plan": smoke_plan, "pretrained_reuse": pretrained_reuse,
        }
        write_json(pre_path, predecl, private=True); pre_sha = sha256_file(pre_path)
        # Verify complete role/reuse hash binding (hashes every bound reuse file).
        rb = verify_p6da_role_binding(load_json(pre_path), verify_reuse_hashes=True)
        if len(rb["all_scan_aliases"]) != 15:
            raise P6DAError("P6-D-A role binding aliases invalid")
        # Starting commit must equal the frozen config starting commit (no P6-D-A public commit yet).
        r_head = subprocess.run(["git", "-C", str(WORKTREE), "rev-parse", "HEAD"], capture_output=True, text=True)
        if r_head.returncode != 0:
            raise P6DAError("cannot resolve git HEAD")
        starting_head = r_head.stdout.strip()
        if starting_head != cfg["starting_commit"]:
            raise P6DAError(f"unexpected starting HEAD {starting_head}; stop and report")
        # Public code and file bindings.
        code_paths = sorted(HERE.glob("p6da_*.py")) + [HERE / "test_p6da.py"]
        public_code_hashes = {}
        for fp in code_paths:
            rel = str(fp.relative_to(WORKTREE))
            if not fp.is_file() or fp.is_symlink():
                raise P6DAError(f"required P6-D-A code file missing/symlinked: {rel}")
            public_code_hashes[rel] = {"bytes": int(fp.stat().st_size), "sha256": sha256_file(fp)}
        public_file_rel = [
            "pilot/transfer/p6/p6d/P6DA_FROZEN_CONFIG.json",
            "pilot/transfer/p6/p6d/P6DA_AMENDMENT_A1_A2_A3.md",
            "pilot/transfer/p6/p6d/P6DA_SOURCE_IMPLEMENTATION_AUDIT.md",
            "pilot/transfer/p6/p6d/P6DA_SYNTHETIC_VERIFICATION_RECEIPT.json",
            "pilot/transfer/p6/p6d/P6DA_SYNTHETIC_VERIFICATION_REPORT.md",
            "pilot/transfer/p6/p6b0/P6B0_FROZEN_CONFIG.json",
            "pilot/transfer/p6/p6b0/P6B0_ALLOCATION_MANIFEST.json",
            "pilot/transfer/p6/p6b0-amendment/P6B0A_FROZEN_CONFIG.json",
            "pilot/transfer/p6/p6b0-amendment/P6B0A_MECHANISTIC_ANALYSIS_PLAN.md",
            "pilot/transfer/p6/p6b0-amendment/P6B0A_RESOURCE_LEDGER.json",
            "pilot/transfer/p6/p6a1/P6A1_QUALIFICATION_CONFIG.json",
            "pilot/transfer/p6/p6b1/P6B1_FULL_CONFIG.json",
            "pilot/transfer/p6/p6b1/P6B1_FULL_PREACCESS_FREEZE.json",
            "pilot/transfer/p6/p6b1/P6B1_FULL_EXECUTION_RECEIPT.json",
            "pilot/transfer/p6/p6b1/P6B1_SCIENTIFIC_RESULTS.json",
            "pilot/transfer/p6/p6c/P6C_FROZEN_CONFIG.json",
            "pilot/transfer/p6/p6c/P6C_PREACCESS_FREEZE.json",
            "pilot/transfer/p6/p6c/P6C_FINAL_EXECUTION_RECEIPT.json",
            "pilot/transfer/p6/p6c/P6C_SCIENTIFIC_RESULTS.json",
            "pilot/transfer/p6/p6d/P6D_FROZEN_CONFIG.json",
            "pilot/transfer/p6/p6d/P6D_SOURCE_IMPLEMENTATION_AUDIT.md",
            "pilot/transfer/p6/p6d/P6D_FEASIBILITY_BLOCKER_REPORT.md",
            "pilot/transfer/p6/p6d/P6D_FEASIBILITY_RECEIPT.json",
            "pilot/transfer/p6/p6d/P6D_FULL_RESOURCE_LEDGER.md",
            "pilot/transfer/p6/p6d/P6D_TASK0_STATUS_RECEIPT.json",
        ]
        public_file_bindings = {}
        for rel in public_file_rel:
            fp = WORKTREE / rel
            if not fp.is_file() or fp.is_symlink():
                raise P6DAError(f"required public file missing/symlinked: {rel}")
            public_file_bindings[rel] = {"bytes": int(fp.stat().st_size), "sha256": sha256_file(fp)}
        # Resource baseline at freeze (pre-setup events from old P6-D ledger/current P6-D-A ledger).
        old_ledger_path = root / "receipts" / "resource_events_p6da.json"
        if old_ledger_path.is_file():
            led0 = load_json(old_ledger_path); baseline = {"events_count": len(led0.get("events", [])),
                "cumulative_allocated_cpu_core_hours": float(led0.get("cumulative_allocated_cpu_core_hours", 0.0)),
                "cumulative_allocated_gpu_hours": float(led0.get("cumulative_allocated_gpu_hours", 0.0)),
                "prior_p6d_profiling_included": True}
        else:
            oldp = root / "receipts" / "resource_events_p6d.json"
            ev0 = list(load_json(oldp).get("events", [])) if oldp.is_file() else []
            baseline = {"events_count": len(ev0),
                        "cumulative_allocated_cpu_core_hours": float(sum(float(e.get("allocated_cpu_core_hours", 0.0)) for e in ev0)),
                        "cumulative_allocated_gpu_hours": float(sum(float(e.get("allocated_gpu_hours", 0.0)) for e in ev0)),
                        "prior_p6d_profiling_included": True}
        storage_at_freeze = measure_storage(root)
        # Validate configured resource projections within revised caps.
        proj_cpu = float(cfg["amendment_A3_resource_ledger"]["projected_cpu_hours"]["projected_total"])
        proj_gpu = float(cfg["amendment_A3_resource_ledger"]["projected_gpu_hours"]["projected_total"])
        planned_total = int(cfg["amendment_A3_resource_ledger"]["planned_total_under_cap_bytes"])
        if not (proj_cpu <= CAPS["cpu_core_hours"] and proj_gpu <= CAPS["gpu_hours_a6000"] and planned_total <= CAPS["peak_new_p6d_private_storage_bytes"]):
            raise P6DAError("P6-D-A projected resources exceed revised caps")
        public_freeze = {
            "schema": "p6da-preaccess-freeze-v1", "stage": "P6-D-A",
            "phase": "Task-0 versioned config/amendment/source-audit/synthetic/role/resource pre-access freeze (Option A A1-A3)",
            "created_utc": now(), "status": cfg["status"], "starting_commit": starting_head,
            "authorization_basis": "Explicit researcher P6-D-A Option A authorization of versioned amendments A1-A3 after accepted committed P6-D Task-0 feasibility blocker; transition recorded in CURRENT_STAGE.md before real-data access.",
            "pre_real_data_access_state": {
                "synthetic_contract_verification_pass": True,
                "official_ubm_synthetic_processor_parity_executed_pass": True,
                "preaccess_freeze_created_before_p6da_real_data_execution": True,
                "p6da_filtered_base_created": False, "p6da_ubm_alternative_features_created": False,
                "p6da_transductive_models_executed": False, "p6da_ubm_alternative_models_executed": False,
                "p6da_task1_diagnostics_executed": False, "p6da_task2_scoring_executed": False,
                "p6da_independent_replay_executed": False,
                "real_targets_opened_for_p6da_fitting_or_scoring": False,
            },
            "public_bindings": {
                "p6da_frozen_config_sha256": cfg_sha, "unchanged_allocation_manifest_sha256": MANIFEST_SHA256,
                "p6d_task0_frozen_config_sha256": cfg["bindings"]["p6d_task0_frozen_config_sha256"],
                "p6d_task0_feasibility_receipt_sha256": cfg["bindings"]["p6d_task0_feasibility_receipt_sha256"],
                "p6b0a_config_sha256": cfg["bindings"]["p6b0a_frozen_config_sha256"],
                "p6b0a_mechanistic_plan_sha256": cfg["bindings"]["p6b0a_mechanistic_plan_sha256"],
                "p6b0a_resource_ledger_sha256": cfg["bindings"]["p6b0a_resource_ledger_sha256"],
                "p6a1_qualification_config_sha256": cfg["bindings"]["p6a1_qualification_config_sha256"],
                "p6b1_full_config_sha256": cfg["bindings"]["p6b1_full_config_sha256"],
                "p6b1_full_preaccess_freeze_sha256": cfg["bindings"]["p6b1_full_preaccess_freeze_sha256"],
                "p6b1_final_execution_receipt_sha256": cfg["bindings"]["p6b1_final_execution_receipt_sha256"],
                "p6b1_scientific_results_sha256": cfg["bindings"]["p6b1_scientific_results_sha256"],
                "p6c_frozen_config_sha256": cfg["bindings"]["p6c_frozen_config_sha256"],
                "p6c_preaccess_freeze_sha256": cfg["bindings"]["p6c_preaccess_freeze_sha256"],
                "p6c_final_execution_receipt_sha256": cfg["bindings"]["p6c_final_execution_receipt_sha256"],
                "p6c_scientific_results_sha256": cfg["bindings"]["p6c_scientific_results_sha256"],
                "amendment_record_sha256": public_file_bindings["pilot/transfer/p6/p6d/P6DA_AMENDMENT_A1_A2_A3.md"]["sha256"],
                "source_implementation_audit_sha256": public_file_bindings["pilot/transfer/p6/p6d/P6DA_SOURCE_IMPLEMENTATION_AUDIT.md"]["sha256"],
                "synthetic_verification_receipt_sha256": public_file_bindings["pilot/transfer/p6/p6d/P6DA_SYNTHETIC_VERIFICATION_RECEIPT.json"]["sha256"],
                "synthetic_verification_report_sha256": public_file_bindings["pilot/transfer/p6/p6d/P6DA_SYNTHETIC_VERIFICATION_REPORT.md"]["sha256"],
                "private_predeclaration_sha256_withheld_from_public_artifact": True,
                "private_role_allowlist_sha256_withheld_from_public_artifact": True,
            },
            "public_code_hashes": public_code_hashes, "public_file_bindings": public_file_bindings,
            "resource_authorization": {
                "cpu_core_hours": CAPS["cpu_core_hours"], "gpu_hours_a6000": CAPS["gpu_hours_a6000"],
                "max_concurrent_a6000_gpus": CAPS["max_concurrent_a6000_gpus"],
                "gpu_job_walltime_minutes": CAPS["gpu_job_walltime_minutes"],
                "peak_new_p6d_private_storage_bytes": CAPS["peak_new_p6d_private_storage_bytes"],
                "new_payload_checkpoint_source_dependency_download_bytes": CAPS["new_payload_checkpoint_source_dependency_download_bytes"],
                "new_checkpoints": CAPS["new_checkpoints"], "neural_training_or_finetuning": CAPS["neural_training_or_finetuning"],
                "shared_environment_modifications": CAPS["shared_environment_modifications"], "acmmm_modification": CAPS["acmmm_modification"],
                "all_failed_attempts_and_verification_counted": True,
            },
            "resource_accounting_at_freeze": {**baseline, "private_storage_at_freeze_bytes": int(storage_at_freeze["apparent_bytes"]),
                                               "private_storage_at_freeze_files": int(storage_at_freeze["file_count"]),
                                               "projected_total_cpu_core_hours": proj_cpu, "projected_total_gpu_hours": proj_gpu,
                                               "planned_total_storage_bytes": planned_total},
            "private_role_guard_receipt": {
                "role_guard_verified_before_access": True, "training_role_only": True, "training_scan_count": 15,
                "participant_count": 12, "development_closed": True, "former_locked_test_exposed_unavailable": True,
                "acmmm_isolation": True, "extraction_target_free": True, "target_arrays_not_persisted": True,
                "private_predeclaration_and_allowlist_hash_binding_recorded_in_private_receipt": True,
                "private_predeclaration_sha256_withheld_from_public_artifact": True,
                "p6b1_p6c_reuse_identity_hashes_verified": True,
                "p6da_deterministic_aliases_match_p6b1_p6c": True,
                "smoke_plan_predeclared": True,
            },
            "smoke_plan": {"transductive_allocation_count": 4, "transductive_variants": list(PRIMARY_VARIANTS),
                           "ubm_baseline_scan_alias": "scan_001", "ubm_allocation_id": smoke_ubm_aid,
                           "ubm_independent_frames_per_case": 8},
            "limitations": [
                "Discovery cohort only (12 participants/15 training-role scans); development CLOSED; former locked-test EXPOSED/unavailable; ACM MM isolated.",
                "Transductive_full501 is explicitly non-deployable retrospective scan-specific access sensitivity; UBM alternative is non-primary/non-deployable training-only scaler-access sensitivity; no calib64/calib52 substitute; official P6-B1 baseline remains primary.",
                "F3/F4 blockers, UBM Track-B/Brain-OF limitations and P7-A1a TECHNICAL_NO_GO preserved; no downloads/new checkpoints/neural training/shared-env edits/ACM MM changes.",
                "No confirmatory/FWER/causal/external/post-hoc-rescue claim; STOP after P6-D; P7 NOT AUTHORIZED.",
            ],
        }
        assert_public_safe = __import__("p6da_common").assert_public_safe_text
        assert_public_safe(json.dumps(public_freeze, sort_keys=True))
        write_json(P6DA_PREACCESS_FREEZE_PATH, public_freeze, private=False); os.chmod(P6DA_PREACCESS_FREEZE_PATH, 0o644)
        wall = time.monotonic() - started
        ledger = append_p6da_resource_event(root, {"phase": "p6da_task0_preaccess_freeze", "job": "p6da_setup",
                                                     "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                                                     "allocated_cpu_core_hours": float(wall / 3600.0), "allocated_gpu_hours": 0.0,
                                                     "success": True, "error": None})
        if not (ledger["within_cpu_cap"] and ledger["within_gpu_cap"] and ledger["within_storage_cap"]):
            raise P6DAError("P6-D-A cap exceeded after pre-access freeze")
        success = True
        print(json.dumps({"status": "PASS", "phase": "p6da_task0_preaccess_freeze", "starting_commit": starting_head,
                          "private_predeclaration_sha256": pre_sha,
                          "public_freeze_sha256": sha256_file(P6DA_PREACCESS_FREEZE_PATH),
                          "public_code_files": len(public_code_hashes), "public_file_bindings": len(public_file_bindings),
                          "reuse_files_bound": len(files), "resource_baseline": baseline,
                          "wall_seconds": round(float(wall), 3), "real_data_accessed": False}, sort_keys=True))
        return 0
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"; raise
    finally:
        if not success and root is not None and root.is_dir():
            try:
                wall = time.monotonic() - started
                append_p6da_resource_event(root, {"phase": "p6da_task0_preaccess_freeze_failed", "job": "p6da_setup",
                                                    "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                                                    "allocated_cpu_core_hours": float(wall / 3600.0), "allocated_gpu_hours": 0.0,
                                                    "success": False, "error": err_msg})
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
