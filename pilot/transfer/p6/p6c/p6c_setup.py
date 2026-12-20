#!/usr/bin/env python3
"""Create fresh P6-C private predeclaration/allowlist and public pre-access freeze.

Must run BEFORE any real EEG/target access for P6-C. Binds the training-only role
guard, training-role scan/participant aliases, Task-1 qualification and
independent verification identities, model source/checkpoint identities,
P6-B1 pretrained reuse artifacts/hashes, all P6-C code hashes, frozen config,
authorization caps and resource baseline. Fails closed and preserves prior data.
"""
from __future__ import annotations

import datetime
import hashlib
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
P6B1_DIR = WORKTREE / "pilot/transfer/p6/p6b1"
P6A1_DIR = WORKTREE / "pilot/transfer/p6/p6a1"
for _d in (str(HERE), str(P6B1_DIR), str(P6A1_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from p6c_common import (
    ARCHITECTURES,
    ENCODER_IDS,
    ENCODER_SPECS,
    IMMUTABLE_SPLIT_SHA256,
    MANIFEST_PATH,
    MANIFEST_SHA256,
    P6A1_CONFIG_PATH,
    P6A1_CONFIG_SHA256,
    P6A1_DIR as P6A1_COMMON_DIR,
    P6B0_CONFIG_PATH,
    P6B0_CONFIG_SHA256,
    P6B0A_CONFIG_PATH,
    P6B0A_CONFIG_SHA256,
    P6B0A_LEDGER_PATH,
    P6B0A_LEDGER_SHA256,
    P6B1_CACHE_RECEIPT_PATH,
    P6B1_CACHE_RECEIPT_SHA256,
    P6B1_DIR as P6B1_COMMON_DIR,
    P6B1_EXECUTION_RECEIPT_PATH,
    P6B1_EXECUTION_RECEIPT_SHA256,
    P6B1_FULL_CONFIG_PATH,
    P6B1_FULL_CONFIG_SHA256,
    P6B1_FULL_PREACCESS_FREEZE_PATH,
    P6B1_FULL_PREACCESS_FREEZE_SHA256,
    P6B1_P6C_PROPOSAL_PATH,
    P6B1_P6C_PROPOSAL_SHA256,
    P6B1_PILOT_RECEIPT_PATH,
    P6B1_PILOT_RECEIPT_SHA256,
    P6B1_REPAIR_RECEIPT_PATH,
    P6B1_REPAIR_RECEIPT_SHA256,
    P6B1_REPLAY_RECEIPT_PATH,
    P6B1_REPLAY_RECEIPT_SHA256,
    P6B1_REPLAY_REPORT_PATH,
    P6B1_REPLAY_REPORT_SHA256,
    P6B1_RESOURCE_LEDGER_PATH,
    P6B1_RESOURCE_LEDGER_SHA256,
    P6B1_SCIENTIFIC_DECISION_PATH,
    P6B1_SCIENTIFIC_DECISION_SHA256,
    P6B1_SCIENTIFIC_RESULTS_PATH,
    P6B1_SCIENTIFIC_RESULTS_SHA256,
    P6C_CONFIG_PATH,
    P6C_CONFIG_SHA256,
    P6CError,
    P6C_PREACCESS_FREEZE_PATH,
    RANDOM_SEEDS,
    ROI_ORDER_SHA256,
    SUPPORT_COUNT,
    TRAINING_RELEASE_METADATA_SHA256,
    append_p6c_resource_event,
    load_json,
    measure_p6c_storage,
    sha256_file,
    verify_p6c_config,
    verify_p6c_role_binding,
    write_json,
)
from p6c_random import verify_official_source

EXPECTED_CHECKPOINTS = {
    "F1": {"sha256": "0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178", "bytes": 19775842},
    "F2": {"sha256": "7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c", "bytes": 96612769},
}
PUBLIC_CODE_RELATIVE = [
    "pilot/transfer/p6/p6c/p6c_common.py",
    "pilot/transfer/p6/p6c/p6c_random.py",
    "pilot/transfer/p6/p6c/p6c_synth_qualify.py",
    "pilot/transfer/p6/p6c/p6c_task1_independent_verify_v1.py",
    "pilot/transfer/p6/p6c/p6c_task1_independent_verify_v2.py",
    "pilot/transfer/p6/p6c/p6c_store.py",
    "pilot/transfer/p6/p6c/p6c_analysis.py",
    "pilot/transfer/p6/p6c/p6c_extract.py",
    "pilot/transfer/p6/p6c/p6c_setup.py",
    "pilot/transfer/p6/p6c/p6c_cache_verify.py",
    "pilot/transfer/p6/p6c/p6c_readout_pilot.py",
    "pilot/transfer/p6/p6c/p6c_matrix_run.py",
    "pilot/transfer/p6/p6c/p6c_score.py",
    "pilot/transfer/p6/p6c/p6c_independent_replay.py",
    "pilot/transfer/p6/p6c/p6c_reports_build.py",
    "pilot/transfer/p6/p6c/p6c_closeout_verify.py",
    "pilot/transfer/p6/p6c/test_p6c.py",
]
PUBLIC_FILE_BINDING_PATHS = [
    "pilot/transfer/p6/p6c/P6C_FROZEN_CONFIG.json",
    "pilot/transfer/p6/p6c/P6C_INITIALIZATION_SOURCE_AUDIT.md",
    "pilot/transfer/p6/p6c/P6C_TASK1_QUALIFICATION_RECEIPT.json",
    "pilot/transfer/p6/p6c/P6C_TASK1_QUALIFICATION_REPORT.md",
    "pilot/transfer/p6/p6c/P6C_TASK1_INDEPENDENT_VERIFICATION_RECEIPT.json",
    "pilot/transfer/p6/p6c/P6C_TASK1_INDEPENDENT_VERIFICATION_REPORT.md",
    "pilot/transfer/p6/p6c/P6C_TASK1_INDEPENDENT_VERIFICATION_ATTEMPT1_FAILED_RECEIPT.json",
    "pilot/transfer/p6/p6c/P6C_TASK1_INDEPENDENT_VERIFICATION_ATTEMPT1_FAILED_REPORT.md",
    "pilot/transfer/p6/p6c/P6C_REPAIR_RECORD.md",
    "pilot/transfer/p6/p6c/pre_repair_task1/P6C_TASK1_QUALIFICATION_PRE_REPAIR_RECEIPT.json",
    "pilot/transfer/p6/p6c/pre_repair_task1/P6C_TASK1_QUALIFICATION_PRE_REPAIR_REPORT.md",
    "pilot/transfer/p6/p6c/pre_repair_task1/P6C_INITIALIZATION_SOURCE_AUDIT_PRE_REPAIR.md",
    "pilot/transfer/p6/p6c/pre_repair_task1/P6C_TASK1_INDEPENDENT_VERIFICATION_PRE_REPAIR_RECEIPT.json",
    "pilot/transfer/p6/p6c/pre_repair_task1/P6C_TASK1_INDEPENDENT_VERIFICATION_PRE_REPAIR_REPORT.md",
    "pilot/transfer/p6/p6b0/P6B0_FROZEN_CONFIG.json",
    "pilot/transfer/p6/p6b0/P6B0_ALLOCATION_MANIFEST.json",
    "pilot/transfer/p6/p6b0-amendment/P6B0A_FROZEN_CONFIG.json",
    "pilot/transfer/p6/p6b0-amendment/P6B0A_RESOURCE_LEDGER.json",
    "pilot/transfer/p6/p6a1/P6A1_QUALIFICATION_CONFIG.json",
    "pilot/transfer/p6/p6a1/p6a1_common.py",
    "pilot/transfer/p6/p6a1/p6a1_data.py",
    "pilot/transfer/p6/p6a1/p6a1_cbramod.py",
    "pilot/transfer/p6/p6a1/p6a1_labram.py",
    "pilot/transfer/p6/p6b1/P6B1_FULL_CONFIG.json",
    "pilot/transfer/p6/p6b1/P6B1_FULL_PREACCESS_FREEZE.json",
    "pilot/transfer/p6/p6b1/P6B1_FULL_EXECUTION_RECEIPT.json",
    "pilot/transfer/p6/p6b1/P6B1_SCIENTIFIC_RESULTS.json",
    "pilot/transfer/p6/p6b1/P6B1_SCIENTIFIC_DECISION.md",
    "pilot/transfer/p6/p6b1/P6B1_INDEPENDENT_REPLAY_RECEIPT.json",
    "pilot/transfer/p6/p6b1/P6B1_INDEPENDENT_REPLAY_REPORT.md",
    "pilot/transfer/p6/p6b1/P6B1_FULL_CACHE_VERIFICATION_RECEIPT.json",
    "pilot/transfer/p6/p6b1/P6B1_FULL_PILOT_VERIFICATION_RECEIPT.json",
    "pilot/transfer/p6/p6b1/P6B1_P6C_SCOPE_PROPOSAL.md",
    "pilot/transfer/p6/p6b1/P6B1_FULL_REPAIR_RECEIPT.json",
    "pilot/transfer/p6/p6b1/P6B1_FULL_RESOURCE_LEDGER.md",
    "pilot/transfer/p6/p6b1/p6b1_common.py",
    "pilot/transfer/p6/p6b1/p6b1_data.py",
    "pilot/transfer/p6/p6b1/p6b1_fitting.py",
    "pilot/transfer/p6/p6b1/p6b1_targets.py",
]


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _verify_release_metadata(path: Path, expected_sha: str, train_set: set[str]) -> None:
    if not path.is_file() or path.is_symlink() or sha256_file(path) != expected_sha:
        raise P6CError("P6-C release metadata missing/changed")
    rm = load_json(path)
    if rm.get("sha") != "dcec0d2c7fb2e8902b54f5b0245e847667937ea4":
        raise P6CError("release metadata revision mismatch")
    import re
    for row in rm.get("siblings", []):
        if not isinstance(row, dict) or not isinstance(row.get("rfilename"), str):
            raise P6CError("release metadata sibling malformed")
        name = row["rfilename"]
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise P6CError("unsafe release metadata filename")
        m = re.search(r"(sub[^-]+-scan\d+)", name)
        if m is not None and m.group(1) not in train_set:
            raise P6CError("release metadata contains non-training scan")


def main() -> int:
    started = time.monotonic(); cpu_start = time.process_time()
    root = Path(os.environ["P6C_PRIVATE_ROOT"]).resolve() if os.environ.get("P6C_PRIVATE_ROOT") else None
    success = False
    error_msg = None
    try:
        verify_p6c_config()
        if root is None or not root.is_dir() or root.is_symlink():
            raise P6CError("P6C_PRIVATE_ROOT missing/symlinked")
        for sub in ("features", "extraction", "artifacts", "predictions", "results", "replay", "receipts", "logs", "tmp", "attempts"):
            (root / sub).mkdir(parents=True, exist_ok=True, mode=0o700)
        qual_path = HERE / "P6C_TASK1_QUALIFICATION_RECEIPT.json"
        indep_path = HERE / "P6C_TASK1_INDEPENDENT_VERIFICATION_RECEIPT.json"
        qual = load_json(qual_path); indep = load_json(indep_path)
        if qual.get("verification_passed") is not True or qual.get("config_sha256") != P6C_CONFIG_SHA256:
            raise P6CError("Task-1 qualification receipt not PASS/fresh")
        if (indep.get("verification_passed") is not True or indep.get("config_sha256") != P6C_CONFIG_SHA256
                or indep.get("qualification_receipt_sha256") != sha256_file(qual_path)):
            raise P6CError("Task-1 independent verification receipt not PASS/fresh")
        b1_env = os.environ.get("P6B1_PRIVATE_ROOT")
        if not b1_env:
            raise P6CError("P6B1_PRIVATE_ROOT required for read-only pretrained reuse bindings")
        b1_root = Path(b1_env).resolve()
        b1_pre_path = b1_root / "full_predeclaration.json"
        if not b1_pre_path.is_file() or b1_pre_path.is_symlink():
            raise P6CError("P6-B1 private predeclaration missing/symlinked")
        b1_pre_sha = sha256_file(b1_pre_path)
        b1_pre = load_json(b1_pre_path)
        if (b1_pre.get("schema") != "p6b1-full-private-predeclaration-v1"
                or b1_pre.get("p6b1_full_config_sha256") != P6B1_FULL_CONFIG_SHA256
                or b1_pre.get("allocation_manifest_sha256") != MANIFEST_SHA256):
            raise P6CError("P6-B1 predeclaration schema/binding invalid")
        # Bind role metadata (metadata only; no EEG/target opened).
        immutable_split = dict(b1_pre["immutable_split"])
        training_manifest = dict(b1_pre["training_manifest"])
        release_metadata = dict(b1_pre["release_metadata"])
        if immutable_split.get("sha256") != IMMUTABLE_SPLIT_SHA256 or release_metadata.get("sha256") != TRAINING_RELEASE_METADATA_SHA256:
            raise P6CError("immutable split/release metadata frozen hash mismatch")
        sp = Path(immutable_split["path"]); mp = Path(training_manifest["path"]); rp = Path(release_metadata["path"])
        if sha256_file(sp) != IMMUTABLE_SPLIT_SHA256:
            raise P6CError("immutable split file hash mismatch")
        if sha256_file(mp) != training_manifest.get("sha256"):
            raise P6CError("training manifest file hash mismatch")
        split = load_json(sp); tm = load_json(mp)
        train = list(split["train"])
        if len(train) != 15 or len(set(train)) != 15 or len({s.split("-scan")[0] for s in train}) != 12:
            raise P6CError("training split counts invalid")
        if set(split["dev"]) & set(train) or set(split["test"]) & set(train):
            raise P6CError("training split intersects closed/exposed roles")
        _verify_release_metadata(rp, TRAINING_RELEASE_METADATA_SHA256, set(train))
        # Deterministic aliases and alignment with verified P6-B1 aliases (required for pretrained reuse).
        sorted_train = sorted(train)
        people_sorted = sorted({s.split("-scan")[0] for s in train})
        p_alias_by_id = {pid: f"participant_{idx:03d}" for idx, pid in enumerate(people_sorted)}
        scan_bindings = []
        for idx, sid in enumerate(sorted_train, 1):
            pid = sid.split("-scan")[0]
            scan_bindings.append({"alias": f"scan_{idx:03d}", "scan_id": sid, "participant_id": pid,
                                  "participant_alias": p_alias_by_id[pid]})
        participant_aliases = [{"participant_id": pid, "alias": p_alias_by_id[pid]} for pid in people_sorted]
        b1_scan_bindings = sorted(b1_pre["scan_bindings"], key=lambda r: r["alias"])
        b1_participant_aliases = sorted(b1_pre["participant_aliases"], key=lambda r: r["alias"])
        norm_b1_scans = [{"alias": r["alias"], "scan_id": str(r["scan_id"]), "participant_id": str(r["participant_id"]),
                          "participant_alias": r["participant_alias"]} for r in b1_scan_bindings]
        norm_b1_parts = [{"participant_id": str(r["participant_id"]), "alias": r["alias"]} for r in b1_participant_aliases]
        if norm_b1_scans != scan_bindings or norm_b1_parts != participant_aliases:
            raise P6CError("P6-C deterministic aliases differ from P6-B1 aliases; pretrained reuse alignment impossible")
        aliases = [r["alias"] for r in scan_bindings]
        # Create role allowlist.
        allow_path = root / "role_allowlist_p6c.json"
        pre_path = root / "p6c_predeclaration.json"
        if allow_path.exists() or pre_path.exists() or P6C_PREACCESS_FREEZE_PATH.exists():
            raise P6CError("P6-C predeclaration/allowlist/pre-access freeze already exists; refusing overwrite")
        allowlist = {
            "schema": "p6c-training-scan-allowlist-private-v1", "stage": "P6-C",
            "created_utc": _now(), "role": "training-only", "scan_ids": sorted_train,
            "development_access": False, "locked_test_access": False,
            "target_array_persistence": False, "extraction_target_free": True,
            "scope": "P6-C authorized 12-participant/15-training-scan NeuroBOLT discovery cohort only; development CLOSED; former locked-test EXPOSED/unavailable; ACM MM isolated; no external data",
        }
        write_json(allow_path, allowlist, private=True)
        allow_sha = sha256_file(allow_path)
        # Model/source/checkpoint identities and public fingerprints from Task-1.
        model_paths = {}
        for arch in ARCHITECTURES:
            b1mp = b1_pre["model_paths"][arch]
            src_root = Path(b1mp["source_root"]).resolve()
            ckpt = Path(b1mp["checkpoint"]).resolve()
            sinfo = verify_official_source(arch, src_root)
            if not ckpt.is_file() or ckpt.is_symlink():
                raise P6CError(f"{arch} checkpoint missing/symlinked")
            exp = EXPECTED_CHECKPOINTS[arch]
            if ckpt.stat().st_size != exp["bytes"] or sha256_file(ckpt) != exp["sha256"]:
                raise P6CError(f"{arch} checkpoint identity mismatch")
            if arch == "F1" and sinfo.get("source_revision") != "b9e961003214326972c567eff390e75b0287e32a":
                raise P6CError("F1 source revision mismatch")
            model_paths[arch] = {"source_root": str(src_root), "checkpoint": str(ckpt)}
        # Encoder fingerprints from Task-1 public qualification receipt.
        expected_fp = {}
        for eid in ENCODER_IDS:
            e = qual["encoders"][eid]
            if e.get("checkpoint_loaded") is not False or e.get("learned_tensors_equal_pretrained_count") != 0:
                raise P6CError("Task-1 qualification encoder provenance invalid")
            expected_fp[eid] = str(e["state_fingerprint_sha256"])
        if any(len(v) != 64 for v in expected_fp.values()) or len(set(expected_fp.values())) != 10:
            raise P6CError("expected encoder fingerprints invalid/not distinct")
        # P6-B1 pretrained feature-cache and result reuse bindings (read-only; target-free).
        b1_extract_path = b1_root / "full/extraction/f1f2.json"
        if not b1_extract_path.is_file() or b1_extract_path.is_symlink():
            raise P6CError("P6-B1 extraction receipt missing/symlinked")
        b1_extract = load_json(b1_extract_path)
        if (b1_extract.get("schema") != "p6b1-full-extraction-job-private-v1"
                or b1_extract.get("job") != "f1f2"
                or b1_extract.get("target_source_opened") is not False
                or b1_extract.get("development_access") is not False
                or b1_extract.get("locked_test_access") is not False
                or b1_extract.get("run_repeat") is not True
                or sorted(b1_extract.get("scan_aliases", [])) != aliases):
            raise P6CError("P6-B1 extraction receipt contract invalid")
        b1_feature_files = {}
        for alias in aliases:
            rec = b1_extract["cache_records"][alias]
            p = b1_root / str(rec["relative_path"])
            if not p.is_file() or p.is_symlink():
                raise P6CError("P6-B1 feature cache missing/symlinked")
            actual = sha256_file(p)
            if actual != rec["sha256"] or p.stat().st_size != int(rec["bytes"]):
                raise P6CError("P6-B1 feature cache hash/bytes mismatch")
            with np.load(p, allow_pickle=False) as z:
                for key in ("F1_ordered", "F2_ordered"):
                    if key not in z.files:
                        raise P6CError("P6-B1 feature cache missing primary ordered key")
                    a = np.asarray(z[key])
                    if a.shape != (SUPPORT_COUNT, 800) or a.dtype != np.float32 or not np.isfinite(a).all():
                        raise P6CError("P6-B1 pretrained ordered feature array invalid")
            b1_feature_files[alias] = {"path": str(p.resolve()), "sha256": actual,
                                        "bytes": int(p.stat().st_size), "keys_checked": ["F1_ordered", "F2_ordered"]}
        b1_run_path = b1_root / "full/results/production_run_private.json"
        b1_score_path = b1_root / "full/results/scoring_results_private.json"
        b1_arrays_path = b1_root / "full/results/scoring_arrays_private.npz"
        for p in (b1_run_path, b1_score_path, b1_arrays_path):
            if not p.is_file() or p.is_symlink():
                raise P6CError("P6-B1 reuse results file missing/symlinked")
        b1_run = load_json(b1_run_path)
        if (b1_run.get("schema") != "p6b1-full-production-run-private-v1"
                or int(b1_run.get("record_count", -1)) != 20736
                or b1_run.get("full_preaccess_freeze_sha256") != P6B1_FULL_PREACCESS_FREEZE_SHA256):
            raise P6CError("P6-B1 production run receipt invalid")
        # Production shard receipt lookup.
        shard_by = {(str(r["task_id"]), int(r["universe"])): r for r in b1_run["shard_receipts"]}
        pred_shards: dict[str, Any] = {}
        for variant in ("F1_ordered", "F2_ordered"):
            pred_shards[variant] = {}
            for u in range(4):
                sr = shard_by[(variant, u)]
                idx_p = b1_root / str(sr["artifact_index_relative"])
                art_p = b1_root / str(sr["artifact_bin_relative"])
                pidx_p = b1_root / str(sr["prediction_index_relative"])
                pbin_p = b1_root / str(sr["prediction_bin_relative"])
                for p in (idx_p, art_p, pidx_p, pbin_p):
                    if not p.is_file() or p.is_symlink():
                        raise P6CError("P6-B1 prediction shard file missing/symlinked")
                if sha256_file(idx_p) != sr["index_sha256"] or sha256_file(art_p) != sr["artifact_sha256"]:
                    raise P6CError("P6-B1 artifact shard hash mismatch")
                if sha256_file(pidx_p) != sr["prediction_index_sha256"] or sha256_file(pbin_p) != sr["prediction_sha256"]:
                    raise P6CError("P6-B1 prediction shard hash mismatch")
                pred_shards[variant][str(u)] = {
                    "index_path": str(idx_p.resolve()), "index_sha256": sha256_file(idx_p),
                    "artifact_bin_path": str(art_p.resolve()), "artifact_bin_sha256": sha256_file(art_p),
                    "pred_index_path": str(pidx_p.resolve()), "prediction_index_sha256": sha256_file(pidx_p),
                    "pred_bin_path": str(pbin_p.resolve()), "prediction_bin_sha256": sha256_file(pbin_p),
                    "record_count": int(sr["record_count"]),
                }
        b1_score = load_json(b1_score_path)
        if (b1_score.get("schema") != "p6b1-full-scoring-private-v1"
                or b1_score.get("production_run_receipt_sha256") != sha256_file(b1_run_path)
                or b1_score.get("scoring_arrays_private_sha256") != sha256_file(b1_arrays_path)):
            raise P6CError("P6-B1 scoring result/receipt hash binding invalid")
        ref_hashes = {}
        for u in range(4):
            h = b1_score["common_reference_summary"][str(u)].get("variance_sha256_private")
            if not isinstance(h, str) or len(h) != 64:
                raise P6CError("P6-B1 common-reference denominator hash missing")
            ref_hashes[str(u)] = h
        with np.load(b1_arrays_path, allow_pickle=False) as z:
            if z["common_reference_nmse"].shape != (432, 12, 12):
                raise P6CError("P6-B1 scoring arrays shape invalid")
            if len(b1_score.get("group_keys", [])) != 432:
                raise P6CError("P6-B1 scoring group_keys invalid")
        pretrained_reuse = {
            "p6b1_private_root": str(b1_root),
            "p6b1_predeclaration": {"path": str(b1_pre_path.resolve()), "sha256": b1_pre_sha},
            "p6b1_predeclaration_sha256": b1_pre_sha,
            "p6b1_extraction_receipt": {"path": str(b1_extract_path.resolve()), "sha256": sha256_file(b1_extract_path)},
            "p6b1_production_run_receipt": {"path": str(b1_run_path.resolve()), "sha256": sha256_file(b1_run_path)},
            "p6b1_scoring_results": {"path": str(b1_score_path.resolve()), "sha256": sha256_file(b1_score_path)},
            "p6b1_scoring_arrays": {"path": str(b1_arrays_path.resolve()), "sha256": sha256_file(b1_arrays_path)},
            "p6b1_feature_files": b1_feature_files,
            "p6b1_pretrained_prediction_shards": pred_shards,
            "p6b1_common_reference_variance_sha256_private": ref_hashes,
            "reused_condition_groups_count": 16,
            "reuse_only_no_refit": True,
            "read_only": True,
        }
        predecl = {
            "schema": "p6c-private-predeclaration-v1", "stage": "P6-C", "phase": "FULL_EXECUTION",
            "created_utc": _now(), "role": "training-only",
            "scope": "P6-C Tasks 0-4 bounded architecture-matched random pretraining controls on the existing 12-participant/15-training-scan discovery cohort; STOP after P6-C; P6-D/P7 not authorized",
            "access_flags": {"development": False, "locked_test": False, "extraction_target_access": False,
                             "authorized_p6c_bounded_execution": True},
            "p6b0a_config_sha256": P6B0A_CONFIG_SHA256,
            "allocation_manifest_sha256": MANIFEST_SHA256,
            "p6c_frozen_config_sha256": P6C_CONFIG_SHA256,
            "immutable_split": immutable_split, "training_manifest": training_manifest,
            "release_metadata": release_metadata,
            "role_allowlist": {"path": str(allow_path.resolve()), "sha256": allow_sha},
            "participant_aliases": participant_aliases, "scan_bindings": scan_bindings,
            "target_scan_ids": sorted_train,
            "random_seeds": list(RANDOM_SEEDS), "architectures": list(ARCHITECTURES),
            "expected_encoder_fingerprints": expected_fp,
            "model_paths": model_paths,
            "pretrained_reuse": pretrained_reuse,
        }
        write_json(pre_path, predecl, private=True)
        predecl_loaded = load_json(pre_path)
        pre_sha = sha256_file(pre_path)
        # Verify complete role/reuse binding and capture normalized role binding.
        rb = verify_p6c_role_binding(predecl_loaded, verify_pretrained_reuse_hashes=True)
        if len(rb["all_scan_aliases"]) != 15:
            raise P6CError("role binding aliases invalid")
        # Verify P6-B1 public preaccess freeze code hashes indirectly by calling its verifier.
        import p6b1_full_common as b1common
        b1common.verify_full_preaccess_freeze()
        # Starting commit check.
        r_head = subprocess.run(["git", "-C", str(WORKTREE), "rev-parse", "HEAD"], capture_output=True, text=True)
        if r_head.returncode != 0:
            raise P6CError("cannot resolve git HEAD")
        starting_head = r_head.stdout.strip()
        if starting_head != "0fc739906c33c1b6fbd9c73c4d389dcd07d01e54":
            raise P6CError(f"unexpected starting HEAD {starting_head}; stop and report")
        # Public code and file bindings.
        public_code_hashes = {}
        for rel in PUBLIC_CODE_RELATIVE:
            fp = WORKTREE / rel
            if not fp.is_file() or fp.is_symlink():
                raise P6CError(f"required P6-C code file missing: {rel}")
            public_code_hashes[rel] = {"bytes": fp.stat().st_size, "sha256": sha256_file(fp)}
        public_file_bindings = {}
        for rel in PUBLIC_FILE_BINDING_PATHS:
            fp = WORKTREE / rel
            if not fp.is_file() or fp.is_symlink():
                raise P6CError(f"required public file missing: {rel}")
            public_file_bindings[rel] = {"bytes": fp.stat().st_size, "sha256": sha256_file(fp)}
        # Resource accounting at freeze.
        ledger_path = root / "receipts/resource_events_p6c.json"
        if ledger_path.is_file():
            led = load_json(ledger_path)
            baseline = {"events_count": len(led.get("events", [])),
                        "cumulative_allocated_cpu_core_hours": float(led.get("cumulative_allocated_cpu_core_hours", 0.0)),
                        "cumulative_allocated_gpu_hours": float(led.get("cumulative_allocated_gpu_hours", 0.0))}
        else:
            baseline = {"events_count": 0, "cumulative_allocated_cpu_core_hours": 0.0, "cumulative_allocated_gpu_hours": 0.0}
        storage_at_freeze = measure_p6c_storage(root)
        public_freeze = {
            "schema": "p6c-preaccess-freeze-v1", "stage": "P6-C",
            "phase": "Task-0 protocol/config/source/seed/initialization/role/resource/tolerance pre-access freeze",
            "created_utc": _now(),
            "status": "P6C_BOUNDED_EXECUTION_AUTHORIZED_STOP_AFTER_P6C_P6D_P7_NOT_AUTHORIZED",
            "starting_commit": starting_head,
            "authorization_basis": "Explicit researcher P6-C bounded execution authorization after accepted P6B1_FULL_COMPLETE_INDEPENDENTLY_VERIFIED; transition recorded in CURRENT_STAGE.md before real-data access.",
            "pre_real_data_access_state": {
                "task1_synthetic_qualification_pass": True,
                "task1_independent_verification_pass": True,
                "real_scan_extraction_caches_created": False,
                "real_targets_opened_for_fitting_or_scoring": False,
                "random_matrix_executed": False,
                "scoring_executed": False,
                "independent_replay_executed": False,
            },
            "public_bindings": {
                "p6c_frozen_config_sha256": P6C_CONFIG_SHA256,
                "unchanged_allocation_manifest_sha256": MANIFEST_SHA256,
                "p6b0a_config_sha256": P6B0A_CONFIG_SHA256,
                "p6b0a_resource_ledger_sha256": P6B0A_LEDGER_SHA256,
                "p6b0_config_sha256": P6B0_CONFIG_SHA256,
                "p6a1_qualification_config_sha256": P6A1_CONFIG_SHA256,
                "p6b1_full_config_sha256": P6B1_FULL_CONFIG_SHA256,
                "p6b1_full_preaccess_freeze_sha256": P6B1_FULL_PREACCESS_FREEZE_SHA256,
                "p6b1_full_execution_receipt_sha256": P6B1_EXECUTION_RECEIPT_SHA256,
                "p6b1_scientific_results_sha256": P6B1_SCIENTIFIC_RESULTS_SHA256,
                "p6b1_scientific_decision_sha256": P6B1_SCIENTIFIC_DECISION_SHA256,
                "p6b1_independent_replay_receipt_sha256": P6B1_REPLAY_RECEIPT_SHA256,
                "p6b1_independent_replay_report_sha256": P6B1_REPLAY_REPORT_SHA256,
                "p6b1_cache_verification_receipt_sha256": P6B1_CACHE_RECEIPT_SHA256,
                "p6b1_pilot_verification_receipt_sha256": P6B1_PILOT_RECEIPT_SHA256,
                "p6b1_p6c_scope_proposal_sha256": P6B1_P6C_PROPOSAL_SHA256,
                "p6b1_repair_receipt_sha256": P6B1_REPAIR_RECEIPT_SHA256,
                "p6b1_full_resource_ledger_sha256": P6B1_RESOURCE_LEDGER_SHA256,
                "task1_qualification_receipt_sha256": public_file_bindings["pilot/transfer/p6/p6c/P6C_TASK1_QUALIFICATION_RECEIPT.json"]["sha256"],
                "task1_independent_verification_receipt_sha256": public_file_bindings["pilot/transfer/p6/p6c/P6C_TASK1_INDEPENDENT_VERIFICATION_RECEIPT.json"]["sha256"],
                "initialization_source_audit_sha256": public_file_bindings["pilot/transfer/p6/p6c/P6C_INITIALIZATION_SOURCE_AUDIT.md"]["sha256"],
                "private_predeclaration_sha256_withheld_from_public_artifact": True,
                "private_role_allowlist_sha256_withheld_from_public_artifact": True,
            },
            "public_code_hashes": public_code_hashes,
            "public_file_bindings": public_file_bindings,
            "resource_authorization": {
                "cpu_core_hours": 12.0, "gpu_hours_a6000": 4.0,
                "max_concurrent_a6000_gpus": 1, "gpu_job_walltime_minutes": 30.0,
                "peak_new_p6c_private_storage_bytes": 10000000000,
                "new_payload_checkpoint_source_dependency_download_bytes": 0,
                "new_checkpoints": 0, "neural_training_or_finetuning": False,
                "shared_environment_modifications": 0, "acmmm_modification": False,
                "all_failed_attempts_and_verification_counted": True,
            },
            "resource_accounting_at_freeze": {
                **baseline,
                "private_storage_at_freeze_bytes": int(storage_at_freeze["apparent_bytes"]),
                "private_storage_at_freeze_files": int(storage_at_freeze["file_count"]),
            },
            "private_role_guard_receipt": {
                "role_guard_verified_before_access": True,
                "training_role_only": True,
                "training_scan_count": 15, "participant_count": 12,
                "development_closed": True, "former_locked_test_exposed_unavailable": True,
                "acmmm_isolation": True,
                "extraction_target_free": True,
                "target_arrays_not_persisted": True,
                "private_predeclaration_and_allowlist_hash_binding_recorded_in_private_receipt": True,
                "private_predeclaration_sha256_withheld_from_public_artifact": True,
                "p6b1_pretrained_reuse_identity_hashes_verified": True,
                "p6c_training_only_slot_and_alias_mapping_matches_p6b1": True,
            },
            "random_encoder_freezes": {
                "architectures": {"F1": "CBraMod", "F2": "LaBraM_Base"},
                "seeds": list(RANDOM_SEEDS), "encoders": list(ENCODER_IDS),
                "expected_encoder_state_fingerprints_sha256": expected_fp,
                "checkpoint_loaded_random": False,
                "seed_protocol": ["random.seed(seed)", "numpy.random.seed(seed)", "torch.manual_seed(seed)", "if CUDA available torch.cuda.manual_seed_all(seed)"],
                "initialization_source_audit": "P6C_INITIALIZATION_SOURCE_AUDIT.md",
                "task1_qualification_receipt": "P6C_TASK1_QUALIFICATION_RECEIPT.json",
                "task1_independent_verification_receipt": "P6C_TASK1_INDEPENDENT_VERIFICATION_RECEIPT.json",
                "tolerances": {
                    "forward_parity_F1_atol": 1e-4, "forward_parity_F1_rtol": 1e-3,
                    "forward_parity_F2_atol": 1e-4, "forward_parity_F2_rtol": 1e-3,
                    "repeat_determinism_F1_atol": 1e-4, "repeat_determinism_F1_rtol": 1e-3,
                    "repeat_determinism_F2_atol": 1e-4, "repeat_determinism_F2_rtol": 1e-3,
                    "batch_consistency_F1_atol": 0.005, "batch_consistency_F1_rtol": 0.01,
                    "batch_consistency_F2_atol": 0.02, "batch_consistency_F2_rtol": 0.02,
                    "coefficient_max_abs": 1e-6, "intercept_max_abs": 1e-8,
                    "prediction_max_abs": 1e-5, "prediction_max_rel": 1e-5,
                    "selection_curve_max_abs": 1e-6, "achieved_df_max_abs": 1e-8,
                    "arm_c_target_df_max_rel": 1e-6, "alpha_normalized_max_rel": 1e-7,
                    "scaler_mean_max_abs": 1e-10, "scaler_scale_max_abs": 1e-10,
                    "metric_abs_tol": 1e-8, "metric_rel_tol": 1e-8,
                },
            },
            "limitations": [
                "Fully random downstream encoding only; LaBraM released forward does not instantiate/load VQ-NSP tokenizer; tokenizer-only control deferred/not primary.",
                "Restricted to F1 CBraMod and F2 LaBraM Base on existing 12-participant/15-training-scan discovery cohort; F3/F4 remain blocked.",
                "Seeds are repeated initialization controls; no seed selection, no n=60 seed-level inflation, no confirmatory FWER gate, no causal/external/generalization claim.",
                "Development CLOSED; former locked-test EXPOSED/unavailable; ACM MM isolated; UBM/Brain-OF limitations and P7-A1a TECHNICAL_NO_GO preserved.",
                "P6-C stop boundary: P6-D/P7 NOT AUTHORIZED.",
            ],
        }
        write_json(P6C_PREACCESS_FREEZE_PATH, public_freeze, private=False)
        os.chmod(P6C_PREACCESS_FREEZE_PATH, 0o644)
        success = True
        print(json.dumps({
            "status": "PASS", "phase": "p6c_task0_preaccess_freeze",
            "starting_commit": starting_head, "private_predeclaration_sha256": pre_sha,
            "public_freeze_sha256": sha256_file(P6C_PREACCESS_FREEZE_PATH),
            "training_scans": 15, "participants": 12, "encoders": 10,
            "p6b1_feature_files_bound": len(b1_feature_files),
            "p6b1_prediction_shards_bound": 8,
            "resource_baseline": baseline, "private_storage_at_freeze_bytes": storage_at_freeze["apparent_bytes"],
            "public_code_files": len(public_code_hashes), "public_file_bindings": len(public_file_bindings),
            "real_data_accessed": False,
        }, sort_keys=True))
        return 0
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        wall = time.monotonic() - started
        try:
            if root is not None and root.is_dir():
                append_p6c_resource_event(root, {
                    "phase": "p6c_task0_preaccess_freeze", "job": "p6c_setup",
                    "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                    "allocated_cpu_core_hours": float(wall / 3600.0), "allocated_gpu_hours": 0.0,
                    "success": bool(success), "error": error_msg,
                })
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
