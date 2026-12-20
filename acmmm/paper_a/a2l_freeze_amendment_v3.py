"""A2-L pre-selection freeze amendment v3 after preserved parent aggregation bug.

All 36 real-data worker trajectories completed under freeze v2; parent failed in
post-worker selection aggregation because checkpoint CE dict keys were ints in
memory while lookup used string '30'. No retraining, no selection freeze, no
assessment scoring occurred. Preserves v2 receipt/failure logs/36 worker outputs,
fixes parent key types + reuse-completed-workers aggregation-only path, and
issues canonical freeze v3 bound to current code hashes. No scientific change.
"""

from __future__ import annotations

import json
import hashlib
import shutil
import sys
import resource
import time
from pathlib import Path

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2l_common as common  # noqa: E402
from acmmm.paper_a import a2l_authorization_and_freeze as af  # noqa: E402

RECEIPTS = WORKTREE / "acmmm/paper_a/receipts"
STAGE = common.STAGE_ROOT_DEFAULT
LOGS = STAGE / "logs_v1"


def main() -> None:
    t0 = time.time()
    v2_pub = RECEIPTS / "A2L_L0_PRE_SCORE_FREEZE_RECEIPT.json"
    v2_priv = STAGE / "freeze_v2/a2l_pre_score_freeze_private_v2.json"
    failed_log = LOGS / "a2l_real_data_qualification_failed__v0001.log"
    console_log = LOGS / "a2l_l2_parent_console__v0001.log"
    preserved_v2 = STAGE / "preserved_superseded_freeze_v2"
    for p in (v2_pub, v2_priv, failed_log, console_log):
        if not p.is_file():
            raise FileNotFoundError(f"Missing expected v2/parent-failure artifact: {p}")
    if preserved_v2.exists():
        raise FileExistsError("Preserved v2 namespace already exists")
    # Verify all 36 worker results exist/completed and no selection public receipt exists yet.
    specs = common.all_trajectory_specs()
    for spec in specs:
        rp = STAGE / "real_v1/worker_results" / spec["trajectory_id"] / "result_private_v1.json"
        if not rp.is_file():
            raise FileNotFoundError(f"Missing completed worker result: {rp}")
        doc = json.loads(rp.read_text(encoding="utf-8"))
        if doc.get("status") != "REAL_TRAJECTORY_COMPLETED" or doc.get("assessment_roles_accessed") is not False:
            raise ValueError(f"Worker result not valid/completed: {rp}")
    if (RECEIPTS / "A2L_L2_TRAINING_SELECTION_RECEIPT.json").exists() or (STAGE / "real_v1/selection_frozen_private_v1.json").exists():
        raise ValueError("Selection already frozen before v3 amendment unexpectedly")
    if (STAGE / "real_v1/eval_v1").exists() or (RECEIPTS / "A2L_L2_REAL_DATA_QUALIFICATION_RECEIPT.json").exists():
        raise ValueError("Assessment evaluation unexpectedly exists before v3 amendment")
    failed_text = failed_log.read_text(encoding="utf-8")
    if "KeyError: '30'" not in failed_text:
        raise ValueError("Expected preserved parent KeyError failure log missing signature")
    v2_pub_sha = common.sha256_file(v2_pub)
    v2_priv_sha = common.sha256_file(v2_priv)
    failed_log_sha = common.sha256_file(failed_log)
    console_log_sha = common.sha256_file(console_log)
    v2_doc = json.loads(v2_pub.read_text(encoding="utf-8"))
    preserved_v2.mkdir(parents=True)
    shutil.move(str(v2_priv), str(preserved_v2 / "a2l_pre_score_freeze_private_v2.json"))
    shutil.move(str(v2_pub), str(RECEIPTS / "A2L_L0_PRE_SCORE_FREEZE_RECEIPT_SUPERSEDED_V2.json"))
    if common.sha256_file(RECEIPTS / "A2L_L0_PRE_SCORE_FREEZE_RECEIPT_SUPERSEDED_V2.json") != v2_pub_sha:
        raise RuntimeError("v2 superseded public copy hash mismatch")
    if common.sha256_file(preserved_v2 / "a2l_pre_score_freeze_private_v2.json") != v2_priv_sha:
        raise RuntimeError("v2 superseded private copy hash mismatch")
    auth_path = RECEIPTS / "A2L_L0_OFFICIAL_CODE_USE_AUTHORIZATION_RECEIPT.json"
    auth_sha = common.sha256_file(auth_path)
    if auth_sha != v2_doc["authorization_receipt_sha256"]:
        raise ValueError("Authorization receipt hash changed since v2")
    code_hashes = {rel: common.sha256_file(WORKTREE / rel) for rel in common.FROZEN_CODE_FILES}
    old_hashes = v2_doc["frozen_contract"]["code_hashes_at_freeze"]
    changed = {rel: {"v2": old_hashes.get(rel), "v3": code_hashes[rel]} for rel in sorted(code_hashes) if old_hashes.get(rel) != code_hashes[rel]}
    feature_hashes = v2_doc["frozen_contract"]["l2_real_data_qualification_protocol"]["feature_preprocessing"]["feature_hashes_expected"]
    contract = af._build_contract(
        scope_sha=v2_doc["scope_preflight_receipt_sha256"],
        authorization_sha=auth_sha,
        code_hashes=code_hashes,
        feature_hashes=feature_hashes,
        official_commit=common.EXPECTED_OFFICIAL_LSMI_COMMIT,
        prior_blocker_sha=common.EXPECTED_PRIOR_BLOCKER_RECEIPT_SHA,
        prior_closeout_sha=common.EXPECTED_PRIOR_BLOCKER_CLOSEOUT_SHA,
    )
    contract["supersedes_superseded_freeze_v1_public_sha256"] = v2_doc["supersedes_freeze_v1_public_sha256"]
    contract["supersedes_superseded_freeze_v2_public_sha256"] = v2_pub_sha
    contract["prior_failed_parent_v1_preservation"] = {
        "log_relative_path": "logs_v1/a2l_real_data_qualification_failed__v0001.log",
        "log_sha256": failed_log_sha,
        "console_log_relative_path": "logs_v1/a2l_l2_parent_console__v0001.log",
        "console_log_sha256": console_log_sha,
        "root_cause": "Parent selection aggregation rec dictionary stored checkpoint CE keys as ints in memory but E1C comparator lookup used string key '30', raising KeyError after all 36 worker fits completed; no selection/assessment receipt written. Fixed by string keys and added --reuse-completed-workers aggregation-only path; 36 completed worker trajectories/checkpoints reused without retraining.",
        "all_36_workers_completed": True,
        "selection_not_frozen": True,
        "assessment_not_scored": True,
        "retraining_performed": False,
        "failed_attempt_counted_in_resources": True,
    }
    contract["amendment_reason"] = "Preserved parent post-worker aggregation key-type bug after all 36 frozen worker fits completed; harness-only fix and aggregation reuse; no scientific settings/thresholds/grid or worker results changed; no selection/assessment scoring occurred before amendment."
    contract_sha = common.canonical_sha(contract)
    cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
    wall = float(time.time() - t0)
    private = {
        "schema_version": "paper_a_a2l_pre_score_freeze_private_v3_amendment",
        "status": "A2L_PRE_SCORE_PROTOCOL_FROZEN_VERIFIED",
        "date": "2026-12-20",
        "base_head": common.EXPECTED_BASE_HEAD,
        "scope_preflight_receipt_sha256": v2_doc["scope_preflight_receipt_sha256"],
        "authorization_receipt_sha256": auth_sha,
        "frozen_contract_sha256": contract_sha,
        "frozen_contract": contract,
        "supersedes_freeze_v1_public_sha256": v2_doc["supersedes_freeze_v1_public_sha256"],
        "supersedes_freeze_v2_public_sha256": v2_pub_sha,
        "supersedes_freeze_v2_private_sha256": v2_priv_sha,
        "failed_l1_v1_public_receipt_sha256": v2_doc["failed_l1_v1_public_receipt_sha256"],
        "failed_l1_v1_formal_log_sha256": v2_doc["failed_l1_v1_formal_log_sha256"],
        "failed_parent_v1_log_sha256": failed_log_sha,
        "failed_parent_v1_console_log_sha256": console_log_sha,
        "changed_code_files_v2_to_v3": changed,
        "verified_inputs": {
            "official_commit": common.EXPECTED_OFFICIAL_LSMI_COMMIT,
            "official_source_hashes": dict(common.EXPECTED_LSMI_SOURCE_HASHES),
            "feature_hashes": feature_hashes,
            "e1c_standardized_npz_sha256": common.EXPECTED_E1C_STANDARDIZED_NPZ_SHA,
        },
        "all_pre_score_checks_passed": True,
        "no_l2_assessment_scoring_before_amendment": True,
        "failed_l1_v1_preserved_and_counted": True,
        "failed_parent_v1_preserved_and_counted": True,
        "all_36_worker_results_completed_reused_no_retraining": True,
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
        "gpu_hours": 0.0,
    }
    priv_path = STAGE / "freeze_v3/a2l_pre_score_freeze_private_v3.json"
    if priv_path.exists():
        raise FileExistsError("Refusing to overwrite freeze v3 private")
    common.write_json(priv_path, private)
    public = {
        "schema_version": "paper_a_a2l_pre_score_freeze_receipt_v3_amendment",
        "status": "A2L_PRE_SCORE_PROTOCOL_FROZEN_VERIFIED",
        "date": "2026-12-20",
        "base_head": common.EXPECTED_BASE_HEAD,
        "scope_preflight_receipt_sha256": v2_doc["scope_preflight_receipt_sha256"],
        "authorization_receipt_sha256": auth_sha,
        "frozen_contract_sha256": contract_sha,
        "frozen_contract": contract,
        "verified_inputs_summary": private["verified_inputs"],
        "supersedes_superseded_freeze_v1_public_sha256": v2_doc["supersedes_freeze_v1_public_sha256"],
        "supersedes_superseded_freeze_v2_public_sha256": v2_pub_sha,
        "supersedes_freeze_v2_private_sha256": v2_priv_sha,
        "failed_l1_v1_public_receipt_sha256": v2_doc["failed_l1_v1_public_receipt_sha256"],
        "failed_l1_v1_formal_log_sha256": v2_doc["failed_l1_v1_formal_log_sha256"],
        "failed_parent_v1_log_sha256": failed_log_sha,
        "failed_parent_v1_console_log_sha256": console_log_sha,
        "prior_failed_parent_v1_preservation": contract["prior_failed_parent_v1_preservation"],
        "changed_code_files_v2_to_v3": changed,
        "all_pre_score_checks_passed": True,
        "no_l2_assessment_scoring_before_amendment": True,
        "failed_l1_v1_preserved_and_counted": True,
        "failed_parent_v1_preserved_and_counted": True,
        "all_36_worker_results_completed_reused_no_retraining": True,
        "private_results_sha256": common.sha256_file(priv_path),
        "private_artifact_namespace": "acmmm-data/paper_a-a2l/freeze_v3",
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
        "gpu_hours": 0.0,
    }
    canon = RECEIPTS / "A2L_L0_PRE_SCORE_FREEZE_RECEIPT.json"
    if canon.exists():
        raise FileExistsError("Canonical freeze path unexpectedly exists")
    canon.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
    log = common.write_versioned_log(LOGS, "a2l_freeze_amendment_v3_formal_run", json.dumps({
        "status": public["status"],
        "frozen_contract_sha256": contract_sha,
        "superseded_v2_freeze_public_sha256": v2_pub_sha,
        "failed_parent_v1_log_sha256": failed_log_sha,
        "freeze_v3_public_sha256": common.sha256_file(canon),
        "private_results_sha256": public["private_results_sha256"],
    }, indent=2))
    print(json.dumps({
        "status": public["status"],
        "frozen_contract_sha256": contract_sha,
        "superseded_v2_freeze_public_sha256": v2_pub_sha,
        "failed_parent_v1_log_sha256": failed_log_sha,
        "freeze_v3_public_sha256": common.sha256_file(canon),
        "private_results_sha256": public["private_results_sha256"],
        "changed_code_files": list(changed),
        "log": str(log),
    }, indent=2))


if __name__ == "__main__":
    main()
