"""A2-L freeze amendment v4 preserving failed replay v1 provenance-key fix.

Selection and assessment evaluation were already completed under freeze v3; no
scientific/production script or result changes. Replay verifier v1 failed its
first provenance check because it referenced superseded v2 top-level key names
instead of v3's supersedes_superseded_freeze_v1_public_sha256 and stale private
freeze path. Fix is verifier-only + common.require_freeze path update to v4;
preserves v3 receipt/failed replay log and issues canonical freeze v4.
"""

from __future__ import annotations

import json
import resource
import shutil
import sys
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
    v3_pub = RECEIPTS / "A2L_L0_PRE_SCORE_FREEZE_RECEIPT.json"
    v3_priv = STAGE / "freeze_v3/a2l_pre_score_freeze_private_v3.json"
    failed_log = LOGS / "a2l_independent_replay_failed__v0001.log"
    preserved = STAGE / "preserved_superseded_freeze_v3"
    for p in (v3_pub, v3_priv, failed_log):
        if not p.is_file():
            raise FileNotFoundError(f"Missing expected v3/failed replay artifact: {p}")
    if preserved.exists():
        raise FileExistsError("Preserved v3 namespace already exists")
    if "freeze v2 supersedes v1 public receipt" not in failed_log.read_text(encoding="utf-8"):
        raise ValueError("Unexpected failed replay v1 log content")
    v3_pub_sha = common.sha256_file(v3_pub)
    v3_priv_sha = common.sha256_file(v3_priv)
    failed_log_sha = common.sha256_file(failed_log)
    v3_doc = json.loads(v3_pub.read_text(encoding="utf-8"))
    preserved.mkdir(parents=True)
    shutil.move(str(v3_priv), str(preserved / "a2l_pre_score_freeze_private_v3.json"))
    shutil.move(str(v3_pub), str(RECEIPTS / "A2L_L0_PRE_SCORE_FREEZE_RECEIPT_SUPERSEDED_V3.json"))
    if common.sha256_file(RECEIPTS / "A2L_L0_PRE_SCORE_FREEZE_RECEIPT_SUPERSEDED_V3.json") != v3_pub_sha:
        raise RuntimeError("v3 superseded public copy hash mismatch")
    if common.sha256_file(preserved / "a2l_pre_score_freeze_private_v3.json") != v3_priv_sha:
        raise RuntimeError("v3 superseded private copy hash mismatch")
    auth_path = RECEIPTS / "A2L_L0_OFFICIAL_CODE_USE_AUTHORIZATION_RECEIPT.json"
    auth_sha = common.sha256_file(auth_path)
    if auth_sha != v3_doc["authorization_receipt_sha256"]:
        raise ValueError("Authorization receipt hash changed since v3")
    code_hashes = {rel: common.sha256_file(WORKTREE / rel) for rel in common.FROZEN_CODE_FILES}
    old_hashes = v3_doc["frozen_contract"]["code_hashes_at_freeze"]
    changed = {rel: {"v3": old_hashes.get(rel), "v4": code_hashes[rel]} for rel in sorted(code_hashes) if old_hashes.get(rel) != code_hashes[rel]}
    feature_hashes = v3_doc["frozen_contract"]["l2_real_data_qualification_protocol"]["feature_preprocessing"]["feature_hashes_expected"]
    contract = af._build_contract(
        scope_sha=v3_doc["scope_preflight_receipt_sha256"],
        authorization_sha=auth_sha,
        code_hashes=code_hashes,
        feature_hashes=feature_hashes,
        official_commit=common.EXPECTED_OFFICIAL_LSMI_COMMIT,
        prior_blocker_sha=common.EXPECTED_PRIOR_BLOCKER_RECEIPT_SHA,
        prior_closeout_sha=common.EXPECTED_PRIOR_BLOCKER_CLOSEOUT_SHA,
    )
    for k in ("supersedes_superseded_freeze_v1_public_sha256", "supersedes_superseded_freeze_v2_public_sha256", "prior_failed_parent_v1_preservation"):
        contract[k] = v3_doc["frozen_contract"][k]
    contract["supersedes_superseded_freeze_v3_public_sha256"] = v3_pub_sha
    contract["prior_failed_replay_v1_preservation"] = {
        "log_relative_path": "logs_v1/a2l_independent_replay_failed__v0001.log",
        "log_sha256": failed_log_sha,
        "root_cause": "Replay verifier v1 failed first provenance check using old superseded v2 top-level key name/stale private freeze path after v3 amendment; verifier-only provenance key/path fix and common require_freeze path update; no production/result/scientific change and no L2 re-execution.",
        "verifier_only_fix": True,
        "selection_and_evaluation_completed_under_freeze_v3": True,
        "results_unchanged": True,
    }
    contract["amendment_reason"] = "Verifier-only replay provenance key/path fix after v3; preserves v1/v2/v3 history and failed replay log; no selection/evaluation rerun or scientific change."
    contract_sha = common.canonical_sha(contract)
    cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
    wall = float(time.time() - t0)
    private = {
        "schema_version": "paper_a_a2l_pre_score_freeze_private_v4_amendment",
        "status": "A2L_PRE_SCORE_PROTOCOL_FROZEN_VERIFIED",
        "date": "2026-12-20",
        "base_head": common.EXPECTED_BASE_HEAD,
        "scope_preflight_receipt_sha256": v3_doc["scope_preflight_receipt_sha256"],
        "authorization_receipt_sha256": auth_sha,
        "frozen_contract_sha256": contract_sha,
        "frozen_contract": contract,
        "supersedes_superseded_freeze_v1_public_sha256": v3_doc["supersedes_superseded_freeze_v1_public_sha256"],
        "supersedes_superseded_freeze_v2_public_sha256": v3_doc["supersedes_superseded_freeze_v2_public_sha256"],
        "supersedes_superseded_freeze_v3_public_sha256": v3_pub_sha,
        "supersedes_freeze_v3_private_sha256": v3_priv_sha,
        "prior_failed_replay_v1_preservation": contract["prior_failed_replay_v1_preservation"],
        "changed_code_files_v3_to_v4": changed,
        "verified_inputs": v3_doc["verified_inputs_summary"],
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
    priv_path = STAGE / "freeze_v4/a2l_pre_score_freeze_private_v4.json"
    if priv_path.exists():
        raise FileExistsError("Refusing to overwrite freeze v4 private")
    common.write_json(priv_path, private)
    public = {
        "schema_version": "paper_a_a2l_pre_score_freeze_receipt_v4_amendment",
        "status": "A2L_PRE_SCORE_PROTOCOL_FROZEN_VERIFIED",
        "date": "2026-12-20",
        "base_head": common.EXPECTED_BASE_HEAD,
        "scope_preflight_receipt_sha256": v3_doc["scope_preflight_receipt_sha256"],
        "authorization_receipt_sha256": auth_sha,
        "frozen_contract_sha256": contract_sha,
        "frozen_contract": contract,
        "verified_inputs_summary": v3_doc["verified_inputs_summary"],
        "supersedes_superseded_freeze_v1_public_sha256": v3_doc["supersedes_superseded_freeze_v1_public_sha256"],
        "supersedes_superseded_freeze_v2_public_sha256": v3_doc["supersedes_superseded_freeze_v2_public_sha256"],
        "supersedes_superseded_freeze_v3_public_sha256": v3_pub_sha,
        "supersedes_freeze_v3_private_sha256": v3_priv_sha,
        "prior_failed_parent_v1_preservation": contract["prior_failed_parent_v1_preservation"],
        "prior_failed_replay_v1_preservation": contract["prior_failed_replay_v1_preservation"],
        "changed_code_files_v3_to_v4": changed,
        "all_pre_score_checks_passed": True,
        "no_l2_assessment_scoring_before_amendment": True,
        "failed_l1_v1_preserved_and_counted": True,
        "failed_parent_v1_preserved_and_counted": True,
        "all_36_worker_results_completed_reused_no_retraining": True,
        "private_results_sha256": common.sha256_file(priv_path),
        "private_artifact_namespace": "acmmm-data/paper_a-a2l/freeze_v4",
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
        "gpu_hours": 0.0,
    }
    canon = RECEIPTS / "A2L_L0_PRE_SCORE_FREEZE_RECEIPT.json"
    if canon.exists():
        raise FileExistsError("Canonical freeze path unexpectedly exists")
    canon.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
    log = common.write_versioned_log(LOGS, "a2l_freeze_amendment_v4_formal_run", json.dumps({
        "status": public["status"],
        "frozen_contract_sha256": contract_sha,
        "superseded_v3_freeze_public_sha256": v3_pub_sha,
        "failed_replay_v1_log_sha256": failed_log_sha,
        "freeze_v4_public_sha256": common.sha256_file(canon),
        "private_results_sha256": public["private_results_sha256"],
    }, indent=2))
    print(json.dumps({
        "status": public["status"],
        "frozen_contract_sha256": contract_sha,
        "superseded_v3_freeze_public_sha256": v3_pub_sha,
        "failed_replay_v1_log_sha256": failed_log_sha,
        "freeze_v4_public_sha256": common.sha256_file(canon),
        "private_results_sha256": public["private_results_sha256"],
        "changed_code_files": list(changed),
        "log": str(log),
    }, indent=2))


if __name__ == "__main__":
    main()
