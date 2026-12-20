"""A2-L pre-L2 freeze amendment v2 after preserved L1 v1 adapter-parity failure.

Preserves v1 freeze receipt and failed L1 v1 artifacts, verifies root-cause
evidence, updates adapted pre-entropy call-order/source-isolation and E1C
descriptor comparator contract clarifications, and issues canonical freeze v2
bound to current code hashes. No scientific grid/threshold/selection change.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any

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
    v1_freeze_pub = RECEIPTS / "A2L_L0_PRE_SCORE_FREEZE_RECEIPT.json"
    v1_freeze_priv = STAGE / "freeze_v1/a2l_pre_score_freeze_private_v1.json"
    l1_pub = RECEIPTS / "A2L_L1_SYNTHETIC_QUALIFICATION_RECEIPT.json"
    l1_priv_dir = STAGE / "synthetic_v1"
    preserved = STAGE / "preserved_superseded_freeze_v1"
    preserved_l1 = STAGE / "preserved_failed_l1_v1_synthetic"
    if preserved.exists() or preserved_l1.exists():
        raise FileExistsError("Preserved v1 freeze or failed L1 namespace already exists")
    if not (v1_freeze_pub.is_file() and v1_freeze_priv.is_file() and l1_pub.is_file() and l1_priv_dir.is_dir()):
        raise FileNotFoundError("Expected v1 freeze/L1 failure artifacts missing")
    v1_pub_sha = common.sha256_file(v1_freeze_pub)
    v1_priv_sha = common.sha256_file(v1_freeze_priv)
    failed_l1_sha = common.sha256_file(l1_pub)
    failed_l1 = json.loads(l1_pub.read_text(encoding="utf-8"))
    if failed_l1.get("status") != "A2L_L1_SYNTHETIC_QUALIFICATION_FAILED_STOP" or failed_l1.get("all_gates_passed") is not False:
        raise ValueError("L1 v1 failed receipt status unexpected")
    if failed_l1.get("gates", {}).get("controls_e0_epoch30_max_diff_within_tol") is not False:
        raise ValueError("Expected L1 v1 E0 parity gate failure")
    failed_log = LOGS / "a2l_synthetic_qualification_formal_run__v0001.log"
    if not failed_log.is_file():
        raise FileNotFoundError("Failed L1 v1 formal log missing")
    failed_log_sha = common.sha256_file(failed_log)
    failed_l1_priv_file = l1_priv_dir / "synthetic_qualification_private_v1.json"
    if common.sha256_file(failed_l1_priv_file) != failed_l1["private_results_sha256"]:
        raise ValueError("Failed L1 private result hash mismatch")

    # Preserve v1 freeze + failed L1 artifacts; move canonical paths for v2/new pass.
    preserved.mkdir(parents=True)
    shutil.move(str(v1_freeze_priv), str(preserved / "a2l_pre_score_freeze_private_v1.json"))
    shutil.move(str(v1_freeze_pub), str(RECEIPTS / "A2L_L0_PRE_SCORE_FREEZE_RECEIPT_SUPERSEDED_V1.json"))
    shutil.move(str(l1_pub), str(RECEIPTS / "A2L_L1_SYNTHETIC_QUALIFICATION_RECEIPT_FAILED_V1.json"))
    shutil.move(str(l1_priv_dir), str(preserved_l1))
    if common.sha256_file(RECEIPTS / "A2L_L0_PRE_SCORE_FREEZE_RECEIPT_SUPERSEDED_V1.json") != v1_pub_sha:
        raise RuntimeError("Superseded v1 freeze copy hash mismatch")
    if common.sha256_file(preserved / "a2l_pre_score_freeze_private_v1.json") != v1_priv_sha:
        raise RuntimeError("Superseded v1 private freeze copy hash mismatch")
    if common.sha256_file(RECEIPTS / "A2L_L1_SYNTHETIC_QUALIFICATION_RECEIPT_FAILED_V1.json") != failed_l1_sha:
        raise RuntimeError("Failed L1 v1 receipt preservation hash mismatch")

    v1_pub = json.loads((RECEIPTS / "A2L_L0_PRE_SCORE_FREEZE_RECEIPT_SUPERSEDED_V1.json").read_text(encoding="utf-8"))
    auth_path = RECEIPTS / "A2L_L0_OFFICIAL_CODE_USE_AUTHORIZATION_RECEIPT.json"
    auth_sha = common.sha256_file(auth_path)
    if auth_sha != v1_pub["authorization_receipt_sha256"]:
        raise ValueError("Authorization receipt hash changed since v1 freeze")
    scope_sha = v1_pub["scope_preflight_receipt_sha256"]
    code_hashes = {}
    for rel in common.FROZEN_CODE_FILES:
        p = WORKTREE / rel
        if not p.is_file():
            raise FileNotFoundError(f"Frozen code file missing: {rel}")
        code_hashes[rel] = common.sha256_file(p)
    old_hashes = v1_pub["frozen_contract"]["code_hashes_at_freeze"]
    changed = {
        rel: {"v1": old_hashes.get(rel), "v2": code_hashes[rel]}
        for rel in sorted(code_hashes)
        if old_hashes.get(rel) != code_hashes[rel]
    }
    feature_hashes = v1_pub["frozen_contract"]["l2_real_data_qualification_protocol"]["feature_preprocessing"]["feature_hashes_expected"]
    contract = af._build_contract(
        scope_sha=scope_sha,
        authorization_sha=auth_sha,
        code_hashes=code_hashes,
        feature_hashes=feature_hashes,
        official_commit=common.EXPECTED_OFFICIAL_LSMI_COMMIT,
        prior_blocker_sha=common.EXPECTED_PRIOR_BLOCKER_RECEIPT_SHA,
        prior_closeout_sha=common.EXPECTED_PRIOR_BLOCKER_CLOSEOUT_SHA,
    )
    contract["supersedes_superseded_freeze_v1_public_sha256"] = v1_pub_sha
    contract["prior_failed_l1_v1_preservation"] = {
        "failed_l1_receipt_sha256": failed_l1_sha,
        "failed_l1_private_results_sha256": failed_l1["private_results_sha256"],
        "failed_l1_formal_log_sha256": failed_log_sha,
        "failed_l1_controls_max_abs_diff_vs_e0_epoch30_nats": failed_l1["controls_max_abs_diff_vs_e0_epoch30_nats"],
        "failed_l1_gate": "controls_e0_epoch30_max_diff_within_tol=false",
        "root_cause": "Adapted trajectory runner omitted the qualified E0/E1C pre-entropy discriminator CE evaluation DataLoader iterations before entropy estimator creation; DataLoader iterator creation consumes deterministic torch RNG, shifting MargKernel initialization vs E0/E1C controls. Reproduced exact mismatch (e.g. OR n64 s0 train R 0.22902669478207827 vs E0 0.2273665862157941). Fix: train_adapted_with_pre_entropy_eval evaluates discriminator CE on train then val loaders for L1 synthetic controls/adapted/compression and on source_train then source_select loaders only for L2 (no assessment access), preserving qualified adapter call order with available roles.",
        "protocol_change_scope": "Implementation call-order fidelity fix + E1C comparator LSMI-estimate equality relaxed to descriptive comparison because L2 deliberately omits assessment-role pre-entropy diagnostics to enforce source_select isolation; discriminator CE parity with E1C remains enforced <=1e-4. Scientific grid, dimensions, seeds, epochs, weight decay, thresholds, identities, validity criteria, classification, and resource caps unchanged.",
        "l2_training_or_assessment_scoring_before_amendment": False,
    }
    contract["amendment_reason"] = "Preserved L1 v1 material E0-parity failure due adapted pre-entropy CE-evaluation call-order RNG mismatch; fixed with exact qualified E0/E1C adapter call order for available roles; no L2 execution/assessment scoring occurred before amendment; no scientific settings/thresholds weakened."
    contract_sha = common.canonical_sha(contract)
    cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
    wall = float(time.time() - t0)
    private = {
        "schema_version": "paper_a_a2l_pre_score_freeze_private_v2_amendment",
        "status": "A2L_PRE_SCORE_PROTOCOL_FROZEN_VERIFIED",
        "date": "2026-12-20",
        "base_head": common.EXPECTED_BASE_HEAD,
        "scope_preflight_receipt_sha256": scope_sha,
        "authorization_receipt_sha256": auth_sha,
        "frozen_contract_sha256": contract_sha,
        "frozen_contract": contract,
        "supersedes_freeze_v1_public_sha256": v1_pub_sha,
        "supersedes_freeze_v1_private_sha256": v1_priv_sha,
        "failed_l1_v1_public_receipt_sha256": failed_l1_sha,
        "failed_l1_v1_private_results_sha256": failed_l1["private_results_sha256"],
        "failed_l1_v1_formal_log_sha256": failed_log_sha,
        "changed_code_files_v1_to_v2": changed,
        "verified_inputs": {
            "official_commit": common.EXPECTED_OFFICIAL_LSMI_COMMIT,
            "official_source_hashes": dict(common.EXPECTED_LSMI_SOURCE_HASHES),
            "feature_hashes": feature_hashes,
            "e1c_standardized_npz_sha256": common.EXPECTED_E1C_STANDARDIZED_NPZ_SHA,
        },
        "all_pre_score_checks_passed": True,
        "no_l2_training_or_assessment_scoring_before_amendment": True,
        "failed_l1_v1_preserved_and_counted": True,
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
        "gpu_hours": 0.0,
    }
    priv_path = STAGE / "freeze_v2/a2l_pre_score_freeze_private_v2.json"
    if priv_path.exists():
        raise FileExistsError("Refusing to overwrite existing freeze v2 private")
    common.write_json(priv_path, private)
    public = {
        "schema_version": "paper_a_a2l_pre_score_freeze_receipt_v2_amendment",
        "status": "A2L_PRE_SCORE_PROTOCOL_FROZEN_VERIFIED",
        "date": "2026-12-20",
        "base_head": common.EXPECTED_BASE_HEAD,
        "scope_preflight_receipt_sha256": scope_sha,
        "authorization_receipt_sha256": auth_sha,
        "frozen_contract_sha256": contract_sha,
        "frozen_contract": contract,
        "verified_inputs_summary": private["verified_inputs"],
        "supersedes_freeze_v1_public_sha256": v1_pub_sha,
        "supersedes_freeze_v1_private_sha256": v1_priv_sha,
        "failed_l1_v1_public_receipt_sha256": failed_l1_sha,
        "failed_l1_v1_formal_log_sha256": failed_log_sha,
        "changed_code_files_v1_to_v2": changed,
        "all_pre_score_checks_passed": True,
        "no_l2_training_or_assessment_scoring_before_amendment": True,
        "failed_l1_v1_preserved_and_counted": True,
        "private_results_sha256": common.sha256_file(priv_path),
        "private_artifact_namespace": "acmmm-data/paper_a-a2l/freeze_v2",
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
        "gpu_hours": 0.0,
    }
    canon = RECEIPTS / "A2L_L0_PRE_SCORE_FREEZE_RECEIPT.json"
    if canon.exists():
        raise FileExistsError("Canonical freeze receipt path unexpectedly exists")
    canon.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
    log = common.write_versioned_log(LOGS, "a2l_freeze_amendment_v2_formal_run", json.dumps({
        "status": public["status"],
        "frozen_contract_sha256": contract_sha,
        "superseded_v1_freeze_public_sha256": v1_pub_sha,
        "failed_l1_v1_receipt_sha256": failed_l1_sha,
        "freeze_v2_public_sha256": common.sha256_file(canon),
        "private_results_sha256": public["private_results_sha256"],
    }, indent=2))
    print(json.dumps({
        "status": public["status"],
        "frozen_contract_sha256": contract_sha,
        "superseded_v1_freeze_public_sha256": v1_pub_sha,
        "failed_l1_v1_receipt_sha256": failed_l1_sha,
        "freeze_v2_public_sha256": common.sha256_file(canon),
        "private_results_sha256": public["private_results_sha256"],
        "changed_code_files": list(changed),
        "log": str(log),
    }, indent=2))


if __name__ == "__main__":
    main()
