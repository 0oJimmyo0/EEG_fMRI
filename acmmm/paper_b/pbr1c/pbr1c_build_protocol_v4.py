#!/usr/bin/env python3
"""Generate PB-R1C protocol v4 after preserved worker attempt1 failure.

v1/v2/v3 protocols preserved byte-identical. v3 teacher audit ran successfully
but its outputs are superseded and rerun under v4 because v4 pins the corrected
worker. Change before any student scoring: worker_v3 repairs the v3 worker bug
that hashed only the current rotation's 5 manifests against the 85-manifest master
hash. No scientific/objective/grid/tolerance change.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbr1c_common_v2 as B  # noqa: E402

V3_PATH = os.path.join(B.STAGE_PUBLIC, "CMJ_PBR1C_PROTOCOL_V3_PRESERVED.json")
V3_SHA = "87b3758e843a6059ba1aec9ca5e89c3ddb94bec670b317e35c525ba1319309e8"
V3_COMMIT = "ef6146a6f6e8cbdc3e30b7e33d5c1e80d31af277"


def main():
    if B.sha256_file(V3_PATH) != V3_SHA:
        raise RuntimeError("PB-R1C protocol v3 preserved hash mismatch")
    proto3 = B.load_json(V3_PATH)
    if os.path.exists(B.TEACHER_AUDIT_PATH) or glob.glob(os.path.join(B.TEACHERS_DIR, "rot*.*")):
        raise RuntimeError("PB-R1C current teacher outputs exist before v4 freeze")
    for sub in ("rotations", "predictions", "models"):
        if glob.glob(os.path.join(B.PRIVATE_ROOT, sub, "*")):
            raise RuntimeError(f"PB-R1C {sub} outputs exist before v4 freeze")
    for rel in ("PB_R1C_RESULTS.json", "CMJ_PBR1C_COMPARISON_TABLE.csv", "PB_R1C_REPORT.md"):
        if os.path.exists(os.path.join(B.PUBLIC_ROOT, rel)):
            raise RuntimeError(f"PB-R1C public output exists before v4 freeze: {rel}")
    code_files = [
        "acmmm/paper_b/pbr1c/pbr1c_common_v2.py",
        "acmmm/paper_b/pbr1c/pbr1c_teacher_audit_v3.py",
        "acmmm/paper_b/pbr1c/pbr1c_worker_v3.py",
        "acmmm/paper_b/pbr1c/pbr1c_aggregate_v2.py",
    ]
    reused_files = [
        "acmmm/paper_b/pbr1a/pbr1a_common.py",
        "acmmm/paper_b/pbr1a/pbr1a_preprocess.py",
        "acmmm/paper_b/pbr1a/pbr1a_core.py",
        "acmmm/paper_b/pbr1br/pbr1br_common_v2.py",
        "acmmm/paper_b/pbr1br/pbr1br_solver_v2.py",
    ]
    code_hashes = {rel: B.sha256_file(os.path.join(B.REPO_ROOT, rel)) for rel in code_files}
    reused_hashes = {rel: B.sha256_file(os.path.join(B.REPO_ROOT, rel)) for rel in reused_files}
    head = os.popen(f"git -C {B.REPO_ROOT} rev-parse HEAD").read().strip()
    proto = json.loads(json.dumps(proto3))
    proto["schema"] = "cmj-pbr1c-protocol-v4"
    proto["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    proto["freeze_head_before_v4_commit"] = head
    proto["status"] = "FROZEN_BEFORE_SCORING"
    proto["pinned_code_sha256"] = {**code_hashes, **reused_hashes}
    old_hist = proto3.get("protocol_history", {})
    proto["protocol_history"] = {
        **old_hist,
        "v3_preserved_path": "acmmm/paper_b/pbr1c/CMJ_PBR1C_PROTOCOL_V3_PRESERVED.json",
        "v3_sha256": V3_SHA,
        "v3_freeze_commit": V3_COMMIT,
        "v3_code_sha256": proto3.get("pinned_code_sha256", {}),
        "v3_teacher_outputs_superseded_before_student_scoring": True,
        "v3_worker_attempt1_failure_preserved": True,
        "v4_reason": (
            "worker attempt1 job 15551142 rotation0 failed before outputs on 85-manifest "
            "master hash precheck bug (only current rotation 5 manifests hashed); worker_v3 "
            "repairs precheck; teacher audit outputs rerun under v4 before any student scoring; "
            "no objective/grid/tolerance/representation change"
        ),
    }
    proto["prerequisites"]["pbr1c_v3_protocol_sha256"] = V3_SHA
    proto["worker_attempt1_failure"] = {
        "job_id": "15551142",
        "rotation": 0,
        "state": "FAILED_BEFORE_OUTPUTS",
        "failure": (
            "manifest master hash mismatch: worker_v2 hashed only the current rotation's "
            "5 manifests and compared against the 85-manifest PB-R1A protocol master hash; "
            "no rotation JSON/predictions/models written; fixed in worker_v3 by hashing "
            "all 17 rotations x5 manifests after manifest validation"
        ),
        "preserved_private_path": "pbr1c/attempts/worker_attempt1_failed/",
        "no_outputs_written": True,
        "failure_counted_in_resources": True,
    }
    proto["v3_superseded_outputs"] = {
        "teacher_audit_job_id": "15550964",
        "teacher_audit_aggregate_job_id": "15551003",
        "teacher_audit_status_under_v3": "PASSED",
        "verify1_job_id": "15551004",
        "verify1_status": "CANCELLED_BEFORE_RECEIPT_AND_RERUN_UNDER_V4",
        "reason": "protocol v4 pinned corrected worker_v3 and clean protocol SHA binding; teacher audit rerun under v4 before any student scoring",
        "public_teacher_audit_removed": True,
        "preserved_private_path": "pbr1c/attempts/protocol_v3_teacher_outputs_superseded/",
        "preserved_verify1_partial_path": "pbr1c/attempts/verify1_protocol_v3_superseded/",
        "no_student_scoring_outputs_under_v3": True,
        "compute_counted_in_resources": True,
    }
    proto["protocol_v4_changes"] = [
        "worker_v3 fixes manifest master precheck to validate all 17x5 manifests before scoring",
        "no change to teacher audit, teacher config, representations, student solver, variants, grid, metrics, bootstrap, tolerances, or resource caps",
    ]
    proto["independent_verification"]["stages"]["task2"] = (
        "frozen-before-scoring protocol v4; solver self-check/objective-gradient finite differences; "
        "worker v3 85-manifest master precheck; new teacher fit metadata/weights/scaling/probabilities; "
        "strict grad_inf<=1e-8 metadata check"
    )
    proto["protocol_generation_note"] = (
        "v4 PB-R1C protocol frozen after preserving v1-v3 protocols, teacher attempts1-2, "
        "worker attempt1 failure and v3 superseded teacher outputs, before any PB-R1C teacher "
        "audit aggregate or student scoring output used by v4; historical PB-R1B-R outputs hashed"
    )
    B.save_json_atomic(B.PROTOCOL_PATH, proto)
    print(json.dumps({
        "protocol_v4_path": B.PROTOCOL_PATH,
        "protocol_v4_sha256": B.sha256_file(B.PROTOCOL_PATH),
        "protocol_v3_preserved_sha256": V3_SHA,
        "freeze_head_before_v4_commit": head,
        "pinned_code": code_hashes,
        "reused_code": reused_hashes,
    }, indent=2))


if __name__ == "__main__":
    main()
