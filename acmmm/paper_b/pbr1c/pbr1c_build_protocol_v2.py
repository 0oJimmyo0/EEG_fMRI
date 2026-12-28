#!/usr/bin/env python3
"""Generate PB-R1C protocol v2 after preserved teacher-audit attempt1 failure.

v1 protocol (6a9c62b0...) is preserved byte-identical. v1 scoring was never started.
Changes before any scoring: (1) inherited native/PCA16-standardized teacher
official maps are reused from verified PB-R1A maps, with loose-tolerance sklearn
refit comparison recorded as diagnostic; new pca16_unscaled/pca32_standardized
maps remain fitted and verified strictly; (2) diagnostic metric field naming
fixed (`mean_max_prob`, added predicted_background_fraction/true_background_fraction).
No objective, grid, teacher config, transformations, metrics definitions,
statistics, tolerances or resource caps changed.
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

V1_PATH = os.path.join(B.STAGE_PUBLIC, "CMJ_PBR1C_PROTOCOL_V1_PRESERVED.json")
V1_SHA = "6a9c62b019de0917b11af12c61d0e4c398ad70c83f4c867fb635f3aedf0783a6"


def main():
    if B.sha256_file(V1_PATH) != V1_SHA:
        raise RuntimeError("PB-R1C protocol v1 preserved hash mismatch")
    proto1 = B.load_json(V1_PATH)
    if os.path.exists(B.TEACHER_AUDIT_PATH) or glob.glob(os.path.join(B.TEACHERS_DIR, "rot*.*")):
        raise RuntimeError("PB-R1C teacher outputs already exist before v2 freeze")
    for sub in ("rotations", "predictions", "models"):
        if glob.glob(os.path.join(B.PRIVATE_ROOT, sub, "*")):
            raise RuntimeError(f"PB-R1C {sub} outputs already exist before v2 freeze")
    for rel in ("PB_R1C_RESULTS.json", "CMJ_PBR1C_COMPARISON_TABLE.csv", "PB_R1C_REPORT.md"):
        if os.path.exists(os.path.join(B.PUBLIC_ROOT, rel)):
            raise RuntimeError(f"PB-R1C public output already exists before v2 freeze: {rel}")
    code_files = [
        "acmmm/paper_b/pbr1c/pbr1c_common_v2.py",
        "acmmm/paper_b/pbr1c/pbr1c_teacher_audit_v2.py",
        "acmmm/paper_b/pbr1c/pbr1c_worker_v2.py",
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
    v1_commit = os.popen(f"git -C {B.REPO_ROOT} rev-parse 543f52a").read().strip()
    proto = json.loads(json.dumps(proto1))
    proto["schema"] = "cmj-pbr1c-protocol-v2"
    proto["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    proto["base_head"] = proto1["base_head"]
    proto["freeze_head_before_v2_commit"] = head
    proto["status"] = "FROZEN_BEFORE_SCORING"
    proto["pinned_code_sha256"] = {**code_hashes, **reused_hashes}
    proto["protocol_history"] = {
        "v1_preserved_path": "acmmm/paper_b/pbr1c/CMJ_PBR1C_PROTOCOL_V1_PRESERVED.json",
        "v1_sha256": V1_SHA,
        "v1_freeze_commit": v1_commit,
        "v1_code_sha256": proto1.get("pinned_code_sha256", {}),
        "v1_teacher_attempt1_failure_preserved": True,
        "v2_reason": (
            "teacher-audit attempt1 failed on strict inherited-map sklearn refit parity; "
            "v2 reuses verified PB-R1A native/PCA16-standardized official maps with refit "
            "recorded as diagnostic, keeps new teacher maps fitted/verified strictly, and "
            "fixes diagnostic probability metric field names before any PB-R1C scoring"
        ),
    }
    proto["prerequisites"]["pbr1c_v1_protocol_sha256"] = V1_SHA
    proto["teacher_representations"]["reused_maps"] = (
        "native and pca16_standardized official teacher maps = verified PB-R1A maps copied "
        "exactly; independent refit under inherited sklearn config tol=1e-4 is recorded as "
        "a diagnostic because re-run stopping variation can exceed strict map tolerance"
    )
    proto["teacher_representations"]["new_maps"] = (
        "pca16_unscaled and pca32_standardized fit with inherited sklearn LogisticRegression "
        "C=1 tol=1e-4 class_weight=balanced config in Task1, saved, and independently refit-verified"
    )
    proto["teacher_audit"]["training"] = (
        "record n_iter, convergence flag, classes, coefficient norm/max, raw balanced-weighted "
        "L2-loss objective and raw gradient inf/L2 norm, sklearn-scaled objective/gradient; "
        "inherited native/PCA16-standardized official maps are PB-R1A maps with strict PB-R1A "
        "map/prediction parity and diagnostic refit differences explicitly recorded; new "
        "pca16_unscaled/pca32_standardized maps are fitted under inherited sklearn config; "
        "audit explicitly reports inherited sklearn tol=1e-4 stopping behavior; strict 1e-8 "
        "applies to new soft-distillation student solver fits"
    )
    proto["independent_verification"]["stages"]["task1"] = (
        "teacher audit: protocol pins/history; independent preprocessing/scaling parity; "
        "class-weight audit; inherited native/PCA16-standardized official map/prediction/hash "
        "parity against PB-R1A; strict independent refit parity for new pca16_unscaled and "
        "pca32_standardized maps; inherited-map refit diagnostic recorded; independent "
        "objective/gradient/probability metrics, source-crossfit temperature folds, selected-anchor "
        "background-logit means/shifts and public teacher audit aggregate"
    )
    proto["teacher_attempt1_failure"] = {
        "job_id": "15550865",
        "array": "0-16",
        "state": "PARTIAL_THEN_DELETED_NO_SCORING",
        "failed_rotations": [2, 4, 5, 10, 11, 12, 13],
        "completed_rotations_discarded": [0, 1, 3, 6, 7, 8, 9, 14, 15, 16],
        "failure": (
            "strict refit parity check for inherited native/PCA16-standardized teacher maps "
            "failed (native refit max diff examples W=1.85e-8..2.43e-6, b=5.34e-8..1.24e-5) "
            "because inherited sklearn lbfgs tol=1e-4 does not reproduce legacy maps to "
            "atol=1e-8/rtol=1e-6 on re-run; preprocessing prefix parity passed"
        ),
        "preserved_private_path": "pbr1c/attempts/teacher_attempt1_failed/",
        "preserved_logs_count": 17,
        "partial_teacher_outputs_discarded_before_v2": True,
        "no_teacher_audit_aggregate_or_student_scoring_written": True,
        "no_tolerance_relaxation_for_student_solver": True,
        "failure_counted_in_resources": True,
    }
    proto["protocol_v2_changes"] = [
        "inherited native/PCA16-standardized teacher official maps reused from PB-R1A after exact PB-R1A map/prediction parity; refit difference recorded as diagnostic, not a gate",
        "new teacher representations pca16_unscaled and pca32_standardized still fit in Task1 and verified by strict independent refit parity",
        "corrected diagnostic metric field names: mean_max_prob, add predicted_background_fraction and true_background_fraction to probability metrics",
        "no changes to teacher sklearn config, objective, grid, transformations, splits, seeds, solver, metrics definitions, bootstrap, tolerances, or resource caps",
    ]
    proto["protocol_generation_note"] = (
        "v2 additive PB-R1C protocol frozen after preserved teacher-attempt1 failure and "
        "partial-output cleanup, before any teacher audit aggregate or student scoring output; "
        "v1 protocol and failure logs preserved; historical PB-R1B-R outputs hashed"
    )
    B.save_json_atomic(B.PROTOCOL_PATH, proto)
    print(json.dumps({
        "protocol_v2_path": B.PROTOCOL_PATH,
        "protocol_v2_sha256": B.sha256_file(B.PROTOCOL_PATH),
        "protocol_v1_preserved_sha256": V1_SHA,
        "freeze_head_before_v2_commit": head,
        "v1_commit": v1_commit,
        "pinned_code": code_hashes,
        "reused_code": reused_hashes,
    }, indent=2))


if __name__ == "__main__":
    main()
