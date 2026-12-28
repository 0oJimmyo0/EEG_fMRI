#!/usr/bin/env python3
"""Generate PB-R1C protocol v3 after preserved teacher-audit attempt2 failure.

v1 and v2 protocols are preserved byte-identical. No student scoring or teacher
audit aggregate was produced under v1/v2. Change before scoring: teacher logistic
training uses sklearn lbfgs max_iter=3000 (same C=1, tol=1e-4, class_weight=balanced,
fit_intercept=True, objective, features, splits, seeds, gridthresholds). Attempt2
showed pca16_unscaled rotations 4/5 hit max_iter=1000 before sklearn tol=1e-4
(converged at 1126/1231 with max_iter=3000). No tolerance relaxation.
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

V2_PATH = os.path.join(B.STAGE_PUBLIC, "CMJ_PBR1C_PROTOCOL_V2_PRESERVED.json")
V2_SHA = "2a769b14ef97a1297c4f85f5d45425bc3f2759acdc98c4c113bb6f3a59494a06"
V2_COMMIT = "a68aea93494aebe3447770b3875ad9a24c581ac3"


def main():
    if B.sha256_file(V2_PATH) != V2_SHA:
        raise RuntimeError("PB-R1C protocol v2 preserved hash mismatch")
    proto2 = B.load_json(V2_PATH)
    if os.path.exists(B.TEACHER_AUDIT_PATH) or glob.glob(os.path.join(B.TEACHERS_DIR, "rot*.*")):
        raise RuntimeError("PB-R1C teacher outputs already exist before v3 freeze")
    for sub in ("rotations", "predictions", "models"):
        if glob.glob(os.path.join(B.PRIVATE_ROOT, sub, "*")):
            raise RuntimeError(f"PB-R1C {sub} outputs already exist before v3 freeze")
    for rel in ("PB_R1C_RESULTS.json", "CMJ_PBR1C_COMPARISON_TABLE.csv", "PB_R1C_REPORT.md"):
        if os.path.exists(os.path.join(B.PUBLIC_ROOT, rel)):
            raise RuntimeError(f"PB-R1C public output already exists before v3 freeze: {rel}")
    code_files = [
        "acmmm/paper_b/pbr1c/pbr1c_common_v2.py",
        "acmmm/paper_b/pbr1c/pbr1c_teacher_audit_v3.py",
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
    proto = json.loads(json.dumps(proto2))
    proto["schema"] = "cmj-pbr1c-protocol-v3"
    proto["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    proto["freeze_head_before_v3_commit"] = head
    proto["status"] = "FROZEN_BEFORE_SCORING"
    proto["pinned_code_sha256"] = {**code_hashes, **reused_hashes}
    old_hist = proto2.get("protocol_history", {})
    proto["protocol_history"] = {
        **old_hist,
        "v2_preserved_path": "acmmm/paper_b/pbr1c/CMJ_PBR1C_PROTOCOL_V2_PRESERVED.json",
        "v2_sha256": V2_SHA,
        "v2_freeze_commit": V2_COMMIT,
        "v2_code_sha256": proto2.get("pinned_code_sha256", {}),
        "v2_teacher_attempt2_failure_preserved": True,
        "v3_reason": (
            "teacher attempt2 pca16_unscaled rotations 4 and 5 did not reach sklearn tol=1e-4 "
            "within inherited max_iter=1000; v3 raises teacher lbfgs max_iter to 3000 with "
            "identical objective/C/tol/weights/features and preserves no tolerance relaxation"
        ),
    }
    proto["prerequisites"]["pbr1c_v2_protocol_sha256"] = V2_SHA
    tr = proto["teacher_representations"]
    tr["teacher_optimizer_iteration_budget"] = (
        "sklearn lbfgs max_iter=3000 in v3 (raised from inherited 1000 after attempt2 "
        "rot4/5 pca16_unscaled reached iteration limit; objective/C/weights/tol unchanged)"
    )
    tr["reused_maps"] = (
        "native and pca16_standardized official teacher maps = verified PB-R1A maps copied "
        "exactly (originally converged under max_iter=1000); independent refit under "
        "max_iter=3000, tol=1e-4 is recorded as diagnostic"
    )
    tr["new_maps"] = (
        "pca16_unscaled and pca32_standardized fit with inherited sklearn LogisticRegression "
        "C=1 tol=1e-4 class_weight=balanced config with max_iter=3000 in Task1, saved, and "
        "independently refit-verified"
    )
    proto["teacher_audit"]["training"] = (
        "record n_iter, convergence flag, classes, coefficient norm/max, raw balanced-weighted "
        "L2-loss objective and raw gradient inf/L2 norm, sklearn-scaled objective/gradient; "
        "all teacher fits use sklearn LogisticRegression C=1 tol=1e-4 class_weight=balanced "
        "fit_intercept=True with max_iter=3000 (v3 convergence budget); inherited "
        "native/PCA16-standardized official maps are PB-R1A maps with strict PB-R1A map/prediction "
        "parity and diagnostic refit differences recorded; new pca16_unscaled/pca32_standardized "
        "maps are fitted and must converge; audit explicitly reports inherited sklearn tol=1e-4 "
        "stopping behavior (raw gradient not forced to 1e-8 for teacher logistic training); "
        "strict 1e-8 applies to new soft-distillation student solver fits"
    )
    proto["independent_verification"]["stages"]["task1"] = (
        "teacher audit: protocol pins/history; independent preprocessing/scaling parity; "
        "class-weight audit; inherited native/PCA16-standardized official map/prediction/hash "
        "parity against PB-R1A; strict independent refit parity (max_iter=3000,tol=1e-4) for "
        "new pca16_unscaled and pca32_standardized maps; inherited-map refit diagnostic "
        "recorded; independent objective/gradient/probability metrics, source-crossfit "
        "temperature folds, selected-anchor background-logit means/shifts and public teacher "
        "audit aggregate"
    )
    proto["teacher_attempt2_failure"] = {
        "job_id": "15550931",
        "array": "0-16",
        "state": "PARTIAL_THEN_DELETED_NO_SCORING",
        "failed_rotations": [4, 5],
        "completed_rotations_discarded": [0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        "failure": (
            "pca16_unscaled teacher sklearn LogisticRegression lbfgs max_iter=1000 reached "
            "iteration limit (n_iter=1000) on rotations 4 and 5 before tol=1e-4; other rotations "
            "completed. Diagnostic refits with max_iter=3000 converged at 1126/1231 iterations "
            "with sklearn-scaled gradients 7.76e-5/9.46e-5 <=1e-4; no tolerance relaxation"
        ),
        "diagnostic_max_iter3000_evidence": {
            "rot4_pca16_unscaled_n_iter": 1126,
            "rot4_scaled_grad_inf": 7.7605e-05,
            "rot5_pca16_unscaled_n_iter": 1231,
            "rot5_scaled_grad_inf": 9.4613e-05,
        },
        "preserved_private_path": "pbr1c/attempts/teacher_attempt2_failed/",
        "preserved_logs_count": 17,
        "partial_teacher_outputs_discarded_before_v3": True,
        "no_teacher_audit_aggregate_or_student_scoring_written": True,
        "failure_counted_in_resources": True,
    }
    proto["protocol_v3_changes"] = [
        "teacher logistic regression lbfgs max_iter raised 1000 -> 3000 for convergence to inherited tol=1e-4; C=1, solver=lbfgs, tol=1e-4, class_weight=balanced, fit_intercept=True unchanged",
        "native/PCA16-standardized official maps still reused from PB-R1A; refit diagnostic uses max_iter=3000",
        "no changes to teacher representations, objective, features, splits, seeds, student solver, probability variants, metrics definitions, bootstrap, grid, tolerances, or resource caps",
    ]
    proto["protocol_generation_note"] = (
        "v3 additive PB-R1C protocol frozen after preserving teacher-attempt1 and attempt2 "
        "failures and partial outputs, before any teacher audit aggregate or student scoring; "
        "v1/v2 protocols preserved; historical PB-R1B-R outputs hashed"
    )
    B.save_json_atomic(B.PROTOCOL_PATH, proto)
    print(json.dumps({
        "protocol_v3_path": B.PROTOCOL_PATH,
        "protocol_v3_sha256": B.sha256_file(B.PROTOCOL_PATH),
        "protocol_v2_preserved_sha256": V2_SHA,
        "freeze_head_before_v3_commit": head,
        "pinned_code": code_hashes,
        "reused_code": reused_hashes,
    }, indent=2))


if __name__ == "__main__":
    main()
