#!/usr/bin/env python3
"""Generate PB-R1C protocol v6: pin NumPy X86_V3/AVX2 CPU feature limit too.

Preserves v1-v5 protocols. v5 pinned OpenBLAS Haswell kernels but not NumPy
runtime CPU dispatch; worker attempt1 exposed residual AVX512 vs AVX2
arithmetic inside strict Newton-CG polish. v6 adds NPY_DISABLE_CPU_FEATURES
before NumPy import in all entry points; objective/config/tolerances/grid
unchanged. Freeze before affected rescoring.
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

V5_PATH = os.path.join(B.STAGE_PUBLIC, "CMJ_PBR1C_PROTOCOL_V5_PRESERVED.json")
V5_SHA = "4ad25f11b496fea9f66a5ddcdeac1eb1336a6e7dc1b5b3af5a26824818690c92"
V5_COMMIT = "9cef88712b9cb2195409c927a9b89bb18bb27a2c"


def main():
    if B.sha256_file(V5_PATH) != V5_SHA:
        raise RuntimeError("PB-R1C protocol v5 preserved hash mismatch")
    proto5 = B.load_json(V5_PATH)
    assert proto5.get("schema") == "cmj-pbr1c-protocol-v5"
    if os.path.exists(B.TEACHER_AUDIT_PATH) or glob.glob(os.path.join(B.TEACHERS_DIR, "rot*.*")):
        raise RuntimeError("PB-R1C current teacher outputs exist before v6 freeze")
    for sub in ("rotations", "predictions", "models"):
        if glob.glob(os.path.join(B.PRIVATE_ROOT, sub, "*")):
            raise RuntimeError(f"PB-R1C {sub} outputs exist before v6 freeze")
    for rel in ("PB_R1C_RESULTS.json", "CMJ_PBR1C_COMPARISON_TABLE.csv", "PB_R1C_REPORT.md"):
        if os.path.exists(os.path.join(B.PUBLIC_ROOT, rel)):
            raise RuntimeError(f"PB-R1C public output exists before v6 freeze: {rel}")
    code_files = [
        "acmmm/paper_b/pbr1c/pbr1c_common_v2.py",
        "acmmm/paper_b/pbr1c/pbr1c_teacher_audit_v5.py",
        "acmmm/paper_b/pbr1c/pbr1c_worker_v5.py",
        "acmmm/paper_b/pbr1c/pbr1c_aggregate_v4.py",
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
    proto = json.loads(json.dumps(proto5))
    proto["schema"] = "cmj-pbr1c-protocol-v6"
    proto["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    proto["freeze_head_before_v6_commit"] = head
    proto["status"] = "FROZEN_BEFORE_SCORING"
    proto["pinned_code_sha256"] = {**code_hashes, **reused_hashes}
    old_hist = proto5.get("protocol_history", {})
    proto["protocol_history"] = {
        **old_hist,
        "v5_preserved_path": "acmmm/paper_b/pbr1c/CMJ_PBR1C_PROTOCOL_V5_PRESERVED.json",
        "v5_sha256": V5_SHA,
        "v5_freeze_commit": V5_COMMIT,
        "v5_code_sha256": proto5.get("pinned_code_sha256", {}),
        "v5_teacher_outputs_superseded_before_v6": True,
        "v5_stage1_verification_passed_but_superseded_by_numerical_env_completion": True,
        "v5_worker_attempt1_failure_preserved": True,
        "v6_reason": (
            "v5 pinned OpenBLAS Haswell kernels only; remaining NumPy runtime CPU dispatch "
            "(X86_V4/AVX512 on Skylake/Cascade Lake vs X86_V3/AVX2 on Haswell) changed strict "
            "Newton-CG polish trajectory and caused rotation16 solver convergence failure at "
            "newton_maxiter=20; v6 disables X86_V4/AVX512_ICL/AVX512_SPR before NumPy import "
            "in all teacher/worker/aggregate/verifier entry points; objective/config/tolerances unchanged"
        ),
    }
    proto["prerequisites"]["pbr1c_v5_protocol_sha256"] = V5_SHA
    nec = proto["numerical_environment_correction"]
    nec["required_env_before_numpy_import"]["NPY_DISABLE_CPU_FEATURES"] = "X86_V4,AVX512_ICL,AVX512_SPR"
    nec["root_cause"] += (
        " Follow-up worker attempt under v5 demonstrated NumPy runtime CPU feature dispatch "
        "(AVX512/X86_V4 on newer nodes vs AVX2/X86_V3 on Haswell nodes) also contributes "
        "last-bit arithmetic differences; v6 disables X86_V4, AVX512_ICL and AVX512_SPR so "
        "all nodes run the X86_V3/AVX2 NumPy feature set."
    )
    nec["cross_node_evidence_rot16_solver_fit"] = {
        "fit_id": "sd3_3m_uniform_native_source_crossfit_temperature_t_native_s",
        "probe_job": "15552374",
        "cn1543_cascade_without_NPY_DISABLE": {
            "result": "FAIL at newton_maxiter=20", "grad_inf": 2.467e-08,
        },
        "haswell_AVX2_node_without_NPY_DISABLE": {
            "result": "SUCCESS", "newton_iters": 9, "cg_iters_total": 1080,
            "grad_inf": 3.067454299903206e-10, "objective": 27.006310578217274,
            "W_hash_prefix": "20ed329469f54c6a", "b_hash_prefix": "d5c27404115d5f4e",
        },
        "cn1543_cascade_with_NPY_DISABLE_X86_V4_AVX512": {
            "result": "SUCCESS", "newton_iters": 9, "cg_iters_total": 1080,
            "grad_inf": 3.067454299903206e-10, "objective": 27.006310578217274,
            "W_hash_prefix": "20ed329469f54c6a", "b_hash_prefix": "d5c27404115d5f4e",
        },
        "conclusion": (
            "forcing X86_V3/AVX2 NumPy features makes Cascade Lake bit-identical to Haswell "
            "and restores convergence in 9 Newton iterations without changing solver limits or tolerance"
        ),
    }
    proto["worker_v5_attempt1_failure"] = {
        "job_id": "15552301",
        "array": "1-16",
        "state": "ROT16_FAILED_OTHERS_CANCELED_NO_OUTPUTS",
        "failed_rotation": 16,
        "failed_fit_id": "sd3_3m_uniform_native_source_crossfit_temperature_t_native_s",
        "failure": "worker_v4 under protocol v5 failed on cn1514 with Newton v2 grad_inf=2.467e-08 > 1e-8 at newton_maxiter=20",
        "other_rotations": "1-15 canceled after diagnosis; no rotation JSON/predictions/models written by this attempt",
        "preserved_private_paths": [
            "pbr1c/attempts/worker_v4_attempt1_failed/",
            "pbr1c/attempts/worker_v5_attempt1_superseded/",
        ],
        "failure_counted_in_resources": True,
        "no_tolerance_relaxation": True,
    }
    proto["v5_superseded_outputs"] = {
        "teacher_audit_job_id": "15552104",
        "teacher_audit_aggregate_job_id": "15552128",
        "stage1_verify_job_id": "15552201",
        "stage1_verify_status_under_v5": "VERIFIED 25/25",
        "worker_rot0_reuse_adopted_under_v5": True,
        "preserved_private_paths": [
            "pbr1c/attempts/protocol_v5_teacher_outputs/",
            "pbr1c/attempts/protocol_v5_rot0_outputs/",
        ],
        "reason": "v6 completes deterministic numerical environment by pinning NumPy CPU feature limit; teacher audit rerun/adopted and rotation0 reuse re-audited under v6 before any other rotation output",
        "compute_counted_in_resources": True,
    }
    proto["rotation0_reuse_rule"] = {
        "source_v4_outputs_preserved": "pbr1c/attempts/protocol_v4_rot0_outputs/",
        "source_v5_outputs_preserved": "pbr1c/attempts/protocol_v5_rot0_outputs/",
        "source_v4_v5_teacher_outputs_preserved": [
            "pbr1c/attempts/protocol_v4_teacher_outputs/teachers/",
            "pbr1c/attempts/protocol_v5_teacher_outputs/teachers/",
        ],
        "reason": "rotation0 original teacher/worker jobs ran on Haswell AVX2/OpenBLAS Haswell; v6 deterministic environment should preserve all numerical dependencies",
        "reuse_allowed_only_if": [
            "v6 teacher audit rot0 four teacher map hashes equal v4/v5 rot0 teacher map hashes exactly",
            "v6 teacher audit rot0 protocol-bound source metrics/eval metrics/temperature targets identical within strict tolerances to v4/v5",
            "all 144 v4/v5 rotation0 converged student fits and 96 reused PB-R1BR cells pass independent KKT/prediction/metric/reuse verification under v6",
            "adoption metadata records preserved source hashes and v6 protocol/teacher-audit file hashes; models/predictions arrays remain byte-identical",
        ],
        "otherwise": "preserve old rot0 outputs and recompute rotation0 under v6 deterministic environment",
    }
    proto["teacher_audit"]["training"] = (
        proto5["teacher_audit"]["training"] +
        "; v6 additionally disables NumPy X86_V4/AVX512_ICL/AVX512_SPR runtime features so all nodes use X86_V3/AVX2"
    )
    proto["independent_verification"]["stages"]["task1"] = (
        proto5["independent_verification"]["stages"]["task1"] +
        "; verifier also enforces NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL,AVX512_SPR"
    )
    proto["independent_verification"]["stages"]["task2"] = (
        proto5["independent_verification"]["stages"]["task2"] +
        "; worker rotation metadata must record both OPENBLAS_CORETYPE=Haswell and NPY_DISABLE_CPU_FEATURES"
    )
    proto["protocol_v6_changes"] = [
        "set NPY_DISABLE_CPU_FEATURES='X86_V4,AVX512_ICL,AVX512_SPR' before NumPy import in teacher_audit_v5, worker_v5, aggregate_v4 and standalone verifier",
        "keep forced OPENBLAS_CORETYPE=Haswell and FLEXIBLAS=openblas; record NPY feature limit in numerical_environment metadata and verifier checks",
        "preserve v1-v5 protocols and v5 outputs/failed worker logs; rerun teacher audit under v6 and re-audit rotation0 reuse; no other rotation scored until v6 Task1 verification passes",
        "no change to teacher config/tol/objective, student solver limits/tolerance/objective, variants, grid, statistics or resource caps",
    ]
    proto["protocol_generation_note"] = (
        "v6 PB-R1C protocol frozen after preserving v1-v5 protocols, teacher/worker attempts, "
        "v5 teacher outputs, v5 verified Task1 receipt, failed worker v5 attempt and diagnostic "
        "probe logs, before v6 teacher rescoring or any remaining student rotation scoring; "
        "historical PB-R1B-R outputs hashed"
    )
    B.save_json_atomic(B.PROTOCOL_PATH, proto)
    print(json.dumps({
        "protocol_v6_path": B.PROTOCOL_PATH,
        "protocol_v6_sha256": B.sha256_file(B.PROTOCOL_PATH),
        "protocol_v5_preserved_sha256": V5_SHA,
        "freeze_head_before_v6_commit": head,
        "pinned_code": code_hashes,
        "reused_code": reused_hashes,
    }, indent=2))


if __name__ == "__main__":
    main()
