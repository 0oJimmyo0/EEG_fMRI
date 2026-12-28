#!/usr/bin/env python3
"""Generate PB-R1C protocol v5: deterministic Haswell OpenBLAS numerical mode.

Preserves v1-v4 protocols. Corrects the demonstrated cross-node OpenBLAS
runtime CPU-dispatch nondeterminism (Haswell vs SkylakeX kernels) exposed by
failed stage1 teacher refit parity. No objective/config/tolerance/grid/statistical
change. Freeze before affected teacher rescoring.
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

V4_PATH = os.path.join(B.STAGE_PUBLIC, "CMJ_PBR1C_PROTOCOL_V4_PRESERVED.json")
V4_SHA = "9b67d118cc977322d11b4d288aa35b21038007a03f73f51d42ee2d66bcb2daee"
V4_COMMIT = "5e2398f8926c7cf20df472981a6ff767184b7d14"


def main():
    if B.sha256_file(V4_PATH) != V4_SHA:
        raise RuntimeError("PB-R1C protocol v4 preserved hash mismatch")
    proto4 = B.load_json(V4_PATH)
    assert proto4.get("schema") == "cmj-pbr1c-protocol-v4"
    if os.path.exists(B.TEACHER_AUDIT_PATH) or glob.glob(os.path.join(B.TEACHERS_DIR, "rot*.*")):
        raise RuntimeError("PB-R1C current teacher outputs exist before v5 freeze")
    for sub in ("rotations", "predictions", "models"):
        if glob.glob(os.path.join(B.PRIVATE_ROOT, sub, "*")):
            raise RuntimeError(f"PB-R1C {sub} outputs exist before v5 freeze")
    for rel in ("PB_R1C_RESULTS.json", "CMJ_PBR1C_COMPARISON_TABLE.csv", "PB_R1C_REPORT.md"):
        if os.path.exists(os.path.join(B.PUBLIC_ROOT, rel)):
            raise RuntimeError(f"PB-R1C public output exists before v5 freeze: {rel}")
    code_files = [
        "acmmm/paper_b/pbr1c/pbr1c_common_v2.py",
        "acmmm/paper_b/pbr1c/pbr1c_teacher_audit_v4.py",
        "acmmm/paper_b/pbr1c/pbr1c_worker_v4.py",
        "acmmm/paper_b/pbr1c/pbr1c_aggregate_v3.py",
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
    proto = json.loads(json.dumps(proto4))
    proto["schema"] = "cmj-pbr1c-protocol-v5"
    proto["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    proto["freeze_head_before_v5_commit"] = head
    proto["status"] = "FROZEN_BEFORE_SCORING"
    proto["pinned_code_sha256"] = {**code_hashes, **reused_hashes}
    old_hist = proto4.get("protocol_history", {})
    proto["protocol_history"] = {
        **old_hist,
        "v4_preserved_path": "acmmm/paper_b/pbr1c/CMJ_PBR1C_PROTOCOL_V4_PRESERVED.json",
        "v4_sha256": V4_SHA,
        "v4_freeze_commit": V4_COMMIT,
        "v4_code_sha256": proto4.get("pinned_code_sha256", {}),
        "v4_teacher_outputs_superseded_before_v5": True,
        "v4_stage1_verification_attempt1_failed_preserved": True,
        "v4_rot0_outputs_preserved_for_reuse_audit": True,
        "v5_reason": (
            "cross-node OpenBLAS/FlexiBLAS runtime CPU dispatch (Haswell vs SkylakeX kernels) "
            "changed last-bit preprocessing/LBFGS arithmetic; inherited sklearn tol=1e-4 allowed "
            "non-reproducible pca16_unscaled parameters across nodes; v5 forces "
            "OPENBLAS_CORETYPE=Haswell and FLEXIBLAS=openblas before NumPy import in all "
            "teacher/worker/aggregate/verifier entry points; no objective/config/tolerance change"
        ),
    }
    proto["prerequisites"]["pbr1c_v4_protocol_sha256"] = V4_SHA
    proto["numerical_environment_correction"] = {
        "required_env_before_numpy_import": {
            "OPENBLAS_CORETYPE": "Haswell",
            "FLEXIBLAS": "openblas",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        },
        "library_versions": {
            "numpy": "2.4.2", "scipy": "1.17.0", "scikit-learn": "1.8.0",
            "flexiblas": "3.3.1", "openblas": "0.3.24",
        },
        "root_cause": (
            "FlexiBLAS 3.3.1 routes to OpenBLAS 0.3.24, which selects CPU-specific kernels at "
            "runtime: Haswell kernels on older nodes vs SkylakeX kernels on newer nodes. On the "
            "unpaired visual pool and ill-conditioned pca16_unscaled teacher features, rounding "
            "differences in preprocessing and sklearn lbfgs arithmetic propagate to different "
            "stopping iterations/parameters under inherited tf(tol)=1e-4. Inputs/X, labels, row "
            "order, class weights, PCA basis convention, intercept, C=1 regularization and solver "
            "config were verified identical between production and independent refit; exact "
            "same-node repeats were bit-identical."
        ),
        "cross_node_diagnostic_job": "15552035 (array 0-16) and targeted env tests 15552076/15552085",
        "cross_node_evidence_rot9_pca16_unscaled": {
            "default_cn1533_skylakeX": {
                "pre_singular_values_hash_prefix": "fbad59281b87c5fd",
                "X_hash_prefix": "b5097310499cc822",
                "n_iter": [638], "W_hash_prefix": "3635aeb20ba6ec4e",
                "diff_saved_v4_W": 0.0,
            },
            "forced_Haswell_cn1533": {
                "pre_singular_values_hash_prefix": "91b3ffbba857e26e",
                "X_hash_prefix": "bf741bb245a060fd",
                "n_iter": [686], "W_hash_prefix": "b95fee6e9b50498e",
                "diff_saved_v4_W": 0.014978147917814821,
            },
            "forced_Haswell_cn1543_cascadelake": {
                "pre_singular_values_hash_prefix": "91b3ffbba857e26e",
                "X_hash_prefix": "bf741bb245a060fd",
                "n_iter": [686], "W_hash_prefix": "b95fee6e9b50498e",
                "diff_saved_v4_W": 0.014978147917814821,
            },
            "conclusion": "forced Haswell mode is bit-identical across Skylake and Cascade Lake nodes",
        },
        "no_change_to_objective_or_tolerance": True,
        "no_change_to_teacher_config": "C=1.0, solver=lbfgs, max_iter=3000, tol=1e-4, class_weight=balanced, fit_intercept=True unchanged",
    }
    proto["stage1_verification_attempt1_failure"] = {
        "job_id": "15551190",
        "protocol": "v4",
        "failed_check": "stage1_new_teacher_refit_parity_strict",
        "receipt_status": "FAILED 22 checks, 1 failure",
        "max_W_diff": 0.014978147917814821,
        "max_b_diff": 0.17399536122471204,
        "preserved_private_path": "pbr1c/attempts/stage1_verification_attempt1_failed/",
        "diagnostic_private_path": "pbr1c/attempts/stage1_refit_diagnosis/",
        "affected_v4_teacher_outputs": {
            "rotations_created_on_non_Haswell_auto_kernels": [8, 9, 10, 11, 12, 13, 14, 15, 16],
            "observed_coefficient_divergence": "v4 rotations 8-10 pca16_unscaled saved-vs-Haswell-refit max W diff 0.00344-0.01498; pca32 differences smaller; full stage1 max b diff 0.173995 affected rotations on newer nodes",
            "all_v4_teacher_outputs_superseded_and_rerun_under_v5": True,
            "v4_teacher_outputs_preserved_path": "pbr1c/attempts/protocol_v4_teacher_outputs/",
        },
        "root_cause_summary": (
            "not an input/label/order/weight/PCA-basis defect and not a repeatability defect on "
            "fixed node; cross-node OpenBLAS kernel dispatch plus inherited loose teacher tol "
            "caused non-reproducible sklearn stop parameters"
        ),
    }
    proto["rotation0_reuse_rule"] = {
        "source_v4_outputs_preserved": "pbr1c/attempts/protocol_v4_rot0_outputs/",
        "source_v4_teacher_outputs_preserved": "pbr1c/attempts/protocol_v4_teacher_outputs/teachers/",
        "reason": "rotation0 v4 teacher and worker jobs ran on Haswell-class nodes; deterministic Haswell mode should preserve all numerical dependencies",
        "reuse_allowed_only_if": [
            "v5 teacher audit rot0 four teacher map hashes equal v4 rot0 teacher map hashes exactly",
            "v5 teacher audit rot0 protocol-bound source metrics/eval metrics/temperature targets identical within strict tolerances to v4",
            "all 144 v4 rotation0 converged student fits and 96 reused PB-R1BR cells pass independent KKT/prediction/metric/reuse verification",
            "adoption metadata records preserved v4 source hashes and new v5 protocol/teacher-audit file hashes; models/predictions arrays remain byte-identical",
        ],
        "otherwise": "preserve v4 rot0 outputs and recompute rotation0 under v5 deterministic Haswell mode",
    }
    proto["teacher_audit"]["training"] = (
        proto4["teacher_audit"]["training"] +
        "; v5 deterministic numerical environment: OPENBLAS_CORETYPE=Haswell, FLEXIBLAS=openblas, "
        "single-thread OMP/MKL/OPENBLAS set before NumPy import in teacher/worker/aggregate/verifier scripts"
    )
    proto["independent_verification"]["stages"]["task1"] = (
        proto4["independent_verification"]["stages"]["task1"] +
        "; verifier runs in the same frozen deterministic Haswell OpenBLAS environment and checks recorded environments"
    )
    proto["independent_verification"]["stages"]["task2"] = (
        proto4["independent_verification"]["stages"]["task2"] +
        "; all rotation worker metadata must record deterministic Haswell environment"
    )
    proto["analysis_outputs"]["erratum"] = "acmmm/paper_b/pbr1c/CMJ_PBR1C_STAGE1_REFIT_ERRATUM.json"
    proto["protocol_v5_changes"] = [
        "force OPENBLAS_CORETYPE=Haswell and FLEXIBLAS=openblas before NumPy import in teacher_audit_v4, worker_v4, aggregate_v3 and standalone verifier",
        "record numerical_environment in teacher rotation/audit JSON, worker rotation JSON, results JSON and verifier checks",
        "rerun all teacher audit rotations under deterministic v5 environment; preserve v4 teacher outputs and failed stage1 receipt; rotations 8-16 v4 maps created under different kernels are affected",
        "audit and reuse rotation0 144 v4 fits only if all four teacher maps and dependencies are unchanged; otherwise recompute",
        "no change to teacher inference objective/features/config/tol, student solver, variants, grid, metrics definitions, bootstrap, tolerances or resource caps",
    ]
    proto["protocol_generation_note"] = (
        "v5 PB-R1C protocol frozen after preserving v1-v4 protocols, teacher attempts1-2, "
        "worker attempt1, superseded v3/v4 teacher outputs, failed stage1 receipt and v4 rot0 "
        "outputs, before any v5 teacher rescoring or further student scoring; historical "
        "PB-R1B-R outputs hashed"
    )
    B.save_json_atomic(B.PROTOCOL_PATH, proto)
    print(json.dumps({
        "protocol_v5_path": B.PROTOCOL_PATH,
        "protocol_v5_sha256": B.sha256_file(B.PROTOCOL_PATH),
        "protocol_v4_preserved_sha256": V4_SHA,
        "freeze_head_before_v5_commit": head,
        "pinned_code": code_hashes,
        "reused_code": reused_hashes,
    }, indent=2))


if __name__ == "__main__":
    main()
