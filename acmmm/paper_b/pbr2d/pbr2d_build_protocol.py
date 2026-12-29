#!/usr/bin/env python3
"""Freeze PB-R2D protocol, qualification tolerances, and code hashes before pilot/scoring."""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbr2d_common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int, default=1)
    args = ap.parse_args()
    version = int(args.version)

    if version == 1 and os.path.exists(C.PROTOCOL_PATH):
        raise RuntimeError("PB-R2D protocol already exists; use --version > 1")
    if version > 1 and os.path.exists(C.PROTOCOL_PATH):
        prev = os.path.join(C.PBR2D_STAGE_PUBLIC, f"CMJ_PBR2D_PROTOCOL_V{version - 1}_PRESERVED.json")
        if not os.path.exists(prev):
            shutil.copyfile(C.PROTOCOL_PATH, prev)

    code_files = [
        "acmmm/paper_b/pbr2d/pbr2d_common.py",
        "acmmm/paper_b/pbr2d/pbr2d_task1_synthetic.py",
        "acmmm/paper_b/pbr2d/pbr2d_task2_pilot.py",
        "acmmm/paper_b/pbr2d/pbr2d_task3_worker.py",
        "acmmm/paper_b/pbr2d/pbr2d_task3_aggregate.py",
        "acmmm/paper_b/pbr2d/pbr2d_verify.py",
    ]
    code_hashes = {rel: C.sha256_file(os.path.join(C.REPO_ROOT, rel)) for rel in code_files}

    hist_pbr2c = {}
    for name in (
        "PB_R2C_REPORT.md",
        "CMJ_PBR2C_TASK2_AUDIT.json",
        "CMJ_PBR2C_TASK3_BORROWING.json",
        "CMJ_PBR2C_CERTIFICATES_TABLE.csv",
        "CMJ_PBR2C_BORROWING_BOUNDS_TABLE.csv",
        "CMJ_PBR2C_FINAL_VERIFICATION_RECEIPT.json",
        "CMJ_PBR2C_RESOURCE_ACCOUNTING.json",
    ):
        p = os.path.join(C.PUBLIC_ROOT, name)
        if os.path.isfile(p):
            hist_pbr2c[os.path.relpath(p, C.REPO_ROOT)] = C.sha256_file(p)

    proto = {
        "schema": "pbr2d-protocol-v1",
        "version": version,
        "status": "FROZEN_BEFORE_SCORING",
        "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "official_reference": "Gozlan & Juillet, On a Mixture of Brenier and Strassen Theorems, arXiv:1808.02681",
        "scope": {
            "cohort": "WEAR development only (sbj_1..sbj_17)",
            "teachers": C.TEACHERS,
            "teacher_variant": "original_uncorrected",
            "student": C.STUDENT,
            "rotations": C.N_ROTATIONS,
            "conditions": C.CONDITIONS,
            "primary_cell": {"condition": C.PRIMARY_CONDITION, "teacher": C.PRIMARY_TEACHER, "student": C.STUDENT},
            "lambda_fixed": C.CONST_LAMBDA,
            "arms": C.ARMS,
            "metrics": C.METRICS,
            "seeds": C.SEEDS,
            "qualification_tolerances": {
                "feasibility_tol": C.QUAL_FEAS_TOL,
                "rel_gap_tol": C.QUAL_REL_GAP_TOL,
                "abs_gap_tol": C.QUAL_ABS_GAP_TOL,
                "fw_max_iter": C.FW_MAX_ITER,
            },
            "no_entropy_regularization": True,
            "no_silent_clipping": True,
            "no_target_labels_for_fitting": True,
            "no_sealed_or_sbj0": True,
        },
        "bootstrap": {"draws": C.BOOTSTRAP_DRAWS, "shared_seed_base": C.SHARED_BOOTSTRAP_BASE},
        "deterministic_env": C.DETERMINISTIC_ENV,
        "pinned_code_sha256": code_hashes,
        "prerequisites": {
            "pbr2c_protocol_sha256": C.PBR2C_PROTOCOL_SHA,
            "historical_pbr2c_public_outputs_sha256": hist_pbr2c,
        },
    }
    C.save_json_atomic(C.PROTOCOL_PATH, proto)
    print(f"PBR2D_PROTOCOL_FROZEN version={version} sha256={C.sha256_file(C.PROTOCOL_PATH)}", flush=True)


if __name__ == "__main__":
    main()
