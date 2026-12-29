#!/usr/bin/env python3
"""Freeze PB-R2D-R protocol and code hashes before projection repair or rescoring."""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbr2dr_common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int, default=1)
    args = ap.parse_args()
    version = int(args.version)

    if version == 1 and os.path.exists(C.PROTOCOL_PATH):
        raise RuntimeError("PB-R2D-R protocol already exists; use --version > 1")
    if version > 1 and os.path.exists(C.PROTOCOL_PATH):
        prev = os.path.join(C.PBR2DR_STAGE_PUBLIC, f"CMJ_PBR2DR_PROTOCOL_V{version - 1}_PRESERVED.json")
        if not os.path.exists(prev):
            shutil.copyfile(C.PROTOCOL_PATH, prev)

    code_files = [
        "acmmm/paper_b/pbr2dr/pbr2dr_common.py",
        "acmmm/paper_b/pbr2dr/pbr2dr_worker.py",
        "acmmm/paper_b/pbr2dr/pbr2dr_aggregate.py",
        "acmmm/paper_b/pbr2dr/pbr2dr_verify.py",
    ]
    code_hashes = {rel: C.sha256_file(os.path.join(C.REPO_ROOT, rel)) for rel in code_files}

    hist_pbr2d = {}
    for name in (
        "PB_R2D_REPORT.md",
        "PB_R2D_RESULTS.json",
        "CMJ_PBR2D_COMPARISON_TABLE.csv",
        "CMJ_PBR2D_PROJECTION_TABLE.csv",
        "CMJ_PBR2D_FINAL_VERIFICATION_RECEIPT.json",
        "CMJ_PBR2D_RESOURCE_ACCOUNTING.json",
    ):
        p = os.path.join(C.PUBLIC_ROOT, name)
        if os.path.isfile(p):
            hist_pbr2d[os.path.relpath(p, C.REPO_ROOT)] = C.sha256_file(p)

    proto = {
        "schema": "pbr2dr-protocol-v1",
        "version": version,
        "status": "FROZEN_BEFORE_SCORING",
        "exploratory_exposure": "PB-R2D outcomes and both strict-tolerance flags already exposed; historical PB-R2D preserved byte-identical.",
        "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "official_reference": "Gozlan & Juillet, arXiv:1808.02681",
        "scope": {
            "cohort": "WEAR development only (sbj_1..sbj_17)",
            "teachers": C.TEACHERS,
            "teacher_variant": "original_uncorrected",
            "student": C.STUDENT,
            "rotations": C.N_ROTATIONS,
            "conditions": C.CONDITIONS,
            "primary_cell": {"condition": C.PRIMARY_CONDITION, "teacher": C.PRIMARY_TEACHER, "student": C.STUDENT},
            "arms": C.ARMS,
            "paired_null_mix_equiv_p_smooth": True,
            "lambda_const": C.CONST_LAMBDA,
            "lambda_strong": C.STRONG_LAMBDA,
            "metrics": C.METRICS,
            "seeds": C.SEEDS,
            "strict_tolerances_unchanged": {
                "row_marginal_max_resid": C.QUAL_FEAS_TOL,
                "col_marginal_max_resid": C.QUAL_FEAS_TOL,
                "R_row_sum_max_resid": C.QUAL_FEAS_TOL,
                "min_pi_floor": -C.QUAL_FEAS_TOL,
                "abs_gap_tol": C.QUAL_ABS_GAP_TOL,
                "rel_gap_tol": C.QUAL_REL_GAP_TOL,
                "invalid_dual_tol": C.INVALID_DUAL_TOL,
            },
            "no_entropy_penalty": True,
            "no_silent_clipping": True,
            "no_tolerance_relaxation": True,
            "no_sealed_or_sbj0": True,
        },
        "bootstrap": {"draws": C.BOOTSTRAP_DRAWS, "shared_seed_base": C.SHARED_BOOTSTRAP_BASE},
        "deterministic_env": C.DETERMINISTIC_ENV,
        "pinned_code_sha256": code_hashes,
        "prerequisites": {
            "pbr2d_protocol_sha256": C.PBR2D_PROTOCOL_SHA,
            "historical_pbr2d_public_outputs_sha256": hist_pbr2d,
        },
    }
    C.save_json_atomic(C.PROTOCOL_PATH, proto)
    print(f"PBR2DR_PROTOCOL_FROZEN version={version} sha256={C.sha256_file(C.PROTOCOL_PATH)}", flush=True)


if __name__ == "__main__":
    main()
