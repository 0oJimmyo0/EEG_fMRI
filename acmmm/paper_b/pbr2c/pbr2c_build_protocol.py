#!/usr/bin/env python3
"""Freeze PB-R2C protocol and code hashes before running diagnostics."""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbr2c_common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int, default=1)
    args = ap.parse_args()
    version = int(args.version)

    if version == 1 and os.path.exists(C.PROTOCOL_PATH):
        raise RuntimeError("PB-R2C protocol already exists; use --version > 1 to version")
    if version > 1 and os.path.exists(C.PROTOCOL_PATH):
        prev = os.path.join(C.PBR2C_STAGE_PUBLIC, f"CMJ_PBR2C_PROTOCOL_V{version - 1}_PRESERVED.json")
        if not os.path.exists(prev):
            shutil.copyfile(C.PROTOCOL_PATH, prev)

    code_files = [
        "acmmm/paper_b/pbr2c/pbr2c_common.py",
        "acmmm/paper_b/pbr2c/pbr2c_task1_synthetic.py",
        "acmmm/paper_b/pbr2c/pbr2c_task2_audit.py",
        "acmmm/paper_b/pbr2c/pbr2c_task3_borrowing.py",
        "acmmm/paper_b/pbr2c/pbr2c_verify.py",
    ]
    code_hashes = {rel: C.sha256_file(os.path.join(C.REPO_ROOT, rel)) for rel in code_files}

    hist_pbr2b_pub = {}
    for name in (
        "PB_R2B_REPORT.md",
        "PB_R2B_RESULTS.json",
        "PB_R2B_TASK4_TEACHER_MARGINAL_READINESS.md",
        "CMJ_PBR2B_ARM_MEANS_TABLE.csv",
        "CMJ_PBR2B_ASSOCIATION_TABLE.csv",
        "CMJ_PBR2B_COMPARISON_TABLE.csv",
        "CMJ_PBR2B_FINAL_VERIFICATION_RECEIPT.json",
        "CMJ_PBR2B_RESOURCE_ACCOUNTING.json",
    ):
        p = os.path.join(C.PUBLIC_ROOT, name)
        if os.path.isfile(p):
            hist_pbr2b_pub[os.path.relpath(p, C.REPO_ROOT)] = C.sha256_file(p)

    proto = {
        "schema": "pbr2c-protocol-v1",
        "version": version,
        "status": "FROZEN_BEFORE_SCORING",
        "exploratory_note": "Existing PB-R2B outcomes already exposed; all PB-R2C analyses are exploratory diagnostic audits.",
        "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": {
            "cohort": "WEAR development only (sbj_1..sbj_17)",
            "teachers": C.TEACHERS,
            "teacher_variant": "original_uncorrected",
            "student": C.STUDENT,
            "rotations": C.N_ROTATIONS,
            "conditions": C.CONDITIONS,
            "arms": C.ARMS,
            "lambda_fixed": C.CONST_LAMBDA,
            "num_classes": C.NUM_CLASSES,
            "shuffle_seeds": C.SEEDS,
            "gap_bound_logK": C.GAP_BOUND_LOGK,
            "gap_bound_lambertw": C.GAP_BOUND_LAMBERTW,
            "norm_thresh_logK": C.NORM_THRESH_LOGK,
            "norm_thresh_lambertw": C.NORM_THRESH_LAMBERTW,
            "task3_exact_lp_pilot": "rotation 0, native teacher, 10m_uniform (only if within resource caps)",
            "no_new_training": True,
            "no_target_label_optimization": True,
            "no_class_moment_repair": True,
            "no_sealed_or_sbj0": True,
        },
        "deterministic_env": C.DETERMINISTIC_ENV,
        "pinned_code_sha256": code_hashes,
        "prerequisites": {
            "pbr2b_protocol_sha256": C.PBR2B_PROTOCOL_SHA,
            "historical_pbr2b_public_outputs_sha256": hist_pbr2b_pub,
        },
    }
    C.save_json_atomic(C.PROTOCOL_PATH, proto)
    print(f"PBR2C_PROTOCOL_FROZEN version={version} sha256={C.sha256_file(C.PROTOCOL_PATH)}", flush=True)


if __name__ == "__main__":
    main()
