#!/usr/bin/env python3
"""Generate and freeze PB-R2B protocol before any real-data scoring."""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbr2b_common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int, default=1)
    args = ap.parse_args()
    version = int(args.version)

    if version == 1 and os.path.exists(C.PROTOCOL_PATH):
        raise RuntimeError("PB-R2B protocol already exists; use --version > 1 to version")
    if version > 1 and os.path.exists(C.PROTOCOL_PATH):
        prev = os.path.join(C.PBR2B_STAGE_PUBLIC, f"CMJ_PBR2B_PROTOCOL_V{version - 1}_PRESERVED.json")
        if not os.path.exists(prev):
            shutil.copyfile(C.PROTOCOL_PATH, prev)

    code_files = [
        "acmmm/paper_b/pbr2b/pbr2b_common.py",
        "acmmm/paper_b/pbr2b/pbr2b_task1_synthetic.py",
        "acmmm/paper_b/pbr2b/pbr2b_real_worker.py",
        "acmmm/paper_b/pbr2b/pbr2b_assoc_worker.py",
        "acmmm/paper_b/pbr2b/pbr2b_aggregate.py",
        "acmmm/paper_b/pbr2b/pbr2b_verify.py",
    ]
    code_hashes = {rel: C.sha256_file(os.path.join(C.REPO_ROOT, rel)) for rel in code_files}

    hist_pbr2a_pub = {}
    for name in (
        "PB_R2A_RESULTS.json",
        "PB_R2A_REPORT.md",
        "CMJ_PBR2A_COMPARISON_TABLE.csv",
        "CMJ_PBR2A_FINAL_VERIFICATION_RECEIPT.json",
        "CMJ_PBR2A_RESOURCE_ACCOUNTING.json",
        "CMJ_PBR2A_PAIRWISE_RESULTS.json",
        "CMJ_PBR2A_REGULARIZATION_RESULTS.json",
        "CMJ_PBR2A_SUFFICIENT_STATISTICS.json",
    ):
        p = os.path.join(C.PUBLIC_ROOT, name)
        if os.path.isfile(p):
            hist_pbr2a_pub[os.path.relpath(p, C.REPO_ROOT)] = C.sha256_file(p)

    proto = {
        "schema": "pbr2b-protocol-v1",
        "version": version,
        "status": "FROZEN_BEFORE_SCORING",
        "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": {
            "cohort": "WEAR development only (sbj_1..sbj_17)",
            "teachers": C.TEACHERS,
            "teacher_variant": "original_uncorrected",
            "student": C.STUDENT,
            "rotations": C.N_ROTATIONS,
            "conditions": C.CONDITIONS,
            "lambda_fixed": C.CONST_LAMBDA,
            "primary_cell": {
                "condition": C.PRIMARY_CONDITION,
                "teacher": C.PRIMARY_TEACHER,
                "student": C.PRIMARY_STUDENT,
            },
            "arms": C.ARMS,
            "shuffle_seeds": C.SEEDS,
            "shuffle_rng_base": C.SHUFFLE_RNG_BASE,
            "rank_trunc": C.RANK_TRUNC,
            "assoc_ranks": C.ASSOC_RANKS,
            "metrics": C.METRICS,
            "intercept_gauge": "b[18] = 0 (softmax-invariant feasible gauge)",
            "prior_art": [
                "Yuval & Rosset (2020), arXiv:2009.00606, Eq. 2",
                "Yuval & Rosset (2023), arXiv:2302.09526",
            ],
            "no_novelty_claims": True,
            "no_background_intervention": True,
            "no_target_label_selection": True,
        },
        "deterministic_env": C.DETERMINISTIC_ENV,
        "bootstrap": {
            "draws": C.BOOTSTRAP_DRAWS,
            "shared_seed_base": C.SHARED_BOOTSTRAP_BASE,
        },
        "pinned_code_sha256": code_hashes,
        "prerequisites": {
            "pbr2a_protocol_sha256": C.PBR2A_PROTOCOL_SHA,
            "historical_pbr2a_public_outputs_sha256": hist_pbr2a_pub,
        },
    }
    C.save_json_atomic(C.PROTOCOL_PATH, proto)
    print(f"PBR2B_PROTOCOL_FROZEN version={version} sha256={C.sha256_file(C.PROTOCOL_PATH)}", flush=True)


if __name__ == "__main__":
    main()
