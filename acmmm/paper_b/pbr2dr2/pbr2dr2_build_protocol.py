#!/usr/bin/env python3
"""Freeze PB-R2D-R2 corrective protocol and code hashes before execution."""
from __future__ import annotations

import hashlib
import json
import os
import time

REPO_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion"
PUBLIC_ROOT = os.path.join(REPO_ROOT, "acmmm", "paper_b")
STAGE_PUBLIC = os.path.join(PUBLIC_ROOT, "pbr2dr2")
PROTO_PATH = os.path.join(STAGE_PUBLIC, "CMJ_PBR2DR2_PROTOCOL_FROZEN.json")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main():
    os.makedirs(STAGE_PUBLIC, exist_ok=True)
    if os.path.exists(PROTO_PATH):
        raise RuntimeError("protocol already frozen")
    code_files = [
        "acmmm/paper_b/pbr2dr2/pbr2dr2_r2c_indep_verify.py",
        "acmmm/paper_b/pbr2dr2/pbr2dr2_refine_cell.py",
        "acmmm/paper_b/pbr2dr2/pbr2dr2_finalize.py",
    ]
    code_hashes = {rel: sha256(os.path.join(REPO_ROOT, rel)) for rel in code_files}
    hist_files = [
        "acmmm/paper_b/PB_R2DR_REPORT.md",
        "acmmm/paper_b/PB_R2DR_RESULTS.json",
        "acmmm/paper_b/CMJ_PBR2DR_FINAL_VERIFICATION_RECEIPT.json",
        "acmmm/paper_b/CMJ_PBR2DR_PROJECTION_TABLE.csv",
        "acmmm/paper_b/CMJ_PBR2DR_COMPARISON_TABLE.csv",
        "acmmm/paper_b/CMJ_PBR2DR_RESOURCE_ACCOUNTING.json",
        "acmmm/paper_b/pbr2dr/CMJ_PBR2DR_PROTOCOL_FROZEN.json",
    ]
    hist_hashes = {rel: sha256(os.path.join(REPO_ROOT, rel)) for rel in hist_files}
    proto = {
        "schema": "pbr2dr2-protocol-v1",
        "version": 1,
        "status": "FROZEN_BEFORE_EXECUTION",
        "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_head": "7837b9f0ed7bf73f609618827db97a9a123cc257",
        "scope": {
            "item1": "Independent reconstruction of all 1,360 PB-R2C certificates with exact all_pair sampled_T fix (zero production imports)",
            "item2": "Bounded targeted refinement of only the 14 unresolved PB-R2D-R projections (reuse 54 qualified untouched; unchanged tolerances)",
            "item3": "Recompute affected BARY/BARY-MIX outputs only if projection changes; complete BARY-MIX vs P & P-HIST reporting",
            "strict_tolerances_unchanged": {
                "row_marginal_max_resid": 1e-10,
                "col_marginal_max_resid": 1e-10,
                "R_row_sum_max_resid": 1e-10,
                "min_pi_floor": -1e-10,
                "abs_gap_tol": 1e-6,
                "rel_gap_tol": 1e-5,
            },
            "no_new_arms": True,
            "no_tolerance_relaxation": True,
            "no_entropy_penalty": True,
            "no_support_subsampling": True,
            "no_sealed_or_sbj0": True,
        },
        "pinned_code_sha256": code_hashes,
        "preserved_pbr2dr_outputs_sha256": hist_hashes,
    }
    tmp = PROTO_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(proto, f, indent=2, allow_nan=False)
    os.replace(tmp, PROTO_PATH)
    print(f"PBR2DR2_PROTOCOL_FROZEN sha256={sha256(PROTO_PATH)}", flush=True)


if __name__ == "__main__":
    main()
