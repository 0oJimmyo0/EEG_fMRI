#!/usr/bin/env python3
"""ICME-R13B Task 1: Generate pre-outcome freeze manifest (public-safe hashes)."""
from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import r13b_common as c  # noqa: E402

PUBLIC_FREEZE_FILES = [
    "R13B_PROTOCOL_V1.md",
    "R13B_FROZEN_CONFIG.json",
    "r13b_common.py",
    "r13b_preflight_synthetic.py",
    "r13b_run_ds003768.py",
    "r13b_run_ds002725.py",
    "r13b_verify_final.py",
    "r13b_freeze.py",
    "R13B_PREFLIGHT_SYNTHETIC_RECEIPT.json",
]


def main() -> None:
    preflight = c.json.loads((HERE / "R13B_PREFLIGHT_SYNTHETIC_RECEIPT.json").read_text(encoding="utf-8"))
    if not preflight.get("all_pass") or not preflight.get("zero_real_target_access"):
        raise RuntimeError("Preflight synthetic replay must PASS with zero real target access before freeze.")
    if c.ACCESS_LOG_PATH.exists():
        raise RuntimeError("Outcome access log already exists prior to freeze!")

    hashes = {rel: c.sha256_file(HERE / rel) for rel in PUBLIC_FREEZE_FILES}
    manifest = {
        "schema": "icme-r13b-freeze-manifest-v1",
        "created_utc": c.utc(),
        "stage": "ICME-R13B",
        "status": "PRE_OUTCOME_FROZEN_PENDING_COMMIT_PUSH",
        "base_contract": "pilot/transfer/icme_r13a2/R13A2_PROPOSED_R13B_CONTRACT_V2.md",
        "r12g_reference_commit": "f2b946698dbbae72943090e103f6dae51f090f07",
        "zero_real_target_access_at_freeze": True,
        "public_file_sha256": hashes,
    }
    c.write_json(HERE / "R13B_FREEZE_MANIFEST.json", manifest)
    print(f"R13B_FREEZE_MANIFEST written ({len(hashes)} files hashed, zero real target access).")


if __name__ == "__main__":
    main()
