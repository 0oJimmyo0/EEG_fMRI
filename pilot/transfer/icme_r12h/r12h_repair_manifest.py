#!/usr/bin/env python3
"""Create/freeze ICME-R12H-R repair manifest and verify original freeze hashes."""
from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12h_common as rc  # noqa: E402


def main() -> int:
    orig = rc.load_json(HERE / "R12H_PROTOCOL_FREEZE_MANIFEST.json")
    for n, expected in orig["frozen_files_sha256"].items():
        got = rc.sha_file(HERE / n)
        if got != expected:
            raise SystemExit(f"original frozen file changed: {n}")
    for rel, expected in orig["dependency_files_sha256"].items():
        got = rc.sha_file(rc.WT / rel)
        if got != expected:
            raise SystemExit(f"original dependency changed: {rel}")
    audit = rc.load_json(HERE / "R12H_R_DEFECT_AUDIT.json")
    if audit.get("status") != "PASS":
        raise SystemExit("repair audit not PASS")
    repair_files = [
        "R12H_R_REPAIR_PROTOCOL.md",
        "r12h_sim_repair_v1.py",
        "r12h_repair_audit.py",
        "R12H_R_DEFECT_AUDIT.json",
        "R12H_R_DEFECT_AUDIT.md",
        "R12H_R_CONDITION_MAPPING_AUDIT.csv",
    ]
    hashes = {n: rc.sha_file(HERE / n) for n in repair_files}
    man = {
        "schema": "icme-r12h-r-repair-manifest-v1",
        "stage": "ICME-R12H-R",
        "created_utc": rc.now_utc(),
        "starting_head": "67df88057db83ab56236402409a565d902c0b23f",
        "original_r12h_freeze_manifest_sha256": rc.sha_file(HERE / "R12H_PROTOCOL_FREEZE_MANIFEST.json"),
        "original_frozen_files_and_dependencies_verified_unchanged": True,
        "frozen_before_repair_execution": True,
        "pre_execution_audit": {"defect_audit": audit["status"],
                                "n_checks": audit["n_checks"], "n_pass": audit["n_pass"]},
        "repair_files_sha256": hashes,
        "defect": "r12h_sim.py::_run_task sensitivity superrow source/destination index confusion",
        "affected_scope": audit["affected_scope"],
        "repair_contract": audit["repair_contract"],
    }
    rc.write_json(HERE / "R12H_R_REPAIR_MANIFEST.json", man)
    print("wrote repair manifest with", len(hashes), "repair files; original hashes verified unchanged")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
