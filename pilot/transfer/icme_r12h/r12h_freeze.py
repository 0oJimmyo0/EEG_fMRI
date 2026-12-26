#!/usr/bin/env python3
"""Create/freeze ICME-R12H protocol/config/code manifest hashes."""
from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12h_common as rc  # noqa: E402


def main() -> int:
    cfg = rc.load_json(HERE / "R12H_FROZEN_CONFIG.json")
    audit = rc.load_json(HERE / "R12H_TASK1_TEACHER_AUDIT.json")
    tests = rc.load_json(HERE / "R12H_DETERMINISTIC_TESTS.json")
    proj = rc.load_json(HERE / "R12H_PRECISION_RUNTIME_PROJECTION.json")
    if audit.get("status") != "PASS":
        raise SystemExit("Task1 audit not PASS")
    if tests.get("status") != "PASS":
        raise SystemExit("deterministic tests not PASS")
    if not proj.get("within_caps"):
        raise SystemExit("precision projection outside caps")
    frozen = {}
    for n in cfg["frozen_code_files"] + cfg["frozen_document_files"]:
        p = HERE / n
        if not p.is_file():
            raise FileNotFoundError(str(p))
        frozen[n] = rc.sha_file(p)
    deps = {}
    for rel in cfg["dependency_files"]:
        p = rc.WT / rel
        if not p.is_file():
            raise FileNotFoundError(str(p))
        deps[rel] = rc.sha_file(p)
    man = {
        "schema": "icme-r12h-protocol-freeze-manifest-v1",
        "stage": rc.STAGE,
        "created_utc": rc.now_utc(),
        "starting_head": rc.STARTING_HEAD,
        "frozen_before_new_experimental_outcomes": True,
        "config_sha256": rc.sha_file(HERE / "R12H_FROZEN_CONFIG.json"),
        "frozen_files_sha256": frozen,
        "dependency_files_sha256": deps,
        "pre_execution_tests": {
            "task1_teacher_audit": audit["status"],
            "deterministic_tests": tests["status"],
            "precision_projection_within_caps": bool(proj["within_caps"]),
        },
    }
    rc.write_json(HERE / "R12H_PROTOCOL_FREEZE_MANIFEST.json", man)
    print("wrote freeze manifest with", len(frozen), "frozen files and", len(deps), "dependencies")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
