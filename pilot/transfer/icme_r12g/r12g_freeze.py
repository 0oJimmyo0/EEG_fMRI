#!/usr/bin/env python3
"""Create/freeze ICME-R12G protocol/config manifest hashes."""
from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12g_common as rc  # noqa: E402


def main() -> int:
    cfg = rc.load(HERE / "R12G_FROZEN_CONFIG.json")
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
        "schema": "icme-r12g-protocol-freeze-manifest-v1",
        "stage": "ICME-R12G",
        "created_utc": rc.now_utc(),
        "starting_head": rc.STARTING_HEAD,
        "frozen_before_new_experimental_outcomes": True,
        "config_sha256": rc.sha_file(HERE / "R12G_FROZEN_CONFIG.json"),
        "frozen_files_sha256": frozen,
        "dependency_files_sha256": deps,
        "pre_execution_tests": {
            "derivation": rc.load(HERE / "R12G_DERIVATION_VERIFICATION.json")["status"],
            "task3_structural": rc.load(HERE / "R12G_TASK3_STRUCTURAL_CHECKS.json")["status"],
        },
    }
    rc.write_json(HERE / "R12G_PROTOCOL_FREEZE_MANIFEST.json", man)
    print("wrote freeze manifest with", len(frozen), "frozen files and", len(deps), "dependencies")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
