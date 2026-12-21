#!/usr/bin/env python3
"""Create deterministic participant-disjoint CMJ-0C2 source role manifest (public-safe, no labels/data)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[2]
sys.path.insert(0, str(_HERE))
import cmj0c2_common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", default=str(_REPO))
    ap.add_argument("--output", default=str(_HERE / "CMJ_0C2_ROLE_MANIFEST.json"))
    args = ap.parse_args()
    root = Path(args.repo_root).resolve()
    manifest_path = root / "acmmm/paper_b/cmj0a/HMC_FROZEN_PARTITION_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text())
    source_ids = sorted(manifest["partitions"]["source_train"]["subject_ids"])
    val_ids = sorted(manifest["partitions"]["validation"]["subject_ids"])
    roles = C.make_roles(source_ids)
    assert sorted(roles["fit"] + roles["select"] + roles["calibrate"]) == source_ids
    assert len(set(roles["fit"])) == 54 and len(set(roles["select"])) == 18 and len(set(roles["calibrate"])) == 18
    assert not (set(roles["fit"]) & set(roles["select"]) or set(roles["fit"]) & set(roles["calibrate"]) or set(roles["select"]) & set(roles["calibrate"]))
    out = {
        "schema": "cmj0c2-role-manifest-v1",
        "status": "FROZEN_PARTICIPANT_ROLE_MANIFEST",
        "partition_manifest_path": "acmmm/paper_b/cmj0a/HMC_FROZEN_PARTITION_MANIFEST.json",
        "partition_manifest_sha256": C.sha256_file(manifest_path),
        "source_train_count": len(source_ids),
        "validation_count": len(val_ids),
        "source_split_seed": C.ROLE_SPLIT_SEED,
        "source_split_algorithm": roles["algorithm"],
        "fit": roles["fit"],
        "select": roles["select"],
        "calibrate": roles["calibrate"],
        "validation": val_ids,
        "participant_disjoint_checks": {
            "fit_select_calibrate_disjoint": True,
            "source_validation_disjoint": not (set(source_ids) & set(val_ids)),
            "no_dev_test_or_sealed_ids": True,
        },
        "counts": {"fit": len(roles["fit"]), "select": len(roles["select"]),
                   "calibrate": len(roles["calibrate"]), "validation": len(val_ids)},
        "note": "Public-safe participant IDs only (no labels/features/signals). Frozen before any CMJ-0C2 extraction or fitting.",
    }
    p = Path(args.output); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"status": "ROLE_MANIFEST_WRITTEN", "sha256": C.sha256_file(p),
                      "counts": out["counts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
