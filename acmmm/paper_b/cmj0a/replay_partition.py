#!/usr/bin/env python3
"""Independent replay of CMJ-0A frozen partition (does not import generate_partition/sealed_guard)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(Path(__file__).resolve().with_name("HMC_FROZEN_PARTITION_MANIFEST.json")))
    ap.add_argument("--records", default="/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0a/refs/cmj0p/hmc_metadata/RECORDS")
    ap.add_argument("--subjects-info", default="/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0a/refs/cmj0p/hmc_metadata/Subjects_info_aggregated.txt")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()
    manifest = json.loads(Path(args.manifest).read_text())
    records_path = Path(args.records)
    subjects_path = Path(args.subjects_info)
    failures = []
    checks = []

    def check(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            failures.append(f"{name}: {detail}")

    payload = {k: v for k, v in manifest.items() if k != "payload_sha256"}
    calc_payload = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    check("manifest_payload_sha256", calc_payload == manifest.get("payload_sha256"), calc_payload)
    check("manifest_file_sha256_recorded", manifest.get("payload_sha256") == "936543aa0c3e3d780c2cd7f1923d8ef5198ebf6f426970acc64ec2153a487b94", str(manifest.get("payload_sha256")))
    check("manifest_schema", manifest.get("schema") == "cmj0a-hmc-frozen-partition-manifest-v1", str(manifest.get("schema")))
    check("frozen_before_acquisition", manifest.get("freeze_status") == "FROZEN_BEFORE_PHYSIOLOGICAL_ACQUISITION", str(manifest.get("freeze_status")))

    src_meta = manifest.get("source_metadata", {})
    check("records_hash", records_path.is_file() and sha256_file(records_path) == src_meta.get("records_sha256"), src_meta.get("records_sha256"))
    check("subjects_hash", subjects_path.is_file() and sha256_file(subjects_path) == src_meta.get("subjects_info_sha256"), src_meta.get("subjects_info_sha256"))
    records = sorted(line.strip().replace("recordings/", "").replace(".edf", "") for line in records_path.read_text().splitlines() if line.strip())
    check("records_151_unique", len(records) == 151 and len(set(records)) == 151, f"{len(records)}/{len(set(records))}")
    check("v11_exclusions", sorted(set(x for x in ("SN014", "SN064", "SN135") if x in records)) == [], "SN014/SN064/SN135 absent")

    alg = manifest.get("partition_algorithm", {})
    check("algorithm_seed_rng", alg.get("seed") == 2027 and "PCG64(2027)" in str(alg.get("rng")) and alg.get("numpy_version") == np.__version__,
          f"seed={alg.get('seed')} numpy={alg.get('numpy_version')} current={np.__version__}")
    check("canonical_sorted_ids", manifest.get("subject_ids_sorted_canonical") == records, "matches lexicographic RECORDS order")
    rng = np.random.Generator(np.random.PCG64(2027))
    permuted = [str(x) for x in rng.permutation(np.array(records)).tolist()]
    expected = {
        "source_train": permuted[0:90],
        "validation": permuted[90:110],
        "dev_test": permuted[110:130],
        "sealed_final_test": permuted[130:151],
    }
    parts = manifest.get("partitions", {})
    for name, ids in expected.items():
        stored = parts.get(name, {}).get("subject_ids", [])
        check(f"partition_exact:{name}", stored == ids and len(ids) == parts.get(name, {}).get("count"), f"count={len(ids)}")
    all_ids = [sid for ids in expected.values() for sid in ids]
    check("all_151_exhaustive_unique", len(all_ids) == 151 and len(set(all_ids)) == 151 and set(all_ids) == set(records), f"{len(all_ids)}/{len(set(all_ids))}")
    authorized = set(expected["source_train"] + expected["validation"] + expected["dev_test"])
    sealed = set(expected["sealed_final_test"])
    check("zero_overlap_authorized_sealed", not (authorized & sealed) and len(authorized) == 130 and len(sealed) == 21,
          f"authorized={len(authorized)} sealed={len(sealed)}")
    check("acquisition_scope_counts", manifest.get("acquisition_scope", {}).get("authorized_subject_count") == 130
          and manifest.get("acquisition_scope", {}).get("sealed_subject_count") == 21
          and manifest.get("acquisition_scope", {}).get("authorized_file_count") == 390,
          str(manifest.get("acquisition_scope")))
    out = {
        "status": "VERIFIED" if not failures else "FAILED",
        "check_count": len(checks), "failure_count": len(failures), "failures": failures,
        "checks": checks,
        "manifest_sha256": sha256_file(Path(args.manifest)),
        "manifest_payload_sha256": manifest.get("payload_sha256"),
        "numpy_version": np.__version__,
        "counts": {k: len(v) for k, v in expected.items()},
        "first_10_permuted": permuted[:10],
    }
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
