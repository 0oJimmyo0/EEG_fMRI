#!/usr/bin/env python3
"""Generate the frozen CMJ-0A HMC 90/20/20/21 subject-disjoint partition manifest.

Uses official v1.1 RECORDS metadata, lexical canonical sorting, and
NumPy Generator(PCG64(2027)) without label/quality/performance stratification.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
from pathlib import Path

import numpy as np

EXPECTED_COUNTS = {"source_train": 90, "validation": 20, "dev_test": 20, "sealed_final_test": 21}
EXCLUSIONS = ["SN014", "SN064", "SN135"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_payload_sha256(payload: dict) -> str:
    blob = json.dumps({k: v for k, v in payload.items() if k != "payload_sha256"},
                      sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def build_manifest(records_path: Path, subjects_path: Path, frozen_utc: str) -> dict:
    records = [line.strip().replace("recordings/", "").replace(".edf", "")
               for line in records_path.read_text().splitlines() if line.strip()]
    if len(records) != 151 or len(set(records)) != 151:
        raise ValueError(f"official RECORDS must have 151 unique recordings; got {len(records)}/{len(set(records))}")
    if sorted(records) != sorted(set(records)):
        raise ValueError("records not unique")
    if any(x in records for x in EXCLUSIONS):
        raise ValueError("v1.1 removed recordings unexpectedly present")
    if sorted(records) != sorted(f"SN{i:03d}" for i in range(1, 155) if f"SN{i:03d}" not in EXCLUSIONS):
        raise ValueError("record IDs do not match official SN001..SN154 minus v1.1 exclusions")
    if not subjects_path.is_file():
        raise FileNotFoundError(subjects_path)
    subj_txt = subjects_path.read_text()
    if "85 M / 66 F" not in subj_txt or "Age 53.9 (15.4)" not in subj_txt:
        raise ValueError("official subject aggregate metadata does not match expected 85M/66F, 53.9(15.4)")
    sorted_ids = sorted(records)  # canonical lexicographic order
    rng = np.random.Generator(np.random.PCG64(2027))
    permuted = rng.permutation(np.array(sorted_ids))
    permuted = [str(x) for x in permuted.tolist()]
    if sorted(permuted) != sorted_ids or len(set(permuted)) != 151:
        raise ValueError("permutation is not exhaustive/unique")
    bounds = [("source_train", 0, 90), ("validation", 90, 110), ("dev_test", 110, 130), ("sealed_final_test", 130, 151)]
    partitions = {}
    for name, start, end in bounds:
        ids = permuted[start:end]
        if len(ids) != EXPECTED_COUNTS[name]:
            raise ValueError(f"{name} count mismatch")
        partitions[name] = {"count": len(ids), "subject_ids": ids}
    all_ids = [sid for p in partitions.values() for sid in p["subject_ids"]]
    if len(all_ids) != 151 or len(set(all_ids)) != 151 or set(all_ids) != set(sorted_ids):
        raise ValueError("partition membership not exhaustive/unique")
    payload = {
        "schema": "cmj0a-hmc-frozen-partition-manifest-v1",
        "stage": "CMJ-0A Task 2 (frozen before physiological acquisition)",
        "dataset": {
            "name": "Haaglanden Medisch Centrum sleep staging database",
            "version": "1.1",
            "doi": "10.13026/t79q-fr32",
            "official_url": "https://physionet.org/content/hmc-sleep-staging/1.1/",
            "license": "CC BY 4.0",
        },
        "source_metadata": {
            "records_path": str(records_path),
            "records_bytes": records_path.stat().st_size,
            "records_sha256": sha256_file(records_path),
            "subjects_info_path": str(subjects_path),
            "subjects_info_bytes": subjects_path.stat().st_size,
            "subjects_info_sha256": sha256_file(subjects_path),
            "record_count": 151,
            "v11_excluded_recording_ids": EXCLUSIONS,
        },
        "unique_participant_basis": (
            "Official v1.1 metadata page describes 151 whole-night PSG recordings and official "
            "subject-level aggregate Subjects_info_aggregated.txt reports 85 M / 66 F (sum 151) "
            "and mean age 53.9 (15.4); data are fully anonymized with SNXXX as the sole official "
            "recording/participant label. No secondary participant crosswalk is published. "
            "This official 1:1 subject-level aggregate and unique 151-record manifest are the basis "
            "for treating each eligible SNXXX as one independent anonymized participant."
        ),
        "partition_algorithm": {
            "canonical_order": "lexicographic ascending SNXXX strings",
            "rng": "numpy.random.Generator(numpy.random.PCG64(2027))",
            "seed": 2027,
            "permutation_call": "rng.permutation(np.array(sorted_subject_ids))",
            "numpy_version": np.__version__,
            "numpy_bit_generator": str(np.random.Generator(np.random.PCG64(2027)).bit_generator).split(" object")[0],
            "assignment": [
                {"partition": "source_train", "permutation_positions": [0, 90], "count": 90},
                {"partition": "validation", "permutation_positions": [90, 110], "count": 20},
                {"partition": "dev_test", "permutation_positions": [110, 130], "count": 20},
                {"partition": "sealed_final_test", "permutation_positions": [130, 151], "count": 21},
            ],
            "stratification": "none (no use of sleep-stage labels, performance, or recording quality)",
        },
        "subject_ids_sorted_canonical": sorted_ids,
        "partitions": partitions,
        "acquisition_scope": {
            "authorized_subject_count": 130,
            "authorized_partitions": ["source_train", "validation", "dev_test"],
            "authorized_file_count": 390,
            "file_suffixes_per_subject": [".edf", "_sleepscoring.edf", "_sleepscoring.txt"],
            "sealed_subject_count": 21,
            "sealed_partition": "sealed_final_test",
            "sealed_files_authorized": 0,
        },
        "freeze_status": "FROZEN_BEFORE_PHYSIOLOGICAL_ACQUISITION",
        "frozen_utc": frozen_utc,
    }
    payload["payload_sha256"] = canonical_payload_sha256(payload)
    return payload


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default="/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0a/refs/cmj0p/hmc_metadata/RECORDS")
    ap.add_argument("--subjects-info", default="/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0a/refs/cmj0p/hmc_metadata/Subjects_info_aggregated.txt")
    ap.add_argument("--output", required=True)
    ap.add_argument("--private-output", default=None)
    ap.add_argument("--frozen-utc", default=None)
    args = ap.parse_args()
    frozen_utc = args.frozen_utc or datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest = build_manifest(Path(args.records), Path(args.subjects_info), frozen_utc)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    if args.private_output:
        private = Path(args.private_output)
        private.parent.mkdir(parents=True, exist_ok=True)
        private.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({
        "output": str(out),
        "bytes": out.stat().st_size,
        "sha256": sha256_file(out),
        "payload_sha256": manifest["payload_sha256"],
        "numpy_version": np.__version__,
        "counts": {k: v["count"] for k, v in manifest["partitions"].items()},
        "first_10_permuted": manifest["partitions"]["source_train"]["subject_ids"][:10],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
