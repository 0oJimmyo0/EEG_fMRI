"""Seal the P0 source/role manifest before decoding any signal file."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from guard import folds, roles

ROOT = Path(".work/runs/primary-cohort-p0")
RELEASE = Path(".work/data/neurobolt-release.json")
SPLIT = Path(".work/runs/neurobolt-round2/split.json")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    if ROOT.exists():
        raise FileExistsError("P0 namespace already exists; preserve prior artifacts")
    metadata = json.loads(RELEASE.read_text())
    split = json.loads(SPLIT.read_text())
    allowed = roles(split)
    if metadata.get("sha") != "dcec0d2c7fb2e8902b54f5b0245e847667937ea4":
        raise ValueError("Unexpected NeuroBOLT release")
    scans = [*split["train"], *split["dev"]]
    files = {x["rfilename"]: x for x in metadata["siblings"]}
    data_root = Path(os.environ["NEUROBOLT_DATA"])
    sources = {}
    for scan in scans:
        role = "train" if scan in allowed["train"] else "dev"
        if scan not in allowed[role]:
            raise ValueError("Scan outside the P0 role allowlist")
        mapping = {
            "eeg_set": (f"EEG_set/{scan}_eeg.set", data_root / "EEG" / f"{scan}_eeg.set"),
            "eeg_data": (f"EEG_set/{scan}_eeg.fdt", data_root / "EEG" / f"{scan}_eeg.fdt"),
            "bold": (f"fMRI_difumo64/{scan}_difumo64_roi.pkl", data_root / "fMRI_difumo" / f"{scan}_difumo64_roi.pkl"),
        }
        record = {"role": role}
        for kind, (release_path, local_path) in mapping.items():
            release_record = files[release_path]
            expected = release_record["lfs"]["sha256"]
            actual = sha(local_path)
            if actual != expected:
                raise ValueError("Publisher checksum mismatch")
            record[kind] = {"sha256": actual, "size_bytes": local_path.stat().st_size}
        sources[scan] = record

    cache_root = Path(".work/runs/neurobolt-round2")
    caches = {}
    for scan in scans:
        caches[scan] = {
            "context_sha256": sha(cache_root / "context" / f"{scan}.npz"),
            "labram_source_sha256": sha(cache_root / "cache" / f"{scan}.npz"),
        }
    folds_ = folds(split)
    environment = Path(".work/env/neurobolt-replication/bin/python")
    repo = Path("NeuroBOLT")
    upstream_files = [repo / "dataset_maker" / n for n in ("get_datasets.py", "preproc.py")]
    source_files = [Path(__file__), Path("pilot/p0/guard.py"), Path("pilot/p0/config.json"),
                    Path("pilot/extract.py"), Path("pilot/stage_c/audit.py"),
                    Path("pilot/neurobolt/verify_scaling.py"), *upstream_files]
    code = {str(path): sha(path) for path in source_files}
    payload = {
        "experiment": "ICME-P0-primary-cohort-baselines-v1",
        "release": metadata["sha"],
        "split_sha256": sha(SPLIT),
        "config_sha256": sha("pilot/p0/config.json"),
        "official_neurobolt_revision": subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip(),
        "roles": {key: list(value) for key, value in allowed.items() if key != "test"},
        "locked_test_scan_count": len(allowed["test"]),
        "folds": [{"train": list(a), "validation": list(b)} for a, b in folds_],
        "sources": sources,
        "caches": caches,
        "code_sha256": code,
        "python": subprocess.check_output([str(environment), "--version"], text=True).strip(),
        "prior_audit_sha256": sha(".work/runs/stage-c-v1/audit.json"),
        "prior_alignment_sha256": sha(".work/runs/neurobolt-scaling-12/scan-verification.json"),
        "budgets": {"gpu_hours_cap": 0.5, "gpu_purpose": "missing frozen features only"},
    }
    ROOT.mkdir(mode=0o700, parents=True)
    encoded = json.dumps(payload, sort_keys=True, indent=2) + "\n"
    path = ROOT / "manifest.json"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o400)
    with os.fdopen(fd, "w") as out:
        out.write(encoded)
    print("P0 manifest sealed: 15 training scans, 6 development scans, test excluded.")


if __name__ == "__main__":
    main()
