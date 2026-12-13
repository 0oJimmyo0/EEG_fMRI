"""Audit actual model-to-cache dispatch for every permitted training/dev scan."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from guard import roles, require_scans
from run_baselines import FEATURES, load_feature


ROOT = Path(".work/runs/primary-cohort-p0")
OUTPUT = ROOT / "correction-v2"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    consistency = json.loads((OUTPUT / "cbramod-consistency-private.json").read_text())
    if consistency["status"] != "passed" or consistency["development_bold_loaded"] or consistency["locked_test_access"]:
        raise ValueError("Official CBraMod historical feature replay did not pass")
    split = json.loads(Path(".work/runs/neurobolt-round2/split.json").read_text())
    allowed = roles(split)
    train = require_scans(split["train"], "train", allowed)
    dev = require_scans(split["dev"], "dev", allowed)
    manifest = json.loads((ROOT / "manifest.json").read_text())
    verification = json.loads((ROOT / "feature-verification.json").read_text())
    new_manifest = json.loads((ROOT / "cbramod-missing-retry1" / "manifest.json").read_text())
    historical_pre = json.loads(Path(".work/runs/unebolt-pilot/cbramod-upstream.json").read_text())["runs"]
    historical_rfit = json.loads(Path(".work/runs/cbramod-pilot/random-calibration.json").read_text())["runs"]
    historical_rdev = json.loads(Path(".work/runs/cbramod-pilot/random-development.json").read_text())["runs"]
    if new_manifest["pretrained_encoder_sha256"] != consistency["encoder_state_sha256"]["pretrained"]:
        raise ValueError("New pretrained encoder fingerprint mismatch")
    if new_manifest["random_encoder_sha256"] != consistency["encoder_state_sha256"]["random"]:
        raise ValueError("New random encoder fingerprint mismatch")

    records = {name: {} for name in FEATURES}
    family_paths = {"pretrained": set(), "random": set()}
    for role, scans in (("train", train), ("dev", dev)):
        for scan in scans:
            for name in FEATURES:
                values = load_feature(scan, name, verification)
                if name in ("frozen_cbramod_ridge", "random_cbramod_ridge"):
                    family = "pretrained" if name == "frozen_cbramod_ridge" else "random"
                    if scan in historical_pre and family == "pretrained":
                        path = Path(".work/runs/unebolt-pilot/cbramod-upstream") / f"{scan}.npz"
                        entry = historical_pre[scan]
                    elif scan in historical_rfit and family == "random":
                        path = Path(".work/runs/cbramod-pilot/random-calibration") / f"{scan}.npz"
                        entry = historical_rfit[scan]
                    elif scan in historical_rdev and family == "random":
                        path = Path(".work/runs/cbramod-pilot/random-development") / f"{scan}.npz"
                        entry = historical_rdev[scan]
                    else:
                        path = ROOT / "cbramod-missing-retry1" / f"{family}-{scan}.npz"
                        entry = new_manifest["records"][f"{family}:{scan}"]
                    source = entry.get("source_context_sha256", entry.get("source"))
                    if source != manifest["caches"][scan]["context_sha256"] or sha(path) != entry["sha256"]:
                        raise ValueError("CBraMod selected family has wrong source or checksum")
                    family_paths[family].add(str(path.resolve()))
                records[name][scan] = {"role": role, "dimensions": list(values.shape),
                                       "feature_sha256": hashlib.sha256(values.tobytes()).hexdigest()}
            pre = load_feature(scan, "frozen_cbramod_ridge", verification)
            rnd = load_feature(scan, "random_cbramod_ridge", verification)
            if np.array_equal(pre, rnd):
                raise ValueError("Pretrained and random representations are identical for an authorized scan")
    if family_paths["pretrained"] & family_paths["random"]:
        raise ValueError("Pretrained and random models share feature files")
    for name in FEATURES:
        if set(records[name]) != set(train) | set(dev):
            raise ValueError("Feature registry does not cover each authorized scan exactly once")
    if len(records["frozen_cbramod_ridge"]) != 21 or len(records["random_cbramod_ridge"]) != 21:
        raise ValueError("CBraMod feature families do not span all 21 permitted scans")
    result = {
        "status": "passed",
        "coverage": {"training_scans": len(train), "development_scans": len(dev),
                     "test_access": False},
        "model_scan_counts": {name: len(rows) for name, rows in records.items()},
        "cbramod_sources": {
            "historical_pretrained_scans": len(historical_pre),
            "historical_random_scans": len(historical_rfit) + len(historical_rdev),
            "new_pretrained_scans": sum(key.startswith("pretrained:") for key in verification["new_records"]),
            "new_random_scans": sum(key.startswith("random:") for key in verification["new_records"]),
            "pretrained_random_feature_file_overlap": 0,
            "pretrained_encoder_sha256": consistency["encoder_state_sha256"]["pretrained"],
            "random_encoder_sha256": consistency["encoder_state_sha256"]["random"],
            "official_revision": consistency["official_repository_revision"],
            "checkpoint_sha256": consistency["checkpoint_sha256"],
        },
        "feature_registry_sha256": sha("pilot/p0/feature_registry.py"),
        "historical_replay_sha256": sha(OUTPUT / "cbramod-consistency-private.json"),
        "development_bold_read": False,
        "locked_test_read": False,
    }
    path = OUTPUT / "feature-identity-v2-private.json"
    path.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    os.chmod(path, 0o600)
    print("Verified intended model feature family on all 15 training and 6 development scans; test untouched.")


if __name__ == "__main__":
    main()
