"""Verify newly extracted CBraMod rows against sealed P0 source contexts."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from guard import roles


RUN = Path(".work/runs/primary-cohort-p0")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    manifest = json.loads((RUN / "manifest.json").read_text())
    split = json.loads(Path(".work/runs/neurobolt-round2/split.json").read_text())
    allowed = roles(split)
    source = manifest["caches"]
    output = RUN / "cbramod-missing-retry1"
    extraction = json.loads((output / "manifest.json").read_text())
    prior_pre = json.loads(Path(".work/runs/unebolt-pilot/cbramod-upstream.json").read_text())
    prior_rnd = json.loads(Path(".work/runs/cbramod-pilot/manifest.json").read_text())
    prior_fit = json.loads(Path(".work/runs/cbramod-pilot/random-calibration.json").read_text())
    prior_dev = json.loads(Path(".work/runs/cbramod-pilot/random-development.json").read_text())
    old_fit = set(prior_rnd["roles"]["calibration"])
    old_dev = set(prior_rnd["roles"]["development"])
    expected = set(split["train"]) - old_fit
    if len(expected) != 11 or expected & set(split["dev"]):
        raise ValueError("Unexpected missing scan set")
    if set(extraction["records"]) != {f"{model}:{scan}" for model in ("pretrained", "random") for scan in expected}:
        raise ValueError("New feature manifest is incomplete or includes unauthorized scans")
    if extraction["official_repository_revision"] != "b9e961003214326972c567eff390e75b0287e32a":
        raise ValueError("CBraMod source revision mismatch")
    if extraction["checkpoint_sha256"] != "0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178":
        raise ValueError("Checkpoint checksum mismatch")
    if extraction["random_seed"] != 12345:
        raise ValueError("Random initialization seed mismatch")

    records = {}
    context_root = Path(".work/runs/neurobolt-round2/context")
    for scan in sorted(expected):
        if scan not in allowed["train"] or source[scan]["context_sha256"] != sha(context_root / f"{scan}.npz"):
            raise ValueError("Unauthorized scan or source context checksum mismatch")
        with np.load(context_root / f"{scan}.npz", allow_pickle=False) as ctx:
            frames, triggers = ctx["frames"], ctx["trigger_samples"]
        for model in ("pretrained", "random"):
            key = f"{model}:{scan}"
            path = output / f"{model}-{scan}.npz"
            if sha(path) != extraction["records"][key]["sha256"] or extraction["records"][key]["source_context_sha256"] != source[scan]["context_sha256"]:
                raise ValueError("Feature file provenance/hash mismatch")
            with np.load(path, allow_pickle=False) as z:
                if not (np.array_equal(z["frames"], frames) and np.array_equal(z["triggers"], triggers)
                        and z["features"].shape == (567, 800) and np.isfinite(z["features"]).all()):
                    raise ValueError("Feature frame alignment, dimensions or values invalid")
                feature_hash = hashlib.sha256(z["features"].tobytes()).hexdigest()
            records[key] = {"sha256": extraction["records"][key]["sha256"],
                            "source_context_sha256": source[scan]["context_sha256"],
                            "feature_sha256": feature_hash}

    # Confirm all reused rows cover only the original authorized four-person draw and dev cohort.
    if set(prior_pre["runs"]) != old_fit | old_dev or set(prior_fit["runs"]) != old_fit or set(prior_dev["runs"]) != old_dev:
        raise ValueError("Historical CBraMod cache coverage mismatch")
    result = {"extraction": extraction, "new_records": records,
              "coverage": {"training_scans": len(split["train"]), "development_scans": len(split["dev"]),
                           "new_train_scans_per_encoder": len(expected), "locked_test_read": False}}
    destination = RUN / "feature-verification.json"
    destination.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    os.chmod(destination, 0o600)
    print("Verified both CBraMod encoders across all authorized train/dev scans; test remains inaccessible.")


if __name__ == "__main__":
    main()
