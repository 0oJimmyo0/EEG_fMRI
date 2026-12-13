"""Verify reusable full-cohort spectral/LaBraM and historical CBraMod features."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from guard import roles


def sha(path):
    return hashlib.file_digest(Path(path).open("rb"), "sha256").hexdigest()


def main():
    root = Path(".work/runs/primary-cohort-p0")
    manifest = json.loads((root / "manifest.json").read_text())
    split = json.loads(Path(".work/runs/neurobolt-round2/split.json").read_text())
    allowed = roles(split)
    scans = tuple([*split["train"], *split["dev"]])
    p0_sources = manifest["caches"]
    source_audit = json.loads(Path(".work/runs/stage-c-v1/audit.json").read_text())
    if set(source_audit["hashes"]) != set(scans):
        raise ValueError("LaBraM cache audit does not cover P0 cohort")

    upstream = json.loads(Path(".work/runs/stage-d-v1/upstream-extraction.json").read_text())
    expected_config = {"fs": 200, "history": 16, "layers": ["early", "intermediate", "late", "final"],
                       "hooks": {"early": 3, "intermediate": 6, "late": 9}, "amp": "fp16", "stage": "d-v1"}
    if upstream["mode"] != "upstream" or upstream["config"] != expected_config or set(upstream["runs"]) != set(scans):
        raise ValueError("Upstream spectral/LaBraM feature manifest mismatch")
    feature_counts = {"band": 0, "labram": 0, "cbramod_pretrained_reused": 0,
                      "cbramod_random_reused": 0, "cbramod_missing_train": 0}
    old_cbramod = json.loads(Path(".work/runs/unebolt-pilot/cbramod-upstream.json").read_text())
    cb_manifest = json.loads(Path(".work/runs/cbramod-pilot/manifest.json").read_text())
    old_random_fit = json.loads(Path(".work/runs/cbramod-pilot/random-calibration.json").read_text())
    old_random_dev = json.loads(Path(".work/runs/cbramod-pilot/random-development.json").read_text())
    if old_random_fit["seed"] != 12345 or old_random_dev["seed"] != 12345:
        raise ValueError("Random CBraMod seed differs from historical control")
    old_fit = tuple(cb_manifest["roles"]["calibration"])
    old_dev = tuple(cb_manifest["roles"]["development"])
    if set(old_fit) != set(old_random_fit["runs"]) or set(old_dev) != set(old_random_dev["runs"]):
        raise ValueError("Historical random features do not cover the original draw")
    if set(old_fit) | set(old_dev) != set(old_cbramod["runs"]):
        raise ValueError("Historical pretrained features do not cover the original draw")

    context_root = Path(".work/runs/neurobolt-round2/context")
    stage_d_root = Path(".work/runs/stage-d-v1/upstream")
    for scan in scans:
        role = "train" if scan in allowed["train"] else "dev"
        with np.load(context_root / f"{scan}.npz", allow_pickle=False) as ctx:
            frames, triggers = ctx["frames"], ctx["trigger_samples"]
        source_hash = source_audit["hashes"][scan]["context"]
        if p0_sources[scan]["context_sha256"] != sha(context_root / f"{scan}.npz"):
            raise ValueError("P0 source cache hash mismatch")
        entry = upstream["runs"][scan]
        path = stage_d_root / f"{scan}-pooled.npz"
        if entry["source"] != source_hash or sha(path) != entry["pooled"]:
            raise ValueError("Spectral/LaBraM cache provenance mismatch")
        with np.load(path, allow_pickle=False) as z:
            if not (np.array_equal(z["frames"], frames) and np.array_equal(z["trigger_samples"], triggers)):
                raise ValueError("Spectral/LaBraM frame or trigger mismatch")
            if z["spectral"].shape != (567, 26, 4, 5) or z["temporal"].shape != (567, 800):
                raise ValueError("Spectral/LaBraM feature dimensions mismatch")
            if not (np.isfinite(z["spectral"]).all() and np.isfinite(z["temporal"]).all()):
                raise ValueError("Nonfinite spectral/LaBraM features")
        feature_counts["band"] += 1
        feature_counts["labram"] += 1

        if scan in old_cbramod["runs"]:
            e = old_cbramod["runs"][scan]
            cb_path = Path(".work/runs/unebolt-pilot/cbramod-upstream") / f"{scan}.npz"
            if e["source"] != source_hash or sha(cb_path) != e["sha256"]:
                raise ValueError("Frozen pretrained CBraMod cache provenance mismatch")
            with np.load(cb_path, allow_pickle=False) as z:
                if not (np.array_equal(z["frames"], frames) and np.array_equal(z["triggers"], triggers)
                        and z["features"].shape == (567, 800) and np.isfinite(z["features"]).all()):
                    raise ValueError("Frozen pretrained CBraMod cache dimensions/alignment mismatch")
            feature_counts["cbramod_pretrained_reused"] += 1
        elif role == "train":
            feature_counts["cbramod_missing_train"] += 1
        else:
            raise ValueError("Development CBraMod feature unexpectedly missing")

        if scan in old_random_fit["runs"]:
            random_path = Path(".work/runs/cbramod-pilot/random-calibration") / f"{scan}.npz"
            e = old_random_fit["runs"][scan]
        elif scan in old_random_dev["runs"]:
            random_path = Path(".work/runs/cbramod-pilot/random-development") / f"{scan}.npz"
            e = old_random_dev["runs"][scan]
        else:
            e = None
        if e:
            if e["source"] != source_hash or sha(random_path) != e["sha256"]:
                raise ValueError("Frozen random CBraMod cache provenance mismatch")
            with np.load(random_path, allow_pickle=False) as z:
                if not (np.array_equal(z["frames"], frames) and np.array_equal(z["triggers"], triggers)
                        and z["features"].shape == (567, 800) and np.isfinite(z["features"]).all()):
                    raise ValueError("Frozen random CBraMod dimensions/alignment mismatch")
            feature_counts["cbramod_random_reused"] += 1
        elif role != "train":
            raise ValueError("Development random CBraMod features missing")
    if feature_counts != {"band": 21, "labram": 21, "cbramod_pretrained_reused": 10,
                          "cbramod_random_reused": 10, "cbramod_missing_train": 11}:
        raise ValueError("Unexpected reusable/missing feature coverage")
    out = root / "feature-reuse-verification.json"
    out.write_text(json.dumps(feature_counts, sort_keys=True, indent=2) + "\n")
    os.chmod(out, 0o600)
    print("Verified spectral and LaBraM caches for 21 scans; reused ten CBraMod cache rows and identified 11 missing training rows per encoder.")


if __name__ == "__main__":
    main()
