"""Validate source pairs and seal the Stage C cache configuration."""
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from scipy.signal import welch

from extract import RELEASE, digest, read_run, split_recordings
from protocol import allowed_scans, require_config

STAGE = Path(".work/runs/stage-c-v1")
ROUND2 = Path(".work/runs/neurobolt-round2")
CHANNELS = "FP1 FP2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T7 T8 P7 P8 FPZ FZ CZ PZ POZ OZ FT9 FT10 TP9 TP10".split()
SHAPES = {"tokens": (567, 16, 200), "band": (567, 130),
          "ctx4": (567, 16, 200), "ctx16": (567, 16, 200), "band4": (567, 520)}


def config():
    root = os.environ["LABRAM_ROOT"]
    return {
        "release": RELEASE, "sample_rate": 200, "tr": 2.1, "history_seconds": 16,
        "channel_order": CHANNELS, "roi_count": 64, "split_sha": digest(ROUND2 / "split.json"),
        "checkpoint_sha": digest(Path(os.environ["LABRAM_CHECKPOINT"])),
        "labram_revision": subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip(),
        "reference": "release-direct-no-added-filter-v1",
        "fold_seeds": [42, 43, 44],
        "packages": {p: importlib.metadata.version(p) for p in
                     ("torch", "numpy", "scipy", "pandas", "scikit-learn", "mne", "timm")},
    }


def audited():
    result = json.loads((STAGE / "audit.json").read_text())
    require_config(result["config"], config())
    return result


def cache(scan, folder, record):
    path = ROUND2 / folder / f"{scan}.npz"
    if record["hashes"][scan][folder] != digest(path):
        raise ValueError("Cache changed after audit")
    return np.load(path, allow_pickle=False)


def main():
    cfg = config()
    for field, pin in (("checkpoint_sha", "labram-checkpoint.sha256"), ("labram_revision", "labram-revision.txt")):
        if cfg[field] != (Path(".work/env") / pin).read_text().strip():
            raise ValueError("Backbone provenance changed")
    metadata = json.loads(Path(".work/data/neurobolt-release.json").read_text())
    split = json.loads((ROUND2 / "split.json").read_text())
    if metadata["sha"] != RELEASE or split != split_recordings(metadata):
        raise ValueError("Release or split changed")
    files = {f["rfilename"]: f for f in metadata["siblings"]}
    hashes, q95, above, roi_order = {}, [], [], None
    for scan in allowed_scans(split):
        _, samples, y, frames, qc = read_run(scan, Path(os.environ["NEUROBOLT_DATA"]), files, CHANNELS, split)
        if qc["channels"] != CHANNELS or (roi_order and roi_order != qc["roi_columns"]):
            raise ValueError("Channel or ROI order mismatch")
        roi_order = qc["roi_columns"]
        hashes[scan] = {}
        for folder, keys in (("cache", ("tokens", "band")), ("context", ("ctx4", "ctx16", "band4"))):
            path = ROUND2 / folder / f"{scan}.npz"
            with np.load(path, allow_pickle=False) as z:
                if (json.loads(z["qc"].item()) != qc or not np.array_equal(z["bold"], y)
                        or not np.array_equal(frames, z["frames"]) or not np.array_equal(samples, z["trigger_samples"])):
                    raise ValueError("Source and cache pairing mismatch")
                for key in keys:
                    x = z[key]
                    if x.shape != SHAPES[key] or not np.isfinite(x).all():
                        raise ValueError("Cache array mismatch")
            hashes[scan][folder] = digest(path)
        q95.extend(np.quantile(np.abs(y - y.mean(0)), .95, axis=0))
        f, p = welch(y, fs=1/2.1, nperseg=128, axis=0)
        above.extend(p[f>.155].sum(0) / p.sum(0))
    remainder = set(split["test"])
    for folder in ("cache", "context"):
        if remainder & {f.stem for f in (ROUND2 / folder).glob("*.npz")}:
            raise ValueError("Locked participant present in cache")
    stats = {"q95_median": float(np.median(q95)), "power_above_155_mHz_median": float(np.median(above))}
    STAGE.mkdir(parents=True, exist_ok=True)
    out = STAGE / "audit.json"
    tmp = out.with_suffix(".partial")
    tmp.write_text(json.dumps({"config": cfg, "hashes": hashes, "roi_order": roi_order, "stats": stats}, indent=2))
    tmp.replace(out)
    print(f"Verified {len(hashes)} runs and both caches against release source. {stats}", flush=True)


if __name__ == "__main__":
    main()
