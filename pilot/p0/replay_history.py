"""Independent replay of the registered four-participant release-direct results."""

import json
from pathlib import Path

import numpy as np

from guard import require_scans, roles
from metrics import aggregate, complete_scan


EXPECTED_R = {
    "band_power_ridge": .2537,
    "frozen_labram_ridge": .2351,
    "frozen_cbramod_ridge": .2692,
    "random_cbramod_ridge": .2372,
    "unebolt": .2708,
}
TOLERANCE = .0001


def target(scan, manifest):
    path = Path(".work/runs/neurobolt-round2/context") / f"{scan}.npz"
    expected = manifest["caches"][scan]["context_sha256"]
    import hashlib
    actual = hashlib.file_digest(path.open("rb"), "sha256").hexdigest()
    if actual != expected:
        raise ValueError("Target cache hash mismatch")
    with np.load(path, allow_pickle=False) as z:
        if z["bold"].shape != (567, 64):
            raise ValueError("Target axis mismatch")
        return z["bold"].astype(np.float64)


def prediction(path, scans):
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != set(scans):
            raise ValueError("Prediction scan membership mismatch")
        values = {s: z[s].astype(np.float64) for s in scans}
    if any(value.shape != (567, 64) or not np.isfinite(value).all() for value in values.values()):
        raise ValueError("Invalid prediction tensor")
    return values


def main():
    root = Path(".work/runs/primary-cohort-p0")
    manifest = json.loads((root / "manifest.json").read_text())
    split = json.loads(Path(".work/runs/neurobolt-round2/split.json").read_text())
    allowed = roles(split)
    dev = require_scans(split["dev"], "dev", allowed)
    train4 = json.loads(Path(".work/runs/unebolt-pilot/manifest.json").read_text())["draw"]
    require_scans(train4, "train", allowed)
    targets = {s: target(s, manifest) for s in dev}
    train_targets = [target(s, manifest) for s in train4]
    train_mean = np.concatenate(train_targets).mean(0)
    base = Path(".work/runs/unebolt-pilot")
    sources = {
        "band_power_ridge": base / "release-band_power-mse-predictions.npz",
        "frozen_labram_ridge": base / "release-frozen_labram-mse-predictions.npz",
        "frozen_cbramod_ridge": base / "release-frozen_cbramod-mse-predictions.npz",
        "unebolt": base / "release-unebolt-predictions.npz",
        "random_cbramod_ridge": Path(".work/runs/cbramod-pilot/random-predictions.npz"),
    }
    output = {}
    public = {}
    for name, path in sources.items():
        pred = prediction(path, dev)
        scans = {s: complete_scan(pred[s], targets[s], train_mean) for s in dev}
        result = aggregate(dev, scans)
        delta = abs(result["participant_average"]["roi_r"] - EXPECTED_R[name])
        if delta > TOLERANCE:
            raise ValueError(f"Historical replay mismatch for {name}: {delta:.8g}")
        output[name] = result
        public[name] = {
            "participant_average": result["participant_average"],
            "scan_average": result["scan_average"],
            "reported_pearson_r": EXPECTED_R[name],
            "absolute_replay_difference": delta,
        }
        print(name, result["participant_average"]["roi_r"], "delta", delta, flush=True)
    (root / "history-replay-private.json").write_text(json.dumps(output, sort_keys=True, indent=2) + "\n")
    out = Path("pilot/p0/results/historical-replay.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".partial")
    tmp.write_text(json.dumps({"tolerance": TOLERANCE, "metric": "participant-macro ROI Pearson r",
                               "models": public}, sort_keys=True, indent=2) + "\n")
    tmp.replace(out)
    print("All four-participant historical predictions replayed within tolerance.")


if __name__ == "__main__":
    main()
