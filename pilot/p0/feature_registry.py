"""Model-specific cache dispatch; shared scan IDs never imply shared encoders."""
from pathlib import Path


def resolve_cbramod_feature(scan, name, pretrained, random_fit, random_dev, new,
                            pretrained_root, random_root, new_root):
    if name == "frozen_cbramod_ridge":
        model = "pretrained"
        candidates = ([(Path(pretrained_root) / f"{scan}.npz", pretrained[scan])]
                      if scan in pretrained else [])
    elif name == "random_cbramod_ridge":
        model = "random"
        candidates = []
        for folder, records in (("random-calibration", random_fit), ("random-development", random_dev)):
            if scan in records:
                candidates.append((Path(random_root) / folder / f"{scan}.npz", records[scan]))
    else:
        raise ValueError("Unknown CBraMod feature model")
    key = f"{model}:{scan}"
    if key in new:
        candidates.append((Path(new_root) / f"{model}-{scan}.npz", new[key]))
    if len(candidates) != 1:
        raise ValueError("Missing or ambiguous model-specific feature cache")
    path, entry = candidates[0]
    source = entry.get("source_context_sha256", entry.get("source"))
    if not source or not entry.get("sha256"):
        raise ValueError("Incomplete feature provenance")
    return path, {"source_context_sha256": source, "sha256": entry["sha256"]}
