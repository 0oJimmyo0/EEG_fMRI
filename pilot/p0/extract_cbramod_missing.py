"""A6000 extraction of only missing, authorized 12-cohort CBraMod features."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from guard import require_scans, roles
from extract import RELEASE, digest, read_run
from extract_frozen import encode, epochs, preprocess
from models.cbramod import CBraMod


RUN = Path(".work/runs/primary-cohort-p0")
FEATURE_SEAL = RUN / "feature-code-seal-v2.json"
SEED = 12345
OFFICIAL_CBRAMOD = "b9e961003214326972c567eff390e75b0287e32a"
CHECKPOINT_SHA = "0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178"


def require_token_encoder(model):
    """Reject a regression wrapper: the shared pooling helper needs raw tokens."""
    if hasattr(model, "head") and hasattr(model, "backbone"):
        raise TypeError("Pass the official CBraMod encoder, not its regression wrapper")
    return model


def fingerprint(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def verify_seal():
    seal = json.loads(FEATURE_SEAL.read_text())
    for name, expected in seal["files_sha256"].items():
        if digest(Path(name)) != expected:
            raise ValueError("P0 feature-extraction code or configuration changed after sealing")


def main():
    if torch.cuda.device_count() != 1 or "A6000" not in torch.cuda.get_device_name(0):
        raise ValueError("Expected exactly one A6000")
    verify_seal()
    private = json.loads((RUN / "manifest.json").read_text())
    split = json.loads(Path(".work/runs/neurobolt-round2/split.json").read_text())
    allow = roles(split)
    train = require_scans(split["train"], "train", allow)
    dev = require_scans(split["dev"], "dev", allow)
    prior = json.loads(Path(".work/runs/cbramod-pilot/manifest.json").read_text())
    old_fit = set(prior["roles"]["calibration"])
    if not old_fit <= set(train) or set(prior["roles"]["development"]) != set(dev):
        raise ValueError("Historical CBraMod feature draw is not nested in P0")
    missing = tuple(s for s in train if s not in old_fit)
    if len(missing) != 11 or set(missing) & set(dev):
        raise ValueError("Unexpected or unauthorized missing-feature list")

    cbramod_root = Path(os.environ["CBRAMOD_ROOT"]).resolve()
    checkpoint = Path(os.environ["CBRAMOD_CHECKPOINT"]).resolve()
    revision = subprocess.check_output(["git", "-C", str(cbramod_root), "rev-parse", "HEAD"], text=True).strip()
    if revision != OFFICIAL_CBRAMOD or digest(checkpoint) != CHECKPOINT_SHA:
        raise ValueError("Official CBraMod source or checkpoint mismatch")
    if subprocess.call(["git", "-C", str(cbramod_root), "diff", "--quiet", "HEAD", "--", "models"]):
        raise ValueError("Upstream model source is modified")

    pretrained = require_token_encoder(CBraMod())
    loaded = pretrained.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    if loaded.missing_keys or loaded.unexpected_keys:
        raise ValueError("Incomplete official CBraMod checkpoint")
    pretrained.proj_out = torch.nn.Identity()
    pretrained = pretrained.cuda().eval()
    pretrained_hash = fingerprint(pretrained)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    random_model = require_token_encoder(CBraMod())
    random_model.proj_out = torch.nn.Identity()
    random_model = random_model.cuda().eval()
    random_hash = fingerprint(random_model)
    if pretrained_hash == random_hash:
        raise ValueError("Random and pretrained encoders are identical")
    for model in (pretrained, random_model):
        model.eval().requires_grad_(False)

    output = RUN / "cbramod-missing-retry1"
    output.mkdir(mode=0o700, exist_ok=False)
    metadata = json.loads(Path(".work/data/neurobolt-release.json").read_text())
    if metadata["sha"] != RELEASE:
        raise ValueError("Unexpected NeuroBOLT release")
    files = {f["rfilename"]: f for f in metadata["siblings"]}
    channels = prior["channels"]
    records = {}
    started = time.monotonic()
    for index, scan in enumerate(missing):
        require_scans([scan], "train", allow)
        eeg, ends, target, frames, qc = read_run(scan, Path(os.environ["NEUROBOLT_DATA"]),
                                                files, channels, split)
        expected = private["caches"][scan]
        source_context = Path(".work/runs/neurobolt-round2/context") / f"{scan}.npz"
        if digest(source_context) != expected["context_sha256"]:
            raise ValueError("Source context cache changed")
        with np.load(source_context, allow_pickle=False) as cached:
            if not (np.array_equal(frames, cached["frames"])
                    and np.array_equal(ends, cached["trigger_samples"])
                    and np.array_equal(target, cached["bold"])):
                raise ValueError("EEG, scanner trigger, release target and cache are misaligned")
        if qc["channels"] != channels or qc["roi_columns"] != prior["roi_order"]:
            raise ValueError("Channel or ROI ordering changed")
        signal = preprocess(eeg, "upstream")
        features = {"pretrained": [], "random": []}
        for start in range(0, len(ends), 16):
            wave = epochs(signal, ends[start:start + 16], "upstream")
            if wave.shape[1:] != (26, 3200) or not np.isfinite(wave).all():
                raise ValueError("Invalid encoder input window")
            features["pretrained"].append(encode(pretrained, wave, "cbramod", None))
            features["random"].append(encode(random_model, wave, "cbramod", None))
        features = {k: np.concatenate(v).astype(np.float32) for k, v in features.items()}
        if any(v.shape != (len(frames), 800) or not np.isfinite(v).all() for v in features.values()):
            raise ValueError("Invalid frozen CBraMod representation")
        for name, values in features.items():
            path = output / f"{name}-{scan}.npz"
            if path.exists():
                raise FileExistsError("Refusing to overwrite feature cache")
            temp = path.with_suffix(".partial")
            with temp.open("wb") as f:
                np.savez_compressed(f, frames=frames, triggers=ends, features=values)
            temp.replace(path)
            records[f"{name}:{scan}"] = {"sha256": digest(path), "source_context_sha256": expected["context_sha256"]}
        print(f"Processed {index + 1}/11 missing training scans", flush=True)

    if fingerprint(pretrained) != pretrained_hash or fingerprint(random_model) != random_hash:
        raise ValueError("Frozen encoder state changed during extraction")
    summary = {
        "official_repository_revision": revision,
        "checkpoint_sha256": digest(checkpoint),
        "pretrained_encoder_sha256": pretrained_hash,
        "random_encoder_sha256": random_hash,
        "random_seed": SEED,
        "input_preprocessing": "upstream 0.5-Hz high-pass; centered 16-second window; microvolts/100",
        "pooling": "mean channels; four ordered 4-second means; 800 dimensions",
        "records": records,
        "elapsed_seconds": time.monotonic() - started,
    }
    (output / "manifest.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + …16860 tokens truncated… "r2_train": 0.055824495035538726,
        "rmse": 0.9685452060826257,
        "roi_r": 0.2708302959235177,
        "target_variance": 0.9938195364491097
      },
      "reported_pearson_r": 0.2708,
      "scan_average": {
        "bias": -0.02862277361649268,
        "constant_prediction_rois": 0.0,
        "constant_target_rois": 0.0,
        "edge_mse": 0.20367001109316848,
        "edge_r": 0.2828819908099197,
        "mse": 0.9426531601619527,
        "prediction_variance": 0.17042062965086127,
        "r2_eval": 0.05410868583002471,
        "r2_train": 0.05424967910016162,
        "rmse": 0.9704466795777105,
        "roi_r": 0.2800525853644366,
        "target_variance": 0.9960285275294308
      }
    }
  },
  "tolerance": 0.0001
}
