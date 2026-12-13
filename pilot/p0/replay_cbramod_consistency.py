"""Replay historical CBraMod cache rows with one official encoder per family."""

import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import time

import mne
import numpy as np
import torch

from extract import RELEASE, digest
from extract_frozen import encode, epochs, preprocess
from guard import require_scans, roles
from models.cbramod import CBraMod
from protocol import frame_indices


ROOT = Path(".work/runs/primary-cohort-p0")
OUTPUT = ROOT / "correction-v2"
SEAL = OUTPUT / "baseline-code-seal-v4.json"
SEED = 12345
OFFICIAL_REVISION = "b9e961003214326972c567eff390e75b0287e32a"
CHECKPOINT_SHA = "0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178"
ATOL = 2e-5
RTOL = 2e-4


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def verify_seal():
    seal = json.loads(SEAL.read_text())
    for filename, expected in seal["files_sha256"].items():
        if sha(filename) != expected:
            raise ValueError("Correction-v2 code/configuration changed after sealing")


def read_eeg_only(scan, role, split, allowed, release_files, p0_manifest, data_root, channels):
    require_scans([scan], role, allowed)
    record = p0_manifest["sources"][scan]
    set_path = data_root / "EEG" / f"{scan}_eeg.set"
    fdt_path = data_root / "EEG" / f"{scan}_eeg.fdt"
    if sha(set_path) != record["eeg_set"]["sha256"] or sha(fdt_path) != record["eeg_data"]["sha256"]:
        raise ValueError("Historical replay EEG checksum differs from sealed P0 source")
    if sha(set_path) != release_files[f"EEG_set/{scan}_eeg.set"]["lfs"]["sha256"]:
        raise ValueError("Publisher EEG-set checksum mismatch")
    if sha(fdt_path) != release_files[f"EEG_set/{scan}_eeg.fdt"]["lfs"]["sha256"]:
        raise ValueError("Publisher EEG-data checksum mismatch")
    raw = mne.io.read_raw_eeglab(set_path, preload=True, verbose="ERROR")
    names = [name.upper().rstrip("'") for name in raw.ch_names]
    picks = [i for i, name in enumerate(names) if name in channels]
    picked_names = [names[i] for i in picks]
    if picked_names != channels or len(set(picked_names)) != 26:
        raise ValueError("EEG channel order differs from the P0 protocol")
    events, labels = mne.events_from_annotations(raw, verbose="ERROR")
    if "R149" not in labels:
        raise ValueError("Scanner trigger annotation is missing")
    events = events[events[:, 2] == labels["R149"]]
    if raw.info["sfreq"] != 200:
        raw, events = raw.resample(200, events=events, verbose="ERROR")
    ends = events[:, 0] - raw.first_samp
    eeg = raw.get_data(picks=picks, units="uV").astype(np.float32)
    frames = frame_indices(ends, eeg.shape[1], 16 * 200, 2.1 * 200)
    ends = ends[frames]
    if eeg.shape[0] != 26 or len(frames) != 567 or not np.isfinite(eeg).all():
        raise ValueError("Invalid authorized EEG source or usable frame count")
    context = ROOT.parent / "neurobolt-round2" / "context" / f"{scan}.npz"
    if sha(context) != p0_manifest["caches"][scan]["context_sha256"]:
        raise ValueError("P0 source context changed")
    with np.load(context, allow_pickle=False) as archive:
        if not (np.array_equal(frames, archive["frames"])
                and np.array_equal(ends, archive["trigger_samples"])):
            raise ValueError("Replayed EEG trigger rows do not match sealed source context")
    return eeg, ends


def main():
    if torch.cuda.device_count() != 1 or "A6000" not in torch.cuda.get_device_name(0):
        raise ValueError("Expected exactly one A6000")
    verify_seal()
    if not OUTPUT.is_dir():
        raise FileNotFoundError("Create the private correction-v2 namespace before replay")
    meta = json.loads(Path(".work/data/neurobolt-release.json").read_text())
    if meta["sha"] != RELEASE:
        raise ValueError("Unexpected NeuroBOLT release")
    split = json.loads(Path(".work/runs/neurobolt-round2/split.json").read_text())
    allowed = roles(split)
    p0 = json.loads((ROOT / "manifest.json").read_text())
    prior = json.loads(Path(".work/runs/cbramod-pilot/manifest.json").read_text())
    prior_pre = json.loads(Path(".work/runs/unebolt-pilot/cbramod-upstream.json").read_text())
    random_fit = json.loads(Path(".work/runs/cbramod-pilot/random-calibration.json").read_text())
    random_dev = json.loads(Path(".work/runs/cbramod-pilot/random-development.json").read_text())
    old_train = require_scans(prior["roles"]["calibration"], "train", allowed)
    old_dev = require_scans(prior["roles"]["development"], "dev", allowed)
    if set(prior_pre["runs"]) != set(old_train) | set(old_dev):
        raise ValueError("Historical pretrained cache scan membership differs")
    if set(random_fit["runs"]) != set(old_train) or set(random_dev["runs"]) != set(old_dev):
        raise ValueError("Historical random cache scan membership differs")
    if random_fit["seed"] != SEED or random_dev["seed"] != SEED:
        raise ValueError("Historical random seed metadata mismatch")

    root = Path(os.environ["CBRAMOD_ROOT"]).resolve()
    checkpoint = Path(os.environ["CBRAMOD_CHECKPOINT"]).resolve()
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if revision != OFFICIAL_REVISION or sha(checkpoint) != CHECKPOINT_SHA:
        raise ValueError("Official source revision/checkpoint hash mismatch")
    if subprocess.call(["git", "-C", str(root), "diff", "--quiet", "HEAD", "--", "models"]):
        raise ValueError("Official CBraMod architecture source is modified")
    source_file = Path(inspect.getfile(CBraMod)).resolve()
    if root not in source_file.parents:
        raise ValueError("CBraMod import did not resolve inside the official checkout")

    pre = CBraMod()
    loaded = pre.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    if loaded.missing_keys or loaded.unexpected_keys:
        raise ValueError("Pretrained state dict was not completely loaded")
    pre.proj_out = torch.nn.Identity()
    pre = pre.cuda().eval().requires_grad_(False)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    rnd = CBraMod()
    rnd.proj_out = torch.nn.Identity()
    rnd = rnd.cuda().eval().requires_grad_(False)
    hashes = {"pretrained": fingerprint(pre), "random": fingerprint(rnd)}
    new_manifest = json.loads((ROOT / "cbramod-missing-retry1" / "manifest.json").read_text())
    if hashes["pretrained"] != new_manifest["pretrained_encoder_sha256"] or hashes["random"] != new_manifest["random_encoder_sha256"]:
        raise ValueError("Recreated official encoder weights differ from new-cache fingerprints")
    if len(set(hashes.values())) != 2:
        raise ValueError("Pretrained and random encoder weights are identical")

    files = {f["rfilename"]: f for f in meta["siblings"]}
    data_root = Path(os.environ["NEUROBOLT_DATA"])
    channels = prior["channels"]
    max_abs = {"pretrained": 0., "random": 0.}
    max_rel_norm = {"pretrained": 0., "random": 0.}
    replay_rows = {"pretrained": 0, "random": 0}
    scan_errors = {"pretrained": {}, "random": {}}
    started = time.monotonic()
    prior_pre_root = Path(".work/runs/unebolt-pilot/cbramod-upstream")
    prior_random_roots = {
        "fit": Path(".work/runs/cbramod-pilot/random-calibration"),
        "dev": Path(".work/runs/cbramod-pilot/random-development"),
    }
    new_root = ROOT / "cbramod-missing-retry1"
    for role, scans in (("train", tuple(split["train"])), ("dev", tuple(split["dev"]))):
        for scan in scans:
            eeg, ends = read_eeg_only(scan, role, split, allowed, files, p0, data_root, channels)
            eeg = preprocess(eeg, "upstream")
            outputs = {"pretrained": [], "random": []}
            for start in range(0, len(ends), 16):
                wave = epochs(eeg, ends[start:start + 16], "upstream")
                if wave.shape[1:] != (26, 3200):
                    raise ValueError("CBraMod replay window shape mismatch")
                outputs["pretrained"].append(encode(pre, wave, "cbramod", None))
                outputs["random"].append(encode(rnd, wave, "cbramod", None))
            for model in ("pretrained", "random"):
                replay = np.concatenate(outputs[model]).astype(np.float32)
                if model == "pretrained" and scan in prior_pre["runs"]:
                    cache_path = prior_pre_root / f"{scan}.npz"
                    entry = prior_pre["runs"][scan]
                    source = entry["source"]
                    origin = "historical"
                elif model == "random" and scan in random_fit["runs"]:
                    cache_path = prior_random_roots["fit"] / f"{scan}.npz"
                    entry = random_fit["runs"][scan]
                    source = entry["source"]
                    origin = "historical"
                elif model == "random" and scan in random_dev["runs"]:
                    cache_path = prior_random_roots["dev"] / f"{scan}.npz"
                    entry = random_dev["runs"][scan]
                    source = entry["source"]
                    origin = "historical"
                else:
                    cache_path = new_root / f"{model}-{scan}.npz"
                    entry = new_manifest["records"][f"{model}:{scan}"]
                    source = entry["source_context_sha256"]
                    origin = "new-official"
                if source != p0["caches"][scan]["context_sha256"] or digest(cache_path) != entry["sha256"]:
                    raise ValueError("CBraMod cache source checksum or file checksum mismatch")
                context = Path(".work/runs/neurobolt-round2/context") / f"{scan}.npz"
                with np.load(context, allow_pickle=False) as ctx, np.load(cache_path, allow_pickle=False) as archive:
                    if (not np.array_equal(archive["frames"], ctx["frames"])
                            or not np.array_equal(archive["triggers"], ctx["trigger_samples"])):
                        raise ValueError("CBraMod cache frame/trigger alignment mismatch")
                    cached = archive["features"].astype(np.float32, copy=False)
                if cached.shape != (567, 800) or replay.shape != cached.shape or not np.isfinite(cached).all():
                    raise ValueError("CBraMod cache shape or values invalid")
                difference = replay.astype(np.float64) - cached.astype(np.float64)
                abs_error = float(np.max(np.abs(difference)))
                rel_norm = float(np.linalg.norm(difference) / max(np.linalg.norm(cached), 1e-12))
                max_abs[model] = max(max_abs[model], abs_error)
                max_rel_norm[model] = max(max_rel_norm[model], rel_norm)
                scan_errors[model][scan] = {"source_family": origin, "max_abs": abs_error,
                                            "relative_l2": rel_norm}
                if not np.allclose(replay, cached, atol=ATOL, rtol=RTOL):
                    raise ValueError(f"Official {model} encoder replay differs from cache: {scan}, max_abs={abs_error:.4g}, rel={rel_norm:.4g}")
                replay_rows[model] += len(replay)
                print(f"Verified {origin} {model} {role} scan {scan}: max_abs={abs_error:.3g}, rel_norm={rel_norm:.3g}", flush=True)

    result = {
        "status": "passed",
        "official_repository_revision": revision,
        "official_model_source": str(source_file.relative_to(root)),
        "checkpoint_sha256": sha(checkpoint),
        "encoder_state_sha256": hashes,
        "historical_source_repository_revision": prior_pre["source"]["revision"],
        "historical_random_seed": SEED,
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "device": torch.cuda.get_device_name(0),
        "autocast": "CUDA default fp16; output cast float32 before four-bin pooling",
        "batch_size": 16,
        "preprocessing": "official NeuroBOLT upstream .5 Hz high-pass; epoch-centered 16 s; µV/100 in encoder",
        "pooling": "mean 26 channels; four chronological 4 s means; flattened 800 dimensions",
        "rows_replayed_per_encoder": replay_rows,
        "scans_verified_per_encoder": {model: len(rows) for model, rows in scan_errors.items()},
        "historical_scans_per_encoder": {model: sum(row["source_family"] == "historical" for row in rows.values())
                                         for model, rows in scan_errors.items()},
        "new_official_scans_per_encoder": {model: sum(row["source_family"] == "new-official" for row in rows.values())
                                           for model, rows in scan_errors.items()},
        "tolerance": {"atol": ATOL, "rtol": RTOL},
        "max_absolute_error": max_abs,
        "max_relative_l2_error": max_rel_norm,
        "scan_error_summary": scan_errors,
        "elapsed_seconds": time.monotonic() - started,
        "development_bold_loaded": False,
        "locked_test_access": False,
    }
    out = OUTPUT / "cbramod-consistency-private.json"
    out.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    os.chmod(out, 0o600)
    print("All historical pretrained and random CBraMod caches match the single official encoder states.", flush=True)


if __name__ == "__main__":
    main()
