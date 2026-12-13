Lmod has detected the following error: Unable to load module because of error
when evaluating modulefile:
     /panfs/accrepfs.vampire/accre/software/custom/StdEnvACCRE/2023.lua:
[string "add_property( "lmod", "sticky")..."]:35: attempt to call a nil value
(global 'check_vm')
     Please check the modulefile and especially if there is a line number
specified in the above message 
While processing the following module(s):
    Module fullname   Module Filename
    ---------------   ---------------
    StdEnvACCRE/2023  /panfs/accrepfs.vampire/accre/software/custom/StdEnvACCRE/2023.lua
"""Replay P0's Stage D temporal features with the pinned official LaBraM encoder.

This audit reads authorized EEG and feature-only Stage D archives. It never opens
the NeuroBOLT BOLD pickle or reads a BOLD array from a context archive.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import mne
import numpy as np
import torch

SOURCE_ROOT = Path(__file__).resolve().parents[2]
for _path in reversed((SOURCE_ROOT / "pilot/stage_c", SOURCE_ROOT / "pilot/stage_d", SOURCE_ROOT / "pilot")):
    sys.path.insert(0, str(_path))

import audit as stage_c_audit  # noqa: E402
from audit import CHANNELS  # noqa: E402
from extract import FS, HISTORY  # noqa: E402
from features import channel_time_tokens  # noqa: E402
from protocol import allowed_scans, frame_indices  # noqa: E402
from pilot.audit.f02_contract import require_f02_receipt  # noqa: E402
from pilot.audit.labram_parity import EXPECTED_CHECKPOINT, OFFICIAL_REVISION, source_channel_vocabulary  # noqa: E402
from pilot.stage_d import tokens as stage_d_tokens  # noqa: E402

ATOL = 1e-3
RTOL = 1e-3
RELEASE_SHA = "dcec0d2c7fb2e8902b54f5b0245e847667937ea4"
SPLIT_PATH = Path(".work/runs/neurobolt-round2/split.json")
RELEASE_METADATA_PATH = Path(".work/data/neurobolt-release.json")
P0_MANIFEST_PATH = Path(".work/runs/primary-cohort-p0/manifest.json")
STAGE_D_MANIFEST_PATH = Path(".work/runs/stage-d-v1/upstream-extraction.json")
STAGE_D_FEATURE_ROOT = Path(".work/runs/stage-d-v1/upstream")
OUTPUT_ROOT = Path(".work/runs/f02-labram-official-replay")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_eeg_checksums(scan: str, data_root: Path, files: dict, digest=sha256) -> tuple[Path, Path]:
    """Verify only publisher EEG files; deliberately never resolve an fMRI path."""
    if not isinstance(scan, str) or "-scan" not in scan:
        raise ValueError("Malformed authorized EEG scan key")
    keys = (f"EEG_set/{scan}_eeg.set", f"EEG_set/{scan}_eeg.fdt")
    paths = (data_root / "EEG" / f"{scan}_eeg.set", data_root / "EEG" / f"{scan}_eeg.fdt")
    for key, path in zip(keys, paths):
        if key not in files or digest(path) != files[key]["lfs"]["sha256"]:
            raise ValueError("NeuroBOLT EEG release checksum mismatch")
    return paths


def require_dataset_directory(path: Path) -> Path:
    """The approved release may live on its existing external read-only mount."""
    resolved = path.resolve()
    if not resolved.is_dir():
        raise ValueError("Configured NeuroBOLT release dataset directory is unavailable")
    return resolved


def verify_frame_alignment(actual_ends: np.ndarray, actual_frames: np.ndarray,
                           cached_ends: np.ndarray, cached_frames: np.ndarray) -> None:
    if (actual_ends.ndim != 1 or actual_frames.ndim != 1 or
            not np.array_equal(actual_ends, cached_ends) or
            not np.array_equal(actual_frames, cached_frames) or
            len(actual_ends) != 567 or len(actual_frames) != 567):
        raise ValueError("EEG trigger/frame alignment differs from P0's consumed feature rows")


def read_eeg_only(scan: str, data_root: Path, files: dict, split: dict,
                  cached_ends: np.ndarray, cached_frames: np.ndarray):
    authorized = set(allowed_scans(split, groups=("train", "dev")))
    if scan not in authorized:
        raise ValueError("F0.2 may read only training/development EEG")
    eeg_set, _ = verify_eeg_checksums(scan, data_root, files)
    raw = mne.io.read_raw_eeglab(eeg_set, preload=True, verbose="ERROR")
    names = [name.upper().rstrip("'") for name in raw.ch_names]
    picks = [i for i, name in enumerate(names) if name in set(CHANNELS)]
    channels = [names[i] for i in picks]
    if channels != list(CHANNELS):
        raise ValueError("EEG channel ordering differs from the verified Stage D montage")
    events, labels = mne.events_from_annotations(raw, verbose="ERROR")
    if "R149" not in labels:
        raise ValueError("Scanner trigger annotation R149 is missing")
    events = events[events[:, 2] == labels["R149"]]
    if raw.info["sfreq"] != FS:
        raw, events = raw.resample(FS, events=events, verbose="ERROR")
    all_ends = events[:, 0] - raw.first_samp
    frames = frame_indices(all_ends, raw.n_times, HISTORY * FS, round(2.1 * FS))
    ends = all_ends[frames]
    verify_frame_alignment(ends, frames, cached_ends, cached_frames)
    eeg = raw.get_data(picks=picks, units="uV").astype(np.float32)
    if not np.isfinite(eeg).all():
        raise ValueError("Nonfinite authorized EEG")
    return eeg, ends, frames, channels


def load_official_encoder(official_root: Path, checkpoint: Path, device: torch.device):
    remote = subprocess.check_output(["git", "-C", str(official_root), "remote", "get-url", "origin"], text=True).strip()
    revision = subprocess.check_output(["git", "-C", str(official_root), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(official_root), "status", "--porcelain"], text=True).strip()
    if "935963004/LaBraM" not in remote or revision != OFFICIAL_REVISION or dirty:
        raise ValueError("LaBraM model source is not the pristine pinned official checkout")
    if sha256(checkpoint) != EXPECTED_CHECKPOINT:
        raise ValueError("LaBraM checkpoint SHA-256 differs from the approved generic checkpoint")

    sys.path.insert(0, str(official_root.resolve()))
    from modeling_finetune import labram_base_patch200_200

    model = labram_base_patch200_200(num_classes=0, use_mean_pooling=False, init_values=0.1)
    with torch.serialization.safe_globals([
        argparse.Namespace,
        (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
        np.dtype,
        np.dtypes.Float64DType,
        np.dtypes.Float32DType,
    ]):
        loaded = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = loaded.get("model", loaded.get("module", loaded))
    if any(key.startswith("student.") for key in state):
        state = {key.removeprefix("student."): value for key, value in state.items()
                 if key.startswith("student.")}
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.missing_keys or any(
        not key.startswith(("head.", "lm_head.", "mask_token")) for key in incompatible.unexpected_keys
    ):
        raise ValueError(f"Official checkpoint mapping is incomplete: {incompatible}")
    model_state = model.state_dict()
    matched = sorted(set(model_state) & set(state))
    loaded_numel = 0
    fingerprint = hashlib.sha256()
    block_fingerprints = {}
    for key in matched:
        actual = model_state[key].detach().contiguous().cpu()
        expected = state[key].detach().contiguous().cpu()
        if not torch.equal(actual, expected):
            raise ValueError(f"Loaded official parameter differs from checkpoint tensor: {key}")
        raw = actual.view(torch.uint8).numpy().tobytes()
        tensor_hash = hashlib.sha256(raw).hexdigest()
        fingerprint.update(key.encode() + b"\0" + bytes.fromhex(tensor_hash))
        group = key.split(".", 2)[1] if key.startswith("blocks.") else key.split(".", 1)[0]
        block_fingerprints.setdefault(group, hashlib.sha256())
        block_fingerprints[group].update(key.encode() + b"\0" + bytes.fromhex(tensor_hash))
        loaded_numel += actual.numel()
    total_numel = sum(value.numel() for value in model_state.values())
    if loaded_numel != total_numel:
        raise ValueError(f"Loaded checkpoint covers {loaded_numel}/{total_numel} model values")
    vocabulary = source_channel_vocabulary(official_root / "utils.py")
    model.eval().requires_grad_(False).to(device)
    return model, vocabulary, {
        "repository": "https://github.com/935963004/LaBraM",
        "revision": revision,
        "readme_sha256": sha256(official_root / "README.md"),
        "checkpoint_sha256": sha256(checkpoint),
        "mapped_tensor_count": len(matched),
        "missing_tensor_count": len(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys),
        "loaded_numel": loaded_numel,
        "model_numel": total_numel,
        "parameter_coverage": loaded_numel / total_numel,
        "state_fingerprint_sha256": fingerprint.hexdigest(),
        "block_fingerprints_sha256": {name: value.hexdigest() for name, value in sorted(block_fingerprints.items())},
    }


def error_summary(actual: np.ndarray, reference: np.ndarray) -> dict:
    actual = np.asarray(actual, dtype=np.float32)
    reference = np.asarray(reference, dtype=np.float32)
    if actual.shape != reference.shape or not np.isfinite(actual).all() or not np.isfinite(reference).all():
        raise ValueError("Feature replay has invalid shape or nonfinite values")
    delta = actual.astype(np.float64) - reference.astype(np.float64)
    denominator = np.linalg.norm(reference.astype(np.float64))
    return {
        "shape": list(actual.shape),
        "max_absolute_error": float(np.max(np.abs(delta))),
        "rmse": float(np.sqrt(np.mean(delta ** 2))),
        "relative_l2_error": float(np.linalg.norm(delta) / denominator) if denominator else 0.0,
        "within_tolerance": bool(np.allclose(actual, reference, atol=ATOL, rtol=RTOL)),
    }


def replay_scan(scan: str, eeg: np.ndarray, ends: np.ndarray, frames: np.ndarray, model, vocabulary,
                reference_path: Path, output_path: Path) -> dict:
    picks = [0] + [vocabulary.index(channel) + 1 for channel in CHANNELS]
    filtered = mne.filter.filter_data(eeg.astype(np.float64), FS, 0.5, None, verbose="ERROR").astype(np.float32)
    temporal_batches = []
    for start in range(0, len(ends), 8):
        batch_ends = ends[start:start + 8]
        wave = stage_d_tokens.waveforms(filtered, batch_ends, "upstream")
        encoded = stage_d_tokens.forward(model, wave, picks, {})["final"]
        pooled = stage_d_tokens.pooling(stage_d_tokens.bins(encoded))["temporal"]
        if pooled.shape != (len(batch_ends), 800) or not np.isfinite(pooled).all():
            raise ValueError("Official LaBraM Stage D temporal pooling produced invalid features")
        temporal_batches.append(pooled.astype(np.float32, copy=False))
    actual = np.concatenate(temporal_batches, axis=0)
    with np.load(reference_path, allow_pickle=False) as archive:
        reference = archive["temporal"]
        cached_ends, cached_frames = archive["trigger_samples"], archive["frames"]
    verify_frame_alignment(ends, frames, cached_ends, cached_frames)
    scores = error_summary(actual, reference)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError("Refusing to overwrite F0.2 replay features")
    with output_path.open("wb") as stream:
        np.savez_compressed(stream, temporal=actual, trigger_samples=ends,
                            frames=frames, feature_sha256=hashlib.sha256(actual.tobytes()).hexdigest())
    return scores


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("smoke", "all"), required=True)
    parser.add_argument("--run-id", default="official-replay-v1")
    args = parser.parse_args(argv)

    data_root = Path(os.environ["EEGFMRI_DATA_ROOT"]).resolve()
    if Path.cwd().resolve() != data_root:
        raise RuntimeError("Run from the project data root so protected artifacts resolve correctly")
    if Path(stage_c_audit.__file__).resolve() != (SOURCE_ROOT / "pilot/stage_c/audit.py").resolve():
        raise RuntimeError("Stage D audit import resolved to the wrong module")
    require_f02_receipt(data_root=data_root, source_root=SOURCE_ROOT)

    official_root = data_root / "LaBraM"
    checkpoint = (official_root / "checkpoints/labram-base.pth").resolve()
    if data_root not in official_root.resolve().parents or data_root not in checkpoint.parents:
        raise RuntimeError("Official source and checkpoint must resolve inside the approved project storage")
    data_dir = require_dataset_directory(Path(os.environ["NEUROBOLT_DATA"]))

    if not re.fullmatch(r"[A-Za-z0-9._-]{1,80}", args.run_id):
        raise ValueError("Malformed F0.2 output namespace")
    run_dir = data_root / OUTPUT_ROOT / args.run_id / args.phase
    if run_dir.exists():
        raise FileExistsError("F0.2 run namespace already exists; choose a new run id")
    if args.phase == "all":
        smoke_path = data_root / OUTPUT_ROOT / args.run_id / "smoke" / "replay-private.json"
        if not smoke_path.is_file():
            raise RuntimeError("Full-cohort replay is gated on the authorized training-scan smoke")
        smoke = json.loads(smoke_path.read_text())
        if (smoke.get("status") != "PASS" or smoke.get("scan_count") != 1 or
                smoke.get("training_scan_count") != 1 or smoke.get("development_bold_values_read") is not False or
                smoke.get("locked_test_access") is not False or
                smoke.get("model", {}).get("checkpoint_sha256") != EXPECTED_CHECKPOINT):
            raise RuntimeError("Full-cohort replay is blocked by failed or stale smoke evidence")

    split = json.loads((data_root / SPLIT_PATH).read_text())
    train = allowed_scans(split, groups=("train",))
    authorized = allowed_scans(split, groups=("train", "dev"))
    scans = train[:1] if args.phase == "smoke" else authorized
    if (len(train), len(authorized), len(scans)) != (15, 21, 1 if args.phase == "smoke" else 21):
        raise RuntimeError("F0.2 scan scope differs from the approved 12/5 participant split")

    release = json.loads((data_root / RELEASE_METADATA_PATH).read_text())
    if release.get("sha") != RELEASE_SHA:
        raise RuntimeError("NeuroBOLT dataset release revision mismatch")
    files = {record["rfilename"]: record for record in release["siblings"]}
    p0_manifest = json.loads((data_root / P0_MANIFEST_PATH).read_text())
    stage_d_manifest = json.loads((data_root / STAGE_D_MANIFEST_PATH).read_text())
    if set(stage_d_manifest.get("runs", {})) != set(authorized):
        raise RuntimeError("Stage D feature registry does not contain exactly authorized train/development scans")
    for scan in scans:
        if (scan not in p0_manifest["caches"] or
                stage_d_manifest["runs"][scan]["source"] != p0_manifest["caches"][scan]["context_sha256"]):
            raise RuntimeError("Stage D feature source is not bound to the P0 authorized source manifest")
        reference_path = data_root / STAGE_D_FEATURE_ROOT / f"{scan}-pooled.npz"
        if sha256(reference_path) != stage_d_manifest["runs"][scan]["pooled"]:
            raise RuntimeError("P0-consumed Stage D feature checksum mismatch")

    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or "A6000" not in device_name:
        raise RuntimeError("F0.2 GPU replay requires exactly one allocated A6000")
    device = torch.device("cuda")
    model, vocabulary, model_record = load_official_encoder(official_root, checkpoint, device)

    run_dir.mkdir(parents=True, mode=0o700)
    mne.set_log_level("ERROR")
    rows = []
    try:
        for scan in scans:
            reference_path = data_root / STAGE_D_FEATURE_ROOT / f"{scan}-pooled.npz"
            with np.load(reference_path, allow_pickle=False) as archive:
                reference_frames = archive["frames"].copy()
                reference_ends = archive["trigger_samples"].copy()
            eeg, ends, frames, _ = read_eeg_only(scan, Path(os.environ["NEUROBOLT_DATA"]), files,
                                                 split, reference_ends, reference_frames)
            scores = replay_scan(scan, eeg, ends, frames, model, vocabulary, reference_path,
                                 run_dir / f"{scan}-labram-temporal.npz")
            rows.append({"scan": scan, **scores})
            print(f"verified={len(rows)}/{len(scans)} parity={scores['within_tolerance']}", flush=True)
    finally:
        del model
        torch.cuda.empty_cache()

    errors = [row["max_absolute_error"] for row in rows]
    report = {
        "schema": "f02-labram-replay-v1",
        "status": "PASS" if all(row["within_tolerance"] for row in rows) else "MISMATCH",
        "phase": args.phase,
        "scan_count": len(rows),
        "training_scan_count": len(rows) if args.phase == "smoke" else 15,
        "development_scan_count": 0 if args.phase == "smoke" else 6,
        "development_bold_values_read": False,
        "locked_test_access": False,
        "feature": "P0 Stage D pooled temporal LaBraM 800d only",
        "preprocessing": "release EEG; event-preserving resample to 200 Hz; 0.5 Hz high-pass; inclusive trigger endpoint epoch-centering; 8-window CUDA autocast; upstream Stage D channel/time pooling",
        "tolerance": {"atol": ATOL, "rtol": RTOL},
        "model": model_record,
        "runtime": {"torch": torch.__version__, "cuda": torch.version.cuda, "device": device_name},
        "max_absolute_error_across_scans": max(errors, default=0.0),
        "all_scans_within_tolerance": all(row["within_tolerance"] for row in rows),
        "scan_rows_private": rows,
    }
    report_path = run_dir / "replay-private.json"
    report_path.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    os.chmod(report_path, 0o600)
    print(json.dumps({key: value for key, value in report.items() if key != "scan_rows_private"}, sort_keys=True), flush=True)
    return 0 if report["status"] == "PASS" else 3


if __name__ == "__main__":
    raise SystemExit(main())
