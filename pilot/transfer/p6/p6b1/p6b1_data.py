"""Fail-closed EEG-only authorized-scan loader for P6-B1 smoke/readout.

Reuses exact P6-A1 historical preprocessing primitives wherever applicable:
release 250 Hz -> event-preserving 200 Hz R149 resampling, inclusive 3201-sample
epoch mean-centering retaining [t-3200,t), support rows 33..533 inclusive,
19/26-channel contracts. Extraction paths never import target loading code.
"""
from __future__ import annotations

import os
import secrets
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from p6b1_common import (
    CHANNELS_19,
    CHANNELS_26,
    CHANNEL_SOURCE_NAMES_19,
    FRAMES_PER_SCAN,
    FS_HZ,
    P6B1Error,
    P6A1_DIR,
    SEED_SOURCE_HZ,
    SUPPORT,
    SUPPORT_COUNT,
    SUPPORT_START,
    SUPPORT_STOP,
    TR_SAMPLES,
    WINDOW_SAMPLES,
)

# Reuse P6-A1's exact preprocessing primitives (pure array functions; no allowlist check inside).
import sys as _sys

if str(P6A1_DIR) not in _sys.path:
    _sys.path.insert(0, str(P6A1_DIR))
from p6a1_data import (  # noqa: E402
    DataContractError,
    band_power_from_waves,
    centered_windows,
    highpass_release_full_record,
)


def release_centered_waveforms(eeg_200_unfiltered: np.ndarray, ends: Any) -> np.ndarray:
    return centered_windows(highpass_release_full_record(eeg_200_unfiltered), ends)


def data_root_from_env() -> Path:
    value = os.environ.get("NEUROBOLT_DATA")
    if not value:
        raise P6B1Error("NEUROBOLT_DATA environment variable is required")
    root = Path(value)
    if not root.is_dir():
        raise P6B1Error("configured NEUROBOLT_DATA directory unavailable")
    return root.resolve()


def _safe_under(root: Path, rel: Path, label: str) -> Path:
    root = root.resolve()
    rel = Path(rel)
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        raise P6B1Error(f"{label} relative path rejected")
    cursor = root
    for part in rel.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise P6B1Error(f"{label} symlinked path rejected")
    if not cursor.is_file():
        raise P6B1Error(f"{label} source file missing")
    resolved = cursor.resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise P6B1Error(f"{label} path escapes approved data root")
    return resolved


def _files_from_metadata(metadata: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    files: dict[str, dict[str, Any]] = {}
    for row in metadata.get("siblings", []):
        if not isinstance(row, dict) or not isinstance(row.get("rfilename"), str):
            raise P6B1Error("release metadata sibling malformed")
        name = row["rfilename"]
        if name in files or Path(name).is_absolute() or ".." in Path(name).parts:
            raise P6B1Error("duplicate or unsafe release metadata sibling")
        lfs = row.get("lfs")
        if not isinstance(lfs, dict) or not isinstance(lfs.get("sha256"), str) or len(lfs["sha256"]) != 64:
            raise P6B1Error("release metadata LFS SHA-256 missing")
        size = int(row.get("size", lfs.get("size", -1)))
        if size < 0:
            raise P6B1Error("release metadata LFS size malformed")
        files[name] = row
    return files


def resolve_eeg_source_paths(
    scan_id: str, files: Mapping[str, Mapping[str, Any]], data_root: Path, *, allowed_scans: set[str]
) -> dict[str, dict[str, Any]]:
    scan_id = str(scan_id)
    if scan_id not in allowed_scans:
        raise PermissionError("scan is not in the predeclared authorized extraction scan allowlist")
    keys = {
        "eeg_set": f"EEG_set/{scan_id}_eeg.set",
        "eeg_fdt": f"EEG_set/{scan_id}_eeg.fdt",
    }
    out: dict[str, dict[str, Any]] = {}
    for name, key in keys.items():
        if key not in files:
            raise P6B1Error(f"release metadata missing {name} entry")
        suffix = ".set" if name == "eeg_set" else ".fdt"
        path = _safe_under(data_root, Path("EEG") / f"{scan_id}_eeg{suffix}", name)
        lfs = files[key]["lfs"]
        out[name] = {
            "virtual_key": key,
            "path": path,
            "expected_sha256": lfs["sha256"],
            "expected_bytes": int(files[key].get("size", lfs.get("size", -1))),
        }
    return out


def verify_eeg_source_checksums(
    scan_id: str, files: Mapping[str, Mapping[str, Any]], data_root: Path, *, allowed_scans: set[str]
) -> dict[str, Any]:
    paths = resolve_eeg_source_paths(scan_id, files, data_root, allowed_scans=allowed_scans)
    checks: dict[str, str] = {}
    for name, info in paths.items():
        actual = sha_secret_file(info["path"])
        if actual != info["expected_sha256"]:
            raise P6B1Error(f"{name} source SHA-256 mismatch before decode")
        if info["path"].stat().st_size != info["expected_bytes"]:
            raise P6B1Error(f"{name} source size mismatch before decode")
        checks[name] = actual
    return {"paths": paths, "checksums": checks}


def sha_secret_file(path: str | Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_raw_eeg_only(
    scan_id: str,
    *,
    release_metadata: Mapping[str, Any],
    data_root: Path | None = None,
    allowed_scans: set[str],
    channels: str = "19",
) -> dict[str, Any]:
    """Decode an authorized training-role EEGLAB release object and verify timing/channels.

    Returns unfiltered 200-Hz microvolt EEG (float32) plus exact trigger/window
    metadata for 567 frames. Never resolves or opens target files.
    """
    import mne

    scan_id = str(scan_id)
    if scan_id not in allowed_scans:
        raise PermissionError("scan is not in predeclared extraction scan allowlist")
    root = data_root_from_env() if data_root is None else Path(data_root).resolve()
    files = _files_from_metadata(release_metadata)
    verified = verify_eeg_source_checksums(scan_id, files, root, allowed_scans=allowed_scans)
    raw = mne.io.read_raw_eeglab(
        str(verified["paths"]["eeg_set"]["path"]), preload=True, verbose="ERROR"
    )
    if not np.isclose(float(raw.info["sfreq"]), SEED_SOURCE_HZ, rtol=0, atol=1e-9):
        raise P6B1Error("source sampling rate does not equal 250 Hz")
    names = [str(name).upper().rstrip("'") for name in raw.ch_names]
    if len(names) != len(set(names)):
        raise P6B1Error("duplicate channel names in source EEGLAB object")
    if channels == "19":
        desired = tuple(CHANNEL_SOURCE_NAMES_19)
        canonical = CHANNELS_19
    elif channels == "26":
        desired = tuple(CHANNELS_26)
        canonical = CHANNELS_26
    else:
        raise P6B1Error("channels must be '19' or '26'")
    missing = [name for name in desired if name not in names]
    if missing:
        raise P6B1Error(f"required channels missing from source object: {missing}")
    picks = [names.index(name) for name in desired]
    source_eeg = raw.get_data(picks=picks, units="uV").astype(np.float32)
    if source_eeg.shape[0] != len(desired) or not np.isfinite(source_eeg).all():
        raise P6B1Error("source EEG nonfinite or wrong channel count before resample")
    events, labels = mne.events_from_annotations(raw, verbose="ERROR")
    if "R149" not in labels:
        raise P6B1Error("R149 scanner trigger annotation missing")
    events = events[events[:, 2] == labels["R149"]]
    if len(events) < 2:
        raise P6B1Error("insufficient R149 scanner triggers")
    raw_resampled, events_resampled = raw.resample(FS_HZ, events=events, verbose="ERROR")
    trigger_samples = np.asarray(events_resampled[:, 0], dtype=np.int64) - int(raw_resampled.first_samp)
    if len(trigger_samples) < 2 or not np.allclose(np.diff(trigger_samples), TR_SAMPLES, atol=2, rtol=0):
        raise P6B1Error("trigger spacing violates 420 +/- 2 samples")
    eeg = raw_resampled.get_data(picks=picks, units="uV").astype(np.float32)
    if eeg.shape[0] != len(desired) or not np.isfinite(eeg).all():
        raise P6B1Error("source EEG nonfinite or wrong channel count")
    frames = np.flatnonzero((trigger_samples >= WINDOW_SAMPLES) & (trigger_samples <= eeg.shape[1])).astype(np.int64)
    if len(frames) != FRAMES_PER_SCAN:
        raise P6B1Error(f"valid frame count {len(frames)} differs from required {FRAMES_PER_SCAN}")
    if np.any(np.diff(frames) != 1):
        raise P6B1Error("valid frame indices not contiguous")
    triggers = trigger_samples[frames].astype(np.int64)
    if not np.allclose(np.diff(triggers), TR_SAMPLES, atol=2, rtol=0):
        raise P6B1Error("selected trigger spacing invalid")
    if np.any(triggers + 1 > eeg.shape[1]) or np.any(triggers < WINDOW_SAMPLES):
        raise P6B1Error("inclusive window endpoint crosses recording bounds")
    support_rows = np.arange(SUPPORT_START, SUPPORT_STOP + 1, dtype=np.int64)
    support_frame_labels = frames[support_rows].astype(np.int64)
    if not np.all(np.diff(support_frame_labels) == 1):
        raise P6B1Error("support frame labels not contiguous")
    support_ends = triggers[list(SUPPORT)].astype(np.int64)
    if np.any(support_ends < WINDOW_SAMPLES) or np.any(support_ends + 1 > eeg.shape[1]):
        raise P6B1Error("support window crosses recording bounds")
    return {
        "scan_id": scan_id,
        "participant": scan_id.split("-", 1)[0],
        "channels_used": canonical,
        "channel_source_names": desired,
        "raw_channel_indices": picks,
        "source_checksums": verified["checksums"],
        "source_sampling_hz": SEED_SOURCE_HZ,
        "sampling_hz": FS_HZ,
        "eeg_microvolts": eeg,
        "source_eeg_microvolts": source_eeg,
        "frames": frames,
        "trigger_samples": triggers,
        "support_frames": support_rows,
        "support_frame_labels": support_frame_labels,
        "support_ends": support_ends,
        "source_samples": int(eeg.shape[1]),
        "source_trigger_count": int(len(trigger_samples)),
    }


def timing_metadata(loaded: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "scan_id": str(loaded["scan_id"]),
        "frames": np.asarray(loaded["frames"], dtype=np.int64).copy(),
        "triggers": np.asarray(loaded["trigger_samples"], dtype=np.int64).copy(),
        "support_ends": np.asarray(loaded["support_ends"], dtype=np.int64).copy(),
        "support_frame_labels": np.asarray(loaded["support_frame_labels"], dtype=np.int64).copy(),
        "source_trigger_count": int(loaded["source_trigger_count"]),
        "source_samples": int(loaded["source_samples"]),
    }
