"""Fail-closed EEG-only authorized-scan loader for P6-A1 qualification.

Reads only the three private-allowlist training-role scans and only their EEG
`.set/.fdt` release objects plus timing metadata. Never resolves or opens BOLD
target pickles and never accesses development or exposed locked-test scans.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from p6a1_common import (
    BANDS_HZ,
    CHANNELS_19,
    CHANNELS_26,
    CHANNEL_SOURCE_NAMES_19,
    DATASET_REVISION,
    EXTENDED_SAMPLES,
    FRAMES_PER_SCAN,
    FS_HZ,
    ROOT,
    SEED_SOURCE_HZ,
    SUPPORT,
    SUPPORT_COUNT,
    SUPPORT_START,
    SUPPORT_STOP,
    TR_SAMPLES,
    TRAINING_RELEASE_METADATA_RELATIVE,
    TRAINING_RELEASE_METADATA_SHA256,
    WINDOW_SAMPLES,
    assert_authorized_scan,
    load_json,
    sha256_file,
    verify_config_frozen,
)

EEG_SOURCE_KEYS = ("eeg_set", "eeg_fdt")


class DataContractError(RuntimeError):
    """Fail-closed P6-A1 data-contract error."""


def data_root_from_env() -> Path:
    value = os.environ.get("NEUROBOLT_DATA")
    if not value:
        raise DataContractError("NEUROBOLT_DATA environment variable is required")
    root = Path(value)
    if not root.is_dir():
        raise DataContractError("configured NEUROBOLT_DATA directory is unavailable")
    return root


def load_training_metadata() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    verify_config_frozen()
    path = ROOT / TRAINING_RELEASE_METADATA_RELATIVE
    if not path.is_file() or path.is_symlink():
        raise DataContractError("training-only release metadata missing or symlinked")
    if sha256_file(path) != TRAINING_RELEASE_METADATA_SHA256:
        raise DataContractError("training-only release metadata SHA-256 mismatch")
    metadata = load_json(path)
    if metadata.get("sha") != DATASET_REVISION:
        raise DataContractError("release revision mismatch")
    siblings = metadata.get("siblings")
    if not isinstance(siblings, list) or not siblings:
        raise DataContractError("release metadata siblings missing")
    files: dict[str, dict[str, Any]] = {}
    split = load_json(ROOT / ".work/runs/neurobolt-round2/split.json")
    import re

    scan_pat = re.compile(r"(sub[^-]+-scan\d+)")
    for row in siblings:
        if not isinstance(row, dict) or not isinstance(row.get("rfilename"), str):
            raise DataContractError("release metadata sibling malformed")
        name = row["rfilename"]
        if name in files or Path(name).is_absolute() or ".." in Path(name).parts:
            raise DataContractError("duplicate or unsafe metadata sibling")
        match = scan_pat.search(name)
        if match is not None and match.group(1) not in set(split["train"]):
            raise DataContractError("training-only metadata contains a non-training scan")
        lfs = row.get("lfs")
        if not isinstance(lfs, dict) or not isinstance(lfs.get("sha256"), str) or len(lfs["sha256"]) != 64:
            raise DataContractError("metadata LFS SHA-256 missing")
        size = row.get("size", lfs.get("size", -1))
        if int(size) < 0:
            raise DataContractError("metadata LFS size malformed")
        files[name] = row
    return metadata, files


def _safe_under(root: Path, rel: Path, label: str) -> Path:
    root = root.resolve()
    rel = Path(rel)
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        raise DataContractError(f"{label} path rejected")
    cursor = root
    for part in rel.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise DataContractError(f"{label} symlinked path rejected")
    if not cursor.is_file():
        raise DataContractError(f"{label} source file missing")
    resolved = cursor.resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise DataContractError(f"{label} path escapes approved data root")
    return resolved


def resolve_eeg_source_paths(
    scan_id: str, files: Mapping[str, Mapping[str, Any]], data_root: Path
) -> dict[str, dict[str, Any]]:
    scan_id = assert_authorized_scan(scan_id)
    keys = {
        "eeg_set": f"EEG_set/{scan_id}_eeg.set",
        "eeg_fdt": f"EEG_set/{scan_id}_eeg.fdt",
    }
    out: dict[str, dict[str, Any]] = {}
    for name, key in keys.items():
        if key not in files:
            raise DataContractError(f"release metadata missing {name} entry")
        # explicit paths relative to data_root: data_root/EEG/{scan}_eeg.set|fdt
        suffix = ".set" if name == "eeg_set" else ".fdt"
        path = _safe_under(data_root, Path("EEG") / f"{scan_id}_eeg{suffix}", name)
        out[name] = {
            "virtual_key": key,
            "path": path,
            "expected_sha256": files[key]["lfs"]["sha256"],
            "expected_bytes": int(files[key].get("size", files[key]["lfs"].get("size", -1))),
        }
    return out


def verify_eeg_source_checksums(scan_id: str, files: Mapping[str, Mapping[str, Any]], data_root: Path) -> dict[str, Any]:
    paths = resolve_eeg_source_paths(scan_id, files, data_root)
    checks: dict[str, str] = {}
    for name, info in paths.items():
        actual = sha256_file(info["path"])
        if actual != info["expected_sha256"]:
            raise DataContractError(f"{name} source SHA-256 mismatch before decode")
        if info["path"].stat().st_size != info["expected_bytes"]:
            raise DataContractError(f"{name} source size mismatch before decode")
        checks[name] = actual
    return {"paths": paths, "checksums": checks}


def load_raw_eeg_only(scan_id: str, *, channels: str = "19") -> dict[str, Any]:
    """Decode an authorized EEGLAB release object and verify timing/channels.

    Returns unfiltered 200-Hz microvolt EEG (float32) for the selected channel
    order plus exact trigger/window metadata for all 567 frames. Never touches a
    BOLD target file.
    """
    import mne

    verify_config_frozen()
    scan_id = assert_authorized_scan(scan_id)
    _, files = load_training_metadata()
    data_root = data_root_from_env()
    verified = verify_eeg_source_checksums(scan_id, files, data_root)
    raw = mne.io.read_raw_eeglab(
        str(verified["paths"]["eeg_set"]["path"]),
        preload=True,
        verbose="ERROR",
    )
    if not np.isclose(float(raw.info["sfreq"]), SEED_SOURCE_HZ, rtol=0, atol=1e-9):
        raise DataContractError("source sampling rate does not equal 250 Hz")
    names = [str(name).upper().rstrip("'") for name in raw.ch_names]
    if len(names) != len(set(names)):
        raise DataContractError("duplicate channel names in source EEGLAB object")
    if channels == "19":
        desired = tuple(CHANNEL_SOURCE_NAMES_19)
        canonical = CHANNELS_19
    elif channels == "26":
        desired = tuple(CHANNELS_26)
        canonical = CHANNELS_26
    else:
        raise DataContractError("channels must be '19' or '26'")
    missing = [name for name in desired if name not in names]
    if missing:
        raise DataContractError(f"required channels missing from source object: {missing}")
    picks = [names.index(name) for name in desired]
    source_eeg = raw.get_data(picks=picks, units="uV").astype(np.float32)
    if source_eeg.shape[0] != len(desired) or not np.isfinite(source_eeg).all():
        raise DataContractError("source EEG nonfinite or wrong channel count before resample")
    events, labels = mne.events_from_annotations(raw, verbose="ERROR")
    if "R149" not in labels:
        raise DataContractError("R149 scanner trigger annotation missing")
    events = events[events[:, 2] == labels["R149"]]
    if len(events) < 2:
        raise DataContractError("insufficient R149 scanner triggers")
    raw_resampled, events_resampled = raw.resample(FS_HZ, events=events, verbose="ERROR")
    trigger_samples = np.asarray(events_resampled[:, 0], dtype=np.int64) - int(raw_resampled.first_samp)
    if len(trigger_samples) < 2 or not np.allclose(
        np.diff(trigger_samples), TR_SAMPLES, atol=2, rtol=0
    ):
        raise DataContractError("trigger spacing violates 420 +/- 2 samples")
    eeg = raw_resampled.get_data(picks=picks, units="uV").astype(np.float32)
    if eeg.shape[0] != len(desired) or not np.isfinite(eeg).all():
        raise DataContractError("source EEG nonfinite or wrong channel count")
    frames = np.flatnonzero((trigger_samples >= WINDOW_SAMPLES) & (trigger_samples <= eeg.shape[1])).astype(np.int64)
    if len(frames) != FRAMES_PER_SCAN:
        raise DataContractError(f"valid frame count {len(frames)} differs from required {FRAMES_PER_SCAN}")
    if np.any(np.diff(frames) != 1):
        raise DataContractError("valid frame indices not contiguous")
    triggers = trigger_samples[frames].astype(np.int64)
    if not np.allclose(np.diff(triggers), TR_SAMPLES, atol=2, rtol=0):
        raise DataContractError("selected trigger spacing invalid")
    if np.any(triggers + 1 > eeg.shape[1]) or np.any(triggers < WINDOW_SAMPLES):
        raise DataContractError("inclusive window endpoint crosses recording bounds")
    if len(SUPPORT) != SUPPORT_COUNT or SUPPORT_START < 0 or SUPPORT_STOP >= len(frames):
        raise DataContractError("support row-index range is not exactly 33..533 within 567 rows")
    support_rows = np.arange(SUPPORT_START, SUPPORT_STOP + 1, dtype=np.int64)
    support_frame_labels = frames[support_rows].astype(np.int64)
    if not np.all(np.diff(support_frame_labels) == 1):
        raise DataContractError("support frame labels not contiguous")
    support_ends = triggers[list(SUPPORT)].astype(np.int64)
    if np.any(support_ends < WINDOW_SAMPLES) or np.any(support_ends + 1 > eeg.shape[1]):
        raise DataContractError("support window crosses recording bounds")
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


def highpass_release_full_record(eeg: np.ndarray) -> np.ndarray:
    import mne

    eeg = np.asarray(eeg)
    if eeg.ndim != 2 or not np.isfinite(eeg).all():
        raise DataContractError("EEG array invalid before release high-pass")
    filtered = mne.filter.filter_data(
        eeg.astype(np.float64), FS_HZ, 0.5, None, verbose="ERROR"
    ).astype(np.float32)
    if filtered.shape != eeg.shape or not np.isfinite(filtered).all():
        raise DataContractError("release high-pass produced invalid array")
    return filtered


def centered_windows(eeg: np.ndarray, ends: Sequence[int]) -> np.ndarray:
    """Historical inclusive 3201-sample mean-centering, retaining [end-3200,end)."""
    eeg = np.asarray(eeg)
    ends = np.asarray(ends, dtype=np.int64)
    if eeg.ndim != 2 or len(ends) == 0:
        raise DataContractError("invalid centered-window inputs")
    if np.any(ends < WINDOW_SAMPLES) or np.any(ends + 1 > eeg.shape[1]):
        raise DataContractError("extended window crosses recording bounds")
    extended = np.stack([eeg[:, int(end) - WINDOW_SAMPLES : int(end) + 1] for end in ends], axis=0)
    if extended.shape[1:] != (eeg.shape[0], EXTENDED_SAMPLES):
        raise DataContractError("unexpected extended window shape")
    out = extended[..., :-1] - extended.mean(axis=-1, keepdims=True)
    if out.shape != (len(ends), eeg.shape[0], WINDOW_SAMPLES) or not np.isfinite(out).all():
        raise DataContractError("centered windows invalid")
    return out.astype(np.float32, copy=False)


def release_centered_waveforms(
    eeg_200_unfiltered: np.ndarray, ends: Sequence[int]
) -> np.ndarray:
    return centered_windows(highpass_release_full_record(eeg_200_unfiltered), ends)


def load_authorized_release_waveforms(
    scan_id: str, *, channels: str = "19", support_only: bool = True
) -> dict[str, Any]:
    loaded = load_raw_eeg_only(scan_id, channels=channels)
    ends = loaded["support_ends"] if support_only else loaded["trigger_samples"]
    waves = release_centered_waveforms(loaded["eeg_microvolts"], ends)
    loaded["waves"] = waves
    loaded["waves_ends"] = np.asarray(ends, dtype=np.int64)
    loaded["waves_support_only"] = bool(support_only)
    # Drop the full recording from returned dict when callers request waveforms
    # only? Keep timing and checksums; do not retain full raw unless requested.
    return loaded


def band_power_from_waves(waves: np.ndarray, *, n_channels: int) -> np.ndarray:
    from scipy.signal import welch

    waves = np.asarray(waves)
    if waves.ndim != 3 or waves.shape[1:] != (n_channels, WINDOW_SAMPLES):
        raise DataContractError("unexpected waveform shape for band power")
    if not np.isfinite(waves).all():
        raise DataContractError("nonfinite waveform in band power")
    n = waves.shape[0]
    blocks = waves.astype(np.float64, copy=False).reshape(n, n_channels, 4, 4 * int(FS_HZ))
    frequency, density = welch(blocks, fs=FS_HZ, nperseg=400, axis=-1)
    band_arrays = []
    for low, high in BANDS_HZ:
        mask = (frequency >= low) & (frequency < high)
        band_arrays.append(np.log(np.maximum(density[..., mask].sum(-1), 1e-12)))
    raw = np.stack(band_arrays, axis=-1)  # (n, channels, time_block, band)
    out = raw.transpose(0, 2, 1, 3).reshape(n, -1)  # [time_block, channel, band]
    if out.shape != (n, 4 * n_channels * len(BANDS_HZ)) or not np.isfinite(out).all():
        raise DataContractError("band-power feature shape/finiteness invalid")
    return out.astype(np.float32, copy=False)
