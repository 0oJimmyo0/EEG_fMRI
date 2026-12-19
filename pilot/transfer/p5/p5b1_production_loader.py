"""Dedicated P5-B1 production EEG/feature/target loader.

Production path reconstructs the verified P0/P3 contracts from pinned official
NeuroBOLT EEGLAB release objects and the pinned official CBraMod source /
checkpoint.  Synthetic tests use an explicitly marked raw-array fixture format
that exercises the same resampling, trigger mapping, filtering, centering,
band-power, CBraMod CPU inference/pooling, source-checksum and target-QA code
paths without opening any real locked-test/development source object.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Callable, Mapping, Sequence
import uuid

import numpy as np
from scipy.signal import welch

P5_DIR = Path(__file__).resolve().parent
WORKTREE = P5_DIR.parents[2]
ROOT = P5_DIR.parents[4]

RELEASE_REVISION = "dcec0d2c7fb2e8902b54f5b0245e847667937ea4"
OFFICIAL_NEUROBOLT_REVISION = "b51b966516a9b0c0a87e6ee6a7b997101a443394"
CHANNELS_26 = (
    "FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T7", "T8", "P7", "P8", "FPZ", "FZ", "CZ", "PZ",
    "POZ", "OZ", "FT9", "FT10", "TP9", "TP10",
)
CHANNEL_ORDER_SHA256 = "0a805ee4bbaeece87d75d63e8726e03159737b29f4b09f6014849a0bd56da66d"
ROI_ORDER_SHA256 = "4dfb892b76d3564ae72f39788dfc2d59d0952a3336ffc0089c94cd51664ea443"
CBRAMOD_OFFICIAL_REVISION = "b9e961003214326972c567eff390e75b0287e32a"
CBRAMOD_CHECKPOINT_SHA256 = "0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178"
FS_SOURCE_HZ = 250.0
FS_TARGET_HZ = 200.0
WINDOW_SECONDS = 16.0
WINDOW_SAMPLES = 3200
EXTENDED_WINDOW_SAMPLES = 3201
TR_SAMPLES = 420
TR_SECONDS = 2.1
BANDS_HZ = ((0.5, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0))
PRODUCTION_SOURCE_FORMAT = "neurobolt_eeglab_release_v1"
SYNTHETIC_SOURCE_FORMAT = "synthetic_raw_fixture_v1"
SYNTHETIC_CONFIG_STATUS = "SYNTHETIC_FIXTURE_NOT_AUTHORIZATION"
SCAN_RE = re.compile(r"^(sub[^-]+)-scan\d+$")
GLOBAL_COLUMNS = ("global signal clean", "global signal raw")
HISTORICAL_TORCH_VERSION = "2.12.1"
HISTORICAL_TORCH_DISTRIBUTION_VERSION = "2.12.1+computecanada"
HISTORICAL_CUDA_RUNTIME = "13.2"
HISTORICAL_NUMPY_MODULE_VERSION = "2.4.2"
HISTORICAL_NUMPY_DISTRIBUTION_VERSION = "2.4.2+computecanada"
HISTORICAL_SCIPY_MODULE_VERSION = "1.17.0"
HISTORICAL_SCIPY_DISTRIBUTION_VERSION = "1.17.0+computecanada"
HISTORICAL_PANDAS_MODULE_VERSION = "2.3.3"
HISTORICAL_PANDAS_DISTRIBUTION_VERSION = "2.3.3+computecanada"
HISTORICAL_MNE_VERSION = "1.12.1"
HISTORICAL_PYTHON_VERSION = "3.11.5"
HISTORICAL_BATCH_SIZE = 16
HISTORICAL_GPU_NAME_CONTAINS = "A6000"
HISTORICAL_CUDA_AUTOCAST_CALL = 'torch.autocast("cuda")'


class ProductionLoaderError(RuntimeError):
    """Fail-closed P5-B1 production loader/technical-QA error."""

    def __init__(self, message: str, *, phase: str = "production_loader", checksum_verified: bool = False,
                 values_decoded: bool = False):
        super().__init__(message)
        self.phase = phase
        self.checksum_verified = bool(checksum_verified)
        self.values_decoded = bool(values_decoded)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _safe_source_path(source_root: Path, relative: str | Path, label: str) -> Path:
    root = Path(source_root).resolve()
    rel = Path(relative)
    if rel.is_absolute() or not rel.parts or ".." in rel.parts:
        raise ProductionLoaderError(f"{label} relative path rejected", phase="source_path")
    cursor = root
    for part in rel.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ProductionLoaderError(f"{label} symlinked source path rejected", phase="source_path")
    if not cursor.exists() or not cursor.is_file():
        raise ProductionLoaderError(f"{label} source file missing", phase="source_path")
    resolved = cursor.resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise ProductionLoaderError(f"{label} source path escapes source root", phase="source_path")
    return resolved


def _verify_source_checksum(path: Path, expected: str, label: str, *, phase: str) -> str:
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ProductionLoaderError(f"{label} expected SHA-256 malformed", phase=phase)
    actual = _sha256(path)
    if actual != expected:
        raise ProductionLoaderError(f"{label} source-object SHA-256 mismatch before decode", phase=phase)
    return actual


def verify_release_metadata(
    release_metadata_path: Path,
    *,
    expected_metadata_sha256: str,
    cfg: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    path = Path(release_metadata_path)
    if not path.is_file() or path.is_symlink():
        raise ProductionLoaderError("release metadata file missing or symlinked", phase="release_metadata")
    actual = _sha256(path)
    if actual != expected_metadata_sha256:
        raise ProductionLoaderError("release metadata SHA-256 differs from authorization/readiness binding", phase="release_metadata")
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ProductionLoaderError("release metadata malformed", phase="release_metadata")
    source_contract = cfg["source_contract"]
    if metadata.get("sha") != source_contract["dataset_revision"]:
        raise ProductionLoaderError("release revision mismatch", phase="release_metadata")
    if source_contract.get("dataset_revision") != RELEASE_REVISION:
        raise ProductionLoaderError("frozen dataset revision constant mismatch", phase="release_metadata")
    if source_contract.get("official_neurobolt_revision") != OFFICIAL_NEUROBOLT_REVISION:
        raise ProductionLoaderError("frozen official NeuroBOLT revision constant mismatch", phase="release_metadata")
    siblings = metadata.get("siblings")
    if not isinstance(siblings, list) or not siblings:
        raise ProductionLoaderError("release metadata siblings missing", phase="release_metadata")
    files: dict[str, dict[str, Any]] = {}
    for row in siblings:
        if not isinstance(row, dict) or not isinstance(row.get("rfilename"), str):
            raise ProductionLoaderError("release metadata sibling malformed", phase="release_metadata")
        name = row["rfilename"]
        if name in files or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ProductionLoaderError("duplicate/unsafe release metadata sibling", phase="release_metadata")
        lfs = row.get("lfs")
        if not isinstance(lfs, dict) or not isinstance(lfs.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", lfs["sha256"]):
            raise ProductionLoaderError("release metadata sibling lfs SHA-256 missing", phase="release_metadata")
        files[name] = row
    return metadata, files


def _validate_source_format(cfg: Mapping[str, Any]) -> str:
    fmt = cfg["source_contract"].get("source_object_format")
    production_fmt = cfg["source_contract"].get("production_source_object_format", PRODUCTION_SOURCE_FORMAT)
    status = cfg.get("status")
    if status == SYNTHETIC_CONFIG_STATUS:
        if fmt not in (SYNTHETIC_SOURCE_FORMAT, PRODUCTION_SOURCE_FORMAT):
            raise ProductionLoaderError("unexpected synthetic fixture source object format", phase="source_format")
        return str(fmt)
    if fmt != production_fmt or fmt != PRODUCTION_SOURCE_FORMAT:
        raise ProductionLoaderError("production source object format mismatch", phase="source_format")
    return str(fmt)


def resolve_source_paths(
    scan_id: str,
    source_root: Path,
    files: Mapping[str, Mapping[str, Any]],
    cfg: Mapping[str, Any],
    *,
    include_target: bool = True,
) -> dict[str, Any]:
    source_contract = cfg["source_contract"]
    fmt = _validate_source_format(cfg)
    keys = source_contract["source_object_keys"]
    local = source_contract["local_paths"]
    out: dict[str, Any] = {"scan_id": scan_id, "format": fmt}
    if fmt == PRODUCTION_SOURCE_FORMAT:
        names = ("eeg_set", "eeg_fdt", "target_pickle") if include_target else ("eeg_set", "eeg_fdt")
        for name in names:
            key = str(keys[name]).format(scan=scan_id)
            if key not in files:
                raise ProductionLoaderError(f"release metadata missing {name} entry", phase="source_metadata")
            rel = str(local[name]).format(scan=scan_id)
            path = _safe_source_path(source_root, rel, f"{name} source object")
            out[name] = {"virtual_key": key, "path": path, "expected_sha256": files[key]["lfs"]["sha256"]}
        if not include_target:
            target_key = str(keys["target_pickle"]).format(scan=scan_id)
            if target_key not in files:
                raise ProductionLoaderError("release metadata missing target_pickle entry", phase="source_metadata")
        return out
    if fmt == SYNTHETIC_SOURCE_FORMAT:
        eeg_key_template = (
            source_contract.get("source_target_paths", {}).get("fixture_raw_eeg_npz")
            or "EEG_fixture/{scan}_eeg.npz"
        )
        eeg_key = str(eeg_key_template).format(scan=scan_id)
        target_key = str(keys["target_pickle"]).format(scan=scan_id)
        items = [("eeg_fixture", eeg_key), ("target_pickle", target_key)] if include_target else [("eeg_fixture", eeg_key)]
        for name, key in items:
            if key not in files:
                raise ProductionLoaderError(f"release metadata missing {name} entry", phase="source_metadata")
            path = _safe_source_path(source_root, key, f"{name} source object")
            out[name] = {"virtual_key": key, "path": path, "expected_sha256": files[key]["lfs"]["sha256"]}
        if not include_target and target_key not in files:
            raise ProductionLoaderError("release metadata missing target_pickle entry", phase="source_metadata")
        return out
    raise ProductionLoaderError("unsupported source format", phase="source_format")


def _frame_indices(triggers: np.ndarray, samples: int, history: int = WINDOW_SAMPLES,
                   interval: int = TR_SAMPLES, atol: int = 2) -> np.ndarray:
    triggers = np.asarray(triggers)
    if triggers.ndim != 1 or len(triggers) < 2:
        raise ProductionLoaderError("irregular or missing scanner triggers", phase="trigger_qa")
    if not np.allclose(np.diff(triggers), interval, atol=atol, rtol=0):
        raise ProductionLoaderError("scanner trigger spacing violates 420 +/- 2 samples", phase="trigger_qa")
    return np.flatnonzero((triggers >= history) & (triggers <= samples))


def _centered_windows(eeg: np.ndarray, ends: np.ndarray) -> np.ndarray:
    ends = np.asarray(ends, dtype=np.int64)
    if len(ends) == 0 or np.any(ends < WINDOW_SAMPLES) or np.any(ends + 1 > eeg.shape[1]):
        raise ProductionLoaderError("centered inclusive 3201-sample window crosses recording bounds", phase="window_qa")
    extended = np.stack(
        [eeg[:, int(end) - WINDOW_SAMPLES:int(end) + 1] for end in ends],
        axis=0,
    )
    if extended.shape[1:] != (eeg.shape[0], EXTENDED_WINDOW_SAMPLES):
        raise ProductionLoaderError("unexpected extended window shape", phase="window_qa")
    return extended[..., :-1] - extended.mean(axis=-1, keepdims=True)


def band_power_features(waves: np.ndarray) -> np.ndarray:
    waves = np.asarray(waves)
    if waves.ndim != 3 or waves.shape[1] != 26 or waves.shape[2] != WINDOW_SAMPLES:
        raise ProductionLoaderError("unexpected centered waveform shape for band power", phase="band_power")
    n = waves.shape[0]
    blocks = waves.reshape(n, 26, 4, 4 * int(FS_TARGET_HZ))
    frequency, density = welch(blocks, fs=FS_TARGET_HZ, nperseg=400, axis=-1)
    band_arrays = []
    for low, high in BANDS_HZ:
        mask = (frequency >= low) & (frequency < high)
        band_arrays.append(np.log(np.maximum(density[..., mask].sum(-1), 1e-12)))
    raw = np.stack(band_arrays, axis=-1)  # (n, 26, 4, 5)
    out = raw.transpose(0, 2, 1, 3).reshape(n, -1)
    if out.shape != (n, 520) or not np.isfinite(out).all():
        raise ProductionLoaderError("band-power feature shape/finiteness invalid", phase="band_power")
    return out


def _raw_from_eeglab(raw_set: Path, raw_fdt: Path) -> Any:
    import mne

    if not raw_set.is_file() or not raw_fdt.is_file():
        raise ProductionLoaderError("EEGLAB source files missing", phase="eeg_decode")
    return mne.io.read_raw_eeglab(str(raw_set), preload=True, verbose="ERROR")


def _raw_from_synthetic_npz(path: Path) -> Any:
    import mne

    with np.load(path, allow_pickle=False) as z:
        required = {"data", "ch_names", "sfreq", "trigger_onsets_seconds", "trigger_descriptions"}
        if not required <= set(z.files):
            raise ProductionLoaderError("synthetic raw fixture keys incomplete", phase="fixture_source")
        data = np.asarray(z["data"], dtype=np.float64)
        ch_names = [str(x) for x in z["ch_names"].tolist()]
        sfreq = float(np.asarray(z["sfreq"]).reshape(-1)[0])
        onsets = np.asarray(z["trigger_onsets_seconds"], dtype=np.float64).reshape(-1)
        descriptions = [str(x) for x in z["trigger_descriptions"].tolist()]
    if data.ndim != 2 or data.shape[0] != len(ch_names) or len(set(ch_names)) != len(ch_names):
        raise ProductionLoaderError("synthetic raw fixture channel/data shape invalid", phase="fixture_source")
    if not np.isfinite(data).all() or not np.isfinite(onsets).all() or len(onsets) != len(descriptions):
        raise ProductionLoaderError("synthetic raw fixture data/annotations invalid", phase="fixture_source")
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    if len(onsets):
        raw.set_annotations(mne.Annotations(onset=onsets, duration=np.zeros(len(onsets)), description=descriptions))
    return raw


def _extract_raw_eeg(raw: Any, scan_id: str, cfg: Mapping[str, Any]) -> dict[str, Any]:
    import mne

    eeg_contract = cfg["source_contract"]["eeg_contract"]
    expected_source_fs = float(eeg_contract["source_fs_hz"])
    target_fs = float(eeg_contract["fs_hz"])
    if target_fs != FS_TARGET_HZ or int(eeg_contract["window_samples"]) != WINDOW_SAMPLES:
        raise ProductionLoaderError("unexpected frozen EEG contract constants", phase="eeg_contract")
    if int(eeg_contract.get("trigger_step_samples", TR_SAMPLES)) != TR_SAMPLES:
        raise ProductionLoaderError("unexpected frozen trigger step constant", phase="eeg_contract")
    source_rate = float(raw.info["sfreq"])
    if not np.isclose(source_rate, expected_source_fs, rtol=0, atol=1e-9):
        raise ProductionLoaderError("source sampling rate does not equal 250 Hz", phase="resample_qa")
    locked_channels = [str(x) for x in cfg["source_contract"]["channels"]]
    if len(locked_channels) != 26 or len(set(locked_channels)) != 26:
        raise ProductionLoaderError("frozen 26-channel vocabulary malformed", phase="channel_qa")
    names = [str(name).upper().rstrip("'") for name in raw.ch_names]
    names_set = set(locked_channels)
    picks = [i for i, name in enumerate(names) if name in names_set]
    channels = [names[i] for i in picks]
    if len(channels) != 26 or len(set(channels)) != 26 or channels != locked_channels:
        raise ProductionLoaderError("EEG electrode vocabulary/order differs from locked 26-channel order", phase="channel_qa")
    events, labels = mne.events_from_annotations(raw, verbose="ERROR")
    trigger_label = str(eeg_contract.get("trigger_label", "R149"))
    if trigger_label not in labels:
        raise ProductionLoaderError("R149 scanner trigger annotation missing", phase="trigger_qa")
    events = events[events[:, 2] == labels[trigger_label]]
    if len(events) < 2:
        raise ProductionLoaderError("insufficient R149 scanner triggers", phase="trigger_qa")
    raw_resampled, events_resampled = raw.resample(target_fs, events=events, verbose="ERROR")
    trigger_samples = np.asarray(events_resampled[:, 0], dtype=np.int64) - int(raw_resampled.first_samp)
    source_trigger_count = int(len(trigger_samples))
    eeg = raw_resampled.get_data(picks=picks, units="uV").astype(np.float32)
    if eeg.shape[0] != 26 or not np.isfinite(eeg).all():
        raise ProductionLoaderError("EEG source data nonfinite or wrong channel count", phase="eeg_decode")
    trigger_atol = int(eeg_contract.get("trigger_step_atol", 2))
    valid = _frame_indices(trigger_samples, int(eeg.shape[1]), WINDOW_SAMPLES, TR_SAMPLES, trigger_atol)
    frame_count = int(cfg["frame_count_per_scan"])
    if len(valid) != frame_count:
        raise ProductionLoaderError(
            f"valid frame indices count {len(valid)} differs from required {frame_count}",
            phase="frame_qa",
        )
    frames = valid.astype(np.int64)
    if np.any(np.diff(frames) != 1):
        raise ProductionLoaderError("frame indices must be contiguous", phase="frame_qa")
    triggers = trigger_samples[valid].astype(np.int64)
    if np.any(np.diff(triggers) <= 0) or not np.allclose(np.diff(triggers), TR_SAMPLES, atol=trigger_atol, rtol=0):
        raise ProductionLoaderError("selected trigger order/spacing invalid", phase="trigger_qa")
    if np.any(triggers + 1 > eeg.shape[1]):
        raise ProductionLoaderError("inclusive trigger endpoint crosses EEG bounds", phase="window_qa")
    support_lo, support_hi = (int(x) for x in cfg["support_frames_inclusive"])
    if support_lo < 0 or support_lo > support_hi or support_hi >= frame_count:
        raise ProductionLoaderError("common support indices outside frame count", phase="support_qa")
    highpass = float(eeg_contract.get("highpass_hz", 0.5))
    if highpass != 0.5:
        raise ProductionLoaderError("frozen high-pass cutoff mismatch", phase="filter_qa")
    filtered = mne.filter.filter_data(
        eeg.astype(np.float64), target_fs, highpass, None, verbose="ERROR"
    ).astype(np.float32)
    if not np.isfinite(filtered).all():
        raise ProductionLoaderError("non-finite EEG after high-pass filtering", phase="filter_qa")
    waves = _centered_windows(filtered, triggers)
    if waves.shape != (frame_count, 26, WINDOW_SAMPLES) or not np.isfinite(waves).all():
        raise ProductionLoaderError("centered EEG waveform shape/finiteness invalid", phase="window_qa")
    return {
        "scan_id": scan_id,
        "participant": scan_id.split("-", 1)[0],
        "frames": frames,
        "triggers": triggers,
        "source_trigger_count": source_trigger_count,
        "source_samples": int(eeg.shape[1]),
        "source_rate_hz": source_rate,
        "channels": channels,
        "waves": waves,
    }


def _cbramod_inference_mode(cfg: Mapping[str, Any]) -> str:
    """Resolve and fail closed on CBraMod inference mode.

    Production configs (including the frozen P5-B0-Q training qualification
    contract) must bind the verified historical CUDA-autocast fp16 batch-16
    path.  Only explicitly-marked synthetic fixture configs may select the
    legacy CPU float32 path preserved from P5-B0-R.
    """
    cb = cfg.get("source_contract", {}).get("cbramod", {})
    is_synthetic = cfg.get("status") == SYNTHETIC_CONFIG_STATUS
    device = cb.get("inference_device")
    if device == "cuda":
        if cb.get("inference_backend") != "torch.cuda":
            raise ProductionLoaderError("historical CBraMod backend must be torch.cuda", phase="cbramod")
        if int(cb.get("inference_device_count_required", -1)) != 1:
            raise ProductionLoaderError("historical CBraMod requires exactly one CUDA device", phase="cbramod")
        if cb.get("inference_device_name_contains") != HISTORICAL_GPU_NAME_CONTAINS:
            raise ProductionLoaderError("historical CBraMod requires A6000 device name", phase="cbramod")
        if cb.get("inference_mode") is not True or cb.get("eval_mode") is not True or cb.get("requires_grad") is not False:
            raise ProductionLoaderError("historical CBraMod eval/inference/requires_grad flags invalid", phase="cbramod")
        if cb.get("proj_out") != "Identity" or cb.get("load_weights_only") is not True or cb.get("strict_state_dict") is not True:
            raise ProductionLoaderError("historical CBraMod official model contract flags invalid", phase="cbramod")
        autocast = cb.get("autocast")
        expected = {
            "call": HISTORICAL_CUDA_AUTOCAST_CALL,
            "device_type": "cuda",
            "dtype": "float16",
            "default_dtype": True,
            "enabled": True,
        }
        if not isinstance(autocast, Mapping) or {k: autocast.get(k) for k in expected} != expected:
            raise ProductionLoaderError("historical CUDA autocast fp16 settings mismatch", phase="cbramod")
        if int(cb.get("batch_size", -1)) != HISTORICAL_BATCH_SIZE:
            raise ProductionLoaderError("historical CBraMod batch size must be 16", phase="cbramod")
        pinned = {
            "torch_version": HISTORICAL_TORCH_VERSION,
            "torch_distribution_version": HISTORICAL_TORCH_DISTRIBUTION_VERSION,
            "cuda_runtime": HISTORICAL_CUDA_RUNTIME,
            "numpy_module_version": HISTORICAL_NUMPY_MODULE_VERSION,
            "numpy_distribution_version": HISTORICAL_NUMPY_DISTRIBUTION_VERSION,
            "scipy_module_version": HISTORICAL_SCIPY_MODULE_VERSION,
            "scipy_distribution_version": HISTORICAL_SCIPY_DISTRIBUTION_VERSION,
            "pandas_module_version": HISTORICAL_PANDAS_MODULE_VERSION,
            "pandas_distribution_version": HISTORICAL_PANDAS_DISTRIBUTION_VERSION,
            "mne_version": HISTORICAL_MNE_VERSION,
            "python_version": HISTORICAL_PYTHON_VERSION,
        }
        for key, expected_value in pinned.items():
            if str(cb.get(key)) != expected_value:
                raise ProductionLoaderError(f"historical inference environment binding mismatch: {key}", phase="cbramod")
        return "historical_cuda"
    if device == "cpu" and is_synthetic:
        autocast = cb.get("autocast", {})
        if not isinstance(autocast, Mapping) or autocast.get("enabled") is not False:
            raise ProductionLoaderError("synthetic legacy CPU path must explicitly disable autocast", phase="cbramod")
        return "legacy_cpu"
    raise ProductionLoaderError(
        "production CBraMod inference must bind verified historical CUDA-autocast config; CPU fallback refused",
        phase="cbramod",
    )


def _verify_historical_cuda_runtime(cb_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Verify actual runtime matches frozen historical environment; use CUDA only."""
    import importlib.metadata as importlib_metadata
    import platform

    import mne
    import numpy as np
    import pandas as pd
    import scipy
    import torch

    checks = {
        "python_version": (platform.python_version(), HISTORICAL_PYTHON_VERSION),
        "torch_version": (str(torch.__version__), HISTORICAL_TORCH_VERSION),
        "torch_distribution_version": (importlib_metadata.version("torch"), HISTORICAL_TORCH_DISTRIBUTION_VERSION),
        "cuda_runtime": (str(torch.version.cuda), HISTORICAL_CUDA_RUNTIME),
        "numpy_module_version": (str(np.__version__), HISTORICAL_NUMPY_MODULE_VERSION),
        "numpy_distribution_version": (importlib_metadata.version("numpy"), HISTORICAL_NUMPY_DISTRIBUTION_VERSION),
        "scipy_module_version": (str(scipy.__version__), HISTORICAL_SCIPY_MODULE_VERSION),
        "scipy_distribution_version": (importlib_metadata.version("scipy"), HISTORICAL_SCIPY_DISTRIBUTION_VERSION),
        "pandas_module_version": (str(pd.__version__), HISTORICAL_PANDAS_MODULE_VERSION),
        "pandas_distribution_version": (importlib_metadata.version("pandas"), HISTORICAL_PANDAS_DISTRIBUTION_VERSION),
        "mne_version": (str(mne.__version__), HISTORICAL_MNE_VERSION),
    }
    for key, (actual, expected) in checks.items():
        if str(actual) != expected:
            raise ProductionLoaderError(
                f"historical runtime mismatch for {key}: actual={actual!r} expected={expected!r}; CPU fallback refused",
                phase="cbramod",
            )
        if str(cb_cfg.get(key)) != expected:
            raise ProductionLoaderError(f"historical config binding mismatch: {key}", phase="cbramod")
    if not torch.cuda.is_available():
        raise ProductionLoaderError("CUDA unavailable for historical CBraMod; CPU fallback refused", phase="cbramod")
    count = int(torch.cuda.device_count())
    if count != int(cb_cfg.get("inference_device_count_required", 1)) or count != 1:
        raise ProductionLoaderError("historical CBraMod requires exactly one CUDA device", phase="cbramod")
    device_name = str(torch.cuda.get_device_name(0))
    if HISTORICAL_GPU_NAME_CONTAINS not in device_name:
        raise ProductionLoaderError("CUDA device is not the required A6000", phase="cbramod")
    autocast_dtype = None
    if hasattr(torch, "get_autocast_dtype"):
        autocast_dtype = str(torch.get_autocast_dtype("cuda"))
        if torch.get_autocast_dtype("cuda") != torch.float16:
            raise ProductionLoaderError("CUDA autocast default dtype is not float16", phase="cbramod")
    return {
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "torch_distribution_version": importlib_metadata.version("torch"),
        "cuda_runtime": str(torch.version.cuda),
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": count,
        "cuda_device_name": device_name,
        "cuda_autocast_default_dtype": autocast_dtype,
        "torch_autocast_cuda_dtype": str(torch.get_autocast_dtype("cuda")) if hasattr(torch, "get_autocast_dtype") else None,
        "numpy_module_version": str(np.__version__),
        "numpy_distribution_version": importlib_metadata.version("numpy"),
        "scipy_module_version": str(scipy.__version__),
        "scipy_distribution_version": importlib_metadata.version("scipy"),
        "pandas_module_version": str(pd.__version__),
        "pandas_distribution_version": importlib_metadata.version("pandas"),
        "mne_version": str(mne.__version__),
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
    }


def load_official_cbramod(
    cbramod_source_root: Path,
    checkpoint_path: Path,
    cfg: Mapping[str, Any],
) -> tuple[Any, dict[str, Any]]:
    """Load pinned official CBraMod after source/checkpoint verification.

    Historical/production mode moves the official encoder to a single CUDA
    A6000 and records exact environment/state provenance.  The legacy CPU
    float32 path remains only for explicitly-marked synthetic fixtures; it is
    never a silent production fallback.
    """
    import torch

    cb_cfg = cfg["source_contract"]["cbramod"]
    mode = _cbramod_inference_mode(cfg)
    runtime_info = _verify_historical_cuda_runtime(cb_cfg) if mode == "historical_cuda" else None
    expected_rev = str(cb_cfg["official_revision"])
    expected_ckpt = str(cb_cfg["checkpoint_sha256"])
    if expected_rev != CBRAMOD_OFFICIAL_REVISION or expected_ckpt != CBRAMOD_CHECKPOINT_SHA256:
        raise ProductionLoaderError("CBraMod frozen source/checkpoint hash constants mismatch", phase="cbramod")
    src = Path(cbramod_source_root).resolve()
    ckpt = Path(checkpoint_path).resolve()
    if not src.is_dir() or not (src / "models" / "cbramod.py").is_file():
        raise ProductionLoaderError("official CBraMod source checkout missing", phase="cbramod")
    if not ckpt.is_file() or ckpt.is_symlink():
        raise ProductionLoaderError("official CBraMod checkpoint missing/symlinked", phase="cbramod")
    if _sha256(ckpt) != expected_ckpt:
        raise ProductionLoaderError("official CBraMod checkpoint SHA-256 mismatch", phase="cbramod")
    try:
        rev = subprocess.check_output(
            ["git", "-C", str(src), "rev-parse", "HEAD"], text=True, stderr=subprocess.STDOUT
        ).strip()
    except Exception as exc:
        raise ProductionLoaderError("cannot verify official CBraMod git revision", phase="cbramod") from exc
    if rev != expected_rev:
        raise ProductionLoaderError("official CBraMod git revision mismatch", phase="cbramod")
    try:
        diff_code = subprocess.call(
            ["git", "-C", str(src), "diff", "--quiet", "HEAD", "--", "models"]
        )
    except Exception as exc:
        raise ProductionLoaderError("cannot verify official CBraMod models tree", phase="cbramod") from exc
    if diff_code != 0:
        raise ProductionLoaderError("official CBraMod models tree modified", phase="cbramod")
    root_text = str(src)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    import importlib
    import models.cbramod as cbramod_module  # type: ignore
    importlib.reload(cbramod_module)
    module_file = Path(cbramod_module.__file__).resolve()
    if not module_file.is_relative_to(src):
        raise ProductionLoaderError("imported CBraMod module outside pinned source root", phase="cbramod")
    model = cbramod_module.CBraMod()
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    loaded = model.load_state_dict(state, strict=True)
    if loaded.missing_keys or loaded.unexpected_keys:
        raise ProductionLoaderError("official CBraMod checkpoint state_dict mismatch", phase="cbramod")
    model.proj_out = torch.nn.Identity()
    if mode == "historical_cuda":
        torch.manual_seed(12345)
        torch.cuda.manual_seed_all(12345)
        model = model.cuda().eval().requires_grad_(False)
    else:
        model = model.to("cpu")
        model.eval()
        model.requires_grad_(False)
    if not isinstance(model.proj_out, torch.nn.Identity):
        raise ProductionLoaderError("CBraMod proj_out is not Identity", phase="cbramod")
    # Record loaded state fingerprint without changing state.
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    state_sha = digest.hexdigest()
    expected_state_sha = cb_cfg.get("expected_loaded_state_sha256")
    if expected_state_sha is not None and state_sha != str(expected_state_sha):
        raise ProductionLoaderError("official CBraMod loaded state fingerprint mismatch", phase="cbramod")
    provenance = {
        "official_revision": rev,
        "checkpoint_sha256": expected_ckpt,
        "loaded_state_sha256": state_sha,
        "inference_mode": mode,
        "inference_device": "cuda" if mode == "historical_cuda" else "cpu",
        "eval_mode": True,
        "requires_grad": False,
        "proj_out": "Identity",
        "checkpoint_path_relative": str(ckpt),
        "autocast": (
            {
                "call": HISTORICAL_CUDA_AUTOCAST_CALL,
                "device_type": "cuda",
                "dtype": "float16",
                "default_dtype": True,
                "enabled": True,
            }
            if mode == "historical_cuda"
            else {
                "call": None,
                "device_type": None,
                "dtype": "none",
                "default_dtype": False,
                "enabled": False,
            }
        ),
        "batch_size": int(cb_cfg.get("batch_size", HISTORICAL_BATCH_SIZE)),
        "historical_execution_environment": runtime_info,
    }
    return model, provenance


def encode_cbramod_features(
    waves: np.ndarray,
    model: Any,
    *,
    batch_size: int = 16,
) -> np.ndarray:
    """Legacy P5-B0-R official CBraMod CPU float32 inference/pooling contract.

    Preserved unchanged for historical receipts and explicitly-marked synthetic
    fixtures.  Production P5-B0-Q/historical extraction dispatches to
    ``encode_cbramod_features_historical_cuda`` and refuses CPU fallback.
    """
    import torch

    waves = np.asarray(waves)
    if waves.ndim != 3 or waves.shape[1:] != (26, WINDOW_SAMPLES) or not np.isfinite(waves).all():
        raise ProductionLoaderError("invalid centered waveforms for CBraMod", phase="cbramod")
    n = waves.shape[0]
    outputs = []
    with torch.inference_mode():
        for start in range(0, n, max(1, int(batch_size))):
            stop = min(n, start + max(1, int(batch_size)))
            batch = np.ascontiguousarray(
                waves[start:stop].reshape(stop - start, 26, 16, 200), dtype=np.float32
            )
            x = torch.from_numpy(batch) / 100.0
            tokens = model(x)
            if tuple(tokens.shape) != (stop - start, 26, 16, 200):
                raise ProductionLoaderError("unexpected CBraMod token shape", phase="cbramod")
            pooled = tokens.float().mean(1).reshape(stop - start, 4, 4, 200).mean(2).reshape(stop - start, 800)
            outputs.append(pooled.detach().cpu().numpy().astype(np.float32))
    features = np.concatenate(outputs, axis=0)
    if features.shape != (n, 800) or not np.isfinite(features).all():
        raise ProductionLoaderError("pretrained CBraMod feature shape/finiteness invalid", phase="cbramod")
    return features


def encode_cbramod_features_historical_cuda(
    waves: np.ndarray,
    model: Any,
    *,
    batch_size: int = 16,
) -> np.ndarray:
    """Exact historical P0 CBraMod CUDA-autocast FP16 batch-16 inference path.

    Matches `pilot/icme/extract_frozen.py::encode` / historical
    `pilot/p0/extract_cbramod_missing.py`: contiguous batches of 16 centered
    waveforms numpy float32 `(b,26,3200)` -> reshape `(b,26,16,200)` ->
    `torch.from_numpy(...).cuda() / 100` (float32 CUDA division) ->
    `with torch.inference_mode(), torch.autocast("cuda")` (default CUDA dtype
    float16) -> token shape `(b,26,16,200)` -> `tokens.float().mean(1)`
    reshape `(b,4,4,200)` `.mean(2)` flatten 800 -> CPU numpy float32.
    Refuses CPU/no-A6000/unexpected-batch fallback.
    """
    import torch

    waves = np.asarray(waves)
    if waves.ndim != 3 or waves.shape[1:] != (26, WINDOW_SAMPLES) or not np.isfinite(waves).all():
        raise ProductionLoaderError("invalid centered waveforms for CBraMod", phase="cbramod")
    if int(batch_size) != HISTORICAL_BATCH_SIZE:
        raise ProductionLoaderError("historical CBraMod batch size must be 16", phase="cbramod")
    if not torch.cuda.is_available() or int(torch.cuda.device_count()) != 1:
        raise ProductionLoaderError("historical CBraMod CUDA device unavailable; CPU fallback refused", phase="cbramod")
    if HISTORICAL_GPU_NAME_CONTAINS not in str(torch.cuda.get_device_name(0)):
        raise ProductionLoaderError("historical CBraMod requires an A6000 device", phase="cbramod")
    if hasattr(torch, "get_autocast_dtype") and torch.get_autocast_dtype("cuda") != torch.float16:
        raise ProductionLoaderError("historical CUDA autocast default dtype is not float16", phase="cbramod")
    try:
        first_param = next(model.parameters())
    except StopIteration as exc:
        raise ProductionLoaderError("CBraMod model has no parameters", phase="cbramod") from exc
    if first_param.device.type != "cuda":
        raise ProductionLoaderError("historical CBraMod model is not on CUDA", phase="cbramod")
    n = waves.shape[0]
    outputs = []
    for start in range(0, n, HISTORICAL_BATCH_SIZE):
        stop = min(n, start + HISTORICAL_BATCH_SIZE)
        batch = np.ascontiguousarray(
            waves[start:stop].reshape(stop - start, 26, 16, 200), dtype=np.float32
        )
        x = torch.from_numpy(batch).cuda() / 100
        with torch.inference_mode(), torch.autocast("cuda"):
            tokens = model(x)
            if tuple(tokens.shape) != (stop - start, 26, 16, 200):
                raise ProductionLoaderError("unexpected CBraMod token shape", phase="cbramod")
            pooled = (
                tokens.float().mean(1).reshape(stop - start, 4, 4, 200).mean(2).flatten(1)
            )
            outputs.append(pooled.cpu().numpy())
    features = np.concatenate(outputs, axis=0).astype(np.float32, copy=False)
    if features.shape != (n, 800) or not np.isfinite(features).all():
        raise ProductionLoaderError("pretrained CBraMod feature shape/finiteness invalid", phase="cbramod")
    return features


def extract_eeg_records(
    scan_ids: Sequence[str],
    *,
    source_root: Path,
    release_metadata_path: Path,
    expected_metadata_sha256: str,
    cfg: Mapping[str, Any],
    cbramod_source_root: Path,
    cbramod_checkpoint_path: Path,
    trace_callback: Callable[[str], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Stage C production loader: read only authorized EEG source objects and
    produce EEG band-power/CBraMod features + timing metadata; never touch target
    files or decode targets."""
    fmt = _validate_source_format(cfg)
    metadata, files = verify_release_metadata(
        release_metadata_path,
        expected_metadata_sha256=expected_metadata_sha256,
        cfg=cfg,
    )
    if trace_callback:
        trace_callback("release_metadata_verified")
    if cfg["frame_count_per_scan"] <= 0 or int(cfg["support_frame_count"]) != int(cfg["support_frames_inclusive"][1]) - int(cfg["support_frames_inclusive"][0]) + 1:
        raise ProductionLoaderError("invalid frozen support/frame contract", phase="support_qa")
    inference_mode = _cbramod_inference_mode(cfg)
    model, cbramod_provenance = load_official_cbramod(
        cbramod_source_root, cbramod_checkpoint_path, cfg
    )
    cb_batch_size = int(cfg["source_contract"]["cbramod"].get("batch_size", HISTORICAL_BATCH_SIZE))
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for scan_id in scan_ids:
        scan_id = str(scan_id)
        if not SCAN_RE.match(scan_id) or scan_id in seen:
            raise ProductionLoaderError("malformed or duplicate scanner identity", phase="source_metadata")
        seen.add(scan_id)
        paths = resolve_source_paths(scan_id, Path(source_root), files, cfg, include_target=False)
        eeg_checksums: dict[str, str] = {}
        if fmt == PRODUCTION_SOURCE_FORMAT:
            for part in ("eeg_set", "eeg_fdt"):
                info = paths[part]
                eeg_checksums[info["virtual_key"]] = _verify_source_checksum(
                    info["path"], info["expected_sha256"], part, phase="eeg_source_checksum"
                )
            raw = _raw_from_eeglab(paths["eeg_set"]["path"], paths["eeg_fdt"]["path"])
        else:
            info = paths["eeg_fixture"]
            eeg_checksums[info["virtual_key"]] = _verify_source_checksum(
                info["path"], info["expected_sha256"], "eeg_fixture", phase="eeg_source_checksum"
            )
            raw = _raw_from_synthetic_npz(info["path"])
        if trace_callback:
            trace_callback("eeg_source_checksum_verified")
        extracted = _extract_raw_eeg(raw, scan_id, cfg)
        band_power = band_power_features(extracted["waves"])
        if inference_mode == "historical_cuda":
            cbramod = encode_cbramod_features_historical_cuda(
                extracted["waves"], model, batch_size=cb_batch_size
            )
        else:
            cbramod = encode_cbramod_features(extracted["waves"], model, batch_size=cb_batch_size)
        if band_power.shape != (int(cfg["frame_count_per_scan"]), 520):
            raise ProductionLoaderError("unexpected band-power shape", phase="band_power")
        if cbramod.shape != (int(cfg["frame_count_per_scan"]), 800):
            raise ProductionLoaderError("unexpected CBraMod feature shape", phase="cbramod")
        records.append({
            "scan_id": scan_id,
            "participant": extracted["participant"],
            "frames": extracted["frames"],
            "triggers": extracted["triggers"],
            "source_trigger_count": extracted["source_trigger_count"],
            "source_samples": extracted["source_samples"],
            "source_rate_hz": extracted["source_rate_hz"],
            "channels": extracted["channels"],
            "features": {
                "band_power": np.asarray(band_power, dtype=np.float64),
                "pretrained_cbramod": np.asarray(cbramod, dtype=np.float32),
            },
            "eeg_source_checksums": eeg_checksums,
            "shape_provenance": {
                "source_format": fmt,
                "frame_count": int(cfg["frame_count_per_scan"]),
                "support_frames_inclusive": [int(x) for x in cfg["support_frames_inclusive"]],
                "channel_order_sha256": hashlib.sha256(
                    json.dumps(extracted["channels"], separators=(",", ":"), ensure_ascii=False).encode()
                ).hexdigest(),
                "trigger_step_samples": TR_SAMPLES,
            },
        })
        if trace_callback:
            trace_callback("eeg_features_completed")
    if len(records) != len(scan_ids):
        raise ProductionLoaderError("incomplete EEG source extraction", phase="coverage")
    loader_provenance = {
        "schema": "p5b0r-production-loader-provenance-v1",
        "source_format": fmt,
        "release_metadata_sha256": expected_metadata_sha256,
        "source_revision": metadata["sha"],
        "official_neurobolt_revision": cfg["source_contract"]["official_neurobolt_revision"],
        "channel_order_sha256": cfg["source_contract"]["channel_order_sha256"],
        "cbramod_inference_mode": inference_mode,
        "cbramod": cbramod_provenance,
        "target_source_opened": False,
        "target_values_decoded": False,
        "target_archive_created": False,
        "scan_count": len(records),
    }
    return records, loader_provenance


# ---------------------------------------------------------------------------
# Prediction-freeze token and target source decoding / technical QA
# ---------------------------------------------------------------------------
_FREEZE_TOKENS: dict[str, dict[str, Any]] = {}


@dataclass(frozen=True)
class PredictionFreezeToken:
    token_id: str

    def __post_init__(self) -> None:
        if self.token_id not in _FREEZE_TOKENS:
            raise PermissionError("prediction-freeze token was not issued by the verified Stage E freeze step")


def issue_prediction_freeze_token(
    *,
    config_sha256: str,
    allowlist_sha256: str,
    prediction_manifest_sha256: str,
    scan_ids: Sequence[str],
    stage_e_marker: object | None = None,
) -> PredictionFreezeToken:
    """Issue a token only after Stage E verified the complete prediction freeze.

    ``stage_e_marker`` is an explicit code-flow token passed by Stage E; direct
    target-loader calls without a valid issued token fail closed.
    """
    token_id = uuid.uuid4().hex
    _FREEZE_TOKENS[token_id] = {
        "config_sha256": str(config_sha256),
        "allowlist_sha256": str(allowlist_sha256),
        "prediction_manifest_sha256": str(prediction_manifest_sha256),
        "scan_ids": tuple(str(x) for x in scan_ids),
        "stage_e_marker": stage_e_marker,
    }
    return PredictionFreezeToken(token_id)


def verify_prediction_freeze_token(
    token: Any,
    *,
    config_sha256: str,
    allowlist_sha256: str,
    prediction_manifest_sha256: str,
    scan_ids: Sequence[str],
) -> dict[str, Any]:
    if not isinstance(token, PredictionFreezeToken) or token.token_id not in _FREEZE_TOKENS:
        raise PermissionError("target decoding attempted before verified Stage E prediction freeze token")
    binding = _FREEZE_TOKENS[token.token_id]
    if (
        binding["config_sha256"] != str(config_sha256)
        or binding["allowlist_sha256"] != str(allowlist_sha256)
        or binding["prediction_manifest_sha256"] != str(prediction_manifest_sha256)
        or binding["scan_ids"] != tuple(str(x) for x in scan_ids)
    ):
        raise PermissionError("prediction-freeze token binding mismatch")
    return binding


def decode_verified_target_source(
    scan_id: str,
    timing: Mapping[str, Any],
    *,
    source_root: Path,
    files: Mapping[str, Mapping[str, Any]],
    cfg: Mapping[str, Any],
    trace_callback: Callable[[str], None] | None = None,
) -> tuple[np.ndarray, str, dict[str, Any], str]:
    """Shared post-checksum target source decode/QA primitive.

    Verifies target source-object SHA-256 before opening/decoding the pickle,
    validates DataFrame structure/ROI ordering/row/frame/trigger alignment and
    returns float64 selected targets.  Production `load_and_decode_targets`
    calls this only after a valid PredictionFreezeToken; training-only
    qualification calls it only through an explicit training-role entry point.
    """
    import pandas as pd

    source_contract = cfg["source_contract"]
    eeg_contract = source_contract["eeg_contract"]
    frame_count = int(cfg["frame_count_per_scan"])
    support_lo, support_hi = (int(x) for x in cfg["support_frames_inclusive"])
    if support_lo < 0 or support_lo > support_hi or support_hi >= frame_count:
        raise ProductionLoaderError("support indices outside target frame count", phase="target_support_qa")
    expected_roi_digest = str(source_contract["roi_order_sha256"])
    if source_contract.get("target_contract", {}).get("roi_order_sha256", expected_roi_digest) != expected_roi_digest:
        raise ProductionLoaderError("target ROI order digest contract mismatch", phase="target_roi_qa")
    if int(cfg["roi_count"]) != 64:
        raise ProductionLoaderError("unexpected ROI count constant", phase="target_roi_qa")
    global_columns = tuple(source_contract.get("target_global_columns", GLOBAL_COLUMNS))
    if set(global_columns) != set(GLOBAL_COLUMNS):
        raise ProductionLoaderError("unexpected target global-signal column contract", phase="target_columns_qa")
    paths = resolve_source_paths(scan_id, Path(source_root), files, cfg)
    if "target_pickle" not in paths:
        raise ProductionLoaderError("target source path not resolved", phase="target_source")
    info = paths["target_pickle"]
    if trace_callback:
        trace_callback("target_source_read_started")
    # Source-object checksum verification BEFORE opening/decoding target values.
    checksum = _verify_source_checksum(
        info["path"], info["expected_sha256"], "target_pickle", phase="target_source_checksum"
    )
    if trace_callback:
        trace_callback("target_source_checksum_verified")
        trace_callback("target_values_decode_started")
    frame = pd.read_pickle(info["path"])
    if trace_callback:
        trace_callback("target_values_decode_completed")
    if not isinstance(frame, pd.DataFrame):
        raise ProductionLoaderError("target source did not decode to a DataFrame", phase="target_decode_qa")
    columns = list(frame.columns)
    if any(col not in columns for col in GLOBAL_COLUMNS) or len(columns) != 64 + len(GLOBAL_COLUMNS):
        raise ProductionLoaderError("target source columns must be two global columns plus 64 ROIs", phase="target_roi_qa")
    roi = frame.drop(columns=list(GLOBAL_COLUMNS))
    roi_cols = [str(c) for c in roi.columns]
    if len(roi_cols) != 64 or len(set(roi_cols)) != 64:
        raise ProductionLoaderError("target ROI identity/order count invalid", phase="target_roi_qa")
    digest = hashlib.sha256(
        json.dumps(roi_cols, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    if digest != expected_roi_digest:
        raise ProductionLoaderError("target ROI identity/ordering digest mismatch", phase="target_roi_qa")
    frames = np.asarray(timing["frames"])
    triggers = np.asarray(timing["triggers"])
    source_trigger_count = int(timing["source_trigger_count"])
    if len(frame) != source_trigger_count:
        raise ProductionLoaderError(
            "target source row count differs from Stage C source_trigger_count",
            phase="target_alignment_qa",
        )
    if frames.shape != (frame_count,) or triggers.shape != (frame_count,):
        raise ProductionLoaderError("Stage C timing length mismatch", phase="target_frame_qa")
    if not np.issubdtype(frames.dtype, np.integer) or np.any(np.diff(frames) != 1) or int(frames.min()) < 0 or int(frames.max()) >= len(frame):
        raise ProductionLoaderError("Stage C frame indices contiguous/bounds check failed", phase="target_frame_qa")
    if not np.issubdtype(triggers.dtype, np.integer) or not np.all(np.diff(triggers) > 0):
        raise ProductionLoaderError("target trigger order invalid", phase="target_trigger_qa")
    if not np.allclose(np.diff(triggers), int(eeg_contract.get("trigger_step_samples", TR_SAMPLES)),
                       atol=int(eeg_contract.get("trigger_step_atol", 2)), rtol=0):
        raise ProductionLoaderError("target trigger spacing invalid", phase="target_trigger_qa")
    selected = roi.iloc[frames].to_numpy(dtype=np.float64)
    if selected.shape != (frame_count, 64) or not np.isfinite(selected).all():
        raise ProductionLoaderError("decoded selected target shape/finiteness invalid", phase="target_values_qa")
    qa = {
        "source_checksum_sha256": checksum,
        "row_count": int(len(frame)),
        "selected_frames": int(len(frames)),
        "roi_count": 64,
        "target_values_finite": True,
    }
    return selected, checksum, qa, str(info["virtual_key"])


def load_and_decode_targets(
    scan_ids: Sequence[str],
    *,
    source_root: Path,
    release_metadata_path: Path,
    expected_metadata_sha256: str,
    cfg: Mapping[str, Any],
    timing_records: Mapping[str, Mapping[str, Any]],
    freeze_token: PredictionFreezeToken,
    config_sha256: str,
    allowlist_sha256: str,
    prediction_manifest_sha256: str,
    trace_callback: Callable[[str], None] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Stage E target source checksum verification, decoding and technical QA.

    Must receive a valid prediction-freeze token issued only after the complete
    Stage D prediction manifest/files were verified.  Source-object checksums
    are verified before any target pickle bytes are decoded.
    """
    scan_list = [str(x) for x in scan_ids]
    verify_prediction_freeze_token(
        freeze_token,
        config_sha256=config_sha256,
        allowlist_sha256=allowlist_sha256,
        prediction_manifest_sha256=prediction_manifest_sha256,
        scan_ids=scan_list,
    )
    if trace_callback:
        trace_callback("target_loader_invoked_after_prediction_freeze")
    fmt = _validate_source_format(cfg)
    metadata, files = verify_release_metadata(
        release_metadata_path,
        expected_metadata_sha256=expected_metadata_sha256,
        cfg=cfg,
    )
    source_contract = cfg["source_contract"]
    frame_count = int(cfg["frame_count_per_scan"])
    support_lo, support_hi = (int(x) for x in cfg["support_frames_inclusive"])
    if support_lo < 0 or support_lo > support_hi or support_hi >= frame_count:
        raise ProductionLoaderError("support indices outside target frame count", phase="target_support_qa")
    expected_roi_digest = str(source_contract["roi_order_sha256"])
    if source_contract.get("target_contract", {}).get("roi_order_sha256", expected_roi_digest) != expected_roi_digest:
        raise ProductionLoaderError("target ROI order digest contract mismatch", phase="target_roi_qa")
    if int(cfg["roi_count"]) != 64:
        raise ProductionLoaderError("unexpected ROI count constant", phase="target_roi_qa")
    targets: dict[str, np.ndarray] = {}
    source_checksums: dict[str, str] = {}
    qa_scans: dict[str, Any] = {}
    global_columns = tuple(source_contract.get("target_global_columns", GLOBAL_COLUMNS))
    if set(global_columns) != set(GLOBAL_COLUMNS):
        raise ProductionLoaderError("unexpected target global-signal column contract", phase="target_columns_qa")
    for scan_id in scan_list:
        if scan_id not in timing_records:
            raise ProductionLoaderError("missing Stage C timing metadata for target scan", phase="target_alignment_qa")
        selected, checksum, qa, virtual_key = decode_verified_target_source(
            scan_id, timing_records[scan_id], source_root=source_root, files=files, cfg=cfg,
            trace_callback=trace_callback,
        )
        targets[scan_id] = selected
        source_checksums[virtual_key] = checksum
        qa_scans[scan_id] = qa
    if len(targets) != len(scan_list) or len(set(scan_list)) != len(scan_list):
        raise ProductionLoaderError("incomplete target scan coverage", phase="coverage")
    provenance = {
        "schema": "p5b0r-target-qa-provenance-v1",
        "source_format": fmt,
        "release_metadata_sha256": expected_metadata_sha256,
        "source_revision": metadata["sha"],
        "roi_order_sha256": expected_roi_digest,
        "frame_count_per_scan": frame_count,
        "support_frames_inclusive": [support_lo, support_hi],
        "scan_count": len(targets),
        "source_object_checksum_verified_before_decode": True,
        "target_values_decoded": True,
        "target_archive_created": False,
        "target_source_checksums_sha256": hashlib.sha256(
            json.dumps(source_checksums, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "scans": qa_scans,
    }
    return targets, provenance


def compute_budget_local_variances(
    allocations: Mapping[str, Any],
    target_by_scan: Mapping[str, np.ndarray],
    *,
    support_frames_inclusive: Sequence[int],
) -> dict[str, dict[str, np.ndarray]]:
    """Compute allocated fit-segment target means/variances from training-role
    targets only; never used for fitting/selection or primary metric."""
    lo, hi = int(support_frames_inclusive[0]), int(support_frames_inclusive[1])
    support = np.arange(lo, hi + 1, dtype=np.int64)
    out: dict[str, dict[str, np.ndarray]] = {}
    for dataset_id, alloc in allocations.items():
        if not isinstance(alloc, dict) or "entries" not in alloc:
            raise ProductionLoaderError("allocation entry malformed", phase="budget_local_reference")
        pieces = []
        total = 0
        for entry in alloc["entries"]:
            scan_id = str(entry["scan_id"])
            if scan_id not in target_by_scan:
                raise ProductionLoaderError("training target missing for budget-local reference", phase="budget_local_reference")
            target = np.asarray(target_by_scan[scan_id], dtype=np.float64)
            start, end = int(entry["segment_start"]), int(entry["segment_end"])
            length = int(entry["length"])
            if not (0 <= start < end <= len(support) and end - start == length):
                raise ProductionLoaderError("allocation segment bounds invalid", phase="budget_local_reference")
            indices = support[start:end]
            if target.ndim != 2 or target.shape[1] != 64 or target.shape[0] <= int(indices.max()):
                raise ProductionLoaderError("training target shape invalid for budget-local reference", phase="budget_local_reference")
            pieces.append(target[indices])
            total += length
        if total != int(alloc["budget"]):
            raise ProductionLoaderError("allocation budget mismatch for budget-local reference", phase="budget_local_reference")
        joined = np.concatenate(pieces, axis=0)
        mean = joined.mean(axis=0)
        variance = joined.var(axis=0)
        if mean.shape != (64,) or variance.shape != (64,) or not np.isfinite(mean).all() or not np.isfinite(variance).all() or np.any(variance <= 1e-12):
            raise ProductionLoaderError("budget-local reference variance invalid", phase="budget_local_reference")
        out[str(dataset_id)] = {"mean": mean, "variance": variance}
    return out


def verify_budget_local_reference_archive(
    archive_path: Path,
    *,
    expected_archive_sha256: str,
    expected_archive_bytes: int | None,
    metadata_path: Path | None,
    expected_metadata_sha256: str | None,
    allocations_document: Mapping[str, Any],
    expected_allocations_sha256: str,
    support_frames_inclusive: Sequence[int],
    expected_allocation_count: int,
) -> dict[str, dict[str, np.ndarray]]:
    """Verify the frozen auxiliary budget-local reference archive and exact
    accepted-allocation correspondence.

    This archive is only a secondary scoring denominator (budget-local NMSE)
    and is never used for fitting, selection or the primary common-reference
    endpoint.  Both production frozen archives and synthetic fixture archives
    must satisfy exact dataset-ID/shape/hash/allocation coverage here; no
    training cache is reconstructed after target exposure.
    """
    archive_path = Path(archive_path)
    if not archive_path.is_file() or archive_path.is_symlink():
        raise ProductionLoaderError("budget-local reference archive missing/symlinked", phase="budget_local_reference")
    actual_archive_sha = _sha256(archive_path)
    if actual_archive_sha != str(expected_archive_sha256):
        raise ProductionLoaderError("budget-local reference archive SHA-256 mismatch", phase="budget_local_reference")
    actual_bytes = int(archive_path.stat().st_size)
    if expected_archive_bytes is not None and actual_bytes != int(expected_archive_bytes):
        raise ProductionLoaderError("budget-local reference archive byte size mismatch", phase="budget_local_reference")
    allocations = allocations_document.get("allocations")
    if not isinstance(allocations, Mapping) or len(allocations) != int(expected_allocation_count):
        raise ProductionLoaderError("accepted allocation coverage mismatch for frozen archive", phase="budget_local_reference")
    if metadata_path is None:
        raise ProductionLoaderError("budget-local reference metadata path required", phase="budget_local_reference")
    metadata_path = Path(metadata_path)
    if not metadata_path.is_file() or metadata_path.is_symlink():
        raise ProductionLoaderError("budget-local reference metadata missing/symlinked", phase="budget_local_reference")
    if expected_metadata_sha256 is None or _sha256(metadata_path) != str(expected_metadata_sha256):
        raise ProductionLoaderError("budget-local reference metadata SHA-256 mismatch", phase="budget_local_reference")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("schema") != "p5b0q-budget-local-reference-archive-v1":
        raise ProductionLoaderError("budget-local reference metadata schema mismatch", phase="budget_local_reference")
    if metadata.get("archive_sha256") != actual_archive_sha or int(metadata.get("archive_bytes", -1)) != actual_bytes:
        raise ProductionLoaderError("budget-local reference metadata archive binding mismatch", phase="budget_local_reference")
    if metadata.get("source_allocations_sha256") != str(expected_allocations_sha256):
        raise ProductionLoaderError("budget-local reference metadata accepted-allocation binding mismatch", phase="budget_local_reference")
    if list(metadata.get("support_frames_inclusive", [])) != [int(x) for x in support_frames_inclusive]:
        raise ProductionLoaderError("budget-local reference metadata support mismatch", phase="budget_local_reference")
    if int(metadata.get("allocation_count", -1)) != int(expected_allocation_count) or int(metadata.get("roi_count", -1)) != 64:
        raise ProductionLoaderError("budget-local reference metadata counts mismatch", phase="budget_local_reference")
    if metadata.get("training_role_only") is not True or metadata.get("locked_test_access") is not False or metadata.get("development_access") is not False:
        raise ProductionLoaderError("budget-local reference metadata role/scope flags invalid", phase="budget_local_reference")
    with np.load(archive_path, allow_pickle=False) as z:
        if set(z.files) != {"dataset_ids", "mean", "variance"}:
            raise ProductionLoaderError("budget-local reference archive keys invalid", phase="budget_local_reference")
        ids = [str(x) for x in np.asarray(z["dataset_ids"]).tolist()]
        means = np.asarray(z["mean"], dtype=np.float64)
        variances = np.asarray(z["variance"], dtype=np.float64)
    expected_ids = sorted(str(k) for k in allocations)
    if ids != expected_ids or len(ids) != len(set(ids)):
        raise ProductionLoaderError("budget-local reference dataset_id coverage/order differs from accepted allocations", phase="budget_local_reference")
    if means.shape != (len(expected_ids), 64) or variances.shape != (len(expected_ids), 64):
        raise ProductionLoaderError("budget-local reference shapes invalid", phase="budget_local_reference")
    if not (np.isfinite(means).all() and np.isfinite(variances).all()) or np.any(variances <= 1e-12):
        raise ProductionLoaderError("budget-local reference values nonfinite or near-zero variance", phase="budget_local_reference")
    ids_sha = hashlib.sha256(
        json.dumps(ids, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    if metadata.get("dataset_ids_sha256") not in (None, ids_sha):
        raise ProductionLoaderError("budget-local reference metadata dataset-ID digest mismatch", phase="budget_local_reference")
    if not isinstance(metadata.get("uses"), list) or "secondary_budget_local_nmse_only" not in metadata["uses"]:
        raise ProductionLoaderError("budget-local reference metadata uses declaration missing", phase="budget_local_reference")
    if metadata.get("forbidden_uses") != ["fitting", "model_selection", "primary_common_reference_endpoint"]:
        raise ProductionLoaderError("budget-local reference metadata forbidden uses declaration mismatch", phase="budget_local_reference")
    return {ds: {"mean": means[i], "variance": variances[i]} for i, ds in enumerate(ids)}
