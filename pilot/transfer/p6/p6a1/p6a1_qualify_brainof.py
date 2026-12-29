"""P6-A1 GPU qualification for Brain-OF Base."""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

import numpy as np
import torch

from p6a1_common import (
    CHANNELS_19,
    CONFIG_PATH,
    PRIVATE_ROOT,
    WINDOW_SAMPLES,
    authorized_scan_ids,
    load_private_allowlist,
    sha256_file,
    verify_config_frozen,
    write_json,
)
from p6a1_data import DataContractError, load_raw_eeg_only, release_centered_waveforms
from p6a1_historical_support import support_metadata_checks


def metrics(a: np.ndarray, b: np.ndarray, atol: float, rtol: float) -> dict[str, Any]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise DataContractError("shape mismatch")
    diff = a - b
    return {
        "shape": list(a.shape),
        "max_abs_diff": float(np.max(np.abs(diff))),
        "relative_rmse": float(np.linalg.norm(diff) / max(float(np.linalg.norm(b)), 1e-12)),
        "atol": atol,
        "rtol": rtol,
        "within_tolerance": bool(np.allclose(a, b, atol=atol, rtol=rtol)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=PRIVATE_ROOT / "qualification" / "M2_brainof")
    args = parser.parse_args()
    started = time.monotonic()
    cpu_start = time.process_time()
    verify_config_frozen()
    load_private_allowlist()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise DataContractError("exactly one allocated CUDA GPU is required")
    device_name = torch.cuda.get_device_name(0)
    if "A6000" not in device_name:
        raise DataContractError(f"allocated GPU is not A6000: {device_name}")
    device = torch.device("cuda")
    import p6a1_brainof as adapter

    torch.cuda.reset_peak_memory_stats()
    model, info = adapter.load_brainof(args.source_root, args.checkpoint, device)
    rng = np.random.default_rng(20261219)
    waves = rng.normal(scale=20.0, size=(2, 19, WINDOW_SAMPLES)).astype(np.float32)
    t0 = time.monotonic()
    prep = adapter.transform_waves(waves, args.source_root)
    # Verify official DataTransform per-channel z-score and padding contract.
    valid_signal = prep["signals"][:, :950].reshape(2, 19, 50, 64).reshape(2, 19, 3200)
    zmean_max = float(np.max(np.abs(valid_signal.mean(axis=-1))))
    zstd_dev = float(np.max(np.abs(valid_signal.std(axis=-1) - 1.0)))
    padding_zero = bool(np.all(prep["signals"][:, 950:] == 0))
    masks_valid = bool(np.all(prep["masks"][:, :950] == 1.0) and np.all(prep["masks"][:, 950:] == 0.0))
    a = adapter.encode_native(waves, model, args.source_root, device, batch_size=8)
    b = adapter.encode_native(waves, model, args.source_root, device, batch_size=8)
    one = adapter.encode_native(waves, model, args.source_root, device, batch_size=1)
    out: dict[str, Any] = {
        "data_transform": {
            "signal_shape": list(prep["signals"].shape),
            "mask_shape": list(prep["masks"].shape),
            "valid_tokens": int(prep["valid_tokens"]),
            "padding_meta": prep["padding_meta"],
            "per_channel_zscore_mean_max_abs": zmean_max,
            "per_channel_zscore_std_dev_from_one_max": zstd_dev,
            "padding_zero": padding_zero,
            "mask_valid_950_zero_after": masks_valid,
        },
        "output_shape": list(a.shape),
        "output_dtype": str(a.dtype),
        "finite": bool(np.isfinite(a).all()),
        "head_is_identity": bool(isinstance(model.head, torch.nn.Identity)),
        "repeat_max_abs_diff": float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))),
        "batch1_vs_batchN_max_abs_diff": float(np.max(np.abs(a.astype(np.float64) - one.astype(np.float64)))),
        "synthetic_elapsed_seconds": time.monotonic() - t0,
    }
    out["repeat_within_tolerance"] = metrics(a, b, atol=1e-6, rtol=1e-5)["within_tolerance"]
    out["batch_consistency"] = metrics(a, one, atol=1e-4, rtol=1e-3)
    perm = rng.permutation(19)
    perm_out = adapter.encode_native(waves[:, perm, :], model, args.source_root, device, batch_size=8)
    out["channel_permutation_changes_output"] = bool(
        not np.allclose(perm_out, a, atol=1e-4, rtol=1e-3)
    )
    out["channel_permutation_max_abs_diff"] = float(np.max(np.abs(perm_out.astype(np.float64) - a.astype(np.float64))))
    out["parameter_state_unchanged"] = bool(adapter.state_fingerprint(model) == info["loaded_state_sha256"])
    if not (
        out["finite"]
        and out["repeat_within_tolerance"]
        and out["batch_consistency"]["within_tolerance"]
        and out["channel_permutation_changes_output"]
        and out["parameter_state_unchanged"]
        and padding_zero
        and masks_valid
        and out["head_is_identity"]
        and zmean_max < 1e-5
        and zstd_dev < 1e-5
    ):
        raise DataContractError(f"Brain-OF synthetic checks failed: {out}")
    # Real authorized scan qualification (3 slots).
    scan_ids = list(authorized_scan_ids())
    features: dict[str, np.ndarray] = {}
    slots: dict[str, Any] = {}
    for slot_index, scan_id in enumerate(scan_ids, 1):
        slot = f"slot_{slot_index}"
        slot_started = time.monotonic()
        loaded = load_raw_eeg_only(scan_id, channels="19")
        checks = support_metadata_checks(loaded)
        waves = release_centered_waveforms(loaded["eeg_microvolts"], loaded["support_ends"])
        if waves.shape != (501, 19, WINDOW_SAMPLES) or not np.isfinite(waves).all():
            raise DataContractError("Brain-OF support waves invalid")
        feats = adapter.encode_native(waves, model, args.source_root, device, batch_size=8)
        if feats.shape != (501, 256) or not np.isfinite(feats).all():
            raise DataContractError("Brain-OF native feature shape/finiteness invalid")
        # True repeated extraction: fresh source decode and second full
        # same-batch-composition inference pass.
        loaded_repeat = load_raw_eeg_only(scan_id, channels="19")
        waves_repeat = release_centered_waveforms(
            loaded_repeat["eeg_microvolts"], loaded_repeat["support_ends"]
        )
        raw_repeat_identical = bool(
            np.array_equal(loaded["eeg_microvolts"], loaded_repeat["eeg_microvolts"])
            and np.array_equal(loaded["support_ends"], loaded_repeat["support_ends"])
            and np.array_equal(waves, waves_repeat)
        )
        if not raw_repeat_identical:
            raise DataContractError("Brain-OF repeated raw waveform extraction is not deterministic")
        rep = adapter.encode_native(
            waves_repeat, model, args.source_root, device, batch_size=8
        )
        rep_metric = metrics(feats, rep, atol=1e-6, rtol=1e-5)
        if not rep_metric["within_tolerance"]:
            raise DataContractError("Brain-OF real repeated extraction consistency failed")
        features[f"{slot}_native_256"] = feats
        stds = feats.astype(np.float64).std(axis=0)
        slots[slot] = {
            "support_checks": checks,
            "shape": list(feats.shape),
            "feature_sanity": {
                "finite": True,
                "min_dim_std": float(np.min(stds)),
                "mean_dim_std": float(np.mean(stds)),
                "zero_variance_dimensions": int(np.sum(stds == 0)),
            },
            "repeated_extraction_consistency": {
                "mode": "fresh_decode_plus_second_full_same_batch_inference",
                "frame_count": 501,
                "raw_waveforms_identical": raw_repeat_identical,
                "frame_count_note": "outputs are native 256-d per frame",
                **rep_metric,
            },
            "track_B_note": "Track B common release-derived input collapses to the same official DataTransform path for Brain-OF; no dataset-specific TUAB/LEMON filter imposed",
            "temporal_bin_output_available": False,
            "target_source_opened": False,
            "elapsed_seconds": time.monotonic() - slot_started,
        }
        print(f"M2 Brain-OF qualified {slot} ({slot_index}/3)", flush=True)
    features["support_frames"] = np.arange(33, 534, dtype=np.int64)
    args.output_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    feature_path = args.output_dir / "features.npz"
    with feature_path.open("wb") as stream:
        np.savez_compressed(stream, **features)
    if adapter.state_fingerprint(model) != info["loaded_state_sha256"]:
        raise DataContractError("Brain-OF parameter state changed across qualification")
    usage = resource.getrusage(resource.RUSAGE_SELF)
    receipt = {
        "schema": "p6a1-brainof-qualification-v1",
        "stage": "P6-A1",
        "model_id": "M2",
        "model_info": info,
        "synthetic_checks": out,
        "slots": slots,
        "feature_file": {
            "relative_path": str(feature_path.relative_to(PRIVATE_ROOT)),
            "bytes": feature_path.stat().st_size,
            "sha256": sha256_file(feature_path),
            "keys": sorted(features),
        },
        "peak_gpu_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_gpu_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "runtime": {
            "wall_seconds": time.monotonic() - started,
            "process_cpu_seconds": time.process_time() - cpu_start,
            "user_cpu_seconds": usage.ru_utime,
            "sys_cpu_seconds": usage.ru_stime,
            "max_rss_kb": int(usage.ru_maxrss),
            "allocated_cpu_cores_for_accounting": 1,
            "gpu_count": 1,
            "gpu_model": device_name,
        },
        "config_sha256": sha256_file(CONFIG_PATH),
        "target_source_opened": False,
        "target_values_decoded": False,
        "development_access": False,
        "locked_test_access": False,
    }
    write_json(args.output_dir / "receipt.json", receipt, private=True)
    print(json.dumps({"status": "PASS", "runtime": receipt["runtime"], "feature_sha256": receipt["feature_file"]["sha256"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
