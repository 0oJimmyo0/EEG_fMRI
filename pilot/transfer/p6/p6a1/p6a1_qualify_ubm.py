"""P6-A1 GPU qualification for Universal Brain Model Base."""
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
    FS_HZ,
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
from p6a1_pooling import independent_ubm_global, independent_ubm_ordered2, ubm_poolings


def parity_or_close(a: np.ndarray, b: np.ndarray, atol: float, rtol: float) -> dict[str, Any]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise DataContractError("array shapes differ")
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
    parser.add_argument("--local-folder", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=PRIVATE_ROOT / "qualification" / "M1_ubm")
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
    import p6a1_ubm as adapter

    torch.cuda.reset_peak_memory_stats()
    encoder, info = adapter.load_ubm(args.source_root, args.local_folder, device)
    processor = adapter.make_processor(args.source_root, args.local_folder)
    direct_coords = adapter.montage_positions(CHANNELS_19)
    coord_sha = hashlib.sha256(direct_coords.astype(np.float64).tobytes()).hexdigest()
    # Processor attribute/provenance summary (no hidden assumptions).
    tokenizer = processor.neuro
    processor_summary = {
        "neuro_extractor_class": type(tokenizer).__name__,
        "frequency_hz": float(getattr(tokenizer, "frequency", -1)),
        "filter": list(getattr(tokenizer, "filter", []) or []),
        "notch_filter": list(getattr(tokenizer, "notch_filter", []) or []),
        "filter_method": str(getattr(tokenizer, "filter_method", None)),
        "scaler": str(getattr(tokenizer, "scaler", None)),
        "clamp": float(getattr(tokenizer, "clamp", float("nan"))),
        "store_dtype": str(getattr(tokenizer, "store_dtype", None)),
        "offset": float(getattr(tokenizer, "offset", float("nan"))),
        "positions_extractor": type(processor.positions).__name__ if processor.positions is not None else None,
    }
    # --- synthetic alignment / positions / pooling checks ---
    rng = np.random.default_rng(20261219)
    # Synthetic 120-s 250-Hz raw long enough for official 0.1-Hz FIR processing
    # (official Processor order: notch/band -> resample -> RobustScaler).
    syn250 = rng.normal(scale=20.0, size=(19, int(120 * 250))).astype(np.float64)
    raw250 = adapter.make_raw_for_processor(syn250, sfreq=250.0)
    whole_inputs = processor(raw250, starts=[30.0], duration=16.0)
    whole = whole_inputs["x"].detach().cpu().numpy().astype(np.float32)
    halves_inputs = processor(raw250, starts=[30.0, 38.0], duration=8.0)
    halves = halves_inputs["x"].detach().cpu().numpy().astype(np.float32)
    positions = halves_inputs["channel_positions"].detach().cpu().numpy().astype(np.float32)
    if whole.shape != (1, 19, 3200) or halves.shape != (2, 19, 1600):
        raise DataContractError("synthetic UBM window shape mismatch")
    if positions.shape != (2, 19, 3) or not np.isfinite(positions).all():
        raise DataContractError("synthetic UBM positions invalid")
    half_match = {
        "whole_shape": list(whole.shape),
        "half_shape": list(halves.shape),
        "first_half_max_abs_diff_vs_whole": float(np.max(np.abs(halves[0] - whole[0, :, :1600]))),
        "second_half_max_abs_diff_vs_whole": float(np.max(np.abs(halves[1] - whole[0, :, 1600:]))),
    }
    half_match["within_tolerance"] = bool(
        half_match["first_half_max_abs_diff_vs_whole"] <= 1e-5 + 1e-4 * float(np.max(np.abs(whole)))
        and half_match["second_half_max_abs_diff_vs_whole"] <= 1e-5 + 1e-4 * float(np.max(np.abs(whole)))
    )
    if not half_match["within_tolerance"]:
        raise DataContractError(f"UBM half-window boundary alignment failed: {half_match}")
    coord_parity = parity_or_close(positions[0], direct_coords, atol=1e-6, rtol=0)
    if not coord_parity["within_tolerance"]:
        raise DataContractError(f"UBM Processor positions differ from montage positions: {coord_parity}")
    # Synthetic encoder / pooling tests on 2 half-window pairs (4 windows).
    syn_x = np.stack([halves[0], halves[1], halves[0] * 0.9 + 0.05, halves[1] * 0.8 - 0.03]).astype(np.float32)
    syn_pos = np.stack([positions[0], positions[0], positions[0], positions[0]]).astype(np.float32)
    tokens = adapter.forward_tokens_batch(syn_x, syn_pos, encoder, device)
    if tuple(tokens.shape) != (4, 304, 768) or not torch.isfinite(tokens).all():
        raise DataContractError(f"UBM synthetic token output invalid {tuple(tokens.shape)}")
    # Independent pooling reference for the two actual synthetic half-window pairs.
    # Pair 1 uses windows 0 and 1; pair 2 uses windows 2 and 3.
    half0_tokens = tokens[[0, 2]].cpu().numpy()
    half1_tokens = tokens[[1, 3]].cpu().numpy()
    ref_ordered = independent_ubm_ordered2(half0_tokens, half1_tokens)
    ref_global = independent_ubm_global(half0_tokens, half1_tokens)
    pool_ordered = ubm_poolings(half0_tokens, half1_tokens)["ordered2"]
    pool_global = ubm_poolings(half0_tokens, half1_tokens)["global"]
    synthetic_checks: dict[str, Any] = {
        "processor_summary": processor_summary,
        "direct_montage_positions_sha256": coord_sha,
        "direct_montage_positions_shape": list(direct_coords.shape),
        "direct_montage_positions_min_max": [float(direct_coords.min()), float(direct_coords.max())],
        "processor_vs_montage_positions": coord_parity,
        "half_window_boundary_alignment": half_match,
        "synthetic_token_shape": list(tokens.shape),
        "synthetic_token_dtype": str(tokens.dtype),
        "synthetic_token_finite": True,
        "pooling_ordered_vs_independent_reference": parity_or_close(pool_ordered, ref_ordered, atol=1e-6, rtol=1e-5),
        "pooling_global_vs_independent_reference": parity_or_close(pool_global, ref_global, atol=1e-6, rtol=1e-5),
        "ordered_dimension": int(pool_ordered.shape[1]),
        "global_dimension": int(pool_global.shape[1]),
    }
    # Determinism, batch-1 vs batch-2 consistency.
    tokens_batch2_a = adapter.forward_tokens_batch(syn_x[:2], syn_pos[:2], encoder, device)
    tokens_batch2_b = adapter.forward_tokens_batch(syn_x[:2], syn_pos[:2], encoder, device)
    tokens_b1 = adapter.forward_tokens_batch(syn_x[0:1], syn_pos[0:1], encoder, device)
    synthetic_checks["repeat_determinism"] = parity_or_close(
        tokens_batch2_a.cpu().numpy(), tokens_batch2_b.cpu().numpy(), atol=1e-6, rtol=1e-5
    )
    synthetic_checks["batch1_vs_batch2_consistency"] = parity_or_close(
        tokens_batch2_a[0:1].cpu().numpy(), tokens_b1.cpu().numpy(), atol=0.02, rtol=0.01
    )
    synthetic_checks["batch1_vs_batch2_consistency"]["tolerance_basis"] = (
        "config v4 M1 batch_consistency: official neuraltrain 0.5.0 CUDA Ampere "
        "varlen attention uses torch.bfloat16 q,k,v internally"
    )
    # Channel permutation with matched positions should be equivariant for token-mean pooling.
    perm = rng.permutation(19)
    syn_x_perm = syn_x[:, perm, :]
    syn_pos_perm = syn_pos[:, perm, :]
    tokens_perm = adapter.forward_tokens_batch(syn_x_perm, syn_pos_perm, encoder, device)
    h0p = tokens_perm[[0, 2]].cpu().numpy()
    h1p = tokens_perm[[1, 3]].cpu().numpy()
    perm_ordered = ubm_poolings(h0p, h1p)["ordered2"]
    perm_global = ubm_poolings(h0p, h1p)["global"]
    synthetic_checks["channel_permutation_tolerance"] = {"atol": 0.02, "rtol": 0.01}
    synthetic_checks["channel_permutation_with_positions_ordered"] = parity_or_close(
        perm_ordered, pool_ordered, atol=0.02, rtol=0.01
    )
    synthetic_checks["channel_permutation_with_positions_global"] = parity_or_close(
        perm_global, pool_global, atol=0.02, rtol=0.01
    )
    # Temporal half-order fixture: swapping the two halves swaps ordered2 halves
    # but leaves global mean unchanged.
    swap_x = np.stack([syn_x[1], syn_x[0], syn_x[3], syn_x[2]]).astype(np.float32)
    swap_pos = np.stack([syn_pos[1], syn_pos[0], syn_pos[3], syn_pos[2]]).astype(np.float32)
    tokens_swap = adapter.forward_tokens_batch(swap_x, swap_pos, encoder, device)
    swap_h0 = tokens_swap[[0, 2]].cpu().numpy()
    swap_h1 = tokens_swap[[1, 3]].cpu().numpy()
    swap_ordered = ubm_poolings(swap_h0, swap_h1)["ordered2"]
    swap_global = ubm_poolings(swap_h0, swap_h1)["global"]
    synthetic_checks["half_swap_ordered_order_sensitive"] = bool(
        np.allclose(swap_ordered[:, :768], pool_ordered[:, 768:], atol=1e-4, rtol=1e-3)
        and np.allclose(swap_ordered[:, 768:], pool_ordered[:, :768], atol=1e-4, rtol=1e-3)
    )
    synthetic_checks["half_swap_global_invariant"] = parity_or_close(
        swap_global, pool_global, atol=1e-4, rtol=1e-3
    )
    # Exact ordered2 first/second halves are distinct (no accidental reversal/duplication).
    synthetic_checks["ordered_halves_distinct"] = bool(
        not np.allclose(pool_ordered[:, :768], pool_ordered[:, 768:], atol=1e-5, rtol=1e-4)
    )
    synthetic_checks["parameter_state_unchanged"] = bool(adapter.state_fingerprint(encoder.model) == info["loaded_state_sha256"])
    for key in ("processor_vs_montage_positions", "half_window_boundary_alignment", "pooling_ordered_vs_independent_reference", "pooling_global_vs_independent_reference", "repeat_determinism", "batch1_vs_batch2_consistency", "channel_permutation_with_positions_ordered", "channel_permutation_with_positions_global", "half_swap_global_invariant"):
        if not synthetic_checks[key]["within_tolerance"]:
            raise DataContractError(f"UBM synthetic check failed: {key}")
    for key in ("half_swap_ordered_order_sensitive", "ordered_halves_distinct", "parameter_state_unchanged"):
        if not synthetic_checks[key]:
            raise DataContractError(f"UBM synthetic check failed: {key}")
    # --- real authorized scan qualification (3 slots) ---
    scan_ids = list(authorized_scan_ids())
    features: dict[str, np.ndarray] = {}
    slots: dict[str, Any] = {}
    for slot_index, scan_id in enumerate(scan_ids, 1):
        slot = f"slot_{slot_index}"
        slot_started = time.monotonic()
        loaded = load_raw_eeg_only(scan_id, channels="19")
        checks = support_metadata_checks(loaded)
        source_raw = adapter.make_raw_for_processor(loaded["source_eeg_microvolts"], sfreq=250.0)
        prep = adapter.preprocess_halves(source_raw, loaded["support_ends"], processor)
        x = prep["x"]
        pos = prep["channel_positions"]
        if not np.allclose(pos[0], direct_coords, atol=1e-6, rtol=0):
            raise DataContractError("real-scan UBM positions differ from montage coordinates")
        pooled = adapter.encode_pooled_from_halves(x, pos, encoder, device, batch_frames=8)
        ordered, glob = pooled["ordered2"], pooled["global"]
        if ordered.shape != (501, 1536) or glob.shape != (501, 768):
            raise DataContractError("UBM real pooled feature dimension mismatch")
        if not (np.isfinite(ordered).all() and np.isfinite(glob).all()):
            raise DataContractError("UBM real features nonfinite")
        # True repeated extraction: fresh source decode, fresh official Processor
        # preprocessing, and a second full same-batch-composition inference pass.
        loaded_repeat = load_raw_eeg_only(scan_id, channels="19")
        source_raw_repeat = adapter.make_raw_for_processor(
            loaded_repeat["source_eeg_microvolts"], sfreq=250.0
        )
        prep_repeat = adapter.preprocess_halves(
            source_raw_repeat, loaded_repeat["support_ends"], processor
        )
        raw_repeat_identical = bool(
            np.array_equal(loaded["source_eeg_microvolts"], loaded_repeat["source_eeg_microvolts"])
            and np.array_equal(prep["starts_seconds"], prep_repeat["starts_seconds"])
            and np.array_equal(x, prep_repeat["x"])
            and np.array_equal(pos, prep_repeat["channel_positions"])
        )
        if not raw_repeat_identical:
            raise DataContractError("UBM repeated preprocessing is not deterministic")
        repeated = adapter.encode_pooled_from_halves(
            prep_repeat["x"], prep_repeat["channel_positions"], encoder, device, batch_frames=8
        )
        rep_o = parity_or_close(ordered, repeated["ordered2"], atol=1e-6, rtol=1e-5)
        rep_g = parity_or_close(glob, repeated["global"], atol=1e-6, rtol=1e-5)
        if not (rep_o["within_tolerance"] and rep_g["within_tolerance"]):
            raise DataContractError("UBM real repeated extraction consistency failed")
        # Track B feasibility smoke on the first authorized slot (one frame, no cache).
        track_b = None
        if slot_index == 1:
            waves_tb = release_centered_waveforms(loaded["eeg_microvolts"], loaded["support_ends"][:1])[0]
            x_tb = np.stack([waves_tb[:, :1600] / 100.0, waves_tb[:, 1600:] / 100.0]).astype(np.float32)
            pos_tb = np.stack([direct_coords, direct_coords]).astype(np.float32)
            tok_tb = adapter.forward_tokens_batch(x_tb, pos_tb, encoder, device)
            track_b = {
                "input_shape": list(x_tb.shape),
                "token_shape": list(tok_tb.shape),
                "token_finite": bool(torch.isfinite(tok_tb).all().item()),
                "output_std": float(tok_tb.std().item()),
                "note": "Track B sensitivity feasibility smoke only; no extra model-specific filter/robust scaling; out-of-distribution amplitude risk documented",
            }
        features[f"{slot}_ordered2"] = ordered
        features[f"{slot}_global"] = glob
        stds = ordered.astype(np.float64).std(axis=0)
        slots[slot] = {
            "support_checks": checks,
            "shapes": {"ordered2": list(ordered.shape), "global": list(glob.shape)},
            "feature_sanity": {
                "finite": True,
                "min_dim_std": float(np.min(stds)),
                "mean_dim_std": float(np.mean(stds)),
                "zero_variance_dimensions": int(np.sum(stds == 0)),
            },
            "repeated_extraction_consistency": {
                "mode": "fresh_decode_fresh_processor_plus_second_full_same_batch_inference",
                "frame_count": 501,
                "raw_preprocessed_waveforms_and_positions_identical": raw_repeat_identical,
                "ordered2": rep_o,
                "global": rep_g,
            },
            "track_B_feasibility": track_b,
            "target_source_opened": False,
            "elapsed_seconds": time.monotonic() - slot_started,
            "processor_window_count": int(x.shape[0]),
        }
        print(f"M1 UBM qualified {slot} ({slot_index}/3)", flush=True)
    features["support_frames"] = np.arange(33, 534, dtype=np.int64)
    args.output_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    feature_path = args.output_dir / "features.npz"
    with feature_path.open("wb") as stream:
        np.savez_compressed(stream, **features)
    if adapter.state_fingerprint(encoder.model) != info["loaded_state_sha256"]:
        raise DataContractError("UBM parameter state changed across qualification")
    usage = resource.getrusage(resource.RUSAGE_SELF)
    receipt = {
        "schema": "p6a1-ubm-qualification-v1",
        "stage": "P6-A1",
        "model_id": "M1",
        "model_info": info,
        "processor_summary": processor_summary,
        "synthetic_checks": synthetic_checks,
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
