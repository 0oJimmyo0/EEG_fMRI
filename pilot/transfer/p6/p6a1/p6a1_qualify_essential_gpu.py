"""P6-A1 GPU qualification for essential foundation models CBraMod and LaBraM."""
from __future__ import annotations

import argparse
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
    CHANNELS_26,
    CONFIG_PATH,
    PRIVATE_ROOT,
    ROOT,
    WINDOW_SAMPLES,
    authorized_scan_ids,
    load_json,
    load_private_allowlist,
    sha256_file,
    verify_config_frozen,
    write_json,
)
from p6a1_data import (
    DataContractError,
    load_raw_eeg_only,
    release_centered_waveforms,
)
from p6a1_historical_support import support_metadata_checks

STAGE_D_MANIFEST_REL = ".work/runs/stage-d-v1/upstream-extraction.json"
PRIVATE_MANIFEST_REL = ".work/runs/t1-transfer/private-training-manifest-v8.json"


def parity_metrics(actual: np.ndarray, reference: np.ndarray, atol: float, rtol: float) -> dict[str, Any]:
    a = np.asarray(actual, dtype=np.float64)
    r = np.asarray(reference, dtype=np.float64)
    if a.shape != r.shape or not (np.isfinite(a).all() and np.isfinite(r).all()):
        raise DataContractError("parity arrays shape/finiteness invalid")
    diff = a - r
    denom = float(np.linalg.norm(a) * np.linalg.norm(r))
    result = {
        "shape": list(a.shape),
        "max_abs_diff": float(np.max(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "relative_rmse": float(np.linalg.norm(diff) / max(float(np.linalg.norm(r)), 1e-12)),
        "cosine": float(np.sum(a * r) / denom) if denom > 0 else 1.0,
        "tolerance": {"atol": atol, "rtol": rtol},
        "tolerance_fail_elements": int(np.sum(~np.isclose(a, r, atol=atol, rtol=rtol))),
    }
    result["within_tolerance"] = bool(result["tolerance_fail_elements"] == 0)
    return result


def syn_checks_cbramod(model, device, adapter, info, batch_size=16) -> dict[str, Any]:
    rng = np.random.default_rng(20261219)
    waves = rng.normal(scale=20.0, size=(2, 19, WINDOW_SAMPLES)).astype(np.float32)
    t0 = time.monotonic()
    a = adapter.encode_pooled(waves, model, device, batch_size=batch_size)
    b = adapter.encode_pooled(waves, model, device, batch_size=batch_size)
    one = adapter.encode_pooled(waves, model, device, batch_size=1)
    tokens = adapter.forward_tokens(waves, model, device, batch_size=batch_size)
    out: dict[str, Any] = {
        "input_shape": list(waves.shape),
        "ordered_shape": list(a["ordered4"].shape),
        "global_shape": list(a["global"].shape),
        "dtype": str(a["ordered4"].dtype),
        "finite": bool(np.isfinite(a["ordered4"]).all() and np.isfinite(a["global"]).all()),
        "token_shape": list(tokens.shape),
        "token_finite": bool(torch.isfinite(tokens).all().item()),
        "repeat_ordered_max_abs_diff": float(np.max(np.abs(a["ordered4"].astype(np.float64) - b["ordered4"].astype(np.float64)))),
        "repeat_global_max_abs_diff": float(np.max(np.abs(a["global"].astype(np.float64) - b["global"].astype(np.float64)))),
        "batch1_vs_batchN_ordered_max_abs_diff": float(np.max(np.abs(a["ordered4"].astype(np.float64) - one["ordered4"].astype(np.float64)))),
        "batch1_vs_batchN_global_max_abs_diff": float(np.max(np.abs(a["global"].astype(np.float64) - one["global"].astype(np.float64)))),
        "synthetic_elapsed_seconds": time.monotonic() - t0,
    }
    out["repeat_within_tolerance"] = bool(
        out["repeat_ordered_max_abs_diff"] <= 1e-4 + 1e-3 * float(np.max(np.abs(a["ordered4"])))
        and out["repeat_global_max_abs_diff"] <= 1e-4 + 1e-3 * float(np.max(np.abs(a["global"])))
    )
    out["batch_consistency_within_tolerance"] = bool(
        np.allclose(a["ordered4"], one["ordered4"], atol=5e-3, rtol=1e-2)
        and np.allclose(a["global"], one["global"], atol=5e-3, rtol=1e-2)
    )
    # architecture-appropriate channel permutation: CBraMod has learned
    # channel-positional conv kernel, so permuting input channels without a
    # corresponding position remap must change the output (detect ignored order).
    perm = rng.permutation(19)
    p = adapter.encode_pooled(waves[:, perm, :], model, device, batch_size=batch_size)
    out["channel_permutation_changes_output"] = bool(
        not np.allclose(p["ordered4"], a["ordered4"], atol=1e-4, rtol=1e-4)
    )
    out["channel_permutation_max_abs_diff"] = float(
        np.max(np.abs(p["ordered4"].astype(np.float64) - a["ordered4"].astype(np.float64)))
    )
    # temporal-position perturbation: first-4s burst should affect earlier token
    # time positions more than last-4s burst and vice versa.
    base = rng.normal(scale=5.0, size=(1, 19, WINDOW_SAMPLES)).astype(np.float32)
    tgrid = np.arange(WINDOW_SAMPLES, dtype=np.float32) / 200.0
    burst = (100.0 * np.sin(2.0 * np.pi * 8.0 * tgrid)).astype(np.float32)
    first = base.copy()
    first[:, :, :800] += burst[:800]
    last = base.copy()
    last[:, :, 2400:] += burst[2400:]
    tok_base = adapter.forward_tokens(base, model, device, batch_size=1).reshape(1, 19, 16, 200).mean(dim=1)
    tok_first = adapter.forward_tokens(first, model, device, batch_size=1).reshape(1, 19, 16, 200).mean(dim=1)
    tok_last = adapter.forward_tokens(last, model, device, batch_size=1).reshape(1, 19, 16, 200).mean(dim=1)
    d_first = (tok_first - tok_base).abs().mean(dim=2).reshape(4, 4).mean(dim=1).cpu().numpy()
    d_last = (tok_last - tok_base).abs().mean(dim=2).reshape(4, 4).mean(dim=1).cpu().numpy()
    out["perturbation_first4s_bin_diff_means"] = [float(x) for x in d_first]
    out["perturbation_last4s_bin_diff_means"] = [float(x) for x in d_last]
    out["temporal_mapping_first_burst_stronger_in_first_bin"] = bool(d_first[0] > d_last[0])
    out["temporal_mapping_last_burst_stronger_in_last_bin"] = bool(d_last[3] > d_first[3])
    out["parameter_state_unchanged"] = bool(adapter.state_fingerprint(model) == info["loaded_state_sha256"])
    if not all(bool(out[k]) for k in ("finite", "token_finite", "repeat_within_tolerance", "batch_consistency_within_tolerance", "channel_permutation_changes_output", "parameter_state_unchanged")):
        raise DataContractError("CBraMod synthetic checks failed: " + str({k: v for k, v in out.items() if isinstance(v, bool) and not v}))
    return out


def syn_checks_labram(model, vocab, device, adapter, info, batch_size=8) -> dict[str, Any]:
    rng = np.random.default_rng(20261219)
    waves = rng.normal(scale=20.0, size=(2, 19, WINDOW_SAMPLES)).astype(np.float32)
    t0 = time.monotonic()
    a = adapter.encode_pooled(waves, model, vocab, CHANNELS_19, device, batch_size=batch_size)
    b = adapter.encode_pooled(waves, model, vocab, CHANNELS_19, device, batch_size=batch_size)
    one = adapter.encode_pooled(waves, model, vocab, CHANNELS_19, device, batch_size=1)
    tokens = adapter.forward_tokens(waves, model, vocab, CHANNELS_19, device, batch_size=batch_size)
    out: dict[str, Any] = {
        "input_shape": list(waves.shape),
        "ordered_shape": list(a["ordered4"].shape),
        "global_shape": list(a["global"].shape),
        "dtype": str(a["ordered4"].dtype),
        "finite": bool(np.isfinite(a["ordered4"]).all() and np.isfinite(a["global"]).all()),
        "token_shape": list(tokens.shape),
        "token_finite": bool(torch.isfinite(tokens).all().item()),
        "repeat_ordered_max_abs_diff": float(np.max(np.abs(a["ordered4"].astype(np.float64) - b["ordered4"].astype(np.float64)))),
        "repeat_global_max_abs_diff": float(np.max(np.abs(a["global"].astype(np.float64) - b["global"].astype(np.float64)))),
        "batch1_vs_batchN_ordered_max_abs_diff": float(np.max(np.abs(a["ordered4"].astype(np.float64) - one["ordered4"].astype(np.float64)))),
        "batch1_vs_batchN_global_max_abs_diff": float(np.max(np.abs(a["global"].astype(np.float64) - one["global"].astype(np.float64)))),
        "synthetic_elapsed_seconds": time.monotonic() - t0,
    }
    out["repeat_within_tolerance"] = bool(
        out["repeat_ordered_max_abs_diff"] <= 1e-4 + 1e-3 * float(np.max(np.abs(a["ordered4"])))
        and out["repeat_global_max_abs_diff"] <= 1e-4 + 1e-3 * float(np.max(np.abs(a["global"])))
    )
    out["batch_consistency_tolerance"] = {"atol": 0.02, "rtol": 0.02}
    out["batch_consistency_within_tolerance"] = bool(
        np.allclose(a["ordered4"], one["ordered4"], atol=0.02, rtol=0.02)
        and np.allclose(a["global"], one["global"], atol=0.02, rtol=0.02)
    )
    perm = rng.permutation(19)
    waves_perm = waves[:, perm, :]
    channels_perm = [CHANNELS_19[i] for i in perm]
    p_equiv = adapter.encode_pooled(waves_perm, model, vocab, channels_perm, device, batch_size=batch_size)
    p_wrong = adapter.encode_pooled(waves_perm, model, vocab, CHANNELS_19, device, batch_size=batch_size)
    out["channel_permutation_tolerance"] = {"atol": 0.02, "rtol": 0.02}
    out["channel_permutation_with_matching_channel_map_equivariant"] = bool(
        np.allclose(p_equiv["ordered4"], a["ordered4"], atol=0.02, rtol=0.02)
        and np.allclose(p_equiv["global"], a["global"], atol=0.02, rtol=0.02)
    )
    out["channel_permutation_with_matching_map_max_abs_diff"] = float(
        np.max(np.abs(p_equiv["ordered4"].astype(np.float64) - a["ordered4"].astype(np.float64)))
    )
    out["channel_permutation_without_map_changes_output"] = bool(
        not np.allclose(p_wrong["ordered4"], a["ordered4"], atol=1e-4, rtol=1e-4)
    )
    base = rng.normal(scale=5.0, size=(1, 19, WINDOW_SAMPLES)).astype(np.float32)
    tgrid = np.arange(WINDOW_SAMPLES, dtype=np.float32) / 200.0
    burst = (100.0 * np.sin(2.0 * np.pi * 8.0 * tgrid)).astype(np.float32)
    first = base.copy()
    first[:, :, :800] += burst[:800]
    last = base.copy()
    last[:, :, 2400:] += burst[2400:]
    tok_base = adapter.forward_tokens(base, model, vocab, CHANNELS_19, device, batch_size=1).reshape(1, 19, 16, 200).mean(dim=1)
    tok_first = adapter.forward_tokens(first, model, vocab, CHANNELS_19, device, batch_size=1).reshape(1, 19, 16, 200).mean(dim=1)
    tok_last = adapter.forward_tokens(last, model, vocab, CHANNELS_19, device, batch_size=1).reshape(1, 19, 16, 200).mean(dim=1)
    d_first = (tok_first - tok_base).abs().mean(dim=2).reshape(4, 4).mean(dim=1).cpu().numpy()
    d_last = (tok_last - tok_base).abs().mean(dim=2).reshape(4, 4).mean(dim=1).cpu().numpy()
    out["perturbation_first4s_bin_diff_means"] = [float(x) for x in d_first]
    out["perturbation_last4s_bin_diff_means"] = [float(x) for x in d_last]
    out["temporal_mapping_first_burst_stronger_in_first_bin"] = bool(d_first[0] > d_last[0])
    out["temporal_mapping_last_burst_stronger_in_last_bin"] = bool(d_last[3] > d_first[3])
    out["parameter_state_unchanged"] = bool(adapter.state_fingerprint(model) == info["loaded_state_sha256"])
    if not all(bool(out[k]) for k in ("finite", "token_finite", "repeat_within_tolerance", "batch_consistency_within_tolerance", "channel_permutation_with_matching_channel_map_equivariant", "channel_permutation_without_map_changes_output", "parameter_state_unchanged")):
        raise DataContractError("LaBraM synthetic checks failed: " + str({k: v for k, v in out.items() if isinstance(v, bool) and not v}))
    return out


def resolve_cbramod_historical(scan_id: str, private_manifest: dict[str, Any]) -> tuple[Path, str]:
    expected = private_manifest["records"][scan_id]["features"]["pretrained_cbramod"]["sha256"]
    candidates = [
        ROOT / ".work/runs/unebolt-pilot/cbramod-upstream" / f"{scan_id}.npz",
        ROOT / ".work/runs/primary-cohort-p0/cbramod-missing-retry1" / f"pretrained-{scan_id}.npz",
    ]
    for path in candidates:
        if path.is_file() and sha256_file(path) == expected:
            return path, expected
    raise DataContractError("CBraMod historical feature cache not found or checksum mismatch")


def real_slot_checks(
    model_name: str,
    model,
    vocab,
    device,
    adapter,
    *,
    batch_size: int,
    parities_tolerance: tuple[float, float],
    private_manifest: dict[str, Any],
    stage_manifest: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    scan_ids = list(authorized_scan_ids())
    features: dict[str, np.ndarray] = {}
    slots: dict[str, Any] = {}
    for slot_index, scan_id in enumerate(scan_ids, 1):
        slot = f"slot_{slot_index}"
        t0 = time.monotonic()
        loaded = load_raw_eeg_only(scan_id, channels="19")
        checks = support_metadata_checks(loaded)
        waves = release_centered_waveforms(loaded["eeg_microvolts"], loaded["support_ends"])
        if waves.shape != (501, 19, WINDOW_SAMPLES) or not np.isfinite(waves).all():
            raise DataContractError("enriched 19ch support waves invalid")
        # True repeated extraction: fresh source decode/waveform construction and a
        # second full same-batch-composition inference pass. Cross-batch subset
        # comparisons are covered separately by the synthetic batch-consistency
        # check with its own predeclared tolerance; repeat determinism requires the
        # identical batch composition so fp16 reduction order cannot differ.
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
            raise DataContractError("repeated raw waveform extraction is not deterministic")
        if model_name == "F1":
            pooled = adapter.encode_pooled(waves, model, device, batch_size=batch_size)
            repeated = adapter.encode_pooled(waves, model, device, batch_size=batch_size)
        else:
            pooled = adapter.encode_pooled(waves, model, vocab, CHANNELS_19, device, batch_size=batch_size)
            repeated = adapter.encode_pooled(waves, model, vocab, CHANNELS_19, device, batch_size=batch_size)
        ordered, glob = pooled["ordered4"], pooled["global"]
        if ordered.shape != (501, 800) or glob.shape != (501, 200):
            raise DataContractError("19ch pooled feature shape mismatch")
        if not (np.isfinite(ordered).all() and np.isfinite(glob).all()):
            raise DataContractError("nonfinite 19ch pooled features")
        repeat_diff_o = float(np.max(np.abs(ordered.astype(np.float64) - repeated["ordered4"].astype(np.float64))))
        repeat_diff_g = float(np.max(np.abs(glob.astype(np.float64) - repeated["global"].astype(np.float64))))
        if repeat_diff_o > 1e-4 + 1e-3 * float(np.max(np.abs(ordered))) or repeat_diff_g > 1e-4 + 1e-3 * float(np.max(np.abs(glob))):
            raise DataContractError("real-scan repeated extraction consistency failed")
        features[f"{slot}_ordered4"] = ordered
        features[f"{slot}_global"] = glob
        # 26-channel historical cache parity, read-only.
        loaded26 = load_raw_eeg_only(scan_id, channels="26")
        waves26 = release_centered_waveforms(loaded26["eeg_microvolts"], loaded26["trigger_samples"])
        if waves26.shape != (567, 26, WINDOW_SAMPLES):
            raise DataContractError("26ch historical waves invalid")
        if model_name == "F1":
            pooled26 = adapter.encode_pooled(waves26, model, device, batch_size=batch_size)
            hist_path, hist_sha = resolve_cbramod_historical(scan_id, private_manifest)
            with np.load(hist_path, allow_pickle=False) as z:
                hist = np.asarray(z["features"])
                if not (np.array_equal(z["frames"], loaded26["frames"]) and np.array_equal(z["triggers"], loaded26["trigger_samples"])):
                    raise DataContractError("historical CBraMod frame/trigger alignment mismatch")
        else:
            pooled26 = adapter.encode_pooled(waves26, model, vocab, CHANNELS_26, device, batch_size=batch_size)
            hist_path = ROOT / ".work/runs/stage-d-v1/upstream" / f"{scan_id}-pooled.npz"
            entry = stage_manifest["runs"][scan_id]
            hist_sha = sha256_file(hist_path)
            if hist_sha != entry["pooled"]:
                raise DataContractError("historical LaBraM pooled cache checksum mismatch")
            with np.load(hist_path, allow_pickle=False) as z:
                hist = np.asarray(z["temporal"])
                if not (np.array_equal(z["frames"], loaded26["frames"]) and np.array_equal(z["trigger_samples"], loaded26["trigger_samples"])):
                    raise DataContractError("historical LaBraM frame/trigger alignment mismatch")
        if hist.shape != (567, 800) or pooled26["ordered4"].shape != (567, 800):
            raise DataContractError("historical 26ch parity shape mismatch")
        parity = parity_metrics(pooled26["ordered4"], hist, parities_tolerance[0], parities_tolerance[1])
        if not parity["within_tolerance"]:
            raise DataContractError(f"historical 26ch parity failed for {slot}: {parity}")
        ordered_np64 = ordered.astype(np.float64)
        stds = ordered_np64.std(axis=0)
        slots[slot] = {
            "support_checks": checks,
            "shapes": {"ordered4": list(ordered.shape), "global": list(glob.shape), "tokens26_expected": [567, 800] if model_name == "F1" else [567, 416, 200]},
            "feature_sanity": {
                "finite": True,
                "min_dim_std": float(np.min(stds)),
                "mean_dim_std": float(np.mean(stds)),
                "zero_variance_dimensions": int(np.sum(stds == 0)),
                "global_all_finite": True,
            },
            "repeated_extraction_consistency": {
                "mode": "fresh_decode_plus_second_full_same_batch_inference",
                "frame_count": 501,
                "raw_waveforms_identical": raw_repeat_identical,
                "ordered4_max_abs_diff": repeat_diff_o,
                "global_max_abs_diff": repeat_diff_g,
                "tolerance": {"atol": 1e-4, "rtol": 1e-3},
                "within_tolerance": True,
            },
            "historical_26ch_ordered4_parity": parity,
            "historical_cache_sha256": hist_sha,
            "target_source_opened": False,
            "elapsed_seconds": time.monotonic() - t0,
        }
        print(f"{model_name} qualified {slot} ({slot_index}/3)", flush=True)
    features["support_frames"] = np.arange(33, 534, dtype=np.int64)
    return features, slots


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default="F1,F2")
    parser.add_argument("--cbramod-source", type=Path)
    parser.add_argument("--cbramod-checkpoint", type=Path)
    parser.add_argument("--labram-source", type=Path)
    parser.add_argument("--labram-checkpoint", type=Path)
    parser.add_argument("--output-root", type=Path, default=PRIVATE_ROOT / "qualification")
    args = parser.parse_args()
    verify_config_frozen()
    load_private_allowlist()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise DataContractError("exactly one allocated CUDA GPU is required")
    device_name = torch.cuda.get_device_name(0)
    if "A6000" not in device_name:
        raise DataContractError(f"allocated GPU is not A6000: {device_name}")
    device = torch.device("cuda")
    if torch.get_autocast_dtype("cuda") != torch.float16:
        raise DataContractError("default CUDA autocast dtype is not float16")
    started = time.monotonic()
    cpu_start = time.process_time()
    stage_manifest_path = ROOT / STAGE_D_MANIFEST_REL
    if sha256_file(stage_manifest_path) != "a7b1558b969158b4268c4c72480e4a7449362b16742d6e051ad63773ce37f9ee":
        raise DataContractError("historical Stage-D manifest hash mismatch")
    stage_manifest = load_json(stage_manifest_path)
    private_manifest = load_json(ROOT / PRIVATE_MANIFEST_REL)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    summary: dict[str, Any] = {
        "schema": "p6a1-essential-gpu-qualification-v1",
        "stage": "P6-A1",
        "gpu_name": device_name,
        "cuda_runtime": str(torch.version.cuda),
        "torch_version": torch.__version__,
        "autocast_default_dtype": str(torch.get_autocast_dtype("cuda")),
        "config_sha256": sha256_file(CONFIG_PATH),
        "target_source_opened": False,
        "target_values_decoded": False,
        "development_access": False,
        "locked_test_access": False,
        "models": {},
    }
    for model_name in models:
        if model_name == "F1":
            import p6a1_cbramod as adapter

            if args.cbramod_source is None or args.cbramod_checkpoint is None:
                raise DataContractError("CBraMod source/checkpoint arguments required")
            torch.cuda.reset_peak_memory_stats()
            model, info = adapter.load_cbramod(args.cbramod_source, args.cbramod_checkpoint, device)
            synth = syn_checks_cbramod(model, device, adapter, info, batch_size=16)
            features, slots = real_slot_checks(
                "F1", model, None, device, adapter, batch_size=16,
                parities_tolerance=(2e-5, 2e-4),
                private_manifest=private_manifest, stage_manifest=stage_manifest,
            )
            if adapter.state_fingerprint(model) != info["loaded_state_sha256"]:
                raise DataContractError("CBraMod parameter state changed across qualification")
            outdir = args.output_root / "F1_cbramod"
            slug = "F1_cbramod"
            del model
            torch.cuda.empty_cache()
        elif model_name == "F2":
            import p6a1_labram as adapter

            if args.labram_source is None or args.labram_checkpoint is None:
                raise DataContractError("LaBraM source/checkpoint arguments required")
            torch.cuda.reset_peak_memory_stats()
            model, info, vocab = adapter.load_labram(args.labram_source, args.labram_checkpoint, device)
            if not info["f02_fingerprint_matches_historical_audit"]:
                raise DataContractError("LaBraM state fingerprint differs from F0.2 historical audit")
            synth = syn_checks_labram(model, vocab, device, adapter, info, batch_size=8)
            features, slots = real_slot_checks(
                "F2", model, vocab, device, adapter, batch_size=8,
                parities_tolerance=(1e-3, 1e-3),
                private_manifest=private_manifest, stage_manifest=stage_manifest,
            )
            if adapter.state_fingerprint(model) != info["loaded_state_sha256"]:
                raise DataContractError("LaBraM parameter state changed across qualification")
            outdir = args.output_root / "F2_labram"
            slug = "F2_labram"
            del model
            torch.cuda.empty_cache()
        else:
            raise DataContractError(f"unsupported essential model {model_name}")
        outdir.mkdir(parents=True, exist_ok=True, mode=0o700)
        feature_path = outdir / "features.npz"
        with feature_path.open("wb") as stream:
            np.savez_compressed(stream, **features)
        peak_alloc = int(torch.cuda.max_memory_allocated())
        peak_reserved = int(torch.cuda.max_memory_reserved())
        summary["models"][model_name] = {
            "model_info": info,
            "synthetic_checks": synth,
            "slots": slots,
            "feature_file": {
                "relative_path": str(feature_path.relative_to(PRIVATE_ROOT)),
                "bytes": feature_path.stat().st_size,
                "sha256": sha256_file(feature_path),
                "keys": sorted(features),
            },
            "peak_gpu_allocated_bytes": peak_alloc,
            "peak_gpu_reserved_bytes": peak_reserved,
            "model_elapsed_seconds": time.monotonic() - started,
        }
        write_json(outdir / "receipt.json", summary["models"][model_name] | {"model_id": model_name, "model_metadata": info, "config_sha256": summary["config_sha256"]}, private=True)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    summary["runtime"] = {
        "wall_seconds": time.monotonic() - started,
        "process_cpu_seconds": time.process_time() - cpu_start,
        "user_cpu_seconds": usage.ru_utime,
        "sys_cpu_seconds": usage.ru_stime,
        "max_rss_kb": int(usage.ru_maxrss),
        "allocated_cpu_cores_for_accounting": 1,
        "gpu_count": 1,
        "gpu_model": device_name,
    }
    write_json(args.output_root / "essential_gpu_receipt.json", summary, private=True)
    print(json.dumps({"status": "PASS", "models": models, "runtime": summary["runtime"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
