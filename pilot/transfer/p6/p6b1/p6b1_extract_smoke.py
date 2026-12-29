#!/usr/bin/env python3
"""P6-B1 real-data extraction smoke gate job entry point (private outputs only).

Runs only on predeclared authorized training-role scans from the private
predeclaration. Extraction paths never import target loading code. Writes
private feature caches/receipts under P6B1_PRIVATE_ROOT and prints only
aggregate PASS/FAIL summary (no scan IDs/private paths).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from p6b1_common import (
    ALL_REQUIRED_VARIANTS,
    CHANNELS_19,
    CHANNELS_26,
    P6B1Error,
    P6A1_DIR,
    SUPPORT,
    SUPPORT_START,
    SUPPORT_STOP,
    WINDOW_SAMPLES,
    append_private_resource_event,
    load_private_predeclaration,
    measure_private_storage,
    sha256_file,
    verify_private_role_binding,
    verify_public_config,
    write_json,
    private_root_from_env,
)
import p6b1_extract as ex

if str(P6A1_DIR) not in sys.path:
    sys.path.insert(0, str(P6A1_DIR))


def _max_minus_x(a: np.ndarray, b: np.ndarray) -> float:
    return ex.max_abs_diff(a, b)


def synth_checks_f1(model, device) -> dict[str, Any]:
    import torch
    import p6a1_cbramod as adapter

    waves = ex._synthetic_waves(20261220)
    a = adapter.encode_pooled(waves, model, device, batch_size=16, autocast_cuda_fp16=True)
    b = adapter.encode_pooled(waves, model, device, batch_size=16, autocast_cuda_fp16=True)
    one = adapter.encode_pooled(waves[:1], model, device, batch_size=16, autocast_cuda_fp16=True)
    d_o = _max_minus_x(a["ordered4"], b["ordered4"])
    d_g = _max_minus_x(a["global"], b["global"])
    batch_o = _max_minus_x(a["ordered4"][:1], one["ordered4"])
    batch_g = _max_minus_x(a["global"][:1], one["global"])
    rng = np.random.default_rng(20261220)
    perm = rng.permutation(19)
    p = adapter.encode_pooled(waves[:, perm, :], model, device, batch_size=16, autocast_cuda_fp16=True)
    out = {
        "dtype": str(a["ordered4"].dtype),
        "finite": bool(np.isfinite(a["ordered4"]).all() and np.isfinite(a["global"]).all()),
        "repeat_max_abs_diff": max(d_o, d_g),
        "repeat_within_tolerance": bool(ex.within_tolerance(a["ordered4"], b["ordered4"], 1e-4, 1e-3) and ex.within_tolerance(a["global"], b["global"], 1e-4, 1e-3)),
        "batch1_vs_batchN_max_abs_diff": max(batch_o, batch_g),
        "batch_consistency_within_tolerance": bool(ex.within_tolerance(a["ordered4"][:1], one["ordered4"], 0.005, 0.01) and ex.within_tolerance(a["global"][:1], one["global"], 0.005, 0.01)),
        "channel_permutation_changes_output": bool(not ex.within_tolerance(p["ordered4"], a["ordered4"], 1e-4, 1e-4)),
        "parameter_state_unchanged": bool(adapter.state_fingerprint(model) == ex.EXPECTED_LOADED_STATE["F1"]),
    }
    if not all(bool(out[k]) for k in ("finite", "repeat_within_tolerance", "batch_consistency_within_tolerance", "channel_permutation_changes_output", "parameter_state_unchanged")):
        raise P6B1Error(f"CBraMod synthetic checks failed: {out}")
    return out


def synth_checks_f2(model, vocab, device) -> dict[str, Any]:
    import torch
    import p6a1_labram as adapter

    waves = ex._synthetic_waves(20261220)
    a = adapter.encode_pooled(waves, model, vocab, CHANNELS_19, device, batch_size=8, autocast_cuda_fp16=True)
    b = adapter.encode_pooled(waves, model, vocab, CHANNELS_19, device, batch_size=8, autocast_cuda_fp16=True)
    one = adapter.encode_pooled(waves[:1], model, vocab, CHANNELS_19, device, batch_size=8, autocast_cuda_fp16=True)
    d_o = _max_minus_x(a["ordered4"], b["ordered4"])
    d_g = _max_minus_x(a["global"], b["global"])
    batch_o = _max_minus_x(a["ordered4"][:1], one["ordered4"])
    batch_g = _max_minus_x(a["global"][:1], one["global"])
    rng = np.random.default_rng(20261220)
    perm = rng.permutation(19)
    p = adapter.encode_pooled(waves[:, perm, :], model, vocab, CHANNELS_19, device, batch_size=8, autocast_cuda_fp16=True)
    out = {
        "dtype": str(a["ordered4"].dtype),
        "finite": bool(np.isfinite(a["ordered4"]).all() and np.isfinite(a["global"]).all()),
        "repeat_max_abs_diff": max(d_o, d_g),
        "repeat_within_tolerance": bool(ex.within_tolerance(a["ordered4"], b["ordered4"], 1e-4, 1e-3) and ex.within_tolerance(a["global"], b["global"], 1e-4, 1e-3)),
        "batch1_vs_batchN_max_abs_diff": max(batch_o, batch_g),
        "batch_consistency_within_tolerance": bool(ex.within_tolerance(a["ordered4"][:1], one["ordered4"], 0.02, 0.02) and ex.within_tolerance(a["global"][:1], one["global"], 0.02, 0.02)),
        "channel_permutation_changes_output": bool(not ex.within_tolerance(p["ordered4"], a["ordered4"], 1e-4, 1e-4)),
        "parameter_state_unchanged": bool(adapter.state_fingerprint(model) == ex.EXPECTED_LOADED_STATE["F2"]),
    }
    if not all(bool(out[k]) for k in ("finite", "repeat_within_tolerance", "batch_consistency_within_tolerance", "channel_permutation_changes_output", "parameter_state_unchanged")):
        raise P6B1Error(f"LaBraM synthetic checks failed: {out}")
    return out


def synth_checks_m1(encoder, processor, model_info, device) -> dict[str, Any]:
    import torch
    import p6a1_ubm as adapter

    rng = np.random.default_rng(20261220)
    syn250 = rng.normal(scale=20.0, size=(19, int(120 * 250))).astype(np.float64)
    raw250 = adapter.make_raw_for_processor(syn250, sfreq=250.0)
    whole_inputs = processor(raw250, starts=[30.0], duration=16.0)
    whole = whole_inputs["x"].detach().cpu().numpy().astype(np.float32)
    halves_inputs = processor(raw250, starts=[30.0, 38.0], duration=8.0)
    halves = halves_inputs["x"].detach().cpu().numpy().astype(np.float32)
    positions = halves_inputs["channel_positions"].detach().cpu().numpy().astype(np.float32)
    half_ok = bool(halves.shape == (2, 19, 1600) and np.allclose(halves[0], whole[0, :, :1600], atol=1e-5, rtol=1e-4) and np.allclose(halves[1], whole[0, :, 1600:], atol=1e-5, rtol=1e-4))
    direct = adapter.montage_positions(CHANNELS_19)
    pos_ok = bool(np.allclose(positions[0], direct, atol=1e-6, rtol=0))
    syn_x = np.stack([halves[0], halves[1], halves[0] * 0.9 + 0.05, halves[1] * 0.8 - 0.03]).astype(np.float32)
    syn_pos = np.stack([positions[0], positions[0], positions[0], positions[0]]).astype(np.float32)
    tok_a = adapter.forward_tokens_batch(syn_x[:2], syn_pos[:2], encoder, device)
    tok_b = adapter.forward_tokens_batch(syn_x[:2], syn_pos[:2], encoder, device)
    tok_1 = adapter.forward_tokens_batch(syn_x[0:1], syn_pos[0:1], encoder, device)
    repeat_ok = bool(np.allclose(tok_a.cpu().numpy(), tok_b.cpu().numpy(), atol=1e-6, rtol=1e-5))
    batch_ok = bool(np.allclose(tok_a[0:1].cpu().numpy(), tok_1.cpu().numpy(), atol=0.02, rtol=0.01))
    state_ok = bool(adapter.state_fingerprint(encoder.model) == ex.EXPECTED_LOADED_STATE["M1"])
    out = {
        "processor_positions_match_direct_montage": pos_ok,
        "half_window_boundary_alignment": half_ok,
        "repeat_within_tolerance": repeat_ok,
        "batch1_vs_batch2_consistency": batch_ok,
        "parameter_state_unchanged": state_ok,
        "synthetic_token_shape": list(tok_a.shape),
        "finite": bool(torch.isfinite(tok_a).all().item()),
    }
    if not all(bool(out[k]) for k in ("processor_positions_match_direct_montage", "half_window_boundary_alignment", "repeat_within_tolerance", "batch1_vs_batch2_consistency", "parameter_state_unchanged", "finite")):
        raise P6B1Error(f"UBM synthetic checks failed: {out}")
    return out


def synth_checks_m2(model, source_root, device) -> dict[str, Any]:
    import torch
    import p6a1_brainof as adapter

    rng = np.random.default_rng(20261220)
    waves = rng.normal(scale=20.0, size=(2, 19, WINDOW_SAMPLES)).astype(np.float32)
    prep = adapter.transform_waves(waves, source_root)
    valid = prep["signals"][:, :950].reshape(2, 19, 50, 64).reshape(2, 19, 3200)
    zmean = float(np.max(np.abs(valid.mean(axis=-1))))
    zstd = float(np.max(np.abs(valid.std(axis=-1) - 1.0)))
    pad_ok = bool(np.all(prep["signals"][:, 950:] == 0) and np.all(prep["masks"][:, :950] == 1.0) and np.all(prep["masks"][:, 950:] == 0.0))
    a = adapter.encode_native(waves, model, source_root, device, batch_size=8)
    b = adapter.encode_native(waves, model, source_root, device, batch_size=8)
    one = adapter.encode_native(waves[:1], model, source_root, device, batch_size=8)
    perm = rng.permutation(19)
    p = adapter.encode_native(waves[:, perm, :], model, source_root, device, batch_size=8)
    out = {
        "finite": bool(np.isfinite(a).all()),
        "transform_zscore_ok": bool(zmean < 1e-5 and zstd < 1e-5),
        "padding_mask_ok": pad_ok,
        "head_is_identity": bool(isinstance(model.head, torch.nn.Identity)),
        "repeat_within_tolerance": bool(ex.within_tolerance(a, b, 1e-6, 1e-5)),
        "batch_consistency_within_tolerance": bool(ex.within_tolerance(a[:1], one, 1e-4, 1e-3)),
        "channel_permutation_changes_output": bool(not ex.within_tolerance(p, a, 1e-4, 1e-3)),
        "parameter_state_unchanged": bool(adapter.state_fingerprint(model) == ex.EXPECTED_LOADED_STATE["M2"]),
        "repeat_max_abs_diff": _max_minus_x(a, b),
        "batch1_vs_batchN_max_abs_diff": _max_minus_x(a[:1], one),
    }
    if not all(bool(out[k]) for k in ("finite", "transform_zscore_ok", "padding_mask_ok", "head_is_identity", "repeat_within_tolerance", "batch_consistency_within_tolerance", "channel_permutation_changes_output", "parameter_state_unchanged")):
        raise P6B1Error(f"Brain-OF synthetic checks failed: {out}")
    return out


def historical_parity_for_alias(
    alias: str,
    res: Mapping[str, Any],
    hist_bindings: Mapping[str, Any],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    refs = res.get("raw_26_full_for_parity") or {}
    if "C1_bridge26" in refs:
        info = hist_bindings[alias]["C1_bridge26"]
        with np.load(Path(info["path"]), allow_pickle=False) as z:
            spec = np.asarray(z[info.get("key", "spectral")])
        if spec.shape != (567, 26, 4, 5):
            raise P6B1Error(f"historical spectral cache shape invalid: {spec.shape}")
        hist_c1 = spec.transpose(0, 2, 1, 3).reshape(567, 520)
        par = ex.parity_metrics(refs["C1_bridge26"], hist_c1, atol=2e-5, rtol=0.0)
        if not par["within_tolerance"]:
            raise P6B1Error(f"historical C1 26ch parity failed: {par}")
        out["C1_bridge26"] = par
    if "c2_cov_bridge26" in refs:
        info = hist_bindings[alias]["C2_bridge26"]
        with np.load(Path(info["path"]), allow_pickle=False) as z:
            hist_cov = np.asarray(z[info.get("key", "features")])
        if hist_cov.shape != (567, 1404):
            raise P6B1Error(f"historical covariance cache shape invalid: {hist_cov.shape}")
        par = ex.parity_metrics(refs["c2_cov_bridge26"], hist_cov, atol=2e-5, rtol=2e-4)
        if not par["within_tolerance"]:
            raise P6B1Error(f"historical C2 cov 26ch parity failed: {par}")
        out["C2_cov_bridge26"] = par
    for fam, variant in (("F1", "F1_bridge26"), ("F2", "F2_bridge26")):
        if variant in refs:
            info = hist_bindings[alias][variant]
            with np.load(Path(info["path"]), allow_pickle=False) as z:
                key = info.get("key", "features")
                arr = np.asarray(z[key])
            if arr.shape != (567, 800):
                raise P6B1Error(f"historical {variant} cache shape invalid: {arr.shape}")
            if fam == "F1":
                atol, rtol = 2e-5, 0.0002
            else:
                atol, rtol = 0.001, 0.001
            par = ex.parity_metrics(refs[variant], arr, atol=atol, rtol=rtol)
            if not par["within_tolerance"]:
                raise P6B1Error(f"historical {variant} parity failed: {par}")
            out[variant] = par
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--job", required=True, choices=["conventional", "f1f2", "m1", "m2"])
    ap.add_argument("--no-repeat", action="store_true")
    args = ap.parse_args()
    job = args.job
    started = time.monotonic()
    cpu_start = time.process_time()
    verify_public_config()
    root = private_root_from_env()
    pre = load_private_predeclaration(root)
    rb = verify_private_role_binding(pre)
    bindings = rb["bindings_by_alias"]
    aliases = [f"smoke_{i}" for i in range(1, 4)]
    features_by_alias: dict[str, dict[str, np.ndarray]] = {a: {"support_frames": np.arange(SUPPORT_START, SUPPORT_STOP + 1, dtype=np.int64)} for a in aliases}
    scan_receipts: dict[str, Any] = {}
    model_details: dict[str, Any] = {}
    synthetic_details: dict[str, Any] = {}
    parity_by_alias: dict[str, Any] = {}
    gpu_peak = {"allocated_bytes": 0, "reserved_bytes": 0, "device": None, "torch_version": None}
    run_repeat = not args.no_repeat

    if job == "conventional":
        for alias in aliases:
            sid = str(bindings[alias]["scan_id"])
            res = ex.extract_conventional_scan(pre, rb, sid, run_repeat=run_repeat)
            parity_by_alias[alias] = historical_parity_for_alias(alias, res, rb["historical_parity_caches"])
            for k, v in res["features"].items():
                features_by_alias[alias][k] = v
            scan_receipts[alias] = {
                "support_checks": res["support_checks"],
                "repeat": res["repeat"],
                "historical_26ch_parity": parity_by_alias[alias],
                "elapsed_seconds": res["elapsed_seconds"],
                "target_source_opened": False,
            }
            print(f"conventional extracted {alias}", flush=True)
    elif job in ("f1f2", "m1", "m2"):
        import torch

        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise P6B1Error("exactly one allocated CUDA GPU is required")
        dev_name = torch.cuda.get_device_name(0)
        if "A6000" not in dev_name:
            raise P6B1Error("allocated GPU is not an A6000")
        device = torch.device("cuda")
        torch.cuda.reset_peak_memory_stats()
        gpu_peak["device"] = dev_name
        gpu_peak["torch_version"] = str(torch.__version__)
        if job == "f1f2":
            import p6a1_cbramod as cb_adapter
            import p6a1_labram as lb_adapter
            mp = rb["model_paths"]
            model, info = cb_adapter.load_cbramod(Path(mp["F1"]["source_root"]), Path(mp["F1"]["checkpoint"]), device)
            if info.get("loaded_state_sha256") != ex.EXPECTED_LOADED_STATE["F1"]:
                raise P6B1Error("CBraMod loaded-state hash mismatch")
            synthetic_details["F1"] = synth_checks_f1(model, device)
            model_details["F1"] = {"info": info, "source_contract_verified": True}
            for alias in aliases:
                sid = str(bindings[alias]["scan_id"])
                res = ex.extract_cbramod_scan(pre, rb, sid, Path(mp["F1"]["source_root"]), Path(mp["F1"]["checkpoint"]), model, info, device, run_repeat=run_repeat)
                parity_by_alias.setdefault(alias, {})["F1_bridge26"] = historical_parity_for_alias(alias, {"raw_26_full_for_parity": {"F1_bridge26": res["raw_26_full_for_parity"]["F1_bridge26"]}}, rb["historical_parity_caches"])["F1_bridge26"]
                for k, v in res["features"].items():
                    features_by_alias[alias][k] = v
                scan_receipts.setdefault(alias, {})["F1"] = {"support_checks": res["support_checks"], "repeat": res["repeat"], "historical_26ch_parity": parity_by_alias[alias]["F1_bridge26"], "elapsed_seconds": res["elapsed_seconds"], "target_source_opened": False}
                print(f"F1 extracted {alias}", flush=True)
            del model; gc.collect(); torch.cuda.empty_cache()
            model, info, vocab = lb_adapter.load_labram(Path(mp["F2"]["source_root"]), Path(mp["F2"]["checkpoint"]), device)
            if info.get("loaded_state_sha256") != ex.EXPECTED_LOADED_STATE["F2"] or not info.get("f02_fingerprint_matches_historical_audit"):
                raise P6B1Error("LaBraM loaded-state/f02 fingerprint mismatch")
            synthetic_details["F2"] = synth_checks_f2(model, vocab, device)
            model_details["F2"] = {"info": info, "source_contract_verified": True}
            for alias in aliases:
                sid = str(bindings[alias]["scan_id"])
                res = ex.extract_labram_scan(pre, rb, sid, Path(mp["F2"]["source_root"]), Path(mp["F2"]["checkpoint"]), model, info, vocab, device, run_repeat=run_repeat)
                parity_by_alias.setdefault(alias, {})["F2_bridge26"] = historical_parity_for_alias(alias, {"raw_26_full_for_parity": {"F2_bridge26": res["raw_26_full_for_parity"]["F2_bridge26"]}}, rb["historical_parity_caches"])["F2_bridge26"]
                for k, v in res["features"].items():
                    features_by_alias[alias][k] = v
                scan_receipts.setdefault(alias, {})["F2"] = {"support_checks": res["support_checks"], "repeat": res["repeat"], "historical_26ch_parity": parity_by_alias[alias]["F2_bridge26"], "elapsed_seconds": res["elapsed_seconds"], "target_source_opened": False}
                print(f"F2 extracted {alias}", flush=True)
            del model; gc.collect(); torch.cuda.empty_cache()
        elif job == "m1":
            import p6a1_ubm as adapter
            mp = rb["model_paths"]["M1"]
            encoder, info = adapter.load_ubm(Path(mp["source_root"]), Path(mp["local_folder"]), device)
            if info.get("loaded_state_sha256") != ex.EXPECTED_LOADED_STATE["M1"]:
                raise P6B1Error("UBM loaded-state hash mismatch")
            processor = adapter.make_processor(Path(mp["source_root"]), Path(mp["local_folder"]))
            synthetic_details["M1"] = synth_checks_m1(encoder, processor, info, device)
            model_details["M1"] = {"info": info, "source_contract_verified": True}
            for alias in aliases:
                sid = str(bindings[alias]["scan_id"])
                res = ex.extract_ubm_scan(pre, rb, sid, Path(mp["source_root"]), Path(mp["local_folder"]), encoder, info, processor, device, run_repeat=run_repeat)
                for k, v in res["features"].items():
                    features_by_alias[alias][k] = v
                scan_receipts.setdefault(alias, {})["M1"] = {"support_checks": res["support_checks"], "repeat": res["repeat"], "processor_positions_match_direct_montage": res["processor_positions_match_direct_montage"], "elapsed_seconds": res["elapsed_seconds"], "target_source_opened": False}
                print(f"M1 extracted {alias}", flush=True)
            del encoder, processor; gc.collect(); torch.cuda.empty_cache()
        elif job == "m2":
            import p6a1_brainof as adapter
            mp = rb["model_paths"]["M2"]
            model, info = adapter.load_brainof(Path(mp["source_root"]), Path(mp["checkpoint"]), device)
            if info.get("loaded_state_sha256") != ex.EXPECTED_LOADED_STATE["M2"]:
                raise P6B1Error("Brain-OF loaded-state hash mismatch")
            synthetic_details["M2"] = synth_checks_m2(model, Path(mp["source_root"]), device)
            model_details["M2"] = {"info": info, "source_contract_verified": True}
            for alias in aliases:
                sid = str(bindings[alias]["scan_id"])
                res = ex.extract_brainof_scan(pre, rb, sid, Path(mp["source_root"]), Path(mp["checkpoint"]), model, info, device, run_repeat=run_repeat)
                for k, v in res["features"].items():
                    features_by_alias[alias][k] = v
                scan_receipts.setdefault(alias, {})["M2"] = {"support_checks": res["support_checks"], "repeat": res["repeat"], "elapsed_seconds": res["elapsed_seconds"], "target_source_opened": False}
                print(f"M2 extracted {alias}", flush=True)
            del model; gc.collect(); torch.cuda.empty_cache()
        gpu_peak["allocated_bytes"] = int(torch.cuda.max_memory_allocated())
        gpu_peak["reserved_bytes"] = int(torch.cuda.max_memory_reserved())

    # Write partial cache per alias and metadata.
    cache_records = {}
    for alias in aliases:
        out_dir = root / "smoke" / "features" / alias
        out_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        npz_path = out_dir / f"{job}.npz"
        if npz_path.exists():
            raise P6B1Error(f"refusing to overwrite existing extraction cache {alias}/{job}.npz")
        with npz_path.open("wb") as stream:
            np.savez(stream, **features_by_alias[alias])
        os.chmod(npz_path, 0o600)
        meta = {
            "schema": "p6b1-smoke-feature-partial-v1",
            "job": job,
            "alias": alias,
            "variant_keys": sorted(k for k in features_by_alias[alias] if k != "support_frames"),
            "support_frames_first_last": [SUPPORT_START, SUPPORT_STOP],
            "bytes": npz_path.stat().st_size,
            "sha256": sha256_file(npz_path),
            "target_source_opened": False,
        }
        write_json(out_dir / f"{job}.meta.json", meta, private=True)
        cache_records[alias] = {
            "relative_path": f"smoke/features/{alias}/{job}.npz",
            "bytes": meta["bytes"],
            "sha256": meta["sha256"],
            "variant_keys": meta["variant_keys"],
        }

    usage = resource.getrusage(resource.RUSAGE_SELF)
    wall = time.monotonic() - started
    runtime = {
        "wall_seconds": float(wall),
        "process_cpu_seconds": float(time.process_time() - cpu_start),
        "user_cpu_seconds": float(usage.ru_utime),
        "sys_cpu_seconds": float(usage.ru_stime),
        "max_rss_kb": int(usage.ru_maxrss),
        "allocated_cpu_cores_for_accounting": 1,
        "allocated_cpu_core_hours_wall_based": float(wall / 3600.0),
        "allocated_gpu_hours_wall_based": float(wall / 3600.0) if job in ("f1f2", "m1", "m2") else 0.0,
        "gpu_count": 1 if job in ("f1f2", "m1", "m2") else 0,
        "gpu_peak": gpu_peak,
        "private_storage_current": measure_private_storage(root),
    }
    receipt = {
        "schema": "p6b1-extraction-job-private-v1",
        "job": job,
        "families": {"conventional": ["C1", "C2"], "f1f2": ["F1", "F2"], "m1": ["M1"], "m2": ["M2"]}[job],
        "scan_aliases": aliases,
        "run_repeat": bool(run_repeat),
        "cache_records": cache_records,
        "scan_receipts": scan_receipts,
        "historical_parity_by_alias": parity_by_alias,
        "model_details": model_details,
        "synthetic_checks": synthetic_details,
        "runtime": runtime,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "executable_public_marker": "isolated_or_project_venv",
        },
        "target_source_opened": False,
        "development_access": False,
        "locked_test_access": False,
    }
    receipt_path = root / "smoke" / "extraction" / f"{job}.json"
    write_json(receipt_path, receipt, private=True)
    append_private_resource_event(root, {
        "phase": "smoke_extraction",
        "job": job,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "wall_seconds": float(wall),
        "allocated_cpu_core_hours": float(wall / 3600.0),
        "allocated_gpu_hours": float(wall / 3600.0) if job in ("f1f2", "m1", "m2") else 0.0,
        "success": True,
    })
    print(json.dumps({
        "status": "PASS",
        "job": job,
        "scan_aliases": aliases,
        "cache_file_count": len(aliases),
        "wall_seconds": round(float(wall), 3),
        "process_cpu_seconds": round(runtime["process_cpu_seconds"], 3),
        "max_rss_kb": runtime["max_rss_kb"],
        "gpu_peak_allocated_bytes": gpu_peak["allocated_bytes"],
        "target_source_opened": False,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
