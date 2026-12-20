#!/usr/bin/env python3
"""Target-free extraction of P6-C architecture-matched random 19ch ordered encoders.

Extracts 800-d ordered19ch features (support frames 33..533 inclusive) for all
authorized 15 training-role scans from a frozen P6-C random encoder built from
official pinned source without any checkpoint load. Reuses the exact P6-A1
Track A preprocessing/channel/context/precision contracts via p6b1_data and
p6a1 adapters, performs fresh-decode repeat extraction on every scan, verifies
state immutability/finiteness/geometry, writes private feature caches and
private per-encoder receipts. Never opens targets.
"""
from __future__ import annotations

import argparse
import datetime
import gc
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[3]
P6B1_DIR = WORKTREE / "pilot/transfer/p6/p6b1"
P6A1_DIR = WORKTREE / "pilot/transfer/p6/p6a1"
for _d in (str(HERE), str(P6B1_DIR), str(P6A1_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from p6a1_common import CHANNELS_19, WINDOW_SAMPLES
from p6c_common import (
    ARCHITECTURES,
    ENCODER_SPECS,
    P6C_CONFIG_PATH,
    P6CError,
    RANDOM_SEEDS,
    SUPPORT_COUNT,
    SUPPORT_START,
    SUPPORT_STOP,
    append_p6c_resource_event,
    load_json,
    load_p6c_predeclaration,
    sha256_file,
    verify_p6c_config,
    verify_p6c_preaccess_freeze,
    verify_p6c_role_binding,
    write_json,
)
from p6c_random import build_random_encoder, encode_random_pooled, state_fingerprint, verify_official_source

import p6b1_data as b1data

TOL_REPEAT = {"F1": (1e-4, 1e-3), "F2": (1e-4, 1e-3)}


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _support_checks(loaded: dict[str, Any]) -> dict[str, Any]:
    checks = {
        "source_checksums_verified_before_decode": True,
        "source_sampling_hz_250": True,
        "sampling_hz_200": True,
        "frames_567_contiguous": bool(len(loaded["frames"]) == 567 and np.all(np.diff(loaded["frames"]) == 1)),
        "frame_labels_first_last": [int(loaded["frames"][0]), int(loaded["frames"][-1])],
        "support_rows_33_533": bool(len(loaded["support_frames"]) == 501 and int(loaded["support_frames"][0]) == 33 and int(loaded["support_frames"][-1]) == 533),
        "support_frame_labels_first_last": [int(loaded["support_frame_labels"][0]), int(loaded["support_frame_labels"][-1])],
        "channel_order_exact": bool(list(loaded["channels_used"]) == list(CHANNELS_19)),
        "channel_count": int(len(loaded["channels_used"])),
        "all_finite_source_eeg": bool(np.isfinite(loaded["eeg_microvolts"]).all()),
        "target_source_opened": False,
    }
    if not all([
        checks["source_checksums_verified_before_decode"], checks["source_sampling_hz_250"],
        checks["sampling_hz_200"], checks["frames_567_contiguous"], checks["support_rows_33_533"],
        checks["channel_order_exact"], checks["channel_count"] == 19, checks["all_finite_source_eeg"],
        checks["support_frame_labels_first_last"] == [41, 541], checks["frame_labels_first_last"] == [8, 574],
    ]):
        raise P6CError(f"extraction support geometry/contract check failed: {checks}")
    return checks


def _max_abs(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def _max_rel(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64); bb = np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(aa - bb)) / max(float(np.max(np.abs(bb))), 1e-12))


def _write_feature_cache(root: Path, alias: str, encoder_id: str, features: np.ndarray, meta: dict[str, Any]) -> dict[str, Any]:
    out_dir = root / "features" / alias
    out_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    npz_path = out_dir / f"{encoder_id}.npz"
    meta_path = out_dir / f"{encoder_id}.meta.json"
    if npz_path.exists() or npz_path.is_symlink() or meta_path.exists() or meta_path.is_symlink():
        raise P6CError(f"refusing to overwrite existing feature cache/meta for {alias}/{encoder_id}")
    tmp_path = out_dir / f".{encoder_id}.tmp.npz"
    if tmp_path.exists():
        raise P6CError("stale temporary feature cache exists")
    arr = np.ascontiguousarray(features, dtype=np.float32)
    if arr.shape != (SUPPORT_COUNT, 800) or not np.isfinite(arr).all():
        raise P6CError("feature array invalid before cache write")
    support = np.arange(SUPPORT_START, SUPPORT_STOP + 1, dtype=np.int64)
    with tmp_path.open("wb") as stream:
        np.savez(stream, support_frames=support, features=arr)
    os.chmod(tmp_path, 0o600)
    sha = sha256_file(tmp_path)
    size = int(tmp_path.stat().st_size)
    os.replace(tmp_path, npz_path)
    full_meta = dict(meta)
    full_meta.update({
        "bytes": size, "sha256": sha,
        "support_frames_first_last": [SUPPORT_START, SUPPORT_STOP],
        "shape": [SUPPORT_COUNT, 800], "dtype": "float32",
        "npz_keys": ["features", "support_frames"],
    })
    write_json(meta_path, full_meta, private=True)
    return {"bytes": size, "sha256": sha, "meta_path_relative": f"features/{alias}/{encoder_id}.meta.json",
            "cache_path_relative": f"features/{alias}/{encoder_id}.npz"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arch", choices=list(ARCHITECTURES), default=None)
    ap.add_argument("--encoder-id", default=None)
    ap.add_argument("--private-root", type=Path, default=None)
    args = ap.parse_args()
    if args.encoder_id is None and args.arch is None:
        raise P6CError("specify --arch or --encoder-id")
    if args.encoder_id is not None:
        if args.encoder_id not in ENCODER_SPECS:
            raise P6CError("unknown P6-C encoder id")
        if args.arch is not None and args.arch != ENCODER_SPECS[args.encoder_id]["architecture"]:
            raise P6CError("--arch conflicts with --encoder-id")
        encoders = [args.encoder_id]
    else:
        encoders = [f"{args.arch}_random_seed{s}" for s in RANDOM_SEEDS]
    started = time.monotonic(); cpu_start = time.process_time()
    root = args.private_root.resolve() if args.private_root else Path(os.environ["P6C_PRIVATE_ROOT"]).resolve()
    success = False
    error_msg = None
    try:
        verify_p6c_config()
        verify_p6c_preaccess_freeze()
        if not root.is_dir() or root.is_symlink():
            raise P6CError("P6-C private root missing/symlinked")
        pre = load_p6c_predeclaration(root)
        rb = verify_p6c_role_binding(pre, verify_pretrained_reuse_hashes=False)
        qual_path = HERE / "P6C_TASK1_QUALIFICATION_RECEIPT.json"
        indep_path = HERE / "P6C_TASK1_INDEPENDENT_VERIFICATION_RECEIPT.json"
        qual = load_json(qual_path); indep = load_json(indep_path)
        if qual.get("verification_passed") is not True or qual.get("config_sha256") != sha256_file(P6C_CONFIG_PATH):
            raise P6CError("Task-1 qualification receipt not PASS/fresh")
        if (indep.get("verification_passed") is not True or indep.get("config_sha256") != sha256_file(P6C_CONFIG_PATH)
                or indep.get("qualification_receipt_sha256") != sha256_file(qual_path)):
            raise P6CError("Task-1 independent verification receipt not PASS/fresh")
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise P6CError("exactly one allocated CUDA GPU required for random extraction")
        dev_name = torch.cuda.get_device_name(0)
        if "A6000" not in dev_name:
            raise P6CError("allocated GPU is not A6000")
        device = torch.device("cuda")
        torch.cuda.reset_peak_memory_stats()
        aliases = list(rb["all_scan_aliases"])
        if len(aliases) != 15:
            raise P6CError("extraction requires all 15 authorized training-role aliases")
        allowed_scans = set(rb["allowlist_scans"])
        meta_release = rb["release_metadata"]
        model_paths = rb["model_paths"]
        expected_fp = rb["expected_encoder_fingerprints"]
        job_tag = str(os.environ.get("SLURM_JOB_ID") or "local")
        encoder_summaries: dict[str, Any] = {}
        for encoder_id in encoders:
            spec = ENCODER_SPECS[encoder_id]
            arch = spec["architecture"]; seed = spec["seed"]; variant = spec["variant"]
            arch_spec = qual["encoders"][encoder_id]
            if arch_spec["state_fingerprint_sha256"] != expected_fp[encoder_id]:
                raise P6CError("predeclaration encoder fingerprint differs from Task-1 qualification receipt")
            # Preflight refuse overwrite across all aliases/receipt.
            for alias in aliases:
                d = root / "features" / alias
                if (d / f"{encoder_id}.npz").exists() or (d / f"{encoder_id}.meta.json").exists():
                    raise P6CError(f"existing feature cache/meta for {alias}/{encoder_id}; refusing overwrite")
            enc_receipt_path = root / "extraction" / f"{encoder_id}.json"
            if enc_receipt_path.exists() or enc_receipt_path.is_symlink():
                raise P6CError(f"existing extraction receipt for {encoder_id}; refusing overwrite")
            mp = model_paths[arch]
            source_root = Path(mp["source_root"]); checkpoint = Path(mp["checkpoint"])
            source_info = verify_official_source(arch, source_root)
            if arch == "F1" and source_info.get("source_revision") != "b9e961003214326972c567eff390e75b0287e32a":
                raise P6CError("F1 source revision mismatch")
            if arch == "F2":
                import p6a1_labram as lb_adapter
                vocab = lb_adapter.source_channel_vocabulary(source_root / "utils.py")
                vocab_hash = __import__("hashlib").sha256(",".join(vocab).encode("utf-8")).hexdigest()
            else:
                import p6a1_cbramod as cb_adapter
                vocab = None; vocab_hash = None
            t_enc = time.monotonic()
            model, minfo = build_random_encoder(arch, seed, source_root, device=device)
            if minfo["state_fingerprint_sha256"] != expected_fp[encoder_id]:
                raise P6CError("random extraction model fingerprint differs from predeclared/qualified expected fingerprint")
            if minfo.get("checkpoint_loaded") is not False or minfo.get("pretrained_state_loaded") is not False or minfo.get("tokenizer_quantizer_instantiated") is not False:
                raise P6CError("random extraction model provenance flags invalid")
            if arch == "F2" and minfo.get("standard_1020_vocab_sha256") != vocab_hash:
                raise P6CError("LaBraM standard_1020 vocab hash differs from random encoder info")
            if model.training or any(p.requires_grad for p in model.parameters()):
                raise P6CError("random extraction model not eval/requires_grad-frozen")
            scan_receipts: dict[str, Any] = {}
            for alias in aliases:
                sid = str(rb["scan_alias_to_id"][alias])
                t_scan = time.monotonic()
                loaded = b1data.load_raw_eeg_only(sid, release_metadata=meta_release, allowed_scans=allowed_scans, channels="19")
                sc = _support_checks(loaded)
                waves = b1data.release_centered_waveforms(loaded["eeg_microvolts"], loaded["support_ends"])
                if waves.shape != (SUPPORT_COUNT, 19, WINDOW_SAMPLES) or not np.isfinite(waves).all():
                    raise P6CError("19ch support waves contract invalid")
                enc = encode_random_pooled(arch, model, waves, device, vocab=vocab,
                                           batch_size=16 if arch == "F1" else 8, autocast_cuda_fp16=True)
                features = np.asarray(enc["ordered4"], dtype=np.float32)
                if features.shape != (SUPPORT_COUNT, 800) or not np.isfinite(features).all():
                    raise P6CError("random extracted ordered feature invalid")
                # Fresh-decode + same-batch repeat extraction on every scan.
                loaded_r = b1data.load_raw_eeg_only(sid, release_metadata=meta_release, allowed_scans=allowed_scans, channels="19")
                sc_r = _support_checks(loaded_r)
                waves_r = b1data.release_centered_waveforms(loaded_r["eeg_microvolts"], loaded_r["support_ends"])
                if not (np.array_equal(loaded["eeg_microvolts"], loaded_r["eeg_microvolts"])
                        and np.array_equal(waves, waves_r)
                        and np.array_equal(loaded["support_frames"], loaded_r["support_frames"])
                        and np.array_equal(loaded["support_ends"], loaded_r["support_ends"])):
                    raise P6CError("repeated fresh-decode raw/support waveforms not identical")
                enc_r = encode_random_pooled(arch, model, waves_r, device, vocab=vocab,
                                             batch_size=16 if arch == "F1" else 8, autocast_cuda_fp16=True)
                features_r = np.asarray(enc_r["ordered4"], dtype=np.float32)
                atol, rtol = TOL_REPEAT[arch]
                rep_max_abs = _max_abs(features, features_r)
                rep_max_rel = _max_rel(features, features_r)
                rep_ok = bool(np.allclose(features.astype(np.float64), features_r.astype(np.float64), atol=atol, rtol=rtol))
                if not rep_ok:
                    raise P6CError(f"random extraction repeat determinism tolerance failed {alias}/{encoder_id}: {rep_max_abs}/{rep_max_rel}")
                if state_fingerprint(model) != expected_fp[encoder_id]:
                    raise P6CError("random extraction model state changed during scan inference")
                cache_meta = {
                    "schema": "p6c-random-feature-cache-v1",
                    "alias": alias, "encoder_id": encoder_id,
                    "architecture": arch, "seed": int(seed), "variant": variant,
                    "state_fingerprint_sha256": expected_fp[encoder_id],
                    "checkpoint_loaded": False, "pretrained_state_loaded": False,
                    "tokenizer_quantizer_instantiated": False,
                    "target_source_opened": False,
                    "extraction_job_id": job_tag, "created_utc": _now(),
                    "support_start": SUPPORT_START, "support_stop": SUPPORT_STOP,
                    "pooling": "ordered19ch 800d float32 (channel mean, four 4-patch groups)",
                    "precision": "model float32; CUDA autocast fp16; pooled float32",
                    "repeat": {"mode": "fresh_decode_plus_second_full_inference", "raw_waveforms_identical": True,
                               "ordered4_max_abs_diff": rep_max_abs, "ordered4_max_rel_diff": rep_max_rel,
                               "tolerance_atol": atol, "tolerance_rtol": rtol, "within_tolerance": True},
                    "source_revision": source_info.get("source_revision"),
                    "model_source_sha256": source_info.get("model_source_sha256"),
                    "standard_1020_vocab_sha256": vocab_hash,
                }
                saved = _write_feature_cache(root, alias, encoder_id, features, cache_meta)
                scan_receipts[alias] = {
                    "support_checks": sc, "repeat": cache_meta["repeat"],
                    "bytes": saved["bytes"], "sha256": saved["sha256"],
                    "elapsed_seconds": float(time.monotonic() - t_scan),
                    "target_source_opened": False, "model_state_unchanged": True,
                    "feature_shape": [SUPPORT_COUNT, 800], "feature_dtype": "float32",
                    "feature_finite": True,
                }
                del loaded, loaded_r, waves, waves_r, enc, enc_r, features, features_r
                print(f"random extracted alias={alias} encoder={encoder_id}", flush=True)
            if state_fingerprint(model) != expected_fp[encoder_id]:
                raise P6CError("random extraction model state changed after encoder scan loop")
            model_info_public = {k: v for k, v in minfo.items() if not k.startswith("_")}
            enc_receipt = {
                "schema": "p6c-random-extraction-private-v1", "stage": "P6-C",
                "phase": "target_free_random_feature_extraction", "created_utc": _now(),
                "encoder_id": encoder_id, "architecture": arch, "seed": int(seed), "variant": variant,
                "state_fingerprint_sha256": expected_fp[encoder_id],
                "model_info": model_info_public,
                "source_root_verified": True, "checkpoint_path_not_passed_to_random_builder": True,
                "checkpoint_loaded": False, "tokenizer_quantizer_instantiated": False,
                "scan_aliases": aliases, "scan_receipts": scan_receipts,
                "scan_count": len(aliases), "repeat_all_scans": True,
                "all_repeat_within_tolerance": True, "all_support_checks_pass": True,
                "model_state_unchanged": True, "target_source_opened": False,
                "development_access": False, "locked_test_access": False,
                "runtime": {"elapsed_seconds": float(time.monotonic() - t_enc),
                            "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                            "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved())},
                "slurm_job_id": job_tag,
            }
            write_json(enc_receipt_path, enc_receipt, private=True)
            encoder_summaries[encoder_id] = {
                "scan_count": len(aliases),
                "repeat_max_abs_worst": max(float(r["repeat"]["ordered4_max_abs_diff"]) for r in scan_receipts.values()),
                "repeat_max_rel_worst": max(float(r["repeat"]["ordered4_max_rel_diff"]) for r in scan_receipts.values()),
                "feature_bytes_total": int(sum(r["bytes"] for r in scan_receipts.values())),
                "state_fingerprint_sha256": expected_fp[encoder_id],
            }
            print(f"encoder complete {encoder_id} scans={len(aliases)}", flush=True)
            del model
            gc.collect(); torch.cuda.empty_cache()
        wall = time.monotonic() - started
        success = True
        ledger = append_p6c_resource_event(root, {
            "phase": "p6c_random_feature_extraction", "job": f"p6c_extract_{args.arch or args.encoder_id}",
            "slurm_job_id": job_tag, "wall_seconds": float(wall),
            "allocated_cpu_core_hours": float(wall / 3600.0), "allocated_gpu_hours": float(wall / 3600.0),
            "success": True, "error": None, "encoders": sorted(encoder_summaries),
        })
        print(json.dumps({"status": "PASS", "encoders": sorted(encoder_summaries), "scan_count_per_encoder": 15,
                          "wall_seconds": round(float(wall), 3),
                          "allocated_cpu_core_hours": round(float(wall / 3600.0), 6),
                          "allocated_gpu_hours": round(float(wall / 3600.0), 6),
                          "cumulative_cpu_core_hours": round(ledger["cumulative_allocated_cpu_core_hours"], 6),
                          "cumulative_gpu_hours": round(ledger["cumulative_allocated_gpu_hours"], 6),
                          "private_storage_apparent_bytes": ledger["storage_current_p6c_root"]["apparent_bytes"],
                          "target_source_opened": False}, sort_keys=True))
        if not (ledger["within_cpu_cap"] and ledger["within_gpu_cap"] and ledger["within_storage_cap"]):
            raise P6CError("CUMULATIVE P6-C RESOURCE CAP EXCEEDED DURING EXTRACTION; STOP")
        return 0
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if not success:
            wall = time.monotonic() - started
            try:
                ledger = append_p6c_resource_event(root, {
                    "phase": "p6c_random_feature_extraction", "job": f"p6c_extract_{args.arch or args.encoder_id}",
                    "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                    "allocated_cpu_core_hours": float(wall / 3600.0), "allocated_gpu_hours": float(wall / 3600.0),
                    "success": False, "error": error_msg,
                })
                if not (ledger["within_cpu_cap"] and ledger["within_gpu_cap"] and ledger["within_storage_cap"]):
                    print("P6-C RESOURCE CAP EXCEEDED DURING FAILED EXTRACTION", file=sys.stderr)
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
