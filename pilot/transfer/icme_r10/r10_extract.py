#!/usr/bin/env python3
"""ICME-R10 Task 2 representation extraction from frozen R9B analysis-ready caches.

Reads R9B 200-Hz 19-channel derivative caches and B360 support intervals only.
Applies the verified P6-A1 Track-A full-record 0.5-Hz FIR high-pass, 3201-sample
inclusive epoch centering retaining 16-s [t-3200,t), then extracts:
  conventional: C1 (380-d) and C2 (1140-d)
  pretrained:   F1 CBraMod (800-d), F2 LaBraM (800-d)
  random:       R1 CBraMod seeds 11/23/47/89/137, R2 LaBraM seeds (800-d each)
No target code is imported or opened. Scaling/units/channel order follow
verified P6-A1 adapters; sealed evaluation scope requires the committed-freeze
manifest to exist and verify.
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
from typing import Any, Sequence

import numpy as np

import r10_common as c

WT = c.WT
P6B1_DIR = WT / "pilot/transfer/p6/p6b1"
P6A1_DIR = WT / "pilot/transfer/p6/p6a1"
P6C_DIR = WT / "pilot/transfer/p6/p6c"
for _d in (str(P6A1_DIR), str(P6B1_DIR), str(P6C_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from p6a1_common import CHANNELS_19, WINDOW_SAMPLES  # noqa: E402
from p6a1_data import centered_windows, highpass_release_full_record  # noqa: E402
from p6a1_conventional import extract_c1, extract_c2  # noqa: E402


def _load_support_waves(meta: dict[str, Any], pid: str) -> dict[str, Any]:
    d = c.participant_alias_dir(meta, pid)
    eeg = np.load(d / "eeg200_19ch_uv_private.npy").astype(np.float32, copy=False)
    masks = np.load(d / "support_masks_private.npz")
    sup = np.asarray(meta["supports"][pid], dtype=np.int64)
    if eeg.ndim != 2 or eeg.shape[0] != 19 or not np.isfinite(eeg).all():
        raise RuntimeError("R9B eeg200 cache shape/finiteness invalid")
    if masks["triggers200"].shape[0] <= int(sup.max()):
        raise RuntimeError("support index exceeds trigger cache")
    ends = np.asarray(masks["triggers200"][sup], dtype=np.int64)
    if ends.shape != (120,) or np.any(np.diff(ends) != c.TR_SAMPLES):
        raise RuntimeError("support trigger grid is not contiguous 400-sample spacing")
    if ends.min() < 3200 or ends.max() + 1 > eeg.shape[1]:
        raise RuntimeError("support history crosses recording bounds")
    filtered = highpass_release_full_record(eeg)
    waves = centered_windows(filtered, ends)
    if waves.shape != (120, 19, c.HISTORY_SAMPLES) or not np.isfinite(waves).all():
        raise RuntimeError("centered waveform contract invalid")
    return {
        "waves": waves.astype(np.float32, copy=False),
        "support_indices": sup,
        "support_ends": ends,
        "alias": meta["alias_by_pid"][pid],
    }


def _write_cache(root: Path, alias: str, rep: str, features: np.ndarray,
                 support_indices: np.ndarray, support_ends: np.ndarray,
                 meta_extra: dict[str, Any]) -> dict[str, Any]:
    arr = np.ascontiguousarray(features, dtype=np.float32)
    expected_dim = c.REP_DIMS[rep]
    if arr.shape != (120, expected_dim) or not np.isfinite(arr).all():
        raise RuntimeError(f"feature shape/finiteness invalid for {rep}")
    out_dir = root / "features" / alias
    out_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    npz_path = out_dir / f"{rep}.npz"
    meta_path = out_dir / f"{rep}.meta.json"
    if npz_path.exists() or meta_path.exists():
        raise RuntimeError(f"refusing to overwrite existing R10 feature cache {alias}/{rep}")
    tmp = out_dir / f".{rep}.tmp.npz"
    if tmp.exists():
        tmp.unlink()
    with tmp.open("wb") as fh:
        np.savez(fh, features=arr,
                 support_indices=np.asarray(support_indices, dtype=np.int64),
                 support_ends=np.asarray(support_ends, dtype=np.int64))
    os.chmod(tmp, 0o600)
    sha = c.sha256_file(tmp)
    size = int(tmp.stat().st_size)
    os.replace(tmp, npz_path)
    meta = {
        "schema": "r10-feature-cache-v1",
        "alias": alias,
        "representation": rep,
        "shape": [120, expected_dim],
        "dtype": "float32",
        "support_indices_first_last": [int(support_indices[0]), int(support_indices[-1])],
        "support_ends_first_last": [int(support_ends[0]), int(support_ends[-1])],
        "bytes": size,
        "sha256": sha,
        "created_utc": c.now_utc(),
        **meta_extra,
    }
    c.write_json(meta_path, meta, private=True)
    return {"alias": alias, "rep": rep, "bytes": size, "sha256": sha, "shape": [120, expected_dim]}


def _check_covariates(waves_by_alias: dict[str, dict[str, Any]]) -> dict[str, Any]:
    aliases = sorted(waves_by_alias)
    lens = {a: int(waves_by_alias[a]["waves"].shape[0]) for a in aliases}
    ends_ok = all(np.all(np.diff(waves_by_alias[a]["support_ends"]) == c.TR_SAMPLES) for a in aliases)
    return {"n_participants": len(aliases), "all_120_frames": all(v == 120 for v in lens.values()),
            "trigger_grid_contiguous_400": bool(ends_ok)}


def extract_conventional(meta: dict[str, Any], pids: Sequence[str], root: Path,
                         repeat_check: bool) -> dict[str, Any]:
    records = []
    t0 = time.monotonic()
    cpu0 = time.process_time()
    repeat_ok = True
    for pid in pids:
        sw = _load_support_waves(meta, pid)
        waves = sw["waves"]
        c1a = extract_c1(waves, n_channels=19)
        c2a = extract_c2(waves, n_channels=19)
        if c1a.shape != (120, 380) or c2a.shape != (120, 1140):
            raise RuntimeError("conventional feature shape invalid")
        if not (np.isfinite(c1a).all() and np.isfinite(c2a).all()):
            raise RuntimeError("conventional feature nonfinite")
        rep_meta = {"model": "P6-A1 conventional Track A", "highpass_hz": 0.5,
                    "repeat_check": bool(repeat_check)}
        if repeat_check:
            c1b = extract_c1(waves, n_channels=19)
            c2b = extract_c2(waves, n_channels=19)
            if not (np.array_equal(c1a, c1b) and np.array_equal(c2a, c2b)):
                repeat_ok = False
                raise RuntimeError("conventional repeated extraction not exact")
            rep_meta["repeat_max_abs_diff"] = {"C1": 0.0, "C2": 0.0}
        alias = sw["alias"]
        rec1 = _write_cache(root, alias, "C1", c1a, sw["support_indices"], sw["support_ends"], rep_meta)
        rec2 = _write_cache(root, alias, "C2", c2a, sw["support_indices"], sw["support_ends"], rep_meta)
        records += [rec1, rec2]
        del sw, waves, c1a, c2a
    return {
        "status": "PASS", "job": "conventional", "features_written": len(records),
        "records": records, "n_participants": len(pids),
        "wall_seconds": time.monotonic() - t0,
        "cpu_seconds": time.process_time() - cpu0,
        "max_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "repeat_checks_all_passed": bool(repeat_ok if repeat_check else None),
    }


def _require_gpu_a6000():
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("exactly one allocated CUDA GPU required")
    name = torch.cuda.get_device_name(0)
    if "A6000" not in name:
        raise RuntimeError(f"allocated GPU is not A6000: {name}")
    return torch, torch.device("cuda"), name


def _repeat_stats(a: np.ndarray, b: np.ndarray, atol: float, rtol: float) -> dict[str, Any]:
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    within = bool(np.allclose(a.astype(np.float64), b.astype(np.float64), atol=atol, rtol=rtol))
    return {"max_abs_diff": float(diff.max()), "within_tolerance": within,
            "atol": float(atol), "rtol": float(rtol)}


def extract_pretrained(meta: dict[str, Any], pids: Sequence[str], root: Path,
                       repeat_check: bool) -> dict[str, Any]:
    torch, device, gpu_name = _require_gpu_a6000()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    cpu0 = time.process_time()
    waves_by_alias = {}
    for pid in pids:
        sw = _load_support_waves(meta, pid)
        waves_by_alias[sw["alias"]] = sw
    cov = _check_covariates(waves_by_alias)
    paths = c.asset_paths()
    import p6a1_cbramod as cb_adapter
    import p6a1_labram as lb_adapter
    records = []
    repeat_ok = True
    repeat_max = 0.0
    # F1 CBraMod
    cb_model, cb_info = cb_adapter.load_cbramod(paths["CBRA_MOD_SOURCE"], paths["CBRA_MOD_CHECKPOINT"], device)
    if cb_info.get("loaded_state_sha256") != c.MODEL_ASSETS["F1"]["loaded_state_sha256"]:
        raise RuntimeError("CBraMod loaded-state fingerprint differs from qualified P6-A1 contract")
    cb_before = cb_adapter.state_fingerprint(cb_model)
    for alias in sorted(waves_by_alias):
        sw = waves_by_alias[alias]
        out = cb_adapter.encode_pooled(sw["waves"], cb_model, device, batch_size=16, autocast_cuda_fp16=True)
        fa = out["ordered4"].astype(np.float32)
        extra = {"model_loaded_state_sha256": cb_before, "repeat_check": bool(repeat_check)}
        if repeat_check:
            out2 = cb_adapter.encode_pooled(sw["waves"], cb_model, device, batch_size=16, autocast_cuda_fp16=True)
            st = _repeat_stats(fa, out2["ordered4"], 1e-4, 1e-3)
            if not st["within_tolerance"]:
                repeat_ok = False
                raise RuntimeError("CBraMod repeated extraction tolerance failed")
            repeat_max = max(repeat_max, st["max_abs_diff"])
            extra["repeat"] = st
            extra["repeat_max_abs_diff"] = st["max_abs_diff"]
        records.append(_write_cache(root, alias, "F1", fa, sw["support_indices"], sw["support_ends"], extra))
    if cb_adapter.state_fingerprint(cb_model) != cb_before:
        raise RuntimeError("CBraMod state changed during extraction")
    del cb_model
    gc.collect(); torch.cuda.empty_cache()
    # F2 LaBraM
    lb_model, lb_info, vocab = lb_adapter.load_labram(paths["LABRAM_SOURCE"], paths["LABRAM_CHECKPOINT"], device)
    if (lb_info.get("loaded_state_sha256") != c.MODEL_ASSETS["F2"]["loaded_state_sha256"]
            or not lb_info.get("f02_fingerprint_matches_historical_audit")):
        raise RuntimeError("LaBraM loaded-state/f02 fingerprint differs from qualified P6-A1 contract")
    lb_before = lb_adapter.state_fingerprint(lb_model)
    for alias in sorted(waves_by_alias):
        sw = waves_by_alias[alias]
        out = lb_adapter.encode_pooled(sw["waves"], lb_model, vocab, list(CHANNELS_19), device,
                                       batch_size=8, autocast_cuda_fp16=True)
        fa = out["ordered4"].astype(np.float32)
        extra = {"model_loaded_state_sha256": lb_before, "repeat_check": bool(repeat_check)}
        if repeat_check:
            out2 = lb_adapter.encode_pooled(sw["waves"], lb_model, vocab, list(CHANNELS_19), device,
                                            batch_size=8, autocast_cuda_fp16=True)
            st = _repeat_stats(fa, out2["ordered4"], 1e-4, 1e-3)
            if not st["within_tolerance"]:
                repeat_ok = False
                raise RuntimeError("LaBraM repeated extraction tolerance failed")
            repeat_max = max(repeat_max, st["max_abs_diff"])
            extra["repeat"] = st
            extra["repeat_max_abs_diff"] = st["max_abs_diff"]
        records.append(_write_cache(root, alias, "F2", fa, sw["support_indices"], sw["support_ends"], extra))
    if lb_adapter.state_fingerprint(lb_model) != lb_before:
        raise RuntimeError("LaBraM state changed during extraction")
    del lb_model
    gc.collect(); torch.cuda.empty_cache()
    return {
        "status": "PASS", "job": "f1f2", "features_written": len(records),
        "records": records, "closure": cov,
        "wall_seconds": time.monotonic() - t0, "cpu_seconds": time.process_time() - cpu0,
        "gpu_seconds": time.monotonic() - t0,
        "gpu_name": gpu_name, "torch_version": str(torch.__version__),
        "cuda_runtime": str(torch.version.cuda),
        "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "max_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "repeat_checks_all_passed": bool(repeat_ok if repeat_check else None),
        "repeat_max_abs_diff_across_scope": float(repeat_max) if repeat_check else None,
    }


def extract_random(meta: dict[str, Any], pids: Sequence[str], root: Path,
                   arch: str, repeat_check: bool) -> dict[str, Any]:
    torch, device, gpu_name = _require_gpu_a6000()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    cpu0 = time.process_time()
    waves_by_alias = {}
    for pid in pids:
        sw = _load_support_waves(meta, pid)
        waves_by_alias[sw["alias"]] = sw
    cov = _check_covariates(waves_by_alias)
    paths = c.asset_paths()
    from p6c_random import build_random_encoder, encode_random_pooled
    import p6a1_labram as lb_adapter
    source_root = paths["CBRA_MOD_SOURCE"] if arch == "F1" else paths["LABRAM_SOURCE"]
    vocab = lb_adapter.source_channel_vocabulary(Path(source_root) / "utils.py") if arch == "F2" else None
    rkey = "R1" if arch == "F1" else "R2"
    enc_spec = c.MODEL_ASSETS[rkey]
    records = []
    encoder_receipts = {}
    repeat_ok = True
    repeat_max = 0.0
    for seed in c.RANDOM_SEEDS:
        model, info = build_random_encoder(arch, int(seed), Path(source_root), device=device)
        expected_fp = enc_spec["state_fingerprints_sha256"][str(seed)]
        if info.get("state_fingerprint_sha256") != expected_fp:
            raise RuntimeError(f"random {arch} seed {seed} state fingerprint differs from P6C historical qualification")
        if info.get("key_layout_sha256") != enc_spec["key_layout_sha256"]:
            raise RuntimeError(f"random {arch} seed {seed} key layout differs from P6C qualification")
        if (info.get("checkpoint_loaded") is not False or info.get("pretrained_state_loaded") is not False
                or info.get("tokenizer_quantizer_instantiated") is not False):
            raise RuntimeError("random encoder provenance flags invalid")
        before = info["state_fingerprint_sha256"]
        rep = f"{rkey}_seed{seed}"
        nrep = 0
        for alias in sorted(waves_by_alias):
            sw = waves_by_alias[alias]
            out = encode_random_pooled(arch, model, sw["waves"], device, vocab=vocab,
                                       batch_size=16 if arch == "F1" else 8, autocast_cuda_fp16=True)
            fa = out["ordered4"].astype(np.float32)
            extra = {"model_state_fingerprint_sha256": before, "seed": int(seed),
                     "architecture": arch, "repeat_check": bool(repeat_check)}
            if repeat_check:
                out2 = encode_random_pooled(arch, model, sw["waves"], device, vocab=vocab,
                                            batch_size=16 if arch == "F1" else 8, autocast_cuda_fp16=True)
                st = _repeat_stats(fa, out2["ordered4"], 1e-4, 1e-3)
                if not st["within_tolerance"]:
                    repeat_ok = False
                    raise RuntimeError(f"random {arch} seed {seed} repeat determinism failed")
                repeat_max = max(repeat_max, st["max_abs_diff"])
                extra["repeat"] = st
                extra["repeat_max_abs_diff"] = st["max_abs_diff"]
            records.append(_write_cache(root, alias, rep, fa, sw["support_indices"], sw["support_ends"], extra))
            nrep += 1
        encoder_receipts[rep] = {
            "architecture": arch, "seed": int(seed),
            "state_fingerprint_sha256": before,
            "key_layout_sha256": info.get("key_layout_sha256"),
            "checkpoint_loaded": False, "pretrained_state_loaded": False,
            "tokenizer_quantizer_instantiated": False,
            "features_written": nrep,
        }
        del model
        gc.collect(); torch.cuda.empty_cache()
    return {
        "status": "PASS", "job": f"random_{arch}", "features_written": len(records),
        "records": records, "encoders": encoder_receipts, "closure": cov,
        "wall_seconds": time.monotonic() - t0, "cpu_seconds": time.process_time() - cpu0,
        "gpu_seconds": time.monotonic() - t0,
        "gpu_name": gpu_name, "torch_version": str(torch.__version__),
        "cuda_runtime": str(torch.version.cuda),
        "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "max_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "repeat_checks_all_passed": bool(repeat_ok if repeat_check else None),
        "repeat_max_abs_diff_across_scope": float(repeat_max) if repeat_check else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--job", required=True, choices=["conventional", "f1f2", "r1", "r2"])
    ap.add_argument("--scope", required=True, choices=["training_core", "all"])
    ap.add_argument("--root", type=Path, default=None,
                    help="private output root; default R10 private root")
    ap.add_argument("--no-repeat", action="store_true")
    ap.add_argument("--smoke", action="store_true",
                    help="training-core smoke output only; never all-scope")
    args = ap.parse_args()
    if args.smoke and args.scope != "training_core":
        raise RuntimeError("smoke scope must be training_core")
    if args.scope == "all":
        # Sealed evaluation access is permitted only after the pre-outcome freeze exists.
        c.verify_freeze(require_manifest=True)
    meta = c.load_r9b_metadata()
    pids = c.scoped_pids(meta, args.scope)
    root = (args.root if args.root is not None else c.PRIV).resolve()
    if args.smoke and args.root is None:
        root = (c.PRIV / "smoke").resolve()
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    started = time.monotonic()
    if args.job == "conventional":
        res = extract_conventional(meta, pids, root, repeat_check=not args.no_repeat)
    elif args.job == "f1f2":
        res = extract_pretrained(meta, pids, root, repeat_check=not args.no_repeat)
    elif args.job == "r1":
        res = extract_random(meta, pids, root, arch="F1", repeat_check=not args.no_repeat)
    else:
        res = extract_random(meta, pids, root, arch="F2", repeat_check=not args.no_repeat)
    res.update({
        "schema": "r10-feature-extraction-receipt-v1",
        "created_utc": c.now_utc(), "scope": args.scope,
        "smoke": bool(args.smoke), "output_root_private": True,
        "sealed_eval_accessed": bool(args.scope == "all"),
        "total_wall_seconds": time.monotonic() - started,
    })
    tag = f"{args.job}_{args.scope}{'_smoke' if args.smoke else ''}"
    c.write_json(root / "receipts" / f"extraction_{tag}_private.json", res, private=True)
    c.append_resource_event({
        "stage": f"R10-extract-{tag}", "status": res["status"],
        "features_written": res["features_written"],
        "wall_seconds": res["total_wall_seconds"],
        "cpu_seconds": res.get("cpu_seconds"),
        "gpu_seconds": res.get("gpu_seconds", 0.0),
        "gpu_peak_allocated_bytes": res.get("gpu_peak_allocated_bytes", 0),
        "smoke": bool(args.smoke), "scope": args.scope,
    })
    public_summary = {
        "schema": "r10-feature-extraction-summary-v1", "job": args.job, "scope": args.scope,
        "smoke": bool(args.smoke), "status": res["status"],
        "features_written": res["features_written"],
        "n_participants": len(pids),
        "wall_seconds": res["total_wall_seconds"],
        "gpu_name": res.get("gpu_name"), "gpu_seconds": res.get("gpu_seconds", 0.0),
        "torch_version": res.get("torch_version"), "cuda_runtime": res.get("cuda_runtime"),
        "repeat_checks_all_passed": res.get("repeat_checks_all_passed"),
        "repeat_max_abs_diff_across_scope": res.get("repeat_max_abs_diff_across_scope"),
    }
    print(json.dumps(public_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
