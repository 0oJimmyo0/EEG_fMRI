#!/usr/bin/env python3
"""P6-B1 full extraction job entry point for all 15 authorized training-role scans.

Target-free extraction using exact P6-A1 adapters/preprocessing via p6b1_extract
core. Writes private full feature caches/receipts under P6B1_PRIVATE_ROOT and
prints only aggregate status (no private scan IDs/paths).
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
from typing import Any

import numpy as np

from p6b1_full_common import (
    FULL_CONFIG_PATH,
    HERE,
    P6A1_DIR,
    append_full_resource_event,
    load_full_predeclaration,
    measure_private_storage,
    sha256_file,
    verify_full_config,
    verify_full_preaccess_freeze,
    verify_full_role_binding,
    write_json,
)
import p6b1_extract as ex
from p6b1_extract_smoke import (
    historical_parity_for_alias,
    synth_checks_f1,
    synth_checks_f2,
    synth_checks_m1,
    synth_checks_m2,
)
from p6b1_common import SUPPORT_START, SUPPORT_STOP

if str(P6A1_DIR) not in sys.path:
    sys.path.insert(0, str(P6A1_DIR))


def _write_cache_atomic(root: Path, job: str, aliases: list[str], features_by_alias: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
    cache_records: dict[str, Any] = {}
    for alias in aliases:
        out_dir = root / "full" / "features" / alias
        out_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        npz_path = out_dir / f"{job}.npz"
        if npz_path.exists() or npz_path.is_symlink():
            raise RuntimeError(f"refusing to overwrite existing full feature cache {alias}/{job}.npz")
        tmp_path = out_dir / f"{job}.tmp.npz"
        if tmp_path.exists():
            raise RuntimeError("stale temporary feature cache exists")
        arrays = features_by_alias[alias]
        with tmp_path.open("wb") as stream:
            np.savez(stream, **arrays)
        os.chmod(tmp_path, 0o600)
        sha = sha256_file(tmp_path)
        size = int(tmp_path.stat().st_size)
        os.replace(tmp_path, npz_path)
        meta = {
            "schema": "p6b1-full-feature-partial-v1",
            "job": job, "alias": alias,
            "variant_keys": sorted(k for k in arrays if k != "support_frames"),
            "support_frames_first_last": [SUPPORT_START, SUPPORT_STOP],
            "bytes": size, "sha256": sha,
            "target_source_opened": False,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        write_json(out_dir / f"{job}.meta.json", meta, private=True)
        cache_records[alias] = {
            "relative_path": f"full/features/{alias}/{job}.npz",
            "bytes": size, "sha256": sha, "variant_keys": meta["variant_keys"],
        }
    return cache_records


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--job", required=True, choices=["conventional", "f1f2", "m1", "m2"])
    ap.add_argument("--no-repeat", action="store_true")
    args = ap.parse_args()
    job = args.job
    started = time.monotonic()
    cpu_start = time.process_time()
    verify_full_config()
    verify_full_preaccess_freeze()
    root = Path(os.environ["P6B1_PRIVATE_ROOT"]).resolve()
    pre = load_full_predeclaration(root)
    rb = verify_full_role_binding(pre)
    aliases = list(rb["all_scan_aliases"])
    if len(aliases) != 15:
        raise RuntimeError("full extraction requires exactly 15 training-role scan aliases")
    shim_pre = {"smoke_scan_bindings": [{"alias": a, "scan_id": rb["scan_alias_to_id"][a]} for a in aliases]}
    bindings_by_alias = {r["alias"]: r for r in pre["scan_bindings"]}
    run_repeat = not args.no_repeat
    features_by_alias: dict[str, dict[str, np.ndarray]] = {a: {"support_frames": np.arange(SUPPORT_START, SUPPORT_STOP + 1, dtype=np.int64)} for a in aliases}
    scan_receipts: dict[str, Any] = {}
    model_details: dict[str, Any] = {}
    synthetic_details: dict[str, Any] = {}
    parity_by_alias: dict[str, Any] = {}
    gpu_peak = {"allocated_bytes": 0, "reserved_bytes": 0, "device": None, "torch_version": None}

    if job == "conventional":
        for alias in aliases:
            sid = str(bindings_by_alias[alias]["scan_id"])
            res = ex.extract_conventional_scan(shim_pre, rb, sid, run_repeat=run_repeat)
            par = historical_parity_for_alias(alias, res, rb["historical_parity_caches"])
            parity_by_alias[alias] = par
            for k, v in res["features"].items():
                features_by_alias[alias][k] = v
            scan_receipts[alias] = {
                "support_checks": res["support_checks"], "repeat": res["repeat"],
                "historical_26ch_parity": par, "elapsed_seconds": res["elapsed_seconds"],
                "target_source_opened": False,
            }
            print(f"conventional full extracted {alias}", flush=True)
    else:
        import torch

        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("exactly one allocated CUDA GPU required")
        dev_name = torch.cuda.get_device_name(0)
        if "A6000" not in dev_name:
            raise RuntimeError("allocated GPU is not A6000")
        device = torch.device("cuda")
        torch.cuda.reset_peak_memory_stats()
        gpu_peak["device"] = dev_name
        gpu_peak["torch_version"] = str(torch.__version__)
        mp = rb["model_paths"]
        if job == "f1f2":
            import p6a1_cbramod as cb_adapter
            import p6a1_labram as lb_adapter

            model, info = cb_adapter.load_cbramod(Path(mp["F1"]["source_root"]), Path(mp["F1"]["checkpoint"]), device)
            if info.get("loaded_state_sha256") != ex.EXPECTED_LOADED_STATE["F1"]:
                raise RuntimeError("CBraMod loaded-state mismatch")
            synthetic_details["F1"] = synth_checks_f1(model, device)
            model_details["F1"] = {"info": info, "source_contract_verified": True}
            for alias in aliases:
                sid = str(bindings_by_alias[alias]["scan_id"])
                res = ex.extract_cbramod_scan(shim_pre, rb, sid, Path(mp["F1"]["source_root"]), Path(mp["F1"]["checkpoint"]), model, info, device, run_repeat=run_repeat)
                if not res.get("model_loaded_state_unchanged", False):
                    raise RuntimeError("CBraMod state changed during scan extraction")
                par = historical_parity_for_alias(alias, {"raw_26_full_for_parity": {"F1_bridge26": res["raw_26_full_for_parity"]["F1_bridge26"]}}, rb["historical_parity_caches"])["F1_bridge26"]
                parity_by_alias.setdefault(alias, {})["F1_bridge26"] = par
                for k, v in res["features"].items():
                    features_by_alias[alias][k] = v
                scan_receipts.setdefault(alias, {})["F1"] = {
                    "support_checks": res["support_checks"], "repeat": res["repeat"],
                    "historical_26ch_parity": par, "elapsed_seconds": res["elapsed_seconds"],
                    "target_source_opened": False, "model_loaded_state_unchanged": True,
                }
                print(f"F1 full extracted {alias}", flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
            model, info, vocab = lb_adapter.load_labram(Path(mp["F2"]["source_root"]), Path(mp["F2"]["checkpoint"]), device)
            if info.get("loaded_state_sha256") != ex.EXPECTED_LOADED_STATE["F2"] or not info.get("f02_fingerprint_matches_historical_audit"):
                raise RuntimeError("LaBraM loaded-state/f02 fingerprint mismatch")
            synthetic_details["F2"] = synth_checks_f2(model, vocab, device)
            model_details["F2"] = {"info": info, "source_contract_verified": True}
            for alias in aliases:
                sid = str(bindings_by_alias[alias]["scan_id"])
                res = ex.extract_labram_scan(shim_pre, rb, sid, Path(mp["F2"]["source_root"]), Path(mp["F2"]["checkpoint"]), model, info, vocab, device, run_repeat=run_repeat)
                if not res.get("model_loaded_state_unchanged", False):
                    raise RuntimeError("LaBraM state changed during scan extraction")
                par = historical_parity_for_alias(alias, {"raw_26_full_for_parity": {"F2_bridge26": res["raw_26_full_for_parity"]["F2_bridge26"]}}, rb["historical_parity_caches"])["F2_bridge26"]
                parity_by_alias.setdefault(alias, {})["F2_bridge26"] = par
                for k, v in res["features"].items():
                    features_by_alias[alias][k] = v
                scan_receipts.setdefault(alias, {})["F2"] = {
                    "support_checks": res["support_checks"], "repeat": res["repeat"],
                    "historical_26ch_parity": par, "elapsed_seconds": res["elapsed_seconds"],
                    "target_source_opened": False, "model_loaded_state_unchanged": True,
                }
                print(f"F2 full extracted {alias}", flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        elif job == "m1":
            import p6a1_ubm as adapter

            mpath = mp["M1"]
            encoder, info = adapter.load_ubm(Path(mpath["source_root"]), Path(mpath["local_folder"]), device)
            if info.get("loaded_state_sha256") != ex.EXPECTED_LOADED_STATE["M1"]:
                raise RuntimeError("UBM loaded-state mismatch")
            processor = adapter.make_processor(Path(mpath["source_root"]), Path(mpath["local_folder"]))
            synthetic_details["M1"] = synth_checks_m1(encoder, processor, info, device)
            model_details["M1"] = {"info": info, "source_contract_verified": True}
            for alias in aliases:
                sid = str(bindings_by_alias[alias]["scan_id"])
                res = ex.extract_ubm_scan(shim_pre, rb, sid, Path(mpath["source_root"]), Path(mpath["local_folder"]), encoder, info, processor, device, run_repeat=run_repeat)
                if not res.get("model_loaded_state_unchanged", False):
                    raise RuntimeError("UBM state changed during scan extraction")
                for k, v in res["features"].items():
                    features_by_alias[alias][k] = v
                scan_receipts.setdefault(alias, {})["M1"] = {
                    "support_checks": res["support_checks"], "repeat": res["repeat"],
                    "processor_positions_match_direct_montage": res["processor_positions_match_direct_montage"],
                    "elapsed_seconds": res["elapsed_seconds"], "target_source_opened": False,
                    "model_loaded_state_unchanged": True,
                }
                print(f"M1 full extracted {alias}", flush=True)
            del encoder, processor
            gc.collect()
            torch.cuda.empty_cache()
        elif job == "m2":
            import p6a1_brainof as adapter

            mpath = mp["M2"]
            model, info = adapter.load_brainof(Path(mpath["source_root"]), Path(mpath["checkpoint"]), device)
            if info.get("loaded_state_sha256") != ex.EXPECTED_LOADED_STATE["M2"]:
                raise RuntimeError("Brain-OF loaded-state mismatch")
            synthetic_details["M2"] = synth_checks_m2(model, Path(mpath["source_root"]), device)
            model_details["M2"] = {"info": info, "source_contract_verified": True}
            for alias in aliases:
                sid = str(bindings_by_alias[alias]["scan_id"])
                res = ex.extract_brainof_scan(shim_pre, rb, sid, Path(mpath["source_root"]), Path(mpath["checkpoint"]), model, info, device, run_repeat=run_repeat)
                if not res.get("model_loaded_state_unchanged", False):
                    raise RuntimeError("Brain-OF state changed during scan extraction")
                for k, v in res["features"].items():
                    features_by_alias[alias][k] = v
                scan_receipts.setdefault(alias, {})["M2"] = {
                    "support_checks": res["support_checks"], "repeat": res["repeat"],
                    "elapsed_seconds": res["elapsed_seconds"], "target_source_opened": False,
                    "model_loaded_state_unchanged": True,
                }
                print(f"M2 full extracted {alias}", flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        gpu_peak["allocated_bytes"] = int(torch.cuda.max_memory_allocated())
        gpu_peak["reserved_bytes"] = int(torch.cuda.max_memory_reserved())

    expected_job_variants = {
        "conventional": {"C1_ordered", "C1_global", "C2_ordered", "C2_global", "C1_bridge26", "C2_bridge26"},
        "f1f2": {"F1_ordered", "F1_global", "F1_bridge26", "F2_ordered", "F2_global", "F2_bridge26"},
        "m1": {"M1_ordered", "M1_global"},
        "m2": {"M2_native"},
    }[job]
    for alias in aliases:
        keys = set(features_by_alias[alias]) - {"support_frames"}
        if keys != expected_job_variants:
            raise RuntimeError(f"extracted variant set mismatch for {alias}/{job}")
        for k in keys:
            arr = features_by_alias[alias][k]
            if arr.dtype != np.float32 or not np.isfinite(arr).all():
                raise RuntimeError(f"extracted feature dtype/finiteness invalid {alias}/{k}")
    cache_records = _write_cache_atomic(root, job, aliases, features_by_alias)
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
        "private_storage_current_full_root": measure_private_storage(root),
    }
    receipt = {
        "schema": "p6b1-full-extraction-job-private-v1",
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
        "p6b1_full_config_sha256": sha256_file(FULL_CONFIG_PATH),
        "target_source_opened": False,
        "development_access": False,
        "locked_test_access": False,
    }
    out_receipt = root / "full" / "extraction" / f"{job}.json"
    if out_receipt.exists():
        raise RuntimeError("refusing to overwrite existing full extraction job receipt")
    write_json(out_receipt, receipt, private=True)
    ledger = append_full_resource_event(root, {
        "phase": "full_extraction", "job": job, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "wall_seconds": float(wall), "allocated_cpu_core_hours": float(wall / 3600.0),
        "allocated_gpu_hours": float(wall / 3600.0) if job in ("f1f2", "m1", "m2") else 0.0,
        "success": True,
    })
    if not (ledger["cumulative_cpu_core_hours_within_cap_24"] and ledger["cumulative_gpu_hours_within_cap_6"]):
        raise RuntimeError("CUMULATIVE RESOURCE CAP EXCEEDED AFTER FULL EXTRACTION; STOP")
    print(json.dumps({
        "status": "PASS", "job": job, "scan_count": len(aliases),
        "wall_seconds": round(float(wall), 3),
        "process_cpu_seconds": round(runtime["process_cpu_seconds"], 3),
        "max_rss_kb": runtime["max_rss_kb"],
        "gpu_peak_allocated_bytes": gpu_peak["allocated_bytes"],
        "target_source_opened": False,
        "cumulative_cpu_core_hours": round(ledger["cumulative_reported_cpu_core_hours"], 4),
        "cumulative_gpu_hours": round(ledger["cumulative_reported_gpu_hours"], 4),
        "private_storage_apparent_bytes": ledger["storage_current_full_root"]["apparent_bytes"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
