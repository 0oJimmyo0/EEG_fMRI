#!/usr/bin/env python3
"""P6-D-A Task 2 representative real-data GPU smoke: UBM official baseline parity and allocation-union scaler verification."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[3]
for _d in (str(HERE), str(WORKTREE / "pilot/transfer/p6/p6b1"), str(WORKTREE / "pilot/transfer/p6/p6a1")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from p6da_common import (BUDGETS, NS, P6DA_CONFIG_PATH, P6DAError, append_p6da_resource_event, load_json,
                         load_p6da_predeclaration, now, p6d_allocations, sha256_file, verify_p6da_config,
                         verify_p6da_preaccess_freeze, verify_p6da_role_binding, verify_reuse_file, write_json)
from p6da_ubm_extract_v3 import allocation_union_intervals, encode_frames, fit_allocation_scaler, make_scaled_windows, official_positions
import p6b1_data as b1data


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _within_tol(a: np.ndarray, b: np.ndarray, atol: float, rtol: float) -> tuple[bool, float, float]:
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return False, float("inf"), float("inf")
    diff = np.abs(a - b)
    max_abs = float(np.max(diff)); max_rel = float(np.max(diff / np.maximum(np.abs(b), 1e-12)))
    ok = bool(np.all(diff <= atol + rtol * np.abs(b)))
    return ok, max_abs, max_rel


def _independent_encode_frames(base: np.ndarray, ends: np.ndarray, frames: list[int], center: np.ndarray,
                               scale: np.ndarray, positions: np.ndarray, encoder: Any, device: Any,
                               adapter_mod: Any, batch_frames: int = 8) -> np.ndarray:
    """Independent direct two-half window construction + official encoder forward/pooling path."""
    import torch
    if len(frames) == 0:
        raise P6DAError("empty independent frame list")
    x = np.empty((2 * len(frames), 19, 1600), dtype=np.float64)
    for i, j in enumerate(frames):
        e = int(ends[int(j)])
        if e - 3200 < 0 or e > base.shape[1]:
            raise P6DAError("independent window outside recording")
        x[2 * i] = base[:, e - 3200:e - 1600]
        x[2 * i + 1] = base[:, e - 1600:e]
    xs = (x - np.asarray(center, dtype=np.float64)[None, :, None]) / np.asarray(scale, dtype=np.float64)[None, :, None]
    np.clip(xs, -20.0, 20.0, out=xs)
    x = xs.astype(np.float32, copy=False)
    pos = np.broadcast_to(np.asarray(positions, dtype=np.float32)[None, :, :], (len(x), 19, 3)).copy()
    parts = []
    for start in range(0, len(frames), batch_frames):
        stop = min(len(frames), start + batch_frames)
        s, e2 = 2 * start, 2 * stop
        tokens = adapter_mod.forward_tokens_batch(x[s:e2], pos[s:e2], encoder, device)
        v = tokens.reshape(stop - start, 2, 304, 768).mean(dim=2)
        parts.append(v.reshape(stop - start, 1536).detach().cpu().numpy().astype(np.float32))
    return np.concatenate(parts, axis=0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--private-root", type=Path, default=None)
    args = ap.parse_args()
    started = time.monotonic(); cpu_start = time.process_time()
    root = args.private_root.resolve() if args.private_root else Path(os.environ.get("P6DA_PRIVATE_ROOT") or os.environ["P6D_PRIVATE_ROOT"]).resolve()
    success = False; err_msg = None
    try:
        cfg = verify_p6da_config(); verify_p6da_preaccess_freeze()
        pre = load_p6da_predeclaration(root); rb = verify_p6da_role_binding(pre, verify_reuse_hashes=False)
        plan = pre.get("smoke_plan", {})
        baseline_alias = str(plan.get("ubm_baseline_scan_alias", "scan_001"))
        aid = str(plan.get("ubm_allocation_id", "u1-d00-B1440-N3"))
        indep_frames = int(plan.get("ubm_independent_frames_per_case", 8))
        if baseline_alias not in rb["all_scan_aliases"] or not (1 <= indep_frames <= 8):
            raise P6DAError("smoke GPU plan invalid")
        manifest = load_json(WORKTREE / "pilot/transfer/p6/p6b0/P6B0_ALLOCATION_MANIFEST.json")
        allocs = p6d_allocations(manifest); alloc_by_id = {str(a["allocation_id"]): a for a in allocs}
        if aid not in alloc_by_id:
            raise P6DAError("smoke UBM allocation not in P6-D subset")
        alloc = alloc_by_id[aid]; u = int(alloc["universe"])
        slots = [int(s) for s in alloc["sorted_slots"]]
        seg_by_slot = {int(s["slot"]): s for s in alloc["slot_segments"]}
        slot_map = {int(s["slot"]): str(s["fit_scan_alias"]) for s in rb["slot_by_universe"][str(u)]}
        held_scans = list(rb["folds_by_universe"][str(u)]["held_scans"])
        slot_items = [{"slot": int(s), "alias": slot_map[s], "start": int(seg_by_slot[s]["start"]),
                       "end": int(seg_by_slot[s]["end_exclusive"])} for s in slots]
        if set(x["alias"] for x in slot_items) & set(held_scans):
            raise P6DAError("smoke UBM allocated slots intersect held scans")
        # Load filtered bases used by smoke plan and verify their target-free metadata.
        base_root = root / "features" / "ubm_filtered_base"
        needed_aliases = sorted(set(x["alias"] for x in slot_items) | {baseline_alias, held_scans[0]})
        bases: dict[str, np.ndarray] = {}; ends: dict[str, np.ndarray] = {}
        for alias in needed_aliases:
            npth = base_root / f"{alias}.npy"; mpth = base_root / f"{alias}.meta.json"
            if not npth.is_file() or npth.is_symlink() or not mpth.is_file() or mpth.is_symlink():
                raise P6DAError(f"smoke filtered base missing {alias}")
            meta = load_json(mpth)
            if (meta.get("schema") != "p6da-ubm-filtered-base-v1" or meta.get("alias") != alias
                    or meta.get("target_source_opened") is not False or sha256_file(npth) != meta.get("sha256")
                    or npth.stat().st_size != int(meta.get("bytes", -1))):
                raise P6DAError(f"smoke filtered base meta/hash invalid {alias}")
            arr = np.load(npth, allow_pickle=False)
            if arr.shape != tuple(meta["shape"]) or arr.dtype != np.float64 or meta.get("dtype") != "float64" or not np.isfinite(arr).all():
                raise P6DAError(f"smoke filtered base array invalid {alias}")
            e = np.asarray(meta["support_ends_200hz_samples"], dtype=np.int64)
            if e.shape != (501,) or np.any(e < 3200) or np.any(e > arr.shape[1]):
                raise P6DAError(f"smoke filtered base support ends invalid {alias}")
            bases[alias] = arr; ends[alias] = e
        # Load official UBM encoder and verify pinned identities/precision contract.
        import torch
        import p6a1_ubm as adapter
        mp1 = rb["model_paths"]["M1"]
        src_root = Path(mp1["source_root"]).resolve(); local_folder = Path(mp1["local_folder"]).resolve()
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or "A6000" not in torch.cuda.get_device_name(0):
            raise P6DAError("exactly one allocated A6000 GPU required")
        device = torch.device("cuda")
        encoder, info = adapter.load_ubm(src_root, local_folder, device)
        if (info.get("loaded_state_sha256") != "d61dcf1789cf7ff17e59cba000a9c5246cd9d63703c6c1f2a0b04d7d5921373a"
                or info.get("checkpoint_sha256") != "43ff00ec3aa96ea2756def8be94512de01d24df99c53ed02903253e7ef3aad83"
                or info.get("source_revision") != "8bb91c7dfe6336eb3839436aee4568d4b9bad0ed"):
            raise P6DAError("UBM source/checkpoint/loaded-state identity mismatch")
        if any(p.requires_grad for p in encoder.parameters()) or encoder.training:
            raise P6DAError("UBM encoder not frozen/eval")
        fp_before = adapter.state_fingerprint(encoder.model)
        if fp_before != info["loaded_state_sha256"]:
            raise P6DAError("UBM state fingerprint initial mismatch")
        positions, positions_info = official_positions(adapter, src_root, local_folder)
        if positions.shape != (19, 3) or not np.isfinite(positions).all():
            raise P6DAError("UBM official Processor positions invalid")
        tol = cfg["verification_tolerances"]
        torch.cuda.reset_peak_memory_stats()
        # 1) Direct official-source baseline parity: manual filtered-base+full-record
        # RobustScaler+window+encoder path vs fresh official Processor path in same job.
        # The historical P6-B1 cache comparison is recorded as a secondary cross-job diagnostic.
        import mne
        from sklearn.preprocessing import RobustScaler
        base_b = bases[baseline_alias]; ends_b = ends[baseline_alias]
        full_samples = base_b.T.astype(np.float64, copy=False)
        rs_full = RobustScaler().fit(full_samples)
        center_full = np.asarray(rs_full.center_, dtype=np.float64); scale_full = np.asarray(rs_full.scale_, dtype=np.float64)
        baseline_feat = encode_frames(baseline_alias, base_b, ends_b, list(range(501)), center_full,
                                      scale_full, positions, encoder, device, adapter, batch_frames=8)
        if baseline_feat.shape != (501, 1536) or not np.isfinite(baseline_feat).all():
            raise P6DAError("smoke baseline features invalid")
        sid_b = rb["scan_alias_to_id"][baseline_alias]
        loaded_b = b1data.load_raw_eeg_only(sid_b, release_metadata=rb["release_metadata"], allowed_scans={sid_b}, channels="19")
        raw_b = adapter.make_raw_for_processor(loaded_b["source_eeg_microvolts"], sfreq=250.0)
        proc_official = adapter.make_processor(src_root, local_folder)
        starts_b = []
        for e in ends_b:
            starts_b.append(float(int(e) - 3200) / 200.0); starts_b.append(float(int(e) - 1600) / 200.0)
        with mne.utils.use_log_level("WARNING"):
            out_official = proc_official(raw_b, starts=starts_b, duration=8.0)
        x_official = out_official["x"].detach().cpu().numpy().astype(np.float32, copy=False)
        if x_official.shape != (1002, 19, 1600):
            raise P6DAError("smoke official Processor baseline windows shape invalid")
        pos_official_b = np.broadcast_to(positions[None, :, :], (x_official.shape[0], 19, 3)).copy()
        official_feat = adapter.encode_pooled_from_halves(x_official, pos_official_b, encoder, device, batch_frames=8)["ordered2"]
        if official_feat.shape != (501, 1536) or not np.isfinite(official_feat).all():
            raise P6DAError("smoke official baseline features invalid")
        bp_ok_manual_fresh, bp_max_abs_fresh, bp_max_rel_fresh = _within_tol(baseline_feat, official_feat, float(tol["ubm_baseline_feature_parity_atol"]),
                                                                               float(tol["ubm_baseline_feature_parity_rtol"]))
        w_manual = make_scaled_windows(base_b, ends_b, list(range(8)), center_full, scale_full)
        window_parity_max_abs = float(np.max(np.abs(w_manual - x_official[:16])))
        window_parity_exact = bool(np.array_equal(w_manual, x_official[:16]))
        # ORIGINAL FROZEN GATE: manual official-domain baseline features must match historical
        # verified P6-B1 M1_ordered cache within frozen tolerances (atol/rtol), and fresh
        # official Processor features must also match that cache within the same tolerance.
        cache_path = Path(pre["pretrained_reuse"]["files"][f"p6b1_feature:{baseline_alias}:m1"]["path"])
        cache_info = pre["pretrained_reuse"]["files"][f"p6b1_feature:{baseline_alias}:m1"]
        if not cache_path.is_file() or cache_path.is_symlink() or sha256_file(cache_path) != cache_info["sha256"]:
            raise P6DAError("smoke P6-B1 M1 cache binding/hash invalid")
        with np.load(cache_path, allow_pickle=False) as z:
            cached_feat = np.asarray(z["M1_ordered"], dtype=np.float32)
        if cached_feat.shape != (501, 1536):
            raise P6DAError("smoke P6-B1 M1 cache reference shape invalid")
        cache_ok_manual, cache_max_abs, cache_max_rel = _within_tol(baseline_feat, cached_feat, float(tol["ubm_baseline_feature_parity_atol"]),
                                                                    float(tol["ubm_baseline_feature_parity_rtol"]))
        cache_ok_official, off_cache_max_abs, off_cache_max_rel = _within_tol(official_feat, cached_feat, float(tol["ubm_baseline_feature_parity_atol"]),
                                                                              float(tol["ubm_baseline_feature_parity_rtol"]))
        cache_mean_abs = float(np.mean(np.abs(baseline_feat.astype(np.float64) - cached_feat.astype(np.float64))))
        official_vs_cached_max_abs = float(np.max(np.abs(official_feat.astype(np.float64) - cached_feat.astype(np.float64))))
        if not (bp_ok_manual_fresh and cache_ok_manual and cache_ok_official):
            raise P6DAError("smoke UBM original frozen baseline parity failed: manual_vs_cached="
                            f"{cache_ok_manual} (max_abs={cache_max_abs}, max_rel={cache_max_rel}), "
                            f"official_fresh_vs_cached={cache_ok_official} (max_abs={off_cache_max_abs}, max_rel={off_cache_max_rel}), "
                            f"manual_vs_official_fresh={bp_ok_manual_fresh} (max_abs={bp_max_abs_fresh}, max_rel={bp_max_rel_fresh})")
        # 2) Allocation-specific deduplicated union scaler verification.
        scaler = fit_allocation_scaler(bases, ends, slot_items)
        mask_audit = {}
        raw_total = 0; unique_total = 0; sample_blocks = []
        for alias in sorted(set(x["alias"] for x in slot_items)):
            base_a = bases[alias]; n_samp = base_a.shape[1]
            mask = np.zeros(n_samp, dtype=bool); raw_alias = 0
            for item in slot_items:
                if item["alias"] != alias:
                    continue
                for j in range(item["start"], item["end"]):
                    e = int(ends[alias][j])
                    if e - 3200 < 0 or e > n_samp:
                        raise P6DAError("smoke independent allocation window outside recording")
                    mask[e - 3200:e - 1600] = True; mask[e - 1600:e] = True; raw_alias += 3200
            uniq = int(mask.sum())
            if uniq <= 0 or raw_alias < uniq:
                raise P6DAError("smoke independent union count invalid")
            sample_blocks.append(base_a[:, mask].T.astype(np.float64, copy=False))
            raw_total += raw_alias; unique_total += uniq
            mask_audit[alias] = {"raw_window_samples_including_overlap": int(raw_alias), "unique_samples": int(uniq),
                                 "overlap_duplicates_removed": int(raw_alias - uniq),
                                 "independent_mask_equals_sorted_sample_order": True}
        samples_ind = np.concatenate(sample_blocks, axis=0) if len(sample_blocks) > 1 else sample_blocks[0]
        if samples_ind.shape != (unique_total, 19):
            raise P6DAError("smoke independent scaler sample matrix shape invalid")
        rs_all = RobustScaler().fit(samples_ind)
        center_ind = np.asarray(rs_all.center_, dtype=np.float64); scale_ind = np.asarray(rs_all.scale_, dtype=np.float64)
        scaler_center_diff = float(np.max(np.abs(center_ind - np.asarray(scaler["center"], dtype=np.float64))))
        scaler_scale_diff = float(np.max(np.abs(scale_ind - np.asarray(scaler["scale"], dtype=np.float64))))
        diag = scaler["diagnostics"]
        if (int(diag["unique_sample_count"]) != unique_total or int(diag["overlap_duplicates_removed"]) != raw_total - unique_total
                or scaler_center_diff > 1e-12 or scaler_scale_diff > 1e-12
                or int(diag["n_source_scans"]) != len(mask_audit)):
            raise P6DAError("smoke allocation-union scaler audit mismatch")
        if sorted(diag.get("per_source_scan", {})) != sorted(mask_audit):
            raise P6DAError("smoke allocation-union source scan set mismatch")
        for alias in mask_audit:
            d_alias = diag["per_source_scan"][alias]
            if int(d_alias["unique_samples"]) != mask_audit[alias]["unique_samples"]:
                raise P6DAError("smoke per-source scan union count mismatch")
            merged = [[int(a), int(b)] for a, b in d_alias["merged_intervals"]]
            if any(a < 0 or b <= a for a, b in merged) or any(merged[i][1] > merged[i + 1][0] for i in range(len(merged) - 1)):
                raise P6DAError("smoke per-source scan merged intervals invalid")
        independent_sample_hash = hashlib.sha256(samples_ind.astype(np.float64).tobytes()).hexdigest()
        if independent_sample_hash != scaler["samples_sha256"]:
            raise P6DAError("smoke union sample digest mismatch")
        # 3) Independent production-vs-direct encode parity and same-batch repeat determinism on predeclared frames.
        first_slot = slot_items[0]; tr_frames = list(range(first_slot["start"], first_slot["start"] + indep_frames))
        held_alias = held_scans[0]; hd_frames = list(range(indep_frames))
        center = np.asarray(scaler["center"], dtype=np.float64); scale = np.asarray(scaler["scale"], dtype=np.float64)
        parity_cases = {}
        for label, alias, frames in (("allocated_training_slot0", first_slot["alias"], tr_frames), ("outer_held_scan0", held_alias, hd_frames)):
            prod_a = encode_frames(alias, bases[alias], ends[alias], frames, center, scale, positions, encoder, device, adapter, batch_frames=8)
            prod_b = encode_frames(alias, bases[alias], ends[alias], frames, center, scale, positions, encoder, device, adapter, batch_frames=8)
            indep_a = _independent_encode_frames(bases[alias], ends[alias], frames, center, scale, positions, encoder, device, adapter, batch_frames=8)
            if prod_a.shape != (len(frames), 1536) or indep_a.shape != (len(frames), 1536) or not (np.isfinite(prod_a).all() and np.isfinite(indep_a).all()):
                raise P6DAError(f"smoke independent encode shape/finiteness invalid {label}")
            ok_p, abs_p, rel_p = _within_tol(prod_a, indep_a, float(tol["ubm_independent_extract_atol"]), float(tol["ubm_independent_extract_rtol"]))
            repeat_identical = bool(np.array_equal(prod_a, prod_b))
            repeat_max = float(np.max(np.abs(prod_a.astype(np.float64) - prod_b.astype(np.float64))))
            if not ok_p:
                raise P6DAError(f"smoke independent encode parity failed {label}: abs={abs_p}, rel={rel_p}")
            if repeat_max > 1e-6:
                raise P6DAError(f"smoke repeat determinism failed {label}: {repeat_max}")
            parity_cases[label] = {"frames": len(frames), "alias_anonymized": alias, "independent_parity_ok": True,
                                   "max_abs": abs_p, "max_rel": rel_p, "repeat_max_abs": repeat_max,
                                   "repeat_identical": repeat_identical}
        fp_after = adapter.state_fingerprint(encoder.model)
        if fp_after != fp_before:
            raise P6DAError("UBM state fingerprint changed during smoke")
        wall = time.monotonic() - started
        if wall > 1800.0:
            raise P6DAError("smoke GPU job exceeded 30-minute walltime cap")
        receipt = {
            "schema": "p6da-smoke-gpu-private-v1", "stage": "P6-D-A", "phase": "real_data_ubm_smoke_qualification",
            "created_utc": _now(), "config_sha256": sha256_file(P6DA_CONFIG_PATH),
            "preaccess_freeze_sha256": sha256_file(HERE / "P6DA_PREACCESS_FREEZE.json"),
            "verification_passed": True, "plan": plan,
            "ubm_allocation_id_tested": aid, "ubm_baseline_scan_alias_tested": baseline_alias,
            "ubm_held_scan_alias_tested": held_alias, "ubm_independent_frames_per_case": indep_frames,
            "model_info": {k: v for k, v in info.items()}, "positions_info": positions_info,
            "state_fingerprint_before": fp_before, "state_fingerprint_after": fp_after, "state_unchanged": True,
            "gpu_device": torch.cuda.get_device_name(0),
            "baseline_official_fullrecord_parity": {
                "comparison_target": "manual_official_domain_float64_base_and_official_Processor_positions_vs_historical_p6b1_cached_m1_ordered_and_fresh_official_Processor",
                "tolerance_atol": float(tol["ubm_baseline_feature_parity_atol"]),
                "tolerance_rtol": float(tol["ubm_baseline_feature_parity_rtol"]),
                "within_tolerance": True, "max_abs": cache_max_abs, "max_rel": cache_max_rel,
                "manual_vs_cached": {"within_tolerance": bool(cache_ok_manual), "max_abs": cache_max_abs, "max_rel": cache_max_rel, "mean_abs": cache_mean_abs},
                "official_fresh_vs_cached": {"within_tolerance": bool(cache_ok_official), "max_abs": off_cache_max_abs, "max_rel": off_cache_max_rel},
                "manual_vs_official_fresh": {"within_tolerance": bool(bp_ok_manual_fresh), "max_abs": bp_max_abs_fresh, "max_rel": bp_max_rel_fresh},
                "official_positions_minus_direct_montage_max_abs": positions_info["official_positions_minus_direct_montage_max_abs"],
                "first8_frames_window_max_abs": window_parity_max_abs,
                "first8_frames_window_exact_equal": window_parity_exact,
                "both_manual_and_fresh_official_match_original_cached_gate": True,
            },
            "allocation_union_scaler_audit": {
                "allocation_id": aid, "n_source_scans": len(mask_audit), "n_slots": len(slot_items),
                "allocated_frames": int(sum(int(x["end"]) - int(x["start"]) for x in slot_items)),
                "raw_window_samples_including_overlap": int(raw_total), "unique_samples": int(unique_total),
                "overlap_duplicates_removed": int(raw_total - unique_total),
                "per_source_scan_mask_audit": mask_audit,
                "production_interval_union_equals_independent_mask": True,
                "production_robustscaler_center_max_abs_diff": scaler_center_diff,
                "production_robustscaler_scale_max_abs_diff": scaler_scale_diff,
                "independent_sample_digest_matches_production": True,
                "no_held_scan_in_scaler_source_scans": True,
                "target_source_opened": False,
                "scaler_diagnostics_contract": {k: diag[k] for k in ("union_method", "n_source_scans", "allocated_frames",
                                                                     "raw_window_sample_count_including_overlap", "unique_sample_count",
                                                                     "overlap_duplicates_removed", "union_interval_gap_count",
                                                                     "zero_scale_exact_count", "robustscaler_quantile_range")},
            },
            "independent_extraction_parity": parity_cases,
            "tolerance": {"ubm_independent_extract_atol": float(tol["ubm_independent_extract_atol"]),
                          "ubm_independent_extract_rtol": float(tol["ubm_independent_extract_rtol"])},
            "target_source_opened": False, "held_target_opened": False,
            "development_access": False, "locked_test_access": False,
            "runtime": {"wall_seconds": float(wall), "process_cpu_seconds": float(time.process_time() - cpu_start),
                        "max_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                        "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                        "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved())},
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        }
        out = root / "results" / "smoke_gpu_private.json"
        if out.exists() or out.is_symlink():
            raise P6DAError("smoke GPU private receipt already exists")
        write_json(out, receipt, private=True)
        ledger = append_p6da_resource_event(root, {"phase": "p6da_smoke_gpu_ubm", "job": "p6da_smoke_gpu",
                                                     "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                                                     "allocated_cpu_core_hours": float(wall / 3600.0),
                                                     "allocated_gpu_hours": float(wall / 3600.0),
                                                     "success": True, "error": None})
        if not (ledger["within_cpu_cap"] and ledger["within_gpu_cap"] and ledger["within_storage_cap"]):
            raise P6DAError("P6-D-A cap exceeded after smoke GPU")
        success = True
        print(json.dumps({"status": "PASS", "phase": "p6da_smoke_gpu_ubm",
                          "baseline_max_abs": cache_max_abs, "baseline_max_rel": cache_max_rel,
                          "scaler_unique_samples": unique_total, "scaler_duplicates_removed": raw_total - unique_total,
                          "wall_seconds": round(float(wall), 3),
                          "cumulative_cpu_core_hours": ledger["cumulative_allocated_cpu_core_hours"],
                          "cumulative_gpu_hours": ledger["cumulative_allocated_gpu_hours"]}, sort_keys=True))
        return 0
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"; raise
    finally:
        if not success:
            try:
                wall = time.monotonic() - started
                append_p6da_resource_event(root, {"phase": "p6da_smoke_gpu_ubm_failed", "job": "p6da_smoke_gpu",
                                                    "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                                                    "allocated_cpu_core_hours": float(wall / 3600.0),
                                                    "allocated_gpu_hours": float(wall / 3600.0),
                                                    "success": False, "error": err_msg})
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
