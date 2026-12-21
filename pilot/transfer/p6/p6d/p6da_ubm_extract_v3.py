#!/usr/bin/env python3
"""P6-D-A Task 2 (GPU, official UBM env): allocation-specific UBM alternative-scaler feature extraction.

One job per outer universe (48 allocations), <30 min/job, sequential, max one GPU.
For each allocation: docker-free official source encoder; per source scan deduplicated union of
post-filtering/post-resampling sample indices covered by allocated training windows (each physical
sample once; no overlap duplication/unallocated gaps/held/unallocated samples); official sklearn
RobustScaler fit per channel on unique allocated samples; applied to allocated training and held
evaluation windows; official clip +-20, two 8-s halves, MNI305 positions, batch_frames=8, bf16
Ampere varlen-attention precision; target-free extraction; writes private feature caches/receipts.
"""
from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[3]
for _d in (str(HERE), str(WORKTREE / "pilot/transfer/p6/p6b1"), str(WORKTREE / "pilot/transfer/p6/p6a1")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from p6da_common import (BUDGETS, NS, P6DA_CONFIG_PATH, P6DAError, append_p6da_resource_event, load_json,
                         load_p6da_predeclaration, now, p6d_allocations, sha256_file, verify_p6da_config,
                         verify_p6da_preaccess_freeze, verify_p6da_role_binding, write_json)

HALF = 1600
WIN = 3200
CHUNK_FRAMES = 128


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ints = sorted((int(a), int(b)) for a, b in intervals)
    if any(a < 0 or b <= a for a, b in ints):
        raise P6DAError("invalid sample interval")
    merged = [list(ints[0])]
    for a, b in ints[1:]:
        if a <= merged[-1][1]:
            if b > merged[-1][1]:
                merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(int(a), int(b)) for a, b in merged]


def allocation_union_intervals(support_ends: Mapping[str, np.ndarray], slot_items: list[dict[str, Any]]) -> tuple[dict[str, list[tuple[int, int]]], dict[str, Any]]:
    """Return per-source-scan deduplicated sample-index union intervals covered by allocated training windows."""
    per_alias_raw: dict[str, list[tuple[int, int]]] = {}
    raw_window_samples = 0; frame_count = 0
    for item in slot_items:
        alias = str(item["alias"]); st = int(item["start"]); en = int(item["end"])
        if alias not in support_ends:
            raise P6DAError(f"support_ends missing source scan {alias}")
        ends = np.asarray(support_ends[alias], dtype=np.int64)
        if ends.shape != (501,):
            raise P6DAError("support_ends shape invalid")
        if not (0 <= st < en <= 501):
            raise P6DAError("slot segment bounds invalid")
        frame_count += (en - st)
        ints = per_alias_raw.setdefault(alias, [])
        for j in range(st, en):
            e = int(ends[j])
            ints.append((e - WIN, e - HALF)); ints.append((e - HALF, e))
            raw_window_samples += 2 * HALF
    per_alias: dict[str, list[tuple[int, int]]] = {}
    unique_total = 0; gap_count = 0
    for alias, ints in per_alias_raw.items():
        if any(a < 0 for a, b in ints):
            raise P6DAError("allocated window crosses recording start")
        merged = _merge_intervals(ints)
        per_alias[alias] = merged
        unique_total += sum(b - a for a, b in merged)
        gap_count += max(len(merged) - 1, 0)
    dup_removed = raw_window_samples - unique_total
    if unique_total <= 0 or dup_removed < 0:
        raise P6DAError("invalid union sample counts")
    return per_alias, {"n_slots": len(slot_items), "allocated_frames": int(frame_count),
                       "raw_window_sample_count_including_overlap": int(raw_window_samples),
                       "unique_sample_count": int(unique_total), "overlap_duplicates_removed": int(dup_removed),
                       "union_interval_gap_count": int(gap_count),
                       "per_source_scan_interval_counts": {a: int(sum(b - s for s, b in v)) for a, v in per_alias.items()},
                       "per_source_scan_intervals": {a: [[int(s), int(b)] for s, b in v] for a, v in per_alias.items()}}


def fit_allocation_scaler(filtered_bases: Mapping[str, np.ndarray], support_ends: Mapping[str, np.ndarray],
                          slot_items: list[dict[str, Any]]) -> dict[str, Any]:
    from sklearn.preprocessing import RobustScaler
    # Independent union interval diagnostic is computed before sampling and reconciled below.
    expected_union, _ = allocation_union_intervals(support_ends, slot_items)
    grouped: dict[str, list[tuple[int, int]]] = {}
    for item in slot_items:
        alias = str(item["alias"]); ends = np.asarray(support_ends[alias], dtype=np.int64)
        st = int(item["start"]); en = int(item["end"])
        if not (0 <= st < en <= 501): raise P6DAError("slot segment bounds invalid")
        for j in range(st, en):
            e = int(ends[j]); grouped.setdefault(alias, []).append((e - WIN, e - HALF)); grouped[alias].append((e - HALF, e))
    blocks = []; diag_per_alias = {}; raw_samples = 0; unique_samples = 0; gap_count = 0
    for alias, ints in sorted(grouped.items()):
        if np.any([a < 0 for a, b in ints]): raise P6DAError("allocated window crosses start")
        merged = _merge_intervals(ints)
        if merged != expected_union.get(alias, []):
            raise P6DAError(f"deduplicated sample union reconciliation failed for {alias}")
        base = filtered_bases[alias]
        n_samp = base.shape[1]
        if any(b > n_samp for a, b in merged): raise P6DAError(f"allocated window exceeds recording for {alias}")
        raw_samples += sum(b - a for a, b in ints)
        uniq = sum(b - a for a, b in merged); unique_samples += uniq
        gap_count += max(len(merged) - 1, 0)
        arrs = [base[:, a:b].T.astype(np.float64, copy=False) for a, b in merged]
        block = np.concatenate(arrs, axis=0) if len(arrs) > 1 else arrs[0]
        if block.ndim != 2 or block.shape[1] != 19 or block.shape[0] != uniq or not np.isfinite(block).all():
            raise P6DAError("allocation scaler sample matrix invalid")
        blocks.append(block)
        diag_per_alias[alias] = {"merged_intervals": [[int(a), int(b)] for a, b in merged], "unique_samples": int(uniq),
                                 "interval_gap_count": int(max(len(merged) - 1, 0))}
    if len(blocks) != len(set(item["alias"] for item in slot_items)):
        raise P6DAError("source scan grouping mismatch")
    if sum(len(v) for v in expected_union.values()) != len(blocks):
        raise P6DAError("source scan union count mismatch")
    samples = np.concatenate(blocks, axis=0) if len(blocks) > 1 else blocks[0]
    if samples.shape != (unique_samples, 19) or not np.isfinite(samples).all():
        raise P6DAError("allocation scaler samples invalid")
    rs = RobustScaler()
    rs.fit(samples)
    center = np.asarray(rs.center_, dtype=np.float64); scale = np.asarray(rs.scale_, dtype=np.float64)
    if center.shape != (19,) or scale.shape != (19,) or not (np.isfinite(center).all() and np.isfinite(scale).all()) or np.any(scale <= 0):
        raise P6DAError("official RobustScaler center/scale invalid")
    zero_scale_any = bool(np.any(np.asarray(rs.scale_, dtype=np.float64) == 0.0))
    # sample digest uses explicit concatenated unique-sample order
    h = hashlib.sha256(samples.astype(np.float64, copy=False).tobytes()).hexdigest()
    diag = {
        "n_source_scans": len(blocks), "allocated_frames": int(sum(int(i["end"]) - int(i["start"]) for i in slot_items)),
        "union_method": "per-source-scan deduplicated merge of exact sample intervals [end-3200,end-1600) U [end-1600,end) at 200Hz for all allocated support-frame windows; each physical sample once; excluded gaps/held/unallocated samples",
        "raw_window_sample_count_including_overlap": int(raw_samples), "unique_sample_count": int(unique_samples),
        "overlap_duplicates_removed": int(raw_samples - unique_samples), "union_interval_gap_count": int(gap_count),
        "per_source_scan": diag_per_alias, "scaler_center": [float(x) for x in center.tolist()],
        "scaler_scale": [float(x) for x in scale.tolist()], "zero_scale_exact_count": int(np.sum(scale == 0.0)),
        "sklearn_robustscaler_zero_scale_handled": True, "scaler_fit_sample_sha256_private": h,
        "robustscaler_quantile_range": [25.0, 75.0],
    }
    return {"center": center, "scale": scale, "diagnostics": diag, "samples_sha256": h}


def make_scaled_windows(base: np.ndarray, ends: np.ndarray, frame_indices: list[int],
                        center: np.ndarray, scale: np.ndarray) -> np.ndarray:
    # Preserve float64 official pre-window domain for scaling/clip, then cast float32 at window output.
    n = len(frame_indices)
    x = np.empty((2 * n, 19, HALF), dtype=np.float64)
    for i, j in enumerate(frame_indices):
        e = int(ends[j])
        if e - WIN < 0 or e > base.shape[1]:
            raise P6DAError("window outside recording bounds")
        x[2 * i] = base[:, e - WIN:e - HALF]
        x[2 * i + 1] = base[:, e - HALF:e]
    xs = (x - center[None, :, None]) / scale[None, :, None]
    np.clip(xs, -20.0, 20.0, out=xs)
    return xs.astype(np.float32, copy=False)


def encode_frames(alias: str, base: np.ndarray, ends: np.ndarray, frames: list[int], center: np.ndarray,
                  scale: np.ndarray, positions: np.ndarray, encoder: Any, device: Any,
                  adapter_mod: Any, batch_frames: int = 8) -> np.ndarray:
    import torch
    out_parts = []
    n = len(frames)
    if n == 0:
        raise P6DAError("empty frame list")
    for start in range(0, n, CHUNK_FRAMES):
        chunk_idx = frames[start:min(n, start + CHUNK_FRAMES)]
        x = make_scaled_windows(base, ends, chunk_idx, center, scale)
        pos = np.broadcast_to(positions[None, :, :], (len(x), 19, 3)).copy()
        with torch.inference_mode():
            out = adapter_mod.encode_pooled_from_halves(x, pos, encoder, device, batch_frames=batch_frames)
        feats = np.asarray(out["ordered2"], dtype=np.float32)
        if feats.shape != (len(chunk_idx), 1536) or not np.isfinite(feats).all():
            raise P6DAError("UBM alternative features invalid")
        out_parts.append(feats)
        del x, pos, out, feats
    arr = np.concatenate(out_parts, axis=0)
    if arr.shape != (n, 1536) or not np.isfinite(arr).all():
        raise P6DAError("UBM alternative scan features invalid")
    return arr


def official_positions(adapter_mod: Any, source_root: Path, local_folder: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Official Processor/ChannelPositions MNI305 channel positions (same contract as P6-B1 UBM extraction).

    P6-B1 extraction used the official Processor channel_positions directly. Direct
    montage lookup differs by ~7.45e-9; under the official A6000 bf16 varlen attention
    path that tiny difference changes pooled features beyond frozen tolerance, so the
    production alternative-scaler extraction must use official Processor positions.
    """
    import mne
    proc = adapter_mod.make_processor(source_root, local_folder)
    rng = np.random.default_rng(1)
    syn = rng.normal(scale=20.0, size=(19, 250 * 120)).astype(np.float32)
    raw = adapter_mod.make_raw_for_processor(syn, sfreq=250.0)
    with mne.utils.use_log_level("WARNING"):
        out = proc(raw, starts=[1.0], duration=8.0)
    pos = out["channel_positions"][0].detach().cpu().numpy().astype(np.float32)
    direct = np.asarray(adapter_mod.montage_positions(), dtype=np.float32)
    if pos.shape != (19, 3) or not np.isfinite(pos).all() or direct.shape != (19, 3):
        raise P6DAError("official Processor positions shape/finiteness invalid")
    diff = float(np.max(np.abs(pos - direct)))
    return pos, {"official_processor_positions_used": True,
                  "official_positions_minus_direct_montage_max_abs": diff,
                  "positions_shape": [19, 3]}


def state_fingerprint(model: Any) -> str:
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode("utf-8")); h.update(tensor.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--universe", type=int, required=True, choices=[0, 1, 2, 3])
    ap.add_argument("--private-root", type=Path, default=None)
    args = ap.parse_args()
    started = time.monotonic(); cpu_start = time.process_time()
    root = args.private_root.resolve() if args.private_root else Path(os.environ.get("P6DA_PRIVATE_ROOT") or os.environ["P6D_PRIVATE_ROOT"]).resolve()
    success = False; err_msg = None
    try:
        verify_p6da_config(); verify_p6da_preaccess_freeze()
        pre = load_p6da_predeclaration(root); rb = verify_p6da_role_binding(pre, verify_reuse_hashes=False)
        manifest = load_json(WORKTREE / "pilot/transfer/p6/p6b0/P6B0_ALLOCATION_MANIFEST.json")
        allocs_all = p6d_allocations(manifest)
        allocs = sorted([a for a in allocs_all if int(a["universe"]) == int(args.universe)], key=lambda a: a["allocation_id"])
        if len(allocs) != 48: raise P6DAError(f"expected 48 allocations for universe {args.universe}")
        u = int(args.universe)
        folds = rb["folds_by_universe"][str(u)]
        held_scans = list(folds["held_scans"]); fit_participants = set(folds["fit_participants"]); held_participants = set(folds["held_participants"])
        if fit_participants & held_participants: raise P6DAError("outer participants overlap")
        slot_map = {int(s["slot"]): str(s["fit_scan_alias"]) for s in rb["slot_by_universe"][str(u)]}
        # filtered bases
        fbase_root = root / "features" / "ubm_filtered_base"
        filtered: dict[str, np.ndarray] = {}; ends_by_alias: dict[str, np.ndarray] = {}
        for alias in rb["all_scan_aliases"]:
            mp = fbase_root / f"{alias}.meta.json"; npth = fbase_root / f"{alias}.npy"
            if not mp.is_file() or not npth.is_file() or mp.is_symlink() or npth.is_symlink():
                raise P6DAError("filtered base missing/symlinked")
            meta = load_json(mp)
            if meta.get("schema") != "p6da-ubm-filtered-base-v1" or meta.get("alias") != alias or meta.get("target_source_opened") is not False:
                raise P6DAError("filtered base meta invalid")
            if sha256_file(npth) != meta.get("sha256") or npth.stat().st_size != int(meta.get("bytes", -1)):
                raise P6DAError("filtered base hash mismatch")
            arr = np.load(npth, allow_pickle=False)
            if arr.shape != tuple(meta["shape"]) or arr.dtype != np.float64 or meta.get("dtype") != "float64" or not np.isfinite(arr).all():
                raise P6DAError("filtered base array invalid (v2 requires official-domain float64 base)")
            filtered[alias] = arr; ends_by_alias[alias] = np.asarray(meta["support_ends_200hz_samples"], dtype=np.int64)
        # encoder / official source
        import torch
        import p6a1_ubm as adapter
        mp1 = rb["model_paths"]["M1"]
        src_root = Path(mp1["source_root"]).resolve(); local_folder = Path(mp1["local_folder"]).resolve()
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or "A6000" not in torch.cuda.get_device_name(0):
            raise P6DAError("exactly one allocated A6000 GPU required")
        device = torch.device("cuda")
        torch.cuda.reset_peak_memory_stats()
        positions, positions_info = official_positions(adapter, src_root, local_folder)
        if positions.shape != (19, 3) or not np.isfinite(positions).all():
            raise P6DAError("official montage positions invalid")
        # align direct montage positions against official Processor positions on one synthetic event later in smoke; P6-A1 verified parity
        encoder, info = adapter.load_ubm(src_root, local_folder, device)
        if info.get("loaded_state_sha256") != "d61dcf1789cf7ff17e59cba000a9c5246cd9d63703c6c1f2a0b04d7d5921373a":
            raise P6DAError("UBM loaded-state fingerprint mismatch")
        if info.get("checkpoint_sha256") != "43ff00ec3aa96ea2756def8be94512de01d24df99c53ed02903253e7ef3aad83":
            raise P6DAError("UBM checkpoint hash mismatch")
        if any(p.requires_grad for p in encoder.parameters()) or encoder.training:
            raise P6DAError("UBM encoder not eval/frozen")
        fp_before = state_fingerprint(encoder.model)
        if fp_before != info["loaded_state_sha256"]:
            raise P6DAError("UBM encoder initial fingerprint mismatch")
        feat_dir = root / "features" / "ubm_alternative"; feat_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        receipt_dir = root / "extraction"; receipt_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        job_receipt_path = receipt_dir / f"ubm_alt_universe_u{u}_private.json"
        if job_receipt_path.exists() or job_receipt_path.is_symlink():
            raise P6DAError("UBM extraction universe receipt exists")
        allocation_receipts = {}
        for idx_alloc, alloc in enumerate(allocs):
            aid = str(alloc["allocation_id"])
            npz_path = feat_dir / f"{aid}.npz"; meta_path = feat_dir / f"{aid}.meta.json"
            if npz_path.exists() or meta_path.exists() or npz_path.is_symlink() or meta_path.is_symlink():
                raise P6DAError(f"refusing overwrite alt features {aid}")
            slots = [int(s) for s in alloc["sorted_slots"]]
            seg_by_slot = {int(s["slot"]): s for s in alloc["slot_segments"]}
            slot_items = []
            for s in slots:
                al = slot_map[s]
                pa = rb["scan_alias_to_participant_alias"][al]
                if pa not in fit_participants or rb["participant_alias_to_scans"][pa][0] != al:
                    raise P6DAError("allocated slot invalid/not outer-fit lex-first")
                seg = seg_by_slot[s]
                st, en = int(seg["start"]), int(seg["end_exclusive"])
                if int(seg["length"]) != en - st or not (0 <= st < en <= 501):
                    raise P6DAError("slot segment invalid")
                slot_items.append({"slot": s, "alias": al, "start": st, "end": en})
            if any(al in set(held_scans) for al in [x["alias"] for x in slot_items]):
                raise P6DAError("held scan in allocated training slots")
            # assert strictly training only slot items unique scans
            if len({x["alias"] for x in slot_items}) != len(slot_items):
                raise P6DAError("duplicate allocated source scan")
            scaler = fit_allocation_scaler(filtered, ends_by_alias, slot_items)
            if scaler["diagnostics"]["unique_sample_count"] <= 0:
                raise P6DAError("empty scaler sample union")
            # Encode allocated training frames per slot in sorted slot order
            train_parts = []
            for item in slot_items:
                frames = list(range(item["start"], item["end"]))
                feat = encode_frames(item["alias"], filtered[item["alias"]], ends_by_alias[item["alias"]], frames,
                                     scaler["center"], scaler["scale"], positions, encoder, device, adapter, batch_frames=8)
                train_parts.append(feat)
            train_features = np.concatenate(train_parts, axis=0).astype(np.float32, copy=False)
            if train_features.shape != (int(alloc["budget"]), 1536) or not np.isfinite(train_features).all():
                raise P6DAError("UBM alt training features invalid")
            # Encode all outer-held scans full 501 frames
            held_parts = []
            for h_alias in held_scans:
                pa = rb["scan_alias_to_participant_alias"][h_alias]
                if pa not in held_participants:
                    raise P6DAError("held scan participant not outer-held")
                feat = encode_frames(h_alias, filtered[h_alias], ends_by_alias[h_alias], list(range(501)),
                                     scaler["center"], scaler["scale"], positions, encoder, device, adapter, batch_frames=8)
                held_parts.append(feat)
            held_features = np.stack(held_parts, axis=0).astype(np.float32, copy=False)
            if held_features.shape != (len(held_scans), 501, 1536) or not np.isfinite(held_features).all():
                raise P6DAError("UBM alt held features invalid")
            # atomic save npz
            tmp_npz = feat_dir / f".{aid}.tmp.npz"
            if tmp_npz.exists(): raise P6DAError("stale alt feature tmp")
            with tmp_npz.open("wb") as f:
                np.savez(f, train_features=train_features, held_features=held_features)
            os.chmod(tmp_npz, 0o600); h = sha256_file(tmp_npz); nb = int(tmp_npz.stat().st_size)
            os.replace(tmp_npz, npz_path)
            meta = {
                "schema": "p6da-ubm-alternative-feature-cache-v1", "stage": "P6-D-A", "created_utc": _now(),
                "allocation_id": aid, "variant": "M1_ordered", "universe": u, "draw": int(alloc["draw"]),
                "budget": int(alloc["budget"]), "n_participants": int(alloc["n_participants"]),
                "slot_items": slot_items, "held_aliases": held_scans,
                "held_participant_aliases": [rb["scan_alias_to_participant_alias"][h] for h in held_scans],
                "fit_participants": sorted(fit_participants), "held_participants": sorted(held_participants),
                "scaler_diagnostics": scaler["diagnostics"], "scaler_center": [float(x) for x in scaler["center"].tolist()],
                "scaler_scale": [float(x) for x in scaler["scale"].tolist()],
                "scaler_fit_sample_sha256_private": scaler["samples_sha256"],
                "train_features_shape": [int(x) for x in train_features.shape], "held_features_shape": [int(x) for x in held_features.shape],
                "target_source_opened": False, "held_target_opened": False,
                "encoder_loaded_state_sha256": info["loaded_state_sha256"], "encoder_checkpoint_sha256": info["checkpoint_sha256"],
                "encoder_source_revision": info["source_revision"],
                "batch_frames": 8, "clamp": 20.0, "windows_per_frame": 2, "half_samples": 1600,
                "filtered_base_dtype": "float64", "scaling_precision": "float64_official_domain_before_window_float32_cast",
                "positions_direct_mni305": False, "positions_official_processor_mni305": True,
                "official_processor_positions_minus_direct_montage_max_abs": positions_info["official_positions_minus_direct_montage_max_abs"],
                "channel_order_19": True,
                "bytes": nb, "sha256": h, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            }
            write_json(meta_path, meta, private=True)
            allocation_receipts[aid] = {"bytes": int(nb), "sha256": h, "meta_sha256": sha256_file(meta_path),
                                        "train_rows": int(train_features.shape[0]), "held_scans": int(held_features.shape[0]),
                                        "scaler_unique_samples": int(scaler["diagnostics"]["unique_sample_count"]),
                                        "scaler_duplicates_removed": int(scaler["diagnostics"]["overlap_duplicates_removed"]),
                                        "scaler_gap_count": int(scaler["diagnostics"]["union_interval_gap_count"])}
            print(f"UBM alt features complete allocation={aid} ({idx_alloc+1}/{len(allocs)})", flush=True)
            del train_features, held_features, train_parts, held_parts
            gc.collect(); torch.cuda.empty_cache()
        fp_after = state_fingerprint(encoder.model)
        if fp_after != fp_before:
            raise P6DAError("UBM encoder state changed during extraction")
        jr = {"schema": "p6da-ubm-alternative-extraction-job-private-v1", "stage": "P6-D-A", "created_utc": _now(),
              "universe": u, "allocations": [str(a["allocation_id"]) for a in allocs],
              "allocation_receipts": allocation_receipts, "config_sha256": sha256_file(P6DA_CONFIG_PATH),
              "model_info": {k: v for k, v in info.items()}, "positions_info": positions_info,
              "state_fingerprint_before": fp_before, "state_fingerprint_after": fp_after,
              "state_unchanged": True, "target_source_opened": False, "held_target_opened": False,
              "runtime": {"wall_seconds": float(time.monotonic() - started), "process_cpu_seconds": float(time.process_time() - cpu_start),
                          "max_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                          "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                          "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                          "gpu_device": torch.cuda.get_device_name(0)},
              "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
        write_json(job_receipt_path, jr, private=True)
        wall = time.monotonic() - started
        ledger = append_p6da_resource_event(root, {"phase": "p6da_ubm_alternative_extraction", "job": f"p6da_ubm_extract_u{u}",
                                                    "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                                                    "allocated_cpu_core_hours": float(wall / 3600.0), "allocated_gpu_hours": float(wall / 3600.0),
                                                    "success": True, "error": None, "universe": u, "allocation_count": len(allocs)})
        if not (ledger["within_cpu_cap"] and ledger["within_gpu_cap"] and ledger["within_storage_cap"]):
            raise P6DAError("P6-D-A cumulative cap exceeded after UBM extraction")
        success = True
        print(json.dumps({"status": "PASS", "phase": "p6da_ubm_alternative_extraction", "universe": u,
                          "allocations": len(allocs), "wall_seconds": round(float(wall), 3),
                          "cumulative_cpu_core_hours": ledger["cumulative_allocated_cpu_core_hours"],
                          "cumulative_gpu_hours": ledger["cumulative_allocated_gpu_hours"],
                          "private_storage_bytes": ledger["storage_current_p6da_root"]["apparent_bytes"]}, sort_keys=True))
        return 0
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"; raise
    finally:
        if not success:
            try:
                wall = time.monotonic() - started
                append_p6da_resource_event(root, {"phase": "p6da_ubm_alternative_extraction_failed", "job": f"p6da_ubm_extract_u{args.universe}",
                                                    "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                                                    "allocated_cpu_core_hours": float(wall / 3600.0), "allocated_gpu_hours": float(wall / 3600.0),
                                                    "success": False, "error": err_msg, "universe": args.universe})
            except Exception: pass


if __name__ == "__main__":
    raise SystemExit(main())
