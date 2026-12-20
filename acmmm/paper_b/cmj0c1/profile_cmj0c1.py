#!/usr/bin/env python3
"""CMJ-0C1 GPU workload profile on one real validation signal (no labels, no metrics/scoring)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_CMJ0B = _HERE.parent / "cmj0b"
for _p in (str(_CMJ0B), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import normalization as N  # noqa: E402
from cmj0b_access import DEFAULT_CACHE_ROOT, DEFAULT_PRIVATE_ROOT, load_guard, signals_path  # noqa: E402


def count_blocks_by_size(cache_root: Path, sids, bs: int):
    total = 0; per_subject = {}
    for sid in sids:
        with h5py.File(signals_path(cache_root, "validation", sid), "r") as f:
            n = int(f["signals"].shape[0])
        b = (n + bs - 1) // bs
        per_subject[sid] = {"epochs": n, "blocks": b}
        total += b
    return total, per_subject


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--cache-root", default=str(DEFAULT_CACHE_ROOT))
    ap.add_argument("--checkpoint-dir", default=str(DEFAULT_PRIVATE_ROOT / "checkpoints"))
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("profile expects GPU")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    guard = load_guard()
    sids = sorted(guard.partitions["validation"]["subject_ids"])
    cache_root = Path(args.cache_root)
    # Real validation signal for the first validation subject; no labels loaded.
    s0 = sids[0]
    with h5py.File(signals_path(cache_root, "validation", s0), "r") as f:
        x = torch.from_numpy(f["signals"][:].astype(np.float32, copy=False)).to(device)
    n0 = int(x.shape[0])
    state = torch.load(Path(args.checkpoint_dir) / "source_seed2027.pt", map_location="cpu", weights_only=False)["state_dict"]
    blocks16 = N.make_blocks(N.chronological_indices(n0), 16)
    # Warm-up.
    with torch.no_grad():
        _ = N.predict_source_batched(x[:32], state, device)
    timings = {}
    for cid in N.CANDIDATE_IDS:
        lr = N.SELECTED_LRS[2027]
        t0 = time.perf_counter()
        logits, disp, losses, _ = N.evaluate_subject_stream(x, blocks16, cid, state, lr, device, collector=None)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError(f"non-finite profile logits {cid}")
        timings[cid] = {"seconds_for_subject0_block16": dt, "n_blocks_subject0": len(blocks16),
                        "seconds_per_block_approx": dt / max(1, len(blocks16))}
        del logits
    # Model-build/empty-call overhead estimate for each candidate (empty block sequence).
    for cid in N.CANDIDATE_IDS:
        t0 = time.perf_counter()
        try:
            _ = N.evaluate_subject_stream(x[:1], [], cid, state, N.SELECTED_LRS[2027], device, collector=None)
        except Exception:
            pass
        torch.cuda.synchronize()
        timings[cid]["empty_call_seconds_approx"] = time.perf_counter() - t0
    # Block-size profiles for C1/C3 secondary diagnostics on subject0 blocks.
    sec_profiles = {}
    for bs in N.SECONDARY_BLOCK_SIZES:
        blocks = N.make_blocks(N.chronological_indices(n0), bs)
        for cid in N.SECONDARY_CANDIDATE_IDS:
            t0 = time.perf_counter()
            logits, _, _, _ = N.evaluate_subject_stream(x, blocks, cid, state, N.SELECTED_LRS[2027], device, collector=None)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            sec_profiles[f"{cid}_block{bs}"] = {"seconds_subject0": dt, "n_blocks_subject0": len(blocks),
                                                "seconds_per_block_approx": dt / max(1, len(blocks))}
            del logits
    total_blocks16, subj_map16 = count_blocks_by_size(cache_root, sids, 16)
    total_blocks4, _ = count_blocks_by_size(cache_root, sids, 4)
    total_blocks64, _ = count_blocks_by_size(cache_root, sids, 64)
    n_sub = len(sids)
    # Estimate full evaluation GPU time including per-call model overhead/streams/seeds.
    est_main = {}
    for cid in N.CANDIDATE_IDS:
        tinfo = timings[cid]
        empty = max(0.0, float(tinfo["empty_call_seconds_approx"]))
        per_block = max(0.0, (float(tinfo["seconds_for_subject0_block16"]) - empty) / max(1, len(blocks16)))
        calls_total = len(N.MAIN_STREAMS) * len(N.SEEDS) * n_sub
        blocks_per_call_avg = total_blocks16 / float(n_sub)
        est_main[cid] = float(calls_total * (empty + per_block * blocks_per_call_avg))
    est_main_total = float(sum(est_main.values()))
    # Secondary: C0/C1/C3 x 2 clean regimes x 3 seeds x 20 subjects; block-size specific per-block time.
    est_sec = {}
    for bs, total_bs in ((4, total_blocks4), (64, total_blocks64)):
        blocks_per_call_avg = total_bs / float(n_sub)
        for cid in N.SECONDARY_CANDIDATE_IDS:
            tinfo = sec_profiles[f"{cid}_block{bs}"]
            empty = max(0.0, float(timings[cid]["empty_call_seconds_approx"]))
            nblocks0 = max(1, int(tinfo["n_blocks_subject0"]))
            per_block = max(0.0, (float(tinfo["seconds_subject0"]) - empty) / nblocks0)
            calls_total = len(N.SECONDARY_STREAMS) * len(N.SEEDS) * n_sub
            est_sec[f"{cid}_block{bs}"] = float(calls_total * (empty + per_block * blocks_per_call_avg))
    est_sec_total = float(sum(est_sec.values()))
    out = {
        "schema": "cmj0c1-validation-profile-v1",
        "device": torch.cuda.get_device_name(0),
        "profiled_subject_index": 0,
        "profiled_subject_epochs": n0,
        "validation_subject_count": n_sub,
        "validation_total_epochs": sum(v["epochs"] for v in subj_map16.values()),
        "validation_total_blocks_block16": int(total_blocks16),
        "validation_total_blocks_block4": int(total_blocks4),
        "validation_total_blocks_block64": int(total_blocks64),
        "main_candidate_seconds_subject0_block16": timings,
        "secondary_block_size_seconds_subject0": sec_profiles,
        "estimated_main_seconds_by_candidate": est_main,
        "estimated_main_seconds_total": est_main_total,
        "estimated_secondary_seconds_by_candidate_blocksize": est_sec,
        "estimated_secondary_seconds_total": est_sec_total,
        "estimated_total_gpu_seconds": est_main_total + est_sec_total,
        "estimated_total_gpu_hours": (est_main_total + est_sec_total) / 3600.0,
        "gpu_max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "resource_cap_gpu_hours": 1.5,
        "within_cap_with_margin": bool((est_main_total + est_sec_total) / 3600.0 <= 1.2),
        "note": "Profile uses one real validation signal without labels/metrics; estimates include per-call model creation and all 20-subject block totals, 4 streams x 3 seeds main + 2 block sizes x 2 clean regimes x 3 seeds secondary.",
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
