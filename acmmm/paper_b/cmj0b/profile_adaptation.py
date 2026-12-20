#!/usr/bin/env python3
"""Profile adaptation block-online workloads on one real validation subject (no labels/metrics)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch

import stream_engine as SE
from cmj0b_access import DEFAULT_CACHE_ROOT, DEFAULT_PRIVATE_ROOT, load_guard, signals_path
from model import CMJ0BModel


def count_blocks(cache_root: Path, split: str):
    guard = load_guard()
    blocks = 0; epochs = 0
    for sid in sorted(guard.partitions[split]["subject_ids"]):
        with h5py.File(signals_path(cache_root, split, sid), "r") as f:
            n = int(f["signals"].shape[0])
        epochs += n; blocks += (n + 15) // 16
    return epochs, blocks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--blocks", type=int, default=20)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("adaptation profile expects GPU")
    ckpt = torch.load(DEFAULT_PRIVATE_ROOT / "checkpoints/source_seed2027.pt", map_location="cpu", weights_only=False)
    source_state = ckpt["state_dict"]
    guard = load_guard()
    sid = sorted(guard.partitions["validation"]["subject_ids"])[0]
    with h5py.File(signals_path(DEFAULT_CACHE_ROOT, "validation", sid), "r") as f:
        x = torch.from_numpy(f["signals"][:].astype(np.float32, copy=False))
    n = int(x.shape[0]); xg = x.to(device)
    chron_blocks = SE.make_blocks(np.arange(n, dtype=np.int64))[:args.blocks]
    nblocks = len(chron_blocks)
    timings = {}
    for name, mode in [("source_only", "source_only"), ("bn_adapt", "bn_adapt")]:
        t0 = time.time()
        for _ in range(2):
            if mode == "source_only":
                SE.predict_static(xg, chron_blocks, "source_only", source_state, device)
            else:
                SE.predict_static(xg, chron_blocks, "bn_adapt", source_state, device)
        torch.cuda.synchronize()
        timings[name] = (time.time() - t0) / (2 * nblocks)
    for K in (1, 3):
        t0 = time.time()
        for _ in range(2):
            SE.predict_tent_pu(xg, chron_blocks, source_state, 1e-4, K, device)
        torch.cuda.synchronize()
        timings[f"tent_pu_K{K}"] = (time.time() - t0) / (2 * nblocks)
    val_epochs, val_blocks = count_blocks(DEFAULT_CACHE_ROOT, "validation")
    dev_epochs, dev_blocks = count_blocks(DEFAULT_CACHE_ROOT, "dev_test")
    val_tuning_s = val_blocks * 3 * 2 * (3 * timings["tent_pu_K1"] + 3 * timings["tent_pu_K3"])
    dev_eval_s = dev_blocks * 3 * 10 * (timings["source_only"] + timings["bn_adapt"] + max(timings["tent_pu_K1"], timings["tent_pu_K3"]))
    out = {
        "schema": "cmj0b-adaptation-profile-v1", "device": torch.cuda.get_device_name(0),
        "profiled_subject": sid, "profiled_blocks": nblocks, "block_size": 16,
        "seconds_per_block": timings,
        "validation_epochs": val_epochs, "validation_blocks": val_blocks,
        "dev_test_epochs": dev_epochs, "dev_test_blocks": dev_blocks,
        "estimated_validation_tuning_gpu_hours": val_tuning_s / 3600.0,
        "estimated_dev_evaluation_gpu_hours_worst_case": dev_eval_s / 3600.0,
        "gpu_max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "note": "Timing excludes HDF5 loading and model-construction overhead; estimates use full-subject block counts and worst-case K=3 for Tent-PU dev streams.",
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
