#!/usr/bin/env python3
"""Profile CMJ-0B training workload (synthetic data timing; no dataset scoring)."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from model import CMJ0BModel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--train-batches", type=int, default=20)
    ap.add_argument("--val-batches", type=int, default=4)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("training profile expects CUDA")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(2027)
    model = CMJ0BModel().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-4)
    # Synthetic deterministic batch shapes identical to protocol; no real labels/data.
    xb = torch.randn(args.batch_size, 8, 3000, device=device)
    yb = torch.randint(0, 5, (args.batch_size,), device=device)
    model.train()
    for _ in range(2):
        logits, _ = model(*model.split_inputs(xb)); loss = F.cross_entropy(logits, yb)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(args.train_batches):
        logits, _ = model(*model.split_inputs(xb)); loss = F.cross_entropy(logits, yb)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
    torch.cuda.synchronize()
    train_step = (time.time() - t0) / args.train_batches
    # Validation forward-only profile batch 512
    model.eval(); xv = torch.randn(512, 8, 3000, device=device)
    with torch.no_grad():
        for _ in range(1):
            model(*model.split_inputs(xv))
        torch.cuda.synchronize(); tv = time.time()
        for _ in range(args.val_batches):
            model(*model.split_inputs(xv))
        torch.cuda.synchronize()
    val_step = (time.time() - tv) / args.val_batches
    n_train = 80698; n_val = 18242
    batches_per_epoch = math.ceil(n_train / args.batch_size)
    val_batches = math.ceil(n_val / 512)
    est_epoch_s = batches_per_epoch * train_step + val_batches * val_step
    est_max_30_epochs_s = 30 * est_epoch_s
    out = {
        "schema": "cmj0b-training-profile-v1", "device": torch.cuda.get_device_name(0),
        "batch_size": args.batch_size, "train_step_seconds_mean": train_step,
        "validation_forward_batch512_seconds_mean": val_step,
        "source_train_batches_per_epoch": batches_per_epoch, "validation_batches_per_epoch": val_batches,
        "estimated_epoch_seconds": est_epoch_s, "estimated_max_30_epochs_seconds_per_seed": est_max_30_epochs_s,
        "estimated_max_3_seeds_gpu_hours": est_max_30_epochs_s * 3 / 3600.0,
        "gpu_max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "deterministic_algorithms_enabled": True,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
