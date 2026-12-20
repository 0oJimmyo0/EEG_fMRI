#!/usr/bin/env python3
"""CMJ-0B shared source-model training on source_train, validation-only checkpoint selection."""
from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cmj0b_access import DEFAULT_CACHE_ROOT, DEFAULT_PRIVATE_ROOT, load_guard, protocol, protocol_sha256, read_labels, signals_path
from metrics import aggregate_subject_metrics, subject_metrics
from model import CMJ0BModel, count_parameters_independent


def utcnow():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_determinism():
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def load_cache_split(cache_root: Path, split: str, allowed_splits=("source_train", "validation")):
    if split not in allowed_splits:
        raise RuntimeError(f"split {split} not readable by source training")
    guard = load_guard()
    sids = sorted(guard.partitions[split]["subject_ids"])
    xs = []; ys = []; subject_index = []; offsets = [0]
    for si, sid in enumerate(sids):
        sp = signals_path(cache_root, split, sid)
        with h5py.File(sp, "r") as f:
            arr = f["signals"][:].astype(np.float32, copy=False)
            if not bool(f.attrs.get("normalized", False)):
                raise ValueError(f"cache not normalized: {sp}")
        lab = read_labels(cache_root, split, sid, allow_dev_test_labels=False)
        if arr.shape != (lab.shape[0], 8, 3000):
            raise ValueError(f"shape/label mismatch for {sid}: {arr.shape} {lab.shape}")
        xs.append(arr); ys.append(lab)
        subject_index.extend([si] * int(lab.shape[0]))
        offsets.append(offsets[-1] + int(lab.shape[0]))
    x = np.concatenate(xs, axis=0); y = np.concatenate(ys, axis=0).astype(np.int64)
    return x, y, sids, np.asarray(subject_index, dtype=np.int64), np.asarray(offsets, dtype=np.int64)


def validation_metrics(model, x_val, y_val, subject_index, offsets, device, batch_size=512):
    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, x_val.shape[0], batch_size):
            xb = x_val[start:start + batch_size].to(device, non_blocking=True)
            logits, _ = model(*model.split_inputs(xb))
            preds.append(logits.argmax(dim=1).cpu())
    pred = torch.cat(preds).numpy()
    y_np = y_val.detach().cpu().numpy() if torch.is_tensor(y_val) else np.asarray(y_val)
    per = []
    for si in range(len(offsets) - 1):
        a, b = int(offsets[si]), int(offsets[si + 1])
        per.append(subject_metrics(y_np[a:b], pred[a:b]))
    agg = aggregate_subject_metrics(per)
    return agg, per, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True, choices=[2027, 2028, 2029])
    ap.add_argument("--cache-root", default=str(DEFAULT_CACHE_ROOT))
    ap.add_argument("--checkpoint-dir", default=str(DEFAULT_PRIVATE_ROOT / "checkpoints"))
    ap.add_argument("--summary-out", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.seed not in (2027, 2028, 2029):
        raise ValueError("unexpected seed")
    cache_root = Path(args.cache_root)
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    configure_determinism()
    proto = protocol()
    tr = proto["training"]
    set_seed(args.seed)
    t_start = time.time()
    x_src_np, y_src_np, src_sids, _, _ = load_cache_split(cache_root, "source_train")
    x_val_np, y_val_np, val_sids, val_subject_index, val_offsets = load_cache_split(cache_root, "validation")
    x_src = torch.from_numpy(x_src_np).to(device)
    y_src = torch.from_numpy(y_src_np).to(device)
    x_val = torch.from_numpy(x_val_np).to(device)
    y_val = torch.from_numpy(y_val_np).to(device)
    del x_src_np, y_src_np, x_val_np, y_val_np
    # Model initialized after seed reset (deterministic default init); optimizer/scheduler/generator independent.
    set_seed(args.seed)
    model = CMJ0BModel().to(device)
    param_info = count_parameters_independent()
    if sum(p.numel() for p in model.parameters()) != param_info["total"]:
        raise RuntimeError("parameter count mismatch")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30, eta_min=1e-5)
    perm_gen = torch.Generator().manual_seed(args.seed)
    batch_size = int(tr["batch_size"])
    max_epochs = int(tr["max_epochs"])
    patience = int(tr["early_stopping_patience"])
    ckpt_dir = Path(args.checkpoint_dir); ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"source_seed{args.seed}.pt"
    best_metric = -float("inf"); best_epoch = 0; no_improve = 0; history = []; best_state = None; best_val_per_subject = None
    start_train = time.time()
    n_train = int(y_src.shape[0])
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=perm_gen)
        total_loss = 0.0; n_batches = 0; n_seen = 0
        for start in range(0, n_train, batch_size):
            idx = perm[start:start + batch_size]
            xb = x_src[idx.to(device)]
            yb = y_src[idx.to(device)]
            logits, _ = model(*model.split_inputs(xb))
            loss = F.cross_entropy(logits, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0, norm_type=2.0)
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * int(yb.numel())
            n_seen += int(yb.numel()); n_batches += 1
        scheduler.step()
        val_agg, val_per, val_pred = validation_metrics(model, x_val, y_val, val_subject_index, val_offsets, device)
        metric = float(val_agg["primary_subject_macro_f1"])
        improved = metric > best_metric
        if improved:
            best_metric = metric; best_epoch = epoch; no_improve = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_per_subject = val_per
        else:
            no_improve += 1
        history.append({
            "epoch": epoch, "train_loss_mean": total_loss / max(n_seen, 1), "n_train_samples": n_seen,
            "n_batches": n_batches, "lr_after_step": float(optimizer.param_groups[0]["lr"]),
            "val_metrics": val_agg, "improved": bool(improved), "best_epoch": best_epoch,
            "best_primary_macro_f1": float(best_metric), "no_improve_epochs": no_improve,
            "epoch_wall_s": float(time.time() - start_train), "torch_max_mem_bytes": int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0,
        })
        print(f"seed={args.seed} epoch={epoch} loss={history[-1]['train_loss_mean']:.5f} val_primary={metric:.5f} best={best_metric:.5f}@{best_epoch}", flush=True)
        if no_improve >= patience:
            break
    if best_state is None:
        raise RuntimeError("no checkpoint selected")
    proto_sha = protocol_sha256()
    metadata = {
        "schema": "cmj0b-source-checkpoint-v1",
        "seed": args.seed, "epoch": best_epoch, "best_primary_subject_macro_f1": float(best_metric),
        "epochs_completed": len(history), "early_stopped": len(history) < max_epochs,
        "protocol_sha256": proto_sha, "model_parameter_count": param_info["total"],
        "best_val_per_subject": best_val_per_subject,
        "history": history,
        "training_seconds": float(time.time() - start_train),
        "completed_utc": utcnow(),
    }
    tmp = ckpt_path.with_name(ckpt_path.name + ".tmp")
    torch.save({"state_dict": best_state, "metadata": metadata}, tmp)
    os.replace(tmp, ckpt_path)
    summary = {
        "schema": "cmj0b-source-training-summary-v1", "status": "VERIFIED", "seed": args.seed,
        "started_utc": utcnow(), "total_elapsed_s": float(time.time() - t_start),
        "training_seconds": metadata["training_seconds"], "epochs_completed": len(history),
        "early_stopped": metadata["early_stopped"], "best_epoch": best_epoch,
        "best_validation_metrics": history[best_epoch - 1]["val_metrics"],
        "best_val_per_subject": best_val_per_subject,
        "checkpoint_path": str(ckpt_path), "checkpoint_bytes": ckpt_path.stat().st_size,
        "checkpoint_sha256": sha256_file(ckpt_path),
        "protocol_sha256": proto_sha, "model_parameter_count": param_info["total"],
        "n_source_train_epochs": int(n_train), "n_validation_epochs": int(y_val.shape[0]),
        "history": history,
    }
    Path(args.summary_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary_out).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"seed": args.seed, "status": summary["status"], "best_epoch": best_epoch,
                      "best_val_primary_macro_f1": best_metric, "epochs_completed": len(history),
                      "checkpoint_sha256": summary["checkpoint_sha256"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
