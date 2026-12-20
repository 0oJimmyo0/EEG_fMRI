#!/usr/bin/env python3
"""CMJ-0B one-shot development-test evaluation using frozen config (inference only, no tuning)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

import stream_engine as SE
from cmj0b_access import DEFAULT_CACHE_ROOT, DEFAULT_PRIVATE_ROOT, load_guard, protocol, protocol_sha256, read_labels, signals_path
from metrics import subject_metrics

SEEDS = [2027, 2028, 2029]
METHODS = ["source_only", "bn_adapt", "tent_pu"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", default=str(DEFAULT_CACHE_ROOT))
    ap.add_argument("--frozen-config", default="/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0b/evaluation/CMJ_0B_EVAL_CONFIG_FROZEN.json")
    ap.add_argument("--checkpoint-dir", default=str(DEFAULT_PRIVATE_ROOT / "checkpoints"))
    ap.add_argument("--out-npz", required=True)
    ap.add_argument("--out-metadata", required=True)
    ap.add_argument("--out-subject-metrics", required=True)
    args = ap.parse_args()
    cfg = json.loads(Path(args.frozen_config).read_text())
    if cfg.get("status") != "FROZEN_BEFORE_DEV_TEST_SCORING":
        raise RuntimeError("evaluation config not frozen")
    if cfg.get("protocol_sha256") != protocol_sha256():
        raise RuntimeError("protocol hash mismatch")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("dev evaluation expects GPU")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    cache_root = Path(args.cache_root)
    ckpt_dir = Path(args.checkpoint_dir)
    state_dicts = {}
    for seed in SEEDS:
        p = ckpt_dir / f"source_seed{seed}.pt"
        if sha256_file(p) != cfg["checkpoint_hashes"][str(seed)]["sha256"]:
            raise RuntimeError(f"checkpoint hash mismatch seed {seed}")
        ck = torch.load(p, map_location="cpu", weights_only=False)
        state_dicts[seed] = ck["state_dict"]
    selected = {int(k): {"lr": float(v["lr"]), "steps": int(v["steps"])} for k, v in cfg["selected_configs"].items()}
    guard = load_guard()
    dev_sids = sorted(guard.partitions["dev_test"]["subject_ids"])
    # read dev labels only here after config freeze; explicit allow flag
    labels_list = [read_labels(cache_root, "dev_test", sid, allow_dev_test_labels=True) for sid in dev_sids]
    dev_labels = np.concatenate(labels_list).astype(np.int8)
    total_epochs = int(dev_labels.shape[0])
    offsets = [0]
    for lab in labels_list:
        offsets.append(offsets[-1] + int(lab.shape[0]))
    offsets = np.asarray(offsets, dtype=np.int64)
    probs_all = np.zeros((len(SE.STREAMS), len(SEEDS), len(METHODS), total_epochs, 5), dtype=np.float32)
    subject_metrics_out = []
    started = time.time()
    for si, sid in enumerate(dev_sids):
        sp = signals_path(cache_root, "dev_test", sid)
        with h5py.File(sp, "r") as f:
            x_cpu = torch.from_numpy(f["signals"][:].astype(np.float32, copy=False))
        n = int(x_cpu.shape[0]); a, b = int(offsets[si]), int(offsets[si + 1])
        y = labels_list[si]
        x_gpu = x_cpu.to(device)
        chron_blocks = SE.make_blocks(SE.chronological_indices(n))
        shuffle_blocks = SE.make_blocks(SE.shuffle_permutation(sid, n))
        for st_idx, stream in enumerate(SE.STREAMS):
            if stream == "clean_shuffled":
                sig = x_gpu; blocks = shuffle_blocks
            elif stream == "clean_chronological":
                sig = x_gpu; blocks = chron_blocks
            else:
                sig = SE.apply_corruption(x_gpu, sid, stream, device); blocks = chron_blocks
            for sd_idx, seed in enumerate(SEEDS):
                st = state_dicts[seed]
                for m_idx, method in enumerate(METHODS):
                    cfg_sel = selected[seed] if method == "tent_pu" else None
                    logits, disp, losses = SE.evaluate_subject_stream(
                        sig, blocks, method, st, device,
                        tent_lr=cfg_sel["lr"] if cfg_sel else None,
                        tent_steps=cfg_sel["steps"] if cfg_sel else None,
                    )
                    probs = torch.softmax(logits.float(), dim=1).detach().cpu().numpy()
                    probs_all[st_idx, sd_idx, m_idx, a:b, :] = probs
                    pred = logits.argmax(dim=1).detach().cpu().numpy()
                    sm = subject_metrics(y, pred)
                    subject_metrics_out.append({
                        "subject_id": sid, "partition": "dev_test", "stream": stream, "seed": seed,
                        "method": method, "metrics": sm, "bn_affine_displacement": float(disp),
                        "mean_update_loss": float(np.mean(losses)) if losses else None,
                    })
            if stream not in ("clean_shuffled", "clean_chronological"):
                del sig
        del x_gpu, x_cpu
        print(f"[{si+1}/{len(dev_sids)}] {sid} n={n} elapsed={time.time()-started:.1f}s", flush=True)
    Path(args.out_npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_npz, probs=probs_all, dev_labels=dev_labels)
    metadata = {
        "schema": "cmj0b-dev-eval-metadata-v1",
        "status": "EVAL_COMPLETE_ANALYSIS_PENDING",
        "frozen_config_sha256": sha256_file(Path(args.frozen_config)),
        "protocol_sha256": protocol_sha256(),
        "streams": SE.STREAMS, "seeds": SEEDS, "methods": METHODS,
        "subject_ids": dev_sids, "offsets": offsets.tolist(), "total_epochs": total_epochs,
        "selected_configs": cfg["selected_configs"],
        "checkpoint_hashes": cfg["checkpoint_hashes"],
        "elapsed_seconds": float(time.time() - started),
        "device": torch.cuda.get_device_name(0),
        "gpu_max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "note": "One-shot frozen entry inference for 20 dev_test subjects; no labels in adaptation; analysis in separate deterministic script.",
    }
    Path(args.out_metadata).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_metadata).write_text(json.dumps(metadata, indent=2) + "\n")
    Path(args.out_subject_metrics).write_text(json.dumps(subject_metrics_out, indent=2) + "\n")
    print(json.dumps({"status": "EVAL_COMPLETE_ANALYSIS_PENDING", "elapsed_seconds": metadata["elapsed_seconds"],
                      "total_epochs": total_epochs, "probs_npz": args.out_npz}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
