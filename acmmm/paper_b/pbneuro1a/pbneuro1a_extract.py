#!/usr/bin/env python3
"""PB-NEURO-1A frozen eval-mode extraction of 4x128 branch embeddings and fused logits."""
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
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
if str(_CMJ0B) not in sys.path:
    sys.path.insert(0, str(_CMJ0B))

import pbneuro1a_common as C  # noqa: E402
from model import CMJ0BModel  # noqa: E402


def extract_batch(model: CMJ0BModel, xb: torch.Tensor):
    reps = {}
    handles = []
    for m in C.MODALITIES:
        def hook(_mod, _inp, out, _m=m):
            reps[_m] = out.detach()
        handles.append(model.encoders[m].register_forward_hook(hook))
    try:
        with torch.no_grad():
            logits_raw, weights_raw = model(*model.split_inputs(xb))
    finally:
        for h in handles:
            h.remove()
    rep_list = [reps[m] for m in C.MODALITIES]
    emb = torch.stack(rep_list, dim=1)
    scores = torch.stack([g(r) for g, r in zip(model.fusion.gates, rep_list)], dim=1)
    weights = torch.softmax(scores, dim=1)
    fused = sum(weights[:, i:i + 1] * rep_list[i] for i in range(4))
    logits = model.classifier(fused)
    max_logit = float((logits - logits_raw).abs().max().item())
    max_weight = float((weights - weights_raw).abs().max().item())
    argmax_mismatch = int((logits.argmax(1) != logits_raw.argmax(1)).sum().item())
    return emb.cpu().numpy().astype(np.float32), logits_raw.cpu().numpy().astype(np.float32), max_logit, max_weight, argmax_mismatch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(_HERE / "PB_NEURO1A_PROTOCOL_FROZEN.json"))
    ap.add_argument("--out-dir", default=str(C.PRIVATE_OUT / "embeddings"))
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()
    t0 = time.time()
    proto = C.verify_protocol(Path(args.protocol))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("PB-NEURO-1A extraction requires CUDA GPU job")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()

    ids_by_split = C.split_subject_ids()
    splits = ("source_train", "validation", "dev_test")
    offsets = {}
    counts = {}
    for split in splits:
        _, cnt, off = C.load_offsets_and_counts(split, ids_by_split[split])
        counts[split] = cnt
        offsets[split] = off
    expected_totals = {"source_train": 80698, "validation": 18242, "dev_test": 18287}
    for split in splits:
        if int(offsets[split][-1]) != expected_totals[split] or len(ids_by_split[split]) != {"source_train": 90, "validation": 20, "dev_test": 20}[split]:
            raise RuntimeError(f"unexpected split count {split}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # CMJ-0C2 archived clean embedding/metadata checks for source parity
    c2_meta = json.loads((C.CMJ0C2_FEATURES / "extraction_metadata_v1.json").read_text())
    if c2_meta["source_train_subject_ids"] != ids_by_split["source_train"] or c2_meta["validation_subject_ids"] != ids_by_split["validation"]:
        raise RuntimeError("CMJ-0C2 subject ordering differs from frozen partition")
    # CMJ-0B archived dev source_only prediction artifact shape/order
    c0b_npz = np.load(C.CMJ0B_DEV_PREDS, allow_pickle=False)
    c0b_probs = c0b_npz["probs"]
    if c0b_probs.shape != (10, 3, 3, 18287, 5):
        raise RuntimeError(f"unexpected CMJ0B dev probs shape {c0b_probs.shape}")

    seed_summaries = {}
    parity_summary = {"extraction_internal_max_logit": 0.0, "extraction_internal_max_weight": 0.0,
                      "extraction_internal_argmax_mismatch": 0}
    for seed in C.CHECKPOINT_SEEDS:
        ts = time.time()
        ckpt_path = C.CHECKPOINT_DIR / f"source_seed{seed}.pt"
        exp = C.CHECKPOINT_HASHES[seed]
        if C.sha256_file(ckpt_path) != exp["sha256"] or ckpt_path.stat().st_size != exp["bytes"]:
            raise RuntimeError(f"checkpoint hash/size mismatch {seed}")
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = CMJ0BModel()
        model.load_state_dict(ck["state_dict"], strict=True)
        model = model.to(device)
        model.eval()
        model.requires_grad_(False)
        snap = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
        arrays = {}
        for split in splits:
            N = int(offsets[split][-1])
            arrays[f"emb_{split}"] = np.zeros((N, 4, 128), dtype=np.float32)
            arrays[f"logits_{split}"] = np.zeros((N, 5), dtype=np.float32)
        seed_max_logit = 0.0
        seed_max_weight = 0.0
        seed_argmax = 0
        for split in splits:
            off = offsets[split]
            for si, sid in enumerate(ids_by_split[split]):
                a, b = int(off[si]), int(off[si + 1])
                with h5py.File(C.CACHE_ROOT / split / "signals" / f"{sid}.h5", "r") as f:
                    sig = f["signals"]
                    if tuple(sig.shape[1:]) != (8, 3000) or str(sig.dtype) != "float32":
                        raise RuntimeError(f"bad signal shape/dtype {sid}")
                    x_cpu = torch.from_numpy(sig[:].astype(np.float32, copy=False))
                n = int(x_cpu.shape[0])
                if n != b - a:
                    raise RuntimeError(f"epoch alignment mismatch {sid}")
                x_gpu = x_cpu.to(device)
                for i in range(0, n, args.batch_size):
                    xb = x_gpu[i:i + args.batch_size]
                    emb, logits, ml, mw, am = extract_batch(model, xb)
                    arrays[f"emb_{split}"][a + i:a + i + xb.shape[0]] = emb
                    arrays[f"logits_{split}"][a + i:a + i + xb.shape[0]] = logits
                    seed_max_logit = max(seed_max_logit, ml)
                    seed_max_weight = max(seed_max_weight, mw)
                    seed_argmax += am
                del x_gpu, x_cpu
        state_immutable = all(torch.equal(snap[k], v.detach().cpu()) for k, v in model.state_dict().items())
        if not state_immutable:
            raise RuntimeError(f"model state mutated during extraction seed {seed}")
        if seed_argmax != 0 or seed_max_logit > 1e-6 or seed_max_weight > 1e-6:
            raise RuntimeError(f"internal extraction parity failed seed={seed}")
        # source-only statistics from source_train embeddings only
        mean, std = C.compute_source_stats(arrays["emb_source_train"])
        if not (np.isfinite(mean).all() and np.isfinite(std).all()):
            raise RuntimeError("nonfinite source stats")
        stats_path = out_dir / f"standardization_{seed}.npz"
        np.savez(stats_path, mean=mean, std=std)
        # save arrays with metadata
        out_npz = out_dir / f"checkpoint_{seed}.npz"
        for split in splits:
            arrays[f"offsets_{split}"] = offsets[split]
            arrays[f"subject_ids_{split}"] = np.asarray(ids_by_split[split], dtype="U8")
        np.savez(out_npz, **arrays)
        # CMJ-0C2 clean embedding parity (existing source+validation extraction)
        c2_src = np.load(C.CMJ0C2_FEATURES / f"source_train_embeddings_s{seed}.npz")["clean"]
        c2_val = np.load(C.CMJ0C2_FEATURES / f"validation_embeddings_s{seed}.npz")["clean"]
        c2_src_diff = float(np.max(np.abs(c2_src - arrays["emb_source_train"])))
        c2_val_diff = float(np.max(np.abs(c2_val - arrays["emb_validation"])))
        # CMJ-0B archived legacy source-only clean chronological dev probs parity
        seed_idx = C.CHECKPOINT_SEEDS.index(seed)
        legacy_dev = C.softmax_np(arrays["logits_dev_test"])
        archived = c0b_probs[1, seed_idx, 0, :, :]  # clean_chronological, seed, source_only
        legacy_diff = float(np.max(np.abs(legacy_dev - archived)))
        legacy_argmax = int(np.sum(legacy_dev.argmax(1) != archived.argmax(1)))
        if c2_src_diff > 1e-5 or c2_val_diff > 1e-5:
            raise RuntimeError(f"CMJ-0C2 embedding parity mismatch seed={seed} src={c2_src_diff} val={c2_val_diff}")
        if legacy_diff > 2e-5 or legacy_argmax != 0:
            raise RuntimeError(f"CMJ-0B legacy dev parity mismatch seed={seed} diff={legacy_diff} argmax={legacy_argmax}")
        parity_summary["extraction_internal_max_logit"] = max(parity_summary["extraction_internal_max_logit"], seed_max_logit)
        parity_summary["extraction_internal_max_weight"] = max(parity_summary["extraction_internal_max_weight"], seed_max_weight)
        parity_summary["extraction_internal_argmax_mismatch"] += seed_argmax
        seed_summaries[str(seed)] = {
            "elapsed_s": float(time.time() - ts),
            "checkpoint_sha256": exp["sha256"],
            "embedding_file": str(out_npz),
            "embedding_file_sha256": C.sha256_file(out_npz),
            "standardization_file": str(stats_path),
            "standardization_file_sha256": C.sha256_file(stats_path),
            "source_train_emb_shape": list(arrays["emb_source_train"].shape),
            "validation_emb_shape": list(arrays["emb_validation"].shape),
            "dev_test_emb_shape": list(arrays["emb_dev_test"].shape),
            "source_stats_mean_abs_max": float(np.abs(mean).max()),
            "source_stats_std_min": float(std.min()),
            "cmj0c2_source_max_abs_diff": c2_src_diff,
            "cmj0c2_validation_max_abs_diff": c2_val_diff,
            "cmj0b_dev_source_only_max_abs_diff": legacy_diff,
            "cmj0b_dev_source_only_argmax_mismatch": legacy_argmax,
            "extraction_internal_max_logit": seed_max_logit,
            "extraction_internal_max_weight": seed_max_weight,
            "extraction_internal_argmax_mismatch": seed_argmax,
            "state_immutable": bool(state_immutable),
        }
        print(f"[extract seed {seed}] elapsed={time.time()-ts:.1f}s c2_src={c2_src_diff:.3g} c2_val={c2_val_diff:.3g} legacy={legacy_diff:.3g}", flush=True)

    public_receipt = {
        "schema": "pbneuro1a-extraction-public-receipt-v1",
        "generated_utc": C.utcnow(),
        "elapsed_s": float(time.time() - t0),
        "device": torch.cuda.get_device_name(0),
        "gpu_max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "split_counts": {"source_train": {"subjects": 90, "epochs": 80698},
                         "validation": {"subjects": 20, "epochs": 18242},
                         "dev_test": {"subjects": 20, "epochs": 18287}},
        "embedding_shape_per_split": "[N,4,128] float32",
        "fused_logits_shape_per_split": "[N,5] float32",
        "extraction_mode": "frozen checkpoints, model.eval(), epoch-local independent forward, no adaptation/TTA/retraining",
        "source_only_normalization_stats_fit": "source_train embeddings only (90 subjects)",
        "source_parity": {
            **parity_summary,
            "cmj0c2_source_train_max_abs_diff_max": max(v["cmj0c2_source_max_abs_diff"] for v in seed_summaries.values()),
            "cmj0c2_validation_max_abs_diff_max": max(v["cmj0c2_validation_max_abs_diff"] for v in seed_summaries.values()),
            "cmj0b_dev_source_only_max_abs_diff_max": max(v["cmj0b_dev_source_only_max_abs_diff"] for v in seed_summaries.values()),
            "cmj0b_dev_source_only_argmax_mismatch_total": sum(v["cmj0b_dev_source_only_argmax_mismatch"] for v in seed_summaries.values()),
        },
        "checkpoint_seeds": list(C.CHECKPOINT_SEEDS),
        "sealed_subjects_accessed": 0,
        "new_encoder_training": False,
        "seed_summaries": seed_summaries,
    }
    (C.PRIVATE_OUT / "receipts").mkdir(parents=True, exist_ok=True)
    (C.PRIVATE_OUT / "receipts" / "extraction_private_receipt.json").write_text(json.dumps(public_receipt, indent=2))
    (C.PUBLIC_OUT / "PB_NEURO1A_EXTRACTION_RECEIPT.json").write_text(json.dumps(public_receipt, indent=2))
    print(json.dumps({"status": "EXTRACTION_COMPLETE", "elapsed_s": public_receipt["elapsed_s"]}, indent=2))


if __name__ == "__main__":
    main()
