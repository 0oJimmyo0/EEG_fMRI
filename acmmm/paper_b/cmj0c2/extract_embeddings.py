#!/usr/bin/env python3
"""CMJ-0C2 Task 1: extract frozen 128-d pre-fusion embeddings for all three checkpoints.

Extracts source-train clean embeddings (all 90 source participants, no labels loaded),
validation clean embeddings (20 participants, no labels loaded), and validation corrupted-target
embeddings for all eight CMJ-0B corruption conditions. Verifies original logits/gates, state
immutability, epoch alignment and split isolation.
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_CMJ0B = _HERE.parent / "cmj0b"
_REPO = _HERE.parents[2]
for _p in (str(_CMJ0B), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cmj0c2_common as C  # noqa: E402
from cmj0b_access import DEFAULT_CACHE_ROOT, DEFAULT_PRIVATE_ROOT, load_guard, signals_path  # noqa: E402
from model import CMJ0BModel  # noqa: E402


def verify_protocol(proto: dict, proto_path: Path):
    if proto.get("status") != "FROZEN_BEFORE_SOURCE_FEATURE_EXTRACTION_AND_PREDICTOR_FITTING":
        raise RuntimeError("protocol not frozen before source feature extraction")
    if proto.get("schema") != "cmj0c2-protocol-frozen-v1":
        raise RuntimeError("unexpected protocol schema")
    bad = []
    for rel, h in proto.get("code_hashes", {}).items():
        p = _REPO / rel
        if not p.is_file() or C.sha256_file(p) != h:
            bad.append(rel)
    if bad:
        raise RuntimeError(f"frozen code hash mismatch: {bad}")
    rm = _HERE / "CMJ_0C2_ROLE_MANIFEST.json"
    expected_role_sha = proto.get("role_manifest", {}).get("sha256", proto.get("role_manifest_sha256"))
    if C.sha256_file(rm) != expected_role_sha:
        raise RuntimeError("role manifest hash mismatch")


def extract_batch_with_parity(model: CMJ0BModel, xb: torch.Tensor):
    captured = {}
    handles = []
    for name in C.MODALITIES:
        mod = model.encoders[name]
        def hook(_module, _inp, out, _name=name):
            captured[_name] = out.detach()
        handles.append(mod.register_forward_hook(hook))
    try:
        with torch.no_grad():
            logits_raw, weights_raw = model(*model.split_inputs(xb))
    finally:
        for h in handles:
            h.remove()
    reps = [captured[m] for m in C.MODALITIES]
    scores = torch.stack([g(r) for g, r in zip(model.fusion.gates, reps)], dim=1)
    weights = torch.softmax(scores, dim=1)
    fused = sum(weights[:, i:i + 1] * reps[i] for i in range(4))
    logits = model.classifier(fused)
    max_logit = float((logits - logits_raw).abs().max().item())
    max_weight = float((weights - weights_raw).abs().max().item())
    argmax_mismatch = int((logits.argmax(1) != logits_raw.argmax(1)).sum().item())
    emb = torch.stack(reps, dim=1)  # (B,4,128)
    return emb, max_logit, max_weight, argmax_mismatch


def extract_branch_batch(model: CMJ0BModel, modality_idx: int, xb_mod: torch.Tensor):
    m = C.MODALITIES[modality_idx]
    with torch.no_grad():
        return model.encoders[m](xb_mod).detach()


def state_equal(state_a: dict, state_b: dict) -> bool:
    if set(state_a.keys()) != set(state_b.keys()):
        return False
    return all(torch.equal(state_a[k].cpu(), state_b[k].cpu()) for k in state_a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(_HERE / "CMJ_0C2_PROTOCOL_FROZEN.json"))
    ap.add_argument("--cache-root", default=str(DEFAULT_CACHE_ROOT))
    ap.add_argument("--checkpoint-dir", default=str(DEFAULT_PRIVATE_ROOT / "checkpoints"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--private-receipt", default=None)
    ap.add_argument("--public-receipt", default=None)
    args = ap.parse_args()
    t_start = time.time()
    proto_path = Path(args.protocol)
    proto = json.loads(proto_path.read_text())
    verify_protocol(proto, proto_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CMJ-0C2 extraction expects GPU")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cache_root = Path(args.cache_root)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    guard = load_guard()
    roles_manifest = json.loads((_HERE / "CMJ_0C2_ROLE_MANIFEST.json").read_text())
    source_ids = sorted(roles_manifest["fit"] + roles_manifest["select"] + roles_manifest["calibrate"])
    val_ids = sorted(roles_manifest["validation"])
    if sorted(guard.partitions["source_train"]["subject_ids"]) != source_ids or sorted(guard.partitions["validation"]["subject_ids"]) != val_ids:
        raise RuntimeError("role manifest differs from frozen partition guard")
    # Epoch alignment/lengths from signal HDF5 metadata only; labels are not loaded.
    src_lengths = []
    for sid in source_ids:
        with h5py.File(signals_path(cache_root, "source_train", sid), "r") as f:
            arr = f["signals"]
            if tuple(arr.shape[1:]) != (8, 3000) or arr.dtype != np.float32:
                raise RuntimeError(f"unexpected source signal shape/dtype {sid} {arr.shape} {arr.dtype}")
            src_lengths.append(int(arr.shape[0]))
    val_lengths = []
    for sid in val_ids:
        with h5py.File(signals_path(cache_root, "validation", sid), "r") as f:
            arr = f["signals"]
            if tuple(arr.shape[1:]) != (8, 3000) or arr.dtype != np.float32:
                raise RuntimeError(f"unexpected validation signal shape/dtype {sid} {arr.shape} {arr.dtype}")
            val_lengths.append(int(arr.shape[0]))
    n_src = sum(src_lengths); n_val = sum(val_lengths)
    if n_src != int(proto["data"]["source_train_total_epochs"]) or n_val != int(proto["data"]["validation_total_epochs"]):
        raise RuntimeError(f"epoch count mismatch n_src={n_src} n_val={n_val}")
    src_offsets = np.concatenate([[0], np.cumsum(src_lengths)]).astype(np.int64)
    val_offsets = np.concatenate([[0], np.cumsum(val_lengths)]).astype(np.int64)
    parity = {"source_clean": {}, "validation_clean": {}, "validation_corrupt_target": {}}
    overall_max_logit = 0.0
    overall_max_weight = 0.0
    overall_argmax_mismatch = 0
    state_ok_all = True
    batch_size = int(proto.get("extraction_batch_size", 256))
    seed_summaries = {}
    for seed in C.SEEDS:
        t_seed = time.time()
        expected_sha = proto["checkpoint_hashes"][str(seed)]["sha256"]
        ckpt_path = Path(args.checkpoint_dir) / f"source_seed{seed}.pt"
        if C.sha256_file(ckpt_path) != expected_sha:
            raise RuntimeError(f"checkpoint hash mismatch seed {seed}")
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = CMJ0BModel()
        model.load_state_dict(ck["state_dict"], strict=True)
        model = model.to(device)
        model.eval(); model.requires_grad_(False)
        snapshot = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
        src_clean = np.zeros((n_src, 4, 128), dtype=np.float32)
        val_clean = np.zeros((n_val, 4, 128), dtype=np.float32)
        val_corr = np.zeros((len(C.CONDITIONS), n_val, 128), dtype=np.float32)
        seed_max_logit = 0.0; seed_max_weight = 0.0; seed_argmax = 0
        # Source-train clean embeddings (no labels loaded).
        for si, sid in enumerate(source_ids):
            with h5py.File(signals_path(cache_root, "source_train", sid), "r") as f:
                x_cpu = torch.from_numpy(f["signals"][:].astype(np.float32, copy=False))
            n = int(x_cpu.shape[0]); a, b = int(src_offsets[si]), int(src_offsets[si + 1])
            if n != b - a:
                raise RuntimeError("source epoch alignment mismatch")
            x_gpu = x_cpu.to(device)
            for i in range(0, n, batch_size):
                xb = x_gpu[i:i + batch_size]
                emb, ml, mw, am = extract_batch_with_parity(model, xb)
                src_clean[a + i:a + i + xb.shape[0]] = emb.cpu().numpy().astype(np.float32)
                seed_max_logit = max(seed_max_logit, ml); seed_max_weight = max(seed_max_weight, mw); seed_argmax += am
            del x_gpu, x_cpu
            if (si + 1) % 15 == 0 or (si + 1) == len(source_ids):
                print(f"[seed {seed} source {si+1}/{len(source_ids)}] elapsed={time.time()-t_seed:.1f}s", flush=True)
        # Validation clean and corrupted-target embeddings; first validation subject/batch verifies branch-only parity.
        for si, sid in enumerate(val_ids):
            with h5py.File(signals_path(cache_root, "validation", sid), "r") as f:
                x_cpu = torch.from_numpy(f["signals"][:].astype(np.float32, copy=False))
            n = int(x_cpu.shape[0]); a, b = int(val_offsets[si]), int(val_offsets[si + 1])
            if n != b - a:
                raise RuntimeError("validation epoch alignment mismatch")
            x_gpu = x_cpu.to(device)
            for i in range(0, n, batch_size):
                xb = x_gpu[i:i + batch_size]
                emb, ml, mw, am = extract_batch_with_parity(model, xb)
                val_clean[a + i:a + i + xb.shape[0]] = emb.cpu().numpy().astype(np.float32)
                seed_max_logit = max(seed_max_logit, ml); seed_max_weight = max(seed_max_weight, mw); seed_argmax += am
            # Corrupted target modality only; noise/dropout generated over whole subject recording.
            for ci, cond in enumerate(C.CONDITIONS):
                target = C.CONDITION_TARGET[cond]; mi = C.MODALITIES.index(target)
                s, e = C.MODALITY_SLICES[target]
                clean_mod_full = x_gpu[:, s:e, :].clone()
                corr_mod_full = C.corrupt_modality(clean_mod_full, sid, cond)
                # Verify branch-only embedding equals full-model target embedding on first validation subject first batch.
                if si == 0:
                    xb_full = x_gpu[:min(batch_size, n)].clone()
                    xb_corr_mod = corr_mod_full[:min(batch_size, n)]
                    xb_full[:, s:e, :] = xb_corr_mod
                    captured = {}
                    def hook(_module, _inp, out):
                        captured["target"] = out.detach()
                    hnd = model.encoders[target].register_forward_hook(hook)
                    try:
                        with torch.no_grad():
                            _ = model(*model.split_inputs(xb_full))
                    finally:
                        hnd.remove()
                    branch_emb = extract_branch_batch(model, mi, xb_corr_mod)
                    diff = float((captured["target"] - branch_emb).abs().max().item())
                    parity["validation_corrupt_target"].setdefault(str(seed), {})[cond] = diff
                    if diff > 1e-6:
                        raise RuntimeError(f"corrupted-target branch parity failed seed={seed} cond={cond} diff={diff}")
                for i in range(0, n, batch_size):
                    xb_mod = corr_mod_full[i:i + batch_size]
                    emb_mod = extract_branch_batch(model, mi, xb_mod)
                    val_corr[ci, a + i:a + i + xb_mod.shape[0], :] = emb_mod.cpu().numpy().astype(np.float32)
                del clean_mod_full, corr_mod_full
            del x_gpu, x_cpu
            if (si + 1) % 5 == 0 or (si + 1) == len(val_ids):
                print(f"[seed {seed} validation {si+1}/{len(val_ids)}] elapsed={time.time()-t_seed:.1f}s", flush=True)
        state_immutable = state_equal({k: v.detach().cpu() for k, v in model.state_dict().items()}, snapshot)
        state_ok_all = state_ok_all and state_immutable
        if not state_immutable:
            raise RuntimeError(f"source model state/buffers mutated during extraction seed {seed}")
        if seed_argmax != 0 or seed_max_logit > 1e-6 or seed_max_weight > 1e-6:
            raise RuntimeError(f"extraction parity failed seed={seed} logit={seed_max_logit} weight={seed_max_weight} argmax={seed_argmax}")
        np.savez(out_dir / f"source_train_embeddings_s{seed}.npz", clean=src_clean)
        np.savez(out_dir / f"validation_embeddings_s{seed}.npz", clean=val_clean, corrupted_target=val_corr)
        parity["source_clean"][str(seed)] = {"max_abs_logit": seed_max_logit, "max_abs_gate_weight": seed_max_weight, "argmax_mismatch": seed_argmax}
        parity["validation_clean"][str(seed)] = {"max_abs_logit": seed_max_logit, "max_abs_gate_weight": seed_max_weight, "argmax_mismatch": seed_argmax}
        overall_max_logit = max(overall_max_logit, seed_max_logit)
        overall_max_weight = max(overall_max_weight, seed_max_weight)
        overall_argmax_mismatch += seed_argmax
        seed_summaries[str(seed)] = {"elapsed_seconds": float(time.time() - t_seed),
                                     "checkpoint_sha256": expected_sha,
                                     "source_sha256": C.sha256_file(out_dir / f"source_train_embeddings_s{seed}.npz"),
                                     "validation_sha256": C.sha256_file(out_dir / f"validation_embeddings_s{seed}.npz"),
                                     "state_immutable": bool(state_immutable)}
        del src_clean, val_clean, val_corr, model, snapshot
        torch.cuda.empty_cache()
    metadata = {
        "schema": "cmj0c2-extraction-metadata-v1",
        "status": "EXTRACTION_COMPLETE",
        "protocol_sha256": C.sha256_file(proto_path),
        "protocol_path": "acmmm/paper_b/cmj0c2/CMJ_0C2_PROTOCOL_FROZEN.json",
        "seeds": C.SEEDS,
        "modalities": C.MODALITIES,
        "conditions": C.CONDITIONS,
        "source_train_subject_ids": source_ids,
        "validation_subject_ids": val_ids,
        "source_train_lengths": src_lengths,
        "validation_lengths": val_lengths,
        "source_train_offsets": src_offsets.tolist(),
        "validation_offsets": val_offsets.tolist(),
        "source_train_total_epochs": int(n_src),
        "validation_total_epochs": int(n_val),
        "labels_loaded_during_extraction": False,
        "dev_test_or_sealed_accessed": False,
        "device": torch.cuda.get_device_name(0),
        "elapsed_seconds": float(time.time() - t_start),
        "gpu_max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "seed_summaries": seed_summaries,
        "parity": parity,
    }
    (out_dir / "extraction_metadata_v1.json").write_text(json.dumps(metadata, indent=2) + "\n")
    receipt = {
        "schema": "cmj0c2-extraction-verification-v1",
        "status": "VERIFIED",
        "protocol_sha256": C.sha256_file(proto_path),
        "role_manifest_sha256": C.sha256_file(_HERE / "CMJ_0C2_ROLE_MANIFEST.json"),
        "source_train_participants": len(source_ids), "validation_participants": len(val_ids),
        "source_train_epochs": int(n_src), "validation_epochs": int(n_val),
        "max_abs_logit_parity": float(overall_max_logit),
        "max_abs_gate_weight_parity": float(overall_max_weight),
        "argmax_mismatch_total": int(overall_argmax_mismatch),
        "tolerance": 1e-6,
        "state_immutable_all_seeds": bool(state_ok_all),
        "corrupted_target_branch_parity_max_abs": max(max(d.values()) for d in parity["validation_corrupt_target"].values()),
        "labels_loaded_during_extraction": False,
        "dev_test_or_sealed_accessed": False,
        "seed_hashes": {str(s): {k: seed_summaries[str(s)][k] for k in ("checkpoint_sha256", "source_sha256", "validation_sha256")} for s in C.SEEDS},
        "metadata_sha256": C.sha256_file(out_dir / "extraction_metadata_v1.json"),
        "elapsed_seconds": metadata["elapsed_seconds"],
        "device": metadata["device"],
        "gpu_max_memory_allocated_bytes": metadata["gpu_max_memory_allocated_bytes"],
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if args.private_receipt:
        p = Path(args.private_receipt); p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(receipt, indent=2) + "\n")
    if args.public_receipt:
        p = Path(args.public_receipt); p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
