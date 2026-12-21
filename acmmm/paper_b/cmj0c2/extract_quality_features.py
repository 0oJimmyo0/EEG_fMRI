#!/usr/bin/env python3
"""CMJ-0C2 Task 1b: extract compact simple signal-quality indicators (no labels, no embeddings).

Saves per-epoch modality indicators for clean source-train/validation and corrupted target-modality
indicators for all eight corruption conditions; unaffected modalities reuse clean indicators exactly.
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
for _p in (str(_CMJ0B), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cmj0c2_common as C  # noqa: E402
from extract_embeddings import verify_protocol  # noqa: E402
from cmj0b_access import DEFAULT_CACHE_ROOT, load_guard, signals_path  # noqa: E402


def compute_modality_indicators(mod_tensor_gpu: torch.Tensor, batch_size: int) -> np.ndarray:
    n = int(mod_tensor_gpu.shape[0])
    out = np.zeros((n, len(C.QUALITY_INDICATORS)), dtype=np.float32)
    for i in range(0, n, batch_size):
        xb = mod_tensor_gpu[i:i + batch_size]
        ind = C.quality_indicators_torch(xb).detach().cpu().numpy().astype(np.float32)
        if not np.isfinite(ind).all():
            raise RuntimeError("non-finite quality indicator")
        out[i:i + xb.shape[0]] = ind
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(_HERE / "CMJ_0C2_PROTOCOL_FROZEN.json"))
    ap.add_argument("--cache-root", default=str(DEFAULT_CACHE_ROOT))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--public-receipt", default=None)
    ap.add_argument("--private-receipt", default=None)
    args = ap.parse_args()
    t_start = time.time()
    proto = json.loads(Path(args.protocol).read_text())
    verify_protocol(proto, Path(args.protocol))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("quality extraction expects GPU")
    cache_root = Path(args.cache_root); out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    guard = load_guard(); roles = json.loads((_HERE / "CMJ_0C2_ROLE_MANIFEST.json").read_text())
    source_ids = sorted(roles["fit"] + roles["select"] + roles["calibrate"])
    val_ids = sorted(roles["validation"])
    if sorted(guard.partitions["source_train"]["subject_ids"]) != source_ids or sorted(guard.partitions["validation"]["subject_ids"]) != val_ids:
        raise RuntimeError("role manifest differs from frozen partition guard")
    batch_size = int(proto.get("extraction_batch_size", 256))

    def extract_split(split: str, ids):
        lengths = []
        for sid in ids:
            with h5py.File(signals_path(cache_root, split, sid), "r") as f:
                lengths.append(int(f["signals"].shape[0]))
        n_total = sum(lengths)
        offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
        clean = np.zeros((n_total, 4, len(C.QUALITY_INDICATORS)), dtype=np.float32)
        corr_t = np.zeros((n_total, len(C.CONDITIONS), len(C.QUALITY_INDICATORS)), dtype=np.float32)
        for si, sid in enumerate(ids):
            with h5py.File(signals_path(cache_root, split, sid), "r") as f:
                x_cpu = torch.from_numpy(f["signals"][:].astype(np.float32, copy=False))
            n = int(x_cpu.shape[0]); a, b = int(offsets[si]), int(offsets[si + 1])
            if n != b - a:
                raise RuntimeError("quality epoch alignment mismatch")
            x_gpu = x_cpu.to(device)
            for mi, mod in enumerate(C.MODALITIES):
                s, e = C.MODALITY_SLICES[mod]
                clean[a:b, mi, :] = compute_modality_indicators(x_gpu[:, s:e, :], batch_size)
            for ci, cond in enumerate(C.CONDITIONS):
                target = C.CONDITION_TARGET[cond]; mi = C.MODALITIES.index(target)
                s, e = C.MODALITY_SLICES[target]
                corr_mod = C.corrupt_modality(x_gpu[:, s:e, :], sid, cond)
                corr_t[a:b, ci, :] = compute_modality_indicators(corr_mod, batch_size)
                del corr_mod
            del x_gpu, x_cpu
            if (si + 1) % 10 == 0 or (si + 1) == len(ids):
                print(f"[quality {split} {si+1}/{len(ids)}] elapsed={time.time()-t_start:.1f}s", flush=True)
        return clean, corr_t, lengths, offsets, n_total

    src_clean, src_corr, src_lengths, src_offsets, n_src = extract_split("source_train", source_ids)
    val_clean, val_corr, val_lengths, val_offsets, n_val = extract_split("validation", val_ids)
    if not (np.isfinite(src_clean).all() and np.isfinite(src_corr).all() and np.isfinite(val_clean).all() and np.isfinite(val_corr).all()):
        raise RuntimeError("non-finite quality arrays")
    if n_src != int(proto["data"]["source_train_total_epochs"]) or n_val != int(proto["data"]["validation_total_epochs"]):
        raise RuntimeError("quality epoch totals mismatch protocol")
    # Constant-signal kurtosis=0 and finite quality fixture check.
    const = torch.full((1, 3, 64), 7.5)
    qc = C.quality_indicators_torch(const)[0].detach().cpu().numpy()
    kurt_idx = C.QUALITY_INDICATORS.index("excess_kurtosis")
    const_ok = bool(np.isfinite(qc).all() and abs(float(qc[kurt_idx])) <= 1e-12 and float(qc[C.QUALITY_INDICATORS.index("zero_fraction")]) == 0.0)
    zero = torch.zeros((1, 3, 64))
    qz = C.quality_indicators_torch(zero)[0].detach().cpu().numpy()
    zero_ok = bool(np.isfinite(qz).all() and abs(float(qz[kurt_idx])) <= 1e-12 and float(qz[C.QUALITY_INDICATORS.index("zero_fraction")]) == 1.0)
    if not (const_ok and zero_ok):
        raise RuntimeError("quality constant/zero fixture failed")
    np.savez(out_dir / "source_quality_features_v1.npz", clean=src_clean, corrupted_target=src_corr)
    np.savez(out_dir / "validation_quality_features_v1.npz", clean=val_clean, corrupted_target=val_corr)
    metadata = {
        "schema": "cmj0c2-quality-metadata-v1", "status": "QUALITY_EXTRACTION_COMPLETE",
        "protocol_sha256": C.sha256_file(Path(args.protocol)),
        "indicators": C.QUALITY_INDICATORS, "conditions": C.CONDITIONS, "modalities": C.MODALITIES,
        "source_train_subject_ids": source_ids, "validation_subject_ids": val_ids,
        "source_train_offsets": src_offsets.tolist(), "validation_offsets": val_offsets.tolist(),
        "source_train_lengths": src_lengths, "validation_lengths": val_lengths,
        "source_train_total_epochs": int(n_src), "validation_total_epochs": int(n_val),
        "seeds_independent": True,
        "labels_loaded_during_extraction": False, "dev_test_or_sealed_accessed": False,
        "elapsed_seconds": float(time.time() - t_start), "device": torch.cuda.get_device_name(0),
        "constant_signal_kurtosis_zero_fixture": const_ok, "zero_signal_fixture": zero_ok,
    }
    (out_dir / "quality_metadata_v1.json").write_text(json.dumps(metadata, indent=2) + "\n")
    receipt = {
        "schema": "cmj0c2-quality-verification-v1", "status": "VERIFIED",
        "protocol_sha256": metadata["protocol_sha256"],
        "source_train_epochs": int(n_src), "validation_epochs": int(n_val),
        "indicators": C.QUALITY_INDICATORS,
        "source_shape": list(src_clean.shape), "source_corrupt_shape": list(src_corr.shape),
        "validation_shape": list(val_clean.shape), "validation_corrupt_shape": list(val_corr.shape),
        "constant_signal_kurtosis_zero": const_ok, "zero_signal_fixture": zero_ok,
        "all_finite": True, "labels_loaded": False,
        "source_quality_sha256": C.sha256_file(out_dir / "source_quality_features_v1.npz"),
        "validation_quality_sha256": C.sha256_file(out_dir / "validation_quality_features_v1.npz"),
        "elapsed_seconds": metadata["elapsed_seconds"], "device": metadata["device"],
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if args.private_receipt:
        p = Path(args.private_receipt); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(receipt, indent=2) + "\n")
    if args.public_receipt:
        p = Path(args.public_receipt); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
