#!/usr/bin/env python3
"""CMJ-0C2 Task 2b: extract compact source synthetic-corruption residual features for secondary supervised detector.

Streams source participants' corrupted target-modality embeddings for all eight conditions (using frozen source
encoders and frozen primary ridge predictors/calibration) and saves compact 4-d per-target calibrated residual
scores per stream; does not persist dense corrupted embeddings; no labels loaded.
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
from cmj0b_access import DEFAULT_CACHE_ROOT, DEFAULT_PRIVATE_ROOT, signals_path  # noqa: E402
from model import CMJ0BModel  # noqa: E402


def load_ridge_torch(npz, prefix, device):
    out = {}
    for k in ("xmean", "xstd", "ymean", "ystd", "W", "b"):
        out[k] = torch.from_numpy(np.asarray(npz[f"{prefix}_{k}"], dtype=np.float32)).to(device)
    return out


def ridge_predict_torch(obs_batch, ridge_t, seed, device):
    """obs_batch (B,4,128) GPU -> (B,4,128) predicted clean targets for each target from other three."""
    preds = []
    for mi, mod in enumerate(C.MODALITIES):
        other = [j for j in range(4) if j != mi]
        ctx = obs_batch[:, other, :].reshape(obs_batch.shape[0], 384)
        p = f"s{seed}_{mod}"
        xs = (ctx - ridge_t[f"{p}_xmean"][None, :]) / (ridge_t[f"{p}_xstd"][None, :] + 1e-8)
        ps = xs @ ridge_t[f"{p}_W"] + ridge_t[f"{p}_b"]
        preds.append(ps * ridge_t[f"{p}_ystd"][None, :] + ridge_t[f"{p}_ymean"][None, :])
    return torch.stack(preds, dim=1)


def residual_scores_torch(obs_batch, pred_batch, cal_cpu, seed, device):
    scores = []
    for mi, mod in enumerate(C.MODALITIES):
        r = obs_batch[:, mi, :] - pred_batch[:, mi, :]
        mu = cal_cpu[f"ridge_s{seed}_{mod}_mean"]
        sd = cal_cpu[f"ridge_s{seed}_{mod}_std"]
        z = (r - mu[None, :]) / (sd[None, :] + C.RESIDUAL_STD_EPS)
        scores.append(torch.sqrt((z * z).mean(dim=1) + 0.0))
    return torch.stack(scores, dim=1)  # (B,4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(_HERE / "CMJ_0C2_PROTOCOL_FROZEN.json"))
    ap.add_argument("--features-dir", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--cache-root", default=str(DEFAULT_CACHE_ROOT))
    ap.add_argument("--checkpoint-dir", default=str(DEFAULT_PRIVATE_ROOT / "checkpoints"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--public-receipt", default=None)
    ap.add_argument("--private-receipt", default=None)
    args = ap.parse_args()
    t_start = time.time()
    proto_path = Path(args.protocol); proto = json.loads(proto_path.read_text())
    verify_protocol(proto, proto_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("supervised source feature extraction expects GPU")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    feats_dir = Path(args.features_dir); models_dir = Path(args.models_dir); out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True); cache_root = Path(args.cache_root)
    rm = json.loads((_HERE / "CMJ_0C2_ROLE_MANIFEST.json").read_text())
    src_ids = sorted(rm["fit"] + rm["select"] + rm["calibrate"])
    ext_meta = json.loads((feats_dir / "extraction_metadata_v1.json").read_text())
    if ext_meta["source_train_subject_ids"] != src_ids:
        raise RuntimeError("source order mismatch")
    offsets = np.asarray(ext_meta["source_train_offsets"], dtype=np.int64)
    n_src = int(offsets[-1])
    ridge_npz_raw = np.load(models_dir / "ridge_predictors.npz", allow_pickle=False)
    ridge_t = {k: torch.from_numpy(np.asarray(ridge_npz_raw[k], dtype=np.float32)).to(device) for k in ridge_npz_raw.files}
    cal_npz_raw = np.load(models_dir / "residual_calibration.npz", allow_pickle=False)
    cal_cpu = {k: torch.from_numpy(np.asarray(cal_npz_raw[k], dtype=np.float32)).to(device) for k in cal_npz_raw.files}
    batch_size = int(proto.get("extraction_batch_size", 256))
    seed_meta = {}
    for seed in C.SEEDS:
        t_seed = time.time()
        expected_sha = proto["checkpoint_hashes"][str(seed)]["sha256"]
        ckpt_path = Path(args.checkpoint_dir) / f"source_seed{seed}.pt"
        if C.sha256_file(ckpt_path) != expected_sha:
            raise RuntimeError("checkpoint hash mismatch")
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = CMJ0BModel(); model.load_state_dict(ck["state_dict"], strict=True); model = model.to(device)
        model.eval(); model.requires_grad_(False)
        clean_arr = np.load(feats_dir / f"source_train_embeddings_s{seed}.npz", allow_pickle=False)["clean"]
        if clean_arr.shape != (n_src, 4, 128):
            raise RuntimeError("source clean features shape mismatch")
        scores_out = np.zeros((len(C.STREAMS), n_src, 4), dtype=np.float32)
        # Clean stream scores.
        for a in range(0, n_src, batch_size):
            b = min(n_src, a + batch_size)
            obs = torch.from_numpy(clean_arr[a:b].astype(np.float32)).to(device)
            pred = ridge_predict_torch(obs, ridge_t, seed, device)
            sc = residual_scores_torch(obs, pred, cal_cpu, seed, device)
            scores_out[0, a:b, :] = sc.detach().cpu().numpy().astype(np.float32)
        # Corrupted source streams: stream corrupted target embeddings only, reuse clean unaffected modalities.
        for si, sid in enumerate(src_ids):
            a, b = int(offsets[si]), int(offsets[si + 1]); n = b - a
            with h5py.File(signals_path(cache_root, "source_train", sid), "r") as f:
                x_cpu = torch.from_numpy(f["signals"][:].astype(np.float32, copy=False))
            if int(x_cpu.shape[0]) != n:
                raise RuntimeError("source signal length mismatch")
            x_gpu = x_cpu.to(device)
            clean_emb_cpu = torch.from_numpy(clean_arr[a:b].astype(np.float32))
            for ci, cond in enumerate(C.CONDITIONS):
                target = C.CONDITION_TARGET[cond]; mi = C.MODALITIES.index(target)
                s, e = C.MODALITY_SLICES[target]
                corr_mod_full = C.corrupt_modality(x_gpu[:, s:e, :], sid, cond)
                for i in range(0, n, batch_size):
                    j = min(n, i + batch_size)
                    mod_batch = corr_mod_full[i:j]
                    with torch.no_grad():
                        corr_emb = model.encoders[target](mod_batch).detach()
                    obs = clean_emb_cpu[i:j].clone().to(device)
                    obs[:, mi, :] = corr_emb
                    pred = ridge_predict_torch(obs, ridge_t, seed, device)
                    sc = residual_scores_torch(obs, pred, cal_cpu, seed, device)
                    scores_out[1 + ci, a + i:a + j, :] = sc.detach().cpu().numpy().astype(np.float32)
                del corr_mod_full
            del x_gpu, x_cpu, clean_emb_cpu
            if (si + 1) % 15 == 0 or (si + 1) == len(src_ids):
                print(f"[supervised residual seed {seed} subject {si+1}/{len(src_ids)}] elapsed={time.time()-t_seed:.1f}s", flush=True)
        if not np.isfinite(scores_out).all():
            raise RuntimeError("non-finite supervised source residual features")
        np.savez(out_dir / f"source_residual_features_s{seed}.npz", scores=scores_out)
        seed_meta[str(seed)] = {"sha256": C.sha256_file(out_dir / f"source_residual_features_s{seed}.npz"),
                                "shape": list(scores_out.shape), "elapsed_seconds": float(time.time() - t_seed)}
        del clean_arr, scores_out, model
        torch.cuda.empty_cache()
    metadata = {
        "schema": "cmj0c2-supervised-source-features-v1", "status": "SUPERVISED_SOURCE_FEATURES_COMPLETE",
        "protocol_sha256": C.sha256_file(proto_path),
        "streams": C.STREAMS, "seeds": C.SEEDS,
        "source_train_subject_ids": src_ids, "source_train_offsets": offsets.tolist(),
        "source_train_total_epochs": int(n_src),
        "feature_definition": "per-stream 4-d primary-ridge calibrated residual anomaly scores per target modality",
        "labels_loaded": False, "dev_test_or_sealed_accessed": False,
        "seed_files": seed_meta, "elapsed_seconds": float(time.time() - t_start), "device": torch.cuda.get_device_name(0),
    }
    (out_dir / "supervised_source_metadata_v1.json").write_text(json.dumps(metadata, indent=2) + "\n")
    receipt = {"schema": "cmj0c2-supervised-source-verification-v1", "status": "VERIFIED",
               "protocol_sha256": metadata["protocol_sha256"], "seeds": seed_meta,
               "shape": [len(C.STREAMS), int(n_src), 4], "all_finite": True, "labels_loaded": False,
               "elapsed_seconds": metadata["elapsed_seconds"], "device": metadata["device"],
               "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    if args.private_receipt:
        p = Path(args.private_receipt); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(receipt, indent=2) + "\n")
    if args.public_receipt:
        p = Path(args.public_receipt); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
