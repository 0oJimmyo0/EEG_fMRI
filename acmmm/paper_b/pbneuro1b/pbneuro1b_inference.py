#!/usr/bin/env python3
"""PB-NEURO-1B parameter counts and inference latency on frozen dev inputs (no labels)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import pbneuro1b_common as B  # noqa: E402
import pbneuro1a_common as A  # noqa: E402


def time_cuda(fn, warmup=1, reps=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(_HERE / "PB_NEURO1B_PROTOCOL_FROZEN.json"))
    args = ap.parse_args()
    B.verify_protocol_1b(Path(args.protocol))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("inference latency job requires CUDA")
    ck = 2027; ps = 42
    ids = A.split_subject_ids()
    offsets = A.load_offsets_and_counts("dev_test", ids["dev_test"])[2]
    disc = A.load_discontinuity_concat("dev_test", ids["dev_test"])
    std_x_np = B.load_std_embeddings(ck, "dev_test")
    N = std_x_np.shape[0]
    std_x_t = torch.from_numpy(std_x_np.astype(np.float32)).to(device)
    cur_flat = std_x_t.reshape(N, 512)
    base = A.build_history_features(std_x_np, disc, offsets)
    summaries_t = torch.from_numpy(base["summaries"].astype(np.float32)).to(device)
    avail_t = torch.from_numpy(base["avail"].astype(np.float32)).to(device)
    # full 1552 features representative of T1/T2 linear
    feat1552 = B.apply_mask_features_torch(cur_flat, summaries_t, avail_t, [1, 1, 1, 1], device)
    # 1A arm feature tensors
    feat = {
        "E": cur_flat[:, :128],
        "C": cur_flat,
        "H": torch.cat([cur_flat, summaries_t[:, 0, :, :].reshape(N, 256), avail_t], dim=1),
        "F": torch.cat([cur_flat, summaries_t.reshape(N, 1024), avail_t], dim=1),
    }
    results = {}
    # B linear representative state
    lin_sd = torch.load(B.PRIVATE_OUT / "runs" / f"ckpt_{ck}" / f"probe_seed_{ps}" / "T1_all" / "model.pt",
                        map_location="cpu", weights_only=False)["state_dict"]
    w = lin_sd["weight"].to(device); b = lin_sd["bias"].to(device)
    t_lin = time_cuda(lambda: F.linear(feat1552, w, b))
    results["linear_1552_T1_T2"] = {"param_count": 7765, "latency_seconds": t_lin,
                                    "microseconds_per_epoch": t_lin / N * 1e6,
                                    "batch_size": 2048, "device": "cuda", "note": "representative T1_all and all T2/T1 1552-d linear readouts"}
    # 1A arms
    for arm in ("E", "C", "H", "F"):
        payload = torch.load(A.PRIVATE_OUT / "runs" / f"ckpt_{ck}" / f"probe_seed_{ps}" / arm / "model.pt",
                             map_location="cpu", weights_only=False)
        sd = payload["state_dict"]
        w1 = sd["classifier.weight"].to(device); b1 = sd["classifier.bias"].to(device)
        x = feat[arm]
        t = time_cuda(lambda: F.linear(x, w1, b1))
        results[arm] = {"param_count": {"E": 645, "C": 2565, "H": 3925, "F": 7765}[arm],
                        "latency_seconds": t, "microseconds_per_epoch": t / N * 1e6,
                        "batch_size": 2048, "device": "cuda"}
    # 1A S/M gate models
    for arm in ("S", "M"):
        payload = torch.load(A.PRIVATE_OUT / "runs" / f"ckpt_{ck}" / f"probe_seed_{ps}" / arm / "model.pt",
                             map_location="cpu", weights_only=False)
        sd = payload["state_dict"]
        sd = {k: v.to(device) for k, v in sd.items()}
        def fwd_sm():
            gate_in = torch.cat([cur_flat, summaries_t.reshape(N, 1024), avail_t], dim=1)
            h = torch.relu(F.linear(gate_in, sd["gate.0.weight"], sd["gate.0.bias"]))
            wg = torch.sigmoid(F.linear(h, sd["gate.2.weight"], sd["gate.2.bias"])).reshape(N, 4, 2)
            eff = wg.mean(dim=1, keepdim=True).expand(-1, 4, 2) if arm == "S" else wg
            weighted = (summaries_t * eff[:, :, :, None]).reshape(N, 1024)
            z = torch.cat([cur_flat, weighted, avail_t], dim=1)
            return F.linear(z, sd["classifier.weight"], sd["classifier.bias"])
        t = time_cuda(fwd_sm)
        results[arm] = {"param_count": 107677, "latency_seconds": t,
                        "microseconds_per_epoch": t / N * 1e6, "batch_size": 2048, "device": "cuda"}
    # P: C forward + causal EMA on CPU
    # measure EMA using actual 1A C dev probs
    c_payload = torch.load(A.PRIVATE_OUT / "runs" / f"ckpt_{ck}" / f"probe_seed_{ps}" / "C" / "model.pt",
                           map_location="cpu", weights_only=False)
    cw = c_payload["state_dict"]["classifier.weight"].to(device); cb = c_payload["state_dict"]["classifier.bias"].to(device)
    t_c = time_cuda(lambda: F.linear(feat["C"], cw, cb))
    c_dev_probs = np.load(A.PRIVATE_OUT / "runs" / f"ckpt_{ck}" / f"probe_seed_{ps}" / "C" / "predictions.npz")["dev_probs"]
    disc_any = np.any(disc > 0, axis=1).astype(bool)
    t0 = time.perf_counter(); _ = A.apply_ema(c_dev_probs, offsets, disc_any, 0.75); t_ema = time.perf_counter() - t0
    results["P"] = {"param_count": 2565, "latency_seconds": float(t_c + t_ema),
                    "microseconds_per_epoch": (t_c + t_ema) / N * 1e6,
                    "latency_forward_c": t_c, "latency_ema_cpu": t_ema, "batch_size": 2048,
                    "device": "cuda_forward+CPU_ema"}
    results["legacy"] = {"param_count": 0, "latency_seconds": 0.0, "microseconds_per_epoch": 0.0,
                         "device": "frozen logits", "note": "no temporal readout; frozen fused logits"}
    # sequence tensor for neural models (pre-gathered once)
    li, la = B.build_lag_index_availability(disc, offsets, max_lag=B.MAX_LAG)
    li_t = torch.from_numpy(li).to(device); la_t = torch.from_numpy(la.astype(np.bool_)).to(device)
    # build full dev seq via gather for timing; use batches within lambda each time to avoid 1.2GB copy per call? prebuild seq once
    t0 = time.perf_counter()
    seq_parts = []
    with torch.no_grad():
        for i in range(0, N, 512):
            idx = torch.arange(i, min(i + 512, N), device=device, dtype=torch.long)
            seq_parts.append(B.gather_sequences_torch(std_x_t, li_t, la_t, idx))
    seq_full = torch.cat(seq_parts, dim=0)
    seq_build_s = time.perf_counter() - t0
    for name in ("GRU", "TCN", "Attention"):
        payload = torch.load(B.PRIVATE_OUT / "runs" / f"ckpt_{ck}" / f"probe_seed_{ps}" / name / "model.pt",
                             map_location="cpu", weights_only=False)
        model = B.model_for_name(name).to(device)
        model.load_state_dict(payload["state_dict"], strict=True)
        model.eval()
        pc = B.param_count_module(model)
        def fwd():
            with torch.no_grad():
                for i in range(0, N, 512):
                    _ = model(seq_full[i:i + 512])
        t = time_cuda(fwd)
        results[name] = {"param_count": int(pc), "latency_seconds": t,
                         "microseconds_per_epoch": t / N * 1e6, "batch_size": 512,
                         "device": "cuda", "sequence_feature_build_seconds": float(seq_build_s)}
    # MLP
    payload = torch.load(B.PRIVATE_OUT / "runs" / f"ckpt_{ck}" / f"probe_seed_{ps}" / "MLP" / "model.pt",
                         map_location="cpu", weights_only=False)
    mlp = B.model_for_name("MLP").to(device)
    mlp.load_state_dict(payload["state_dict"], strict=True); mlp.eval()
    def fwd_mlp():
        with torch.no_grad():
            for i in range(0, N, 2048):
                _ = mlp(cur_flat[i:i + 2048])
    t_mlp = time_cuda(fwd_mlp)
    results["MLP"] = {"param_count": 132613, "latency_seconds": t_mlp,
                      "microseconds_per_epoch": t_mlp / N * 1e6, "batch_size": 2048, "device": "cuda"}
    # Markov filter CPU
    mp = np.load(B.PRIVATE_OUT / "markov" / "markov_params.npz")
    c_probs = np.load(A.PRIVATE_OUT / "runs" / f"ckpt_{ck}" / f"probe_seed_{ps}" / "C" / "predictions.npz")["dev_probs"]
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        _ = B.apply_markov_filter(c_probs, mp["T"], mp["prior"], offsets, disc_any)
        times.append(time.perf_counter() - t0)
    t_m = float(np.median(times))
    results["Markov"] = {"param_count": 2595, "param_breakdown": {"emission_C": 2565, "transition": 25, "prior": 5},
                         "latency_seconds": float(t_c + t_m), "latency_filter_cpu": t_m,
                         "latency_emission_C": t_c,
                         "microseconds_per_epoch": (t_c + t_m) / N * 1e6,
                         "device": "cuda_emission+CPU_filter"}
    receipt = {
        "schema": "pbneuro1b-inference-receipt-v1",
        "generated_utc": B.utcnow(),
        "dev_epochs": int(N), "device_name": torch.cuda.get_device_name(0),
        "scope": "forward inference on frozen standardized branch embeddings; excludes encoder/embedding extraction; linear feature tensor preassembled; sequence model input pre-gathered for timing",
        "sequence_feature_build_seconds": float(seq_build_s),
        "results": results,
    }
    (B.PUBLIC_OUT / "PB_NEURO1B_INFERENCE_RECEIPT.json").write_text(json.dumps(receipt, indent=2))
    (B.PRIVATE_OUT / "receipts" / "inference_receipt.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps({"status": "INFERENCE_COST_COMPLETE", "keys": list(results)}, indent=2))


if __name__ == "__main__":
    main()
