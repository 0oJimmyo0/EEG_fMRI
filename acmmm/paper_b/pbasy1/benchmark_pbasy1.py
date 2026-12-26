#!/usr/bin/env python3
"""PB-ASY1 matched batch-one streaming A6000 benchmark and replay-speedup pass."""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PBL = os.path.abspath(os.path.join(HERE, "..", "pbasy"))
for p in (HERE, PBL):
    if p not in sys.path:
        sys.path.insert(0, p)

from pbasy_common import (  # noqa: E402
    HIDDEN, NUM_CLASSES, PRIVATE_ROOT, PROTOCOL_SHA256, REGIME_NAMES, SEEDS,
    arrival_schedule, count_parameters, evaluation_delay_trace, pnum,
    rotation_splits, save_json_atomic, set_determinism, verify_protocol,
)
from pbn3b_data import WearDevRepository, sha256_file  # noqa: E402
from pbasy1_core import checkpoint_path, load_checkpoint  # noqa: E402
from pbasy_models import (  # noqa: E402
    ArrivalGRUASY1, CorrectableASY1, InertialOnlyASY1, SynchronousASY1,
    arrival_stream_forward, correctable_stream_forward, exact_replay_correctable,
    inertial_stream_forward, synchronous_stream_forward,
)
from pbasy_common import load_labels_and_features  # noqa: E402


def _quantiles_ms(lat):
    a = np.asarray(lat, dtype=np.float64) * 1000.0
    return {"mean_ms": float(np.mean(a)), "p50_ms": float(np.percentile(a, 50, method="linear")),
            "p95_ms": float(np.percentile(a, 95, method="linear")),
            "p99_ms": float(np.percentile(a, 99, method="linear")),
            "min_ms": float(np.min(a)), "max_ms": float(np.max(a))}


def benchmark_method(method: int, models: dict, inertial_np: np.ndarray, visual_np: np.ndarray,
                     delays: np.ndarray, arrivals_at, device, warmup=64, timed=1024):
    T = int(inertial_np.shape[0])
    if T < warmup + timed:
        raise ValueError("participant sequence shorter than benchmark window")
    model = models[method]
    dev = device
    arrivals_at_list = arrivals_at
    # precompute event origins by row from delays
    sched = arrival_schedule(delays)
    origins_all = sched["origins"].tolist(); arrivals_all = sched["arrivals"].tolist()
    # state setup
    h = None; h_c = None; m_prev = None; P_prev = torch.tensor(0.0, dtype=torch.float64, device=dev)
    pending_c = {}; pending_P = {}
    logits_rows = []
    lat = []
    bytes_io = 0
    if method in (1, 2):
        mdtype = next(model.parameters()).dtype
    with torch.no_grad():
        # Run from row 0 through warmup+timed-1; timer only for t>=warmup
        for t in range(warmup + timed):
            if t == warmup:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            # host->device inertial row I/O
            x_row = torch.as_tensor(np.ascontiguousarray(inertial_np[t]), dtype=torch.float32, device=dev)
            bytes_io += 600 * 4
            if method == 1:
                x = model.inertial_proj(x_row.view(1, 1, 600))
                if h is None:
                    h = torch.zeros((1, 1, HIDDEN), dtype=torch.float32, device=dev)
                out, h_new = model.gru(x, h)
                logits = model.classifier(out.view(HIDDEN))
                h = h_new.detach()
            elif method == 2:
                v_row = torch.as_tensor(np.ascontiguousarray(visual_np[t]), dtype=torch.float32, device=dev)
                bytes_io += 2048 * 4
                x = torch.cat([model.inertial_proj(x_row.view(1, 1, 600)),
                               model.visual_proj(v_row.view(1, 1, 2048))], dim=-1)
                if h is None:
                    h = torch.zeros((1, 1, HIDDEN), dtype=torch.float32, device=dev)
                out, h_new = model.gru(x, h)
                logits = model.classifier(out.view(HIDDEN))
                h = h_new.detach()
            elif method in (3, 4):
                # arrivals at row t
                arr_s = []
                if sched["arrivals"].size:
                    lo = int(np.searchsorted(sched["arrivals"], t, side="left"))
                    hi = int(np.searchsorted(sched["arrivals"], t, side="right"))
                    arr_s = sched["origins"][lo:hi].tolist()
                if arr_s:
                    v_batch = torch.as_tensor(np.ascontiguousarray(visual_np[arr_s]), dtype=torch.float32, device=dev)
                    bytes_io += len(arr_s) * 2048 * 4
                    v_emb = model.visual_proj(v_batch)
                    v_sum = v_emb.sum(dim=0)
                    cnt = torch.tensor(float(len(arr_s)), dtype=torch.float32, device=dev)
                    if model.delay_conditioned:
                        delays_arr = torch.tensor([float(t - s) / 8.0 for s in arr_s], dtype=torch.float32, device=dev)
                        md = delays_arr.mean()
                        x = torch.cat([model.inertial_proj(x_row.view(1, 1, 600)).view(HIDDEN),
                                       v_sum, cnt.view(1), md.view(1)], dim=0).view(1, 1, -1)
                    else:
                        x = torch.cat([model.inertial_proj(x_row.view(1, 1, 600)).view(HIDDEN),
                                       v_sum, cnt.view(1)], dim=0).view(1, 1, -1)
                else:
                    z = torch.zeros((HIDDEN,), dtype=torch.float32, device=dev)
                    cnt = torch.tensor(0.0, dtype=torch.float32, device=dev)
                    parts = [model.inertial_proj(x_row.view(1, 1, 600)).view(HIDDEN), z, cnt.view(1)]
                    if model.delay_conditioned:
                        parts.append(torch.tensor(0.0, dtype=torch.float32, device=dev).view(1))
                    x = torch.cat(parts, dim=0).view(1, 1, -1)
                if h is None:
                    h = torch.zeros((1, 1, HIDDEN), dtype=torch.float32, device=dev)
                out, h_new = model.gru(x, h)
                logits = model.classifier(out.view(HIDDEN))
                h = h_new.detach()
            else:
                core = models[5].core; transport = (method == 5)
                x = model.inertial_proj(x_row.view(1, 1, 600))
                if h_c is None:
                    h_c = torch.zeros((1, 1, HIDDEN), dtype=torch.float32, device=dev)
                    m_prev = torch.zeros((HIDDEN,), dtype=torch.float32, device=dev)
                out, h_new = core.gru(x, h_c)
                c_t = out.view(HIDDEN)
                a_t = 0.01 + 0.98 * torch.sigmoid(core.wa(c_t.view(1, HIDDEN))).view(())
                loga = torch.log(a_t.to(torch.float64))
                P_t = P_prev + loga
                m_t = a_t * m_prev
                # arriving visuals at t
                lo = int(np.searchsorted(sched["arrivals"], t, side="left"))
                hi = int(np.searchsorted(sched["arrivals"], t, side="right"))
                arr_s = sched["origins"][lo:hi].tolist()
                if arr_s:
                    v_batch = torch.as_tensor(np.ascontiguousarray(visual_np[arr_s]), dtype=torch.float32, device=dev)
                    bytes_io += len(arr_s) * 2048 * 4
                    v_emb = model.visual_proj(v_batch)
                    c_list = []; P_list = []
                    for s in arr_s:
                        if s == t:
                            c_list.append(c_t); P_list.append(P_t)
                        else:
                            if s not in pending_c:
                                raise RuntimeError(f"pending origin {s} missing")
                            c_list.append(pending_c[s]); P_list.append(pending_P[s])
                    c_arr = torch.stack(c_list, 0)
                    P_arr = torch.stack(P_list, 0)
                    b_arr = torch.tanh(core.wb(torch.cat([c_arr, v_emb], dim=-1)))
                    if transport:
                        fac = torch.exp(P_t.view(1) - P_arr).to(b_arr.dtype)
                        contrib = b_arr * fac.unsqueeze(-1)
                    else:
                        contrib = b_arr
                    m_t = m_t + contrib.sum(dim=0)
                logits = core.wo(torch.cat([c_t, m_t], dim=-1))
                # cache if delayed future arrival within sequence
                ds = int(delays[t])
                if ds > 0 and t + ds < T:
                    pending_c[t] = c_t.detach()
                    pending_P[t] = P_t.detach()
                h_c = h_new.detach(); m_prev = m_t.detach(); P_prev = P_t.detach()
            if t >= warmup:
                torch.cuda.synchronize()
                lat.append(time.perf_counter() - t0)
            if t < 256:
                logits_rows.append(logits.detach().cpu().numpy().astype(np.float32))
        torch.cuda.synchronize()
        peak = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
    q = _quantiles_ms(lat)
    total_t = float(np.sum(lat))
    out = {
        "method": method, "warmup": warmup, "timed_updates": timed,
        "latency_samples_seconds": [float(x) for x in lat],
        **q,
        "throughput_updates_per_sec": float(timed / max(total_t, 1e-12)),
        "peak_cuda_allocated_bytes": peak,
        "parameter_bytes": int(count_parameters(model) * 4),
        "host_feature_bytes_read": int(bytes_io),
        "host_feature_bytes_per_update": float(bytes_io / (warmup + timed)),
        "stream_logits_first256_shape": [256, NUM_CLASSES],
        "stream_logits_first256": np.asarray(logits_rows, dtype=np.float32) if logits_rows else None,
    }
    return out, sched


def literal_replay_deadline(model: CorrectableASY1, inertial_np: np.ndarray, visual_np: np.ndarray,
                            delays: np.ndarray, deadline: int, device):
    """Literal chronological replay at deadline T using only observations available by T."""
    Tmax = int(deadline) + 1
    # causal GRU c/a/P on prefix 0..deadline
    with torch.no_grad():
        x = model.inertial_proj(torch.as_tensor(np.ascontiguousarray(inertial_np[:Tmax]),
                                                dtype=torch.float32, device=device))
        # process causally in chunks of 128 and concatenate c_seq/P
        h = torch.zeros((1, 1, HIDDEN), dtype=torch.float32, device=device)
        c_parts = []; P_parts = []; P_prev = torch.tensor(0.0, dtype=torch.float64, device=device)
        for a in range(0, Tmax, 128):
            b = min(Tmax, a + 128)
            out, hnew = model.core.gru(x[a:b].unsqueeze(1), h)
            c_chunk = out.squeeze(1)
            a_chunk = 0.01 + 0.98 * torch.sigmoid(model.core.wa(c_chunk)).squeeze(-1)
            P_chunk = P_prev + torch.cumsum(torch.log(a_chunk).to(torch.float64), 0)
            c_parts.append(c_chunk); P_parts.append(P_chunk); h = hnew.detach(); P_prev = P_chunk[-1].detach()
        c_seq = torch.cat(c_parts, 0); P_seq = torch.cat(P_parts, 0)
        a_seq = 0.01 + 0.98 * torch.sigmoid(model.core.wa(c_seq)).squeeze(-1)
        # observations available by deadline inserted at original time s (s+d_s<=deadline)
        avail_s = [s for s in range(Tmax) if int(delays[s]) >= 0 and s + int(delays[s]) <= deadline]
        b_ins = torch.zeros((Tmax, HIDDEN), dtype=torch.float32, device=device)
        if avail_s:
            idx = torch.as_tensor(avail_s, dtype=torch.long, device=device)
            vin = torch.as_tensor(np.ascontiguousarray(visual_np[avail_s]), dtype=torch.float32, device=device)
            vemb = model.visual_proj(vin)
            bvals = torch.tanh(model.core.wb(torch.cat([c_seq.index_select(0, idx), vemb], dim=-1)))
            b_ins.index_copy_(0, idx, bvals)
        m = torch.zeros((HIDDEN,), dtype=torch.float32, device=device)
        for t in range(Tmax):
            m = a_seq[t] * m + b_ins[t]
        logits = model.core.wo(torch.cat([c_seq[-1], m], dim=-1))
    return logits.detach().cpu().numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotation", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--warmup", type=int, default=64)
    ap.add_argument("--timed", type=int, default=1024)
    args = ap.parse_args()
    verify_protocol()
    torch.set_num_threads(4); set_determinism()
    if args.rotation not in (0, 1, 2, 3) or args.seed not in SEEDS:
        raise SystemExit("invalid rotation/seed")
    device = torch.device(args.device if (torch.cuda.is_available() or args.device == "cpu") else "cpu")
    repo = WearDevRepository()
    rot = rotation_splits(args.rotation)
    eval_ids = sorted(rot["evaluation"], key=pnum)
    rep = eval_ids[0]
    # load models 1-5 (method6 uses model5)
    models = {}
    for m in (1, 2, 3, 4, 5):
        mod, ck = load_checkpoint(m, args.rotation, args.seed, device=device)
        mod.eval(); models[m] = mod
    models[6] = models[5]
    raw = load_labels_and_features(args.rotation, rep, repo)
    inertial_np = np.asarray(raw["inertial"], dtype=np.float32)
    visual_np = np.asarray(raw["visual"], dtype=np.float32)
    T = int(raw["T"])
    out_dir = os.path.join(PRIVATE_ROOT, "benchmark", f"rotation{args.rotation}", f"seed{args.seed}")
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "benchmark.json")
    npz_path = os.path.join(out_dir, "latency_samples.npz")
    if os.path.isfile(json_path) and os.path.isfile(npz_path) and not args.overwrite:
        print(f"ASY1_BENCH_SKIP rot={args.rotation} seed={args.seed}", flush=True)
        return
    result = {"schema": "cmj-pbasy1-benchmark-v1",
              "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "protocol_sha256": PROTOCOL_SHA256,
              "rotation": int(args.rotation), "seed": int(args.seed),
              "representative_participant_count": 1,
              "hardware": {"device": str(device),
                           "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
              "warmup_updates": int(args.warmup), "timed_updates": int(args.timed),
              "methods": {}, "replay_speedup": {}}
    samples = {}
    t_all = time.perf_counter()
    for regime in REGIME_NAMES:
        delays = evaluation_delay_trace(regime, args.rotation, rep, T)
        sched = arrival_schedule(delays)
        result["methods"][regime] = {}
        for method in range(1, 7):
            res, _ = benchmark_method(method, models, inertial_np, visual_np, delays, None,
                                      device, warmup=args.warmup, timed=args.timed)
            logits256 = res.pop("stream_logits_first256")
            # compare streaming first256 logits to vectorized inference
            # (compute vectorized once per method/regime if eval logits available)
            if method == 1:
                with torch.no_grad():
                    vec = inertial_stream_forward(models[1],
                                                  torch.as_tensor(inertial_np[:256], device=device),
                                                  chunk_size=128)
            elif method == 2:
                with torch.no_grad():
                    vec = synchronous_stream_forward(models[2],
                                                     torch.as_tensor(inertial_np[:256], device=device),
                                                     torch.as_tensor(visual_np[:256], device=device),
                                                     chunk_size=128)
            elif method in (3, 4):
                with torch.no_grad():
                    vec = arrival_stream_forward(models[method],
                                                 torch.as_tensor(inertial_np[:256], device=device),
                                                 torch.as_tensor(visual_np[:256], device=device),
                                                 delays[:256], chunk_size=128)["logits"]
            else:
                with torch.no_grad():
                    m5 = models[5]
                    vec = correctable_stream_forward(
                        m5.core,
                        lambda a, b: m5.inertial_proj(torch.as_tensor(inertial_np[a:b], device=device)),
                        lambda origins: m5.visual_proj(torch.as_tensor(visual_np[np.asarray(origins, dtype=np.int64)],
                                                                       device=device)),
                        delays[:256], chunk_size=128, transport=(method == 5),
                        detach_across_chunks=False)["logits"]
            vec_np = vec.detach().cpu().numpy().astype(np.float32)
            # Note: arrival events from rows >=256 arriving later cannot affect rows <256; but rows <=256 arrivals from >=? okay.
            dmax = float(np.max(np.abs(vec_np - logits256)))
            res["stream_vs_vectorized_first256_max_abs"] = dmax
            samples[f"{regime}__m{method}"] = np.asarray(res["latency_samples_seconds"], dtype=np.float64)
            res.pop("latency_samples_seconds")
            result["methods"][regime][str(method)] = res
            print(f"ASY1_BENCH rot={args.rotation} seed={args.seed} regime={regime} method={method} "
                  f"mean_ms={res['mean_ms']:.4f} p95={res['p95_ms']:.4f} "
                  f"stream_diff={dmax:.2e}", flush=True)
        # Replay-speedup benchmark on timed rows 64..127 for method 5 vs literal replay.
        # Online method5 64-row sample is first 64 timed samples from full benchmark.
        online64 = samples[f"{regime}__m5"][:64].astype(np.float64)
        repl_lat = []
        with torch.no_grad():
            # warm-up one replay call at deadline 63
            _ = literal_replay_deadline(models[5], inertial_np, visual_np, delays, 63, device)
            torch.cuda.synchronize()
            for Td in range(64, 128):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = literal_replay_deadline(models[5], inertial_np, visual_np, delays, Td, device)
                torch.cuda.synchronize()
                repl_lat.append(time.perf_counter() - t0)
        online_ms = float(np.mean(online64) * 1000.0)
        replay_ms = float(np.mean(repl_lat) * 1000.0)
        result["replay_speedup"][regime] = {
            "online_method5_mean_ms": online_ms,
            "literal_replay_mean_ms": replay_ms,
            "speedup_replay_over_online": float(replay_ms / max(online_ms, 1e-12)),
            "throughput_speedup": float(replay_ms / max(online_ms, 1e-12)),
            "deadlines": 64,
            "replay_latency_samples_seconds": [float(x) for x in repl_lat],
        }
        samples[f"{regime}__replay_latency"] = np.asarray(repl_lat, dtype=np.float64)
    result["elapsed_seconds"] = float(time.perf_counter() - t_all)
    tmp = npz_path + ".tmp.npz"; np.savez(tmp, **samples); os.replace(tmp, npz_path)
    result["latency_samples_path"] = npz_path
    result["latency_samples_sha256"] = sha256_file(npz_path)
    save_json_atomic(json_path, result)
    print(f"ASY1_BENCH_DONE rot={args.rotation} seed={args.seed} elapsed={result['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
