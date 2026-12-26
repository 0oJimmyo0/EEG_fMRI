#!/usr/bin/env python3
"""PB-ASY1R matched batch-one benchmarking: M4, R3, M5, R2 and bounded suffix replay.

Measures identical deadline traces, cached host features, batch-one streaming,
64 warm-up + 1024 timed updates, synchronized A6000, latency quantiles,
throughput, peak CUDA memory, cache overheads, replayed rows and correction
cost (full online minus matched no-arrival streaming) for M5/R2.
"""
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
PB = os.path.abspath(os.path.join(HERE, ".."))
PBASY_DIR = os.path.abspath(os.path.join(PB, "pbasy"))
PBASY1_DIR = os.path.abspath(os.path.join(PB, "pbasy1"))
for p in (HERE, PBASY_DIR, PBASY1_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from pbasy_common import (  # noqa: E402
    HIDDEN, NUM_CLASSES, REGIME_NAMES, SEEDS, arrival_schedule, count_parameters,
    evaluation_delay_trace, load_labels_and_features, pnum, rotation_splits,
    save_json_atomic, set_determinism, verify_protocol as verify_old_protocol,
)
from pbn3b_data import WearDevRepository, sha256_file  # noqa: E402
from pbasy_models import (  # noqa: E402
    arrival_stream_forward, correctable_stream_forward,
)
from pbasy1_core import load_checkpoint as load_old_checkpoint  # noqa: E402
from pbasy1r_common import (  # noqa: E402
    PRIVATE_ROOT, PROTOCOL_SHA256, verify_protocol,
)
from pbasy1r_core import load_new_checkpoint  # noqa: E402
from pbasy1r_bounded_replay import (  # noqa: E402
    BOUNDED_CACHE_OVERHEAD_BYTES, D_MAX, ONLINE_CACHE_OVERHEAD_BYTES, RING,
    BoundedSuffixReplay,
)

ARMS_BENCH = ["M4", "R3", "M5", "R2", "bounded_M5", "bounded_R2"]
BOUNDED_FIXED_BYTES = (RING * HIDDEN * 4 * 3 + RING * 4 + RING * 8 + RING
                       + RING * 8 + HIDDEN * 4 + 8)
PENDING_ENTRY_BYTES = HIDDEN * 4 + 8
TOL_ATOL = 1e-5
TOL_RTOL = 1e-4


def _arrivals_by_t(delays: np.ndarray, T: int):
    out = [[] for _ in range(int(T))]
    d = np.asarray(delays, dtype=np.int64)
    for s in range(int(T)):
        ds = int(d[s])
        if ds < 0:
            continue
        if ds > D_MAX:
            raise ValueError("delay exceeds frozen bound 8")
        at = s + ds
        if at < int(T):
            out[at].append(s)
    return out


def _quantiles_ms(lat_seconds):
    a = np.asarray(lat_seconds, dtype=np.float64) * 1000.0
    return {"mean_ms": float(np.mean(a)),
            "p50_ms": float(np.percentile(a, 50, method="linear")),
            "p95_ms": float(np.percentile(a, 95, method="linear")),
            "p99_ms": float(np.percentile(a, 99, method="linear")),
            "min_ms": float(np.min(a)), "max_ms": float(np.max(a))}


def _compare(a: np.ndarray, b: np.ndarray, atol=TOL_ATOL, rtol=TOL_RTOL):
    x = np.asarray(a, dtype=np.float64); y = np.asarray(b, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError(f"compare shape mismatch {x.shape} vs {y.shape}")
    d = np.abs(x - y); tol = atol + rtol * np.abs(y)
    return {"max_abs": float(d.max()) if d.size else 0.0,
            "violations": int(np.count_nonzero(d > tol))}


def _base_summary(arm, lat, bytes_io, warmup, timed, peak_bytes, model):
    q = _quantiles_ms(lat)
    total_t = float(np.sum(lat))
    return {
        "arm": arm, "warmup": int(warmup), "timed_updates": int(timed),
        "latency_samples_seconds": None,  # stored in npz
        **q,
        "throughput_updates_per_sec": float(int(timed) / max(total_t, 1e-12)),
        "peak_cuda_allocated_bytes": int(peak_bytes),
        "parameter_bytes": int(count_parameters(model) * 4),
        "host_feature_bytes_read": int(bytes_io),
        "host_feature_bytes_per_update": float(bytes_io / (int(warmup) + int(timed))),
    }


def run_arrival_bench(arm, model, inertial_np, visual_np, delays, device,
                      warmup=64, timed=1024, arr_by_t=None):
    T = int(inertial_np.shape[0])
    if T < int(warmup) + int(timed):
        raise ValueError("sequence shorter than benchmark window")
    if arr_by_t is None:
        arr_by_t = _arrivals_by_t(delays, T)
    h = None
    lat = []
    logits_rows = []
    bytes_io = 0
    with torch.no_grad():
        for t in range(int(warmup) + int(timed)):
            if t == int(warmup):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            x_row = torch.as_tensor(np.ascontiguousarray(inertial_np[t]),
                                    dtype=torch.float32, device=device)
            bytes_io += 600 * 4
            arr_s = arr_by_t[t]
            in_emb = model.inertial_proj(x_row.view(1, 1, 600)).view(HIDDEN)
            if arr_s:
                v_batch = torch.as_tensor(np.ascontiguousarray(visual_np[arr_s]),
                                          dtype=torch.float32, device=device)
                bytes_io += len(arr_s) * 2048 * 4
                v_emb = model.visual_proj(v_batch)
                v_sum = v_emb.sum(dim=0)
                cnt = torch.tensor(float(len(arr_s)), dtype=torch.float32, device=device)
                if model.delay_conditioned:
                    delays_arr = torch.tensor([float(t - s) / 8.0 for s in arr_s],
                                              dtype=torch.float32, device=device)
                    md = delays_arr.mean()
                    x = torch.cat([in_emb, v_sum, cnt.view(1), md.view(1)], dim=0).view(1, 1, -1)
                else:
                    x = torch.cat([in_emb, v_sum, cnt.view(1)], dim=0).view(1, 1, -1)
            else:
                z = torch.zeros((HIDDEN,), dtype=torch.float32, device=device)
                cnt = torch.tensor(0.0, dtype=torch.float32, device=device)
                parts = [in_emb, z, cnt.view(1)]
                if model.delay_conditioned:
                    parts.append(torch.tensor(0.0, dtype=torch.float32, device=device).view(1))
                x = torch.cat(parts, dim=0).view(1, 1, -1)
            if h is None:
                h = torch.zeros((1, 1, HIDDEN), dtype=torch.float32, device=device)
            out, h_new = model.gru(x, h)
            logits = model.classifier(out.view(HIDDEN))
            h = h_new.detach()
            if t >= int(warmup):
                torch.cuda.synchronize()
                lat.append(time.perf_counter() - t0)
            if t < 256:
                logits_rows.append(logits.detach().reshape(NUM_CLASSES).cpu().numpy().astype(np.float32))
        torch.cuda.synchronize()
        peak = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
    summary = _base_summary(arm, lat, bytes_io, warmup, timed, peak, model)
    arrival_events_timed = int(sum(len(arr_by_t[t]) for t in range(int(warmup), int(warmup) + int(timed))))
    summary.update({
        "kind": "arrival_delay_conditioned",
        "visual_rows_read_timed": arrival_events_timed,
        "arrival_event_count_timed": arrival_events_timed,
        "cache_overhead_bytes_analytic": 0,
        "cache_overhead_bytes_measured": 0,
        "max_pending_cache_entries_observed": 0,
        "correction_cost_applicable": False,
        "correction_cost_mean_ms": None,
        "correction_cost_p50_ms": None,
    })
    return {"summary": summary, "latency_samples": np.asarray(lat, dtype=np.float64),
            "first256": np.asarray(logits_rows, dtype=np.float32)}


def run_online_correctable_bench(arm, model, inertial_np, visual_np, delays, device,
                                 warmup=64, timed=1024, arr_by_t=None):
    T = int(inertial_np.shape[0])
    if T < int(warmup) + int(timed):
        raise ValueError("sequence shorter than benchmark window")
    if arr_by_t is None:
        arr_by_t = _arrivals_by_t(delays, T)
    core = model.core
    h_c = None; m_prev = None; P_prev = torch.tensor(0.0, dtype=torch.float64, device=device)
    pending_c = {}; pending_P = {}
    max_pending = 0
    lat = []
    logits_rows = []
    bytes_io = 0
    with torch.no_grad():
        for t in range(int(warmup) + int(timed)):
            if t == int(warmup):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            x_row = torch.as_tensor(np.ascontiguousarray(inertial_np[t]),
                                    dtype=torch.float32, device=device)
            bytes_io += 600 * 4
            x = model.inertial_proj(x_row.view(1, 1, 600))
            if h_c is None:
                h_c = torch.zeros((1, 1, HIDDEN), dtype=torch.float32, device=device)
                m_prev = torch.zeros((HIDDEN,), dtype=torch.float32, device=device)
            out, h_new = core.gru(x, h_c)
            c_t = out.view(HIDDEN)
            a_t = 0.01 + 0.98 * torch.sigmoid(core.wa(c_t.view(1, HIDDEN))).view(())
            P_t = P_prev + torch.log(a_t.to(torch.float64))
            m_t = a_t * m_prev
            arr_s = arr_by_t[t]
            if arr_s:
                v_batch = torch.as_tensor(np.ascontiguousarray(visual_np[arr_s]),
                                          dtype=torch.float32, device=device)
                bytes_io += len(arr_s) * 2048 * 4
                v_emb = model.visual_proj(v_batch)
                c_list = []; P_list = []
                for s in arr_s:
                    if s == t:
                        c_list.append(c_t); P_list.append(P_t)
                    else:
                        if s not in pending_c:
                            raise RuntimeError(f"pending origin {s} missing at {t}")
                        c_list.append(pending_c[s]); P_list.append(pending_P[s])
                c_arr = torch.stack(c_list, dim=0)
                P_arr = torch.stack(P_list, dim=0)
                b_arr = torch.tanh(core.wb(torch.cat([c_arr, v_emb], dim=-1)))
                factor = torch.exp(P_t.view(1) - P_arr).to(b_arr.dtype)
                contrib = b_arr * factor.unsqueeze(-1)
                m_t = m_t + contrib.sum(dim=0)
            logits = core.wo(torch.cat([c_t, m_t], dim=-1)).reshape(NUM_CLASSES)
            ds = int(delays[t])
            if ds > 0 and t + ds < T:
                pending_c[t] = c_t.detach()
                pending_P[t] = P_t.detach()
            # delete pending entries that arrived now
            for s in arr_s:
                if s != t and s in pending_c:
                    del pending_c[s]; del pending_P[s]
            max_pending = max(max_pending, len(pending_c))
            h_c = h_new.detach(); m_prev = m_t.detach(); P_prev = P_t.detach()
            if t >= int(warmup):
                torch.cuda.synchronize()
                lat.append(time.perf_counter() - t0)
            if t < 256:
                logits_rows.append(logits.detach().cpu().numpy().astype(np.float32))
        torch.cuda.synchronize()
        peak = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
    summary = _base_summary(arm, lat, bytes_io, warmup, timed, peak, model)
    arrival_events_timed = int(sum(len(arr_by_t[t]) for t in range(int(warmup), int(warmup) + int(timed))))
    summary.update({
        "kind": "online_timestamp_correctable",
        "visual_rows_read_timed": arrival_events_timed,
        "arrival_event_count_timed": arrival_events_timed,
        "cache_overhead_bytes_analytic": int(ONLINE_CACHE_OVERHEAD_BYTES),
        "cache_overhead_bytes_measured": int(max_pending * PENDING_ENTRY_BYTES),
        "max_pending_cache_entries_observed": int(max_pending),
        "max_pending_cache_entries_bound": 8,
        "pending_entry_bytes": int(PENDING_ENTRY_BYTES),
    })
    return {"summary": summary, "latency_samples": np.asarray(lat, dtype=np.float64),
            "first256": np.asarray(logits_rows, dtype=np.float32)}


def run_noarrival_correctable_bench(arm, model, inertial_np, device,
                                    warmup=64, timed=1024):
    """Matched streaming pass with visual arrival processing/correction disabled."""
    core = model.core
    h_c = None; m_prev = None
    lat = []
    with torch.no_grad():
        for t in range(int(warmup) + int(timed)):
            if t == int(warmup):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            x_row = torch.as_tensor(np.ascontiguousarray(inertial_np[t]),
                                    dtype=torch.float32, device=device)
            x = model.inertial_proj(x_row.view(1, 1, 600))
            if h_c is None:
                h_c = torch.zeros((1, 1, HIDDEN), dtype=torch.float32, device=device)
                m_prev = torch.zeros((HIDDEN,), dtype=torch.float32, device=device)
            out, h_new = core.gru(x, h_c)
            c_t = out.view(HIDDEN)
            a_t = 0.01 + 0.98 * torch.sigmoid(core.wa(c_t.view(1, HIDDEN))).view(())
            m_t = a_t * m_prev
            _ = core.wo(torch.cat([c_t, m_t], dim=-1)).reshape(NUM_CLASSES)
            h_c = h_new.detach(); m_prev = m_t.detach()
            if t >= int(warmup):
                torch.cuda.synchronize()
                lat.append(time.perf_counter() - t0)
        torch.cuda.synchronize()
        peak = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
    q = _quantiles_ms(lat)
    total_t = float(np.sum(lat))
    return {"latency_samples": np.asarray(lat, dtype=np.float64),
            "mean_ms": q["mean_ms"], "p50_ms": q["p50_ms"],
            "p95_ms": q["p95_ms"], "p99_ms": q["p99_ms"],
            "throughput_updates_per_sec": float(int(timed) / max(total_t, 1e-12)),
            "peak_cuda_allocated_bytes": int(peak)}


def run_bounded_bench(arm, model, inertial_np, visual_np, delays, device,
                      warmup=64, timed=1024, arr_by_t=None):
    T = int(inertial_np.shape[0])
    if T < int(warmup) + int(timed):
        raise ValueError("sequence shorter than benchmark window")
    if arr_by_t is None:
        arr_by_t = _arrivals_by_t(delays, T)
    engine = BoundedSuffixReplay(model, device)
    lat = []
    logits_rows = []
    replayed_timed = []
    replayed_processed = 0
    bytes_io = 0
    arrival_events_timed = 0
    with torch.no_grad():
        for t in range(int(warmup) + int(timed)):
            if t == int(warmup):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            x_row = torch.as_tensor(np.ascontiguousarray(inertial_np[t]),
                                    dtype=torch.float32, device=device)
            bytes_io += 600 * 4
            arr_s = arr_by_t[t]
            if arr_s:
                v_batch = torch.as_tensor(np.ascontiguousarray(visual_np[arr_s]),
                                          dtype=torch.float32, device=device)
                bytes_io += len(arr_s) * 2048 * 4
                def get_vis(origins_list, vb=v_batch):
                    return vb
            else:
                get_vis = None
            logits, nrep = engine.step(t, x_row, arr_s, get_vis, delay_t=int(delays[t]))
            logits = logits.reshape(NUM_CLASSES)
            replayed_processed += int(nrep)
            if t >= int(warmup):
                torch.cuda.synchronize()
                lat.append(time.perf_counter() - t0)
                replayed_timed.append(int(nrep))
                arrival_events_timed += len(arr_s)
            if t < 256:
                logits_rows.append(logits.detach().cpu().numpy().astype(np.float32))
        torch.cuda.synchronize()
        peak = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
        measured_cache = int(BOUNDED_FIXED_BYTES + engine.max_pending_observed * PENDING_ENTRY_BYTES)
    summary = _base_summary(arm, lat, bytes_io, warmup, timed, peak, model)
    rc = np.asarray(replayed_timed, dtype=np.int64)
    summary.update({
        "kind": "bounded_suffix_chronological_replay",
        "base_arm": "M5" if arm == "bounded_M5" else "R2",
        "visual_rows_read_timed": int(arrival_events_timed),
        "arrival_event_count_timed": int(arrival_events_timed),
        "cache_overhead_bytes_analytic": int(BOUNDED_CACHE_OVERHEAD_BYTES),
        "cache_overhead_bytes_measured": int(measured_cache),
        "cache_overhead_bytes_fixed_tensors": int(BOUNDED_FIXED_BYTES),
        "max_pending_cache_entries_observed": int(engine.max_pending_observed),
        "max_pending_cache_entries_bound": 8,
        "pending_entry_bytes": int(PENDING_ENTRY_BYTES),
        "replayed_rows_timed_total": int(rc.sum()),
        "replayed_rows_timed_mean": float(rc.mean()) if rc.size else 0.0,
        "replayed_rows_timed_min": int(rc.min()) if rc.size else 0,
        "replayed_rows_timed_max": int(rc.max()) if rc.size else 0,
        "replayed_rows_timed_distribution": {str(k): int(np.count_nonzero(rc == k))
                                             for k in range(1, RING + 1)},
        "replayed_rows_processed_total": int(replayed_processed),
        "correction_cost_applicable": False,
        "correction_cost_mean_ms": None,
        "correction_cost_p50_ms": None,
    })
    return {"summary": summary, "latency_samples": np.asarray(lat, dtype=np.float64),
            "first256": np.asarray(logits_rows, dtype=np.float32),
            "replayed_rows_timed": rc}


def correction_cost_from_samples(full_samples, noarr_samples):
    f = np.asarray(full_samples, dtype=np.float64) * 1000.0
    n = np.asarray(noarr_samples, dtype=np.float64) * 1000.0
    if f.shape != n.shape:
        raise ValueError("full/noarrival latency sample length mismatch")
    paired = f - n
    return {
        "correction_cost_mean_ms": float(np.mean(f) - np.mean(n)),
        "correction_cost_p50_ms": float(np.percentile(f, 50, method="linear")
                                        - np.percentile(n, 50, method="linear")),
        "correction_cost_paired_mean_ms": float(np.mean(paired)),
        "correction_cost_paired_p50_ms": float(np.percentile(paired, 50, method="linear")),
        "online_mean_ms": float(np.mean(f)),
        "noarrival_mean_ms": float(np.mean(n)),
        "online_p50_ms": float(np.percentile(f, 50, method="linear")),
        "noarrival_p50_ms": float(np.percentile(n, 50, method="linear")),
    }


def vectorized_first256(arm, model, inertial_np, visual_np, delays, device):
    inert_t = torch.as_tensor(np.ascontiguousarray(inertial_np[:256]), dtype=torch.float32, device=device)
    vis_t = torch.as_tensor(np.ascontiguousarray(visual_np[:256]), dtype=torch.float32, device=device)
    d = delays[:256]
    with torch.no_grad():
        if arm in ("M4", "R3"):
            lg = arrival_stream_forward(model, inert_t, vis_t, d, chunk_size=128)["logits"]
        else:
            lg = correctable_stream_forward(
                model.core,
                lambda a, b: model.inertial_proj(inert_t[a:b]),
                lambda origins: model.visual_proj(
                    vis_t[torch.as_tensor(np.asarray(origins, dtype=np.int64), dtype=torch.long, device=device)]),
                d, chunk_size=128, transport=True, detach_across_chunks=False)["logits"]
    return lg.detach().cpu().numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotation", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--warmup", type=int, default=64)
    ap.add_argument("--timed", type=int, default=1024)
    args = ap.parse_args()
    verify_protocol(); verify_old_protocol()
    torch.set_num_threads(4); set_determinism()
    if args.rotation not in (0, 1, 2, 3) or args.seed not in SEEDS:
        raise SystemExit("invalid rotation/seed")
    device = torch.device(args.device if (torch.cuda.is_available() or args.device == "cpu") else "cpu")
    repo = WearDevRepository()
    rot = rotation_splits(args.rotation)
    eval_ids = sorted(rot["evaluation"], key=pnum)
    rep = eval_ids[0]
    models = {}
    models["M4"] = load_old_checkpoint(4, args.rotation, args.seed, device=device)[0]
    models["M5"] = load_old_checkpoint(5, args.rotation, args.seed, device=device)[0]
    models["R2"] = load_new_checkpoint("R2", args.rotation, args.seed, device=device)[0]
    models["R3"] = load_new_checkpoint("R3", args.rotation, args.seed, device=device)[0]
    for m in models.values():
        m.eval()
    raw = load_labels_and_features(args.rotation, rep, repo)
    inertial_np = np.asarray(raw["inertial"], dtype=np.float32)
    visual_np = np.asarray(raw["visual"], dtype=np.float32)
    T = int(raw["T"])
    out_dir = os.path.join(PRIVATE_ROOT, "benchmark", f"rotation{args.rotation}", f"seed{args.seed}")
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "benchmark.json")
    npz_path = os.path.join(out_dir, "latency_samples.npz")
    if os.path.isfile(json_path) and os.path.isfile(npz_path) and not args.overwrite:
        print(f"ASY1R_BENCH_SKIP rot={args.rotation} seed={args.seed}", flush=True)
        return
    result = {
        "schema": "cmj-pbasy1r-benchmark-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": PROTOCOL_SHA256,
        "rotation": int(args.rotation), "seed": int(args.seed),
        "representative_participant_count": 1,
        "hardware": {"device": str(device),
                     "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
        "warmup_updates": int(args.warmup), "timed_updates": int(args.timed),
        "arms": {}, "optimized_replay": {},
    }
    samples = {}
    t_all = time.perf_counter()
    for regime in REGIME_NAMES:
        delays = evaluation_delay_trace(regime, args.rotation, rep, T)
        arr_by_t = _arrivals_by_t(delays, T)
        result["arms"][regime] = {}
        result["optimized_replay"][regime] = {}
        # Vectorized references for first 256 rows per model family.
        ref = {}
        for arm in ("M4", "R3"):
            ref[arm] = vectorized_first256(arm, models[arm], inertial_np, visual_np, delays, device)
        for base in ("M5", "R2"):
            ref[base] = vectorized_first256(base, models[base], inertial_np, visual_np, delays, device)
        online_first = {}
        for arm in ARMS_BENCH:
            if arm in ("M4", "R3"):
                r = run_arrival_bench(arm, models[arm], inertial_np, visual_np, delays, device,
                                      warmup=args.warmup, timed=args.timed, arr_by_t=arr_by_t)
                first = r["first256"]
                comp = _compare(first, ref[arm])
                if comp["violations"] > 0:
                    raise RuntimeError(f"stream parity failed {arm} {regime}: {comp}")
                summ = r["summary"]
                summ["stream_vs_vectorized_first256_max_abs"] = comp["max_abs"]
                summ["stream_vs_vectorized_first256_violations"] = comp["violations"]
            elif arm in ("M5", "R2"):
                r = run_online_correctable_bench(arm, models[arm], inertial_np, visual_np, delays, device,
                                                 warmup=args.warmup, timed=args.timed, arr_by_t=arr_by_t)
                first = r["first256"]
                online_first[arm] = first
                comp = _compare(first, ref[arm])
                if comp["violations"] > 0:
                    raise RuntimeError(f"stream parity failed {arm} {regime}: {comp}")
                summ = r["summary"]
                summ["stream_vs_vectorized_first256_max_abs"] = comp["max_abs"]
                summ["stream_vs_vectorized_first256_violations"] = comp["violations"]
                # matched no-arrival pass for correction cost
                na = run_noarrival_correctable_bench(arm, models[arm], inertial_np, device,
                                                     warmup=args.warmup, timed=args.timed)
                cc = correction_cost_from_samples(r["latency_samples"], na["latency_samples"])
                summ.update(cc)
                summ.update({
                    "correction_cost_applicable": True,
                    "noarrival_mean_ms": na["mean_ms"], "noarrival_p50_ms": na["p50_ms"],
                    "noarrival_p95_ms": na["p95_ms"], "noarrival_p99_ms": na["p99_ms"],
                    "noarrival_throughput_updates_per_sec": na["throughput_updates_per_sec"],
                    "noarrival_peak_cuda_allocated_bytes": na["peak_cuda_allocated_bytes"],
                })
                samples[f"{regime}__{arm}__noarrival"] = na["latency_samples"]
            else:
                base = "M5" if arm == "bounded_M5" else "R2"
                r = run_bounded_bench(arm, models[base], inertial_np, visual_np, delays, device,
                                      warmup=args.warmup, timed=args.timed, arr_by_t=arr_by_t)
                first = r["first256"]
                comp = _compare(first, ref[base])
                if comp["violations"] > 0:
                    raise RuntimeError(f"bounded replay parity failed {arm} {regime}: {comp}")
                comp_on = _compare(first, online_first[base])
                if comp_on["violations"] > 0:
                    raise RuntimeError(f"bounded vs online stream parity failed {arm} {regime}: {comp_on}")
                summ = r["summary"]
                summ["stream_vs_vectorized_first256_max_abs"] = comp["max_abs"]
                summ["stream_vs_vectorized_first256_violations"] = comp["violations"]
                summ["bounded_vs_online_stream_first256_max_abs"] = comp_on["max_abs"]
                summ["bounded_vs_online_stream_first256_violations"] = comp_on["violations"]
                samples[f"{regime}__{arm}__replayed_rows"] = r["replayed_rows_timed"]
                on_mean = float(result["arms"][regime][base]["mean_ms"])
                on_thr = float(result["arms"][regime][base]["throughput_updates_per_sec"])
                summ["bounded_vs_online_latency_ratio"] = float(summ["mean_ms"] / max(on_mean, 1e-12))
                summ["bounded_vs_online_throughput_ratio"] = float(summ["throughput_updates_per_sec"] / max(on_thr, 1e-12))
                summ["bounded_mean_ms"] = float(summ["mean_ms"])
                result["optimized_replay"][regime][base] = {
                    "online_mean_ms": on_mean,
                    "bounded_mean_ms": float(summ["mean_ms"]),
                    "latency_ratio_bounded_over_online": float(summ["mean_ms"] / max(on_mean, 1e-12)),
                    "throughput_ratio_bounded_over_online": float(summ["throughput_updates_per_sec"] / max(on_thr, 1e-12)),
                    "replayed_rows_timed_total": int(summ["replayed_rows_timed_total"]),
                    "replayed_rows_timed_mean": float(summ["replayed_rows_timed_mean"]),
                    "replayed_rows_timed_max": int(summ["replayed_rows_timed_max"]),
                    "max_pending_cache_entries_observed": int(summ["max_pending_cache_entries_observed"]),
                    "cache_overhead_bytes_analytic": int(summ["cache_overhead_bytes_analytic"]),
                    "cache_overhead_bytes_measured": int(summ["cache_overhead_bytes_measured"]),
                    "no_full_prefix_only_speed_claim": True,
                }
            samples[f"{regime}__{arm}"] = r["latency_samples"]
            summ.pop("latency_samples_seconds", None)
            result["arms"][regime][arm] = summ
            print(f"ASY1R_BENCH rot={args.rotation} seed={args.seed} regime={regime} arm={arm} "
                  f"mean_ms={summ['mean_ms']:.4f} p95={summ['p95_ms']:.4f} "
                  f"parity={summ.get('stream_vs_vectorized_first256_max_abs', 0):.2e}", flush=True)
        del ref, online_first
    result["elapsed_seconds"] = float(time.perf_counter() - t_all)
    tmp = npz_path + ".tmp.npz"
    np.savez(tmp, **samples)
    os.replace(tmp, npz_path)
    result["latency_samples_path"] = npz_path
    result["latency_samples_sha256"] = sha256_file(npz_path)
    save_json_atomic(json_path, result)
    print(f"ASY1R_BENCH_DONE rot={args.rotation} seed={args.seed} elapsed={result['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
