#!/usr/bin/env python3
"""PB-ASY1R representative A6000 profile before full training/eval/benchmark."""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import json
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PB = os.path.abspath(os.path.join(HERE, ".."))
for rel in ("pbasy", "pbasy1"):
    p = os.path.abspath(os.path.join(PB, rel))
    if p not in sys.path:
        sys.path.insert(0, p)

from pbasy_common import (  # noqa: E402
    HIDDEN, PRIVATE_ROOT, SEEDS, REGIME_NAMES, evaluation_delay_trace,
    load_labels_and_features, pnum, rotation_splits, save_json_atomic,
    set_determinism,
)
from pbn3b_data import WearDevRepository  # noqa: E402
from pbasy1_core import (  # noqa: E402
    load_training_participants, load_checkpoint as old_load_checkpoint,
)
from pbasy1r_common import (  # noqa: E402
    NEW_ARMS, PROTOCOL_SHA256, verify_protocol,
)
from pbasy1r_core import infer_new_arm, train_new_arm  # noqa: E402
from pbasy1r_models import build_new_model  # noqa: E402
from pbasy1r_bounded_replay import (  # noqa: E402
    bounded_suffix_replay_trajectory, online_correctable_logits_reference,
)
from benchmark_pbasy1r import (  # noqa: E402
    _arrivals_by_t, run_arrival_bench, run_bounded_bench,
    run_noarrival_correctable_bench, run_online_correctable_bench,
)


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    torch.set_num_threads(4)
    verify_protocol()
    set_determinism()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise SystemExit("profile requires GPU")
    repo = WearDevRepository()
    t_all = time.perf_counter()
    # ---- one-epoch training profile per new arm (rotation0 seed42 full backbone set)
    data = load_training_participants(0, repo, device)
    train_epoch = {}
    meta_models = {}
    for arm in NEW_ARMS:
        torch.cuda.synchronize(); t0 = time.perf_counter()
        meta = train_new_arm(arm, 0, 42, data, epochs=1, chunk_size=128, device=device, verbose=False)
        torch.cuda.synchronize()
        wall = float(time.perf_counter() - t0)
        train_epoch[arm] = {"wall_seconds_one_epoch_8_participants": wall,
                            "updates_one_epoch": int(meta["updates"]),
                            "parameter_count": int(meta["parameter_count"]),
                            "epoch_loss_finite": bool(np.isfinite(meta["final_epoch_loss"]))}
        mod = build_new_model(arm); mod.load_state_dict(meta["state_dict"]); mod = mod.to(device).eval()
        meta_models[arm] = mod
        print(f"PROFILE_TRAIN arm={arm} wall={wall:.2f}s updates={meta['updates']} params={meta['parameter_count']}", flush=True)
    train_proj_s = float(sum(v["wall_seconds_one_epoch_8_participants"] * (9.0 / 8.0) * 400.0
                             for v in train_epoch.values()))
    # ---- evaluation profile on representative participant rotation0 (G0 lowest pnum)
    rot = rotation_splits(0)
    rep = sorted(rot["evaluation"], key=pnum)[0]
    raw = load_labels_and_features(0, rep, repo)
    inert = torch.as_tensor(raw["inertial"], dtype=torch.float32, device=device)
    vis = torch.as_tensor(raw["visual"], dtype=torch.float32, device=device)
    T = int(raw["T"])
    eval_arm_s = {}
    with torch.no_grad():
        for arm in NEW_ARMS:
            reg = "fixed0" if arm in ("R4", "R5", "R6") else "fixed4"
            delays = evaluation_delay_trace(reg, 0, rep, T)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            _ = infer_new_arm(arm, meta_models[arm], inert, vis, delays)
            torch.cuda.synchronize()
            eval_arm_s[arm] = float(time.perf_counter() - t0)
            print(f"PROFILE_EVAL arm={arm} regime={reg} wall={eval_arm_s[arm]:.3f}s", flush=True)
    scale_T = 8340.0 / float(T)
    eval_counts = {"R1": 595, "R2": 595, "R3": 595, "R4": 85, "R5": 85, "R6": 85}
    eval_proj_s = float(sum(eval_arm_s[a] * eval_counts[a] * scale_T for a in NEW_ARMS))
    # ---- benchmark profile (representative participant rotation0; fixed4; warmup8 timed24)
    old_m4 = old_load_checkpoint(4, 0, 42, device=device)[0]
    old_m5 = old_load_checkpoint(5, 0, 42, device=device)[0]
    models = {"M4": old_m4, "R3": meta_models["R3"], "M5": old_m5, "R2": meta_models["R2"],
              "bounded_M5": old_m5, "bounded_R2": meta_models["R2"]}
    inertial_np = np.asarray(raw["inertial"], dtype=np.float32)
    visual_np = np.asarray(raw["visual"], dtype=np.float32)
    delays = evaluation_delay_trace("fixed4", 0, rep, T)
    arr_by_t = _arrivals_by_t(delays, T)
    bench_times = {}
    for arm in ("M4", "R3", "M5", "R2", "bounded_M5", "bounded_R2"):
        if arm in ("M4", "R3"):
            r = run_arrival_bench(arm, models[arm], inertial_np, visual_np, delays, device,
                                  warmup=8, timed=24, arr_by_t=arr_by_t)
        elif arm in ("M5", "R2"):
            r = run_online_correctable_bench(arm, models[arm], inertial_np, visual_np, delays, device,
                                             warmup=8, timed=24, arr_by_t=arr_by_t)
        else:
            base = "M5" if arm == "bounded_M5" else "R2"
            r = run_bounded_bench(arm, models[base], inertial_np, visual_np, delays, device,
                                  warmup=8, timed=24, arr_by_t=arr_by_t)
        bench_times[arm] = {"mean_ms": float(r["summary"]["mean_ms"]),
                            "p95_ms": float(r["summary"]["p95_ms"])}
        print(f"PROFILE_BENCH arm={arm} mean_ms={r['summary']['mean_ms']:.4f}", flush=True)
    noarr_times = {}
    for arm in ("M5", "R2"):
        r = run_noarrival_correctable_bench(arm, models[arm], inertial_np, device, warmup=8, timed=24)
        noarr_times[arm] = {"mean_ms": float(r["mean_ms"])}
    # project full benchmark: 20 rot/seed * 7 regimes * 1088 updates per arm + no-arrival for M5/R2
    bench_proj_s = 0.0
    for arm, rec in bench_times.items():
        bench_proj_s += rec["mean_ms"] * 1e-3 * 1088.0 * 20 * 7
    for arm, rec in noarr_times.items():
        bench_proj_s += rec["mean_ms"] * 1e-3 * 1088.0 * 20 * 7
    bench_proj_s *= 1.25
    # ---- bounded replay full-trajectory GPU parity and timing profile
    par = {}
    for name, model in (("M5", old_m5), ("R2", meta_models["R2"])):
        with torch.no_grad():
            torch.cuda.synchronize(); t0 = time.perf_counter()
            ref = online_correctable_logits_reference(model, inert, vis, delays)
            torch.cuda.synchronize(); t_online = time.perf_counter() - t0
            torch.cuda.synchronize(); t0 = time.perf_counter()
            out = bounded_suffix_replay_trajectory(model, inert, vis, delays)
            torch.cuda.synchronize(); t_bounded = time.perf_counter() - t0
        d = np.abs(ref.detach().cpu().numpy().astype(np.float64)
                   - out["logits"].detach().cpu().numpy().astype(np.float64))
        tol = 1e-5 + 1e-4 * np.abs(ref.detach().cpu().numpy().astype(np.float64))
        par[name] = {"max_abs": float(d.max()), "violations": int(np.count_nonzero(d > tol)),
                     "online_seconds": float(t_online), "bounded_seconds": float(t_bounded),
                     "max_pending": int(out["ledger"]["max_pending_observed"])}
        print(f"PROFILE_PARITY {name} max_abs={par[name]['max_abs']:.2e} bounded_s={t_bounded:.3f}", flush=True)
        if par[name]["violations"] > 0:
            raise RuntimeError(f"bounded parity profile failed {name}")
    # ---- independent checker projection: 1040 trajectories reconstruction + 280 full bounded replay + literal samples
    avg_traj_s = float(np.mean(list(eval_arm_s.values())))
    checker_proj_s = float(1040.0 * avg_traj_s * 3.0 + 280.0 * max(par["M5"]["bounded_seconds"], par["R2"]["bounded_seconds"]) * 2.0 + 900.0)
    # 900s conservatively covers gradients/checkpoint hashes/metric/bootstrap/benchmark recompute CPU+GPU work
    total_gpu_s = train_proj_s + eval_proj_s + bench_proj_s + checker_proj_s
    receipt = {
        "schema": "cmj-pbasy1r-profile-receipt-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": PROTOCOL_SHA256,
        "device": str(device), "cuda_device_name": torch.cuda.get_device_name(0),
        "peak_cuda_allocated_bytes_profile": int(torch.cuda.max_memory_allocated()),
        "training_one_epoch_rotation0_seed42": train_epoch,
        "training_projected_gpu_seconds_conservative": train_proj_s,
        "training_projected_gpu_hours_conservative": train_proj_s / 3600.0,
        "evaluation_representative_arm_seconds": eval_arm_s,
        "evaluation_projection_counts": eval_counts,
        "evaluation_length_scale": scale_T,
        "evaluation_projected_gpu_seconds_conservative": eval_proj_s,
        "evaluation_projected_gpu_hours_conservative": eval_proj_s / 3600.0,
        "benchmark_profile_mean_ms": bench_times,
        "benchmark_profile_noarrival_mean_ms": noarr_times,
        "benchmark_projected_gpu_seconds_conservative": bench_proj_s,
        "benchmark_projected_gpu_hours_conservative": bench_proj_s / 3600.0,
        "bounded_replay_parity_profile": par,
        "independent_checker_projected_gpu_seconds_conservative": checker_proj_s,
        "independent_checker_projected_gpu_hours_conservative": checker_proj_s / 3600.0,
        "total_conservative_gpu_hours_estimate": total_gpu_s / 3600.0,
        "limits": {"max_concurrent_a6000": 2, "max_gpu_hours": 5.0,
                   "max_cpu_core_hours": 40.0, "max_new_private_storage_bytes": 6000000000,
                   "max_public_additions_bytes": 15000000, "max_download_bytes": 0,
                   "max_reference_source_bytes": 0},
        "projection_within_limits": bool(total_gpu_s / 3600.0 < 5.0),
        "notes": "Conservative single-participant A6000 projections; synthetic delivery delays distinguished from measured execution overhead. Bounded-suffix replay parity vs online checked on GPU full representative trajectory.",
        "elapsed_seconds_profile": float(time.perf_counter() - t_all),
    }
    save_json_atomic(os.path.join(HERE, "CMJ_PBASY1R_PROFILE_RECEIPT.json"), receipt)
    print("PBASY1R_PROFILE_DONE", json.dumps({k: receipt[k] for k in
          ("total_conservative_gpu_hours_estimate", "projection_within_limits",
           "elapsed_seconds_profile")}), flush=True)


if __name__ == "__main__":
    main()
