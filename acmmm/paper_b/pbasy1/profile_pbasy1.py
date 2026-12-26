#!/usr/bin/env python3
"""PB-ASY1 representative GPU profile before full training/eval/benchmark."""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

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
    HIDDEN, PRIVATE_ROOT, PROTOCOL_SHA256, REGIME_NAMES, SEEDS,
    evaluation_delay_trace, load_labels_and_features, pnum, rotation_splits,
    save_json_atomic, set_determinism, verify_protocol,
)
from pbn3b_data import WearDevRepository  # noqa: E402
from pbasy1_core import (  # noqa: E402
    build_model, load_training_participants, train_one_model,
)
from pbasy1_infer import infer_trajectory  # noqa: E402
from benchmark_pbasy1 import benchmark_method  # noqa: E402


def main():
    verify_protocol()
    torch.set_num_threads(4); set_determinism()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise SystemExit("profile requires GPU")
    repo = WearDevRepository()
    t_all = time.perf_counter()
    # ---- Training one-epoch profile for each method on rotation0 seed42 full backbone_train set.
    data = load_training_participants(0, repo, device)
    train_epoch = {}
    for method in (1, 2, 3, 4, 5):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        meta = train_one_model(method, 0, 42, data, epochs=1, chunk_size=128, device=device, verbose=False)
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        train_epoch[str(method)] = {"wall_seconds_one_epoch_8_participants": float(wall),
                                    "updates_one_epoch": int(meta["updates"]),
                                    "parameter_count": int(meta["parameter_count"])}
        print(f"PROFILE_TRAIN method={method} wall={wall:.2f}s updates={meta['updates']}", flush=True)
    # Conservative projection: max participant scale 9/8, 400 epochs per method (4 rot*5 seeds*20 epochs)
    train_proj_s = 0.0
    for m, rec in train_epoch.items():
        train_proj_s += rec["wall_seconds_one_epoch_8_participants"] * (9.0 / 8.0) * 400.0
    # ---- Evaluation profile on representative participant/regime.
    rot = rotation_splits(0); rep = sorted(rot["evaluation"], key=pnum)[0]
    raw = load_labels_and_features(0, rep, repo)
    inert = torch.as_tensor(raw["inertial"], dtype=torch.float32, device=device)
    vis = torch.as_tensor(raw["visual"], dtype=torch.float32, device=device)
    T = int(raw["T"])
    delays = evaluation_delay_trace("fixed4", 0, rep, T)
    models = {}
    for m in (1, 2, 3, 4, 5):
        mod = build_model(m).to(device); mod.eval(); models[m] = mod
    models[6] = models[5]
    eval_arm_s = {}
    with torch.no_grad():
        for method in range(1, 8):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            _ = infer_trajectory(method, models[5], models, inert, vis, delays)
            torch.cuda.synchronize()
            eval_arm_s[str(method)] = float(time.perf_counter() - t0)
    sum_eval_arm = sum(eval_arm_s.values())
    # Project: 17 unique eval participants*5 seeds*7 regimes = 595 trajectories times arms sum; scale sequence length conservative 7000/5554
    eval_proj_s = sum_eval_arm * 595.0 * (7000.0 / float(T))
    # ---- Benchmark profile (short timed window all methods on one regime).
    b_times = {}
    for method in range(1, 7):
        t0 = time.perf_counter()
        res, _ = benchmark_method(method, models, np.asarray(raw["inertial"], dtype=np.float32),
                                  np.asarray(raw["visual"], dtype=np.float32), delays, None,
                                  device, warmup=8, timed=24)
        b_times[str(method)] = {"mean_ms_per_update_profile": float(res["mean_ms"]),
                                "timed_updates": 24}
        print(f"PROFILE_BENCH method={method} mean_ms={res['mean_ms']:.4f}", flush=True)
    mean_update_s = float(np.mean([v["mean_ms_per_update_profile"] * 1e-3 for v in b_times.values()]))
    # Full benchmark: 20 rot/seed * 7 regimes * 6 methods * (1024 timed+64 warmup) updates
    bench_proj_s = mean_update_s * 20 * 7 * 6 * (1024 + 64)
    # replay reference profile: 64 deadlines per regime * 20*7=140 regimes; conservative 10ms per deadline upper estimate from one call
    # measure one literal replay call at deadline127
    from benchmark_pbasy1 import literal_replay_deadline
    with torch.no_grad():
        t0 = time.perf_counter(); _ = literal_replay_deadline(models[5], np.asarray(raw["inertial"], dtype=np.float32),
                                                             np.asarray(raw["visual"], dtype=np.float32), delays, 127, device)
        torch.cuda.synchronize(); replay_one = time.perf_counter() - t0
    replay_proj_s = replay_one * 64 * 20 * 7
    receipt = {
        "schema": "cmj-pbasy-profile-receipt-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": PROTOCOL_SHA256,
        "device": str(device), "cuda_device_name": torch.cuda.get_device_name(0),
        "peak_cuda_allocated_bytes_profile": int(torch.cuda.max_memory_allocated()),
        "training_one_epoch_rotation0_seed42": train_epoch,
        "training_projected_gpu_seconds_conservative": float(train_proj_s),
        "training_projected_gpu_hours_conservative": float(train_proj_s / 3600.0),
        "evaluation_representative_arm_seconds": eval_arm_s,
        "evaluation_projected_gpu_seconds_conservative": float(eval_proj_s),
        "evaluation_projected_gpu_hours_conservative": float(eval_proj_s / 3600.0),
        "benchmark_profile_method_mean_ms": b_times,
        "benchmark_projected_gpu_seconds_conservative": float(bench_proj_s),
        "benchmark_projected_gpu_hours_conservative": float(bench_proj_s / 3600.0),
        "literal_replay_deadline127_seconds": float(replay_one),
        "replay_benchmark_projected_gpu_seconds_conservative": float(replay_proj_s),
        "replay_benchmark_projected_gpu_hours_conservative": float(replay_proj_s / 3600.0),
        "total_conservative_gpu_hours_estimate": float((train_proj_s + eval_proj_s + bench_proj_s + replay_proj_s) / 3600.0),
        "limits": {"max_concurrent_a6000": 2, "total_gpu_hours": 10.0, "max_cpu_core_hours": 60.0,
                   "new_private_storage_bytes": 10000000000, "public_additions_bytes": 20000000,
                   "reference_source_bytes": 50000000},
        "projection_within_limits": bool((train_proj_s + eval_proj_s + bench_proj_s + replay_proj_s) / 3600.0 < 10.0),
        "notes": "Conservative projections from one-epoch/one-participant GPU profile; synthetic delivery delays distinguished from measured execution overhead. Full runs use Slurm max 2 concurrent A6000 with 5 seeds, 4 rotations, 7 regimes, 7 arms.",
        "elapsed_seconds_profile": float(time.perf_counter() - t_all),
    }
    out = os.path.join(PBL, "..", "pbasy", "CMJ_PBASY_PROFILE_RECEIPT.json")
    save_json_atomic(os.path.normpath(out), receipt)
    print("PBASY_PROFILE_DONE", json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
