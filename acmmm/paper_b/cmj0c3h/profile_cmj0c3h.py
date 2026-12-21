#!/usr/bin/env python3
"""CMJ-0C3-H-E synthetic CPU/storage workload profile (no real data/labels)."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
CAP_CPU_HOURS = 0.25
CAP_STORAGE_BYTES = 1000000000
CAP_PUBLIC_BYTES = 2000000
N = 18242
NPART = 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(_HERE / "CMJ_0C3H_WORKLOAD_PROFILE_V2.json"))
    ap.add_argument("--preserved-private-bytes", type=int, default=0,
                    help="Existing preserved private bytes (e.g., failed parity artifacts) counted cumulatively.")
    ap.add_argument("--preserved-public-bytes", type=int, default=0,
                    help="Existing preserved public CMJ-0C3-H-E artifact bytes counted cumulatively.")
    ap.add_argument("--prior-cpu-core-hours", type=float, default=0.0,
                    help="Prior conservative CPU core-hours for this stage (including failed attempts).")
    args = ap.parse_args()
    cpu0 = time.process_time(); wall0 = time.perf_counter()
    torch.set_num_threads(1)
    batch_size = 4096
    n_batches = math.ceil(N / batch_size)
    # 1) Synthetic action-logit batch profile matching production shapes (random weights). No real data.
    rng = torch.Generator().manual_seed(1234)
    obs = torch.randn((batch_size, 4, 128), generator=rng)
    gate_w = [(torch.randn((128, 32), generator=rng), torch.randn((32,), generator=rng), torch.randn((32, 1), generator=rng)) for _ in range(4)]
    cls_w = torch.randn((128, 5), generator=rng); cls_b = torch.randn((5,), generator=rng)
    ridge = [(torch.randn((384, 128), generator=rng), torch.randn((128,), generator=rng), torch.randn((384,), generator=rng),
              torch.randn((384,), generator=rng), torch.randn((128,), generator=rng), torch.randn((128,), generator=rng)) for _ in range(4)]

    def gate_scores(x):
        cols = []
        for mi, (w0, b0, w2) in enumerate(gate_w):
            h = torch.tanh(x[:, mi, :] @ w0 + b0)
            cols.append((h @ w2)[:, 0])
        return torch.stack(cols, dim=1)

    def full_logits(x, gs):
        w = torch.softmax(gs, dim=1)
        fused = sum(w[:, i:i + 1] * x[:, i, :] for i in range(4))
        return fused @ cls_w + cls_b

    t0 = time.process_time()
    with torch.no_grad():
        gs = gate_scores(obs)
        _ = full_logits(obs, gs)
        for mi in range(4):
            keep = [i for i in range(4) if i != mi]
            w = torch.softmax(gs[:, keep], dim=1)
            fused = sum(w[:, k:k + 1] * obs[:, keep[k], :] for k in range(3))
            _ = fused @ cls_w + cls_b
            other = [j for j in range(4) if j != mi]
            ctx = obs[:, other, :].reshape(batch_size, 384)
            xs = (ctx - ridge[mi][2][None, :]) / (ridge[mi][3][None, :] + 1e-8)
            pred = (xs @ ridge[mi][0] + ridge[mi][1]) * ridge[mi][5][None, :] + ridge[mi][4][None, :]
            for alpha in (0.25, 0.5, 0.75):
                z = (1 - alpha) * obs[:, mi, :] + alpha * pred
                o2 = obs.clone(); o2[:, mi, :] = z
                gs2 = gs.clone(); gs2[:, mi] = (torch.tanh(z @ gate_w[mi][0] + gate_w[mi][1]) @ gate_w[mi][2])[:, 0]
                _ = full_logits(o2, gs2)
            o2 = obs.clone(); o2[:, mi, :] = pred
            gs2 = gs.clone(); gs2[:, mi] = (torch.tanh(pred @ gate_w[mi][0] + gate_w[mi][1]) @ gate_w[mi][2])[:, 0]
            _ = full_logits(o2, gs2)
            zmean = torch.randn((128,), generator=rng)[None, :].expand(batch_size, 128)
            o2 = obs.clone(); o2[:, mi, :] = zmean
            gs2 = gs.clone(); gs2[:, mi] = (torch.tanh(zmean @ gate_w[mi][0] + gate_w[mi][1]) @ gate_w[mi][2])[:, 0]
            _ = full_logits(o2, gs2)
    t_action_batch = time.process_time() - t0
    action_compute_cpu = t_action_batch * n_batches * 9 * 3 * 1.25  # 25% overhead for validation/parity/save

    # 2) Synthetic analyzer profile including metrics, pointwise CE, cross-fitting, selection-recomputed bootstrap.
    t0 = time.process_time()
    y = np.random.default_rng(2).integers(0, 5, size=N)
    F = np.random.default_rng(3).random((21, 9, 3, NPART)).astype(np.float64)
    CEmat = np.random.default_rng(4).random((21, 9, 3, NPART)).astype(np.float64)
    ce_ep = np.random.default_rng(5).random((21, N), dtype=np.float32)
    # Time pointwise CE argmin/gather for one stream/seed-like operation (21,N).
    t0 = time.process_time()
    a_sel = np.argmin(ce_ep, axis=0)
    _ = np.min(ce_ep, axis=0)
    t_pointwise_one = time.process_time() - t0
    # Time participant metric loop proxy (one participant, representative length ~912) scaled to all action/stream/seed/participants.
    t0 = time.process_time()
    yp = y[:912]; pp = np.random.default_rng(6).integers(0, 5, size=912)
    counts = np.bincount(yp * 5 + pp, minlength=25).reshape(5, 5)
    _ = float(counts.trace())
    t_metric_one = max(time.process_time() - t0, 1e-5)
    # Time cross-fitting selection proxy for one stream/seed over 20 folds.
    t0 = time.process_time()
    for p in range(20):
        mask = np.ones(20, bool); mask[p] = False
        _ = int(np.argmax(F[:, 0, 0, mask].mean(axis=1)))
    t_cf_one = time.process_time() - t0
    # Time full selection-recomputed bootstrap matrix operation for all 9 streams (10k x 21 x 3).
    idx = np.random.Generator(np.random.PCG64(2030)).integers(0, 20, size=(10000, 20))
    counts_b = np.zeros((10000, 20), dtype=np.float64)
    np.add.at(counts_b, (np.repeat(np.arange(10000), 20), idx.reshape(-1)), 1.0)
    t0 = time.process_time()
    for sti in range(9):
        Fs = F[:, sti, :, :]
        M = (counts_b @ Fs.reshape(63, 20).T / 20.0).reshape(10000, 21, 3)
        _ = np.argmax(M, axis=1)
        _ = np.max(M, axis=1)
        _ = counts_b @ np.random.default_rng(7).random((20, 3))
    t_selrecomp = time.process_time() - t0
    analyzer_proxy = (t_pointwise_one * 27) + (t_metric_one * 25 * 9 * 3 * 20 * 2.0) + (t_cf_one * 9 * 3 * 2.0) + t_selrecomp
    analyzer_est = max(analyzer_proxy * 1.5, 5.0)
    # 3) Independent replay estimate: independent action recomputation + metrics/oracles/bootstrap ~ analyzer + action.
    replay_est = action_compute_cpu + analyzer_est * 0.9
    # 4) Hashing/provenance overhead estimate from SHA-256 throughput on 64 MB in-memory buffer.
    buf = b"\0" * (64 * 1024 * 1024)
    t0 = time.process_time(); hashlib.sha256(buf).hexdigest(); hash_rate = (64 * 1024 * 1024) / max(time.process_time() - t0, 1e-6)
    hash_est = (1.5e9 / hash_rate) if hash_rate > 0 else 5.0
    projected_cpu_seconds = action_compute_cpu + analyzer_est + replay_est + hash_est + 10.0
    projected_cpu_hours_new = projected_cpu_seconds / 3600.0
    projected_cpu_hours_cumulative = float(args.prior_cpu_core_hours) + projected_cpu_hours_new
    action_logits_bytes = 25 * 9 * 3 * N * 5 * 4
    projected_private_new = action_logits_bytes + 25_000_000
    projected_private_cumulative = int(args.preserved_private_bytes) + projected_private_new
    # Public aggregate projection is the total stage allowance (1.5 MB) including preserved public artifacts.
    projected_public_cumulative = max(1_500_000, int(args.preserved_public_bytes))
    caps = {"gpu_hours": 0.0, "cpu_core_hours": CAP_CPU_HOURS, "private_storage_bytes": CAP_STORAGE_BYTES,
            "public_aggregate_bytes": CAP_PUBLIC_BYTES, "new_dataset_acquisition_bytes": 0}
    projected = {"gpu_hours": 0.0, "cpu_core_hours": projected_cpu_hours_cumulative,
                 "private_storage_bytes": projected_private_cumulative,
                 "public_aggregate_bytes": projected_public_cumulative,
                 "new_dataset_acquisition_bytes": 0,
                 "max_concurrent_cpu_processes": 1,
                 "new_workload_cpu_core_hours": projected_cpu_hours_new,
                 "new_workload_private_storage_bytes": projected_private_new,
                 "preserved_private_bytes": int(args.preserved_private_bytes),
                 "preserved_public_bytes": int(args.preserved_public_bytes),
                 "prior_cpu_core_hours": float(args.prior_cpu_core_hours)}
    fractions = {
        "gpu_hours": 0.0,
        "cpu_core_hours": projected_cpu_hours_cumulative / CAP_CPU_HOURS,
        "private_storage_bytes": projected_private_cumulative / CAP_STORAGE_BYTES,
        "public_aggregate_bytes": projected_public_cumulative / CAP_PUBLIC_BYTES,
    }
    within = all(v <= 0.8 for v in fractions.values()) and projected["gpu_hours"] == 0.0 and projected["new_dataset_acquisition_bytes"] == 0
    receipt = {
        "schema": "cmj0c3h-workload-profile-v2",
        "status": "PROFILE_VERIFIED_WITHIN_80PCT_CAPS" if within else "STOP_PROJECTED_USAGE_EXCEEDS_80PCT_CAPS",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "profile_scope": "synthetic tensors only; no real data or labels read; complete workload projection including action logits, cross-fitting, selection-recomputed bootstrap, independent replay and provenance hashing; cumulative caps include prior failed attempts and preserved failed artifacts under the approved storage amendment (private cap 1,000,000,000 B; 80% threshold 800,000,000 B)",
        "caps": caps,
        "projected": projected,
        "projected_fraction_of_caps": fractions,
        "within_80pct_caps": bool(within),
        "measured_components": {
            "action_batch_seconds": t_action_batch,
            "action_batches_per_stream_seed": n_batches,
            "pointwise_ce_21xN_seconds_one_stream_seed": t_pointwise_one,
            "participant_metric_proxy_seconds": t_metric_one,
            "crossfit_selection_proxy_seconds_one_stream_seed": t_cf_one,
            "selection_recomputed_bootstrap_9streams_seconds": t_selrecomp,
            "sha256_bytes_per_second": hash_rate,
        },
        "projected_components_seconds": {
            "action_logit_compute_with_parity_and_save": action_compute_cpu,
            "analyzer_including_oracles_crossfit_bootstrap": analyzer_est,
            "independent_replay": replay_est,
            "provenance_hashing": hash_est,
            "fixed_overhead": 10.0,
            "total_new_workload": projected_cpu_seconds,
            "prior_cpu_core_hours": float(args.prior_cpu_core_hours),
            "cumulative_total_seconds": projected_cpu_hours_cumulative * 3600.0,
        },
        "projected_storage_components_bytes": {
            "action_logits_float32_25x9x3x18242x5": action_logits_bytes,
            "metadata_results_private_allowance": 25_000_000,
            "new_workload_private_total": projected_private_new,
            "preserved_private_bytes": int(args.preserved_private_bytes),
            "cumulative_private_total": projected_private_cumulative,
            "public_aggregate_projection_total": projected_public_cumulative,
            "preserved_public_bytes": int(args.preserved_public_bytes),
        },
        "profile_script_cpu_core_hours": (time.process_time() - cpu0) / 3600.0,
        "profile_script_wall_seconds": time.perf_counter() - wall0,
        "stop_rule": "Stop if projected cumulative usage exceeds 80% of any cap (CPU >0.20 core-h, private storage >800,000,000 B, public >1.6 MB, GPU >0); no silent coverage reductions; preserve failed receipts and artifacts.",
    }
    Path(args.out).write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"status": receipt["status"], "projected_cpu_core_hours": projected_cpu_hours_cumulative,
                      "projected_cpu_fraction": fractions["cpu_core_hours"],
                      "projected_storage_fraction": fractions["private_storage_bytes"],
                      "within_80pct_caps": within}, indent=2))
    if not within:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
