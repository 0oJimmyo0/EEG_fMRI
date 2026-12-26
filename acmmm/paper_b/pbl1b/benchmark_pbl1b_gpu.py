#!/usr/bin/env python3
"""PB-L1 A6000 benchmark pass over completed production configs.

Re-measures controller latency/memory and diagnostic branch replay latency on
the actual A6000 for every rotation/seed/K/run, updating eval_results.json
without changing features, targets, models, actions or metrics.  Used when CPU
production artifacts were generated due A6000 QOS queue contention.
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
PBL1 = os.path.abspath(os.path.join(HERE, "..", "pbl1"))
for p in (HERE, PBL1):
    if p not in sys.path:
        sys.path.insert(0, p)

from pbl1_common import (  # noqa: E402
    KS, PRIVATE_ROOT, PROTOCOL_SHA256, SEEDS, diagnostic_branch_flops_per_row,
    get_ref_params, load_frozen, replay_participant, rotation_splits, verify_protocol,
)
from run_pbl1b import benchmark_run, save_json_atomic  # noqa: E402
from pbn3b_data import WearDevRepository  # noqa: E402


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rotation", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=-1)
    ap.add_argument("--K", type=int, default=0)
    args = ap.parse_args()
    verify_protocol()
    if not torch.cuda.is_available() and args.device == "cuda":
        raise SystemExit("A6000 benchmark requires CUDA device")
    device = torch.device(args.device)
    torch.use_deterministic_algorithms(True)
    repo = WearDevRepository()
    rots = [int(args.rotation)] if args.rotation >= 0 else list(range(4))
    seeds = [int(args.seed)] if args.seed >= 0 else list(SEEDS)
    Ks = [int(args.K)] if args.K else list(KS)
    for r in rots:
        for s in seeds:
            for K in Ks:
                d = os.path.join(PRIVATE_ROOT, "configs", f"rotation{r}", f"seed{s}", f"K{K}")
                ev_path = os.path.join(d, "eval_results.json")
                if not os.path.isfile(ev_path):
                    raise FileNotFoundError(ev_path)
                ev = json.load(open(ev_path, "r", encoding="utf-8"))
                eval_ids = list(ev["evaluation_participants"])
                replays = {}
                for p in eval_ids:
                    replays[p] = load_npz(os.path.join(d, f"replay_{p}.npz"))
                eval_X = {feat: np.concatenate([replays[p][f"features_{feat}"] for p in eval_ids], axis=0)
                          for feat in ("A", "B", "C")}
                eval_d = np.concatenate([replays[p]["feature_d"] for p in eval_ids], axis=0)
                eval_delta = np.concatenate([replays[p]["feature_delta"] for p in eval_ids], axis=0)
                n_rows = int(eval_d.shape[0])
                bundle = torch.load(os.path.join(d, "models_bundle.pt"), map_location="cpu", weights_only=False)
                tau = int(bundle["fixed_expiration_threshold"])
                # GPU branch replay timing over evaluation participants.
                model, _, _ = load_frozen(r, s, device)
                offset = int(ev["reference_offset"])
                br_sec = 0.0; ep_rows = 0
                for p in eval_ids:
                    rp = replay_participant(model, r, p, repo, K, offset, device, compute_features=False)
                    br_sec += float(rp["timing"]["periodic_seconds"]) + float(rp["timing"]["branch_seconds"])
                    ep_rows += int(rp["timing"]["episode_rows"])
                ev["eval_timing"]["diagnostic_branch_latency_ms_per_row_cpu_previous"] = ev["eval_timing"].get("diagnostic_branch_latency_ms_per_row")
                ev["eval_timing"]["diagnostic_branch_latency_ms_per_row"] = float(br_sec * 1000.0 / max(1, ep_rows))
                ev["eval_timing"]["diagnostic_branch_latency_device"] = "cuda_a6000"
                for rid, rec in ev["runs"].items():
                    arm = rec["arm"]
                    # Rebuild spec from existing rec/model bundle without production imports of internals.
                    model_run = bundle["models"].get(rid)
                    # benchmark_run expects spec dict with feature/model_type; use rec fields.
                    spec = {"feature": rec.get("feature"), "model_type": rec.get("model_type")}
                    bench = benchmark_run(rid, rid, arm, spec, model_run, tau, device,
                                          eval_X, eval_d, eval_delta, eval_X["B"], n_rows)
                    rec["benchmark"] = bench
                    rec["flops"] = {
                        "feature_extraction_flops_per_row": bench["feature_extraction_flops_per_row"],
                        "controller_inference_flops_per_row": bench["controller_inference_flops_per_row"],
                        "controller_total_flops_per_row": bench["controller_total_flops_per_row"],
                        "diagnostic_branch_flops_per_row": diagnostic_branch_flops_per_row(K),
                        "total_diagnostic_flops_per_row": int(bench["controller_total_flops_per_row"] +
                                                              diagnostic_branch_flops_per_row(K)),
                    }
                    rec["benchmark_pass"] = "a6000_gpu_benchmark_update"
                ev["a6000_benchmark_pass"] = {
                    "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(device),
                    "protocol_sha256": PROTOCOL_SHA256,
                    "note": "Controller latency/memory and diagnostic branch replay latency re-measured on A6000 over completed production artifacts; features/models/actions/metrics unchanged.",
                }
                save_json_atomic(ev_path, ev)
                print(f"PBL1_GPU_BENCH_DONE r{r} s{s} K{K} rows={n_rows} runs={len(ev['runs'])} branch_ms_per_row={ev['eval_timing']['diagnostic_branch_latency_ms_per_row']:.6f}", flush=True)


if __name__ == "__main__":
    main()
