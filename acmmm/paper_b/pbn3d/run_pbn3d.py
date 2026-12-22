#!/usr/bin/env python3
"""PB-N3D evaluate matched-budget baselines for one rotation/seed on 1 GPU."""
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
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from pbn3d_baselines import (  # noqa: E402
    PBN3D_PRIV, ParticipantSlice, compute_thresholds_and_offsets, load_frozen_model,
    run_entropy_heuristic, run_fixed_periodic, run_signal_heuristic,
)
from pbn3b_data import CAMPAIGN_SPEC, WearDevRepository, rotations, sha256_file  # noqa: E402
from pbn3c_data import PBN3C_PRIV  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotation", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch.use_deterministic_algorithms(True)
    dev = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model, ckpt, ckpt_path = load_frozen_model(args.rotation, args.seed, device=dev)
    repo = WearDevRepository()
    rot = rotations()[args.rotation]
    policy_slices = {p: ParticipantSlice(args.rotation, p, repo) for p in rot["policy_fit"]}
    eval_slices = {p: ParticipantSlice(args.rotation, p, repo) for p in rot["evaluation"]}
    result = {
        "schema": "cmj-pbn3d-private-eval-v1", "rotation": args.rotation, "seed": args.seed,
        "checkpoint_sha256": sha256_file(ckpt_path),
        "campaign_spec_sha256": sha256_file(CAMPAIGN_SPEC),
        "evaluation_group": rot["evaluation"], "policy_fit_group": rot["policy_fit"],
        "budgets": {},
    }
    t0 = time.time()
    for K in (2, 3, 5, 10):
        k0 = time.time()
        params = compute_thresholds_and_offsets(model, args.rotation, args.seed, K, repo, policy_slices)
        arms = {}
        # Fixed periodic offsets evaluated on evaluation group only.
        for off in range(K):
            mets = {p: run_fixed_periodic(model, eval_slices[p], K, off) for p in rot["evaluation"]}
            arms[f"fixed_periodic_offset_{off}"] = mets
        # Optimized periodic reference offset frozen from policy-fit selection.
        ref_off = params["reference_offset"]
        arms["optimized_periodic_offset"] = {p: run_fixed_periodic(model, eval_slices[p], K, ref_off) for p in rot["evaluation"]}
        # Uniform random offset: 10 deterministic global-offset replicates.
        for rep, off in enumerate(params["uniform_random_offsets_10_replicates"]):
            arms[f"uniform_random_offset_rep{rep:02d}"] = {p: run_fixed_periodic(model, eval_slices[p], K, off) for p in rot["evaluation"]}
        # Sequential heuristics using policy-fit thresholds only.
        arms["signal_change_heuristic"] = {p: run_signal_heuristic(model, eval_slices[p], K, params["signal_threshold_policyfit_q75"]) for p in rot["evaluation"]}
        arms["entropy_heuristic"] = {p: run_entropy_heuristic(model, eval_slices[p], K, params["entropy_threshold_policyfit_q75"], dev) for p in rot["evaluation"]}
        result["budgets"][str(K)] = {
            "reference_params": params,
            "arms": arms,
            "elapsed_seconds": time.time() - k0,
        }
        print(f"K={K} ref_off={ref_off} arms={len(arms)} elapsed={time.time()-k0:.1f}s", flush=True)
    result["elapsed_seconds_total"] = time.time() - t0
    out_dir = os.path.join(PBN3D_PRIV, "metrics")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"baselines_rotation{args.rotation}_seed{args.seed}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2); f.write("\n")
    print("SAVED", out_path, "elapsed", result["elapsed_seconds_total"], flush=True)


if __name__ == "__main__":
    main()
