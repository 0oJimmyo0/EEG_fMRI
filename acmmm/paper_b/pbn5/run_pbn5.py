#!/usr/bin/env python3
"""PB-N5 run ablations A1/A2/A3/A5/A6 for one rotation/seed on 1 GPU (A4 reuses PB-N4 results)."""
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
from pbn5_ablations import (  # noqa: E402
    PBN5_PRIV, collect_deployed_policy_history_examples, run_delayed_periodic, run_delayed_policy,
)
from pbn4_core import (  # noqa: E402
    PBN4_PRIV, PolicyRunner, build_reference_history, collect_reference_policy_data,
    fit_policy_B, flatten_records, get_ref_params, load_frozen_model, load_policy,
    replay_closed_loop, replay_history_optimistic, save_policy, sha256_file,
)
from pbn3b_data import CAMPAIGN_SPEC, WearDevRepository, participant_num, rotations  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotation", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch.use_deterministic_algorithms(True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    dev = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model, ckpt, ckpt_path = load_frozen_model(args.rotation, args.seed, device=dev)
    repo = WearDevRepository()
    rot = rotations()[args.rotation]
    out_dir = os.path.join(PBN5_PRIV, "metrics")
    os.makedirs(out_dir, exist_ok=True)
    pol_root = os.path.join(PBN5_PRIV, "policies", f"rotation{args.rotation}", f"seed{args.seed}")
    result = {
        "schema": "cmj-pbn5-private-ablations-v1", "rotation": args.rotation, "seed": args.seed,
        "checkpoint_sha256": sha256_file(ckpt_path), "campaign_spec_sha256": sha256_file(CAMPAIGN_SPEC),
        "evaluation_group": rot["evaluation"], "policy_fit_group": rot["policy_fit"], "budgets": {},
    }
    t0 = time.time()
    for K in (2, 3, 5, 10):
        k0 = time.time()
        rp = get_ref_params(args.rotation, args.seed, K)
        r = int(rp["reference_offset"])
        records = collect_reference_policy_data(model, args.rotation, K, r, rot["policy_fit"], repo)
        base_pre, delta = flatten_records(records)
        # A3 permuted within-participant block utility vectors preserving K-vector structure.
        perm_deltas = []
        for rec in records:
            pid = participant_num(rec["participant"])
            rng = np.random.default_rng(np.random.SeedSequence([2043, int(args.rotation), int(args.seed), int(K), int(pid)]))
            perm = rng.permutation(rec["delta"].shape[0])
            perm_deltas.append(rec["delta"][perm])
        perm_delta = np.concatenate(perm_deltas, axis=0)
        policies = {}
        policies["A1_ridge_no_inertial_change"] = fit_policy_B(base_pre, delta, K, r, mode="no_inertial_change")
        policies["A2_ridge_no_gru_history"] = fit_policy_B(base_pre, delta, K, r, mode="no_gru")
        policies["A3_ridge_permuted_targets"] = fit_policy_B(base_pre, delta, K, r, mode="full", permuted_delta=perm_delta)
        # Load first-pass ridge B and collect deployed-policy-history examples on policy-fit participants only.
        b_path = os.path.join(PBN4_PRIV, "policies", f"rotation{args.rotation}", f"seed{args.seed}", f"K{K}", "B_ridge.pt")
        b_policy = load_policy(b_path)
        b_runner = PolicyRunner(b_policy, dev)
        dep_bp = []; dep_delta = []
        for p in rot["policy_fit"]:
            bp2, d2 = collect_deployed_policy_history_examples(model, b_runner, args.rotation, p, repo, K, r, dev)
            dep_bp.append(bp2); dep_delta.append(d2)
        pooled_bp = np.concatenate([base_pre] + dep_bp, axis=0)
        pooled_delta = np.concatenate([delta] + dep_delta, axis=0)
        policies["A6_ridge_history_sensitivity"] = fit_policy_B(pooled_bp, pooled_delta, K, r, mode="full")
        hashes = {}
        for name, pol in policies.items():
            hashes[name] = save_policy(os.path.join(pol_root, f"K{K}", f"{name}.pt"), pol)
        runners = {name: PolicyRunner(pol, dev) for name, pol in policies.items()}
        eval_hists = {p: build_reference_history(model, args.rotation, p, repo, K, r, compute_targets=False) for p in rot["evaluation"]}
        eval_results = {}
        for name, pol in policies.items():
            arm = {"optimistic_reference_history": {}, "closed_loop": {}}
            for p in rot["evaluation"]:
                arm["optimistic_reference_history"][p], _ = replay_history_optimistic(model, pol, eval_hists[p], dev, runner=runners[name])
                arm["closed_loop"][p] = replay_closed_loop(model, pol, args.rotation, p, repo, K, r, dev, runner=runners[name])
            eval_results[name] = arm
        delayed = {}
        for delay in (1, 2):
            delayed[f"optimized_periodic_delay{delay}"] = {
                p: run_delayed_periodic(model, args.rotation, p, repo, K, r, delay) for p in rot["evaluation"]
            }
            delayed[f"B_ridge_delay{delay}"] = {
                p: run_delayed_policy(model, b_runner, args.rotation, p, repo, K, r, delay, dev) for p in rot["evaluation"]
            }
        result["budgets"][str(K)] = {
            "reference_params": rp,
            "policy_hashes": hashes,
            "history_sensitivity_training": {"reference_blocks": int(base_pre.shape[0]), "deployed_history_blocks": int(sum(x.shape[0] for x in dep_bp)), "pooled_blocks": int(pooled_bp.shape[0])},
            "evaluation": eval_results,
            "delayed_visual_availability": delayed,
            "elapsed_seconds": time.time() - k0,
        }
        print(f"K={K} done elapsed={time.time()-k0:.1f}s delayed_done", flush=True)
    result["elapsed_seconds_total"] = time.time() - t0
    out_path = os.path.join(out_dir, f"ablations_rotation{args.rotation}_seed{args.seed}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2); f.write("\n")
    print("SAVED", out_path, "elapsed", result["elapsed_seconds_total"], flush=True)


if __name__ == "__main__":
    main()
