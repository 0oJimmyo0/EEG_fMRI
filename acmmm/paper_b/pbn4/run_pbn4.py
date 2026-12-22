#!/usr/bin/env python3
"""PB-N4 fit exchange-value policies on policy-fit group and evaluate eval group."""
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
from pbn4_core import (  # noqa: E402
    PBN4_PRIV, PolicyRunner, build_reference_history, collect_reference_policy_data,
    fit_policy_A, fit_policy_B, fit_policy_C, fit_policy_D, flatten_records,
    get_ref_params, load_frozen_model, replay_closed_loop, replay_history_optimistic,
    save_policy, sha256_file,
)
from pbn3b_data import CAMPAIGN_SPEC, WearDevRepository, rotations  # noqa: E402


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
    out_dir = os.path.join(PBN4_PRIV, "metrics")
    os.makedirs(out_dir, exist_ok=True)
    pol_root = os.path.join(PBN4_PRIV, "policies", f"rotation{args.rotation}", f"seed{args.seed}")
    result = {
        "schema": "cmj-pbn4-private-eval-v1", "rotation": args.rotation, "seed": args.seed,
        "checkpoint_sha256": sha256_file(ckpt_path), "campaign_spec_sha256": sha256_file(CAMPAIGN_SPEC),
        "reference_params_sha256": sha256_file(os.path.join(PBN4_PRIV.replace("pbn4", "pbn3d"), "reference_policy_params.json")),
        "evaluation_group": rot["evaluation"], "policy_fit_group": rot["policy_fit"], "budgets": {},
    }
    t0 = time.time()
    for K in (2, 3, 5, 10):
        k0 = time.time()
        rp = get_ref_params(args.rotation, args.seed, K)
        r = int(rp["reference_offset"])
        records = collect_reference_policy_data(model, args.rotation, K, r, rot["policy_fit"], repo)
        base_pre, delta = flatten_records(records)
        print(f"K={K} policy_fit examples blocks={base_pre.shape[0]} ref={r}", flush=True)
        policies = {}
        fit_info = {}
        tf0 = time.time(); policies["A_timing"] = fit_policy_A(base_pre, delta, K, r); fit_info["A_timing_s"] = time.time() - tf0
        tf0 = time.time(); policies["B_ridge"] = fit_policy_B(base_pre, delta, K, r, mode="full"); fit_info["B_ridge_s"] = time.time() - tf0
        tf0 = time.time(); policies["C_mlp_utility"] = fit_policy_C(base_pre, delta, K, args.seed, args.rotation, r, dev); fit_info["C_mlp_utility_s"] = time.time() - tf0
        tf0 = time.time(); policies["D_oracle_imitation"] = fit_policy_D(base_pre, delta, K, args.seed, args.rotation, r, dev); fit_info["D_oracle_imitation_s"] = time.time() - tf0
        oracle_policy = {"type": "label_oracle", "K": int(K), "ref_offset": int(r), "diagnostic_only": True}
        policy_hashes = {}
        for name, pol in policies.items():
            p = os.path.join(pol_root, f"K{K}", f"{name}.pt")
            policy_hashes[name] = save_policy(p, pol)
            policy_hashes[name + "_file"] = p
        runners = {name: PolicyRunner(pol, dev) for name, pol in policies.items()}
        # Evaluation: build reference histories per eval participant (features/history only; labels only offline metrics/oracle).
        eval_hists = {p: build_reference_history(model, args.rotation, p, repo, K, r, compute_targets=False) for p in rot["evaluation"]}
        eval_results = {}
        for name, pol in policies.items():
            arm = {"optimistic_reference_history": {}, "closed_loop": {}}
            for p in rot["evaluation"]:
                arm["optimistic_reference_history"][p], _ = replay_history_optimistic(model, pol, eval_hists[p], dev, runner=runners[name])
                arm["closed_loop"][p] = replay_closed_loop(model, pol, args.rotation, p, repo, K, r, dev, runner=runners[name])
            eval_results[name] = arm
        # Label-informed block oracle diagnostic only, independently recomputing candidate losses from its own realized history.
        arm_e = {"optimistic_reference_history": {}, "closed_loop": {}}
        for p in rot["evaluation"]:
            arm_e["optimistic_reference_history"][p], _ = replay_history_optimistic(model, oracle_policy, eval_hists[p], dev)
            arm_e["closed_loop"][p] = replay_closed_loop(model, oracle_policy, args.rotation, p, repo, K, r, dev)
        eval_results["E_label_oracle_diagnostic_only"] = arm_e
        result["budgets"][str(K)] = {
            "reference_params": rp,
            "fit_info_seconds": fit_info,
            "policy_hashes": {k: v for k, v in policy_hashes.items() if not k.endswith("_file")},
            "evaluation": eval_results,
            "elapsed_seconds": time.time() - k0,
        }
        print(f"K={K} done elapsed={time.time()-k0:.1f}s fit={fit_info}", flush=True)
    result["elapsed_seconds_total"] = time.time() - t0
    out_path = os.path.join(out_dir, f"policy_rotation{args.rotation}_seed{args.seed}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2); f.write("\n")
    print("SAVED", out_path, "elapsed", result["elapsed_seconds_total"], flush=True)


if __name__ == "__main__":
    main()
