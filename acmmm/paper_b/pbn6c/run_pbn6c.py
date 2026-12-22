#!/usr/bin/env python3
"""PB-N6C sequential acquisition policies C1/C2/C3 runtime."""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
P6A = os.path.abspath(os.path.join(HERE, "..", "pbn6a"))
if P6A not in sys.path:
    sys.path.insert(0, P6A)
from pbn6_core import *  # noqa: E402,F401,F403
from pbn6_policy_core import *  # noqa: E402,F401,F403

ARMS_N6C = ["C1", "C2", "C3"]


def strip_fit_record(r: dict) -> dict:
    return {k: r[k] for k in ("participant", "pnum", "B", "T_keep", "e1", "cur", "L")}


def eval_arrays_from_record(r: dict) -> dict:
    return {"inertial": r["inertial"], "visual": r["visual"], "diff_norm": r["diff"],
            "labels": r["labels"], "B": int(r["B"]), "T_keep": int(r["T_keep"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotation", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--arms", default="")
    ap.add_argument("--K", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    torch.use_deterministic_algorithms(True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    dev = torch.device(args.device if (torch.cuda.is_available() or args.device == "cpu") else "cpu")
    torch.set_num_threads(4)
    rotation = int(args.rotation); seed = int(args.seed)
    repo = WearDevRepository()
    model, _, ckpt_path = load_frozen_model(rotation, seed, device=dev)
    specs = load_reference_params_file()["entries"]
    rot = rotations()[rotation]
    fit_ids = sorted(rot["policy_fit"], key=pnum)
    eval_ids = sorted(rot["evaluation"], key=pnum)
    arms = [a for a in (args.arms.split(",") if args.arms else ARMS_N6C) if a]
    Ks = [int(args.K)] if args.K else [5, 10]
    out_path = os.path.join(P6_PRIV, "receipts", f"N6C_rotation{rotation}_seed{seed}.json")
    doc = {"schema": "cmj-pbn6c-private-results-v1", "rotation": rotation, "seed": seed,
           "checkpoint_sha256": sha256_file(ckpt_path), "arms": arms, "budgets": {}}
    if os.path.exists(out_path) and not args.overwrite:
        old = json.load(open(out_path))
        if old.get("rotation") == rotation and old.get("seed") == seed:
            doc = old
    t0_all = time.time()
    for K in Ks:
        tK = time.time()
        K = int(K)
        ref_offset = int(specs[f"rotation{rotation}_seed{seed}_K{K}"]["reference_offset"])
        print(f"N6C_START rotation={rotation} seed={seed} K={K} arms={arms} device={dev}", flush=True)
        fit_full = [prepare_policy_participant(model, rotation, seed, p, repo, K, ref_offset, dev, compute_losses=True)
                    for p in fit_ids]
        fit_records = [strip_fit_record(r) for r in fit_full]
        del fit_full; gc.collect()
        eval_records = [prepare_policy_participant(model, rotation, seed, p, repo, K, ref_offset, dev, compute_losses=False)
                        for p in eval_ids]
        pol_root = os.path.join(P6_PRIV, "policies", f"rotation{rotation}", f"seed{seed}", f"K{K}")
        pol_root_meta = os.path.join(P6_PRIV, "policies", f"rotation{rotation}", f"seed{seed}", f"K{K}", "N6C")
        os.makedirs(pol_root_meta, exist_ok=True)
        budget = {"reference_offset": ref_offset,
                  "policy_fit_participants": fit_ids, "evaluation_participants": eval_ids,
                  "arm_results": {}}
        for arm in arms:
            t_arm = time.time()
            print(f"N6C_FIT {arm} rotation={rotation} seed={seed} K={K}", flush=True)
            bundle = fit_arm(arm, fit_records, K, dev, seed, rotation, ref_offset)
            calib = calibration_summary(bundle, fit_records, K, dev)
            bundle_path = os.path.join(pol_root_meta, f"{arm}.pt")
            bundle_sha = save_bundle(bundle_path, bundle)
            oof_path = None; oof_sha = None
            if bundle.get("oof_targets") is not None:
                oof_path = os.path.join(pol_root_meta, f"{arm}_oof_targets.npz")
                save = {f"t{t}": np.asarray(arr, dtype=np.float64) for t, arr in bundle["oof_targets"].items()}
                save["fit_participant_order"] = np.asarray(bundle.get("fit_participant_order", [int(pnum(r['participant'])) for r in fit_records]), dtype=np.int64)
                np.savez(oof_path, **save)
                oof_sha = sha256_file(oof_path)
            arm_doc = {
                "arm": arm, "config": ARM_SPECS[arm], "bundle_path": bundle_path, "bundle_sha256": bundle_sha,
                "oof_targets_path": oof_path, "oof_targets_sha256": oof_sha,
                "fold_membership": bundle.get("fold_membership"),
                "shuffle_log": bundle.get("shuffle_log"),
                "feature_dim": int(bundle["feature_dim"]),
                "seed_derivation": {
                    "mlp_model": "torch.manual_seed(SeedSequence([6304, seed, rotation, K, 3, t, aux_key]).generate_state(1)[0])",
                    "mlp_epochs": "default_rng(SeedSequence([6303, seed, rotation, K, 3, t, aux_key, epoch])).permutation(N), epoch=1..20",
                    "aux_key": "0 final deployment; held-out participant_num for auxiliary fold excluding that participant",
                } if bundle["model_type"] == "mlp" else None,
                "calibration_summary": calib,
                "per_participant": {},
            }
            predictor = PolicyPredictor(bundle, dev)
            # fixed-reference and closed-loop per evaluation participant
            for er in eval_records:
                p = er["participant"]
                fr = evaluate_fixed_reference(model, bundle, ARM_SPECS[arm]["variant"], rotation, p, er, K, dev)
                log_dir = os.path.join(P6_PRIV, "logits", "N6C", f"rotation{rotation}", f"seed{seed}", f"K{K}", arm)
                logits_path = os.path.join(log_dir, f"{p}.npy")
                actions_path = os.path.join(log_dir, f"{p}_actions.npy")
                cl = evaluate_closed_loop(model, predictor, arm, rotation, p, repo, K, dev,
                                          eval_arrays_from_record(er), logits_out_path=logits_path,
                                          actions_out_path=actions_path)
                actions_list = [int(x) for x in cl.pop("ordered_actions")]
                cl["actions"] = actions_list
                cl["logits_path"] = logits_path; cl["logits_sha256"] = sha256_file(logits_path)
                cl["actions_path"] = actions_path; cl["actions_sha256"] = sha256_file(actions_path)
                arm_doc["per_participant"][p] = {"closed_loop": cl, "fixed_reference": fr}
            budget["arm_results"][arm] = arm_doc
            print(f"N6C_ARM_DONE {arm} rotation={rotation} seed={seed} K={K} elapsed={time.time()-t_arm:.1f}s", flush=True)
        doc["budgets"][str(K)] = budget
        doc["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        save_json(out_path, doc)
        print(f"N6C_K_DONE K={K} elapsed={time.time()-tK:.1f}s", flush=True)
    doc["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save_json(out_path, doc)
    print("N6C_SAVED", out_path, "elapsed", round(time.time() - t0_all, 1), flush=True)


if __name__ == "__main__":
    main()
