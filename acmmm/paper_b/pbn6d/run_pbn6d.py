#!/usr/bin/env python3
"""PB-N6D controls/ablations runtime: new C2 ablations + historical controls + oracle."""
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
for rel in ("../pbn6a", "../pbn6c"):
    p = os.path.abspath(os.path.join(HERE, rel))
    if p not in sys.path:
        sys.path.insert(0, p)
from pbn6_core import *  # noqa: E402,F401,F403
from pbn6_policy_core import *  # noqa: E402,F401,F403
from historical_controls import (  # noqa: E402
    periodic_collect, signal_collect, entropy_collect, pbn4_policy_collect, oracle_collect,
)

NEW_LEARNED_ARMS = ["C2_E1_only", "C2_no_GRU", "C2_delayed", "C2_shuffled", "myopic_ridge"]
HIST_ARMS = ["optimized_periodic", "uniform_random_historical_10", "entropy_heuristic",
             "signal_change_heuristic", "PB_N4_B_ridge", "PB_N4_C_mlp", "exact_min_block_CE_oracle"]
SIMPLIFIED_METRIC_KEYS = ("ce", "accuracy", "macro_f1_19", "foreground_macro_f1_18")


def strip_fit_record(r: dict) -> dict:
    return {k: r[k] for k in ("participant", "pnum", "B", "T_keep", "e1", "cur", "L")}


def eval_arrays_from_record(r: dict) -> dict:
    return {"inertial": r["inertial"], "visual": r["visual"], "diff_norm": r["diff"],
            "labels": r["labels"], "B": int(r["B"]), "T_keep": int(r["T_keep"])}


def mean_defined(vals):
    v = [float(x) for x in vals if x is not None and np.isfinite(float(x))]
    return float(np.mean(v)) if v else None


def uniform_random_collect(model, rotation, participant, repo, K, random_offsets, device,
                           logits0_path=None, actions0_path=None):
    B = retained_len(EXPECTED_T[pnum(participant)], K) // K
    reps = []
    for rep, off in enumerate(random_offsets):
        rp = periodic_collect(model, rotation, participant, repo, K, int(off), device,
                              logits_out_path=(logits0_path if rep == 0 else None),
                              actions_out_path=(actions0_path if rep == 0 else None))
        reps.append((int(off), rp))
    K = int(K)
    base = reps[0][1]
    metrics = {}
    for mk in SIMPLIFIED_METRIC_KEYS:
        metrics[mk] = mean_defined([rp["metrics"][mk] for _, rp in reps])
    metrics["n_rows"] = int(base["metrics"]["n_rows"])
    actions = np.asarray(base["actions"], dtype=np.int64)
    counts_mean = np.zeros(K, dtype=np.float64)
    for off, rp in reps:
        counts_mean += np.asarray(rp["offset_counts"], dtype=np.float64)
    counts_mean /= len(reps)
    trans = {}
    for key in ("n_blocks", "n_transition_blocks", "n_nontransition_blocks"):
        trans[key] = int(round(np.mean([rp["transition_diagnostics"].get(key, 0) for _, rp in reps])))
    trans["transition_fraction"] = float(np.mean([rp["transition_diagnostics"].get("transition_fraction") for _, rp in reps if rp["transition_diagnostics"].get("transition_fraction") is not None]))
    for stratum in ("transition", "nontransition"):
        vals = [rp["transition_diagnostics"].get(stratum) for _, rp in reps]
        defined = [v for v in vals if v is not None]
        if defined:
            trans[stratum] = {"n_blocks": int(round(np.mean([v["n_blocks"] for v in defined]))),
                              "n_rows": int(round(np.mean([v["n_rows"] for v in defined]))),
                              "ce": mean_defined([v["ce"] for v in defined]),
                              "accuracy": mean_defined([v["accuracy"] for v in defined]),
                              "macro_f1_19": mean_defined([v["macro_f1_19"] for v in defined]),
                              "foreground_macro_f1_18": mean_defined([v["foreground_macro_f1_18"] for v in defined])}
        else:
            trans[stratum] = None
    return {
        "metrics": metrics, "visual_count": int(B), "n_rows": int(base["metrics"]["n_rows"]),
        "offset_counts": [float(x) for x in counts_mean.tolist()],
        "offset_distribution": [float(x / B) for x in counts_mean.tolist()],
        "forced_final_fraction": float(np.mean([1.0 if int(off) == K - 1 else 0.0 for off, _ in reps])),
        "replicates": len(reps), "replicate_offsets": [int(off) for off, _ in reps],
        "replicate_metrics": [{k: float(rp["metrics"][k]) for k in SIMPLIFIED_METRIC_KEYS} for _, rp in reps],
        "actions_replicate0": [int(x) for x in actions.tolist()],
        "replicate0_logits_path": logits0_path, "replicate0_actions_path": actions0_path,
        "sparse_accounting": {
            "visual_count": int(B), "one_authorized_read_per_block": True,
            "visual_rows_fetched_per_replicate": int(B),
            "visual_feature_bytes_fetched_per_replicate": int(B * 2048 * 4),
            "expected_authorized_bytes_cached_float32_per_replicate": int(B * 2048 * 4),
            "fetch_indices_authorized_exact_all_replicates": bool(all(rp["sparse_accounting"]["fetch_indices_authorized_exact"] for _, rp in reps)),
            "replicates": len(reps),
        },
        "controller_overhead": {"mode": "historical_uniform_random_10_replicates_averaged",
                                "decision_blocks_per_replicate": int(B), "replicates": len(reps),
                                "mean_wall_seconds_per_replicate": float(np.mean([rp["controller_overhead"]["total_wall_seconds"] for _, rp in reps])),
                                "offset_selection": "frozen PB-N3D uniform_random_offsets_10_replicates (global offset per replicate)"},
        "transition_diagnostics": trans,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotation", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default="cuda")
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
    all_refs = load_reference_params_file()["entries"]
    rot = rotations()[rotation]
    fit_ids = sorted(rot["policy_fit"], key=pnum); eval_ids = sorted(rot["evaluation"], key=pnum)
    out_path = os.path.join(P6_PRIV, "receipts", f"N6D_rotation{rotation}_seed{seed}.json")
    doc = {"schema": "cmj-pbn6d-private-results-v1", "rotation": rotation, "seed": seed,
           "checkpoint_sha256": sha256_file(ckpt_path), "budgets": {}}
    if os.path.exists(out_path) and not args.overwrite:
        old = json.load(open(out_path))
        if old.get("rotation") == rotation and old.get("seed") == seed:
            doc = old
    t_all = time.time()
    for K in (5, 10):
        tK = time.time(); K = int(K)
        refp = all_refs[f"rotation{rotation}_seed{seed}_K{K}"]
        r = int(refp["reference_offset"])
        sig_thr = float(refp["signal_threshold_policyfit_q75"])
        ent_thr = float(refp["entropy_threshold_policyfit_q75"])
        rand_offsets = [int(x) for x in refp["uniform_random_offsets_10_replicates"]]
        print(f"N6D_START rotation={rotation} seed={seed} K={K} device={dev}", flush=True)
        fit_full = [prepare_policy_participant(model, rotation, seed, p, repo, K, r, dev, compute_losses=True) for p in fit_ids]
        fit_records = [strip_fit_record(rec) for rec in fit_full]
        del fit_full; gc.collect()
        eval_records = [prepare_policy_participant(model, rotation, seed, p, repo, K, r, dev, compute_losses=False) for p in eval_ids]
        budget = {"reference_offset": r,
                  "signal_threshold_policyfit_q75": sig_thr,
                  "entropy_threshold_policyfit_q75": ent_thr,
                  "uniform_random_offsets_10_replicates": rand_offsets,
                  "policy_fit_participants": fit_ids, "evaluation_participants": eval_ids,
                  "learned_arm_results": {}, "historical_arm_results": {}}
        pol_root_meta = os.path.join(P6_PRIV, "policies", f"rotation{rotation}", f"seed{seed}", f"K{K}", "N6D")
        os.makedirs(pol_root_meta, exist_ok=True)
        for arm in NEW_LEARNED_ARMS:
            t_arm = time.time()
            print(f"N6D_FIT {arm} rotation={rotation} seed={seed} K={K}", flush=True)
            bundle = fit_arm(arm, fit_records, K, dev, seed, rotation, r)
            calib = calibration_summary(bundle, fit_records, K, dev)
            bundle_path = os.path.join(pol_root_meta, f"{arm}.pt")
            bundle_sha = save_bundle(bundle_path, bundle)
            oof_path = None; oof_sha = None
            if bundle.get("oof_targets") is not None:
                oof_path = os.path.join(pol_root_meta, f"{arm}_oof_targets.npz")
                save = {f"t{t}": np.asarray(arr, dtype=np.float64) for t, arr in bundle["oof_targets"].items()}
                save["fit_participant_order"] = np.asarray(bundle.get("fit_participant_order", [pnum(x['participant']) for x in fit_records]), dtype=np.int64)
                np.savez(oof_path, **save); oof_sha = sha256_file(oof_path)
            arm_doc = {"arm": arm, "config": ARM_SPECS[arm], "bundle_path": bundle_path, "bundle_sha256": bundle_sha,
                       "oof_targets_path": oof_path, "oof_targets_sha256": oof_sha,
                       "fold_membership": bundle.get("fold_membership"), "shuffle_log": bundle.get("shuffle_log"),
                       "feature_dim": int(bundle["feature_dim"]),
                       "calibration_summary": calib, "per_participant": {}}
            predictor = PolicyPredictor(bundle, dev)
            for er in eval_records:
                p = er["participant"]
                fr = evaluate_fixed_reference(model, bundle, ARM_SPECS[arm]["variant"], rotation, p, er, K, dev)
                log_dir = os.path.join(P6_PRIV, "logits", "N6D", f"rotation{rotation}", f"seed{seed}", f"K{K}", arm)
                logits_path = os.path.join(log_dir, f"{p}.npy"); actions_path = os.path.join(log_dir, f"{p}_actions.npy")
                cl = evaluate_closed_loop(model, predictor, arm, rotation, p, repo, K, dev,
                                          eval_arrays_from_record(er), logits_out_path=logits_path,
                                          actions_out_path=actions_path)
                actions_list = [int(x) for x in cl.pop("ordered_actions")]
                cl["actions"] = actions_list; cl["logits_path"] = logits_path; cl["logits_sha256"] = sha256_file(logits_path)
                cl["actions_path"] = actions_path; cl["actions_sha256"] = sha256_file(actions_path)
                arm_doc["per_participant"][p] = {"closed_loop": cl, "fixed_reference": fr}
            budget["learned_arm_results"][arm] = arm_doc
            print(f"N6D_ARM_DONE {arm} rotation={rotation} seed={seed} K={K} elapsed={time.time()-t_arm:.1f}s", flush=True)
        # historical controls
        for arm in HIST_ARMS:
            t_arm = time.time()
            print(f"N6D_HIST {arm} rotation={rotation} seed={seed} K={K}", flush=True)
            arm_doc = {"arm": arm, "per_participant": {}}
            log_dir = os.path.join(P6_PRIV, "logits", "N6D", f"rotation{rotation}", f"seed{seed}", f"K{K}", arm)
            for er in eval_records:
                p = er["participant"]
                logits_path = os.path.join(log_dir, f"{p}.npy"); actions_path = os.path.join(log_dir, f"{p}_actions.npy")
                if arm == "optimized_periodic":
                    res = periodic_collect(model, rotation, p, repo, K, r, dev, logits_path, actions_path)
                elif arm == "uniform_random_historical_10":
                    res = uniform_random_collect(model, rotation, p, repo, K, rand_offsets, dev, logits_path, actions_path)
                elif arm == "entropy_heuristic":
                    res = entropy_collect(model, rotation, p, repo, K, ent_thr, dev, logits_path, actions_path)
                elif arm == "signal_change_heuristic":
                    res = signal_collect(model, rotation, p, repo, K, sig_thr, dev, logits_path, actions_path)
                elif arm == "PB_N4_B_ridge":
                    res = pbn4_policy_collect(model, "B_ridge", rotation, seed, p, repo, K, r, dev, logits_path, actions_path)
                elif arm == "PB_N4_C_mlp":
                    res = pbn4_policy_collect(model, "C_mlp_utility", rotation, seed, p, repo, K, r, dev, logits_path, actions_path)
                elif arm == "exact_min_block_CE_oracle":
                    res = oracle_collect(model, rotation, p, repo, K, dev, logits_path, actions_path)
                else:
                    raise ValueError(arm)
                if arm == "uniform_random_historical_10":
                    res["replicate0_logits_sha256"] = sha256_file(logits_path)
                    res["replicate0_actions_sha256"] = sha256_file(actions_path)
                else:
                    res["logits_path"] = logits_path; res["actions_path"] = actions_path
                    res["logits_sha256"] = sha256_file(logits_path); res["actions_sha256"] = sha256_file(actions_path)
                arm_doc["per_participant"][p] = {"closed_loop": res, "fixed_reference": None}
            budget["historical_arm_results"][arm] = arm_doc
            print(f"N6D_HIST_DONE {arm} rotation={rotation} seed={seed} K={K} elapsed={time.time()-t_arm:.1f}s", flush=True)
        doc["budgets"][str(K)] = budget
        doc["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        save_json(out_path, doc)
        print(f"N6D_K_DONE K={K} elapsed={time.time()-tK:.1f}s", flush=True)
    doc["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save_json(out_path, doc)
    print("N6D_SAVED", out_path, "elapsed", round(time.time() - t_all, 1), flush=True)


if __name__ == "__main__":
    main()
