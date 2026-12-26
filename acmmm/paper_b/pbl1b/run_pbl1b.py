#!/usr/bin/env python3
"""PB-L1 production replay + L1A/L1B execution per rotation/backbone_seed.

Loops K={10,5} (primary first), reconstructs matched P+/P- episodes from frozen
periodic histories, computes Delta and nested features A/B/C, fits policy-fit-
only ridge/MLP/shuffled models, evaluates all arms on the disjoint evaluation
group, benchmarks actual controller latency/memory and saves private payloads
for aggregation and independent verification.

Official API references verified against installed torch 2.12.1 / numpy 2.4.2:
https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html
https://pytorch.org/docs/stable/generated/torch.nn.GRU.html
https://numpy.org/doc/stable/reference/random/generator.html
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import gc
import json
import shutil
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PBL1 = os.path.abspath(os.path.join(HERE, "..", "pbl1"))
if PBL1 not in sys.path:
    sys.path.insert(0, PBL1)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from pbl1_common import (  # noqa: E402
    ATOL_F32, CKPT_ROOT, EXPECTED_T, FIT_SEEDS, KS, NUM_CLASSES, PRIVATE_ROOT,
    PROTOCOL_SHA256, REF_PARAMS_SHA256, RTOL_F32, SEEDS, compute_features_episode,
    controller_inference_flops_per_row, diagnostic_branch_flops_per_row,
    feature_extraction_flops_per_row, get_ref_params, load_frozen,
    load_participant_arrays, log_softmax_np64, make_schedule, participant_num,
    replay_participant, rotation_splits, verify_protocol,
)
from pbl1_policy import (  # noqa: E402
    ARM_SPECS, FEATURE_DIM, MLP64_32, auroc_exact, compute_metrics_from_selected,
    controller_param_bytes, fit_mlp_with_standardizer, fit_ridge_with_standardizer,
    fit_standardizer, predict_mlp, predict_ridge, shuffle_targets_within_participant_age,
)
from pbn3b_data import WearDevRepository, sha256_file  # noqa: E402

REPLAY_KEYS = [
    "starts", "lengths", "pre_age", "valid_mask", "labels_ep", "labels_keep",
    "periodic_logits", "p_plus_logits", "p_minus_logits", "delta_ep",
    "age_plus_ep", "age_minus_ep", "features_A", "features_B", "features_C",
    "feature_delta", "feature_labels", "feature_d", "feature_episode",
]


def save_npz_atomic(path: str, **arrays):
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def save_json_atomic(path: str, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def replay_and_save(model, rotation, seed, K, ref_offset, repo, participant, device,
                    out_dir, save=True):
    data = replay_participant(model, rotation, participant, repo, K, ref_offset, device,
                              compute_features=True)
    if data["parity"]["tolerance_violations"] != 0:
        raise RuntimeError(f"P+ historical parity failed for {participant}: {data['parity']}")
    meta = {
        "participant": participant, "pnum": int(data["pnum"]),
        "rotation": int(rotation), "backbone_seed": int(seed), "K": int(K),
        "ref_offset": int(ref_offset), "T": int(data["T"]), "T_keep": int(data["T_keep"]),
        "n_episodes": int(data["starts"].shape[0]), "episode_rows": int(data["valid_mask"].sum()),
        "parity": data["parity"], "visual_accounting": data["visual_accounting"],
        "timing": data["timing"],
    }
    if save:
        save_npz_atomic(os.path.join(out_dir, f"replay_{participant}.npz"),
                        **{k: data[k] for k in REPLAY_KEYS})
    # Drop heavy intermediates from memory; only replay keys retained.
    lean = {k: data[k] for k in REPLAY_KEYS}
    lean.update({"participant": participant, "pnum": int(data["pnum"]),
                 "rotation": int(rotation), "backbone_seed": int(seed),
                 "K": int(K), "ref_offset": int(ref_offset),
                 "T": int(data["T"]), "T_keep": int(data["T_keep"]),
                 "parity": data["parity"], "visual_accounting": data["visual_accounting"],
                 "timing": data["timing"]})
    del data
    return lean, meta


def selected_logits_from_actions(data: dict, action_ep: np.ndarray) -> np.ndarray:
    """Assemble full retained logits: periodic initial/pre rows overridden by branch."""
    selected = np.asarray(data["periodic_logits"], dtype=np.float32).copy()
    valid = data["valid_mask"]
    row_grid = np.asarray(data["starts"], dtype=np.int64)[:, None] + np.arange(data["K"], dtype=np.int64)[None, :]
    rows = row_grid[valid]
    branch = np.where((action_ep[valid] == 0)[:, None],
                      data["p_plus_logits"][valid], data["p_minus_logits"][valid])
    selected[rows] = branch.astype(np.float32)
    return selected


def full_actions_from_episode_actions(data: dict, action_ep: np.ndarray) -> np.ndarray:
    T_keep = int(data["T_keep"])
    out = np.full(T_keep, 2, dtype=np.int8)
    valid = data["valid_mask"]
    row_grid = np.asarray(data["starts"], dtype=np.int64)[:, None] + np.arange(data["K"], dtype=np.int64)[None, :]
    out[row_grid[valid]] = action_ep[valid].astype(np.int8)
    return out


def actions_from_predictions(data: dict, pred_flat: np.ndarray) -> np.ndarray:
    E, K = data["valid_mask"].shape
    valid = data["valid_mask"]
    pred_grid = np.full((E, K), np.nan, dtype=np.float64)
    pred_grid[valid] = np.asarray(pred_flat, dtype=np.float64)
    d_grid = np.broadcast_to(np.arange(K, dtype=np.int64)[None, :], (E, K))
    act = np.full((E, K), 2, dtype=np.int8)
    act[valid & (d_grid == 0)] = 0
    sub = valid & (d_grid > 0)
    act[sub] = np.where(pred_grid[sub] >= 0.0, 0, 1).astype(np.int8)
    return act


def rule_actions(data: dict, arm: str, tau: int = None) -> np.ndarray:
    E, K = data["valid_mask"].shape
    valid = data["valid_mask"]
    d_grid = np.broadcast_to(np.arange(K, dtype=np.int64)[None, :], (E, K))
    act = np.full((E, K), 2, dtype=np.int8)
    if arm == "always_plus":
        act[valid] = 0
        return act
    if arm == "always_minus_after_acquisition":
        act[valid & (d_grid == 0)] = 0
        act[valid & (d_grid > 0)] = 1
        return act
    if arm == "fixed_expiration":
        act[valid & (d_grid < int(tau))] = 0
        act[valid & (d_grid >= int(tau))] = 1
        return act
    if arm == "pointwise_ce_oracle":
        act[valid & (d_grid == 0)] = 0
        sub = valid & (d_grid > 0)
        delta_grid = np.asarray(data["delta_ep"], dtype=np.float64)
        act[sub] = np.where(delta_grid[sub] >= 0.0, 0, 1).astype(np.int8)
        return act
    if arm == "lower_entropy":
        B = np.asarray(data["features_B"], dtype=np.float64)
        hp = np.full((E, K), np.nan); hm = np.full((E, K), np.nan)
        hp[valid] = B[:, 1]; hm[valid] = B[:, 2]
        act[valid & (d_grid == 0)] = 0
        sub = valid & (d_grid > 0)
        act[sub] = np.where(hm[sub] < hp[sub], 1, 0).astype(np.int8)
        return act
    raise ValueError(arm)


def switch_metrics(data: dict, action_ep: np.ndarray) -> dict:
    valid = data["valid_mask"]
    a = np.asarray(action_ep, dtype=np.int64)
    sub_comp = valid[:, 1:]  # comparison d-1 -> d valid for d>=1
    diffs = (a[:, 1:] != a[:, :-1]) & sub_comp
    ep_sw = np.any(diffs, axis=1)
    total_sw = int(diffs.sum())
    total_sub = int(np.sum(valid[:, 1:]))
    neg_rows = int(np.sum(valid & (a == 1) & (np.broadcast_to(np.arange(a.shape[1])[None, :], a.shape) > 0)))
    E = int(valid.shape[0])
    return {
        "switch_rate_per_subsequent_row": float(total_sw / total_sub) if total_sub > 0 else 0.0,
        "total_switches": total_sw,
        "total_subsequent_rows": total_sub,
        "episode_switch_fraction": float(np.mean(ep_sw)) if E > 0 else 0.0,
        "negative_branch_fraction": float(neg_rows / total_sub) if total_sub > 0 else 0.0,
        "negative_rows": neg_rows,
    }


def select_fixed_expiration(fit_data: Dict[str, dict], K: int, fit_ids: List[str]) -> Tuple[int, dict]:
    """Policy-fit-only mean CE selection over tau in 1..K (tie lowest tau)."""
    ce_by_tau = {str(t): [] for t in range(1, int(K) + 1)}
    for p in fit_ids:
        d = fit_data[p]
        T_keep = int(d["T_keep"])
        labels = np.asarray(d["labels_keep"], dtype=np.int64)
        valid = d["valid_mask"]
        E = valid.shape[0]
        d_grid = np.broadcast_to(np.arange(int(K), dtype=np.int64)[None, :], (E, int(K)))
        # Periodic CE for all rows (initial rows retained in every arm).
        ce_periodic = -np.take_along_axis(log_softmax_np64(d["periodic_logits"]),
                                         labels[:, None], axis=1)[:, 0]
        base_sum = float(ce_periodic.sum())
        # Branch row CE on episode rows.
        safe_lab = np.where(valid, np.asarray(d["labels_ep"], dtype=np.int64), 0)
        ce_p = -np.take_along_axis(log_softmax_np64(d["p_plus_logits"]), safe_lab[..., None], axis=-1)[..., 0]
        ce_m = -np.take_along_axis(log_softmax_np64(d["p_minus_logits"]), safe_lab[..., None], axis=-1)[..., 0]
        # Replace periodic CE on episode rows by selected branch CE for each tau.
        row_grid = np.asarray(d["starts"], dtype=np.int64)[:, None] + np.arange(int(K), dtype=np.int64)[None, :]
        rows = row_grid[valid]
        ep_periodic_ce = ce_periodic[rows]
        for tau in range(1, int(K) + 1):
            choose_p = valid & (d_grid < tau)
            # All valid rows choose P+ if d<tau else P- (d=0 always d<tau)
            selected_ce = np.where(choose_p, ce_p, ce_m)
            total = base_sum - float(ep_periodic_ce.sum()) + float(selected_ce[valid].sum())
            ce_by_tau[str(tau)].append(total / float(T_keep))
    mean_ce = {k: float(np.mean(v)) for k, v in ce_by_tau.items()}
    best_tau = min(range(1, int(K) + 1), key=lambda t: (mean_ce[str(t)], t))
    return int(best_tau), {"participant_mean_ce_by_tau": mean_ce,
                           "per_participant_ce_by_tau": ce_by_tau,
                           "selected_tau": int(best_tau)}


def benchmark_run(arm_model_key: str, run_id: str, arm: str, spec: dict, model: dict,
                  tau: int, device, eval_X: Dict[str, np.ndarray], eval_d: np.ndarray,
                  eval_delta: np.ndarray, eval_B: np.ndarray, n_rows: int) -> dict:
    """Actual controller benchmark on A6000 (batched pass over evaluation episode rows)."""
    feature = spec.get("feature")
    model_type = spec["model_type"]
    d = FEATURE_DIM[feature] if feature else 0
    X = eval_X[feature] if feature else None
    # Pre-build GPU MLP net once (production controller would keep weights resident).
    net = None
    if model_type == "mlp":
        net = MLP64_32(int(model["input_dim"])).to(device)
        net.load_state_dict({k: v.to(device) for k, v in model["state_dict"].items()})
        net.eval()

    def controller_pass():
        if arm in ("always_plus", "always_minus_after_acquisition", "fixed_expiration", "pointwise_ce_oracle", "lower_entropy"):
            if arm == "always_plus":
                return np.zeros(n_rows, dtype=np.int8)
            if arm == "always_minus_after_acquisition":
                return (np.asarray(eval_d) > 0).astype(np.int8)
            if arm == "fixed_expiration":
                return (np.asarray(eval_d) >= int(tau)).astype(np.int8)
            if arm == "pointwise_ce_oracle":
                return ((np.asarray(eval_d) > 0) & (np.asarray(eval_delta) < 0)).astype(np.int8)
            # lower_entropy uses B feature columns H+, H-
            hp = np.asarray(eval_B[:, 1], dtype=np.float64)
            hm = np.asarray(eval_B[:, 2], dtype=np.float64)
            return ((np.asarray(eval_d) > 0) & (hm < hp)).astype(np.int8)
        if model_type == "ridge":
            pred = predict_ridge(model, X)
            return ((np.asarray(eval_d) > 0) & (pred < 0.0)).astype(np.int8)
        if model_type == "mlp":
            Xs = ((np.asarray(X, dtype=np.float64) - model["mean"][None, :]) / model["std"][None, :]).astype(np.float32)
            with torch.no_grad():
                xb = torch.as_tensor(Xs, dtype=torch.float32, device=device)
                pred = net(xb).detach().cpu().numpy().astype(np.float64)
            return ((np.asarray(eval_d) > 0) & (pred < 0.0)).astype(np.int8)
        raise ValueError(arm)

    # Warm-up
    _ = controller_pass()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base_alloc = int(torch.cuda.memory_allocated())
    else:
        base_alloc = 0
    times = []
    for _ in range(3):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = controller_pass()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    if torch.cuda.is_available():
        peak = int(torch.cuda.max_memory_allocated())
    else:
        peak = 0
    median_s = float(np.median(times))
    feature_flops = feature_extraction_flops_per_row(d) if feature else 0
    infer_flops = controller_inference_flops_per_row(d if feature else 0, model_type)
    return {
        "run_id": run_id, "arm": arm, "model_type": model_type, "feature": feature,
        "n_rows": int(n_rows), "timed_repetitions": 3,
        "times_seconds": [float(x) for x in times],
        "controller_latency_ms_per_row": float(median_s * 1000.0 / max(1, int(n_rows))),
        "benchmark_device": "cuda" if (torch.cuda.is_available() and model_type == "mlp") else "cpu_numpy",
        "peak_cuda_allocated_bytes": int(peak),
        "cuda_allocated_before_bytes": int(base_alloc),
        "peak_cuda_delta_bytes": int(max(0, peak - base_alloc)),
        "feature_extraction_flops_per_row": int(feature_flops),
        "controller_inference_flops_per_row": int(infer_flops),
        "controller_total_flops_per_row": int(feature_flops + infer_flops),
        "feature_dim": int(d),
        "feature_bytes_per_row": int(8 * d),
        "controller_parameter_bytes": int(controller_param_bytes(model_type, d, model)),
    }


def run_config(rotation: int, seed: int, K: int, device, repo: WearDevRepository,
               overwrite: bool = False, save: bool = True, profile: bool = False,
               profile_participants: dict | None = None) -> dict:
    K = int(K)
    rot = rotation_splits(rotation)
    eval_ids = list(rot["evaluation"])
    fit_ids = list(rot["policy_fit"])
    ref = get_ref_params(rotation, seed, K)
    ref_offset = int(ref["reference_offset"])
    if set(eval_ids) & set(fit_ids):
        raise RuntimeError("evaluation/policy-fit split overlap")
    if profile and profile_participants:
        eval_ids = list(profile_participants["evaluation"])
        fit_ids = list(profile_participants["policy_fit"])
    eval_ids = sorted(eval_ids, key=participant_num)
    fit_ids = sorted(fit_ids, key=participant_num)
    if set(eval_ids) & set(fit_ids):
        raise RuntimeError("split overlap after profile/subset")

    out_dir = os.path.join(PRIVATE_ROOT, "configs", f"rotation{int(rotation)}",
                           f"seed{int(seed)}", f"K{int(K)}")
    done_marker = os.path.join(out_dir, "COMPLETE.json")
    if save and os.path.isfile(done_marker) and not overwrite:
        try:
            old = json.load(open(done_marker, "r", encoding="utf-8"))
            if old.get("protocol_sha256") == PROTOCOL_SHA256 and int(old.get("K", -1)) == K:
                print(f"PBL1_SKIP rotation={rotation} seed={seed} K={K} complete", flush=True)
                return old
        except Exception:
            pass
    if save:
        os.makedirs(out_dir, exist_ok=True)
        if os.path.isfile(done_marker):
            os.remove(done_marker)

    t_config = time.perf_counter()
    verify_protocol()
    torch.use_deterministic_algorithms(True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    model, ckpt, ckpt_path = load_frozen(rotation, seed, device)
    ckpt_sha = sha256_file(ckpt_path)
    print(f"PBL1_START rotation={rotation} seed={seed} K={K} offset={ref_offset} "
          f"eval={eval_ids} fit={fit_ids} profile={profile}", flush=True)

    # 1) Replay all fit/eval participants.
    fit_data = {}
    eval_data = {}
    replay_meta = {}
    for p in sorted(set(eval_ids) | set(fit_ids), key=participant_num):
        t0 = time.perf_counter()
        data, meta = replay_and_save(model, rotation, seed, K, ref_offset, repo, p,
                                     device, out_dir, save=save)
        replay_meta[p] = dict(meta)
        if p in fit_ids:
            fit_data[p] = data
        if p in eval_ids:
            eval_data[p] = data
        print(f"PBL1_REPLAY_DONE p={p} K={K} parity_max_abs={meta['parity']['max_abs']:.3e} "
              f"viol={meta['parity']['tolerance_violations']} elapsed={time.perf_counter()-t0:.2f}s",
              flush=True)

    # 2) Build fit-only training matrices and standardizers.
    fit_X = {}
    for feat in ("A", "B", "C"):
        fit_X[feat] = np.concatenate([fit_data[p][f"features_{feat}"] for p in fit_ids], axis=0)
    y_fit = np.concatenate([fit_data[p]["feature_delta"] for p in fit_ids], axis=0)
    d_fit = np.concatenate([fit_data[p]["feature_d"] for p in fit_ids], axis=0)
    pnum_fit = np.concatenate([np.full(fit_data[p]["feature_delta"].shape[0], participant_num(p), dtype=np.int64)
                               for p in fit_ids], axis=0)
    # Explicit split-isolation guard: all policy-fit rows come only from fit_ids.
    assert set(fit_ids).isdisjoint(set(eval_ids))
    if not all(np.array_equal(np.asarray(fit_data[p]["feature_delta"], dtype=np.float64),
                              fit_data[p]["feature_delta"]) for p in fit_ids):
        raise RuntimeError("fit matrix copy error")

    standardizers = {feat: fit_standardizer(fit_X[feat]) for feat in ("A", "B", "C")}
    models = {}
    for feat in ("A", "B", "C"):
        t0 = time.perf_counter()
        models[f"{feat}_ridge"] = fit_ridge_with_standardizer(fit_X[feat], y_fit, standardizers[feat], alpha=1.0)
        print(f"PBL1_FIT {feat}_ridge K={K} n={fit_X[feat].shape[0]} elapsed={time.perf_counter()-t0:.2f}s", flush=True)
    shuffle_meta = {}
    for shuf_seed in FIT_SEEDS:
        y_shuf = shuffle_targets_within_participant_age(
            y_fit, pnum_fit, d_fit, K, int(shuf_seed), rotation, seed)
        rid = f"C_ridge_shuffled_p{shuf_seed}"
        models[rid] = fit_ridge_with_standardizer(fit_X["C"], y_shuf, standardizers["C"], alpha=1.0)
        shuffle_meta[str(shuf_seed)] = {
            "key_schema": [9103, int(shuf_seed), int(rotation), int(seed), int(K), "participant_num"],
            "sum_target": float(np.sum(y_shuf)),
        }
    for feat in ("A", "B", "C"):
        for fit_seed in FIT_SEEDS:
            t0 = time.perf_counter()
            rid = f"{feat}_mlp_s{fit_seed}"
            models[rid] = fit_mlp_with_standardizer(
                fit_X[feat], y_fit, standardizers[feat], int(fit_seed), rotation, seed, K, device)
            print(f"PBL1_FIT {rid} K={K} elapsed={time.perf_counter()-t0:.2f}s", flush=True)

    # 3) Fixed expiration threshold selection on policy-fit only.
    tau, tau_doc = select_fixed_expiration(fit_data, K, fit_ids)
    print(f"PBL1_TAU rotation={rotation} seed={seed} K={K} selected={tau}", flush=True)

    # 4) Evaluation rows per participant and per-run metrics/actions.
    eval_runs = {}
    actions_store = {}
    # Pre-concatenate eval features for controller benchmarks after evaluation.
    eval_X_cat = {feat: np.concatenate([eval_data[p][f"features_{feat}"] for p in eval_ids], axis=0)
                  for feat in ("A", "B", "C")}
    eval_d_cat = np.concatenate([eval_data[p]["feature_d"] for p in eval_ids], axis=0)
    eval_delta_cat = np.concatenate([eval_data[p]["feature_delta"] for p in eval_ids], axis=0)
    n_eval_rows = int(eval_d_cat.shape[0])
    eval_branch_seconds = float(sum(eval_data[p]["timing"]["branch_seconds"] +
                                    eval_data[p]["timing"]["periodic_seconds"] for p in eval_ids))
    eval_episode_rows = int(sum(eval_data[p]["valid_mask"].sum() for p in eval_ids))

    # Build action grids and metrics for each participant/run.
    for p in eval_ids:
        data = eval_data[p]
        labels_keep = np.asarray(data["labels_keep"], dtype=np.int64)
        E, Kk = data["valid_mask"].shape
        assert Kk == K

        # Rule arms.
        rule_acts = {
            "always_plus": rule_actions(data, "always_plus"),
            "always_minus_after_acquisition": rule_actions(data, "always_minus_after_acquisition"),
            "fixed_expiration": rule_actions(data, "fixed_expiration", tau=tau),
            "lower_entropy": rule_actions(data, "lower_entropy"),
            "pointwise_ce_oracle": rule_actions(data, "pointwise_ce_oracle"),
        }
        run_actions = {rid: act for rid, act in rule_acts.items()}
        run_preds = {}
        for feat in ("A", "B", "C"):
            X = np.asarray(data[f"features_{feat}"], dtype=np.float64)
            rid = f"{feat}_ridge"
            pred = predict_ridge(models[rid], X)
            run_preds[rid] = pred
            run_actions[rid] = actions_from_predictions(data, pred)
            for fit_seed in FIT_SEEDS:
                rid = f"{feat}_mlp_s{fit_seed}"
                pred = predict_mlp(models[rid], X, device)
                run_preds[rid] = pred
                run_actions[rid] = actions_from_predictions(data, pred)
        for shuf_seed in FIT_SEEDS:
            rid = f"C_ridge_shuffled_p{shuf_seed}"
            pred = predict_ridge(models[rid], np.asarray(data["features_C"], dtype=np.float64))
            run_preds[rid] = pred
            run_actions[rid] = actions_from_predictions(data, pred)

        arm_of_run = {}
        for arm in ARM_SPECS:
            if arm in ("A_ridge", "B_ridge", "C_ridge", "fixed_expiration", "lower_entropy",
                       "always_plus", "always_minus_after_acquisition", "pointwise_ce_oracle"):
                arm_of_run[arm] = arm
            elif arm in ("A_mlp", "B_mlp", "C_mlp"):
                for fs in FIT_SEEDS:
                    arm_of_run[f"{arm}_s{fs}"] = arm
            elif arm == "C_ridge_shuffled":
                for fs in FIT_SEEDS:
                    arm_of_run[f"C_ridge_shuffled_p{fs}"] = arm
        # Evaluate all runs.
        for rid, act in run_actions.items():
            arm = arm_of_run[rid]
            selected = selected_logits_from_actions(data, act)
            met = compute_metrics_from_selected(selected, labels_keep, K)
            sw = switch_metrics(data, act)
            met.update(sw)
            if rid in run_preds:
                pred = run_preds[rid]
                harmful = np.asarray(data["feature_delta"], dtype=np.float64) < 0.0
                d_rows = np.asarray(data["feature_d"])
                score = -pred
                met["harmful_auroc_all"] = auroc_exact(score, harmful)
                sub = d_rows > 0
                met["harmful_auroc_subsequent"] = auroc_exact(score[sub], harmful[sub])
                met["pred_mean"] = float(np.mean(pred))
                met["pred_positive_fraction"] = float(np.mean(pred >= 0.0))
            else:
                met["harmful_auroc_all"] = None
                met["harmful_auroc_subsequent"] = None
            run_actions_ep = act
            actions_store[f"{rid}__{p}"] = full_actions_from_episode_actions(data, run_actions_ep)
            eval_runs.setdefault(rid, {"arm": arm, "per_participant": {}})
            eval_runs[rid]["per_participant"][p] = met

    # Attach run metadata and benchmark every run once over the eval-group rows.
    for rid, rec in eval_runs.items():
        arm = rec["arm"]
        spec = dict(ARM_SPECS[arm])
        model = models.get(rid)
        bench = benchmark_run(rid, rid, arm, spec, model, tau, device,
                              eval_X_cat, eval_d_cat, eval_delta_cat, eval_X_cat["B"], n_eval_rows)
        rec["model_type"] = spec["model_type"]
        rec["feature"] = spec.get("feature")
        rec["fit_seed"] = spec.get("seed")
        rec["benchmark"] = bench
        if model is not None and "coef" in model:
            rec["model_meta"] = {"alpha": float(model["alpha"]), "input_dim": int(model["input_dim"]),
                                 "coef_norm": float(np.linalg.norm(model["coef"])),
                                 "intercept": float(model["intercept"])}
        elif model is not None and "state_dict" in model:
            rec["model_meta"] = {"input_dim": int(model["input_dim"]), "hidden": [64, 32],
                                 "fit_seed": int(model["fit_seed"]),
                                 "torch_seed": int(model["torch_seed"]),
                                 "epochs": int(model["epochs"]), "batch_size": int(model["batch_size"]),
                                 "lr": float(model["lr"]), "weight_decay": float(model["weight_decay"])}
        else:
            rec["model_meta"] = None
        rec["flops"] = {
            "feature_extraction_flops_per_row": bench["feature_extraction_flops_per_row"],
            "controller_inference_flops_per_row": bench["controller_inference_flops_per_row"],
            "controller_total_flops_per_row": bench["controller_total_flops_per_row"],
            "diagnostic_branch_flops_per_row": diagnostic_branch_flops_per_row(K),
            "total_diagnostic_flops_per_row": int(bench["controller_total_flops_per_row"] +
                                                  diagnostic_branch_flops_per_row(K)),
        }

    config_doc = {
        "schema": "cmj-pbl1-private-config-v1",
        "rotation": int(rotation), "backbone_seed": int(seed), "K": int(K),
        "reference_offset": int(ref_offset), "protocol_sha256": PROTOCOL_SHA256,
        "checkpoint_path": ckpt_path, "checkpoint_sha256": ckpt_sha,
        "reference_params_sha256": REF_PARAMS_SHA256,
        "policy_fit_participants": fit_ids, "evaluation_participants": eval_ids,
        "n_fit_rows": int(y_fit.shape[0]), "n_eval_episode_rows": int(eval_episode_rows),
        "replay_meta": replay_meta,
        "standardizers": {k: {"mean": v["mean"].tolist(), "std": v["std"].tolist(),
                              "constant_columns": v["constant_columns"], "n_features": v["n_features"]}
                          for k, v in standardizers.items()},
        "fixed_expiration": tau_doc,
        "fixed_expiration_threshold": int(tau),
        "shuffle_metadata": shuffle_meta,
        "eval_timing": {
            "eval_branch_replay_seconds": float(eval_branch_seconds),
            "eval_episode_rows": int(eval_episode_rows),
            "diagnostic_branch_latency_ms_per_row": float(eval_branch_seconds * 1000.0 / max(1, eval_episode_rows)),
        },
        "runs": eval_runs,
    }
    if save:
        torch.save({
            "schema": "cmj-pbl1-models-v1",
            "rotation": int(rotation), "backbone_seed": int(seed), "K": int(K),
            "protocol_sha256": PROTOCOL_SHA256,
            "standardizers": {k: {"mean": v["mean"], "std": v["std"], "constant_columns": v["constant_columns"],
                                 "n_features": v["n_features"]} for k, v in standardizers.items()},
            "models": models,
            "fixed_expiration_threshold": int(tau),
            "fixed_expiration_ce": tau_doc,
            "shuffle_metadata": shuffle_meta,
        }, os.path.join(out_dir, "models_bundle.pt"))
        save_npz_atomic(os.path.join(out_dir, "actions.npz"), **actions_store)
        save_json_atomic(os.path.join(out_dir, "eval_results.json"), config_doc)
        done = {
            "schema": "cmj-pbl1-config-complete-v1",
            "rotation": int(rotation), "backbone_seed": int(seed), "K": int(K),
            "protocol_sha256": PROTOCOL_SHA256,
            "reference_offset": int(ref_offset),
            "checkpoint_sha256": ckpt_sha,
            "n_runs": int(len(eval_runs)),
            "config_elapsed_seconds": float(time.perf_counter() - t_config),
        }
        save_json_atomic(done_marker, done)
        config_doc["config_elapsed_seconds"] = done["config_elapsed_seconds"]
    else:
        config_doc["config_elapsed_seconds"] = float(time.perf_counter() - t_config)
    print(f"PBL1_CONFIG_DONE rotation={rotation} seed={seed} K={K} runs={len(eval_runs)} "
          f"elapsed={time.perf_counter()-t_config:.2f}s", flush=True)
    return config_doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotation", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=-1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--Ks", default="")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--profile", action="store_true")
    args = ap.parse_args()
    verify_protocol()
    # source-driven check of protocol hash; torch threads conservative
    torch.set_num_threads(4)
    device = torch.device(args.device if (torch.cuda.is_available() or args.device == "cpu") else "cpu")
    repo = WearDevRepository()
    Ks = [int(x) for x in args.Ks.split(",") if x] if args.Ks else list(KS)
    if args.profile:
        rotation, seed = 0, 2027
        rot = rotation_splits(rotation)
        prof_eval = sorted(rot["evaluation"], key=participant_num)[:1]
        prof_fit = sorted(rot["policy_fit"], key=participant_num)[:1]
        os.makedirs(os.path.join(PRIVATE_ROOT, "profile"), exist_ok=True)
        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        doc = run_config(rotation, seed, 10, device, repo, overwrite=True, save=False,
                         profile=True, profile_participants={"evaluation": prof_eval, "policy_fit": prof_fit})
        peak = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
        elapsed = time.perf_counter() - t0
        # Conservative scaling by total participant-config replay rows vs profile.
        full_rows = 0
        for r in range(4):
            rr = rotation_splits(r)
            ids = sorted(set(rr["evaluation"]) | set(rr["policy_fit"]), key=participant_num)
            for p in ids:
                T = int(EXPECTED_T[participant_num(p)])
                for K in KS:
                    for _s in SEEDS:
                        full_rows += 2 * ((T // K) * K)
        prof_rows = int(sum(v["T_keep"] for v in doc["replay_meta"].values()))
        # Profile elapsed includes one K=10 config on two participants for one seed;
        # full_rows already counts both K values, seeds, and participants across all rotations.
        scale = float(full_rows) / max(1.0, float(prof_rows))
        receipt = {
            "schema": "cmj-pbl1-profile-receipt-v1",
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "protocol_sha256": PROTOCOL_SHA256,
            "profile_config": {"rotation": 0, "backbone_seed": 2027, "K": 10,
                               "evaluation_participant_count": len(prof_eval),
                               "policy_fit_participant_count": len(prof_fit),
                               "participant_ids_withheld_in_public_receipt": True},
            "profile_elapsed_seconds": float(elapsed),
            "profile_replay_rows": int(prof_rows),
            "campaign_expected_replay_rows": int(full_rows),
            "conservative_time_scale_factor_rows": float(scale),
            "profile_peak_cuda_allocated_bytes": int(peak),
            "profile_runs": int(len(doc["runs"])),
            "profile_replay_parity": {"evaluation_participant": doc["replay_meta"][prof_eval[0]]["parity"],
                                      "policy_fit_participant": doc["replay_meta"][prof_fit[0]]["parity"]},
            "projected_full_replay_policy_seconds_conservative": float(elapsed * scale),
            "projected_full_gpu_hours_conservative_at_1gpu": float(elapsed * scale / 3600.0),
            "notes": "Profile uses same production code path on one eval + one policy-fit participant; conservative row scaling is a planning upper bound only. Full Slurm jobs use 12 rotation/seed tasks with 2 concurrent A6000 max.",
        }
        out = os.path.join(PBL1, "CMJ_PBL1_PROFILE_RECEIPT.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(receipt, f, indent=2); f.write("\n")
        print("PBL1_PROFILE_DONE", json.dumps(receipt), flush=True)
        return
    if args.rotation < 0 or args.seed < 0:
        raise SystemExit("--rotation and --seed required unless --profile")
    for K in Ks:
        run_config(int(args.rotation), int(args.seed), int(K), device, repo,
                   overwrite=bool(args.overwrite), save=True)


if __name__ == "__main__":
    main()
