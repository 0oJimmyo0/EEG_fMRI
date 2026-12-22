#!/usr/bin/env python3
"""PB-N6B information-availability diagnostics E0-E5 (held-out ridge per pair).

Separate diagnostic path only; never imported by deployable PB-N6C/D policies.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
P6A = os.path.abspath(os.path.join(HERE, "..", "pbn6a"))
if P6A not in sys.path:
    sys.path.insert(0, P6A)
from pbn6_core import *  # noqa: E402,F401,F403

EVIDENCE = ["E0", "E1", "E2", "E2_delay", "E3", "E4", "E5"]
SHUFFLED_EVIDENCE = ["E0", "E1", "E2", "E2_delay", "E3", "E4"]
ALPHA = 1.0
STD_FLOOR_CONST = 1.0


def shuffle_key(seed: int, rotation: int, K: int, participant_num: int) -> List[int]:
    return [6201, int(seed), int(rotation), int(K), int(participant_num)]


def shuffle_permutation(seed: int, rotation: int, K: int, participant_num: int, n: int) -> np.ndarray:
    rng = np.random.default_rng(np.random.SeedSequence(shuffle_key(seed, rotation, K, participant_num)))
    return rng.permutation(int(n))


def pairs_for_K(K: int) -> List[Tuple[int, int]]:
    return [(a, b) for a in range(int(K)) for b in range(a + 1, int(K))]


def pair_key(a: int, b: int) -> str:
    return f"{int(a)}_{int(b)}"


def prepare_participant(model, rotation: int, seed: int, participant: str,
                        repo: WearDevRepository, K: int, ref_offset: int, device) -> dict:
    arr = participant_arrays(rotation, participant, repo, K)
    T_keep = arr["T_keep"]; B = arr["B"]
    hist = build_reference_history(model, rotation, participant, repo, K, ref_offset, compute_targets=False)
    if hist["T_keep"] != T_keep or hist["n_blocks"] != B:
        raise RuntimeError("reference history shape mismatch")
    L = candidate_losses_for_blocks(
        model, hist["inertial_blocks"], hist["visual_blocks"], hist["h_before"],
        hist["prev_age_before"], hist["labels_blocks"], K,
    )
    prefix_h = prefix_hidden_all(model, hist["inertial_blocks"], hist["h_before"], hist["prev_age_before"])
    # verify candidate loss parity with direct per-candidate forward on first/last block sample
    diff_blocks = arr["diff_norm"].reshape(B, K)
    return {
        "participant": participant, "pnum": pnum(participant), "B": int(B), "T_keep": int(T_keep),
        "L": np.asarray(L, dtype=np.float64),
        "start_age": np.minimum(np.asarray(hist["prev_age_before"], dtype=np.int64) + 1, 10).astype(np.float64)[:, None],
        "h_before": np.asarray(hist["h_before"], dtype=np.float64),
        "inertial_start": np.asarray(hist["inertial_blocks"][:, 0, :], dtype=np.float64),
        "diff_start": np.asarray(diff_blocks[:, 0:1], dtype=np.float64),
        "prefix_h": np.asarray(prefix_h, dtype=np.float64),
        "inertial_blocks": np.asarray(arr["inertial"], dtype=np.float32).reshape(B, K, 600),
        "visual_blocks": np.asarray(arr["visual"], dtype=np.float32).reshape(B, K, 2048),
        "diff_blocks": np.asarray(diff_blocks, dtype=np.float64),
        "prev_age_before": np.asarray(hist["prev_age_before"], dtype=np.int64),
    }


def concat_records(records: List[dict], keys: List[str]) -> dict:
    out = {}
    for key in keys:
        vals = [r[key] for r in records]
        out[key] = np.concatenate(vals, axis=0)
    out["slices"] = []
    off = 0
    for r in records:
        n = int(r["B"])
        out["slices"].append({"participant": r["participant"], "pnum": int(r["pnum"]), "start": int(off), "end": int(off + n)})
        off += n
    return out


def to_torch_f64(x: np.ndarray, device) -> torch.Tensor:
    t = torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float64, device=device)
    return t


def fit_only_standardize(Xtr_raw: np.ndarray, Xte_raw: np.ndarray, device) -> Tuple[torch.Tensor, torch.Tensor, dict]:
    """Fit-only per-column standardization, constant scales replaced by 1, then train centering."""
    Xtr = to_torch_f64(Xtr_raw, device)
    Xte = to_torch_f64(Xte_raw, device)
    mean = Xtr.mean(dim=0)
    ex2 = (Xtr * Xtr).mean(dim=0)
    var = torch.clamp(ex2 - mean * mean, min=0.0)
    std = torch.sqrt(var)
    const_mask = std == 0
    std = torch.where(const_mask, torch.ones_like(std), std)
    Ztr_s = (Xtr - mean) / std
    m = Ztr_s.mean(dim=0)
    Ztr = Ztr_s - m
    Zte = (Xte - mean) / std - m
    del Xtr, Xte
    info = {
        "n_features": int(Xtr_raw.shape[1]),
        "constant_columns": int(const_mask.sum().item()),
        "std_scale_replaced_by_one_count": int(const_mask.sum().item()),
        "train_mean_min": float(mean.min().item()), "train_mean_max": float(mean.max().item()),
        "std_nonconst_min": float(std[~const_mask].min().item()) if bool((~const_mask).any()) else None,
    }
    return Ztr, Zte, info


def gram_torch(Z: torch.Tensor) -> torch.Tensor:
    return Z @ Z.T


def dual_solve_predict(G: torch.Tensor, parts_tr: List[torch.Tensor], parts_te: List[torch.Tensor],
                       Y_np: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    """Algebraically equivalent dual ridge with intercept (centered standardized design)."""
    N = int(G.shape[0])
    device = G.device
    Y = torch.as_tensor(np.asarray(Y_np, dtype=np.float64), dtype=torch.float64, device=device)
    if Y.ndim == 1:
        Y = Y[:, None]
    if Y.shape[0] != N:
        raise ValueError("target row mismatch")
    eye = torch.eye(N, dtype=torch.float64, device=device)
    chol = torch.linalg.cholesky(G + float(alpha) * eye)
    ybar = Y.mean(dim=0)
    A = torch.cholesky_solve(Y - ybar[None, :], chol)  # N x R
    M = int(parts_te[0].shape[0])
    pred = ybar[None, :].repeat(M, 1)
    for Ztr, Zte in zip(parts_tr, parts_te):
        W = Ztr.T @ A
        pred = pred + Zte @ W
    del chol, A
    return pred.detach().cpu().numpy().astype(np.float64)


def fit_e5_pair(Dtr: np.ndarray, Deval: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    """Ridge on exact D_ab scalar feature (fit-only standardized, constant scale->1)."""
    x = np.asarray(Dtr, dtype=np.float64)[:, None]
    xt = np.asarray(Deval, dtype=np.float64)[:, None]
    y = np.asarray(Dtr, dtype=np.float64)
    mean = x.mean(axis=0)
    var = np.maximum(np.mean(x * x, axis=0) - mean * mean, 0.0)
    std = np.sqrt(var)
    std[std == 0] = 1.0
    xs = (x - mean) / std
    m = xs.mean(axis=0)
    xc = xs - m
    ybar = float(y.mean())
    num = float((xc[:, 0] * (y - ybar)).sum())
    den = float((xc[:, 0] * xc[:, 0]).sum()) + float(alpha)
    coef = num / den
    xts = (xt - mean) / std - m
    return (ybar + xts[:, 0] * coef).astype(np.float64)


def pair_metrics(pred: np.ndarray, D: np.ndarray) -> dict:
    pred = np.asarray(pred, dtype=np.float64); D = np.asarray(D, dtype=np.float64)
    n = int(D.size)
    if n == 0 or pred.shape != D.shape:
        raise ValueError("metric array shape mismatch")
    final_a = pred > 0.0
    gain = np.where(final_a, D, 0.0)
    oracle_gain = np.maximum(D, 0.0)
    regret = oracle_gain - gain
    err = pred - D
    sse = float(np.sum(err * err))
    meanD = float(np.mean(D))
    sst = float(np.sum((D - meanD) ** 2))
    correct = (final_a == (D > 0.0))
    absD = np.abs(D)
    sum_abs = float(np.sum(absD))
    util_w = float(np.sum(absD * correct) / sum_abs) if sum_abs > 0.0 else None
    return {
        "n_blocks": n,
        "realized_gain": float(np.mean(gain)),
        "oracle_gain": float(np.mean(oracle_gain)),
        "regret": float(np.mean(regret)),
        "mse": float(np.mean(err * err)),
        "sse": sse,
        "sst_within_pair": sst,
        "r2_within_pair": float(1.0 - sse / sst) if sst > 0.0 else None,
        "sign_accuracy": float(np.mean(correct)),
        "utility_weighted_sign_accuracy": util_w,
        "sum_abs_D": sum_abs,
        "tie_D_count": int(np.count_nonzero(D == 0.0)),
        "tie_pred_count": int(np.count_nonzero(pred == 0.0)),
        "tie_D_fraction": float(np.mean(D == 0.0)),
        "tie_pred_fraction": float(np.mean(pred == 0.0)),
    }


def aggregate_participant_pairs(pair_metrics_by_pair: Dict[str, dict], pairs: List[Tuple[int, int]], a_positive: bool) -> dict:
    sel = [pair_key(a, b) for a, b in pairs if ((a > 0) == bool(a_positive))]
    if not sel:
        return {"n_pairs": 0, "defined": False}
    ms = [pair_metrics_by_pair[k] for k in sel]
    out = {"n_pairs": len(ms), "defined": True}
    for key in ("realized_gain", "oracle_gain", "regret", "mse", "sign_accuracy", "tie_D_fraction", "tie_pred_fraction"):
        out[key] = float(np.mean([m[key] for m in ms]))
    util_vals = [m["utility_weighted_sign_accuracy"] for m in ms if m["utility_weighted_sign_accuracy"] is not None]
    out["utility_weighted_sign_accuracy"] = float(np.mean(util_vals)) if util_vals else None
    out["utility_weighted_defined_pairs"] = len(util_vals)
    # pooled within-pair R2 over selected pairs
    sse = float(sum(m["sse"] for m in ms)); sst = float(sum(m["sst_within_pair"] for m in ms))
    out["pooled_within_pair_r2"] = float(1.0 - sse / sst) if sst > 0.0 else None
    out["pooled_within_pair_sse"] = sse; out["pooled_within_pair_sst"] = sst
    # mean pair-level R2 where defined
    r2s = [m["r2_within_pair"] for m in ms if m["r2_within_pair"] is not None]
    out["mean_pair_within_r2"] = float(np.mean(r2s)) if r2s else None
    out["r2_defined_pairs"] = len(r2s)
    out["tie_D_count"] = int(sum(m["tie_D_count"] for m in ms))
    out["tie_pred_count"] = int(sum(m["tie_pred_count"] for m in ms))
    out["n_blocks_total"] = int(sum(m["n_blocks"] for m in ms))
    return out


def run_for_K(args, specs: dict, K: int, model, repo, device) -> dict:
    rotation = int(args.rotation); seed = int(args.seed)
    rot = rotations()[rotation]
    ref_offset = int(specs[f"rotation{rotation}_seed{seed}_K{K}"]["reference_offset"])
    fit_ids = list(rot["policy_fit"]); eval_ids = list(rot["evaluation"])
    t0 = time.time()
    fit_recs = []; eval_recs = []
    for p in sorted(fit_ids, key=pnum):
        fit_recs.append(prepare_participant(model, rotation, seed, p, repo, K, ref_offset, device))
    for p in sorted(eval_ids, key=pnum):
        eval_recs.append(prepare_participant(model, rotation, seed, p, repo, K, ref_offset, device))
    keys_core = ["L", "start_age", "h_before", "inertial_start", "diff_start", "prefix_h",
                 "inertial_blocks", "visual_blocks", "diff_blocks", "prev_age_before"]
    fit = concat_records(fit_recs, keys_core)
    ev = concat_records(eval_recs, keys_core)
    fit_L_meta = [(r["participant"], int(r["pnum"]), int(r["B"]), r["L"]) for r in fit_recs]
    del fit_recs, eval_recs
    gc.collect()
    Ntr = int(fit["L"].shape[0]); Nte = int(ev["L"].shape[0])
    K = int(K)
    pairs = pairs_for_K(K)
    pid_pair = {(a, b): i for i, (a, b) in enumerate(pairs)}
    # Within-participant shuffled training whole-block loss vectors, exact RNG key.
    L_train_shuf_parts = []
    shuffle_log = []
    for (p_name, p_num, n, Lp) in fit_L_meta:
        n = int(n)
        key = shuffle_key(seed, rotation, K, p_num)
        perm = shuffle_permutation(seed, rotation, K, p_num, n)
        L_train_shuf_parts.append(Lp[perm])
        shuffle_log.append({"participant": p_name, "participant_num": int(p_num), "n_blocks": n,
                            "rng": "numpy.random.default_rng(numpy.random.SeedSequence([6201, seed, rotation, K, participant_num]))",
                            "seed_sequence": key, "permutation_sha256": sha256_permutation(perm)})
    L_train = fit["L"]
    L_train_shuf = np.concatenate(L_train_shuf_parts, axis=0)
    L_eval = ev["L"]
    # Prediction arrays (P, Nte) for each evidence and mode
    preds = {e: {} for e in EVIDENCE}
    for e in EVIDENCE:
        preds[e]["true"] = np.full((len(pairs), Nte), np.nan, dtype=np.float64)
    for e in SHUFFLED_EVIDENCE:
        preds[e]["shuffled"] = np.full((len(pairs), Nte), np.nan, dtype=np.float64)
    feature_infos = {}
    # ---- E0 / E1 designs (independent of pair/a) ----
    # E0 core start_age; pair/timing cols constant per pair -> standardize to zero, omitted algebraically.
    Z_e0_tr, Z_e0_te, info0 = fit_only_standardize(fit["start_age"], ev["start_age"], device)
    feature_infos["E0"] = {**info0, "dim_with_pair_cols": 4, "pair_cols_constant_zeroed": 3}
    G_e0 = gram_torch(Z_e0_tr)
    # RHS all pairs true/shuf
    Y0_cols = []; tags0 = []
    for mode, Lsrc in (("true", L_train), ("shuffled", L_train_shuf)):
        for pi, (a, b) in enumerate(pairs):
            Y0_cols.append(Lsrc[:, b] - Lsrc[:, a]); tags0.append((mode, pi))
    Y0 = np.stack(Y0_cols, axis=1)
    P0 = dual_solve_predict(G_e0, [Z_e0_tr], [Z_e0_te], Y0)
    for ci, (mode, pi) in enumerate(tags0):
        preds["E0"][mode][pi] = P0[:, ci]
    del G_e0, P0, Y0
    gc.collect()
    # E1 core [start_age(1), h_before(128), inertial_start(600), diff_start(1)] =730; +3 pair cols ->733
    X1_tr = np.concatenate([fit["start_age"], fit["h_before"], fit["inertial_start"], fit["diff_start"]], axis=1)
    X1_te = np.concatenate([ev["start_age"], ev["h_before"], ev["inertial_start"], ev["diff_start"]], axis=1)
    Z_e1_tr, Z_e1_te, info1 = fit_only_standardize(X1_tr, X1_te, device)
    del X1_tr, X1_te
    feature_infos["E1"] = {**info1, "dim_with_pair_cols": 733, "pair_cols_constant_zeroed": 3}
    G_e1 = gram_torch(Z_e1_tr)
    Y1_cols = []; tags1 = []
    for mode, Lsrc in (("true", L_train), ("shuffled", L_train_shuf)):
        for pi, (a, b) in enumerate(pairs):
            Y1_cols.append(Lsrc[:, b] - Lsrc[:, a]); tags1.append((mode, pi))
    Y1 = np.stack(Y1_cols, axis=1)
    P1 = dual_solve_predict(G_e1, [Z_e1_tr], [Z_e1_te], Y1)
    for ci, (mode, pi) in enumerate(tags1):
        preds["E1"][mode][pi] = P1[:, ci]
    del P1, Y1
    gc.collect()
    # ---- Flat block features: inertial K*600, visual K*2048, fit-only standardized separately ----
    X_in_tr = fit["inertial_blocks"].reshape(Ntr, -1)
    X_in_te = ev["inertial_blocks"].reshape(Nte, -1)
    Z_in_tr, Z_in_te, info_in = fit_only_standardize(X_in_tr, X_in_te, device)
    del X_in_tr, X_in_te
    G_in = gram_torch(Z_in_tr)
    X_vis_tr = fit["visual_blocks"].reshape(Ntr, -1)
    X_vis_te = ev["visual_blocks"].reshape(Nte, -1)
    Z_vis_tr, Z_vis_te, info_vis = fit_only_standardize(X_vis_tr, X_vis_te, device)
    del X_vis_tr, X_vis_te
    G_vis = gram_torch(Z_vis_tr)
    feature_infos["flat_inertial"] = info_in
    feature_infos["flat_visual"] = info_vis
    gc.collect()
    # ---- E2/E2_delay/E3/E4 loop over current evidence index t=0..K-2 ----
    # E2_delay pair a maps to t'=max(0,a-1); reuse E2 design t'.
    for t in range(K - 1):
        age_tr = np.minimum(fit["prev_age_before"] + 1 + t, 10).astype(np.float64)[:, None]
        age_te = np.minimum(ev["prev_age_before"] + 1 + t, 10).astype(np.float64)[:, None]
        Xcur_tr = np.concatenate([
            fit["prefix_h"][:, t, :], fit["inertial_blocks"][:, t, :],
            fit["diff_blocks"][:, t:t + 1], age_tr,
        ], axis=1)
        Xcur_te = np.concatenate([
            ev["prefix_h"][:, t, :], ev["inertial_blocks"][:, t, :],
            ev["diff_blocks"][:, t:t + 1], age_te,
        ], axis=1)
        Zcur_tr, Zcur_te, info_cur = fit_only_standardize(Xcur_tr, Xcur_te, device)
        del Xcur_tr, Xcur_te
        G_cur = gram_torch(Zcur_tr)
        feature_infos[f"current_t{t}"] = info_cur
        # Build tags for E2 design at t and E2_delay designs mapping to t.
        tags_e2 = []
        for mode, Lsrc in (("true", L_train), ("shuffled", L_train_shuf)):
            # E2 pairs with a=t
            for b in range(t + 1, K):
                pi = pid_pair[(t, b)]
                tags_e2.append(("E2", mode, pi, b, t))
            # E2_delay pairs with max(0,a-1)=t
            if t == 0:
                delay_as = [a for a in (0, 1) if 0 <= a <= K - 2]
            else:
                delay_as = [t + 1] if (t + 1) <= K - 2 else []
            for a in delay_as:
                for b in range(a + 1, K):
                    pi = pid_pair[(a, b)]
                    tags_e2.append(("E2_delay", mode, pi, b, a))
        Y_e2 = np.stack([ (L_train_shuf[:, b] - L_train_shuf[:, a]) if mode == "shuffled" else (L_train[:, b] - L_train[:, a])
                          for (_, mode, pi, b, a) in tags_e2 ], axis=1)
        # E2 design parts: E1 + current_t
        P_e2 = dual_solve_predict(G_e1 + G_cur, [Z_e1_tr, Zcur_tr], [Z_e1_te, Zcur_te], Y_e2)
        for ci, (evname, mode, pi, b, a) in enumerate(tags_e2):
            preds[evname][mode][pi] = P_e2[:, ci]
        del P_e2, Y_e2
        # E3 design: E2 + inertial flat
        tags_e3 = []
        for mode, Lsrc in (("true", L_train), ("shuffled", L_train_shuf)):
            for b in range(t + 1, K):
                tags_e3.append((mode, pid_pair[(t, b)], b))
        if tags_e3:
            Y_e3 = np.stack([ (L_train_shuf[:, b] - L_train_shuf[:, t]) if mode == "shuffled" else (L_train[:, b] - L_train[:, t])
                              for (mode, pi, b) in tags_e3 ], axis=1)
            G_e3 = G_e1 + G_cur + G_in
            P_e3 = dual_solve_predict(G_e3, [Z_e1_tr, Zcur_tr, Z_in_tr], [Z_e1_te, Zcur_te, Z_in_te], Y_e3)
            for ci, (mode, pi, b) in enumerate(tags_e3):
                preds["E3"][mode][pi] = P_e3[:, ci]
            del P_e3, Y_e3, G_e3
        # E4 design: E3 + visual flat
        if tags_e3:
            Y_e4 = np.stack([ (L_train_shuf[:, b] - L_train_shuf[:, t]) if mode == "shuffled" else (L_train[:, b] - L_train[:, t])
                              for (mode, pi, b) in tags_e3 ], axis=1)
            G_e4 = G_e1 + G_cur + G_in + G_vis
            P_e4 = dual_solve_predict(G_e4, [Z_e1_tr, Zcur_tr, Z_in_tr, Z_vis_tr],
                                      [Z_e1_te, Zcur_te, Z_in_te, Z_vis_te], Y_e4)
            for ci, (mode, pi, b) in enumerate(tags_e3):
                preds["E4"][mode][pi] = P_e4[:, ci]
            del P_e4, Y_e4, G_e4
        del G_cur, Zcur_tr, Zcur_te
        gc.collect()
    # ---- E5 exact D_ab scalar privileged diagnostic ----
    for pi, (a, b) in enumerate(pairs):
        Dtr = L_train[:, b] - L_train[:, a]
        Dev = L_eval[:, b] - L_eval[:, a]
        preds["E5"]["true"][pi] = fit_e5_pair(Dtr, Dev)
    # ---- metrics per participant/pair/evidence/mode ----
    metrics = {}
    for evname in EVIDENCE:
        modes = ["true"] + (["shuffled"] if evname in SHUFFLED_EVIDENCE else [])
        metrics[evname] = {}
        for mode in modes:
            arr = preds[evname][mode]
            if not np.isfinite(arr).all():
                raise RuntimeError(f"unfilled predictions {evname} {mode}")
            metrics[evname][mode] = {}
            for sl in ev["slices"]:
                p = sl["participant"]; s = int(sl["start"]); e = int(sl["end"])
                Lp = L_eval[s:e]
                pm = {}
                for pi, (a, b) in enumerate(pairs):
                    D = Lp[:, b] - Lp[:, a]
                    pm[pair_key(a, b)] = pair_metrics(arr[pi, s:e], D)
                metrics[evname][mode][p] = pm
    # ---- participant aggregates a>0 and a=0 ----
    part_agg = {}
    for evname in EVIDENCE:
        modes = ["true"] + (["shuffled"] if evname in SHUFFLED_EVIDENCE else [])
        part_agg[evname] = {}
        for mode in modes:
            part_agg[evname][mode] = {}
            for sl in ev["slices"]:
                p = sl["participant"]
                pp = metrics[evname][mode][p]
                part_agg[evname][mode][p] = {
                    "a_positive_primary": aggregate_participant_pairs(pp, pairs, True),
                    "a_zero_control": aggregate_participant_pairs(pp, pairs, False),
                }
    # prediction npz private
    feat_dir = os.path.join(P6_PRIV, "features"); os.makedirs(feat_dir, exist_ok=True)
    npz_path = os.path.join(feat_dir, f"B_rotation{rotation}_seed{seed}_K{K}_preds.npz")
    save = {
        "pairs": np.asarray(pairs, dtype=np.int64),
        "eval_losses": L_eval.astype(np.float64),
        "train_losses": L_train.astype(np.float64),
        "eval_slices_start": np.asarray([sl["start"] for sl in ev["slices"]], dtype=np.int64),
        "eval_slices_end": np.asarray([sl["end"] for sl in ev["slices"]], dtype=np.int64),
    }
    for evname in EVIDENCE:
        for mode, arr in preds[evname].items():
            save[f"pred__{evname}__{mode}"] = arr.astype(np.float64)
    np.savez(npz_path, **save)
    npz_sha = sha256_file(npz_path)
    out = {
        "schema": "cmj-pbn6b-private-diagnostics-v1",
        "rotation": rotation, "seed": seed, "K": K,
        "reference_offset": ref_offset,
        "policy_fit_participants": [p for p in sorted(fit_ids, key=pnum)],
        "evaluation_participants": [p for p in sorted(eval_ids, key=pnum)],
        "n_fit_blocks": Ntr, "n_eval_blocks": Nte,
        "pairs": [list(x) for x in pairs],
        "evidence_classes": EVIDENCE, "shuffled_evidence_classes": SHUFFLED_EVIDENCE,
        "feature_dims_with_pair_cols": {"E0": 4, "E1": 733, "E2": 1463, "E2_delay": 1463,
                                        "E3": 1463 + K * 600, "E4": 1463 + K * 600 + K * 2048, "E5": 1},
        "feature_infos": feature_infos,
        "shuffle_keys": shuffle_log,
        "ridge": {"alpha": ALPHA, "fit_intercept": True,
                  "standardization": "fit-only per-column mean/population std; constant std(=0) scaled by 1; train-centered after standardization; pair/timing constant columns algebraically zero omitted"},
        "prediction_npz": npz_path, "prediction_npz_sha256": npz_sha,
        "metrics_per_pair_private": metrics,
        "participant_aggregates": part_agg,
        "elapsed_seconds_for_K": float(time.time() - t0),
    }
    return out


def sha256_permutation(perm: np.ndarray) -> str:
    import hashlib
    return hashlib.sha256(np.asarray(perm, dtype=np.int64).tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotation", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--K", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    torch.use_deterministic_algorithms(True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    dev = torch.device(args.device if (torch.cuda.is_available() or args.device == "cpu") else "cpu")
    out_path = os.path.join(P6_PRIV, "receipts", f"B_rotation{args.rotation}_seed{args.seed}.json")
    if os.path.exists(out_path) and not args.overwrite and args.K == 0:
        print("B_EXISTS", out_path, flush=True); return
    model, _, ckpt_path = load_frozen_model(args.rotation, args.seed, device=dev)
    repo = WearDevRepository()
    specs = load_reference_params_file()["entries"]
    doc = {"schema": "cmj-pbn6b-multi-private-v1", "rotation": args.rotation, "seed": args.seed,
           "checkpoint_sha256": sha256_file(ckpt_path), "budgets": {}}
    if os.path.exists(out_path) and args.K != 0 and not args.overwrite:
        doc = json.load(open(out_path))
    Ks = [int(args.K)] if args.K else [5, 10]
    for K in Ks:
        t0 = time.time()
        print(f"N6B_START rotation={args.rotation} seed={args.seed} K={K} device={dev}", flush=True)
        res = run_for_K(args, specs, K, model, repo, dev)
        doc["budgets"][str(K)] = res
        print(f"N6B_DONE rotation={args.rotation} seed={args.seed} K={K} elapsed={time.time()-t0:.1f}s", flush=True)
        if args.K:
            # write per-K temp receipt when single K profiling
            p = os.path.join(P6_PRIV, "receipts", f"B_rotation{args.rotation}_seed{args.seed}_K{K}.json")
            save_json(p, res)
    doc["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save_json(out_path, doc)
    print("N6B_SAVED", out_path, flush=True)


if __name__ == "__main__":
    main()
