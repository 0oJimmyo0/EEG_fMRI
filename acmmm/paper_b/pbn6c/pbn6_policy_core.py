#!/usr/bin/env python3
"""PB-N6C/N6D deployable policy core: time-specific C1/C2/C3, OOF backward
induction, ablations, sparse closed-loop evaluation and fixed-reference diagnostics.

Production code (policy/target/feature/metrics); PB-N6E checker is independent.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import json
import os
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
P6A = os.path.abspath(os.path.join(HERE, "..", "pbn6a"))
if P6A not in sys.path:
    sys.path.insert(0, P6A)
from pbn6_core import *  # noqa: E402,F401,F403

ALPHA = 1.0
MLP_VARIANT_ID = 3  # C3 variant id per frozen protocol
E2_DIM = 1460
E1_DIM = 730
NO_GRU_DIM = 1204

ARM_SPECS = {
    "C1": {"kind": "rolling_utility_ridge", "variant": "e2", "model_type": "ridge", "oof": False, "deployable": True},
    "C2": {"kind": "sequential_advantage_ridge", "variant": "e2", "model_type": "ridge", "oof": True, "deployable": True},
    "C3": {"kind": "sequential_advantage_mlp", "variant": "e2", "model_type": "mlp", "oof": True, "deployable": True},
    "C2_E1_only": {"kind": "sequential_advantage_ridge", "variant": "e1", "model_type": "ridge", "oof": True, "deployable": True},
    "C2_no_GRU": {"kind": "sequential_advantage_ridge", "variant": "no_gru", "model_type": "ridge", "oof": True, "deployable": True},
    "C2_delayed": {"kind": "sequential_advantage_ridge", "variant": "e2_delayed", "model_type": "ridge", "oof": True, "deployable": True},
    "C2_shuffled": {"kind": "sequential_advantage_ridge", "variant": "e2", "model_type": "ridge", "oof": True, "deployable": True, "shuffled": True},
    "myopic_ridge": {"kind": "myopic_ridge", "variant": "e2", "model_type": "ridge", "oof": False, "deployable": True},
}


# ---------------------------------------------------------------------------
# Participant policy feature preparation
# ---------------------------------------------------------------------------

def prepare_policy_participant(model: torch.nn.Module, rotation: int, seed: int,
                               participant: str, repo: WearDevRepository, K: int,
                               ref_offset: int, device, compute_losses: bool = True) -> dict:
    arr = participant_arrays(rotation, participant, repo, K)
    T_keep = arr["T_keep"]; B = arr["B"]; K = int(K)
    hist = build_reference_history(model, rotation, participant, repo, K, ref_offset, compute_targets=False)
    if hist["T_keep"] != T_keep or hist["n_blocks"] != B:
        raise RuntimeError("reference history shape mismatch")
    inertial_blocks = np.asarray(hist["inertial_blocks"], dtype=np.float32)  # B,K,600
    visual_blocks = np.asarray(hist["visual_blocks"], dtype=np.float32)      # B,K,2048
    h_before = np.asarray(hist["h_before"], dtype=np.float32)               # B,128
    prev_age = np.asarray(hist["prev_age_before"], dtype=np.int64)          # B
    diff_blocks = np.asarray(arr["diff_norm"], dtype=np.float64).reshape(B, K)
    start_age = np.minimum(prev_age + 1, 10).astype(np.float64)[:, None]
    e1 = np.concatenate([
        start_age,
        h_before.astype(np.float64),
        inertial_blocks[:, 0, :].astype(np.float64),
        diff_blocks[:, 0:1],
    ], axis=1)  # B,730
    prefix_h = prefix_hidden_all(model, inertial_blocks, h_before, prev_age)  # B,K,128 float32
    cur = []
    for t in range(K - 1):
        age_t = np.minimum(prev_age + 1 + t, 10).astype(np.float64)[:, None]
        cur.append(np.concatenate([
            prefix_h[:, t, :].astype(np.float64),
            inertial_blocks[:, t, :].astype(np.float64),
            diff_blocks[:, t:t + 1],
            age_t,
        ], axis=1))  # B,730
    L = None
    if compute_losses:
        L = np.asarray(candidate_losses_for_blocks(
            model, hist["inertial_blocks"], hist["visual_blocks"], hist["h_before"],
            hist["prev_age_before"], hist["labels_blocks"], K,
        ), dtype=np.float64)
    return {
        "participant": participant, "pnum": pnum(participant), "B": int(B), "T_keep": int(T_keep),
        "e1": e1, "cur": cur, "L": L,
        "labels": np.asarray(arr["labels"], dtype=np.int64),
        "diff": np.asarray(arr["diff_norm"], dtype=np.float64),
        "inertial": np.asarray(arr["inertial"], dtype=np.float32),
        "visual": np.asarray(arr["visual"], dtype=np.float32),
        "hist": {
            "inertial_blocks": inertial_blocks, "visual_blocks": visual_blocks,
            "h_before": h_before, "prev_age_before": prev_age,
            "labels_blocks": np.asarray(hist["labels_blocks"], dtype=np.int64),
        },
    }


def variant_features_from_parts(e1: np.ndarray, cur: List[np.ndarray], variant: str, t: int, K: int) -> np.ndarray:
    if variant == "e2":
        return np.concatenate([e1, cur[int(t)]], axis=1)
    if variant == "e2_delayed":
        return np.concatenate([e1, cur[max(0, int(t) - 1)]], axis=1)
    if variant == "e1":
        return e1
    if variant == "no_gru":
        e1_ng = np.concatenate([e1[:, 0:1], e1[:, 129:730]], axis=1)
        cur_ng = np.concatenate([cur[int(t)][:, 128:730]], axis=1)
        return np.concatenate([e1_ng, cur_ng], axis=1)
    raise ValueError(f"unknown variant {variant}")


def build_variant_matrices(records: List[dict], variant: str, K: int) -> List[np.ndarray]:
    """Concatenate raw feature matrices across sorted records for times 0..K-2."""
    e1_all = np.concatenate([r["e1"] for r in records], axis=0)
    cur_all = [np.concatenate([r["cur"][t] for r in records], axis=0) for t in range(K - 1)]
    return [variant_features_from_parts(e1_all, cur_all, variant, t, K) for t in range(K - 1)]


def slices_for_records(records: List[dict]) -> List[dict]:
    out = []; off = 0
    for r in records:
        n = int(r["B"])
        out.append({"participant": r["participant"], "pnum": int(r["pnum"]), "start": int(off), "end": int(off + n)})
        off += n
    return out


def shuffle_loss_vectors(records: List[dict], seed: int, rotation: int, K: int) -> Tuple[List[np.ndarray], List[dict]]:
    parts = []; logs = []
    for r in records:
        n = int(r["B"])
        key = [6201, int(seed), int(rotation), int(K), int(r["pnum"])]
        perm = np.random.default_rng(np.random.SeedSequence(key)).permutation(n)
        parts.append(r["L"][perm])
        logs.append({"participant": r["participant"], "participant_num": int(r["pnum"]), "n_blocks": n,
                     "seed_sequence": key, "rng": "numpy.random.default_rng(numpy.random.SeedSequence([6201, seed, rotation, K, participant_num]))",
                     "permutation_sha256": hashlib.sha256(np.asarray(perm, dtype=np.int64).tobytes()).hexdigest()})
    return parts, logs


# ---------------------------------------------------------------------------
# Scalers / ridge / MLP fitting and prediction
# ---------------------------------------------------------------------------

def _fit_standardizer_np(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray(X, dtype=np.float64)
    mean = np.mean(x, axis=0, dtype=np.float64)
    var = np.maximum(np.mean(x * x, axis=0, dtype=np.float64) - mean * mean, 0.0)
    std = np.sqrt(var)
    std = np.where(std == 0.0, 1.0, std)
    return mean.astype(np.float64), std.astype(np.float64)


def fit_ridge_model(X_raw: np.ndarray, Y_raw: np.ndarray, device, meta: dict, alpha: float = ALPHA) -> dict:
    """Primal ridge alpha=1 fit_intercept=True on fit-only standardized inputs (float64)."""
    X = np.asarray(X_raw, dtype=np.float64)
    Y = np.asarray(Y_raw, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    N, d = X.shape; C = Y.shape[1]
    Xt = torch.as_tensor(X, dtype=torch.float64, device=device)
    Yt = torch.as_tensor(Y, dtype=torch.float64, device=device)
    mean = Xt.mean(dim=0)
    var = torch.clamp((Xt * Xt).mean(dim=0) - mean * mean, min=0.0)
    std = torch.sqrt(var)
    std = torch.where(std == 0.0, torch.ones_like(std), std)
    Xs = (Xt - mean) / std
    mx = Xs.mean(dim=0)
    Xc = Xs - mx
    ybar = Yt.mean(dim=0)
    XtX = Xc.T @ Xc + float(alpha) * torch.eye(d, dtype=torch.float64, device=device)
    Xty = Xc.T @ (Yt - ybar[None, :])
    chol = torch.linalg.cholesky(XtX)
    W = torch.cholesky_solve(Xty, chol)
    intercept = ybar - mx @ W
    model = {
        "type": "ridge",
        "alpha": float(alpha), "fit_intercept": True,
        "input_dim": int(d), "output_dim": int(C),
        "mean": mean.detach().cpu().numpy().astype(np.float64),
        "std": std.detach().cpu().numpy().astype(np.float64),
        "coef": W.detach().cpu().numpy().astype(np.float64),  # d,C
        "intercept": intercept.detach().cpu().numpy().astype(np.float64),  # C
        "meta": meta,
    }
    del Xt, Yt, Xs, Xc, XtX, Xty, chol, W
    return model


def predict_ridge_model(model: dict, X_raw: np.ndarray) -> np.ndarray:
    X = np.asarray(X_raw, dtype=np.float64)
    if X.ndim == 1:
        X = X[None, :]
    Xs = (X - model["mean"][None, :]) / model["std"][None, :]
    return (Xs @ model["coef"] + model["intercept"][None, :]).astype(np.float64)


class MLP1(nn.Module):
    def __init__(self, input_dim: int, hidden1: int = 128, hidden2: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(input_dim), hidden1), nn.ReLU(),
            nn.Linear(hidden1, hidden2), nn.ReLU(),
            nn.Linear(hidden2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def mlp_seed_key(seed: int, rotation: int, K: int, t: int, aux_key: int, variant_id: int = MLP_VARIANT_ID) -> List[int]:
    return [6304, int(seed), int(rotation), int(K), int(variant_id), int(t), int(aux_key)]


def mlp_epoch_key(seed: int, rotation: int, K: int, t: int, aux_key: int, epoch: int, variant_id: int = MLP_VARIANT_ID) -> List[int]:
    return [6303, int(seed), int(rotation), int(K), int(variant_id), int(t), int(aux_key), int(epoch)]


def fit_mlp_model(X_raw: np.ndarray, y_raw: np.ndarray, device, meta: dict) -> dict:
    X = np.asarray(X_raw, dtype=np.float64)
    y = np.asarray(y_raw, dtype=np.float64)
    N, d = X.shape
    mean, std = _fit_standardizer_np(X)
    Xs = ((X - mean[None, :]) / std[None, :]).astype(np.float32)
    yt = torch.as_tensor(y, dtype=torch.float32, device=device)
    Xt = torch.as_tensor(Xs, dtype=torch.float32, device=device)
    seed = int(meta["seed"]); rotation = int(meta["rotation"]); K = int(meta["K"])
    t = int(meta["t"]); aux_key = int(meta["aux_key"]); variant_id = int(meta.get("variant_id", MLP_VARIANT_ID))
    model_seed_key = mlp_seed_key(seed, rotation, K, t, aux_key, variant_id)
    ts = seed_torch_for_pbn6(model_seed_key)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(ts)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(ts)
    model = MLP1(d).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4, foreach=False)
    for epoch in range(1, 21):
        rng = np.random.default_rng(np.random.SeedSequence(mlp_epoch_key(seed, rotation, K, t, aux_key, epoch, variant_id)))
        perm = rng.permutation(N)
        for s in range(0, N, 256):
            idx = torch.as_tensor(perm[s:s + 256], dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            pred = model(Xt[idx])
            loss = torch.mean((pred - yt[idx]) ** 2)
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite PB-N6C MLP loss")
            loss.backward()
            opt.step()
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    out = {
        "type": "mlp_scalar", "input_dim": int(d), "output_dim": 1,
        "mean": mean, "std": std,
        "state_dict": state,
        "model_seed_key": model_seed_key, "model_torch_seed": int(ts),
        "epoch_rng_key_template": [6303, seed, rotation, K, variant_id, t, aux_key, "epoch_1..20"],
        "meta": meta,
    }
    del model, opt, Xt, yt
    return out


def predict_mlp_model(model: dict, X_raw: np.ndarray, device, loaded: Optional[nn.Module] = None) -> np.ndarray:
    X = np.asarray(X_raw, dtype=np.float64)
    if X.ndim == 1:
        X = X[None, :]
    Xs = ((X - model["mean"][None, :]) / model["std"][None, :]).astype(np.float32)
    obj = loaded
    if obj is None:
        obj = MLP1(model["input_dim"]).to(device)
        obj.load_state_dict(model["state_dict"]); obj.eval()
    outs = []
    with torch.no_grad():
        for s in range(0, Xs.shape[0], 4096):
            xt = torch.as_tensor(Xs[s:s + 4096], dtype=torch.float32, device=device)
            outs.append(obj(xt).detach().cpu().numpy().astype(np.float64))
    return np.concatenate(outs, axis=0).reshape(-1, 1)


def fit_scalar_model(X_raw: np.ndarray, y_raw: np.ndarray, model_type: str, device, meta: dict) -> dict:
    if model_type == "ridge":
        return fit_ridge_model(X_raw, y_raw, device, meta)
    if model_type == "mlp":
        return fit_mlp_model(X_raw, y_raw, device, meta)
    raise ValueError(model_type)


def predict_scalar_model(model: dict, X_raw: np.ndarray, device, loaded: Optional[nn.Module] = None) -> np.ndarray:
    if model["type"] == "ridge":
        return predict_ridge_model(model, X_raw)[:, 0]
    if model["type"] == "mlp_scalar":
        return predict_mlp_model(model, X_raw, device, loaded=loaded)[:, 0]
    raise ValueError(model["type"])


# ---------------------------------------------------------------------------
# Policy fitting: C1, C2/C3, ablations, myopic
# ---------------------------------------------------------------------------

def fit_c1_rolling(X_by_t: List[np.ndarray], L_fit: np.ndarray, K: int, device,
                   seed: int, rotation: int, ref_offset: int) -> dict:
    final_models = []
    for t in range(K - 1):
        Y = np.stack([L_fit[:, j] - L_fit[:, K - 1] for j in range(t, K - 1)], axis=1)
        meta = {"arm": "C1", "seed": seed, "rotation": rotation, "K": K, "t": t,
                "target": "remaining L_j - L_(K-1), j=t..K-2; final relative loss 0",
                "fit_participants": "all policy_fit"}
        model = fit_ridge_model(X_by_t[t], Y, device, meta, alpha=ALPHA)
        final_models.append(model)
    return {
        "arm": "C1", "kind": "rolling_utility_ridge", "variant": "e2", "model_type": "ridge",
        "K": int(K), "rotation": int(rotation), "seed": int(seed), "reference_offset": int(ref_offset),
        "final_models": final_models, "aux_models": None, "oof_targets": None,
        "fold_membership": None,
    }


def fit_oof_backward_arm(arm: str, variant: str, model_type: str, X_by_t: List[np.ndarray],
                         L_fit: np.ndarray, slices: List[dict], K: int, device,
                         seed: int, rotation: int, ref_offset: int) -> dict:
    fit_pnums = sorted(int(s["pnum"]) for s in slices)
    Nfit = int(L_fit.shape[0])
    oof_targets = {t: np.zeros(Nfit, dtype=np.float64) for t in range(K - 1)}
    aux_models = {}
    fold_membership = {}
    meta_common = {"arm": arm, "seed": int(seed), "rotation": int(rotation), "K": int(K),
                   "variant": variant, "model_type": model_type}
    for sl_p in sorted(slices, key=lambda x: int(x["pnum"])):
        pnum_ex = int(sl_p["pnum"]); pname = sl_p["participant"]
        other = [s for s in slices if int(s["pnum"]) != pnum_ex]
        S_idx = np.concatenate([np.arange(int(s["start"]), int(s["end"]), dtype=np.int64) for s in other])
        N_S = int(S_idx.size)
        L_S = L_fit[S_idx]
        J_next = np.full(N_S, K - 1, dtype=np.int64)
        aux_p = {}
        for t in range(K - 2, -1, -1):
            y = L_S[np.arange(N_S), J_next] - L_S[:, t]
            X_st = X_by_t[t][S_idx]
            meta = {**meta_common, "t": t, "fold_excluded_participant_num": pnum_ex,
                    "fit_participants": [int(s["pnum"]) for s in sorted(other, key=lambda x: int(x["pnum"]))],
                    "n_fit_blocks": N_S, "held_out_participant": pname, "aux_key": pnum_ex,
                    "target": "OOF backward-induction D_t=L_(J_(t+1))-L_t"}
            model = fit_scalar_model(X_st, y, model_type, device, meta)
            aux_p[t] = model
            pred = predict_scalar_model(model, X_st, device)
            acquire = pred > 0.0
            J_next = np.where(acquire, t, J_next).astype(np.int64)
        # generate held-out p targets from auxiliary suffix policies (no held-out fit use)
        s0, e0 = int(sl_p["start"]), int(sl_p["end"]); Bp = e0 - s0
        L_p = L_fit[s0:e0]
        J_start = {K - 1: np.full(Bp, K - 1, dtype=np.int64)}
        for u in range(K - 2, -1, -1):
            pred_u = predict_scalar_model(aux_p[u], X_by_t[u][s0:e0], device)
            J_start[u] = np.where(pred_u > 0.0, u, J_start[u + 1]).astype(np.int64)
        for t in range(K - 1):
            Jt1 = J_start[t + 1]
            oof_targets[t][s0:e0] = L_p[np.arange(Bp), Jt1] - L_p[:, t]
        aux_models[pnum_ex] = aux_p
        fold_membership[pnum_ex] = {
            "held_out_participant": pname, "held_out_participant_num": pnum_ex,
            "held_out_blocks": int(Bp),
            "aux_fit_participant_nums": [int(s["pnum"]) for s in sorted(other, key=lambda x: int(x["pnum"]))],
            "aux_fit_participant_names": [s["participant"] for s in sorted(other, key=lambda x: int(x["pnum"]))],
            "aux_n_fit_blocks": N_S, "held_out_in_aux": False,
            "scalers_fit_only_on_aux": True,
        }
    # final deployment models on pooled OOF targets from all policy-fit participants
    final_models = []
    for t in range(K - 1):
        meta = {**meta_common, "t": t, "aux_key": 0, "fit_participants": fit_pnums,
                "n_fit_blocks": Nfit, "fold": "final_deployment_pooled_oof",
                "target": "pooled OOF D_t targets from all policy_fit participants"}
        final_models.append(fit_scalar_model(X_by_t[t], oof_targets[t], model_type, device, meta))
    return {
        "arm": arm, "kind": ARM_SPECS[arm]["kind"], "variant": variant, "model_type": model_type,
        "K": int(K), "rotation": int(rotation), "seed": int(seed), "reference_offset": int(ref_offset),
        "final_models": final_models, "aux_models": aux_models, "oof_targets": oof_targets,
        "fold_membership": fold_membership, "fit_participant_order": [int(s["pnum"]) for s in sorted(slices, key=lambda x: int(x["pnum"]))],
    }


def fit_myopic_arm(X_by_t: List[np.ndarray], L_fit: np.ndarray, slices: List[dict], K: int,
                   device, seed: int, rotation: int, ref_offset: int) -> dict:
    final_models = []
    for t in range(K - 1):
        y = L_fit[:, K - 1] - L_fit[:, t]
        meta = {"arm": "myopic_ridge", "seed": int(seed), "rotation": int(rotation), "K": int(K),
                "t": t, "target": "L_(K-1)-L_t direct myopic ridge", "fit_participants": [int(s["pnum"]) for s in slices],
                "aux_key": 0}
        final_models.append(fit_ridge_model(X_by_t[t], y, device, meta, alpha=ALPHA))
    return {
        "arm": "myopic_ridge", "kind": "myopic_ridge", "variant": "e2", "model_type": "ridge",
        "K": int(K), "rotation": int(rotation), "seed": int(seed), "reference_offset": int(ref_offset),
        "final_models": final_models, "aux_models": None, "oof_targets": None, "fold_membership": None,
    }


def fit_arm(arm: str, fit_records: List[dict], K: int, device, seed: int, rotation: int,
            ref_offset: int, shuffled_loss_log: Optional[List[dict]] = None) -> dict:
    spec = ARM_SPECS[arm]
    slices = slices_for_records(fit_records)
    L_fit = np.concatenate([r["L"] for r in fit_records], axis=0).astype(np.float64)
    shuffle_log_used = None
    if spec.get("shuffled", False):
        parts, logs = shuffle_loss_vectors(fit_records, seed, rotation, K)
        L_fit = np.concatenate(parts, axis=0).astype(np.float64)
        shuffle_log_used = logs
    X_by_t = build_variant_matrices(fit_records, spec["variant"], K)
    if spec["kind"] == "rolling_utility_ridge":
        bundle = fit_c1_rolling(X_by_t, L_fit, K, device, seed, rotation, ref_offset)
    elif spec["kind"] == "myopic_ridge":
        bundle = fit_myopic_arm(X_by_t, L_fit, slices, K, device, seed, rotation, ref_offset)
    else:
        bundle = fit_oof_backward_arm(arm, spec["variant"], spec["model_type"], X_by_t, L_fit,
                                      slices, K, device, seed, rotation, ref_offset)
    bundle["shuffled"] = bool(spec.get("shuffled", False))
    bundle["shuffle_log"] = shuffle_log_used
    bundle["alpha"] = ALPHA
    bundle["standardization"] = "fit-only per-column mean/population std, std==0 replaced by 1; ridge training-centered intercept"
    bundle["feature_dim"] = int(X_by_t[0].shape[1])
    bundle["X_by_t"] = None
    return bundle


# ---------------------------------------------------------------------------
# Deployment predictors
# ---------------------------------------------------------------------------

class PolicyPredictor:
    def __init__(self, bundle: dict, device):
        self.arm = bundle["arm"]; self.kind = bundle["kind"]; self.variant = bundle["variant"]
        self.model_type = bundle["model_type"]; self.K = int(bundle["K"]); self.device = device
        self.final_models = bundle["final_models"]
        self.mlp_objs = {}
        if self.model_type == "mlp":
            for t, m in enumerate(self.final_models):
                obj = MLP1(m["input_dim"]).to(device)
                obj.load_state_dict(m["state_dict"]); obj.eval()
                self.mlp_objs[t] = obj

    def predict_batch(self, t: int, X_raw: np.ndarray) -> np.ndarray:
        m = self.final_models[int(t)]
        if m["type"] == "ridge":
            return predict_ridge_model(m, X_raw)
        if m["type"] == "mlp_scalar":
            return predict_mlp_model(m, X_raw, self.device, loaded=self.mlp_objs[int(t)])
        raise ValueError(m["type"])

    def decide(self, feats: LegalDecisionFeatures) -> Tuple[bool, dict]:
        t = int(feats.t)
        x = feats.variant_vector(self.variant)
        pred = self.predict_batch(t, x[None, :])  # 1,C or 1,1
        if self.kind == "rolling_utility_ridge":
            rel = np.concatenate([pred[0].astype(np.float64), np.zeros(1, dtype=np.float64)])
            j_rel = earliest_argmin(rel)
            chosen_offset = t + j_rel
            acquire = (j_rel == 0)
            return bool(acquire), {"t": t, "pred_rel_losses": rel.tolist(), "earliest_min_offset": int(chosen_offset), "acquire_now": bool(acquire)}
        # sequential advantage / myopic
        s = float(pred[0, 0])
        acquire = s > 0.0
        return bool(acquire), {"t": t, "pred_advantage": s, "acquire_now": bool(acquire)}


def fixed_reference_actions(bundle: dict, X_by_t: List[np.ndarray], device) -> np.ndarray:
    """Vectorized decisions on fixed reference-history features (optimistic diagnostic)."""
    K = int(bundle["K"]); kind = bundle["kind"]; model_type = bundle["model_type"]
    B = int(X_by_t[0].shape[0])
    actions = np.full(B, -1, dtype=np.int64)
    active = np.ones(B, dtype=bool)
    for t in range(K - 1):
        idx = np.where(active)[0]
        if idx.size == 0:
            break
        m = bundle["final_models"][t]
        if model_type == "ridge":
            pred = predict_ridge_model(m, X_by_t[t][idx])
        else:
            pred = predict_mlp_model(m, X_by_t[t][idx], device)
        if kind == "rolling_utility_ridge":
            aug = np.concatenate([pred, np.zeros((pred.shape[0], 1), dtype=np.float64)], axis=1)
            rel = np.argmin(aug, axis=1)
            acq = rel == 0
        else:
            acq = pred[:, 0] > 0.0
        acq_idx = idx[acq]
        actions[acq_idx] = t
        active[acq_idx] = False
    actions[active] = K - 1
    return actions


# ---------------------------------------------------------------------------
# Calibration summaries (training/OOF prediction vs realized supervised target)
# ---------------------------------------------------------------------------

def calibration_summary(bundle: dict, fit_records: List[dict], K: int, device) -> dict:
    arm = bundle["arm"]; kind = bundle["kind"]; variant = bundle["variant"]
    X_by_t = build_variant_matrices(fit_records, variant, K)
    L_fit = np.concatenate([r["L"] for r in fit_records], axis=0).astype(np.float64)
    out = {"arm": arm, "definition": "final-model predictions on policy-fit blocks vs realized supervised target (OOF target for OOF arms; direct target for C1/myopic/shuffled supervised target for shuffled arm); descriptive only", "per_t": {}}
    if kind == "rolling_utility_ridge":
        all_pred = []; all_real = []
        for t in range(K - 1):
            pred = predict_ridge_model(bundle["final_models"][t], X_by_t[t])
            Y = np.stack([L_fit[:, j] - L_fit[:, K - 1] for j in range(t, K - 1)], axis=1)
            all_pred.append(pred.reshape(-1)); all_real.append(Y.reshape(-1))
            out["per_t"][str(t)] = {
                "n_blocks": int(pred.shape[0]), "n_candidates": int(pred.shape[1]),
                "mean_pred": float(pred.mean()), "mean_realized": float(Y.mean()),
                "mse": float(np.mean((pred - Y) ** 2)),
                "sign_agreement": float(np.mean((pred > 0) == (Y > 0))),
            }
        ap = np.concatenate(all_pred); ar = np.concatenate(all_real)
        out["overall"] = {"n_entries": int(ap.size), "mean_pred": float(ap.mean()), "mean_realized": float(ar.mean()),
                          "mse": float(np.mean((ap - ar) ** 2)), "sign_agreement": float(np.mean((ap > 0) == (ar > 0)))}
        return out
    # scalar arms
    all_p = []; all_r = []
    for t in range(K - 1):
        m = bundle["final_models"][t]
        if bundle["model_type"] == "ridge":
            pred = predict_ridge_model(m, X_by_t[t])[:, 0]
        else:
            pred = predict_mlp_model(m, X_by_t[t], device)[:, 0]
        if bundle.get("aux_models") is not None:
            y = bundle["oof_targets"][t]
        elif arm == "myopic_ridge":
            y = L_fit[:, K - 1] - L_fit[:, t]
        else:
            y = bundle["oof_targets"][t] if bundle.get("oof_targets") is not None else (L_fit[:, K - 1] - L_fit[:, t])
        all_p.append(pred); all_r.append(y)
        out["per_t"][str(t)] = {
            "n_blocks": int(pred.size), "mean_pred": float(pred.mean()), "mean_realized": float(y.mean()),
            "mse": float(np.mean((pred - y) ** 2)),
            "sign_agreement": float(np.mean((pred > 0) == (y > 0))),
            "pred_acquire_fraction": float(np.mean(pred > 0)),
            "realized_positive_fraction": float(np.mean(y > 0)),
            "acquire_brier": float(np.mean(((pred > 0).astype(np.float64) - (y > 0).astype(np.float64)) ** 2)),
        }
    ap = np.concatenate(all_p); ar = np.concatenate(all_r)
    out["overall"] = {
        "n_decisions": int(ap.size), "mean_pred": float(ap.mean()), "mean_realized": float(ar.mean()),
        "mse": float(np.mean((ap - ar) ** 2)),
        "sign_agreement": float(np.mean((ap > 0) == (ar > 0))),
        "pred_acquire_fraction": float(np.mean(ap > 0)),
        "realized_positive_fraction": float(np.mean(ar > 0)),
        "acquire_brier": float(np.mean(((ap > 0).astype(np.float64) - (ar > 0).astype(np.float64)) ** 2)),
    }
    return out


# ---------------------------------------------------------------------------
# Closed-loop sparse evaluation and diagnostics
# ---------------------------------------------------------------------------

def transition_diagnostics(logits_out: np.ndarray, labels: np.ndarray, K: int) -> dict:
    T = labels.shape[0]; B = T // int(K)
    lb = labels.reshape(B, int(K))
    trans = np.any(lb[:, 1:] != lb[:, :-1], axis=1)
    out = {"n_blocks": int(B), "n_transition_blocks": int(trans.sum()), "n_nontransition_blocks": int((~trans).sum()),
           "transition_fraction": float(trans.mean()) if B else None}
    for name, mask in (("transition", trans), ("nontransition", ~trans)):
        if bool(mask.any()):
            rows = np.repeat(mask, int(K))
            m = evaluate_logits(logits_out[rows], labels[rows])
            out[name] = {"n_blocks": int(mask.sum()), "n_rows": int(rows.sum()),
                         "ce": float(m["ce"]), "accuracy": float(m["accuracy"]),
                         "macro_f1_19": float(m["macro_f1_19"]),
                         "foreground_macro_f1_18": float(m["foreground_macro_f1_18"])}
        else:
            out[name] = None
    return out


def evaluate_closed_loop(model, predictor: PolicyPredictor, arm: str, rotation: int, participant: str,
                         repo: WearDevRepository, K: int, device, arrays: dict,
                         logits_out_path: Optional[str] = None, actions_out_path: Optional[str] = None) -> dict:
    K = int(K)
    inertial = arrays["inertial"]; visual = arrays["visual"]; diff = arrays["diff_norm"]
    labels = arrays["labels"]; B = int(arrays["B"]); T_keep = int(arrays["T_keep"])
    decider = DeployableBlockDecider(model, inertial, diff, device)
    store = SparseVisualStore(visual, device)
    hidden = torch.zeros((1, 1, 128), dtype=torch.float32, device=device)
    prev_age = 10
    logits_out = np.zeros((T_keep, 19), dtype=np.float32)
    actions = np.zeros(B, dtype=np.int64)
    t_all = time.perf_counter()
    decider_time = 0.0; query_time = 0.0; exec_time = 0.0; queries = 0
    for bi in range(B):
        b = bi * K
        def decide(feats):
            nonlocal query_time, queries
            queries += 1
            q0 = time.perf_counter()
            acq, info = predictor.decide(feats)
            query_time += time.perf_counter() - q0
            return acq, info
        d0 = time.perf_counter()
        action, dhist = decider.run_block_decisions(b, K, hidden, prev_age, decide)
        decider_time += time.perf_counter() - d0
        actions[bi] = int(action)
        e0 = time.perf_counter()
        lg, hnew, auth = sparse_block_forward(model, store, inertial[b:b + K], hidden, prev_age,
                                              int(action), list(range(b, b + K)))
        exec_time += time.perf_counter() - e0
        if auth != b + int(action):
            raise RuntimeError("sparse authorization mismatch")
        logits_out[b:b + K] = lg
        hidden = hnew
        prev_age = int(prev_age_after_block(K, np.array([int(action)]))[0])
    total_wall = time.perf_counter() - t_all
    met = evaluate_logits(logits_out, labels)
    metrics = {k: float(met[k]) for k in ("ce", "accuracy", "macro_f1_19", "foreground_macro_f1_18")}
    metrics["n_rows"] = int(met["n_rows"])
    counts = np.bincount(actions, minlength=K).astype(np.int64)
    expected_auth = [bi * K + int(actions[bi]) for bi in range(B)]
    authorized_exact = bool(list(store.fetch_indices) == expected_auth and store.proj_rows == B and store.proj_calls == B)
    sparse = {
        "visual_count": int(B), "one_authorized_read_per_block": True,
        "visual_rows_fetched": int(len(store.fetch_indices)), "visual_feature_bytes_fetched": int(store.bytes_fetched),
        "expected_authorized_bytes_cached_float32": int(B * 2048 * 4),
        "fetch_indices_authorized_exact": authorized_exact,
        "fetch_calls": int(store.fetch_calls), "projection_rows": int(store.proj_rows), "projection_calls": int(store.proj_calls),
    }
    offset_dist = (counts.astype(np.float64) / float(B)).tolist() if B else [0.0] * K
    forced_fraction = float(counts[K - 1] / B) if B else None
    runtime = {
        "decision_blocks": int(B), "decision_queries": int(queries),
        "avg_queries_per_block": float(queries / B) if B else None,
        "controller_wall_seconds": float(decider_time), "controller_query_wall_seconds": float(query_time),
        "block_execution_wall_seconds": float(exec_time), "total_wall_seconds": float(total_wall),
        "wall_seconds_per_block": float(total_wall / B) if B else None,
    }
    transition = transition_diagnostics(logits_out, labels, K)
    if logits_out_path:
        os.makedirs(os.path.dirname(logits_out_path), exist_ok=True)
        np.save(logits_out_path, logits_out.astype(np.float32))
    if actions_out_path:
        os.makedirs(os.path.dirname(actions_out_path), exist_ok=True)
        np.save(actions_out_path, actions.astype(np.int64))
    return {
        "metrics": metrics,
        "visual_count": int(B), "n_rows": int(T_keep),
        "offset_counts": counts.tolist(), "offset_distribution": offset_dist,
        "forced_final_fraction": forced_fraction,
        "ordered_actions": actions.astype(np.int64),
        "sparse_accounting": sparse,
        "controller_overhead": runtime,
        "transition_diagnostics": transition,
        "logits_shape": [int(T_keep), 19],
    }


def evaluate_fixed_reference(model, bundle: dict, variant: str, rotation: int, participant: str,
                             eval_record: dict, K: int, device) -> dict:
    X_by_t = build_variant_matrices([eval_record], variant, K)
    actions = fixed_reference_actions(bundle, X_by_t, device)
    hist = eval_record["hist"]
    logits_bk = replay_selected_blocks(
        model, hist["inertial_blocks"], hist["visual_blocks"], hist["h_before"],
        hist["prev_age_before"], hist["labels_blocks"], actions,
    )
    logits = logits_bk.reshape(-1, 19)
    labels = hist["labels_blocks"].reshape(-1)
    met = evaluate_logits(logits, labels)
    metrics = {k: float(met[k]) for k in ("ce", "accuracy", "macro_f1_19", "foreground_macro_f1_18")}
    metrics["n_rows"] = int(met["n_rows"])
    B = int(eval_record["B"])
    counts = np.bincount(actions, minlength=K).astype(np.int64)
    return {
        "metrics": metrics, "visual_count": int(B), "n_rows": int(eval_record["T_keep"]),
        "offset_counts": counts.tolist(),
        "offset_distribution": (counts.astype(np.float64) / float(B)).tolist() if B else [0.0] * K,
        "forced_final_fraction": float(counts[K - 1] / B) if B else None,
        "mode": "fixed_reference_history_optimistic_diagnostic",
    }


def save_bundle(path: str, bundle: dict) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    to_save = {k: v for k, v in bundle.items() if not str(k).startswith("_")}
    tmp = path + ".tmp"
    torch.save(to_save, tmp)
    os.replace(tmp, path)
    return sha256_file(path)
