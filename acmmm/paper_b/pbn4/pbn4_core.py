#!/usr/bin/env python3
"""PB-N4 exchange-value learning core: reference histories, targets, policies, rollouts."""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import hashlib
import json
import math
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
for rel in ("../pbn3b", "../pbn3c", "../pbn3d"):
    p = os.path.abspath(os.path.join(HERE, rel))
    if p not in sys.path:
        sys.path.insert(0, p)

from pbn3c_model import TemporalBackbone  # noqa: E402
from pbn3c_rollout import (  # noqa: E402
    forward_sequence_with_visual_index, forward_sequence_with_visual_index_states,
    new_zero_hidden,
)
from pbn3c_data import (  # noqa: E402
    PBN3C_PRIV, load_standardized, make_periodic_mask, retained_len,
    age_inputs_from_mask, pre_acquisition_age_from_mask,
)
from pbn3c_metrics import evaluate_logits, log_softmax_np  # noqa: E402
from pbn3d_baselines import ParticipantSlice, load_frozen_model  # noqa: E402
from pbn3b_data import EXPECTED_T, WearDevRepository, rotations, sha256_file  # noqa: E402

PBN4_PRIV = os.path.join(PBN3C_PRIV.replace("pbn3c", "pbn4"))
PBN3D_PRIV = os.path.join(PBN3C_PRIV.replace("pbn3c", "pbn3d"))
REF_PARAMS_PATH = os.path.join(PBN3D_PRIV, "reference_policy_params.json")
STD_FLOOR = 1e-6


def model_device(model):
    for p in model.parameters():
        return p.device
    return torch.device("cpu")


def load_reference_params_file():
    if not os.path.isfile(REF_PARAMS_PATH):
        raise FileNotFoundError("frozen PB-N3D reference params missing")
    return json.load(open(REF_PARAMS_PATH, encoding="utf-8"))


def get_ref_params(rotation, seed, K):
    d = load_reference_params_file()
    return d["entries"][f"rotation{rotation}_seed{seed}_K{K}"]


def block_age_matrix(K, prev_age_before, chosen_offsets):
    """Age input for each local block row given incoming prev_age_before and chosen offset j."""
    K = int(K)
    prev = np.asarray(prev_age_before, dtype=np.int64)
    chosen = np.asarray(chosen_offsets, dtype=np.int64)
    if prev.ndim != 1 or chosen.shape != prev.shape:
        raise ValueError("prev_age/chosen shape mismatch")
    B = prev.shape[0]
    age = np.zeros((K, B), dtype=np.float32)
    for r in range(K):
        before = r < chosen
        at = r == chosen
        after = r > chosen
        av = np.zeros(B, dtype=np.int64)
        av[before] = np.minimum(prev[before] + 1 + r, 10)
        av[at] = 0
        av[after] = np.minimum(r - chosen[after], 10)
        age[r] = av.astype(np.float32)
    return age


def prev_age_after_block(K, chosen_offsets):
    c = np.asarray(chosen_offsets, dtype=np.int64)
    return np.minimum(int(K) - 1 - c, 10).astype(np.int64)


def block_ce_from_logits(logits_bk, labels_bk):
    """Per-block mean CE (float64). logits (B,K,19), labels (B,K)."""
    x = np.asarray(logits_bk, dtype=np.float64)
    y = np.asarray(labels_bk, dtype=np.int64)
    if x.ndim != 3 or x.shape[2] != 19 or x.shape[:2] != y.shape:
        raise ValueError("logits/labels shape mismatch")
    B, K, _ = x.shape
    m = np.max(x, axis=2, keepdims=True)
    shifted = x - m
    lse = np.log(np.sum(np.exp(shifted), axis=2, keepdims=True))
    logp = shifted - lse
    vals = -np.take_along_axis(logp, y[:, :, None], axis=2)[:, :, 0]
    return vals.mean(axis=1)


def replay_selected_blocks(model, inertial_blocks, visual_blocks, h_before, prev_age_before, labels_blocks, chosen_offsets, block_chunk=2048):
    """Batched replay of complete K-row blocks from identical incoming states.

    inertial_blocks (B,K,600), visual_blocks (B,K,2048), h_before (B,128),
    prev_age_before (B,), chosen_offsets (B,), labels not used for inference.
    Returns logits np.float32 (B,K,19).
    """
    dev = model_device(model)
    K = int(inertial_blocks.shape[1])
    B = int(inertial_blocks.shape[0])
    chosen = np.asarray(chosen_offsets, dtype=np.int64)
    prev = np.asarray(prev_age_before, dtype=np.int64)
    if chosen.shape != (B,) or prev.shape != (B,):
        raise ValueError("chosen/prev shape mismatch")
    outs = []
    with torch.no_grad():
        for s in range(0, B, int(block_chunk)):
            e = min(B, s + int(block_chunk))
            b = e - s
            x = torch.as_tensor(np.asarray(inertial_blocks[s:e], dtype=np.float32), device=dev).permute(1, 0, 2).contiguous()
            v = torch.as_tensor(np.asarray(visual_blocks[s:e], dtype=np.float32), device=dev).permute(1, 0, 2).contiguous()
            mask_bk = np.zeros((b, K), dtype=np.float32)
            mask_bk[np.arange(b), chosen[s:e]] = 1.0
            mask = torch.as_tensor(mask_bk.T, dtype=torch.float32, device=dev)
            age = torch.as_tensor(block_age_matrix(K, prev[s:e], chosen[s:e]), dtype=torch.float32, device=dev)
            h0 = torch.as_tensor(np.asarray(h_before[s:e], dtype=np.float32), device=dev).view(1, b, -1).contiguous()
            logits, _ = model(x, v, mask, age, h0)
            outs.append(logits.permute(1, 0, 2).detach().cpu().numpy().astype(np.float32, copy=False))
    return np.concatenate(outs, axis=0)


def candidate_losses_for_blocks(model, inertial_blocks, visual_blocks, h_before, prev_age_before, labels_blocks, K):
    B = int(inertial_blocks.shape[0])
    losses = np.zeros((B, int(K)), dtype=np.float64)
    for j in range(int(K)):
        logits = replay_selected_blocks(model, inertial_blocks, visual_blocks, h_before, prev_age_before, labels_blocks, np.full(B, j, dtype=np.int64))
        losses[:, j] = block_ce_from_logits(logits, labels_blocks)
    return losses


def compute_diff_norm(inertial, rows):
    x = np.asarray(inertial, dtype=np.float64)
    out = np.zeros(len(rows), dtype=np.float64)
    for i, b in enumerate(rows):
        if int(b) == 0:
            out[i] = 0.0
        else:
            out[i] = float(np.linalg.norm(x[int(b)] - x[int(b) - 1]))
    return out


def build_reference_history(model, rotation: int, participant: str, repo: WearDevRepository, K: int, ref_offset: int, compute_targets: bool = True):
    """Reference periodic rollout history, complete-block inputs and candidate targets."""
    K = int(K)
    T = EXPECTED_T[int(participant.split("_")[1])]
    T_keep = retained_len(T, K)
    inertial = load_standardized(rotation, participant, "inertial")[:T_keep]
    visual = load_standardized(rotation, participant, "visual")[:T_keep]
    labels = repo.get_labels(participant)[:T_keep]
    mask = make_periodic_mask(T_keep, K, int(ref_offset))
    idx = np.where(mask == 1, np.arange(T_keep, dtype=np.int64), -1)
    _, hseq, _ = forward_sequence_with_visual_index_states(model, inertial, visual, idx, chunk_rows=128)
    age_after = age_inputs_from_mask(mask)
    B = T_keep // K
    bs = np.arange(0, T_keep, K, dtype=np.int64)
    h_before = np.zeros((B, 128), dtype=np.float32)
    if B > 1:
        h_before[1:] = hseq[bs[1:] - 1]
    prev_age_before = np.zeros(B, dtype=np.int64)
    prev_age_before[0] = 10
    if B > 1:
        prev_age_before[1:] = age_after[bs[1:] - 1]
    pre_age = np.minimum(prev_age_before + 1, 10).astype(np.float64)
    diff_norm = compute_diff_norm(inertial, bs)
    base_pre = np.concatenate([
        h_before.astype(np.float32),
        inertial[bs].astype(np.float32),
        diff_norm.astype(np.float32)[:, None],
        pre_age.astype(np.float32)[:, None],
    ], axis=1).astype(np.float32)
    inertial_blocks = inertial.reshape(B, K, 600).astype(np.float32, copy=False)
    visual_blocks = visual.reshape(B, K, 2048).astype(np.float32, copy=False)
    labels_blocks = labels.reshape(B, K).astype(np.int64, copy=False)
    out = {
        "participant": participant, "rotation": int(rotation), "K": K, "ref_offset": int(ref_offset),
        "T_keep": int(T_keep), "n_blocks": int(B), "base_pre": base_pre,
        "inertial_blocks": inertial_blocks, "visual_blocks": visual_blocks,
        "labels_blocks": labels_blocks, "h_before": h_before,
        "prev_age_before": prev_age_before, "diff_norm_blocks": diff_norm,
        "pre_age_blocks": pre_age,
    }
    if compute_targets:
        losses = candidate_losses_for_blocks(model, inertial_blocks, visual_blocks, h_before, prev_age_before, labels_blocks, K)
        out["delta"] = losses[:, int(ref_offset)][:, None] - losses
    return out


def collect_reference_policy_data(model, rotation: int, K: int, ref_offset: int, policy_fit_ids, repo: WearDevRepository):
    records = []
    for p in policy_fit_ids:
        h = build_reference_history(model, rotation, p, repo, K, ref_offset, compute_targets=True)
        records.append({
            "participant": p, "base_pre": h["base_pre"], "delta": h["delta"],
            "T_keep": h["T_keep"], "n_blocks": h["n_blocks"],
        })
    return records


def flatten_records(records):
    base_pre = np.concatenate([r["base_pre"] for r in records], axis=0).astype(np.float64)
    delta = np.concatenate([r["delta"] for r in records], axis=0).astype(np.float64)
    return base_pre, delta


def oracle_actions(delta, ref_offset):
    d = np.asarray(delta, dtype=np.float64)
    r = int(ref_offset)
    out = np.zeros(d.shape[0], dtype=np.int64)
    for i in range(d.shape[0]):
        m = d[i].max()
        ties = np.flatnonzero(d[i] == m)
        out[i] = r if (r in ties.tolist()) else int(ties[0])
    return out


def choose_utility_actions(pred, ref_offset):
    p = np.asarray(pred, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError("pred must [B,K]")
    maxv = p.max(axis=1)
    actions = np.argmax(p, axis=1)
    is_ref = p[:, int(ref_offset)] == maxv
    actions[is_ref] = int(ref_offset)
    return actions.astype(np.int64)


def continuous_candidate_features(base_pre, K, mode="full"):
    base_pre = np.asarray(base_pre, dtype=np.float64)
    if base_pre.ndim != 2 or base_pre.shape[1] != 730:
        raise ValueError("base_pre must [N,730]")
    N = base_pre.shape[0]
    K = int(K)
    offsets = np.arange(K, dtype=np.float64) / float(K - 1 if K > 1 else 1)
    if mode == "full":
        selected = base_pre
    elif mode == "no_inertial_change":
        selected = np.concatenate([base_pre[:, 0:128], base_pre[:, 729:730]], axis=1)
    elif mode == "no_gru":
        selected = base_pre[:, 128:730]
    else:
        raise ValueError("unknown mode")
    rep = np.broadcast_to(selected[:, None, :], (N, K, selected.shape[1])).copy()
    off = np.broadcast_to(offsets[None, :, None], (N, K, 1)).copy()
    return np.concatenate([rep, off], axis=2)


def compute_policy_standardization(features_3d):
    x = np.asarray(features_3d, dtype=np.float64)
    flat = x.reshape(-1, x.shape[-1])
    mean = flat.mean(axis=0, dtype=np.float64)
    var = np.maximum(np.mean(np.square(flat), axis=0, dtype=np.float64) - np.square(mean), 0.0)
    std = np.maximum(np.sqrt(var), STD_FLOOR)
    return mean, std


def build_ridge_design_from_continuous(cont_3d, mean, std, K):
    x = (np.asarray(cont_3d, dtype=np.float64) - mean[None, None, :]) / std[None, None, :]
    N, K, dx = x.shape
    M = N * K
    onehot = np.zeros((N, K, K), dtype=np.float64)
    for j in range(K):
        onehot[:, j, j] = 1.0
    p = dx + K + dx * K
    design = np.zeros((M, p), dtype=np.float64)
    xf = x.reshape(M, dx)
    ohf = onehot.reshape(M, K)
    design[:, :dx] = xf
    design[:, dx:dx + K] = ohf
    # interactions: offset-major blocks (j*dx + p)
    for j in range(K):
        rows = np.arange(N, dtype=np.int64) * K + j
        design[rows, dx + K + j * dx: dx + K + (j + 1) * dx] = xf[rows]
    return design, xf, ohf


class UtilityMLP(nn.Module):
    def __init__(self, input_dim, hidden1=128, hidden2=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden1), nn.ReLU(), nn.Linear(hidden1, hidden2), nn.ReLU(), nn.Linear(hidden2, 1))
    def forward(self, x):
        return self.net(x).squeeze(-1)


class ImitationMLP(nn.Module):
    def __init__(self, input_dim, K, hidden1=128, hidden2=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden1), nn.ReLU(), nn.Linear(hidden1, hidden2), nn.ReLU(), nn.Linear(hidden2, int(K)))
    def forward(self, x):
        return self.net(x)


def _seed_to_torch(seed_seq):
    return int(seed_seq.generate_state(1)[0])


def _train_mlp_regression(X, y, K, seed, rotation, policy_id, device):
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(_seed_to_torch(np.random.SeedSequence([304, int(seed), int(rotation), int(K), int(policy_id)])))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(_seed_to_torch(np.random.SeedSequence([304, int(seed), int(rotation), int(K), int(policy_id)])))
    model = UtilityMLP(X.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4, foreach=False)
    Xt = torch.as_tensor(X.astype(np.float32), dtype=torch.float32, device=device)
    yt = torch.as_tensor(y.astype(np.float32), dtype=torch.float32, device=device)
    N = X.shape[0]
    for epoch in range(1, 21):
        rng = np.random.default_rng(np.random.SeedSequence([303, int(seed), int(rotation), int(K), int(policy_id), epoch]))
        perm = torch.as_tensor(rng.permutation(N), dtype=torch.long, device=device)
        for s in range(0, N, 256):
            idx = perm[s:s + 256]
            opt.zero_grad(set_to_none=True)
            pred = model(Xt[idx])
            loss = torch.mean((pred - yt[idx]) ** 2)
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite MLP utility loss")
            loss.backward()
            opt.step()
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _train_imitation(X, targets, K, seed, rotation, policy_id, device):
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(_seed_to_torch(np.random.SeedSequence([304, int(seed), int(rotation), int(K), int(policy_id)])))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(_seed_to_torch(np.random.SeedSequence([304, int(seed), int(rotation), int(K), int(policy_id)])))
    model = ImitationMLP(X.shape[1], K).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4, foreach=False)
    Xt = torch.as_tensor(X.astype(np.float32), dtype=torch.float32, device=device)
    yt = torch.as_tensor(targets.astype(np.int64), dtype=torch.long, device=device)
    N = X.shape[0]
    for epoch in range(1, 21):
        rng = np.random.default_rng(np.random.SeedSequence([303, int(seed), int(rotation), int(K), int(policy_id), epoch]))
        perm = torch.as_tensor(rng.permutation(N), dtype=torch.long, device=device)
        for s in range(0, N, 256):
            idx = perm[s:s + 256]
            opt.zero_grad(set_to_none=True)
            logits = model(Xt[idx])
            loss = torch.nn.functional.cross_entropy(logits, yt[idx])
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite imitation loss")
            loss.backward()
            opt.step()
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


class PolicyRunner:
    def __init__(self, policy, device):
        self.policy = policy
        self.type = policy["type"]
        self.K = int(policy["K"])
        self.device = device
        self.model = None
        if self.type == "utility_mlp":
            self.model = UtilityMLP(policy["input_dim"]).to(device)
            self.model.load_state_dict(policy["state_dict"])
            self.model.eval()
        elif self.type == "imitation_mlp":
            self.model = ImitationMLP(policy["input_dim"], self.K).to(device)
            self.model.load_state_dict(policy["state_dict"])
            self.model.eval()

    def predict(self, base_pre):
        base_pre = np.asarray(base_pre, dtype=np.float64)
        K = self.K
        N = base_pre.shape[0]
        if self.type == "timing_ols":
            age_flat = np.repeat(base_pre[:, 729] / 10.0, K)[:, None]
            onehot = np.tile(np.eye(K, dtype=np.float64), (N, 1))
            X = np.column_stack([age_flat, onehot])
            return (X @ self.policy["coef"] + self.policy["intercept"]).reshape(N, K)
        if self.type == "ridge":
            cont = continuous_candidate_features(base_pre, K, mode=self.policy["mode"])
            design, _, _ = build_ridge_design_from_continuous(cont, self.policy["mean"], self.policy["std"], K)
            return (design @ self.policy["coef"] + self.policy["intercept"]).reshape(N, K)
        if self.type == "utility_mlp":
            cont = continuous_candidate_features(base_pre, K, "full")
            mean, std = self.policy["mean"], self.policy["std"]
            dx = cont.shape[2]
            outs = []
            with torch.no_grad():
                for s in range(0, N, 2048):
                    e = min(N, s + 2048)
                    b = e - s
                    xstd = ((cont[s:e] - mean[None, None, :]) / std[None, None, :]).reshape(-1, dx)
                    oh = np.tile(np.eye(K, dtype=np.float64), (b, 1))
                    X = torch.as_tensor(np.concatenate([xstd, oh], axis=1).astype(np.float32), device=self.device)
                    outs.append(self.model(X).detach().cpu().numpy().reshape(b, K))
            return np.concatenate(outs, axis=0).astype(np.float64)
        if self.type == "imitation_mlp":
            mean, std = self.policy["mean"], self.policy["std"]
            xstd = ((base_pre - mean[None, :]) / std[None, :]).astype(np.float32)
            outs = []
            with torch.no_grad():
                for s in range(0, N, 4096):
                    e = min(N, s + 4096)
                    X = torch.as_tensor(xstd[s:e], device=self.device)
                    outs.append(self.model(X).detach().cpu().numpy())
            return np.concatenate(outs, axis=0).astype(np.float64)
        raise ValueError("unknown policy type in runner")

    def select(self, base_pre, ref_offset):
        pred = self.predict(base_pre)
        if self.type == "imitation_mlp":
            return np.argmax(pred, axis=1).astype(np.int64), pred
        return choose_utility_actions(pred, ref_offset), pred


def save_policy(path, policy):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(policy, path)
    return sha256_file(path)


def load_policy(path, device=None):
    p = torch.load(path, map_location="cpu", weights_only=False)
    if device is not None:
        # keep state dict CPU in loaded object; runner moves to device when needed
        pass
    return p


def fit_policy_A(base_pre, delta, K, ref_offset):
    base_pre = np.asarray(base_pre, dtype=np.float64)
    delta = np.asarray(delta, dtype=np.float64)
    N = base_pre.shape[0]
    age_flat = np.repeat(base_pre[:, 729] / 10.0, K)[:, None]
    onehot = np.tile(np.eye(K, dtype=np.float64), (N, 1))
    X = np.column_stack([age_flat, onehot])
    y = delta.reshape(-1)
    from sklearn.linear_model import LinearRegression
    lr = LinearRegression(fit_intercept=True)
    lr.fit(X, y)
    return {"type": "timing_ols", "K": int(K), "ref_offset": int(ref_offset), "coef": lr.coef_.astype(np.float64), "intercept": float(lr.intercept_)}


def fit_policy_B(base_pre, delta, K, ref_offset, mode="full", permuted_delta=None):
    base_pre = np.asarray(base_pre, dtype=np.float64)
    delta = np.asarray(delta if permuted_delta is None else permuted_delta, dtype=np.float64)
    K = int(K)
    cont = continuous_candidate_features(base_pre, K, mode=mode)
    mean, std = compute_policy_standardization(cont)
    design, _, _ = build_ridge_design_from_continuous(cont, mean, std, K)
    y = delta.reshape(-1)
    from sklearn.linear_model import Ridge
    ridge = Ridge(alpha=1.0, fit_intercept=True)
    ridge.fit(design, y)
    return {
        "type": "ridge", "K": K, "ref_offset": int(ref_offset), "mode": mode,
        "mean": mean.astype(np.float64), "std": std.astype(np.float64),
        "coef": ridge.coef_.astype(np.float64), "intercept": float(ridge.intercept_),
        "feature_dim": int(design.shape[1]), "continuous_dim": int(cont.shape[2]),
    }


def fit_policy_C(base_pre, delta, K, seed, rotation, ref_offset, device):
    base_pre = np.asarray(base_pre, dtype=np.float64)
    delta = np.asarray(delta, dtype=np.float64)
    K = int(K)
    cont = continuous_candidate_features(base_pre, K, "full")
    mean, std = compute_policy_standardization(cont)
    xstd = ((cont - mean[None, None, :]) / std[None, None, :]).reshape(-1, cont.shape[2])
    onehot = np.tile(np.eye(K, dtype=np.float64), (base_pre.shape[0], 1))
    X = np.concatenate([xstd, onehot], axis=1).astype(np.float32)
    y = delta.reshape(-1)
    state = _train_mlp_regression(X, y, K, seed, rotation, 2, device)
    return {
        "type": "utility_mlp", "K": K, "ref_offset": int(ref_offset),
        "mean": mean.astype(np.float64), "std": std.astype(np.float64),
        "input_dim": int(X.shape[1]), "state_dict": state,
    }


def fit_policy_D(base_pre, delta, K, seed, rotation, ref_offset, device):
    base_pre = np.asarray(base_pre, dtype=np.float64)
    delta = np.asarray(delta, dtype=np.float64)
    K = int(K)
    mean = base_pre.mean(axis=0, dtype=np.float64)
    var = np.maximum(np.mean(np.square(base_pre), axis=0, dtype=np.float64) - np.square(mean), 0.0)
    std = np.maximum(np.sqrt(var), STD_FLOOR)
    xstd = ((base_pre - mean[None, :]) / std[None, :]).astype(np.float32)
    targets = oracle_actions(delta, int(ref_offset))
    policy_id = ord("D")
    state = _train_imitation(xstd, targets, K, seed, rotation, policy_id, device)
    return {
        "type": "imitation_mlp", "K": K, "ref_offset": int(ref_offset),
        "mean": mean.astype(np.float64), "std": std.astype(np.float64),
        "input_dim": int(xstd.shape[1]), "policy_id": policy_id, "state_dict": state,
    }


def predict_policy_utils(policy, base_pre, device):
    """Predicted candidate utility [B,K] for utility policies A/B/C/ablations; imitation returns [B,K] logits."""
    ptype = policy["type"]
    base_pre = np.asarray(base_pre, dtype=np.float64)
    K = int(policy["K"])
    N = base_pre.shape[0]
    if ptype == "timing_ols":
        age_flat = np.repeat(base_pre[:, 729] / 10.0, K)[:, None]
        onehot = np.tile(np.eye(K, dtype=np.float64), (N, 1))
        X = np.column_stack([age_flat, onehot])
        return (X @ policy["coef"] + policy["intercept"]).reshape(N, K)
    if ptype == "ridge":
        cont = continuous_candidate_features(base_pre, K, mode=policy["mode"])
        design, _, _ = build_ridge_design_from_continuous(cont, policy["mean"], policy["std"], K)
        pred = design @ policy["coef"] + policy["intercept"]
        return pred.reshape(N, K)
    if ptype == "utility_mlp":
        cont = continuous_candidate_features(base_pre, K, "full")
        mean, std = policy["mean"], policy["std"]
        dx = cont.shape[2]
        model = UtilityMLP(policy["input_dim"]).to(device)
        model.load_state_dict(policy["state_dict"])
        model.eval()
        outs = []
        with torch.no_grad():
            for s in range(0, N, 2048):
                e = min(N, s + 2048)
                b = e - s
                xstd = ((cont[s:e] - mean[None, None, :]) / std[None, None, :]).reshape(-1, dx)
                oh = np.tile(np.eye(K, dtype=np.float64), (b, 1))
                X = torch.as_tensor(np.concatenate([xstd, oh], axis=1).astype(np.float32), device=device)
                outs.append(model(X).detach().cpu().numpy().reshape(b, K))
        return np.concatenate(outs, axis=0).astype(np.float64)
    if ptype == "imitation_mlp":
        mean, std = policy["mean"], policy["std"]
        xstd = ((base_pre - mean[None, :]) / std[None, :]).astype(np.float32)
        model = ImitationMLP(policy["input_dim"], K).to(device)
        model.load_state_dict(policy["state_dict"])
        model.eval()
        outs = []
        with torch.no_grad():
            for s in range(0, N, 4096):
                e = min(N, s + 4096)
                X = torch.as_tensor(xstd[s:e], device=device)
                outs.append(model(X).detach().cpu().numpy())
        return np.concatenate(outs, axis=0).astype(np.float64)
    raise ValueError("unknown policy type")


def select_actions(policy, base_pre, device, ref_offset):
    ptype = policy["type"]
    K = int(policy["K"])
    pred = predict_policy_utils(policy, base_pre, device)
    if ptype == "imitation_mlp":
        return np.argmax(pred, axis=1).astype(np.int64), pred
    return choose_utility_actions(pred, ref_offset), pred


def replay_history_optimistic(model, policy, hist, device, runner=None):
    K = int(hist["K"])
    ref_offset = int(hist["ref_offset"])
    base_pre = hist["base_pre"]
    t0 = time.time()
    if policy["type"] == "label_oracle":
        losses = candidate_losses_for_blocks(model, hist["inertial_blocks"], hist["visual_blocks"], hist["h_before"], hist["prev_age_before"], hist["labels_blocks"], K)
        delta = losses[:, int(policy.get("ref_offset", ref_offset))][:, None] - losses
        actions = oracle_actions(delta, ref_offset)
        pred_none = None
    else:
        if runner is None:
            runner = PolicyRunner(policy, device)
        actions, pred_none = runner.select(base_pre, ref_offset)
    logits_bk = replay_selected_blocks(model, hist["inertial_blocks"], hist["visual_blocks"], hist["h_before"], hist["prev_age_before"], hist["labels_blocks"], actions)
    elapsed = time.time() - t0
    logits = logits_bk.reshape(-1, 19)
    labels = hist["labels_blocks"].reshape(-1)
    met = evaluate_logits(logits, labels)
    met.update({
        "visual_count": int(hist["n_blocks"]),
        "visual_reads_per_1000_rows": float(1000.0 * hist["n_blocks"] / hist["T_keep"]),
        "visual_acquisition_rate": float(hist["n_blocks"] / hist["T_keep"]),
        "controller_overhead": {"mode": "optimistic_reference_history", "decision_steps": int(hist["n_blocks"]),
                                "candidate_forward_evals": int(hist["n_blocks"] * (K if policy["type"] != "imitation_mlp" and policy["type"] != "label_oracle" else 1)),
                                "wall_seconds": elapsed},
        "evaluation_rows_per_second": float(hist["T_keep"] / max(1e-9, elapsed)),
    })
    return met, actions


def replay_closed_loop(model, policy, rotation, participant, repo: WearDevRepository, K, ref_offset, device, runner=None):
    """Closed-loop rollout for utility/imitation/label-oracle policy with actual recurrent history."""
    K = int(K)
    T = EXPECTED_T[int(participant.split("_")[1])]
    T_keep = retained_len(T, K)
    inertial = load_standardized(rotation, participant, "inertial")[:T_keep]
    visual = load_standardized(rotation, participant, "visual")[:T_keep]
    labels = repo.get_labels(participant)[:T_keep]
    ps = ParticipantSlice(rotation, participant, repo)
    diff_norm = ps.diff_norm[:T_keep]
    B = T_keep // K
    logits_out = np.zeros((T_keep, 19), dtype=np.float32)
    hidden = new_zero_hidden(model)
    prev_age = 10
    probes = 0
    if policy["type"] != "label_oracle" and runner is None:
        runner = PolicyRunner(policy, device)
    t0 = time.time()
    for bi in range(B):
        b = bi * K
        pre_age = min(prev_age + 1, 10)
        h_vec = hidden[0, 0, :].detach().cpu().numpy().astype(np.float32)
        base = np.zeros((1, 730), dtype=np.float32)
        base[0, 0:128] = h_vec
        base[0, 128:728] = inertial[b]
        base[0, 728] = diff_norm[b]
        base[0, 729] = pre_age
        if policy["type"] == "label_oracle":
            # Batch K candidate replays from identical incoming hidden state using labels offline.
            ib = np.broadcast_to(inertial[b:b + K][None, :, :], (K, K, 600))
            vb = np.broadcast_to(visual[b:b + K][None, :, :], (K, K, 2048))
            hb = np.broadcast_to(h_vec[None, :], (K, 128))
            pb = np.full(K, prev_age, dtype=np.int64)
            lb = np.broadcast_to(labels[b:b + K][None, :], (K, K))
            losses = candidate_losses_for_blocks(model, ib, vb, hb, pb, lb, K)
            loss_vec = np.array([losses[j, j] for j in range(K)])
            delta = loss_vec[int(ref_offset)] - loss_vec
            action = int(oracle_actions(delta[None, :], ref_offset)[0])
            probes += K
        else:
            action_arr, _ = runner.select(base, ref_offset)
            action = int(action_arr[0])
            probes += 1 if policy["type"] == "imitation_mlp" else K
        # Execute chosen current-block action from incoming hidden state.
        x = torch.as_tensor(inertial[b:b + K][None, :, :], dtype=torch.float32, device=device).permute(1, 0, 2).contiguous()
        v = torch.as_tensor(visual[b:b + K][None, :, :], dtype=torch.float32, device=device).permute(1, 0, 2).contiguous()
        mask_bk = np.zeros((1, K), dtype=np.float32); mask_bk[0, action] = 1.0
        mask = torch.as_tensor(mask_bk.T, dtype=torch.float32, device=device)
        age = torch.as_tensor(block_age_matrix(K, np.array([prev_age]), np.array([action])), dtype=torch.float32, device=device)
        with torch.no_grad():
            logits_b, hidden = model(x, v, mask, age, hidden)
        logits_out[b:b + K] = logits_b[:, 0, :].detach().cpu().numpy().astype(np.float32, copy=False)
        prev_age = int(prev_age_after_block(K, np.array([action]))[0])
    elapsed = time.time() - t0
    met = evaluate_logits(logits_out, labels)
    met.update({
        "visual_count": int(B),
        "visual_reads_per_1000_rows": float(1000.0 * B / T_keep),
        "visual_acquisition_rate": float(B / T_keep),
        "controller_overhead": {"mode": "closed_loop", "decision_steps": int(B), "candidate_forward_evals": int(probes),
                                "wall_seconds": elapsed},
        "evaluation_rows_per_second": float(T_keep / max(1e-9, elapsed)),
    })
    return met
