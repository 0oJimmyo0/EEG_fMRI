#!/usr/bin/env python3
"""PB-L1 policy models, metrics, AUROC and descriptive statistics.

Official references used for API semantics (verified against installed versions
torch 2.12.1 / scikit-learn 1.8.0 / numpy 2.4.2):
- sklearn Ridge: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html
- torch.nn.Linear / ReLU / MSELoss: https://pytorch.org/docs/stable/generated/torch.nn.Linear.html
- torch.optim.AdamW: https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html
- numpy Generator/PCG64: https://numpy.org/doc/stable/reference/random/generator.html
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import math
import sys
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
for rel in ("pbn3b", "pbn3c", "pbn3d"):
    p = os.path.abspath(os.path.join(HERE, "..", rel))
    if p not in sys.path:
        sys.path.insert(0, p)

from pbn3c_metrics import evaluate_logits  # noqa: E402

NUM_CLASSES = 19
FEATURE_DIM = {"A": 1, "B": 6, "C": 11}
ARM_SPECS = {
    "always_plus": {"kind": "rule", "model_type": "rule", "feature": None, "seed": None},
    "always_minus_after_acquisition": {"kind": "rule", "model_type": "rule", "feature": None, "seed": None},
    "fixed_expiration": {"kind": "rule", "model_type": "rule", "feature": None, "seed": None},
    "lower_entropy": {"kind": "rule", "model_type": "rule", "feature": "B", "seed": None},
    "A_ridge": {"kind": "ridge", "model_type": "ridge", "feature": "A", "seed": None},
    "B_ridge": {"kind": "ridge", "model_type": "ridge", "feature": "B", "seed": None},
    "C_ridge": {"kind": "ridge", "model_type": "ridge", "feature": "C", "seed": None},
    "A_mlp": {"kind": "mlp", "model_type": "mlp", "feature": "A", "seed": None},
    "B_mlp": {"kind": "mlp", "model_type": "mlp", "feature": "B", "seed": None},
    "C_mlp": {"kind": "mlp", "model_type": "mlp", "feature": "C", "seed": None},
    "C_ridge_shuffled": {"kind": "ridge_shuffled", "model_type": "ridge", "feature": "C", "seed": None},
    "pointwise_ce_oracle": {"kind": "oracle", "model_type": "oracle", "feature": None, "seed": None},
}
FIT_SEEDS = [42, 1027, 3407, 67, 666]


def fit_standardizer(X_raw: np.ndarray) -> dict:
    X = np.asarray(X_raw, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError("invalid design matrix")
    mean = np.mean(X, axis=0, dtype=np.float64)
    var = np.maximum(np.mean(X * X, axis=0, dtype=np.float64) - mean * mean, 0.0)
    std = np.sqrt(var)
    const_mask = std == 0.0
    std = np.where(const_mask, 1.0, std)
    return {"mean": mean.astype(np.float64), "std": std.astype(np.float64),
            "constant_columns": int(np.count_nonzero(const_mask)),
            "n_features": int(X.shape[1])}


def apply_standardizer(X_raw: np.ndarray, stdzr: dict) -> np.ndarray:
    X = np.asarray(X_raw, dtype=np.float64)
    return ((X - stdzr["mean"][None, :]) / stdzr["std"][None, :]).astype(np.float64, copy=False)


def fit_ridge_with_standardizer(X_raw: np.ndarray, y_raw: np.ndarray, standardizer: dict,
                                alpha: float = 1.0) -> dict:
    """Primal ridge alpha=1 with intercept on fit-only standardized inputs (float64)."""
    Xs = apply_standardizer(X_raw, standardizer)
    y = np.asarray(y_raw, dtype=np.float64).reshape(-1)
    if Xs.shape[0] != y.shape[0] or y.size == 0:
        raise ValueError("ridge design/target mismatch")
    N, d = Xs.shape
    mx = np.mean(Xs, axis=0, dtype=np.float64)
    Xc = Xs - mx[None, :]
    ybar = float(np.mean(y, dtype=np.float64))
    A = Xc.T @ Xc + float(alpha) * np.eye(d, dtype=np.float64)
    b = Xc.T @ (y - ybar)
    coef = np.linalg.solve(A, b)
    intercept = float(ybar - float(mx @ coef))
    return {
        "type": "ridge",
        "alpha": float(alpha),
        "fit_intercept": True,
        "input_dim": int(d),
        "mean": standardizer["mean"].copy(),
        "std": standardizer["std"].copy(),
        "coef": coef.astype(np.float64),
        "intercept": np.float64(intercept),
    }


def fit_ridge(X_raw: np.ndarray, y_raw: np.ndarray, alpha: float = 1.0) -> dict:
    stdzr = fit_standardizer(X_raw)
    return fit_ridge_with_standardizer(X_raw, y_raw, stdzr, alpha=alpha)


def predict_ridge(model: dict, X_raw: np.ndarray) -> np.ndarray:
    X = np.asarray(X_raw, dtype=np.float64)
    Xs = (X - model["mean"][None, :]) / model["std"][None, :]
    return (Xs @ model["coef"] + float(model["intercept"])).astype(np.float64)


class MLP64_32(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        # Frozen architecture: 64/32 ReLU, scalar output.
        self.net = nn.Sequential(
            nn.Linear(int(input_dim), 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _torch_seed_value(fit_seed: int, rotation: int, backbone_seed: int, K: int) -> int:
    s = np.random.SeedSequence([9101, int(fit_seed), int(rotation), int(backbone_seed), int(K)])
    return int(s.generate_state(1)[0] % (2**31))


def _epoch_perm(fit_seed: int, rotation: int, backbone_seed: int, K: int, epoch: int, N: int) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(
        np.random.SeedSequence([9102, int(fit_seed), int(rotation), int(backbone_seed), int(K), int(epoch)])))
    return rng.permutation(int(N))


def fit_mlp_with_standardizer(X_raw: np.ndarray, y_raw: np.ndarray, standardizer: dict,
                              fit_seed: int, rotation: int, backbone_seed: int, K: int,
                              device, epochs: int = 20, batch_size: int = 256,
                              lr: float = 1e-3, weight_decay: float = 1e-4) -> dict:
    Xs = apply_standardizer(X_raw, standardizer).astype(np.float32)
    y = np.asarray(y_raw, dtype=np.float64).reshape(-1).astype(np.float32)
    N = int(Xs.shape[0])
    if N != int(y.shape[0]) or N == 0:
        raise ValueError("mlp design/target mismatch")
    seed_val = _torch_seed_value(fit_seed, rotation, backbone_seed, K)
    torch.manual_seed(seed_val)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_val)
    model = MLP64_32(int(Xs.shape[1])).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    loss_fn = nn.MSELoss()
    model.train()
    for epoch in range(1, int(epochs) + 1):
        perm = _epoch_perm(fit_seed, rotation, backbone_seed, K, epoch, N)
        for s in range(0, N, int(batch_size)):
            idx = perm[s:s + int(batch_size)]
            xb = torch.as_tensor(Xs[idx], dtype=torch.float32, device=device)
            yb = torch.as_tensor(y[idx], dtype=torch.float32, device=device)
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
    model.eval()
    state = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items()}
    return {
        "type": "mlp",
        "input_dim": int(Xs.shape[1]),
        "hidden": [64, 32],
        "mean": standardizer["mean"].copy(),
        "std": standardizer["std"].copy(),
        "state_dict": state,
        "fit_seed": int(fit_seed),
        "torch_seed": int(seed_val),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
    }


def predict_mlp(model: dict, X_raw: np.ndarray, device) -> np.ndarray:
    Xs = ((np.asarray(X_raw, dtype=np.float64) - model["mean"][None, :]) / model["std"][None, :]).astype(np.float32)
    net = MLP64_32(int(model["input_dim"])).to(device)
    net.load_state_dict({k: v.to(device) for k, v in model["state_dict"].items()})
    net.eval()
    outs = []
    with torch.no_grad():
        for s in range(0, Xs.shape[0], 16384):
            xb = torch.as_tensor(Xs[s:s + 16384], dtype=torch.float32, device=device)
            outs.append(net(xb).detach().cpu().numpy().astype(np.float64))
    return np.concatenate(outs, axis=0) if outs else np.zeros((0,), dtype=np.float64)


def controller_param_bytes(model_type: str, input_dim: int, model: dict = None) -> int:
    """Stored controller parameter bytes plus fit-only standardizer bytes."""
    if model_type == "ridge" or model is None and model_type == "ridge":
        if model is None:
            return int((2 * int(input_dim) + int(input_dim) + 1) * 8)
        return int((model["mean"].size + model["std"].size + model["coef"].size + 1) * 8)
    if model_type == "mlp":
        if model is not None and "state_dict" in model:
            weight_bytes = int(sum(int(v.numel()) * 4 for v in model["state_dict"].values()))
            std_bytes = int((model["mean"].size + model["std"].size) * 8)
            return int(weight_bytes + std_bytes)
        d = int(input_dim)
        nparams = d * 64 + 64 + 64 * 32 + 32 + 32 * 1 + 1
        return int(nparams * 4 + 2 * d * 8)
    return 0


def shuffle_targets_within_participant_age(y: np.ndarray, participant_nums: np.ndarray,
                                           ages: np.ndarray, K: int, shuf_seed: int,
                                           rotation: int, backbone_seed: int) -> np.ndarray:
    """Within-participant, age-stratified target permutation (frozen key 9103)."""
    out = np.array(y, dtype=np.float64, copy=True)
    pnums = np.asarray(participant_nums, dtype=np.int64)
    ages_arr = np.asarray(ages, dtype=np.int64)
    for pn in np.unique(pnums):
        for age in range(int(K)):
            idx = np.flatnonzero((pnums == pn) & (ages_arr == age))
            if idx.size <= 1:
                continue
            rng = np.random.Generator(np.random.PCG64(
                np.random.SeedSequence([9103, int(shuf_seed), int(rotation), int(backbone_seed), int(K), int(pn)])))
            perm = rng.permutation(int(idx.size))
            out[idx] = np.asarray(y, dtype=np.float64)[idx[perm]]
    return out


def auroc_exact(scores: np.ndarray, harmful: np.ndarray):
    """Exact Mann-Whitney AUROC with average ranks for ties; None if undefined."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(harmful, dtype=bool).reshape(-1)
    if s.shape != y.shape:
        raise ValueError("auroc shape mismatch")
    npos = int(np.count_nonzero(y))
    nneg = int(np.count_nonzero(~y))
    if npos == 0 or nneg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    ranks = np.empty(ss.shape[0], dtype=np.float64)
    i = 0
    while i < ss.shape[0]:
        j = i + 1
        while j < ss.shape[0] and ss[j] == ss[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    ranks_orig = np.empty_like(ranks)
    ranks_orig[order] = ranks
    sum_pos = float(ranks_orig[y].sum())
    auc = (sum_pos - npos * (npos + 1) / 2.0) / (float(npos) * float(nneg))
    return float(auc)


def transition_block_masks(labels_keep: np.ndarray, K: int) -> Tuple[np.ndarray, np.ndarray]:
    y = np.asarray(labels_keep, dtype=np.int64)
    T = int(y.shape[0])
    K = int(K)
    B = T // K
    lb = y.reshape(B, K)
    trans = np.any(lb[:, 1:] != lb[:, :-1], axis=1)
    rows_trans = np.repeat(trans, K)
    rows_nontrans = np.repeat(~trans, K)
    return rows_trans, rows_nontrans


def compute_metrics_from_selected(selected_logits: np.ndarray, labels_keep: np.ndarray,
                                  K: int) -> dict:
    met = evaluate_logits(selected_logits, labels_keep)
    out = {
        "ce": float(met["ce"]),
        "accuracy": float(met["accuracy"]),
        "macro_f1_19": float(met["macro_f1_19"]),
        "foreground_macro_f1_18": float(met["foreground_macro_f1_18"]),
        "n_rows": int(met["n_rows"]),
    }
    rows_t, rows_nt = transition_block_masks(labels_keep, K)
    out["n_transition_blocks"] = int(rows_t.sum() // int(K))
    out["n_nontransition_blocks"] = int(rows_nt.sum() // int(K))
    if bool(rows_t.any()):
        mt = evaluate_logits(selected_logits[rows_t], np.asarray(labels_keep)[rows_t])
        out["transition_f1"] = float(mt["macro_f1_19"])
        out["transition_accuracy"] = float(mt["accuracy"])
        out["transition_ce"] = float(mt["ce"])
        out["transition_n_rows"] = int(mt["n_rows"])
    else:
        out["transition_f1"] = None
        out["transition_accuracy"] = None
        out["transition_ce"] = None
        out["transition_n_rows"] = 0
    if bool(rows_nt.any()):
        mn = evaluate_logits(selected_logits[rows_nt], np.asarray(labels_keep)[rows_nt])
        out["nontransition_f1"] = float(mn["macro_f1_19"])
        out["nontransition_accuracy"] = float(mn["accuracy"])
        out["nontransition_ce"] = float(mn["ce"])
        out["nontransition_n_rows"] = int(mn["n_rows"])
    else:
        out["nontransition_f1"] = None
        out["nontransition_accuracy"] = None
        out["nontransition_ce"] = None
        out["nontransition_n_rows"] = 0
    return out


def bootstrap_indices(n_participants: int = 17, draws: int = 10000, seed: int = 42) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed)])))
    return rng.integers(0, int(n_participants), size=(int(draws), int(n_participants)))


def bootstrap_ci_linear(values: np.ndarray, idx: np.ndarray) -> Tuple[float, float]:
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    if v.shape[0] != idx.shape[1]:
        raise ValueError("bootstrap participant count mismatch")
    means = v[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5], method="linear")
    return float(lo), float(hi)
