"""TIL-0C/0D: Independent reference metrics (NLL, G_e, Transport Loss, bAcc, F1)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score


EPS = 1e-7


def softmax_probs_np(logits: np.ndarray) -> np.ndarray:
    """Numerically stable NumPy softmax."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def per_observation_nll(logits: np.ndarray, targets: np.ndarray, eps: float = EPS) -> np.ndarray:
    """Independent per-observation negative log-likelihood with prespecified eps clipping."""
    if logits.ndim != 2 or len(logits) != len(targets):
        raise ValueError("Shape mismatch in per_observation_nll")
    probs = softmax_probs_np(logits.astype(np.float64))
    p_true = np.clip(probs[np.arange(len(targets)), targets], eps, 1.0 - eps)
    return -np.log(p_true)


def evaluate_predictions(
    logits: np.ndarray,
    targets: np.ndarray,
    group_id: np.ndarray,
    *,
    eps: float = EPS,
) -> dict[str, Any]:
    """Compute risk R_e, group-macro risk, bAcc, macro-F1, and per-observation NLL."""
    obs_nll = per_observation_nll(logits, targets, eps=eps)
    preds = logits.argmax(axis=1)
    uniq_g = np.unique(group_id)
    grp_nll = np.asarray([float(np.mean(obs_nll[group_id == g])) for g in uniq_g], dtype=np.float64)
    return {
        "nll_mean": float(np.mean(obs_nll)),
        "nll_group_macro": float(np.mean(grp_nll)),
        "bacc": float(balanced_accuracy_score(targets, preds)),
        "macro_f1": float(f1_score(targets, preds, average="macro")),
        "obs_nll": obs_nll,
        "group_nll": grp_nll,
        "group_ids": uniq_g,
    }


def compute_interaction_gain(
    nll_add: np.ndarray,
    nll_int: np.ndarray,
    group_id: np.ndarray,
) -> dict[str, Any]:
    """Compute G_e = R_e(f_add) - R_e(f_int) per observation and per group."""
    if len(nll_add) != len(nll_int) or len(nll_add) != len(group_id):
        raise ValueError("Mismatched arrays in compute_interaction_gain")
    obs_diff = nll_add - nll_int
    uniq_g = np.unique(group_id)
    grp_diff = np.asarray([float(np.mean(obs_diff[group_id == g])) for g in uniq_g], dtype=np.float64)
    se_obs = float(np.std(obs_diff, ddof=1) / np.sqrt(len(obs_diff))) if len(obs_diff) > 1 else 0.0
    se_grp = float(np.std(grp_diff, ddof=1) / np.sqrt(len(grp_diff))) if len(grp_diff) > 1 else 0.0
    return {
        "g_obs_mean": float(np.mean(obs_diff)),
        "g_obs_se": se_obs,
        "g_group_mean": float(np.mean(grp_diff)),
        "g_group_se": se_grp,
        "n_obs": len(obs_diff),
        "n_groups": len(uniq_g),
    }


def compute_transport_loss(g_source_val: float, g_target: float) -> float:
    """Transport loss = G_source_val - G_target."""
    return float(g_source_val - g_target)
