"""Numerically exact restricted additive projections for frozen bilinear models."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import expit, logsumexp, softmax


def extract_params_from_shared_fit(fit: dict[str, Any], d: int, K: int) -> dict[str, Any]:
    """Extract b, a1, a2, W from a frozen shared B fit (binary or multiclass)."""
    if fit.get("kind") != "shared":
        raise ValueError(f"Expected shared B fit, got {fit.get('kind')}")
    coef = np.asarray(fit["coef_add"], dtype=np.float64)
    d = int(d); K = int(K)
    p_expected = 2 * d + d * d
    if K == 2:
        if coef.ndim == 2 and coef.shape[1] == 1:
            coef = coef[:, 0]
        if coef.ndim != 1 or coef.size != p_expected:
            raise ValueError(f"Unexpected binary coefficient shape {coef.shape}, expected ({p_expected},)")
        b = float(np.asarray(fit["intercept"], dtype=np.float64).ravel()[0])
        a1 = coef[:d].copy(); a2 = coef[d:2 * d].copy(); W = coef[2 * d:].reshape(d, d).copy()
        return {"kind": "binary", "K": 2, "d": d, "b": b, "a1": a1, "a2": a2, "W": W}
    if coef.shape != (p_expected, K):
        raise ValueError(f"Unexpected multiclass coefficient shape {coef.shape}, expected ({p_expected},{K})")
    b = np.asarray(fit["intercept"], dtype=np.float64).reshape(K).copy()
    a1 = coef[:d, :].copy(); a2 = coef[d:2 * d, :].copy(); W = coef[2 * d:, :].reshape(d, d, K).copy()
    return {"kind": "multiclass", "K": K, "d": d, "b": b, "a1": a1, "a2": a2, "W": W}


def unpack_params(params: dict[str, Any]) -> tuple[int, int, str, Any, Any, Any, Any]:
    d = int(params["d"]); K = int(params["K"]); kind = str(params["kind"])
    return d, K, kind, params["b"], params["a1"], params["a2"], params["W"]


def bilinear_eta(params: dict[str, Any], z1: np.ndarray, z2: np.ndarray) -> np.ndarray:
    d, K, kind, b, a1, a2, W = unpack_params(params)
    z1 = np.asarray(z1, dtype=np.float64); z2 = np.asarray(z2, dtype=np.float64)
    if kind == "binary":
        return b + z1 @ a1 + z2 @ a2 + np.einsum("ni,ij,nj->n", z1, W, z2)
    return b[None, :] + z1 @ a1 + z2 @ a2 + np.einsum("ni,ijk,nj->nk", z1, W, z2)


def product_marginal_eta(params: dict[str, Any], z1: np.ndarray, z2: np.ndarray,
                         m1: np.ndarray, m2: np.ndarray) -> np.ndarray:
    """eta_EMAP = b+a1^Tz1+a2^Tz2+(Wm2)^Tz1+(W^Tm1)^Tz2-m1^TWm2."""
    d, K, kind, b, a1, a2, W = unpack_params(params)
    z1 = np.asarray(z1, dtype=np.float64); z2 = np.asarray(z2, dtype=np.float64)
    m1 = np.asarray(m1, dtype=np.float64); m2 = np.asarray(m2, dtype=np.float64)
    if kind == "binary":
        return (b + z1 @ a1 + z2 @ a2 + z1 @ W @ m2 + z2 @ W.T @ m1
                - float(m1 @ W @ m2))
    return (b[None, :] + z1 @ a1 + z2 @ a2
            + np.einsum("ni,ijk,j->nk", z1, W, m2)
            + np.einsum("nj,ijk,i->nk", z2, W, m1)
            - np.einsum("i,ijk,j->k", m1, W, m2)[None, :])


def coefdel_eta(params: dict[str, Any], z1: np.ndarray, z2: np.ndarray) -> np.ndarray:
    d = int(params["d"])
    return product_marginal_eta(params, z1, z2, np.zeros(d), np.zeros(d))


def coefdel_centered_eta(params: dict[str, Any], z1: np.ndarray, z2: np.ndarray,
                         c1: np.ndarray, c2: np.ndarray) -> np.ndarray:
    return product_marginal_eta(params, z1, z2, c1, c2)


def joint_ls_eta(params: dict[str, Any], z1_train: np.ndarray, z2_train: np.ndarray,
                 z1_eval: np.ndarray, z2_eval: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit additive OLS to frozen bilinear logits on outer-training rows only."""
    z1_train = np.asarray(z1_train, dtype=np.float64); z2_train = np.asarray(z2_train, dtype=np.float64)
    z1_eval = np.asarray(z1_eval, dtype=np.float64); z2_eval = np.asarray(z2_eval, dtype=np.float64)
    target = bilinear_eta(params, z1_train, z2_train)
    Atr = np.column_stack([np.ones(z1_train.shape[0]), z1_train, z2_train])
    Aev = np.column_stack([np.ones(z1_eval.shape[0]), z1_eval, z2_eval])
    coef, *_ = np.linalg.lstsq(Atr, target, rcond=None)
    return np.asarray(Aev @ coef, dtype=np.float64), coef


def nll_obs(eta: np.ndarray, y: np.ndarray, K: int) -> np.ndarray:
    eta = np.asarray(eta, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    if K == 2:
        return np.logaddexp(0.0, eta) - y.astype(np.float64) * eta
    return logsumexp(eta, axis=1) - eta[np.arange(y.size), y]


def probs_from_eta(eta: np.ndarray, K: int) -> np.ndarray:
    eta = np.asarray(eta, dtype=np.float64)
    if K == 2:
        p = expit(eta); return np.stack([1.0 - p, p], axis=1)
    return softmax(eta, axis=1)


def obs_metrics(eta: np.ndarray, y: np.ndarray, K: int) -> dict[str, Any]:
    eta = np.asarray(eta, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    loss = nll_obs(eta, y, K); probs = probs_from_eta(eta, K); pred = np.argmax(probs, axis=1)
    recalls = [float(np.mean(pred[y == k] == k)) for k in range(K) if np.any(y == k)]
    out = {"n_samples": int(y.size), "nll_mean_obs": float(np.mean(loss)),
           "accuracy": float(np.mean(pred == y)),
           "balanced_accuracy": float(np.mean(recalls)) if recalls else None}
    if K == 2:
        p1 = probs[:, 1]
        out["brier"] = float(np.mean((p1 - y.astype(np.float64)) ** 2))
        ece = 0.0; bins = np.linspace(0.0, 1.0, 11)
        for b in range(10):
            mask = (p1 >= bins[b]) & ((p1 < bins[b + 1]) if b < 9 else (p1 <= bins[b + 1]))
            if np.any(mask):
                ece += float(np.mean(mask) * abs(np.mean(p1[mask]) - np.mean(y[mask])))
        out["ece_10bin"] = float(ece)
    else:
        onehot = np.eye(K)[y]
        out["brier"] = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
        conf = np.max(probs, axis=1); predp = probs[np.arange(y.size), pred]
        ece = 0.0; bins = np.linspace(0.0, 1.0, 11)
        for b in range(10):
            mask = (conf >= bins[b]) & ((conf < bins[b + 1]) if b < 9 else (conf <= bins[b + 1]))
            if np.any(mask):
                ece += float(np.mean(mask) * abs(np.mean(predp[mask]) - np.mean(pred[mask] == y[mask])))
        out["ece_10bin"] = float(ece)
    return out


def group_mean_loss(eta: np.ndarray, y: np.ndarray, K: int, codes: np.ndarray, counts: np.ndarray) -> np.ndarray:
    loss = nll_obs(eta, y, K)
    sums = np.bincount(codes, weights=loss, minlength=counts.size)
    return sums / counts


def paired_row(diffs: np.ndarray, M: int | None, practical: bool = False, margin: float = 0.005) -> dict[str, Any]:
    from scipy.stats import t as tdist
    d = np.asarray(diffs, dtype=np.float64); n = d.size; df = n - 1
    mean = float(np.mean(d)); sd = float(np.std(d, ddof=1)); se = sd / math.sqrt(n)
    tu = float(tdist.ppf(0.975, df)); ciu = [mean - tu * se, mean + tu * se]
    row: dict[str, Any] = {"n_groups": int(n), "df": int(df), "mean": mean, "sd": sd, "se": se,
                           "ci95_unadjusted": ciu}
    if M is not None:
        ta = float(tdist.ppf(1.0 - 0.05 / (2.0 * M), df))
        row.update({"M": int(M), "t_critical_adjusted": ta,
                    "ci95_adjusted": [mean - ta * se, mean + ta * se]})
        lo, hi = row["ci95_adjusted"]
    else:
        lo, hi = ciu
    row["ci_sign_support"] = "POSITIVE" if lo > 0 else ("NEGATIVE" if hi < 0 else "INCONCLUSIVE")
    if practical:
        row["practical_margin_nats"] = margin
        row["practical_positive"] = bool(mean >= margin)
        row["practical_negative"] = bool(mean <= -margin)
        row["practical_advantage_first"] = bool(mean >= margin and lo > 0)
        row["practical_advantage_second"] = bool(mean <= -margin and hi < 0)
    return row
