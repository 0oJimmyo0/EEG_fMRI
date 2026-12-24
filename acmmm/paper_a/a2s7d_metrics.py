"""A2-S7D metric, calibration, inference, and exact weighted-unique EMAP helpers."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import expit, logsumexp, softmax
from scipy.stats import t as tdist
from sklearn.metrics import average_precision_score, roc_auc_score


def probs_from_logits(eta: np.ndarray) -> np.ndarray:
    return softmax(np.asarray(eta, dtype=np.float64), axis=1)


def nll_per_obs(eta: np.ndarray, y: np.ndarray) -> np.ndarray:
    eta = np.asarray(eta, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    return logsumexp(eta, axis=1) - eta[np.arange(y.size), y]


def calibration_logistic(p: np.ndarray, y: np.ndarray, eps: float = 1e-12,
                         tol: float = 1e-8, max_iter: int = 100) -> dict[str, Any]:
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    pc = np.clip(p, eps, 1.0 - eps)
    z = np.log(pc / (1.0 - pc))
    a, b = 0.0, 1.0
    conv = False
    it_done = 0
    for it in range(1, max_iter + 1):
        it_done = it
        q = expit(a + b * z)
        w = q * (1.0 - q)
        g0 = float(np.sum(q - y))
        g1 = float(np.sum((q - y) * z))
        if max(abs(g0), abs(g1)) <= tol:
            conv = True
            break
        h00 = float(np.sum(w))
        h01 = float(np.sum(w * z))
        h11 = float(np.sum(w * z * z))
        det = h00 * h11 - h01 * h01
        if not math.isfinite(det) or abs(det) <= 1e-18 or h00 <= 0 or h11 <= 0:
            h00 += 1e-10
            h11 += 1e-10
            det = h00 * h11 - h01 * h01
        if not math.isfinite(det) or abs(det) <= 1e-30:
            break
        da = (-g0 * h11 + g1 * h01) / det
        db = (-g1 * h00 + g0 * h01) / det
        if not (math.isfinite(da) and math.isfinite(db)):
            break
        a += float(da)
        b += float(db)
    if not conv:
        q = expit(a + b * z)
        conv = max(abs(float(np.sum(q - y))), abs(float(np.sum((q - y) * z)))) <= tol
    return {
        "calibration_intercept": float(a) if math.isfinite(a) else None,
        "calibration_slope": float(b) if math.isfinite(b) else None,
        "calibration_converged": bool(conv),
        "calibration_iterations": int(it_done),
    }


def binary_metrics_from_prob(p: np.ndarray, y: np.ndarray,
                             hard_pred: np.ndarray | None = None) -> dict[str, Any]:
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    pc = np.clip(p, 1e-12, 1.0 - 1e-12)
    pred = (p >= 0.5).astype(np.int64) if hard_pred is None else np.asarray(hard_pred, dtype=np.int64)
    nll = -(y * np.log(pc) + (1 - y) * np.log(1.0 - pc))
    pos = y == 1
    neg = y == 0
    rec_pos = float(np.mean(pred[pos] == 1)) if pos.any() else None
    rec_neg = float(np.mean(pred[neg] == 0)) if neg.any() else None
    bacc = float(np.mean([x for x in (rec_pos, rec_neg) if x is not None]))
    probs_2 = np.column_stack([1.0 - pc, pc])
    conf = np.max(probs_2, axis=1)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, 11)
    for b in range(10):
        mask = (conf >= bins[b]) & ((conf < bins[b + 1]) if b < 9 else (conf <= bins[b + 1]))
        if np.any(mask):
            ece += float(np.mean(mask) * abs(np.mean(conf[mask]) - np.mean(pred[mask] == y[mask])))
    out: dict[str, Any] = {
        "n": int(y.size),
        "n_pos": int(pos.sum()),
        "positive_prevalence": float(y.mean()),
        "nll": float(nll.mean()),
        "accuracy": float(np.mean(pred == y)),
        "balanced_accuracy": bacc,
        "positive_recall": rec_pos,
        "negative_recall": rec_neg,
        "predicted_positive_rate": float(np.mean(pred == 1)),
        "mean_prob": float(p.mean()),
        "brier": float(np.mean((p - y) ** 2)),
        "ece_10bin": float(ece),
    }
    if len(np.unique(y)) == 2:
        out["auroc"] = float(roc_auc_score(y, p))
        out["auprc"] = float(average_precision_score(y, p))
    else:
        out["auroc"] = None
        out["auprc"] = None
    out.update(calibration_logistic(p, y))
    return out


def binary_metrics_from_logits(eta: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    eta = np.asarray(eta, dtype=np.float64)
    probs = probs_from_logits(eta)
    p1 = probs[:, 1]
    out = binary_metrics_from_prob(p1, y)
    out["nll"] = float(np.mean(nll_per_obs(eta, y)))
    return out


def paired_summary(diffs: list[float] | np.ndarray, M: int | None = None,
                   margin: float = 0.005, alpha: float = 0.05) -> dict[str, Any]:
    d = np.asarray(diffs, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = int(d.size)
    if n < 2:
        return {"n": n, "mean": float(d.mean()) if n else None, "sd": None, "se": None,
                "ci95_unadj": None, "ci95_adj": None, "M": M, "sign_adj": "INSUFFICIENT"}
    mean = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    df = n - 1
    tu = float(tdist.ppf(1.0 - alpha / 2.0, df))
    ci_u = [mean - tu * se, mean + tu * se]
    out: dict[str, Any] = {
        "n": n, "df": df, "mean": mean, "sd": sd, "se": se,
        "ci95_unadj": ci_u, "margin": float(margin),
    }
    if M is not None and M > 0:
        ta = float(tdist.ppf(1.0 - alpha / (2.0 * M), df))
        ci_a = [mean - ta * se, mean + ta * se]
        lo, hi = ci_a
        out.update({"M": int(M), "t_crit_adj": ta, "ci95_adj": ci_a})
    else:
        lo, hi = ci_u
        out.update({"M": None, "t_crit_adj": tu, "ci95_adj": ci_u})
    out["sign_adj"] = "POSITIVE" if lo > 0 else ("NEGATIVE" if hi < 0 else "INCONCLUSIVE")
    out["practical_positive_supported"] = bool(mean >= margin and lo > 0)
    out["practical_negative_supported"] = bool(mean <= -margin and hi < 0)
    return out


def emap_exact_torch(model, z1_eval: np.ndarray, z2_eval: np.ndarray,
                     z1_ref: np.ndarray, z2_ref: np.ndarray,
                     device, max_pairs: int = 131072, prior_offset: float = 0.0) -> np.ndarray:
    """Exact weighted-unique product-marginal EMAP on centered binary logits.

    Matches jmhessel/EMAP_EMNLP2020 emap.py exactly when marginals are uniform,
    using empirical unique-value weights so no sampling approximation is needed.
    """
    import torch

    def uniq_w(arr: np.ndarray):
        U, inv, cnt = np.unique(np.asarray(arr, dtype=np.float32), axis=0,
                                return_inverse=True, return_counts=True)
        w = cnt.astype(np.float64) / float(cnt.sum())
        return U, inv.astype(np.int64), w

    def fwd_centered(z1t, z2t):
        eta = model(z1t, z2t)
        if prior_offset != 0.0:
            eta = eta.clone()
            eta[:, 1] = eta[:, 1] - float(prior_offset)
        return eta - eta.mean(dim=-1, keepdim=True)

    U1e, inv1e, _ = uniq_w(z1_eval)
    U2e, inv2e, _ = uniq_w(z2_eval)
    U1r, _, w1r = uniq_w(z1_ref)
    U2r, _, w2r = uniq_w(z2_ref)
    K = 2
    model.eval()
    with torch.no_grad():
        # row mean E_{z2' ~ ref}[f(z1e, z2')]
        z1e_t = torch.as_tensor(U1e, dtype=torch.float32, device=device)
        z2r_t = torch.as_tensor(U2r, dtype=torch.float32, device=device)
        w2r_t = torch.as_tensor(w2r, dtype=torch.float64, device=device)
        A, B = z1e_t.shape[0], z2r_t.shape[0]
        row_e = np.empty((A, K), dtype=np.float64)
        step = max(1, max_pairs // max(1, B))
        for s in range(0, A, step):
            r = min(step, A - s)
            z1 = z1e_t[s:s + r].repeat_interleave(B, dim=0)
            z2 = z2r_t.repeat(r, 1)
            row_e[s:s + r] = torch.einsum(
                "rbk,b->rk", fwd_centered(z1, z2).reshape(r, B, K).double(), w2r_t
            ).cpu().numpy()

        # col mean E_{z1' ~ ref}[f(z1', z2e)]
        z1r_t = torch.as_tensor(U1r, dtype=torch.float32, device=device)
        z2e_t = torch.as_tensor(U2e, dtype=torch.float32, device=device)
        w1r_t = torch.as_tensor(w1r, dtype=torch.float64, device=device)
        Ar, Be = z1r_t.shape[0], z2e_t.shape[0]
        col_e = np.empty((Be, K), dtype=np.float64)
        step = max(1, max_pairs // max(1, Ar))
        for s in range(0, Be, step):
            r = min(step, Be - s)
            z1 = z1r_t.repeat(r, 1)
            z2 = z2e_t[s:s + r].repeat_interleave(Ar, dim=0)
            col_e[s:s + r] = torch.einsum(
                "rak,a->rk", fwd_centered(z1, z2).reshape(r, Ar, K).double(), w1r_t
            ).cpu().numpy()

        # grand mean E_{z1' ~ ref, z2' ~ ref}[f(z1', z2')]
        step = max(1, max_pairs // max(1, B))
        grand = np.zeros(K, dtype=np.float64)
        for s in range(0, Ar, step):
            r = min(step, Ar - s)
            z1 = z1r_t[s:s + r].repeat_interleave(B, dim=0)
            z2 = z2r_t.repeat(r, 1)
            rm = torch.einsum(
                "rbk,b->rk", fwd_centered(z1, z2).reshape(r, B, K).double(), w2r_t
            ).cpu().numpy()
            grand += (w1r[s:s + r, None] * rm).sum(axis=0)

    return row_e[inv1e] + col_e[inv2e] - grand[None, :]


def emap_exact_bilinear(fit: dict[str, Any], Z1_eval: np.ndarray, Z2_eval: np.ndarray,
                        Z1_ref: np.ndarray, Z2_ref: np.ndarray) -> np.ndarray:
    """Closed-form exact EMAP for binary bilinear logistic model."""
    m1 = np.asarray(Z1_ref, dtype=np.float64).mean(axis=0)
    m2 = np.asarray(Z2_ref, dtype=np.float64).mean(axis=0)
    b = float(fit["b"])
    w1 = fit["w1"]
    w2 = fit["w2"]
    W = fit["W"]
    eta = b + Z1_eval @ w1 + Z2_eval @ w2
    if fit["include_interaction"] and W is not None:
        eta = eta + (Z1_eval @ (W @ m2)) + (Z2_eval @ (W.T @ m1)) - float(m1 @ W @ m2)
    return np.column_stack([-0.5 * eta, 0.5 * eta])
