"""A2-S6B core data, metric, and statistical helpers."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from scipy.special import expit, logsumexp, softmax
from scipy.stats import t as tdist
from sklearn.metrics import average_precision_score, roc_auc_score

from acmmm.paper_a import a2s6b_common as c
from acmmm.paper_a import a2s6b_models as M
from acmmm.paper_a import a2s5_data as data_mod
from acmmm.paper_a import a2s5_experiment as ex5


def load_task_data(task: str) -> dict[str, Any]:
    d = data_mod.load_task(task, c.SOURCE_A2S5_STAGE / "prepared")
    d["K"] = len(d["class_names"])
    return d


def preprocess_outer(X1: np.ndarray, X2: np.ndarray, tr_idx: np.ndarray, ev_idx: np.ndarray,
                     dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    Z1tr, Z1ev, Z2tr, Z2ev, meta = ex5._preprocess(
        X1[tr_idx], X2[tr_idx], X1[ev_idx], X2[ev_idx], int(dim), "raw_centered_pca")
    return Z1tr, Z1ev, Z2tr, Z2ev, meta


def group_indices(task_data: dict[str, Any], group_names: list[str]) -> np.ndarray:
    gs = task_data["groups"].astype(str)
    return np.sort(np.concatenate([np.where(gs == g)[0] for g in group_names]).astype(np.int64))


def fold_indices(task_data: dict[str, Any], split_fold: dict[str, Any],
                 budgets: str = "100") -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    bud = split_fold["budgets"][str(budgets)]
    tr_idx = group_indices(task_data, list(bud["selected_train_groups"]))
    ev_idx = group_indices(task_data, list(split_fold["eval_groups"]))
    inner = []
    gs = task_data["groups"].astype(str)
    for inf in bud["inner_folds"]:
        itr = group_indices(task_data, list(inf["train_groups"]))
        iva = group_indices(task_data, list(inf["val_groups"]))
        inner.append({"fold": int(inf["fold"]), "train_idx": itr, "val_idx": iva,
                      "train_groups": list(inf["train_groups"]), "val_groups": list(inf["val_groups"])})
    return tr_idx, ev_idx, inner


def group_codes_from_names(groups: np.ndarray) -> tuple[list[str], np.ndarray, np.ndarray]:
    groups = np.asarray(groups).astype(str)
    uniq = sorted(set(groups.tolist()))
    mp = {g: i for i, g in enumerate(uniq)}
    codes = np.asarray([mp[g] for g in groups.tolist()], dtype=np.int64)
    counts = np.bincount(codes, minlength=len(uniq)).astype(np.float64)
    return uniq, codes, counts


def group_mean_nll_np(eta: np.ndarray, y: np.ndarray, K: int, codes: np.ndarray,
                      counts: np.ndarray) -> np.ndarray:
    eta = np.asarray(eta, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    if K == 2:
        loss = np.logaddexp(0.0, eta[:, 1] - eta[:, 0]) - (eta[:, 1] - eta[:, 0]) * y
        # softmax with centered 2-vector is identical to binary NLL
    else:
        lse = logsumexp(eta, axis=1)
        loss = lse - eta[np.arange(y.size), y]
    sums = np.bincount(codes, weights=loss, minlength=counts.size)
    return sums / counts


def nll_from_logits(eta: np.ndarray, y: np.ndarray) -> np.ndarray:
    eta = np.asarray(eta, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    lse = logsumexp(eta, axis=1)
    return lse - eta[np.arange(y.size), y]


def probs_from_logits(eta: np.ndarray) -> np.ndarray:
    eta = np.asarray(eta, dtype=np.float64)
    return softmax(eta, axis=1)


def calibration_logistic(p: np.ndarray, y: np.ndarray, eps: float = 1e-12, tol: float = 1e-8,
                         max_iter: int = 100) -> dict[str, Any]:
    p = np.asarray(p, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    pc = np.clip(p, eps, 1.0 - eps); z = np.log(pc / (1.0 - pc))
    a, b = 0.0, 1.0; conv = False; it_done = 0
    for it in range(1, max_iter + 1):
        it_done = it
        q = expit(a + b * z); w = q * (1.0 - q)
        g0 = float(np.sum(q - y)); g1 = float(np.sum((q - y) * z))
        if max(abs(g0), abs(g1)) <= tol:
            conv = True; break
        h00 = float(np.sum(w)); h01 = float(np.sum(w * z)); h11 = float(np.sum(w * z * z))
        det = h00 * h11 - h01 * h01
        if (not np.isfinite(det)) or abs(det) <= 1e-18 or h00 <= 0 or h11 <= 0:
            h00 += 1e-10; h11 += 1e-10; det = h00 * h11 - h01 * h01
        if not np.isfinite(det) or abs(det) <= 1e-30:
            break
        da = (-g0 * h11 + g1 * h01) / det; db = (-g1 * h00 + g0 * h01) / det
        if not (np.isfinite(da) and np.isfinite(db)):
            break
        a += float(da); b += float(db)
    if not conv:
        q = expit(a + b * z)
        conv = max(abs(float(np.sum(q - y))), abs(float(np.sum((q - y) * z)))) <= tol
    return {"calibration_intercept": float(a) if math.isfinite(a) else None,
            "calibration_slope": float(b) if math.isfinite(b) else None,
            "calibration_converged": bool(conv), "calibration_iterations": int(it_done)}


def obs_metrics(eta: np.ndarray, y: np.ndarray, K: int) -> dict[str, Any]:
    eta = np.asarray(eta, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    loss = nll_from_logits(eta, y); probs = probs_from_logits(eta); pred = np.argmax(probs, axis=1)
    recalls = [float(np.mean(pred[y == k] == k)) for k in range(K) if np.any(y == k)]
    out: dict[str, Any] = {
        "n_samples": int(y.size), "nll_mean_obs": float(np.mean(loss)),
        "accuracy": float(np.mean(pred == y)),
        "balanced_accuracy": float(np.mean(recalls)) if recalls else None,
    }
    onehot = np.eye(K)[y]
    out["brier"] = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
    conf = np.max(probs, axis=1); predp = probs[np.arange(y.size), pred]
    ece = 0.0; bins = np.linspace(0.0, 1.0, 11)
    for b in range(10):
        mask = (conf >= bins[b]) & ((conf < bins[b + 1]) if b < 9 else (conf <= bins[b + 1]))
        if np.any(mask):
            ece += float(np.mean(mask) * abs(np.mean(predp[mask]) - np.mean(pred[mask] == y[mask])))
    out["ece_10bin"] = float(ece)
    if K == 2:
        p1 = probs[:, 1]
        out["auroc"] = float(roc_auc_score(y, p1)) if len(np.unique(y)) == 2 else None
        out["average_precision"] = float(average_precision_score(y, p1)) if len(np.unique(y)) == 2 else None
        cal = calibration_logistic(p1, y); out.update(cal)
    else:
        try:
            out["auroc_ovr_macro"] = float(roc_auc_score(y, probs, multi_class="ovr", average="macro"))
            out["average_precision_ovr_macro"] = float(average_precision_score(onehot, probs, average="macro"))
        except Exception:
            out["auroc_ovr_macro"] = None; out["average_precision_ovr_macro"] = None
        out.update({"auroc": None, "average_precision": None,
                    "calibration_intercept": None, "calibration_slope": None,
                    "calibration_converged": None, "calibration_iterations": None})
    return out


def paired_row(diffs: np.ndarray, M: int | None, practical: bool = False,
               margin: float = 0.005) -> dict[str, Any]:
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


def torch_forward_centered(model: torch.nn.Module, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    return M.center_logits(model(z1, z2))


def row_mean_over_second(model: torch.nn.Module, za: np.ndarray, zb: np.ndarray, K: int,
                         device: torch.device, max_pairs: int = 131072) -> np.ndarray:
    """For each row of za, mean centered logits of model(za_i, zb_j) over all zb_j."""
    model.eval()
    za_t = torch.as_tensor(za, dtype=torch.float32, device=device)
    zb_t = torch.as_tensor(zb, dtype=torch.float32, device=device)
    A = za_t.shape[0]; B = zb_t.shape[0]
    out = np.empty((A, K), dtype=np.float64)
    rows = max(1, int(max_pairs) // max(1, B))
    with torch.no_grad():
        for start in range(0, A, rows):
            r = min(rows, A - start)
            z1 = za_t[start:start + r].repeat_interleave(B, dim=0)
            z2 = zb_t.repeat(r, 1)
            eta = torch_forward_centered(model, z1, z2).reshape(r, B, K).mean(dim=1)
            out[start:start + r] = eta.detach().cpu().numpy().astype(np.float64)
    return out


def col_mean_over_first(model: torch.nn.Module, za: np.ndarray, zb: np.ndarray, K: int,
                        device: torch.device, max_pairs: int = 131072) -> np.ndarray:
    """For each row of zb, mean centered logits of model(za_i, zb_j) over all za_i."""
    model.eval()
    za_t = torch.as_tensor(za, dtype=torch.float32, device=device)
    zb_t = torch.as_tensor(zb, dtype=torch.float32, device=device)
    A = za_t.shape[0]; B = zb_t.shape[0]
    out = np.empty((B, K), dtype=np.float64)
    cols = max(1, int(max_pairs) // max(1, A))
    with torch.no_grad():
        for start in range(0, B, cols):
            r = min(cols, B - start)
            z1 = za_t.repeat(r, 1)
            z2 = zb_t[start:start + r].repeat_interleave(A, dim=0)
            eta = torch_forward_centered(model, z1, z2).reshape(r, A, K).mean(dim=1)
            out[start:start + r] = eta.detach().cpu().numpy().astype(np.float64)
    return out


def chunked_emap_terms(model: torch.nn.Module, z1_eval: np.ndarray, z2_eval: np.ndarray,
                       z1_ref: np.ndarray, z2_ref: np.ndarray, K: int, device: torch.device,
                       max_pairs: int = 131072) -> dict[str, np.ndarray]:
    """Exact chunked product-marginal EMAP terms for a frozen neural logit function.

    Returns t1 (eval x K; mean over ref z2), t2 (eval x K; mean over ref z1),
    const (K,; double mean over ref pairs), and emap_obs = t1 + t2 - const.
    """
    t1 = row_mean_over_second(model, z1_eval, z2_ref, K, device, max_pairs)
    t2 = col_mean_over_first(model, z1_ref, z2_eval, K, device, max_pairs)
    t1_ref = row_mean_over_second(model, z1_ref, z2_ref, K, device, max_pairs)
    const = np.mean(t1_ref, axis=0)
    emap = t1 + t2 - const[None, :]
    emap = emap - np.mean(emap, axis=1, keepdims=True)
    return {"t1": t1, "t2": t2, "const": const, "emap_obs": emap}


def fit_linear_additive_projection(z1_tr: np.ndarray, z2_tr: np.ndarray, target_tr: np.ndarray,
                                   z1_ev: np.ndarray, z2_ev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z1_tr = np.asarray(z1_tr, dtype=np.float64); z2_tr = np.asarray(z2_tr, dtype=np.float64)
    target_tr = np.asarray(target_tr, dtype=np.float64)
    Atr = np.column_stack([np.ones(z1_tr.shape[0]), z1_tr, z2_tr])
    Aev = np.column_stack([np.ones(z1_ev.shape[0]), z1_ev, z2_ev])
    coef, *_ = np.linalg.lstsq(Atr, target_tr, rcond=None)
    eta = np.asarray(Aev @ coef, dtype=np.float64)
    eta = eta - np.mean(eta, axis=1, keepdims=True)
    return eta, np.asarray(coef, dtype=np.float64)


def linear_additive_predict(z1: np.ndarray, z2: np.ndarray, coef: np.ndarray) -> np.ndarray:
    z1 = np.asarray(z1, dtype=np.float64); z2 = np.asarray(z2, dtype=np.float64)
    A = np.column_stack([np.ones(z1.shape[0]), z1, z2])
    eta = np.asarray(A @ np.asarray(coef, dtype=np.float64), dtype=np.float64)
    return eta - np.mean(eta, axis=1, keepdims=True)
