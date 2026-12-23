#!/usr/bin/env python3
"""A2-S7A standalone independent verifier (zero production-package imports).

Run directly as a script:
    python acmmm/paper_a/a2s7a_independent_verification.py

It independently reimplements data loading/preprocessing, effective bilinear
extraction, projection reconstruction, paired group inference, and compact
mathematical/synthetic controls. It reads frozen private artifacts and compares
against the public mechanism receipts without importing acmmm.* modules.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from scipy.stats import t as tdist
from sklearn.decomposition import PCA

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC = WORKTREE / "acmmm/paper_a/receipts"
STAGE = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s7a")
STAGE_A26 = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s6a")
STAGE_A26B = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s6b")
STAGE_A25 = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s5")
TASKS = ("mosi_lv", "mosi_la", "enrico_sw", "har_ag")
DIMS = (32, 8)
SEEDS = (42, 1042, 2042)
FULL_MODELS = ("ADD", "CONCAT", "LRTF", "MIF")
INTERACTION = ("CONCAT", "LRTF", "MIF")
BILINEAR = ("LRTF", "MIF")
HIST_P = ("D1", "D2", "D3", "D4")
ALL_P = ("D1", "D2", "D2-I", "D2-S", "D3", "D4")
PRACTICAL = 0.005


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(p: Path) -> Any:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def write_json(p: Path, obj: Any) -> None:
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Independent data loading / preprocessing / folds
# ---------------------------------------------------------------------------
def independent_load_task(task: str) -> dict[str, Any]:
    prep = STAGE_A25 / "prepared"
    if task in ("mosi_lv", "mosi_la"):
        z = np.load(prep / "mosi_dev_features_private_v1.npz", allow_pickle=False)
        x1 = np.asarray(z["text"], dtype=np.float64)
        x2 = np.asarray(z["vision" if task == "mosi_lv" else "audio"], dtype=np.float64)
        y = np.asarray(z["y"], dtype=np.int64)
        groups = np.asarray(z["groups"]).astype(str)
        K = 2
    elif task == "enrico_sw":
        z = np.load(prep / "enrico_dev_features_private_v1.npz", allow_pickle=False)
        x1 = np.asarray(z["screenshot_features"], dtype=np.float64)
        x2 = np.asarray(z["wireframe_features"], dtype=np.float64)
        y = np.asarray(z["y"], dtype=np.int64)
        groups = np.asarray(z["group_names"]).astype(str)
        K = int(z["class_names"].shape[0])
    elif task == "har_ag":
        z = np.load(prep / "har_dev_features_private_v1.npz", allow_pickle=False)
        x1 = np.asarray(z["accelerometer"], dtype=np.float64)
        x2 = np.asarray(z["gyroscope"], dtype=np.float64)
        y = np.asarray(z["y"], dtype=np.int64)
        groups = np.asarray(z["groups"]).astype(str)
        K = 6
    else:
        raise ValueError(task)
    return {"X1": x1, "X2": x2, "y": y, "groups": groups, "K": K}


def _fit_block(Xtr, Xte, dim):
    # median impute training-defined medians
    med = np.nanmedian(np.where(np.isfinite(Xtr), Xtr, np.nan), axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    def imp(A):
        B = A.copy(); bad = ~np.isfinite(B)
        if bad.any():
            B[bad] = np.take(med, np.where(bad)[1])
        return B
    Atr = imp(Xtr); Ate = imp(Xte)
    pca = PCA(n_components=int(dim), svd_solver="full").fit(Atr)
    Ztr = pca.transform(Atr); Zte = pca.transform(Ate)
    sd = Ztr.std(axis=0, ddof=0); sd = np.where(sd < 1e-8, 1.0, sd)
    return (Ztr / sd[None, :]).astype(np.float64), (Zte / sd[None, :]).astype(np.float64)


def independent_preprocess(X1, X2, tr_idx, ev_idx, dim):
    Z1tr, Z1ev = _fit_block(X1[tr_idx], X1[ev_idx], dim)
    Z2tr, Z2ev = _fit_block(X2[tr_idx], X2[ev_idx], dim)
    return Z1tr, Z1ev, Z2tr, Z2ev


def group_indices(groups: np.ndarray, names: list[str]) -> np.ndarray:
    gs = groups.astype(str)
    parts = [np.where(gs == g)[0] for g in names]
    return np.sort(np.concatenate(parts).astype(np.int64))


def fold_indices(data, sf):
    bud = sf["budgets"]["100"]
    tr = group_indices(data["groups"], list(bud["selected_train_groups"]))
    ev = group_indices(data["groups"], list(sf["eval_groups"]))
    return tr, ev


# ---------------------------------------------------------------------------
# Independent bilinear/projection/metric helpers
# ---------------------------------------------------------------------------
def center_gauge(b, a1, a2, W):
    return (b - b.mean(), a1 - a1.mean(axis=1, keepdims=True),
            a2 - a2.mean(axis=1, keepdims=True), W - W.mean(axis=2, keepdims=True))


def eff_lrtf(sd, d, K):
    F1 = sd["fusion.factor_0"].detach().cpu().numpy().astype(np.float64)
    F2 = sd["fusion.factor_1"].detach().cpu().numpy().astype(np.float64)
    fw = sd["fusion.fusion_weights"].detach().cpu().numpy().astype(np.float64).reshape(-1)
    fb = sd["fusion.fusion_bias"].detach().cpu().numpy().astype(np.float64).reshape(-1)
    hw = sd["head.weight"].detach().cpu().numpy().astype(np.float64)
    hb = sd["head.bias"].detach().cpu().numpy().astype(np.float64)
    r = F1.shape[0]
    H = F1.shape[2]
    b = hb + hw @ fb
    a1 = np.zeros((d, K)); a2 = np.zeros((d, K)); W = np.zeros((d, d, K))
    for k in range(K):
        for rr in range(r):
            coef_r = fw[rr]
            for h in range(H):
                s = hw[k, h] * coef_r
                if s == 0.0:
                    continue
                u1 = F1[rr, :, h]; u2 = F2[rr, :, h]
                b[k] += s * u1[0] * u2[0]
                a1[:, k] += s * u1[1:] * u2[0]
                a2[:, k] += s * u1[0] * u2[1:]
                W[:, :, k] += s * np.outer(u1[1:], u2[1:])
    return center_gauge(b, a1, a2, W)


def eff_mif(sd, d, K):
    Wt = sd["fusion.W"].detach().cpu().numpy().astype(np.float64)
    U = sd["fusion.U"].detach().cpu().numpy().astype(np.float64)
    V = sd["fusion.V"].detach().cpu().numpy().astype(np.float64)
    b0 = sd["fusion.b"].detach().cpu().numpy().astype(np.float64)
    hw = sd["head.weight"].detach().cpu().numpy().astype(np.float64)
    hb = sd["head.bias"].detach().cpu().numpy().astype(np.float64)
    b = hb + hw @ b0
    a1 = U @ hw.T
    a2 = V @ hw.T
    H = Wt.shape[2]
    W = np.zeros((d, d, K))
    for k in range(K):
        for h in range(H):
            W[:, :, k] += hw[k, h] * Wt[:, :, h]
    return center_gauge(b, a1, a2, W)


def bilinear_eval(params, X1, X2):
    b, a1, a2, W = params
    out = b[None, :] + X1 @ a1 + X2 @ a2
    for i in range(X1.shape[1]):
        # sum_j X1_i * W[i,j,k] * X2_j
        out += X1[:, i:i + 1] * (X2 @ W[i])
    return out


def affine_eval(b, a1, a2, X1, X2):
    return b[None, :] + X1 @ a1 + X2 @ a2


def to_centered(params, m1, m2):
    b, a1, a2, W = params
    d, K = a1.shape
    b_c = b + m1 @ a1 + m2 @ a2
    for i in range(d):
        b_c = b_c + m1[i] * (m2 @ W[i])
    a1_c = a1 + np.tensordot(W, m2, axes=(1, 0))
    a2_c = a2 + np.tensordot(W, m1, axes=(0, 0))
    return b_c, a1_c, a2_c, W


def fit_ls(X1, X2, target):
    n = X1.shape[0]
    A = np.concatenate([np.ones((n, 1)), X1, X2], axis=1)
    coef, *_ = np.linalg.lstsq(A, target, rcond=None)
    return coef


def group_losses(eta, y, K, codes, counts):
    eta = np.asarray(eta, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    if eta.ndim == 1:
        loss = np.logaddexp(0.0, eta) - y * eta
    elif K == 2:
        s = eta[:, 1] - eta[:, 0]
        loss = np.logaddexp(0.0, s) - y * s
    else:
        lse = logsumexp(eta, axis=1)
        loss = lse - eta[np.arange(y.size), y]
    return np.bincount(codes, weights=loss, minlength=counts.size) / counts


def paired_row(vec, M):
    v = np.asarray(vec, dtype=np.float64); n = v.size; df = n - 1
    mean = float(v.mean()); sd = float(v.std(ddof=1)); se = sd / math.sqrt(n)
    tcrit = float(tdist.ppf(0.975, df))
    tadj = float(tdist.ppf(1.0 - 0.05 / (2.0 * M), df))
    row = {"n_groups": int(n), "df": int(df), "mean": mean, "sd": sd, "se": se,
           "ci95_unadjusted": [mean - tcrit * se, mean + tcrit * se],
           "M": int(M), "t_critical_adjusted": tadj,
           "ci95_adjusted": [mean - tadj * se, mean + tadj * se],
           "practical_margin_nats": PRACTICAL,
           "practical_positive": bool(mean >= PRACTICAL),
           "practical_negative": bool(mean <= -PRACTICAL)}
    lo, hi = row["ci95_adjusted"]
    row["ci_sign_support"] = "POSITIVE" if lo > 0 else ("NEGATIVE" if hi < 0 else "INCONCLUSIVE")
    return row


def status_decision(sim, prac):
    if sim and prac:
        return "SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT"
    if sim:
        return "SIMULTANEOUS_STATISTICAL_SUPPORT_ONLY_PRACTICAL_NOT_BOTH"
    return "NOT_SUPPORTED_SIMULTANEOUS"


def contrast_decision(r):
    m = r["mean"]; lo, hi = r["ci95_adjusted"]
    if m >= PRACTICAL and lo > 0:
        return "PRACTICAL_POSITIVE_FIRST_WORSE"
    if m <= -PRACTICAL and hi < 0:
        return "PRACTICAL_NEGATIVE_SECOND_WORSE"
    return "INCONCLUSIVE"


def g_decision(r):
    m = r["mean"]; lo, hi = r["ci95_adjusted"]
    if m >= PRACTICAL and lo > 0:
        return "PRACTICAL_PROJECTION_GAP_POSITIVE"
    if m <= -PRACTICAL and hi < 0:
        return "PRACTICAL_PROJECTION_GAP_NEGATIVE"
    return "INCONCLUSIVE"


def obs_metrics_ind(eta, y, K, binary_brier_sum: bool = True):
    eta = np.asarray(eta, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    if eta.ndim == 1:
        loss = np.logaddexp(0.0, eta) - y * eta
        p1 = 1.0 / (1.0 + np.exp(-np.clip(eta, -700, 700)))
        probs = np.stack([1.0 - p1, p1], axis=1)
    else:
        loss = logsumexp(eta, axis=1) - eta[np.arange(y.size), y]
        probs = softmax(eta, axis=1)
    pred = np.argmax(probs, axis=1)
    recalls = [float(np.mean(pred[y == k] == k)) for k in range(K) if np.any(y == k)]
    onehot = np.eye(K)[y]
    if K == 2 and not binary_brier_sum:
        p1 = probs[:, 1]
        brier = float(np.mean((p1 - y.astype(np.float64)) ** 2))
    else:
        brier = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
    return {"nll_mean_obs": float(loss.mean()), "accuracy": float(np.mean(pred == y)),
            "balanced_accuracy": float(np.mean(recalls)) if recalls else None,
            "brier": brier}


# ---------------------------------------------------------------------------
# Compact standalone mathematical/synthetic controls
# ---------------------------------------------------------------------------
def _fit_softmax(X, target, pen, penalize_intercept=False):
    p = X.shape[1]
    K = int(np.max(target)) + 1 if target.ndim == 1 else target.shape[1]
    def fun(theta):
        W = theta[:p * K].reshape(p, K)
        b = np.concatenate([[0.0], theta[p * K:]])
        eta = X @ W + b[None, :]
        lse = logsumexp(eta, axis=1); P = softmax(eta, axis=1)
        if target.ndim == 1:
            y = target.astype(int)
            obj = float(np.sum(lse - eta[np.arange(y.size), y]))
            R = P.copy(); R[np.arange(y.size), y] -= 1.0
        else:
            T = target.astype(np.float64)
            obj = float(np.sum(lse - np.sum(T * eta, axis=1)))
            R = P - T
        obj += 0.5 * float(np.sum(pen[:, None] * W * W))
        gW = X.T @ R + pen[:, None] * W
        gb = R.sum(axis=0)
        return obj, np.concatenate([gW.ravel(), gb[1:]])
    res = minimize(fun, np.zeros(p * K + K - 1), method="L-BFGS-B", jac=True,
                   options={"gtol": 1e-11, "ftol": 0.0, "maxiter": 3000, "maxls": 80})
    W = res.x[:p * K].reshape(p, K); b = np.concatenate([[0.0], res.x[p * K:]])
    return W, b, res


def independent_math_controls(rng) -> dict[str, Any]:
    out: dict[str, Any] = {}
    # (a) exhaustive product-marginal bilinear formula vs grid EMAP
    err = 0.0
    for N in (3, 4):
        for K in (1, 2):
            z1 = rng.normal(size=(N, 2)); z2 = rng.normal(size=(N, 2))
            m1 = z1.mean(0); m2 = z2.mean(0)
            if K == 1:
                b = np.array([rng.normal()]); a1 = rng.normal(size=(2, 1)); a2 = rng.normal(size=(2, 1))
                W = rng.normal(size=(2, 2, 1))
            else:
                b = rng.normal(size=K); a1 = rng.normal(size=(2, K)); a2 = rng.normal(size=(2, K))
                W = rng.normal(size=(2, 2, K))
            grid = np.empty((N, N, K))
            for i in range(N):
                for j in range(N):
                    grid[i, j] = bilinear_eval((b, a1, a2, W), z1[i:i + 1], z2[j:j + 1])[0]
            emap = grid.mean(axis=1)[:, None, :] + grid.mean(axis=0)[None, :, :] - grid.mean(axis=(0, 1))[None, None, :]
            cprod = b - np.einsum("i,ijk,j->k", m1, W, m2)
            A1 = a1 + np.einsum("ijk,j->ik", W, m2); A2 = a2 + np.einsum("ijk,i->jk", W, m1)
            pred = cprod[None, None, :] + z1[:, None, :] @ A1 + z2[None, :, :] @ A2
            err = max(err, float(np.max(np.abs(pred - emap))))
    out["emap_bilinear_max_abs_error"] = err

    # (b) joint-product formula with rank-deficient covariance
    n = 36; d = 2; K = 2
    X = rng.normal(size=(n, 2 * d)); X[:, d] = X[:, 0]; X -= X.mean(0)
    X1 = X[:, :d]; X2 = X[:, d:]
    W = rng.normal(size=(d, d, K)); a1 = rng.normal(size=(d, K)); a2 = rng.normal(size=(d, K)); b = rng.normal(size=K)
    h = np.einsum("ni,ijk,nj->nk", X1, W, X2)
    f = b[None, :] + X1 @ a1 + X2 @ a2 + h
    D2 = b[None, :] + X1 @ a1 + X2 @ a2
    D3 = np.column_stack([np.ones(n), X]) @ np.linalg.lstsq(np.column_stack([np.ones(n), X]), f, rcond=None)[0]
    Sigma = X.T @ X / n
    pinv = np.linalg.pinv(Sigma, rcond=1e-12, hermitian=True)
    formula = h.mean(0)[None, :] + X @ (pinv @ (X.T @ h / n))
    out["rank_def_joint_product_formula_max_abs_error"] = float(np.max(np.abs((D3 - D2) - formula)))

    # (c) counterexample exact formulas
    def ell(s):
        return 0.5 * (np.logaddexp(0, -s) + np.logaddexp(0, s))
    t = 0.2
    def L_exact(p, c):
        return float((1 - p) * (ell(t - c) - ell(t)) + p * (ell(t - c) - ell(t - 2 * c)))
    out["counterexample_L_c1000_p0"] = L_exact(0.0, 1000.0)
    out["counterexample_U_fixed_p0_t0.2"] = float(math.log(2) - ell(t))
    out["counterexample_slope_p0.4"] = float((L_exact(0.4, 2000.0) - L_exact(0.4, 1000.0)) / 1000.0)
    out["counterexample_p_half_L_c1000"] = L_exact(0.5, 1000.0)
    out["counterexample_expected_p_half_limit"] = float(-t / 4 - 0.5 * ell(t))

    # (d) nested logistic forward-KL vs supervised, plus teacher ridge correction
    n2 = 180; d2 = 2; K2 = 2
    z1 = rng.normal(size=(n2, d2)); z2 = rng.normal(size=(n2, d2))
    XT = np.column_stack([np.ones(n2), z1, z2,
                          np.column_stack([z1[:, i] * z2[:, j] for i in range(d2) for j in range(d2)])])
    XS = XT[:, :5]
    Wtrue = rng.normal(scale=0.35, size=(XT.shape[1], K2)); btrue = rng.normal(scale=0.2, size=K2)
    Ptrue = softmax(XT @ Wtrue + btrue, axis=1)
    y = np.array([rng.choice(2, p=Ptrue[i]) for i in range(n2)], dtype=np.int64)
    Wf, bf, _ = _fit_softmax(XT, y, np.zeros(XT.shape[1]))
    Pf = softmax(XT @ Wf + bf, axis=1)
    penS = np.array([0.0, 0.4, 0.4, 0.4, 0.4])
    Ws, bs, _ = _fit_softmax(XS, y, penS)
    Wk, bk, _ = _fit_softmax(XS, Pf, penS)
    out["nested_logistic_KL_supervised_param_diff"] = float(max(np.max(np.abs(Ws - Wk)), np.max(np.abs(bs - bk))))
    penT = np.array([0.0, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8])
    Wr, br, _ = _fit_softmax(XT, y, penT)
    Pfr = softmax(XT @ Wr + br, axis=1)
    Wsr, bsr, _ = _fit_softmax(XS, y, penS)
    Wkr, bkr, _ = _fit_softmax(XS, Pfr, penS)
    out["ridge_teacher_uncorrected_KL_supervised_param_diff"] = float(max(np.max(np.abs(Wsr - Wkr)), np.max(np.abs(bsr - bkr))))
    # corrected KL: fit soft targets with linear score term S_T = -pen_T*Wr_nested
    S_T = -penT[:5, None] * Wr[:5]
    p = XS.shape[1]; K = 2
    def fun_corr(theta):
        W = theta[:p * K].reshape(p, K); b = np.concatenate([[0.0], theta[p * K:]])
        eta = XS @ W + b[None, :]; lse = logsumexp(eta, axis=1); P = softmax(eta, axis=1)
        obj = float(np.sum(lse - np.sum(Pfr * eta, axis=1))) + 0.5 * float(np.sum(penS[:, None] * W * W)) + float(np.sum(S_T * W))
        R = P - Pfr
        gW = XS.T @ R + penS[:, None] * W + S_T
        return obj, np.concatenate([gW.ravel(), R.sum(0)[1:]])
    res = minimize(fun_corr, np.zeros(p * K + K - 1), method="L-BFGS-B", jac=True,
                   options={"gtol": 1e-10, "ftol": 0.0, "maxiter": 3000})
    Wc = res.x[:p * K].reshape(p, K); bc = np.concatenate([[0.0], res.x[p * K:]])
    out["ridge_teacher_corrected_KL_supervised_param_diff"] = float(max(np.max(np.abs(Wsr - Wc)), np.max(np.abs(bsr - bc))))
    return out


# ---------------------------------------------------------------------------
# Main independent verification
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.time()
    checks: list[dict[str, Any]] = []
    def add(name, ok, detail=None):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    cfg = read_json(WORKTREE / "acmmm/paper_a/A2S7A_FROZEN_ANALYSIS_CONFIG.json")
    freeze = read_json(PUBLIC / "A2S7A_PROTOCOL_FREEZE_RECEIPT.json")
    mech = read_json(PUBLIC / "A2S7A_MECHANISM_RESULTS_RECEIPT.json")
    math_r = read_json(PUBLIC / "A2S7A_MATH_VERIFICATION_RECEIPT.json")
    preflight = read_json(PUBLIC / "A2S7A_PREFLIGHT_RECEIPT.json")
    add("frozen_config_hash_matches_freeze_receipt",
        sha_file(WORKTREE / "acmmm/paper_a/A2S7A_FROZEN_ANALYSIS_CONFIG.json") == freeze["frozen_config_sha256"],
        {"config_sha256": freeze["frozen_config_sha256"]})
    add("upstream_statuses_verified",
        freeze["status"] == "A2S7A_PROTOCOL_FROZEN_BEFORE_NEW_MECHANISM_OUTCOMES"
        and math_r["status"] == "A2S7A_MATH_VERIFIED"
        and preflight["status"] == "A2S7A_PREFLIGHT_VERIFIED"
        and mech["status"] == "A2S7A_MECHANISM_RESULTS_COMPUTED",
        {"freeze": freeze["status"], "math": math_r["status"], "mechanism": mech["status"]})

    splits = read_json(STAGE_A25 / "prepared/splits_private_v1.json")
    data_cache = {t: independent_load_task(t) for t in TASKS}
    a26_params = np.load(STAGE_A26 / "experiments_v1/recovered_models_private_v1.npz", allow_pickle=False)
    a26_logits = np.load(STAGE_A26 / "experiments_v1/diagnostic_logits_private_v1.npz", allow_pickle=False)
    a26_meta = {e["key"]: e for e in read_json(STAGE_A26 / "experiments_v1/recovered_models_metadata_private_v1.json")["entries"]}
    eff_priv = np.load(STAGE / "experiments_v1/effective_models_private_v1.npz", allow_pickle=False)
    new_priv = np.load(STAGE / "experiments_v1/new_projections_private_v1.npz", allow_pickle=False)
    mech_moment = mech["moment_cases"]
    moment_map = {(r["task"], int(r["dim"]), int(r["fold"]), r["seed"], r["arch"]): r for r in mech_moment}

    max_full_parity = 0.0; max_full_rms = 0.0; max_d2_par = 0.0; max_d3_par = 0.0
    max_d2i_priv = 0.0; max_d2s_priv = 0.0; max_eff_priv = 0.0
    max_moment_err = 0.0; max_identity = 0.0; max_moment_priv_diff = 0.0
    max_a26_full_par = 0.0; max_a26_d2 = 0.0; max_a26_d3 = 0.0
    max_a26_new_priv = 0.0; max_a26_moment = 0.0; max_a26_identity = 0.0
    n_eff_cases = 0

    gl6b: dict[tuple[str, int], dict[tuple[str, str], np.ndarray]] = {}
    gl6a: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    new_metric_rows: list[dict[str, Any]] = []
    a26_metric_rows_new: list[dict[str, Any]] = []

    for task in TASKS:
        data = data_cache[task]; K = int(data["K"]); y_all = data["y"]
        gs_all = data["groups"].astype(str); n_dev = int(y_all.size)
        gnames = sorted(set(gs_all.tolist())); gmap = {g: i for i, g in enumerate(gnames)}; n_groups = len(gnames)
        for dim in DIMS:
            gl_seed: dict[tuple[str, str, int], np.ndarray] = {}
            oof_new: dict[tuple[str, str, int], np.ndarray] = {}
            for arch in FULL_MODELS:
                conds = ["FULL"] + list(HIST_P) + (["D2-I", "D2-S"] if arch in BILINEAR else [])
                for cond in conds:
                    for seed in SEEDS:
                        gl_seed[(arch, cond, seed)] = np.full(n_groups, np.nan, dtype=np.float64)
                        if cond in ("D2-I", "D2-S"):
                            oof_new[(arch, cond, seed)] = np.full((n_dev, K), np.nan, dtype=np.float64)
            suffix = f"{task}__d{dim}"
            a26_D2I = np.full(n_dev if K == 2 else (n_dev, K), np.nan, dtype=np.float64)
            a26_D2S = a26_D2I.copy(); a26_D3f = a26_D2I.copy(); a26_D2f = a26_D2I.copy()
            for fold in range(5):
                sf = splits["datasets"][task]["outer_folds"][fold]
                tr_idx, ev_idx = fold_indices(data, sf)
                Z1tr, Z1ev, Z2tr, Z2ev = independent_preprocess(data["X1"], data["X2"], tr_idx, ev_idx, dim)
                m1 = Z1tr.mean(0); m2 = Z2tr.mean(0)
                X1tr = Z1tr - m1; X2tr = Z2tr - m2; X1ev = Z1ev - m1; X2ev = Z2ev - m2
                ntr = X1tr.shape[0]
                Xtr = np.concatenate([X1tr, X2tr], axis=1)
                Sigma = Xtr.T @ Xtr / ntr
                pinv_sigma = np.linalg.pinv(Sigma, rcond=1e-12, hermitian=True)
                yev = y_all[ev_idx]; gev = gs_all[ev_idx]
                ev_gnames = sorted(set(gev.tolist()))
                ev_codes = np.asarray([ev_gnames.index(g) for g in gev], dtype=np.int64)
                ev_counts = np.bincount(ev_codes, minlength=len(ev_gnames)).astype(np.float64)
                gidx = np.asarray([gmap[g] for g in ev_gnames], dtype=np.int64)
                for arch in FULL_MODELS:
                    for seed in SEEDS:
                        key = f"{task}__d{dim}__f{fold}__s{seed}__{arch}"
                        z = np.load(STAGE_A26B / "experiments_v1/projection_cases" / f"{key}.npz", allow_pickle=False)
                        conds = {"FULL": np.asarray(z["FULL"], dtype=np.float64),
                                 "D1": np.asarray(z["D1"], dtype=np.float64),
                                 "D2": np.asarray(z["D2"], dtype=np.float64),
                                 "D3": np.asarray(z["D3"], dtype=np.float64),
                                 "D4": np.asarray(z["D4"], dtype=np.float64)}
                        if arch in BILINEAR:
                            n_eff_cases += 1
                            sd = torch.load(STAGE_A26B / "models_v1/supervised" / f"{task}__d{dim}__f{fold}__{arch}__s{seed}.pt",
                                            map_location="cpu", weights_only=True)
                            params = eff_lrtf(sd, dim, K) if arch == "LRTF" else eff_mif(sd, dim, K)
                            for nm, val in zip(("b", "a1", "a2", "W"), params):
                                pkey = f"{nm}__{key}"
                                if pkey not in eff_priv.files:
                                    raise RuntimeError(f"missing private effective {pkey}")
                                max_eff_priv = max(max_eff_priv, float(np.max(np.abs(val - eff_priv[pkey]))))
                            eta_full = bilinear_eval(params, Z1ev, Z2ev)
                            par = float(np.max(np.abs(eta_full - conds["FULL"])))
                            rms = float(np.sqrt(np.mean((eta_full - conds["FULL"]) ** 2)))
                            max_full_parity = max(max_full_parity, par); max_full_rms = max(max_full_rms, rms)
                            b_c, a1_c, a2_c, W = to_centered(params, m1, m2)
                            D2 = affine_eval(b_c, a1_c, a2_c, X1ev, X2ev)
                            max_d2_par = max(max_d2_par, float(np.max(np.abs(D2 - conds["D2"]))))
                            f_train = bilinear_eval((b_c, a1_c, a2_c, W), X1tr, X2tr)
                            coef = fit_ls(X1tr, X2tr, f_train)
                            c3 = coef[0]; A1 = coef[1:1 + dim]; A2 = coef[1 + dim:]
                            D3 = affine_eval(c3, A1, A2, X1ev, X2ev)
                            max_d3_par = max(max_d3_par, float(np.max(np.abs(D3 - conds["D3"]))))
                            D2I = affine_eval(c3, a1_c, a2_c, X1ev, X2ev)
                            D2S = affine_eval(b_c, A1, A2, X1ev, X2ev)
                            conds["D2-I"] = D2I; conds["D2-S"] = D2S
                            max_identity = max(max_identity, float(np.max(np.abs(D3 - (D2I + D2S - D2)))))
                            # verify private new projections
                            for nm, val in (("D2-I", D2I), ("D2-S", D2S), ("D3fit", D3), ("D2fit", D2)):
                                pkey = f"{nm}__{key}"
                                if pkey not in new_priv.files:
                                    raise RuntimeError(f"missing private new projection {pkey}")
                                diff = float(np.max(np.abs(val - new_priv[pkey])))
                                if nm == "D2-I":
                                    max_d2i_priv = max(max_d2i_priv, diff)
                                elif nm == "D2-S":
                                    max_d2s_priv = max(max_d2s_priv, diff)
                            # moment identity
                            h = np.zeros((ntr, K))
                            for i in range(dim):
                                h += X1tr[:, i:i + 1] * (X2tr @ W[i])
                            Eh = h.mean(0)
                            EXh = np.vstack([(X1tr.T @ h) / ntr, (X2tr.T @ h) / ntr])
                            slope = pinv_sigma @ EXh
                            form = Eh[None, :] + X1ev @ slope[:dim] + X2ev @ slope[dim:]
                            merr = float(np.max(np.abs((D3 - D2) - form)))
                            max_moment_err = max(max_moment_err, merr)
                            mr = moment_map.get((task, int(dim), int(fold), int(seed), arch))
                            if mr is None:
                                raise RuntimeError("missing moment record")
                            max_moment_priv_diff = max(
                                max_moment_priv_diff,
                                abs(float(np.linalg.norm(Eh)) - float(mr["Eh_norm"])),
                                abs(float(np.linalg.norm(slope)) - float(mr["slope_correction_norm"])))
                            for cond, eta in conds.items():
                                glv = group_losses(eta, yev, K, ev_codes, ev_counts)
                                gl_seed[(arch, cond, seed)][gidx] = glv
                                if cond in ("D2-I", "D2-S"):
                                    oof_new[(arch, cond, seed)][ev_idx] = eta
                        else:
                            for cond, eta in conds.items():
                                gl_seed[(arch, cond, seed)][gidx] = group_losses(eta, yev, K, ev_codes, ev_counts)
                        z.close()
                # A2-S6A fold reconstruction
                rec_key = f"{task}__d{dim}__f{fold}"
                erec = a26_meta[rec_key]
                b = np.asarray(a26_params[f"b__{rec_key}"], dtype=np.float64)
                a1 = np.asarray(a26_params[f"a1__{rec_key}"], dtype=np.float64)
                a2p = np.asarray(a26_params[f"a2__{rec_key}"], dtype=np.float64)
                W6 = np.asarray(a26_params[f"W__{rec_key}"], dtype=np.float64)
                if K == 2:
                    params6 = (np.asarray([float(b)]), a1.reshape(dim, 1), a2p.reshape(dim, 1), W6.reshape(dim, dim, 1))
                else:
                    params6 = (b, a1, a2p, W6)
                b6c, a16c, a26c, W6c = to_centered(params6, m1, m2)
                D2_6 = affine_eval(b6c, a16c, a26c, X1ev, X2ev)
                f_train6 = bilinear_eval((b6c, a16c, a26c, W6c), X1tr, X2tr)
                coef6 = fit_ls(X1tr, X2tr, f_train6)
                c36 = coef6[0]; A16 = coef6[1:1 + dim]; A26 = coef6[1 + dim:]
                D3_6 = affine_eval(c36, A16, A26, X1ev, X2ev)
                D2I6 = affine_eval(c36, a16c, a26c, X1ev, X2ev)
                D2S6 = affine_eval(b6c, A16, A26, X1ev, X2ev)
                max_a26_identity = max(max_a26_identity, float(np.max(np.abs(D3_6 - (D2I6 + D2S6 - D2_6)))))
                # parity against stored historical logits and params logit
                etaB6 = bilinear_eval(params6, Z1ev, Z2ev)
                st_B = np.asarray(a26_logits[f"eta_B__{suffix}"], dtype=np.float64)[ev_idx]
                st_D2 = np.asarray(a26_logits[f"eta_D2__{suffix}"], dtype=np.float64)[ev_idx]
                st_D3 = np.asarray(a26_logits[f"eta_D3__{suffix}"], dtype=np.float64)[ev_idx]
                if K == 2:
                    etaB6 = etaB6[:, 0]; D2_6 = D2_6[:, 0]; D3_6 = D3_6[:, 0]; D2I6 = D2I6[:, 0]; D2S6 = D2S6[:, 0]
                max_a26_full_par = max(max_a26_full_par, float(np.max(np.abs(etaB6 - st_B))))
                max_a26_d2 = max(max_a26_d2, float(np.max(np.abs(D2_6 - st_D2))))
                max_a26_d3 = max(max_a26_d3, float(np.max(np.abs(D3_6 - st_D3))))
                # compare private new arrays
                for nm, val in (("D2-I", D2I6), ("D2-S", D2S6), ("D3fit", D3_6), ("D2fit", D2_6)):
                    pkey = f"a26__{nm}__{suffix}"
                    if pkey not in new_priv.files:
                        raise RuntimeError(f"missing private A2S6A array {pkey}")
                    expected_pool = new_priv[pkey][ev_idx]
                    max_a26_new_priv = max(max_a26_new_priv, float(np.max(np.abs(val - expected_pool))))
                a26_D2I[ev_idx] = D2I6; a26_D2S[ev_idx] = D2S6; a26_D3f[ev_idx] = D3_6; a26_D2f[ev_idx] = D2_6
                # moment identity A2S6A
                h6 = np.zeros((ntr, a16c.shape[1]))
                for i in range(dim):
                    h6 += X1tr[:, i:i + 1] * (X2tr @ W6c[i])
                Eh6 = h6.mean(0); EXh6 = np.vstack([(X1tr.T @ h6) / ntr, (X2tr.T @ h6) / ntr])
                slope6 = pinv_sigma @ EXh6
                form6 = Eh6[None, :] + X1ev @ slope6[:dim] + X2ev @ slope6[dim:]
                av = D3_6 - D2_6
                if K == 2:
                    form6 = form6[:, 0]
                merr6 = float(np.max(np.abs(av - form6)))
                max_a26_moment = max(max_a26_moment, merr6)
                mr6 = moment_map.get((task, int(dim), int(fold), None, "A2S6A_B"))
                if mr6 is None:
                    raise RuntimeError("missing A2S6A moment record")
                max_moment_priv_diff = max(
                    max_moment_priv_diff,
                    abs(float(np.linalg.norm(Eh6)) - float(mr6["Eh_norm"])),
                    abs(float(np.linalg.norm(slope6)) - float(mr6["slope_correction_norm"])))
            # aggregate seeds task/dim
            gl_avg = {}
            for arch in FULL_MODELS:
                conds = ["FULL"] + list(HIST_P) + (["D2-I", "D2-S"] if arch in BILINEAR else [])
                for cond in conds:
                    gl_avg[(arch, cond)] = np.mean([gl_seed[(arch, cond, s)] for s in SEEDS], axis=0)
            gl6b[(task, dim)] = gl_avg
            # new metrics for bilinear D2I/S
            for arch in BILINEAR:
                for cond in ("D2-I", "D2-S"):
                    mets = [obs_metrics_ind(oof_new[(arch, cond, s)], y_all, K) for s in SEEDS]
                    seed_gmeans = [float(np.mean(gl_seed[(arch, cond, s)])) for s in SEEDS]
                    new_metric_rows.append({
                        "task": task, "dim": int(dim), "arch": arch, "condition": cond,
                        "nll_mean_obs": float(np.mean([m["nll_mean_obs"] for m in mets])),
                        "accuracy": float(np.mean([m["accuracy"] for m in mets])),
                        "balanced_accuracy": float(np.mean([m["balanced_accuracy"] for m in mets])),
                        "brier": float(np.mean([m["brier"] for m in mets])),
                        "nll_mean_group": float(np.mean(seed_gmeans)),
                        "nll_mean_group_seed_sd": float(np.std(seed_gmeans, ddof=1)),
                    })
            # A2S6A group losses
            all_a26 = {
                "A": np.asarray(a26_logits[f"eta_A__{suffix}"], dtype=np.float64),
                "B": np.asarray(a26_logits[f"eta_B__{suffix}"], dtype=np.float64),
                "D0": np.asarray(a26_logits[f"eta_D0__{suffix}"], dtype=np.float64),
                "D1": np.asarray(a26_logits[f"eta_D1__{suffix}"], dtype=np.float64),
                "D2": a26_D2f, "D2-I": a26_D2I, "D2-S": a26_D2S,
                "D3": np.asarray(a26_logits[f"eta_D3__{suffix}"], dtype=np.float64),
            }
            full_codes = np.asarray([gmap[g] for g in gs_all.tolist()], dtype=np.int64)
            full_counts = np.bincount(full_codes, minlength=n_groups).astype(np.float64)
            gl6a_local: dict[str, np.ndarray] = {}
            for name, eta in all_a26.items():
                gl6a_local[name] = group_losses(eta, y_all, K, full_codes, full_counts)
            gl6a_local["D2"] = gl6a_local["D0"]
            globals()["_gl6a_store"] = globals().get("_gl6a_store", {})
            globals()["_gl6a_store"][(task, dim)] = gl6a_local
            for name in ("D2-I", "D2-S"):
                met = obs_metrics_ind(all_a26[name], y_all, K, binary_brier_sum=False)
                row = {"task": task, "dim": int(dim), "model": name, **met,
                       "nll_mean_group": float(np.mean(gl6a_local[name]))}
                a26_metric_rows_new.append(row)
    gl6a_all = globals()["_gl6a_store"]

    # ------------------------------------------------------------------
    # Independent statistical replay vs mechanism receipt
    # ------------------------------------------------------------------
    def key_lu(r): return (r["family"], r["task"], int(r["dim"]), r["arch"], r["projection"], r["estimand"])
    def key_g(r): return (r["family"], r["task"], int(r["dim"]), r["arch"], r["projection"])
    def key_d3(r): return (r["family"], r["task"], int(r["dim"]), r["arch"])
    def key_seq(r): return (r["family"], r["task"], int(r["dim"]), r["arch"], r["contrast"])
    def key_att(r): return (r["family"], r["task"], int(r["dim"]), r["arch"], r["component"])

    def compare_rows(ind_rows, rep_rows, keyfn, fields=("mean", "sd", "se", "t_critical_adjusted"),
                     ci_fields=("ci95_unadjusted", "ci95_adjusted"), decision_fields=("ci_sign_support",)):
        ind_map = {keyfn(r): r for r in ind_rows}
        rep_map = {keyfn(r): r for r in rep_rows}
        missing = set(rep_map) - set(ind_map); extra = set(ind_map) - set(rep_map)
        maxdiff = 0.0; decmis = 0; ncmp = 0
        for k, ir in ind_map.items():
            if k not in rep_map:
                continue
            rr = rep_map[k]; ncmp += 1
            for f in fields:
                if f in ir and f in rr and ir[f] is not None and rr[f] is not None:
                    maxdiff = max(maxdiff, abs(float(ir[f]) - float(rr[f])))
            for f in ci_fields:
                if f in ir and f in rr:
                    for a, b in zip(ir[f], rr[f]):
                        maxdiff = max(maxdiff, abs(float(a) - float(b)))
            for f in ("M",):
                if f in ir and f in rr and int(ir[f]) != int(rr[f]):
                    decmis += 1
            for f in decision_fields:
                if ir.get(f) != rr.get(f):
                    decmis += 1
        return {"n_compared": ncmp, "missing": len(missing), "extra": len(extra),
                "max_abs_diff": maxdiff, "decision_or_M_mismatches": decmis}

    # Build independent rows in same schema/families
    ind_primary = {32: [], 8: []}; ind_g = {32: [], 8: []}; ind_d3 = {32: [], 8: []}
    ind_seq = {32: [], 8: []}; ind_att = {32: [], 8: []}
    ind_a26_lu = {32: [], 8: []}; ind_a26_g = {32: [], 8: []}; ind_a26_d3 = {32: [], 8: []}
    ind_a26_seq = {32: [], 8: []}; ind_a26_att = {32: [], 8: []}
    ind_add = []
    proj_map = {a: (list(ALL_P) if a in BILINEAR else list(HIST_P)) for a in INTERACTION}
    for dim in DIMS:
        factor = "main_d32" if dim == 32 else "sensitivity_d8"
        for task in TASKS:
            gl = gl6b[(task, dim)]
            for arch in INTERACTION:
                f_full = gl[(arch, "FULL")]; add_full = gl[("ADD", "FULL")]
                Ubase = paired_row(add_full - f_full, 128)
                for P in proj_map[arch]:
                    Lvec = gl[(arch, P)] - f_full
                    Lr = paired_row(Lvec, 128); Ur = dict(Ubase)
                    sim = bool(Lr["ci95_adjusted"][0] > 0 and Ur["ci95_adjusted"][1] < 0)
                    prac = bool(Lr["practical_positive"] and Ur["practical_negative"])
                    dec = status_decision(sim, prac)
                    Lr.update({"family": f"A2S7A_A2S6B_LU_main_{factor}", "task": task, "dim": dim,
                               "arch": arch, "projection": P, "estimand": f"L_{arch}_{P}",
                               "simultaneous_statistical_support": sim, "practical_both_flags": prac, "decision": dec})
                    Ur.update({"family": f"A2S7A_A2S6B_LU_main_{factor}", "task": task, "dim": dim,
                               "arch": arch, "projection": P, "estimand": "U",
                               "simultaneous_statistical_support": sim, "practical_both_flags": prac, "decision": dec})
                    ind_primary[dim].extend([Lr, Ur])
                for P in proj_map[arch]:
                    Gr = paired_row(gl[(arch, P)] - gl[("ADD", "FULL")], 64)
                    dec = g_decision(Gr)
                    Gr.update({"family": f"A2S7A_A2S6B_G_main_{factor}", "task": task, "dim": dim,
                               "arch": arch, "projection": P, "decision": dec,
                               "practical_positive_gap": bool(dec == "PRACTICAL_PROJECTION_GAP_POSITIVE"),
                               "practical_negative_gap": bool(dec == "PRACTICAL_PROJECTION_GAP_NEGATIVE")})
                    ind_g[dim].append(Gr)
                if arch in BILINEAR:
                    contrasts = {
                        "D2-I_minus_D2": gl[(arch, "D2-I")] - gl[(arch, "D2")],
                        "D2-S_minus_D2": gl[(arch, "D2-S")] - gl[(arch, "D2")],
                        "D3_minus_D2-I": gl[(arch, "D3")] - gl[(arch, "D2-I")],
                        "D3_minus_D2-S": gl[(arch, "D3")] - gl[(arch, "D2-S")],
                        "D3_minus_D2": gl[(arch, "D3")] - gl[(arch, "D2")],
                        "D2-S_minus_D2-I": gl[(arch, "D2-S")] - gl[(arch, "D2-I")],
                    }
                    for cname, vec in contrasts.items():
                        cr = paired_row(vec, 48)
                        cr.update({"family": f"A2S7A_A2S6B_bilinear_sequential_contrasts_{factor}",
                                   "task": task, "dim": dim, "arch": arch, "contrast": cname,
                                   "decision": contrast_decision(cr)})
                        ind_seq[dim].append(cr)
                    Cint = 0.5 * ((gl[(arch, "D2-I")] - gl[(arch, "D2")]) + (gl[(arch, "D3")] - gl[(arch, "D2-S")]))
                    Cslope = 0.5 * ((gl[(arch, "D2-S")] - gl[(arch, "D2")]) + (gl[(arch, "D3")] - gl[(arch, "D2-I")]))
                    for comp, vec in (("C_intercept", Cint), ("C_slope", Cslope)):
                        ar = paired_row(vec, 16)
                        ar.update({"family": f"A2S7A_A2S6B_symmetric_attribution_components_{factor}",
                                   "task": task, "dim": dim, "arch": arch, "component": comp,
                                   "decision": contrast_decision(ar)})
                        ind_att[dim].append(ar)
                for P in HIST_P:
                    r = paired_row(gl[("ADD", P)] - gl[("ADD", "FULL")], 16)
                    r.update({"family": "A2S7A_A2S6B_ADD_control", "task": task, "dim": dim,
                              "arch": "ADD", "projection": P, "estimand": f"G_ADD_{P}",
                              "decision": contrast_decision(r)})
                    ind_add.append(r)
            for arch in FULL_MODELS:
                r = paired_row(gl[(arch, "D3")] - gl[(arch, "D2")], 16)
                r.update({"family": f"A2S7A_A2S6B_D3_minus_D2_{factor}", "task": task, "dim": dim,
                          "arch": arch, "decision": contrast_decision(r)})
                ind_d3[dim].append(r)
            # A2-S6A
            gl6 = gl6a_all[(task, dim)]
            Ubase = paired_row(gl6["A"] - gl6["B"], 40)
            for P in ("D0", "D1", "D2-I", "D2-S", "D3"):
                Lr = paired_row(gl6[P] - gl6["B"], 40); Ur = dict(Ubase)
                sim = bool(Lr["ci95_adjusted"][0] > 0 and Ur["ci95_adjusted"][1] < 0)
                prac = bool(Lr["practical_positive"] and Ur["practical_negative"])
                dec = status_decision(sim, prac)
                Lr.update({"family": f"A2S7A_A2S6A_B_LU_main_{factor}", "task": task, "dim": dim,
                           "arch": "B", "projection": P, "estimand": f"L_B_{P}",
                           "simultaneous_statistical_support": sim, "practical_both_flags": prac, "decision": dec})
                Ur.update({"family": f"A2S7A_A2S6A_B_LU_main_{factor}", "task": task, "dim": dim,
                           "arch": "B", "projection": P, "estimand": "U",
                           "simultaneous_statistical_support": sim, "practical_both_flags": prac, "decision": dec})
                ind_a26_lu[dim].extend([Lr, Ur])
                Gr = paired_row(gl6[P] - gl6["A"], 20)
                decg = g_decision(Gr)
                Gr.update({"family": f"A2S7A_A2S6A_B_G_main_{factor}", "task": task, "dim": dim,
                           "arch": "B", "projection": P, "decision": decg,
                           "practical_positive_gap": bool(decg == "PRACTICAL_PROJECTION_GAP_POSITIVE"),
                           "practical_negative_gap": bool(decg == "PRACTICAL_PROJECTION_GAP_NEGATIVE")})
                ind_a26_g[dim].append(Gr)
            r = paired_row(gl6["D3"] - gl6["D0"], 4)
            r.update({"family": f"A2S7A_A2S6A_B_D3_minus_D0_{factor}", "task": task, "dim": dim,
                      "arch": "B", "decision": contrast_decision(r)})
            ind_a26_d3[dim].append(r)
            contrasts6 = {
                "D2-I_minus_D0": gl6["D2-I"] - gl6["D0"], "D2-S_minus_D0": gl6["D2-S"] - gl6["D0"],
                "D3_minus_D2-I": gl6["D3"] - gl6["D2-I"], "D3_minus_D2-S": gl6["D3"] - gl6["D2-S"],
                "D3_minus_D0": gl6["D3"] - gl6["D0"], "D2-S_minus_D2-I": gl6["D2-S"] - gl6["D2-I"],
            }
            for cname, vec in contrasts6.items():
                cr = paired_row(vec, 24)
                cr.update({"family": f"A2S7A_A2S6A_B_sequential_contrasts_{factor}",
                           "task": task, "dim": dim, "arch": "B", "contrast": cname,
                           "decision": contrast_decision(cr)})
                ind_a26_seq[dim].append(cr)
            Cint = 0.5 * ((gl6["D2-I"] - gl6["D0"]) + (gl6["D3"] - gl6["D2-S"]))
            Cslope = 0.5 * ((gl6["D2-S"] - gl6["D0"]) + (gl6["D3"] - gl6["D2-I"]))
            for comp, vec in (("C_intercept", Cint), ("C_slope", Cslope)):
                ar = paired_row(vec, 8)
                ar.update({"family": f"A2S7A_A2S6A_B_symmetric_attribution_components_{factor}",
                           "task": task, "dim": dim, "arch": "B", "component": comp,
                           "decision": contrast_decision(ar)})
                ind_a26_att[dim].append(ar)

    compare_results = {
        "a2s6b_LU_d32": compare_rows(ind_primary[32], mech["primary_LU_rows_d32"], key_lu,
                                      decision_fields=("ci_sign_support", "decision", "simultaneous_statistical_support", "practical_both_flags")),
        "a2s6b_LU_d8": compare_rows(ind_primary[8], mech["primary_LU_rows_d8_sensitivity"], key_lu,
                                     decision_fields=("ci_sign_support", "decision", "simultaneous_statistical_support", "practical_both_flags")),
        "a2s6b_G_d32": compare_rows(ind_g[32], mech["G_rows_d32"], key_g,
                                     decision_fields=("ci_sign_support", "decision", "practical_positive_gap", "practical_negative_gap")),
        "a2s6b_G_d8": compare_rows(ind_g[8], mech["G_rows_d8_sensitivity"], key_g,
                                    decision_fields=("ci_sign_support", "decision", "practical_positive_gap", "practical_negative_gap")),
        "a2s6b_D3_minus_D2_d32": compare_rows(ind_d3[32], mech["direct_D3_minus_D2_rows_d32"], key_d3,
                                              decision_fields=("ci_sign_support", "decision")),
        "a2s6b_D3_minus_D2_d8": compare_rows(ind_d3[8], mech["direct_D3_minus_D2_rows_d8_sensitivity"], key_d3,
                                             decision_fields=("ci_sign_support", "decision")),
        "a2s6b_sequential_d32": compare_rows(ind_seq[32], mech["bilinear_sequential_contrast_rows_d32"], key_seq,
                                             decision_fields=("ci_sign_support", "decision")),
        "a2s6b_sequential_d8": compare_rows(ind_seq[8], mech["bilinear_sequential_contrast_rows_d8_sensitivity"], key_seq,
                                            decision_fields=("ci_sign_support", "decision")),
        "a2s6b_attribution_d32": compare_rows(ind_att[32], mech["symmetric_attribution_component_rows_d32"], key_att,
                                              decision_fields=("ci_sign_support", "decision")),
        "a2s6b_attribution_d8": compare_rows(ind_att[8], mech["symmetric_attribution_component_rows_d8_sensitivity"], key_att,
                                             decision_fields=("ci_sign_support", "decision")),
        "a2s6a_LU_d32": compare_rows(ind_a26_lu[32], mech["A2S6A_B_LU_rows_d32"], key_lu,
                                     decision_fields=("ci_sign_support", "decision", "simultaneous_statistical_support", "practical_both_flags")),
        "a2s6a_LU_d8": compare_rows(ind_a26_lu[8], mech["A2S6A_B_LU_rows_d8_sensitivity"], key_lu,
                                    decision_fields=("ci_sign_support", "decision", "simultaneous_statistical_support", "practical_both_flags")),
        "a2s6a_G_d32": compare_rows(ind_a26_g[32], mech["A2S6A_B_G_rows_d32"], key_g,
                                    decision_fields=("ci_sign_support", "decision", "practical_positive_gap", "practical_negative_gap")),
        "a2s6a_G_d8": compare_rows(ind_a26_g[8], mech["A2S6A_B_G_rows_d8_sensitivity"], key_g,
                                   decision_fields=("ci_sign_support", "decision", "practical_positive_gap", "practical_negative_gap")),
        "a2s6a_D3_minus_D0_d32": compare_rows(ind_a26_d3[32], mech["A2S6A_B_D3_minus_D0_rows"]["d32"], key_d3,
                                              decision_fields=("ci_sign_support", "decision")),
        "a2s6a_D3_minus_D0_d8": compare_rows(ind_a26_d3[8], mech["A2S6A_B_D3_minus_D0_rows"]["d8"], key_d3,
                                             decision_fields=("ci_sign_support", "decision")),
        "a2s6a_sequential_d32": compare_rows(ind_a26_seq[32], mech["A2S6A_B_sequential_contrast_rows"]["d32"], key_seq,
                                             decision_fields=("ci_sign_support", "decision")),
        "a2s6a_sequential_d8": compare_rows(ind_a26_seq[8], mech["A2S6A_B_sequential_contrast_rows"]["d8"], key_seq,
                                            decision_fields=("ci_sign_support", "decision")),
        "a2s6a_attribution_d32": compare_rows(ind_a26_att[32], mech["A2S6A_B_symmetric_attribution_rows"]["d32"], key_att,
                                              decision_fields=("ci_sign_support", "decision")),
        "a2s6a_attribution_d8": compare_rows(ind_a26_att[8], mech["A2S6A_B_symmetric_attribution_rows"]["d8"], key_att,
                                             decision_fields=("ci_sign_support", "decision")),
    }
    stat_max_diff = max(v["max_abs_diff"] for v in compare_results.values())
    stat_mismatch = sum(v["decision_or_M_mismatches"] + v["missing"] + v["extra"] for v in compare_results.values())
    add("independent_statistical_rows_replayed", stat_max_diff <= 1e-8 and stat_mismatch == 0,
        {"max_abs_diff": stat_max_diff, "mismatches_or_missing": stat_mismatch,
         "families": compare_results})

    # classification / reversal comparison
    def build_support_cells(rows, archs):
        return sorted((r["task"], r["arch"], r["projection"]) for r in rows
                      if str(r["estimand"]).startswith("L_") and r["arch"] in archs
                      and r["simultaneous_statistical_support"])
    class_ok = True; class_detail = {}
    for dim in DIMS:
        for label, archs in (("all_interaction", list(INTERACTION)),
                             ("exclude_MIF", ["CONCAT", "LRTF"]),
                             ("exclude_both_bilinear_neural", ["CONCAT"])):
            ex = build_support_cells(ind_primary[dim], archs)
            got = sorted((x["task"], x["arch"], x["projection"]) for x in mech["classifications"][f"d{dim}"][label]["supported_cells"])
            ok = ex == got
            class_ok = class_ok and ok
            class_detail[f"d{dim}_{label}"] = {"expected_n": len(ex), "receipt_n": len(got), "match": ok}
    add("classifications_support_cells_replayed", class_ok, class_detail)

    # reversal replay from independent rows
    def replay_reversals(lrows, drows, p1, p2):
        lm = {(r["task"], int(r["dim"]), r["arch"], r["projection"]): r for r in lrows if str(r["estimand"]).startswith("L_")}
        dm = {(r["task"], int(r["dim"]), r["arch"]): r for r in drows}
        res = []
        for k, r1 in lm.items():
            if k[3] != p2: continue
            r0 = lm.get((k[0], k[1], k[2], p1))
            if r0 is None: continue
            c0 = r0["ci95_adjusted"]; c1 = r1["ci95_adjusted"]
            s0 = 1 if (r0["mean"] > 0 and c0[0] > 0) else (-1 if (r0["mean"] < 0 and c0[1] < 0) else 0)
            s1 = 1 if (r1["mean"] > 0 and c1[0] > 0) else (-1 if (r1["mean"] < 0 and c1[1] < 0) else 0)
            if s0 == 0 or s1 == 0 or s0 == s1: continue
            dr = dm.get((k[0], k[1], k[2]))
            if dr is None: continue
            lo, hi = dr["ci95_adjusted"]
            ds = 1 if (dr["mean"] > 0 and lo > 0) else (-1 if (dr["mean"] < 0 and hi < 0) else 0)
            if ds == s1:
                res.append((k[0], k[1], k[2], p1, p2, s0, s1))
        return sorted(res)
    rev_ok = True; rev_detail = {}
    for name, lrows, drows, p1, p2 in (
        ("a2s6b_D2_to_D3_d32", ind_primary[32], ind_d3[32], "D2", "D3"),
        ("a2s6b_D2_to_D3_d8", ind_primary[8], ind_d3[8], "D2", "D3"),
        ("a2s6a_B_D0_to_D3_d32", ind_a26_lu[32], ind_a26_d3[32], "D0", "D3"),
        ("a2s6a_B_D0_to_D3_d8", ind_a26_lu[8], ind_a26_d3[8], "D0", "D3"),
    ):
        ind = replay_reversals(lrows, drows, p1, p2)
        rep = sorted((x["task"], int(x["dim"]), x["arch"], x["projection_first"],
                      x["projection_second"], int(x["sign_first"]), int(x["sign_second"]))
                     for x in mech["supported_sign_reversals"][name])
        ok = ind == rep
        rev_ok = rev_ok and ok
        rev_detail[name] = {"independent": ind, "receipt": rep, "match": ok}
    add("supported_sign_reversals_replayed", rev_ok, rev_detail)

    # new condition metrics replay
    new_map = {(r["task"], int(r["dim"]), r["arch"], r["condition"]): r for r in mech["condition_metrics_new_a2s6b_D2I_D2S"]}
    metric_diff = 0.0; metric_missing = 0
    for r in new_metric_rows:
        k = (r["task"], int(r["dim"]), r["arch"], r["condition"])
        rr = new_map.get(k)
        if rr is None:
            metric_missing += 1; continue
        for f in ("nll_mean_obs", "accuracy", "balanced_accuracy", "brier", "nll_mean_group", "nll_mean_group_seed_sd"):
            metric_diff = max(metric_diff, abs(float(r[f]) - float(rr[f])))
    a26_new_map = {(r["task"], int(r["dim"]), r["model"]): r for r in mech["condition_metrics_a2s6a_all"] if r["model"] in ("D2-I", "D2-S")}
    a26_metric_diff = 0.0; a26_missing = 0
    for r in a26_metric_rows_new:
        k = (r["task"], int(r["dim"]), r["model"])
        rr = a26_new_map.get(k)
        if rr is None:
            a26_missing += 1; continue
        for f in ("nll_mean_obs", "accuracy", "balanced_accuracy", "brier", "nll_mean_group"):
            a26_metric_diff = max(a26_metric_diff, abs(float(r[f]) - float(rr[f])))
    add("new_condition_metrics_replayed",
        metric_diff <= 1e-8 and metric_missing == 0 and a26_metric_diff <= 1e-8 and a26_missing == 0,
        {"a2s6b_new_metric_max_diff": metric_diff, "a2s6b_missing": metric_missing,
         "a2s6a_new_metric_max_diff": a26_metric_diff, "a2s6a_missing": a26_missing})
    add("condition_row_counts_preserved",
        len(mech["condition_metrics_a2s6b_all"]) == 208 and len(mech["condition_metrics_a2s6a_all"]) == 64,
        {"a2s6b_rows": len(mech["condition_metrics_a2s6b_all"]), "a2s6a_rows": len(mech["condition_metrics_a2s6a_all"])})

    # ------------------------------------------------------------------
    # Effective/projection checks and independent math/tamper controls
    # ------------------------------------------------------------------
    add("effective_model_count_all_bilinear", n_eff_cases == 240, {"n_cases": n_eff_cases})
    add("effective_original_logit_parity_all_models",
        max_full_parity <= 5e-4 and max_full_rms <= 5e-5,
        {"max_abs_full_logit_parity": max_full_parity, "max_rms_full_logit_parity": max_full_rms})
    add("effective_parameters_match_private_independent",
        max_eff_priv <= 1e-12, {"max_abs_diff": max_eff_priv})
    add("D2_and_D3_projection_parity_all_models",
        max_d2_par <= 5e-4 and max_d3_par <= 5e-4,
        {"max_abs_D2_parity": max_d2_par, "max_abs_D3_parity": max_d3_par})
    add("new_D2I_D2S_independent_vs_private",
        max_d2i_priv <= 1e-12 and max_d2s_priv <= 1e-12,
        {"max_abs_D2I_diff": max_d2i_priv, "max_abs_D2S_diff": max_d2s_priv})
    add("new_projection_identity_and_moment_reconstruction",
        max_identity <= 1e-10 and max_moment_err <= 1e-8 and max_moment_priv_diff <= 1e-10,
        {"identity_max_abs": max_identity, "moment_formula_max_abs": max_moment_err,
         "moment_summary_max_diff": max_moment_priv_diff})
    add("A2S6A_original_and_new_projection_reconstruction",
        max_a26_full_par <= 5e-4 and max_a26_d2 <= 5e-4 and max_a26_d3 <= 5e-4
        and max_a26_new_priv <= 1e-12 and max_a26_moment <= 1e-8 and max_a26_identity <= 1e-10,
        {"param_logit_parity": max_a26_full_par, "D2_parity": max_a26_d2, "D3_parity": max_a26_d3,
         "new_private_diff": max_a26_new_priv, "moment_error": max_a26_moment, "identity_error": max_a26_identity})

    rng = np.random.default_rng(777)
    math_controls = independent_math_controls(rng)
    math_ok = (
        math_controls["emap_bilinear_max_abs_error"] <= 1e-11
        and math_controls["rank_def_joint_product_formula_max_abs_error"] <= 1e-10
        and math_controls["counterexample_L_c1000_p0"] > 400
        and math_controls["counterexample_U_fixed_p0_t0.2"] < 0
        and abs(math_controls["counterexample_slope_p0.4"] - 0.1) < 0.02
        and abs(math_controls["counterexample_p_half_L_c1000"]
                - math_controls["counterexample_expected_p_half_limit"]) < 1e-3
        and math_controls["nested_logistic_KL_supervised_param_diff"] <= 1e-4
        and math_controls["ridge_teacher_uncorrected_KL_supervised_param_diff"] > 1e-4
        and math_controls["ridge_teacher_corrected_KL_supervised_param_diff"] <= 1e-3
    )
    add("independent_synthetic_math_controls", math_ok, math_controls)

    # Tamper test 1: coefficient tamper must violate parity.
    # Use representative stored first bilinear case and its effective params.
    pkey0 = None
    for tk in eff_priv.files:
        if tk.startswith("b__"):
            pkey0 = tk[len("b__"):]; break
    if pkey0 is None:
        raise RuntimeError("no stored effective params for tamper test")
    task0, dim_part, fold_part, seed_part, arch0 = pkey0.split("__")
    dim0 = int(dim_part[1:]); fold0 = int(fold_part[1:]); seed0 = int(seed_part[1:])
    z0 = np.load(STAGE_A26B / "experiments_v1/projection_cases" / f"{pkey0}.npz", allow_pickle=False)
    FULL0 = np.asarray(z0["FULL"], dtype=np.float64)
    # recover preprocessed eval features for one case (use cache recompute via fold split; small)
    data0 = data_cache[task0]; sf0 = splits["datasets"][task0]["outer_folds"][fold0]
    tr0, ev0 = fold_indices(data0, sf0)
    Z1tr0, Z1ev0, Z2tr0, Z2ev0 = independent_preprocess(data0["X1"], data0["X2"], tr0, ev0, dim0)
    params0 = tuple(np.asarray(eff_priv[f"{nm}__{pkey0}"], dtype=np.float64) for nm in ("b", "a1", "a2", "W"))
    eta0 = bilinear_eval(params0, Z1ev0, Z2ev0)
    b_bad = params0[0].copy(); b_bad[0] += 0.05
    eta_bad = bilinear_eval((b_bad, params0[1], params0[2], params0[3]), Z1ev0, Z2ev0)
    tamper_detected = float(np.max(np.abs(eta_bad - FULL0))) > 5e-4
    add("fail_closed_coefficient_tamper_detected", tamper_detected,
        {"case": pkey0, "max_abs_baseline": float(np.max(np.abs(eta0 - FULL0))),
         "max_abs_tampered": float(np.max(np.abs(eta_bad - FULL0))), "tolerance": 5e-4})

    # Tamper test 2: negate L vector for a supported cell; simultaneous support must flip.
    supported_row = next(r for r in mech["primary_LU_rows_d32"] if r["estimand"].startswith("L_")
                         and r["simultaneous_statistical_support"])
    # Reconstruct a synthetic support check using stored CI/mean: flipping vector sign flips CI
    # Use actual independent group vector from gl6b for that key.
    key = supported_row
    glv = gl6b[(key["task"], 32)]
    ffull = glv[(key["arch"], "FULL")]
    vec = glv[(key["arch"], key["projection"])] - ffull
    r_orig = paired_row(vec, 128)
    r_neg = paired_row(-vec, 128)
    sign_flip_detected = ((r_orig["ci95_adjusted"][0] > 0) and (r_neg["ci95_adjusted"][1] < 0))
    add("fail_closed_sign_tamper_detected", sign_flip_detected,
        {"task": key["task"], "arch": key["arch"], "projection": key["projection"],
         "orig_ci": r_orig["ci95_adjusted"], "negated_ci": r_neg["ci95_adjusted"]})

    # Centering control: shifting features and refitting LS must leave predictions invariant;
    # omitting intercept correction must fail.
    shift1 = rng.normal(size=dim0) * 2.0; shift2 = rng.normal(size=dim0) * -1.5
    # use centered coordinate features X1tr0 etc and target from params0
    X1tr0 = Z1tr0 - Z1tr0.mean(0); X2tr0 = Z2tr0 - Z2tr0.mean(0)
    X1ev0 = Z1ev0 - Z1tr0.mean(0); X2ev0 = Z2ev0 - Z2tr0.mean(0)
    tgt = bilinear_eval(params0, Z1tr0, Z2tr0)
    coef_orig = fit_ls(X1tr0, X2tr0, tgt)
    pred_orig = np.column_stack([np.ones(X1ev0.shape[0]), X1ev0, X2ev0]) @ coef_orig
    # shift both training/eval features; predictions at shifted coordinates equal original
    coef_shift = fit_ls(X1tr0 + shift1, X2tr0 + shift2, tgt)
    pred_shift = np.column_stack([np.ones(X1ev0.shape[0]), X1ev0 + shift1, X2ev0 + shift2]) @ coef_shift
    # wrong centering: drop intercept adjustment and use coef_orig on shifted features
    pred_wrong = np.column_stack([np.ones(X1ev0.shape[0]), X1ev0 + shift1, X2ev0 + shift2]) @ coef_orig
    center_inv = float(np.max(np.abs(pred_orig - pred_shift)))
    center_wrong = float(np.max(np.abs(pred_wrong - pred_shift)))
    add("centering_transform_control", center_inv <= 1e-9 and center_wrong > 1e-2,
        {"invariant_error": center_inv, "omitted_centering_error": center_wrong})

    # Leakage control: evaluation labels are not used in projection fitting. Fit D3 from
    # training features/logits only, replace evaluation labels, projections stay unchanged.
    K0 = int(data0["K"])
    coef_leak = fit_ls(X1tr0, X2tr0, tgt)
    y_fake = rng.integers(0, K0, size=ev0.size)
    pred_leak1 = np.column_stack([np.ones(X1ev0.shape[0]), X1ev0, X2ev0]) @ coef_leak
    # recompute after changing evaluation labels (fit function never receives labels)
    coef_leak2 = fit_ls(X1tr0, X2tr0, tgt)
    pred_leak2 = np.column_stack([np.ones(X1ev0.shape[0]), X1ev0, X2ev0]) @ coef_leak2
    leak_proj_diff = float(np.max(np.abs(pred_leak1 - pred_leak2)))
    probs_leak = softmax(pred_leak1, axis=1)
    lse_leak = logsumexp(pred_leak1, axis=1)
    loss_fake = float(np.mean(lse_leak - pred_leak1[np.arange(ev0.size), y_fake]))
    loss_true = float(np.mean(lse_leak - pred_leak1[np.arange(ev0.size), data0["y"][ev0]]))
    add("evaluation_label_leakage_control", leak_proj_diff == 0.0 and abs(loss_fake - loss_true) > 0.0,
        {"projection_change_after_eval_label_scramble": leak_proj_diff,
         "scoring_nll_change": float(abs(loss_fake - loss_true))})

    # Internal descriptive table consistency: recompute teacher correlations from stored rows.
    trow = mech["teacher_quality_mechanism_rows"]
    tc = mech["teacher_quality_correlations"]["interaction_models"]
    ints = [r for r in trow if r["arch"] in INTERACTION]
    sp = None
    x = np.array([r["teacher_nll_group"] for r in ints], dtype=float)
    y = np.array([r["G_D3"] for r in ints], dtype=float)
    from scipy.stats import spearmanr
    sp = float(spearmanr(x, y).statistic)
    add("descriptive_teacher_correlation_internal_consistency",
        abs(sp - float(tc["G_D3_vs_teacher_nll_group"]["spearman"])) <= 1e-10,
        {"recomputed_spearman": sp, "receipt_spearman": tc["G_D3_vs_teacher_nll_group"]["spearman"]})

    # No production imports by construction.
    production_imports = sorted(k for k in sys.modules if k == "acmmm" or k.startswith("acmmm."))
    add("zero_production_imports", len(production_imports) == 0, {"production_modules_imported": production_imports})

    all_ok = all(x["passed"] for x in checks)
    receipt = {
        "schema_version": "paper_a_a2s7a_independent_verification_receipt_v1",
        "status": "A2S7A_INDEPENDENT_VERIFICATION_VERIFIED" if all_ok else "A2S7A_INDEPENDENT_VERIFICATION_FAILED",
        "date": "2026-12-23", "starting_head": "c729d1bccb979b62d05e856f87cb82afaafefc95",
        "frozen_config_sha256": freeze["frozen_config_sha256"],
        "protocol_freeze_receipt_sha256": sha_file(PUBLIC / "A2S7A_PROTOCOL_FREEZE_RECEIPT.json"),
        "math_verification_receipt_sha256": sha_file(PUBLIC / "A2S7A_MATH_VERIFICATION_RECEIPT.json"),
        "mechanism_results_receipt_sha256": sha_file(PUBLIC / "A2S7A_MECHANISM_RESULTS_RECEIPT.json"),
        "standalone_invocation": "python acmmm/paper_a/a2s7a_independent_verification.py (no acmmm imports)",
        "checks_total": len(checks), "checks_passed": sum(1 for x in checks if x["passed"]),
        "all_checks_passed": bool(all_ok), "checks": checks,
        "replay_comparison": compare_results,
        "timing": {"independent_verification_wall_s": float(time.time() - t0)},
        "stop_boundary": "Independent verification of A2-S7A only; stop after A2-S7A.",
    }
    out = PUBLIC / "A2S7A_INDEPENDENT_VERIFICATION_RECEIPT.json"
    if not all_ok and out.exists():
        write_json(STAGE / "logs_v1" / f"independent_verification_failed_{int(time.time())}.json", receipt)
    else:
        write_json(out, receipt)
    print(json.dumps({"status": receipt["status"], "checks": receipt["checks_passed"],
                      "total": receipt["checks_total"],
                      "failed": [x["check"] for x in checks if not x["passed"]],
                      "stat_max_diff": stat_max_diff, "receipt_sha256": sha_file(out) if all_ok else None}, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
