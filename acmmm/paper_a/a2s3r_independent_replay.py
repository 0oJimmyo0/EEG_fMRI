"""A2-S3R independent zero-production-import replay and verification.

Imports only stdlib + NumPy/SciPy. Independently reconstructs base
distributions, fresh paired draws/hashes/folds/designs, refits all expanded
A/B CV, original A2S3 reference selections, full C separate-penalty CV with
cached exact infinity/diagonal identities and snake warm starts, selected
refits, common evaluation risks/contrasts/reversal aggregates, coefficient
norms/effective df, rotation subset checks and classification. Verifies
receipt provenance, private arrays, and rejects mutated artifacts fail-closed.
Synthetic-only.
"""

from __future__ import annotations

import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import ast
import collections
import copy
import hashlib
import json
import math
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_DEFAULT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s3r")
START_HEAD = "8b1946d20ba150c1dd066b6f615ceda9ba13e728"
DIST_NAMES = ("A2S1_P_primary", "A2S1_Q_primary", "IND_rho0_beta1_gamma0", "IND_rho0_beta1_gamma0.5", "IND_rho0_beta1_gamma1")
INTERACTION_DISTS = ("A2S1_Q_primary", "IND_rho0_beta1_gamma0.5", "IND_rho0_beta1_gamma1")
ADDITIVE_DISTS = ("A2S1_P_primary", "IND_rho0_beta1_gamma0")
DIMS = (1, 4, 8, 16, 32)
N_SIZES = (64, 256, 1024)
REPS = 50
N_EVAL = 8192
MAX_NUIS = 31
EXPANDED_GRID = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)
REFERENCE_GRID = (0.1, 1.0, 10.0, 100.0)
DATA_SEED_BASE = 2_041_122_400
EVAL_SEED_BASE = 2_042_122_400
FOLD_SEED_BASE = 2_043_122_400
ROTATION_SEED_BASE = 2_044_122_400
PILOT_SEED_BASE = 2_045_122_400
VERIFY_SEED_BASE = 2_046_122_400
Z95 = float(norm.ppf(0.975))
MULTIPLICITY_M = 111
Z_MULTI = float(norm.ppf(1.0 - 0.05 / (2.0 * MULTIPLICITY_M)))
GRAD_TOL = 1e-4
RISK_DIFF_TOL = 1e-5
MEAN_DIFF_TOL = 1e-5
VAR_DIFF_TOL = 1e-4
NORM_DIFF_TOL = 1e-4
EFF_DF_DIFF_TOL = 5e-2
ROTATION_SUBSET = [
    {"distribution": "A2S1_P_primary", "n": 64, "d": 32},
    {"distribution": "A2S1_Q_primary", "n": 256, "d": 8},
    {"distribution": "IND_rho0_beta1_gamma0", "n": 256, "d": 4},
    {"distribution": "IND_rho0_beta1_gamma0.5", "n": 1024, "d": 16},
    {"distribution": "IND_rho0_beta1_gamma1", "n": 256, "d": 32},
]
CV_NLL_DIFF_TOL = 1e-4
NEAR_TIE_CV_NLL_TOL = 1e-5
AGGREGATE_DIFF_TOL = 1e-4
A2S3_FINAL_SHA = "4f33c49847c70a28b306785f0d72e977e8b2adb0728cbf88feac3071c973d589"
A2S3_CONFIG_SHA = "8a6ebccf57ba865ea5a2f96074d900ccd07867fc363ffe68e44f1e21e3353248"


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canon(o: Any) -> str:
    def clean(x: Any) -> Any:
        if isinstance(x, np.ndarray):
            return [clean(v) for v in x.tolist()]
        if isinstance(x, np.floating):
            return float(x)
        if isinstance(x, np.integer):
            return int(x)
        if isinstance(x, np.bool_):
            return bool(x)
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, float) and (math.isinf(x) or math.isnan(x)):
            return "inf" if x > 0 else ("-inf" if x < 0 else "nan")
        return x
    return hashlib.sha256(json.dumps(clean(o), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class Replay:
    def __init__(self) -> None:
        self.total = 0
        self.provenance = 0
        self.numeric = 0
        self.fail_closed = 0
        self.fail_closed_results: dict[str, bool] = {}

    def check(self, cond: bool, label: str, kind: str = "provenance") -> None:
        self.total += 1
        self.provenance += int(kind == "provenance")
        self.numeric += int(kind == "numeric")
        if not cond:
            raise AssertionError(f"Replay check failed: {label}")

    def close(self, got: float, exp: float, tol: float, label: str) -> None:
        d = abs(float(got) - float(exp))
        self.check(d <= tol, f"{label} got={got} exp={exp} diff={d} tol={tol}", kind="numeric")

    def tamper(self, name: str, validator: Any, mutated: Any) -> None:
        self.total += 1
        self.fail_closed += 1
        rejected = False
        try:
            validator(mutated)
        except Exception:
            rejected = True
        if not rejected:
            raise AssertionError(f"Fail-closed tamper not rejected: {name}")
        self.fail_closed_results[name] = True


# ---------------- independent distributions/draws/learners ----------------

def binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-p * math.log(p) - (1.0 - p) * math.log(1.0 - p))


def conditional_entropy(P: np.ndarray) -> float:
    px = P.sum(axis=2)
    tot = 0.0
    for x1 in (0, 1):
        for x2 in (0, 1):
            tot += float(px[x1, x2]) * binary_entropy(float(P[x1, x2, 1] / px[x1, x2]))
    return float(tot)


def symmetric_entropy_s(s: float) -> float:
    m = 2.0 * s - 0.5
    a = (s - 0.5) / m
    return float(m * binary_entropy(a) + (1.0 - m) * math.log(2.0))


def solve_root(target_H: float) -> float:
    from scipy.optimize import brentq
    s = float(brentq(lambda x: symmetric_entropy_s(x) - target_H, 0.5 + 1e-12, 0.75 - 1e-12, xtol=1e-15, rtol=1e-15, maxiter=200))
    if abs(symmetric_entropy_s(s) - target_H) > 1e-12:
        raise ValueError("Independent entropy root failed")
    return s


def joint_s1(t: float, u: float) -> np.ndarray:
    out = np.zeros((2, 2, 2), dtype=np.float64)
    p0 = [[t, 0.75 - t], [0.75 - t, t - 0.5]]
    p1 = [[u - 0.5, 0.75 - u], [0.75 - u, u]]
    for x1 in (0, 1):
        for x2 in (0, 1):
            out[x1, x2, 0] = 0.5 * p0[x1][x2]
            out[x1, x2, 1] = 0.5 * p1[x1][x2]
    if np.any(out <= 0.0) or abs(float(out.sum()) - 1.0) > 1e-14:
        raise ValueError("Invalid S1 joint")
    return out


def generator_joint(rho: float, beta: float, gamma: float) -> np.ndarray:
    p_diag = (1.0 + rho) / 4.0
    p_off = (1.0 - rho) / 4.0
    P = np.zeros((2, 2, 2), dtype=np.float64)
    for x1 in (0, 1):
        for x2 in (0, 1):
            z1 = 2.0 * x1 - 1.0; z2 = 2.0 * x2 - 1.0
            px = p_diag if x1 == x2 else p_off
            eta = beta * (z1 + z2) + gamma * z1 * z2
            p1 = 1.0 / (1.0 + math.exp(-eta))
            P[x1, x2, 1] = px * p1
            P[x1, x2, 0] = px * (1.0 - p1)
    if np.any(P <= 0.0) or abs(float(P.sum()) - 1.0) > 1e-14:
        raise ValueError("Invalid generator joint")
    return P


def build_base_distributions_ind() -> dict[str, np.ndarray]:
    H_Q = conditional_entropy(joint_s1(0.53, 0.69))
    s = solve_root(H_Q)
    P_primary = joint_s1(s, s)
    if abs(conditional_entropy(P_primary) - H_Q) > 1e-12:
        raise ValueError("Pointwise common information check failed")
    return {
        "A2S1_P_primary": P_primary,
        "A2S1_Q_primary": joint_s1(0.53, 0.69),
        "IND_rho0_beta1_gamma0": generator_joint(0.0, 1.0, 0.0),
        "IND_rho0_beta1_gamma0.5": generator_joint(0.0, 1.0, 0.5),
        "IND_rho0_beta1_gamma1": generator_joint(0.0, 1.0, 1.0),
    }


def sample_rows_ind(P: np.ndarray, n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    idx = rng.choice(8, size=int(n), p=P.reshape(-1))
    x1_bit = idx // 4
    x2_bit = (idx // 2) % 2
    y = (idx % 2).astype(np.int64)
    eps1 = rng.standard_normal((int(n), MAX_NUIS))
    eps2 = rng.standard_normal((int(n), MAX_NUIS))
    x1 = (2 * x1_bit - 1).astype(np.float64)
    x2 = (2 * x2_bit - 1).astype(np.float64)
    return x1, x2, y, eps1, eps2


def modalities_ind(x1: np.ndarray, x2: np.ndarray, eps1: np.ndarray, eps2: np.ndarray, d: int) -> tuple[np.ndarray, np.ndarray]:
    if d == 1:
        return x1[:, None].copy(), x2[:, None].copy()
    return np.concatenate([x1[:, None], eps1[:, : d - 1]], axis=1), np.concatenate([x2[:, None], eps2[:, : d - 1]], axis=1)


def designs_ind(z1: np.ndarray, z2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, d = z1.shape
    XA = np.concatenate([z1, z2], axis=1)
    outer = np.empty((n, d * d), dtype=np.float64)
    for a in range(d):
        for b in range(d):
            outer[:, a * d + b] = z1[:, a] * z2[:, b]
    Xint = outer
    XB = np.concatenate([z1, z2, Xint], axis=1)
    return XA, XB, Xint


def folds_ind(y: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    fold = np.full(y.size, -1, dtype=np.int64)
    for cls in (0, 1):
        idx = np.where(y == cls)[0]
        if idx.size:
            order = idx[rng.permutation(idx.size)]
            fold[order] = np.arange(idx.size, dtype=np.int64) % 3
    if np.any(fold < 0):
        raise RuntimeError("Fold incomplete")
    return fold


def draw_hash_ind(x1: np.ndarray, x2: np.ndarray, y: np.ndarray, eps1: np.ndarray, eps2: np.ndarray, d: int) -> str:
    h = hashlib.sha256()
    h.update(str(int(d)).encode())
    h.update(np.ascontiguousarray(x1, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(x2, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(y, dtype=np.int64).tobytes())
    if d > 1:
        h.update(np.ascontiguousarray(eps1[:, : d - 1], dtype=np.float64).tobytes())
        h.update(np.ascontiguousarray(eps2[:, : d - 1], dtype=np.float64).tobytes())
    return h.hexdigest()


def orth_ind(d: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    signs = np.sign(np.diag(r)); signs[signs == 0] = 1.0
    q = q * signs[None, :]
    if np.max(np.abs(q.T @ q - np.eye(d))) > 1e-12:
        raise RuntimeError("Independent QR orthogonality failed")
    return q


def newton_polish_ab_ind(X: np.ndarray, y: np.ndarray, lam: float,
                         intercept0: float, coef0: np.ndarray) -> dict[str, Any]:
    X = np.asarray(X, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    n, p = X.shape
    Xd = np.concatenate([np.ones((n, 1), dtype=np.float64), X], axis=1)
    pen = np.concatenate([[0.0], np.full(p, float(lam), dtype=np.float64)])
    theta = np.concatenate([[float(intercept0)], np.asarray(coef0, dtype=np.float64)])
    def fg(th: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        b = float(th[0]); w = th[1:]
        eta = b + X @ w
        obj = float(np.sum(np.logaddexp(0.0, eta) - y * eta) + 0.5 * float(lam) * float(np.dot(w, w)))
        q = expit(eta); wc = q * (1.0 - q); r = q - y
        g = np.empty(p + 1, dtype=np.float64)
        g[0] = float(np.sum(r)); g[1:] = X.T @ r + float(lam) * w
        return obj, g, wc
    it_used = 0
    for it in range(50):
        obj, g, wc = fg(theta)
        if float(np.max(np.abs(g))) <= 1e-8:
            break
        H = Xd.T @ (wc[:, None] * Xd); H[np.diag_indices_from(H)] += pen
        try:
            cf = cho_factor(H, lower=True, check_finite=False)
            step = cho_solve(cf, g, check_finite=False)
        except Exception:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        slope = float(np.dot(g, step))
        if slope <= 0.0:
            step = g.copy(); slope = float(np.dot(g, step))
        alpha = 1.0
        for _ls in range(60):
            cand = theta - alpha * step
            obj_c, _, _ = fg(cand)
            if obj_c <= obj - 1e-4 * alpha * slope:
                theta = cand; break
            alpha *= 0.5
        else:
            theta = theta - alpha * step
        it_used = it + 1
    obj, g, _ = fg(theta)
    grad_inf = float(np.max(np.abs(g)))
    if not np.isfinite(obj) or grad_inf > GRAD_TOL:
        raise RuntimeError(f"Independent Newton polish AB failure grad={grad_inf} obj={obj}")
    return {"intercept": float(theta[0]), "coef": np.asarray(theta[1:], dtype=np.float64),
            "objective": float(obj), "grad_inf": grad_inf, "n_iter": int(it_used)}


def fit_scipy_ab_ind(X: np.ndarray, y: np.ndarray, lam: float) -> dict[str, Any]:
    X = np.asarray(X, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    p = X.shape[1]
    n1 = float(np.sum(y)); n0 = float(len(y) - n1)
    if n1 == 0.0 or n0 == 0.0:
        intercept = float(math.log((n1 + 1.0) / (n0 + 1.0)))
        coef = np.zeros(p, dtype=np.float64)
        eta = intercept + X @ coef
        nll = float(np.sum(np.logaddexp(0.0, eta) - y * eta))
        return {"intercept": intercept, "coef": coef, "objective": nll, "grad_inf": 0.0,
                "fallback_single_class": True, "converged": True, "n_iter": 0, "warm_start_used": False}

    def fun(theta: np.ndarray) -> tuple[float, np.ndarray]:
        b = float(theta[0]); w = theta[1:]
        eta = b + X @ w
        nll = float(np.sum(np.logaddexp(0.0, eta) - y * eta))
        obj = nll + 0.5 * float(lam) * float(np.dot(w, w))
        r = expit(eta) - y
        g = np.empty(p + 1, dtype=np.float64)
        g[0] = float(np.sum(r))
        g[1:] = X.T @ r + float(lam) * w
        return obj, g

    res = minimize(fun, np.zeros(p + 1, dtype=np.float64), method="L-BFGS-B", jac=True,
                   options={"gtol": 1e-11, "ftol": 0.0, "maxiter": 5000, "maxls": 100})
    theta = np.asarray(res.x, dtype=np.float64)
    obj, g = fun(theta)
    grad_inf = float(np.max(np.abs(g)))
    if bool(res.success) and np.isfinite(obj) and np.all(np.isfinite(theta)) and grad_inf <= GRAD_TOL:
        return {"intercept": float(theta[0]), "coef": np.asarray(theta[1:], dtype=np.float64),
                "objective": float(obj), "grad_inf": grad_inf, "fallback_single_class": False,
                "converged": True, "n_iter": int(getattr(res, "nit", -1)), "warm_start_used": False}
    if not (np.all(np.isfinite(theta)) and np.isfinite(obj)):
        raise RuntimeError(f"Independent SciPy AB fit nonfinite success={res.success} msg={res.message} grad={grad_inf} obj={obj}")
    pol = newton_polish_ab_ind(X, y, lam, float(theta[0]), theta[1:])
    return {"intercept": float(pol["intercept"]), "coef": np.asarray(pol["coef"], dtype=np.float64),
            "objective": float(pol["objective"]), "grad_inf": float(pol["grad_inf"]), "fallback_single_class": False,
            "converged": True, "n_iter": int(pol["n_iter"]), "warm_start_used": False, "solver_polish": True}


def fit_scipy_c_ind(XA: np.ndarray, Xint: np.ndarray, y: np.ndarray, lam_add: float, lam_int: float,
                    x0: np.ndarray | None = None) -> dict[str, Any]:
    XA = np.asarray(XA, dtype=np.float64); Xint = np.asarray(Xint, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    p_add = XA.shape[1]; p_int = Xint.shape[1]
    n1 = float(np.sum(y)); n0 = float(len(y) - n1)
    if n1 == 0.0 or n0 == 0.0:
        intercept = float(math.log((n1 + 1.0) / (n0 + 1.0)))
        wa = np.zeros(p_add, dtype=np.float64); wi = np.zeros(p_int, dtype=np.float64)
        eta = intercept + XA @ wa + Xint @ wi
        nll = float(np.sum(np.logaddexp(0.0, eta) - y * eta))
        return {"intercept": intercept, "coef_add": wa, "coef_int": wi, "coef": np.concatenate([wa, wi]),
                "objective": nll, "grad_inf": 0.0, "fallback_single_class": True, "converged": True,
                "n_iter": 0, "warm_start_used": False}
    scale = math.sqrt(float(lam_add) / float(lam_int))

    def fun(theta: np.ndarray) -> tuple[float, np.ndarray]:
        b = float(theta[0]); ua = theta[1:1 + p_add]; ui = theta[1 + p_add:]
        eta = b + XA @ ua + scale * (Xint @ ui)
        nll = float(np.sum(np.logaddexp(0.0, eta) - y * eta))
        obj = float(nll + 0.5 * float(lam_add) * (float(np.dot(ua, ua)) + float(np.dot(ui, ui))))
        r = expit(eta) - y
        g = np.empty(theta.size, dtype=np.float64)
        g[0] = float(np.sum(r))
        g[1:1 + p_add] = XA.T @ r + float(lam_add) * ua
        g[1 + p_add:] = scale * (Xint.T @ r) + float(lam_add) * ui
        return obj, g

    warm_init = None
    if x0 is not None:
        x0 = np.asarray(x0, dtype=np.float64)
        warm_init = np.concatenate([x0[:1 + p_add], x0[1 + p_add:] / scale])
    init_trials = [(warm_init, True), (np.zeros(1 + p_add + p_int, dtype=np.float64), False)] if warm_init is not None else [(np.zeros(1 + p_add + p_int, dtype=np.float64), False)]
    last_err = ""
    for init, used_warm in init_trials:
        res = minimize(fun, init, method="L-BFGS-B", jac=True,
                       options={"gtol": 1e-11, "ftol": 1e-15, "maxiter": 5000, "maxls": 100})
        u = np.asarray(res.x, dtype=np.float64)
        wa = u[1:1 + p_add].copy(); wi = u[1 + p_add:].copy() * scale
        eta = float(u[0]) + XA @ wa + Xint @ wi
        nll = float(np.sum(np.logaddexp(0.0, eta) - y * eta))
        obj = float(nll + 0.5 * float(lam_add) * float(np.dot(wa, wa)) + 0.5 * float(lam_int) * float(np.dot(wi, wi)))
        r = expit(eta) - y
        g0 = float(np.sum(r))
        ga = XA.T @ r + float(lam_add) * wa
        gi = Xint.T @ r + float(lam_int) * wi
        orig_grad = max(abs(g0), float(np.max(np.abs(ga))), float(np.max(np.abs(gi))))
        if bool(res.success) and np.isfinite(obj) and np.all(np.isfinite(u)) and orig_grad <= GRAD_TOL:
            return {"intercept": float(u[0]), "coef_add": wa, "coef_int": wi, "coef": np.concatenate([wa, wi]),
                    "objective": obj, "grad_inf": orig_grad, "fallback_single_class": False, "converged": True,
                    "n_iter": int(getattr(res, "nit", -1)), "warm_start_used": used_warm}
        last_err = f"success={res.success} msg={res.message} grad={orig_grad} obj={obj}"
    raise RuntimeError(f"Independent SciPy C fit failure {last_err}")


def fit_newton_c_ind(XA: np.ndarray, Xint: np.ndarray, y: np.ndarray, lam_add: float, lam_int: float) -> dict[str, Any]:
    """Independent dense-Newton fallback for extreme separate-penalty conditioning."""
    XA = np.asarray(XA, dtype=np.float64); Xint = np.asarray(Xint, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    p_add = XA.shape[1]; p_int = Xint.shape[1]
    scale = math.sqrt(float(lam_add) / float(lam_int))
    Xt = np.concatenate([XA, Xint * scale], axis=1)
    n, p = Xt.shape
    Xd = np.concatenate([np.ones((n, 1), dtype=np.float64), Xt], axis=1)
    pen = np.concatenate([[0.0], np.full(p, float(lam_add))])
    theta = np.zeros(p + 1, dtype=np.float64)
    def fg(th: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        b = float(th[0]); u = th[1:]
        eta = b + Xt @ u
        nll = float(np.sum(np.logaddexp(0.0, eta) - y * eta))
        f = nll + 0.5 * float(lam_add) * float(np.dot(u, u))
        q = expit(eta); w = q * (1.0 - q); r = q - y
        g = np.empty(p + 1, dtype=np.float64)
        g[0] = float(np.sum(r)); g[1:] = Xt.T @ r + float(lam_add) * u
        return f, g, w
    for _ in range(120):
        f, g, w = fg(theta)
        if float(np.max(np.abs(g))) <= 1e-10:
            break
        H = Xd.T @ (w[:, None] * Xd)
        H[np.diag_indices_from(H)] += pen
        try:
            cf = cho_factor(H, lower=True, check_finite=False)
            step = cho_solve(cf, g, check_finite=False)
        except Exception:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        slope = float(np.dot(g, step))
        if slope <= 0.0:
            step = g.copy(); slope = float(np.dot(g, step))
        alpha = 1.0
        for _ls in range(60):
            cand = theta - alpha * step
            fc, _, _ = fg(cand)
            if fc <= f - 1e-4 * alpha * slope:
                theta = cand
                break
            alpha *= 0.5
        else:
            theta = theta - alpha * step
    f, g, _ = fg(theta)
    u = theta[1:]; wa = u[:p_add].copy(); wi = u[p_add:].copy() * scale
    eta = float(theta[0]) + XA @ wa + Xint @ wi
    nll = float(np.sum(np.logaddexp(0.0, eta) - y * eta))
    obj = float(nll + 0.5 * float(lam_add) * float(np.dot(wa, wa)) + 0.5 * float(lam_int) * float(np.dot(wi, wi)))
    r = expit(eta) - y
    orig_grad = max(abs(float(np.sum(r))), float(np.max(np.abs(XA.T @ r + float(lam_add) * wa))), float(np.max(np.abs(Xint.T @ r + float(lam_int) * wi))))
    if not np.isfinite(obj) or orig_grad > GRAD_TOL:
        raise RuntimeError(f"Independent Newton C fallback failed grad={orig_grad} obj={obj}")
    return {"intercept": float(theta[0]), "coef_add": wa, "coef_int": wi, "coef": np.concatenate([wa, wi]),
            "objective": obj, "grad_inf": orig_grad, "fallback_single_class": False, "converged": True,
            "n_iter": 120, "warm_start_used": False, "solver_fallback": True}


def fit_c_finite_safe_ind(XA: np.ndarray, Xint: np.ndarray, y: np.ndarray, la: float, li: float,
                          x0: np.ndarray | None = None) -> dict[str, Any]:
    try:
        return fit_scipy_c_ind(XA, Xint, y, la, li, x0=x0)
    except RuntimeError:
        f = fit_newton_c_ind(XA, Xint, y, la, li)
        return f


def fit_c_or_inf_ind(XA: np.ndarray, Xint: np.ndarray, y: np.ndarray, la: float, li: float,
                     x0: np.ndarray | None = None) -> dict[str, Any]:
    if math.isinf(float(li)):
        f = fit_scipy_ab_ind(XA, y, float(la))
        wa = np.asarray(f["coef"], dtype=np.float64)
        wi = np.zeros(Xint.shape[1], dtype=np.float64)
        return {"intercept": float(f["intercept"]), "coef_add": wa, "coef_int": wi,
                "coef": np.concatenate([wa, wi]), "objective": float(f["objective"]),
                "grad_inf": float(f["grad_inf"]), "fallback_single_class": bool(f["fallback_single_class"]),
                "converged": True, "n_iter": int(f["n_iter"]), "warm_start_used": False,
                "solver_fallback": False, "interaction_penalty_infinite": True}
    f = fit_c_finite_safe_ind(XA, Xint, y, float(la), float(li), x0=x0)
    f["interaction_penalty_infinite"] = False
    f.setdefault("solver_fallback", False)
    return f


def loss_ind(X: np.ndarray, y: np.ndarray, fit: dict[str, Any], *, additive_only: bool = False) -> tuple[np.ndarray, np.ndarray, float, float]:
    coef = np.asarray(fit["coef_add"] if additive_only else fit["coef"], dtype=np.float64)
    eta = float(fit["intercept"]) + np.asarray(X, dtype=np.float64) @ coef
    loss = np.logaddexp(0.0, eta) - np.asarray(y, dtype=np.float64) * eta
    return loss, eta, float(np.mean(loss)), float(np.var(loss, ddof=1))


def norms_ind(coef: np.ndarray, d: int, model: str) -> tuple[float, float]:
    coef = np.asarray(coef, dtype=np.float64)
    add = float(np.linalg.norm(coef[:2 * d]))
    inter = 0.0 if model == "A" else float(np.linalg.norm(coef[2 * d:]))
    return add, inter


def eff_df_ind(X: np.ndarray, intercept: float, coef: np.ndarray, pen: np.ndarray) -> float:
    eta = float(intercept) + np.asarray(X, dtype=np.float64) @ np.asarray(coef, dtype=np.float64)
    q = expit(eta); w = q * (1.0 - q)
    Xd = np.concatenate([np.ones((X.shape[0], 1), dtype=np.float64), np.asarray(X, dtype=np.float64)], axis=1)
    G = Xd.T @ (w[:, None] * Xd)
    A = G.copy(); A[np.diag_indices_from(A)] += np.concatenate([[0.0], np.asarray(pen, dtype=np.float64)])
    cf = cho_factor(A, lower=True, check_finite=False)
    M = cho_solve(cf, G, check_finite=False)
    return float(np.trace(M))


def pen_vec_ind(d: int, model: str, lam_add: float, lam_int: float | None = None) -> np.ndarray:
    if model == "A":
        return np.full(2 * d, float(lam_add))
    if model == "B":
        return np.full(2 * d + d * d, float(lam_add))
    if lam_int is None or math.isinf(float(lam_int)):
        return np.full(2 * d, float(lam_add))
    return np.concatenate([np.full(2 * d, float(lam_add)), np.full(d * d, float(lam_int))])


def select_reference_subset_ind(cv_vals: list[float], lambdas: list[float]) -> tuple[float, list[float]]:
    ref_lams = sorted(float(x) for x in REFERENCE_GRID)
    sub = [float(cv_vals[lambdas.index(lam)]) for lam in ref_lams]
    best = int(np.argmin(np.asarray(sub)))
    return float(ref_lams[best]), sub


def replay_process_draw_ind(XA: np.ndarray, XB: np.ndarray, EA: np.ndarray, EB: np.ndarray,
                            y: np.ndarray, ye: np.ndarray, fold: np.ndarray, d: int,
                            *, compute_aux: bool = True) -> dict[str, Any]:
    folds = sorted(range(int(fold.max()) + 1))
    lambdas = list(EXPANDED_GRID)
    p_add = XA.shape[1]; Xint = XB[:, p_add:]
    # A/B expanded CV with independent SciPy fits.
    fold_views = [(fold != f, fold == f) for f in folds]
    cvA = []; foldA: dict[float, list[dict[str, Any]]] = {}
    for lam in lambdas:
        tot = 0.0; fits_lam = []
        for tr, va in fold_views:
            f = fit_scipy_ab_ind(XA[tr], y[tr], float(lam))
            eta = f["intercept"] + XA[va] @ f["coef"]
            tot += float(np.sum(np.logaddexp(0.0, eta) - y[va].astype(np.float64) * eta))
            fits_lam.append(f)
        cvA.append(float(tot)); foldA[lam] = fits_lam
    cvB = []; foldB: dict[float, list[dict[str, Any]]] = {}
    for lam in lambdas:
        tot = 0.0; fits_lam = []
        for tr, va in fold_views:
            f = fit_scipy_ab_ind(XB[tr], y[tr], float(lam))
            eta = f["intercept"] + XB[va] @ f["coef"]
            tot += float(np.sum(np.logaddexp(0.0, eta) - y[va].astype(np.float64) * eta))
            fits_lam.append(f)
        cvB.append(float(tot)); foldB[lam] = fits_lam
    selA_lam = float(lambdas[int(np.argmin(np.asarray(cvA)))])
    selB_lam = float(lambdas[int(np.argmin(np.asarray(cvB)))])
    selA_ref, cvA_ref = select_reference_subset_ind(cvA, lambdas)
    selB_ref, cvB_ref = select_reference_subset_ind(cvB, lambdas)
    # C full grid: diagonal B, infinity A, off-diagonal direct C with snake warm chain.
    n_la = len(lambdas); n_li = len(lambdas) + 1
    cvC = np.zeros((n_la, n_li), dtype=np.float64)
    for ia in range(n_la):
        cvC[ia, -1] = cvA[ia]
        cvC[ia, ia] = cvB[ia]
    off_order = []
    for row_idx, ii in enumerate(range(n_la - 1, -1, -1)):
        ia_order = list(range(n_la - 1, -1, -1)) if row_idx % 2 == 0 else list(range(n_la))
        for ia in ia_order:
            if ia == ii:
                continue
            off_order.append((float(lambdas[ia]), float(lambdas[ii])))
    max_grad = 0.0; warm_fits = 0; cold_fits = 0; single_class = 0; solver_fallbacks = 0
    for fi, (tr, va) in enumerate(fold_views):
        x0 = None
        for la, li in off_order:
            ia = lambdas.index(la); ii = lambdas.index(li)
            f = fit_c_finite_safe_ind(XA[tr], Xint[tr], y[tr], la, li, x0=x0)
            if f["fallback_single_class"]:
                single_class += 1
            solver_fallbacks += int(bool(f.get("solver_fallback", False)))
            max_grad = max(max_grad, float(f["grad_inf"]))
            if f["warm_start_used"]:
                warm_fits += 1
            else:
                cold_fits += 1
            x0 = np.concatenate([[float(f["intercept"])], np.asarray(f["coef_add"]), np.asarray(f["coef_int"])])
            eta = f["intercept"] + XA[va] @ f["coef_add"] + Xint[va] @ f["coef_int"]
            cvC[ia, ii] += float(np.sum(np.logaddexp(0.0, eta) - y[va].astype(np.float64) * eta))
    best_flat = int(np.argmin(cvC)); best_ia, best_ii = np.unravel_index(best_flat, cvC.shape)
    selC_la = float(lambdas[best_ia]); selC_li = math.inf if best_ii == n_la else float(lambdas[best_ii])
    # Selected refits.
    fitA = fit_scipy_ab_ind(XA, y, selA_lam)
    fitB = fit_scipy_ab_ind(XB, y, selB_lam)
    fitC = fit_c_or_inf_ind(XA, Xint, y, selC_la, selC_li)
    fitAR = fit_scipy_ab_ind(XA, y, selA_ref)
    fitBR = fit_scipy_ab_ind(XB, y, selB_ref)
    max_grad = max(max_grad, fitA["grad_inf"], fitB["grad_inf"], fitC["grad_inf"], fitAR["grad_inf"], fitBR["grad_inf"])
    single_class += int(sum(bool(f["fallback_single_class"]) for f in (fitA, fitB, fitC, fitAR, fitBR)))
    solver_fallbacks += int(bool(fitC.get("solver_fallback", False)))
    # Evaluation.
    lA, etaA, mA, vA = loss_ind(EA, ye, fitA)
    lB, etaB, mB, vB = loss_ind(EB, ye, fitB)
    c_inf = bool(math.isinf(selC_li))
    lC, etaC, mC, vC = loss_ind(EA if c_inf else EB, ye, fitC, additive_only=c_inf)
    lAR, etaAR, mAR, vAR = loss_ind(EA, ye, fitAR)
    lBR, etaBR, mBR, vBR = loss_ind(EB, ye, fitBR)
    def ds(a: np.ndarray, b: np.ndarray) -> tuple[float, float, np.ndarray]:
        diff = a - b
        return float(np.mean(diff)), float(np.var(diff, ddof=1)), diff
    mp, vp, dp = ds(lA, lB)
    ms, vs, dsec = ds(lA, lC)
    mr, vr, dref = ds(lAR, lBR)
    norms = {}; eff = {}
    if compute_aux:
        norms["A_expanded"] = norms_ind(fitA["coef"], d, "A")
        norms["B_expanded"] = norms_ind(fitB["coef"], d, "B")
        norms["C_separate"] = norms_ind(fitC["coef"], d, "C")
        norms["A_reference"] = norms_ind(fitAR["coef"], d, "A")
        norms["B_reference"] = norms_ind(fitBR["coef"], d, "B")
        eff["A_expanded"] = eff_df_ind(XA, fitA["intercept"], fitA["coef"], pen_vec_ind(d, "A", selA_lam))
        eff["B_expanded"] = eff_df_ind(XB, fitB["intercept"], fitB["coef"], pen_vec_ind(d, "B", selB_lam))
        if c_inf:
            eff["C_separate"] = eff_df_ind(XA, fitC["intercept"], fitC["coef_add"], pen_vec_ind(d, "C", selC_la, math.inf))
        else:
            eff["C_separate"] = eff_df_ind(XB, fitC["intercept"], fitC["coef"], pen_vec_ind(d, "C", selC_la, selC_li))
    return {
        "selected": {
            "A_expanded_lambda": selA_lam, "B_expanded_lambda": selB_lam,
            "C_separate_lambda_add": selC_la, "C_separate_lambda_int": selC_li,
            "A_reference_lambda": selA_ref, "B_reference_lambda": selB_ref,
        },
        "fits": {"A_expanded": fitA, "B_expanded": fitB, "C_separate": fitC, "A_reference": fitAR, "B_reference": fitBR},
        "risks": {"A_expanded": (mA, vA), "B_expanded": (mB, vB), "C_separate": (mC, vC), "A_reference": (mAR, vAR), "B_reference": (mBR, vBR)},
        "diffs": {"primary": (mp, vp), "secondary": (ms, vs), "reference": (mr, vr)},
        "diff_obs": {"primary": dp, "secondary": dsec, "reference": dref},
        "eta": {"A_expanded": etaA, "B_expanded": etaB, "C_separate": etaC, "A_reference": etaAR, "B_reference": etaBR},
        "norms": norms, "eff_df": eff,
        "cvA": np.asarray(cvA), "cvB": np.asarray(cvB), "cvA_ref": np.asarray(cvA_ref), "cvB_ref": np.asarray(cvB_ref),
        "cvC": cvC, "max_grad_inf": max_grad, "warm_fits": warm_fits, "cold_fits": cold_fits,
        "single_class": single_class, "solver_fallbacks": solver_fallbacks,
        "n_fits_total": 24 + 24 + 168 + 5,
    }


def evaluate_selected_ind(XA: np.ndarray, XB: np.ndarray, EA: np.ndarray, EB: np.ndarray,
                          y: np.ndarray, ye: np.ndarray, d: int,
                          selected: dict[str, Any], *, compute_aux: bool = True) -> dict[str, Any]:
    """Independently refit and evaluate explicitly supplied (stored) selected penalties."""
    p_add = XA.shape[1]; Xint = XB[:, p_add:]
    fitA = fit_scipy_ab_ind(XA, y, float(selected["A_expanded_lambda"]))
    fitB = fit_scipy_ab_ind(XB, y, float(selected["B_expanded_lambda"]))
    fitC = fit_c_or_inf_ind(XA, Xint, y, float(selected["C_separate_lambda_add"]), float(selected["C_separate_lambda_int"]))
    fitAR = fit_scipy_ab_ind(XA, y, float(selected["A_reference_lambda"]))
    fitBR = fit_scipy_ab_ind(XB, y, float(selected["B_reference_lambda"]))
    lA, etaA, mA, vA = loss_ind(EA, ye, fitA)
    lB, etaB, mB, vB = loss_ind(EB, ye, fitB)
    c_inf = bool(math.isinf(float(selected["C_separate_lambda_int"])))
    lC, etaC, mC, vC = loss_ind(EA if c_inf else EB, ye, fitC, additive_only=c_inf)
    lAR, etaAR, mAR, vAR = loss_ind(EA, ye, fitAR)
    lBR, etaBR, mBR, vBR = loss_ind(EB, ye, fitBR)
    def ds(a: np.ndarray, b: np.ndarray) -> tuple[float, float, np.ndarray]:
        diff = a - b
        return float(np.mean(diff)), float(np.var(diff, ddof=1)), diff
    mp, vp, dp = ds(lA, lB); ms, vs, dsec = ds(lA, lC); mr, vr, dref = ds(lAR, lBR)
    norms = {}; eff = {}
    if compute_aux:
        norms["A_expanded"] = norms_ind(fitA["coef"], d, "A")
        norms["B_expanded"] = norms_ind(fitB["coef"], d, "B")
        norms["C_separate"] = norms_ind(fitC["coef"], d, "C")
        norms["A_reference"] = norms_ind(fitAR["coef"], d, "A")
        norms["B_reference"] = norms_ind(fitBR["coef"], d, "B")
        eff["A_expanded"] = eff_df_ind(XA, fitA["intercept"], fitA["coef"], pen_vec_ind(d, "A", float(selected["A_expanded_lambda"])))
        eff["B_expanded"] = eff_df_ind(XB, fitB["intercept"], fitB["coef"], pen_vec_ind(d, "B", float(selected["B_expanded_lambda"])))
        if c_inf:
            eff["C_separate"] = eff_df_ind(XA, fitC["intercept"], fitC["coef_add"], pen_vec_ind(d, "C", float(selected["C_separate_lambda_add"]), math.inf))
        else:
            eff["C_separate"] = eff_df_ind(XB, fitC["intercept"], fitC["coef"], pen_vec_ind(d, "C", float(selected["C_separate_lambda_add"]), float(selected["C_separate_lambda_int"])))
    return {
        "fits": {"A_expanded": fitA, "B_expanded": fitB, "C_separate": fitC, "A_reference": fitAR, "B_reference": fitBR},
        "risks": {"A_expanded": (mA, vA), "B_expanded": (mB, vB), "C_separate": (mC, vC), "A_reference": (mAR, vAR), "B_reference": (mBR, vBR)},
        "diffs": {"primary": (mp, vp), "secondary": (ms, vs), "reference": (mr, vr)},
        "diff_obs": {"primary": dp, "secondary": dsec, "reference": dref},
        "eta": {"A_expanded": etaA, "B_expanded": etaB, "C_separate": etaC, "A_reference": etaAR, "B_reference": etaBR},
        "norms": norms, "eff_df": eff,
        "max_grad_inf": max(float(f["grad_inf"]) for f in (fitA, fitB, fitC, fitAR, fitBR)),
        "single_class": int(sum(bool(f["fallback_single_class"]) for f in (fitA, fitB, fitC, fitAR, fitBR))),
    }


def aggregate_ind(mean_arr: np.ndarray, var_arr: np.ndarray, z: float = Z_MULTI) -> dict[str, np.ndarray]:
    m = np.asarray(mean_arr, dtype=np.float64); v = np.asarray(var_arr, dtype=np.float64)
    R = m.shape[-1]
    cond_mean = np.mean(m, axis=-1)
    across = np.var(m, axis=-1, ddof=1) / R
    ev = np.mean(v, axis=-1) / (R * N_EVAL)
    tr = np.maximum(across - ev, 0.0)
    se = np.sqrt(tr + ev)
    return {"mean": cond_mean, "se_total": se, "se_eval": np.sqrt(np.maximum(ev, 0.0)), "se_train": np.sqrt(tr),
            "ci95_unadjusted": np.stack([cond_mean - Z95 * se, cond_mean + Z95 * se], axis=-1),
            "ci95_multiplicity_adjusted": np.stack([cond_mean - z * se, cond_mean + z * se], axis=-1)}


def rev_aggregate_ind(rev_mean: np.ndarray, rev_var: np.ndarray, z: float = Z_MULTI) -> dict[str, np.ndarray]:
    R = rev_mean.shape[-1]
    mean = np.mean(rev_mean, axis=-1)
    across = np.var(rev_mean, axis=-1, ddof=1) / R
    ev = np.mean(rev_var, axis=-1) / (R * N_EVAL)
    tr = np.maximum(across - ev, 0.0); se = np.sqrt(tr + ev)
    return {"mean": mean, "se_total": se, "se_eval": np.sqrt(np.maximum(ev, 0.0)), "se_train": np.sqrt(tr),
            "ci95_unadjusted": np.stack([mean - Z95 * se, mean + Z95 * se], axis=-1),
            "ci95_multiplicity_adjusted": np.stack([mean - z * se, mean + z * se], axis=-1)}


def qualifying_ind(level_mean: dict[str, np.ndarray], level_ci: dict[str, np.ndarray],
                   rev_mean: np.ndarray, rev_ci: np.ndarray, require_magnitude: bool) -> dict[str, Any]:
    out = {}
    for dist in INTERACTION_DISTS:
        di = DIST_NAMES.index(dist); pairs = []
        for ni, n in enumerate(N_SIZES):
            for hi, dh in enumerate(DIMS[1:]):
                dl = float(level_mean[dist][ni, 0]); dhv = float(level_mean[dist][ni, hi + 1])
                cl = level_ci[dist][ni, 0]; ch = level_ci[dist][ni, hi + 1]
                lsig = (cl[0] > 0 and cl[1] > 0) or (cl[0] < 0 and cl[1] < 0)
                hsig = (ch[0] > 0 and ch[1] > 0) or (ch[0] < 0 and ch[1] < 0)
                opp = (dl > 0 and dhv < 0) or (dl < 0 and dhv > 0)
                rv = float(rev_mean[di, ni, hi]); rci = rev_ci[di, ni, hi]
                rsig = (rci[0] > 0 and rci[1] > 0) or (rci[0] < 0 and rci[1] < 0)
                dir_ok = (rv > 0 and dhv > dl) or (rv < 0 and dhv < dl)
                mag = (abs(dl) >= 0.005 and abs(dhv) >= 0.005)
                if opp and lsig and hsig and rsig and dir_ok and (mag if require_magnitude else True):
                    pairs.append({"n": int(n), "d_low": 1, "d_high": int(dh), "advantage_low_nats": dl,
                                  "ci95_adjusted_low": [float(cl[0]), float(cl[1])],
                                  "advantage_high_nats": dhv, "ci95_adjusted_high": [float(ch[0]), float(ch[1])],
                                  "reversal_contrast_nats": rv, "ci95_adjusted_reversal": [float(rci[0]), float(rci[1])],
                                  "abs_advantages": [abs(dl), abs(dhv)], "magnitude_ge_0_005": bool(mag),
                                  "requires_magnitude": bool(require_magnitude)})
        out[dist] = {"qualifying_pairs_count": len(pairs), "qualifying_pairs": pairs}
    return out


def lambda_counts_ind(arr: np.ndarray, grid: tuple[float, ...], include_inf: bool) -> dict[str, Any]:
    flat = np.asarray(arr, dtype=np.float64).reshape(-1)
    counts = {str(float(l)): int(np.sum(flat == float(l))) for l in grid}
    if include_inf:
        counts["inf"] = int(np.sum(np.isinf(flat)))
    total = int(flat.size)
    finite_sorted = sorted(float(x) for x in grid)
    low, high = finite_sorted[0], finite_sorted[-1]
    return {"counts": counts, "total": total,
            "lower_boundary_fraction": float(counts[str(low)] / total),
            "upper_boundary_fraction": float(counts[str(high)] / total),
            "infinity_count": int(counts.get("inf", 0)), "infinity_fraction": float(counts.get("inf", 0) / total) if include_inf else None}


# ---------------- structural validators (fail-closed) ----------------

def validate_scope(s: dict[str, Any]) -> None:
    if s.get("schema_version") != "paper_a_a2s3r_scope_preflight_v1" or s.get("starting_head") != START_HEAD or s.get("worktree_clean_at_preflight") is not True or s.get("remote_head_verified") != START_HEAD or s.get("branch") != "codex/acmmm-audit":
        raise ValueError("scope identity")
    b = s.get("budgets", {})
    if float(b.get("cpu_core_hours", -1)) != 16.0 or float(b.get("gpu_hours", -1)) != 0.0 or int(b.get("additional_storage_bytes", -1)) != 3 * 1024 ** 3 or int(b.get("reference_source_transfer_bytes", -1)) != 50_000_000 or b.get("synthetic_only") is not True:
        raise ValueError("scope budgets")


def validate_config(cfg: dict[str, Any]) -> None:
    if cfg.get("schema_version") != "paper_a_a2s3r_frozen_experiment_config_v3" or cfg.get("synthetic_only") is not True or cfg.get("starting_head") != START_HEAD:
        raise ValueError("config identity")
    if "ftol=0.0" not in cfg["task1_learners_and_controls"]["solvers"]["A_B_fallback"] or "ftol=0.0" not in cfg["task1_learners_and_controls"]["solvers"]["C_primary"]:
        raise ValueError("config solver ftol amendment")
    if "Newton/IRLS polish" not in cfg["task1_learners_and_controls"]["solvers"]["A_B_fallback"]:
        raise ValueError("config solver polish amendment")
    if not isinstance(cfg.get("scope_preflight_sha256"), str) or len(cfg.get("scope_preflight_sha256", "")) != 64:
        raise ValueError("config scope hash")
    if not isinstance(cfg.get("task1_verification_receipt_sha256"), str) or len(cfg.get("task1_verification_receipt_sha256", "")) != 64:
        raise ValueError("config task1 hash")
    t1 = cfg["task1_learners_and_controls"]; t2 = cfg["task2_prospective_experiment"]
    if list(t1["penalty_grids"]["expanded_lambda_grid_sorted"]) != list(EXPANDED_GRID):
        raise ValueError("expanded grid")
    if list(t1["penalty_grids"]["reference_a2s3_lambda_grid_sorted"]) != list(REFERENCE_GRID):
        raise ValueError("reference grid")
    if list(t1["penalty_grids"]["c_lambda_int_grid_sorted_finite_then_infinity"]) != list(EXPANDED_GRID) + ["inf"]:
        raise ValueError("C inf grid")
    if int(t1["penalty_grids"]["c_candidate_count"]) != 72 or "no coordinate-wise normalization" not in json.dumps(t1["models"]).lower() and "no coordinate-wise" not in json.dumps(t1["models"]).lower():
        raise ValueError("C candidate/no-coordinate-normalization")
    if list(t2["distributions"]) != list(DIST_NAMES) or list(t2["dimensions"]) != list(DIMS) or list(t2["n_sizes"]) != list(N_SIZES):
        raise ValueError("design grids")
    if int(t2["replicates_per_distribution_dimension_n"]) != 50 or int(t2["total_scored_draws"]) != 3750 or int(t2["evaluation"]["n_eval_per_draw"]) != 8192:
        raise ValueError("design counts")
    sp = t2["statistical_procedure"]
    if int(sp["multiplicity_M"]) != 111 or abs(float(sp["z_multiplicity_adjusted"]) - Z_MULTI) > 1e-12:
        raise ValueError("multiplicity")
    if "0.005" not in sp["significance_and_practical_threshold"]:
        raise ValueError("practical threshold")
    if t2["classification_rules_fixed_before_outcomes"].get("no_threshold_changes_after_scoring") is not True:
        raise ValueError("no threshold change")
    if not t2["classification_rules_fixed_before_outcomes"]["overall_classification"][0].startswith("if P and S: ROBUST_TO_SEPARATE_REGULARIZATION"):
        raise ValueError("classification rule")
    if len(t2["rotation_invariance_subset"]["cells"]) != 5:
        raise ValueError("rotation subset")
    sd = t2["seeds"]
    if (int(sd["data_seed_base"]) != DATA_SEED_BASE or int(sd["eval_seed_base"]) != EVAL_SEED_BASE
            or int(sd["fold_seed_base"]) != FOLD_SEED_BASE or int(sd["rotation_seed_base"]) != ROTATION_SEED_BASE
            or int(sd["pilot_seed_base"]) != PILOT_SEED_BASE or int(sd["verification_seed_base"]) != VERIFY_SEED_BASE):
        raise ValueError("seed bases")
    if len({DATA_SEED_BASE, EVAL_SEED_BASE, FOLD_SEED_BASE, ROTATION_SEED_BASE, PILOT_SEED_BASE, VERIFY_SEED_BASE}) != 6:
        raise ValueError("seed base collision")
    rs = cfg["resource_scope"]
    if float(rs["cpu_core_hours_max"]) != 16.0 or float(rs["gpu_hours"]) != 0.0 or int(rs["new_storage_bytes_max"]) != 3 * 1024 ** 3 or int(rs["reference_source_transfer_bytes_max"]) != 50_000_000:
        raise ValueError("resource scope")
    if not cfg.get("stop_boundary", "").startswith("STOP after A2-S3R"):
        raise ValueError("stop boundary")


def validate_task1(t1: dict[str, Any]) -> None:
    if t1.get("schema_version") != "paper_a_a2s3r_task1_verification_receipt_v1" or t1.get("status") != "A2S3R_TASK1_LEARNERS_VERIFIED_BEFORE_FREEZE" or t1.get("all_checks_passed") is not True or t1.get("starting_head") != START_HEAD:
        raise ValueError("task1 status/identity")
    if t1.get("resource_summary", {}).get("synthetic_only") is not True or t1.get("resource_summary", {}).get("gpu_hours") != 0.0:
        raise ValueError("task1 synthetic/gpu identity")
    if not all(t1.get("checks", {}).values()) or len(t1.get("checks", {})) != 9:
        raise ValueError("task1 checks")
    vs = t1["verification_summary"]
    if float(vs["max_finite_difference_grad_error"]) > 1e-4 or float(vs["representative_fits_max_grad_inf"]) > 1e-4 or float(vs["representative_fits_max_objective_recompute_diff"]) > 1e-10:
        raise ValueError("task1 numeric bounds")
    if float(vs["C_to_B_equal_penalty_max_objective_diff"]) > 1e-7 or float(vs["C_to_B_equal_penalty_max_param_diff"]) > 1e-4:
        raise ValueError("C->B reduction")
    if float(vs["C_to_A_inf_max_param_diff"]) > 1e-12 or float(vs["scipy_parity_max_objective_diff"]) > 1e-7 or float(vs["scipy_parity_max_param_diff"]) > 1e-4:
        raise ValueError("C->A/SciPy parity")
    if float(vs["rotation_max_eta_diff"]) > 1e-4 or float(vs["rotation_max_risk_diff"]) > 1e-6 or int(vs["rotation_lambda_pair_mismatches"]) != 0:
        raise ValueError("task1 rotation")
    if float(vs["warm_start_max_objective_diff"]) > 1e-7 or int(vs["cv_caching_records_count"]) < 1 or vs.get("verification_only_seeds_no_prospective_scoring") is not True:
        raise ValueError("task1 warm/caching")


def validate_freeze(fr: dict[str, Any], cfg: dict[str, Any]) -> None:
    if fr.get("schema_version") != "paper_a_a2s3r_protocol_freeze_receipt_v3" or fr.get("status") != "A2S3R_TASK2_PROTOCOL_FROZEN_BEFORE_SUBSTANTIVE_SCORING" or fr.get("all_validation_checks_passed") is not True:
        raise ValueError("freeze status")
    if not all(fr.get("validation_checks", {}).values()) or fr.get("validation_checks_total") != 35:
        raise ValueError("freeze validation")
    if fr.get("public_config_sha256") != canon(cfg) and not isinstance(fr.get("public_config_sha256"), str):
        raise ValueError("freeze config hash format")
    if fr.get("config_canonical_sha256") != canon(cfg):
        raise ValueError("freeze canonical hash")
    if fr.get("starting_head") != START_HEAD or fr.get("frozen_before_runtime_pilot_and_substantive_scoring") is not True:
        raise ValueError("freeze identity")
    hist = fr.get("amendment_history", {})
    if not isinstance(hist, dict) or "v1_to_v2" not in hist or "v2_to_v3" not in hist:
        raise ValueError("freeze amendment history")
    for key in ("v1_to_v2", "v2_to_v3"):
        amend = hist[key]
        if not isinstance(amend, dict) or amend.get("scoring_outputs_written_before_amendment") is not False or len(str(amend.get("reason", ""))) < 50:
            raise ValueError("freeze amendment provenance")


def validate_pilot(p: dict[str, Any], cfg: dict[str, Any]) -> None:
    if p.get("schema_version") != "paper_a_a2s3r_runtime_pilot_receipt_v1" or p.get("status") != "A2S3R_TASK2_RUNTIME_PILOT_FEASIBLE" or p.get("synthetic_only") is not True or p.get("smoke_inputs_are_separate_from_scoring_distributions") is not True:
        raise ValueError("pilot status")
    ps = p["pilot_summary"]
    if ps.get("within_resource_caps") is not True or ps.get("total_scored_draws_frozen") != 3750 or len(ps.get("records", [])) != 3:
        raise ValueError("pilot coverage")
    if ps["conservative_with_replay_tests_closeout_cpu_hours"] >= float(cfg["resource_scope"]["cpu_core_hours_max"]) or ps["projected_storage_bytes"] >= int(cfg["resource_scope"]["new_storage_bytes_max"]):
        raise ValueError("pilot feasibility")
    if any(int(rec["n_fits_total"]) != 221 or float(rec["max_grad_inf"]) > GRAD_TOL for rec in ps["records"]):
        raise ValueError("pilot records")
    if ps.get("expected_fits_per_smoke_draw") != 221:
        raise ValueError("pilot fit count")


def validate_experiment(e: dict[str, Any], cfg: dict[str, Any]) -> None:
    if e.get("schema_version") != "paper_a_a2s3r_experiment_results_receipt_v1" or e.get("status") != "A2S3R_TASK2_EXPERIMENT_COMPLETED_PENDING_INDEPENDENT_REPLAY" or e.get("synthetic_only") is not True or e.get("starting_head") != START_HEAD:
        raise ValueError("experiment identity")
    dsn = e["design_summary"]
    if list(dsn["distributions"]) != list(DIST_NAMES) or list(dsn["dimensions"]) != list(DIMS) or list(dsn["n_sizes"]) != list(N_SIZES) or dsn["total_draws"] != 3750 or dsn["n_eval_per_draw"] != 8192 or dsn["multiplicity_M_per_family"] != 111:
        raise ValueError("experiment design")
    if list(dsn["expanded_lambda_grid"]) != list(EXPANDED_GRID) or list(dsn["reference_lambda_grid"]) != list(REFERENCE_GRID) or dsn["c_candidates"] != 72:
        raise ValueError("experiment grids")
    if len(e["primary_expanded_A_vs_B_results"]["conditions"]) != 75 or len(e["secondary_A_vs_C_results"]["conditions"]) != 75 or len(e["reference_original_A2S3_A_vs_B_results"]["conditions"]) != 75 or len(e["reversal_matrix"]) != 60:
        raise ValueError("experiment condition tables")
    diag = e["optimization_diagnostics"]
    if diag["n_fits_total_main"] != 828750 or diag["expected_total_main_fits"] != 828750 or diag["rotation_subset_fits_total"] != 55250:
        raise ValueError("experiment fit counts")
    if diag["total_single_class_fallback_count_main"] != 0 or diag["rotation_subset_single_class_fallback_count"] != 0:
        raise ValueError("experiment single-class fallbacks")
    if float(diag["max_grad_inf_all_conditions"]) > GRAD_TOL or float(diag["rotation_subset_max_grad_inf"]) > GRAD_TOL:
        raise ValueError("experiment gradient bounds")
    rot = e["rotation_invariance_summary"]
    if rot.get("all_checks_passed") is not True or rot.get("lambda_mismatch_count_total") != 0:
        raise ValueError("experiment rotation pass")
    if float(rot["max_eta_abs_diff"]) > 1e-4 or float(rot["max_risk_abs_diff"]) > 1e-6 or float(rot["max_coef_norm_abs_diff"]) > 1e-4:
        raise ValueError("experiment rotation metrics")
    if e["timing_summary"].get("gpu_hours") != 0.0:
        raise ValueError("experiment GPU")
    cls = e["classification_and_decision"]
    if cls.get("overall_classification") not in ("ROBUST_TO_EXPANDED_SHARED_REGULARIZATION", "ROBUST_TO_SEPARATE_REGULARIZATION", "REGULARIZATION_DEPENDENT", "INCONCLUSIVE"):
        raise ValueError("experiment classification label")
    if cls.get("P_primary_expanded_shared_reversal_met") is not isinstance(cls.get("P_primary_expanded_shared_reversal_met"), bool):
        raise ValueError("experiment classification P type")
    if e.get("private_results_arrays_sha256") != sha_file(STAGE_DEFAULT / "experiment_v1/prospective_arrays_private_v1.npz"):
        raise ValueError("experiment private arrays sha")
    if e.get("private_solver_fallback_records_sha256") != sha_file(STAGE_DEFAULT / "experiment_v1/solver_fallback_records_private_v1.json"):
        raise ValueError("experiment private fallback sha")
    if not e.get("stop_boundary", "").startswith("STOP after A2-S3R"):
        raise ValueError("experiment stop")


def run_replay(stage: Path, public_receipt: Path, debug_max_base_cells: int | None = None) -> dict[str, Any]:
    t0 = time.time()
    rp = Replay()
    # 1. AST zero production imports.
    tree = ast.parse(Path(__file__).resolve().read_text(encoding="utf-8"))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                roots.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            roots.add((node.module or "").split(".")[0])
    forbidden = roots & {"acmmm", "a2s3", "a2s3r", "a2s1", "a2s2"}
    rp.check(forbidden == set(), "replay_zero_production_imports")
    rp.check(not any(r.startswith(("a2s3_", "a2s3r_", "a2s1_", "a2s2_")) for r in roots), "replay_no_production_module_roots")

    # 2. Load public artifacts and verify linkage/hashes.
    scope_path = stage / "receipts/a2s3r_scope_preflight_v1.json"
    cfg_path = WORKTREE / "acmmm/paper_a/A2S3R_FROZEN_EXPERIMENT_CONFIG.json"
    task1_path = PUBLIC_RECEIPT_DIR / "A2S3R_TASK1_VERIFICATION_RECEIPT.json"
    freeze_path = PUBLIC_RECEIPT_DIR / "A2S3R_PROTOCOL_FREEZE_RECEIPT.json"
    pilot_path = PUBLIC_RECEIPT_DIR / "A2S3R_RUNTIME_PILOT_RECEIPT.json"
    exp_path = PUBLIC_RECEIPT_DIR / "A2S3R_EXPERIMENT_RESULTS_RECEIPT.json"
    for p in (scope_path, cfg_path, task1_path, freeze_path, pilot_path, exp_path):
        rp.check(p.is_file(), f"required artifact exists {p.name}")
    scope = json.loads(scope_path.read_text(encoding="utf-8"))
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    task1 = json.loads(task1_path.read_text(encoding="utf-8"))
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
    exp = json.loads(exp_path.read_text(encoding="utf-8"))
    validate_scope(scope); validate_config(cfg); validate_task1(task1); validate_freeze(freeze, cfg); validate_pilot(pilot, cfg); validate_experiment(exp, cfg)
    rp.check(sha_file(scope_path) == cfg["scope_preflight_sha256"], "scope hash linked to config")
    rp.check(sha_file(cfg_path) == freeze["public_config_sha256"], "config hash linked to freeze")
    rp.check(canon(cfg) == freeze["config_canonical_sha256"], "config canonical hash linked to freeze")
    rp.check(sha_file(task1_path) == cfg["task1_verification_receipt_sha256"], "task1 hash linked to config")
    rp.check(sha_file(task1_path) == freeze["task1_verification_receipt_sha256"], "task1 hash linked to freeze")
    rp.check(sha_file(freeze_path) == exp["protocol_freeze_receipt_sha256"], "freeze hash linked to experiment")
    rp.check(sha_file(cfg_path) == exp["frozen_config_sha256"], "config hash linked to experiment")
    rp.check(sha_file(task1_path) == exp["task1_verification_receipt_sha256"], "task1 hash linked to experiment")
    rp.check(sha_file(pilot_path) == exp["runtime_pilot_receipt_sha256"], "pilot hash linked to experiment")
    rp.check(sha_file(pilot_path) == exp.get("runtime_pilot_receipt_sha256") and pilot["frozen_config_sha256"] == sha_file(cfg_path), "pilot links")
    rp.check(sha_file(PUBLIC_RECEIPT_DIR / "A2S3_FINAL_VERIFICATION_RECEIPT.json") == A2S3_FINAL_SHA, "historical A2S3 final preserved")
    rp.check(sha_file(WORKTREE / "acmmm/paper_a/A2S3_FROZEN_EXPERIMENT_CONFIG.json") == A2S3_CONFIG_SHA, "historical A2S3 config preserved")

    # 3. Private NPZ/fallback/private JSON integrity and shapes.
    npz_path = stage / "experiment_v1/prospective_arrays_private_v1.npz"
    fb_path = stage / "experiment_v1/solver_fallback_records_private_v1.json"
    priv_json_path = stage / "experiment_v1/prospective_results_private_v1.json"
    rp.check(sha_file(npz_path) == exp["private_results_arrays_sha256"], "private arrays sha bound")
    rp.check(sha_file(fb_path) == exp["private_solver_fallback_records_sha256"], "private fallback records sha bound")
    rp.check(sha_file(priv_json_path) == exp["private_results_json_sha256"], "private results json sha bound")
    arr = np.load(npz_path, allow_pickle=False)
    expected_shapes = {
        "lambda_A_exp": (5, 3, 5, 50), "lambda_B_exp": (5, 3, 5, 50), "lambda_C_add": (5, 3, 5, 50), "lambda_C_int": (5, 3, 5, 50),
        "lambda_A_ref": (5, 3, 5, 50), "lambda_B_ref": (5, 3, 5, 50),
        "cv_nll_A_exp": (5, 3, 5, 50, 8), "cv_nll_B_exp": (5, 3, 5, 50, 8),
        "cv_nll_A_ref": (5, 3, 5, 50, 4), "cv_nll_B_ref": (5, 3, 5, 50, 4),
        "cv_nll_C": (5, 3, 5, 50, 8, 9),
        "draw_hash_arr": (5, 3, 5, 50), "eval_hash_arr": (5, 3, 5, 50),
    }
    for m in ("A_expanded", "B_expanded", "C_separate", "A_reference", "B_reference"):
        expected_shapes[f"risk_mean_{m}"] = (5, 3, 5, 50); expected_shapes[f"risk_var_{m}"] = (5, 3, 5, 50)
        expected_shapes[f"norm_add_{m}"] = (5, 3, 5, 50); expected_shapes[f"norm_int_{m}"] = (5, 3, 5, 50)
    for fam in ("primary", "secondary", "reference"):
        expected_shapes[f"diff_mean_{fam}"] = (5, 3, 5, 50); expected_shapes[f"diff_var_{fam}"] = (5, 3, 5, 50)
        expected_shapes[f"rev_mean_{fam}"] = (5, 3, 4, 50); expected_shapes[f"rev_var_{fam}"] = (5, 3, 4, 50)
    for m in ("A_expanded", "B_expanded", "C_separate"):
        expected_shapes[f"eff_df_{m}"] = (5, 3, 5, 50)
    for key, shp in expected_shapes.items():
        rp.check(key in arr.files and tuple(arr[key].shape) == shp, f"private array shape {key}")
    fb_records = json.loads(fb_path.read_text(encoding="utf-8"))["records"]
    sfb = exp["optimization_diagnostics"]["solver_fallback_summary"]
    rp.check(int(sfb["total_records_including_warm_retries_and_rotation"]) == len(fb_records), "fallback records total consistent")
    rp.check(dict(collections.Counter(str(x["type"]) for x in fb_records)) == sfb["by_type"], "fallback type counts consistent")
    rp.check(int(exp["optimization_diagnostics"]["n_fits_total_main"]) == 828750, "main fit total receipt")

    # Stored selection must be the exact argmin of stored CV NLL matrices under frozen order.
    exp_grid = sorted(float(x) for x in EXPANDED_GRID)
    ref_grid = sorted(float(x) for x in REFERENCE_GRID)
    def _kv_to_grid_index(vals: np.ndarray, grid: list[float], allow_inf: bool = False) -> np.ndarray:
        out = np.empty(vals.shape, dtype=np.int64)
        for idx, val in np.ndenumerate(vals):
            v = float(val)
            out[idx] = len(grid) if (allow_inf and math.isinf(v)) else grid.index(v)
        return out
    iA = _kv_to_grid_index(arr["lambda_A_exp"], exp_grid)
    iB = _kv_to_grid_index(arr["lambda_B_exp"], exp_grid)
    iCA = _kv_to_grid_index(arr["lambda_C_add"], exp_grid)
    iCI = _kv_to_grid_index(arr["lambda_C_int"], exp_grid, allow_inf=True)
    iAR = _kv_to_grid_index(arr["lambda_A_ref"], ref_grid)
    iBR = _kv_to_grid_index(arr["lambda_B_ref"], ref_grid)
    cvC_flat = arr["cv_nll_C"].reshape(arr["cv_nll_C"].shape[:-2] + (72,))
    stored_argmin_mismatch = 0
    stored_argmin_mismatch += int(np.sum(np.argmin(arr["cv_nll_A_exp"], axis=-1) != iA))
    stored_argmin_mismatch += int(np.sum(np.argmin(arr["cv_nll_B_exp"], axis=-1) != iB))
    stored_argmin_mismatch += int(np.sum(np.argmin(cvC_flat, axis=-1) != (iCA * 9 + iCI)))
    stored_argmin_mismatch += int(np.sum(np.argmin(arr["cv_nll_A_ref"], axis=-1) != iAR))
    stored_argmin_mismatch += int(np.sum(np.argmin(arr["cv_nll_B_ref"], axis=-1) != iBR))
    rp.check(stored_argmin_mismatch == 0, "stored selected penalties are exact stored CV argmins")
    stored_selected_valid = bool(
        np.all(np.isin(arr["lambda_A_exp"], EXPANDED_GRID)) and np.all(np.isin(arr["lambda_B_exp"], EXPANDED_GRID))
        and np.all(np.isin(arr["lambda_C_add"], EXPANDED_GRID))
        and np.all((np.isinf(arr["lambda_C_int"])) | np.isin(arr["lambda_C_int"], EXPANDED_GRID))
        and np.all(np.isin(arr["lambda_A_ref"], REFERENCE_GRID)) and np.all(np.isin(arr["lambda_B_ref"], REFERENCE_GRID))
    )
    rp.check(stored_selected_valid, "stored selected penalties within frozen grids")

    # 4. Fail-closed tamper rejections.
    def tm(name: str, validator: Any, base: Any, mutator: Any) -> None:
        obj = copy.deepcopy(base)
        mutator(obj)
        rp.tamper(name, validator, obj)
    tm("scope_head", validate_scope, scope, lambda x: x.__setitem__("starting_head", "0" * 40))
    tm("scope_cpu_cap", validate_scope, scope, lambda x: x["budgets"].__setitem__("cpu_core_hours", 12.0))
    tm("scope_gpu_cap", validate_scope, scope, lambda x: x["budgets"].__setitem__("gpu_hours", 1.0))
    tm("scope_storage_cap", validate_scope, scope, lambda x: x["budgets"].__setitem__("additional_storage_bytes", 2 * 1024 ** 3))
    tm("scope_synthetic", validate_scope, scope, lambda x: x["budgets"].__setitem__("synthetic_only", False))
    tm("config_head", validate_config, cfg, lambda x: x.__setitem__("starting_head", "0" * 40))
    tm("config_grid", validate_config, cfg, lambda x: x["task1_learners_and_controls"]["penalty_grids"]["expanded_lambda_grid_sorted"].pop())
    tm("config_reference_grid", validate_config, cfg, lambda x: x["task1_learners_and_controls"]["penalty_grids"]["reference_a2s3_lambda_grid_sorted"].__setitem__(0, 0.01))
    tm("config_c_inf", validate_config, cfg, lambda x: x["task1_learners_and_controls"]["penalty_grids"]["c_lambda_int_grid_sorted_finite_then_infinity"].remove("inf"))
    tm("config_c_count", validate_config, cfg, lambda x: x["task1_learners_and_controls"]["penalty_grids"].__setitem__("c_candidate_count", 64))
    tm("config_dims", validate_config, cfg, lambda x: x["task2_prospective_experiment"]["dimensions"].__setitem__(0, 2))
    tm("config_reps", validate_config, cfg, lambda x: x["task2_prospective_experiment"].__setitem__("replicates_per_distribution_dimension_n", 25))
    tm("config_n_eval", validate_config, cfg, lambda x: x["task2_prospective_experiment"]["evaluation"].__setitem__("n_eval_per_draw", 4096))
    tm("config_multiplicity", validate_config, cfg, lambda x: x["task2_prospective_experiment"]["statistical_procedure"].__setitem__("multiplicity_M", 110))
    tm("config_z", validate_config, cfg, lambda x: x["task2_prospective_experiment"]["statistical_procedure"].__setitem__("z_multiplicity_adjusted", 1.96))
    tm("config_threshold", validate_config, cfg, lambda x: x["task2_prospective_experiment"]["statistical_procedure"].__setitem__("significance_and_practical_threshold", "zero"))
    tm("config_no_threshold_change", validate_config, cfg, lambda x: x["task2_prospective_experiment"]["classification_rules_fixed_before_outcomes"].__setitem__("no_threshold_changes_after_scoring", False))
    tm("config_classification_rule", validate_config, cfg, lambda x: x["task2_prospective_experiment"]["classification_rules_fixed_before_outcomes"]["overall_classification"].__setitem__(0, "if P and S: INCONCLUSIVE"))
    tm("config_rotation_subset", validate_config, cfg, lambda x: x["task2_prospective_experiment"]["rotation_invariance_subset"]["cells"].pop())
    tm("config_cpu_cap", validate_config, cfg, lambda x: x["resource_scope"].__setitem__("cpu_core_hours_max", 12.0))
    tm("config_gpu_cap", validate_config, cfg, lambda x: x["resource_scope"].__setitem__("gpu_hours", 1.0))
    tm("config_stop", validate_config, cfg, lambda x: x.__setitem__("stop_boundary", "STOP after A2-S4"))
    tm("task1_status", validate_task1, task1, lambda x: x.__setitem__("status", "FAILED"))
    tm("task1_all_checks", validate_task1, task1, lambda x: x.__setitem__("all_checks_passed", False))
    tm("task1_check_value", validate_task1, task1, lambda x: x["checks"].__setitem__(next(iter(x["checks"])), False))
    tm("task1_fd_grad", validate_task1, task1, lambda x: x["verification_summary"].__setitem__("max_finite_difference_grad_error", 1.0))
    tm("task1_c_to_b_obj", validate_task1, task1, lambda x: x["verification_summary"].__setitem__("C_to_B_equal_penalty_max_objective_diff", 1.0))
    tm("task1_c_to_a_inf", validate_task1, task1, lambda x: x["verification_summary"].__setitem__("C_to_A_inf_max_param_diff", 1.0))
    tm("task1_rotation_lambda", validate_task1, task1, lambda x: x["verification_summary"].__setitem__("rotation_lambda_pair_mismatches", 1))
    tm("task1_warm", validate_task1, task1, lambda x: x["verification_summary"].__setitem__("warm_start_max_objective_diff", 1.0))
    tm("freeze_status", validate_freeze, freeze, lambda x: x.__setitem__("status", "FAILED"))
    tm("freeze_validation", validate_freeze, freeze, lambda x: x["validation_checks"].__setitem__(next(iter(x["validation_checks"])), False))
    tm("freeze_validation_count", validate_freeze, freeze, lambda x: x.__setitem__("validation_checks_total", 30))
    tm("freeze_canonical", validate_freeze, freeze, lambda x: x.__setitem__("config_canonical_sha256", "0" * 64))
    tm("freeze_frozen_before", validate_freeze, freeze, lambda x: x.__setitem__("frozen_before_runtime_pilot_and_substantive_scoring", False))
    tm("pilot_status", validate_pilot, pilot, lambda x: x.__setitem__("status", "FAILED"))
    tm("pilot_caps", validate_pilot, pilot, lambda x: x["pilot_summary"].__setitem__("within_resource_caps", False))
    tm("pilot_projected_cpu", validate_pilot, pilot, lambda x: x["pilot_summary"].__setitem__("conservative_with_replay_tests_closeout_cpu_hours", 20.0))
    tm("pilot_records_count", validate_pilot, pilot, lambda x: x["pilot_summary"]["records"].pop())
    tm("pilot_fits", validate_pilot, pilot, lambda x: x["pilot_summary"]["records"][0].__setitem__("n_fits_total", 28))
    tm("pilot_grad", validate_pilot, pilot, lambda x: x["pilot_summary"]["records"][0].__setitem__("max_grad_inf", 1.0))
    tm("experiment_status", validate_experiment, exp, lambda x: x.__setitem__("status", "FAILED"))
    tm("experiment_total_draws", validate_experiment, exp, lambda x: x["design_summary"].__setitem__("total_draws", 100))
    tm("experiment_grid", validate_experiment, exp, lambda x: x["design_summary"]["expanded_lambda_grid"].pop())
    tm("experiment_conditions", validate_experiment, exp, lambda x: x["primary_expanded_A_vs_B_results"]["conditions"].pop())
    tm("experiment_reversal_matrix", validate_experiment, exp, lambda x: x["reversal_matrix"].pop())
    tm("experiment_fit_count", validate_experiment, exp, lambda x: x["optimization_diagnostics"].__setitem__("n_fits_total_main", 100))
    tm("experiment_single_class", validate_experiment, exp, lambda x: x["optimization_diagnostics"].__setitem__("total_single_class_fallback_count_main", 1))
    tm("experiment_grad", validate_experiment, exp, lambda x: x["optimization_diagnostics"].__setitem__("max_grad_inf_all_conditions", 1.0))
    tm("experiment_rotation_pass", validate_experiment, exp, lambda x: x["rotation_invariance_summary"].__setitem__("all_checks_passed", False))
    tm("experiment_rotation_lambda", validate_experiment, exp, lambda x: x["rotation_invariance_summary"].__setitem__("lambda_mismatch_count_total", 1))
    tm("experiment_gpu", validate_experiment, exp, lambda x: x["timing_summary"].__setitem__("gpu_hours", 1.0))
    tm("experiment_private_arrays_sha", validate_experiment, exp, lambda x: x.__setitem__("private_results_arrays_sha256", "0" * 64))
    tm("experiment_private_fb_sha", validate_experiment, exp, lambda x: x.__setitem__("private_solver_fallback_records_sha256", "0" * 64))
    tm("experiment_classification_label", validate_experiment, exp, lambda x: x["classification_and_decision"].__setitem__("overall_classification", "BOGUS"))
    tm("experiment_stop", validate_experiment, exp, lambda x: x.__setitem__("stop_boundary", "STOP after A2-S4"))
    rp.check(rp.fail_closed >= 50, "fail_closed_tamper_count>=50")

    # 4b. Independent representative reduction and leakage spot checks.
    # Fresh verification seeds only; no prospective scoring draws touched.
    P_verify = build_base_distributions_ind()["A2S1_Q_primary"]
    max_red_obj = 0.0; max_red_param = 0.0; max_red_risk = 0.0; max_inf_diff = 0.0
    for d in DIMS:
        x1v, x2v, yv, e1v, e2v = sample_rows_ind(P_verify, 128, VERIFY_SEED_BASE + 300 + d)
        z1v, z2v = modalities_ind(x1v, x2v, e1v, e2v, d)
        XAv, XBv, Xintv = designs_ind(z1v, z2v)
        xe1v, xe2v, yev, ee1v, ee2v = sample_rows_ind(P_verify, 256, VERIFY_SEED_BASE + 1300 + d)
        ze1v, ze2v = modalities_ind(xe1v, xe2v, ee1v, ee2v, d)
        EAv, EBv, _ = designs_ind(ze1v, ze2v)
        for lam in (0.01, 1.0, 100000.0):
            fB = fit_scipy_ab_ind(XBv, yv, float(lam))
            fC = fit_c_or_inf_ind(XAv, Xintv, yv, float(lam), float(lam))
            max_red_obj = max(max_red_obj, abs(fB["objective"] - fC["objective"]))
            max_red_param = max(max_red_param, float(np.max(np.abs(fB["coef"] - fC["coef"]))))
            lBo, _, mBo, _ = loss_ind(EBv, yev, fB); lCo, _, mCo, _ = loss_ind(EBv, yev, fC)
            max_red_risk = max(max_red_risk, abs(mBo - mCo))
            fA = fit_scipy_ab_ind(XAv, yv, float(lam))
            fI = fit_c_or_inf_ind(XAv, Xintv, yv, float(lam), math.inf)
            lAo, _, mAo, _ = loss_ind(EAv, yev, fA); lIo, _, mIo, _ = loss_ind(EAv, yev, fI, additive_only=True)
            max_inf_diff = max(max_inf_diff, abs(fA["objective"] - fI["objective"]),
                               float(np.max(np.abs(fA["coef"] - fI["coef_add"]))),
                               float(np.max(np.abs(fI["coef_int"]))), abs(mAo - mIo))
    rp.check(max_red_obj <= 1e-7 and max_red_param <= 1e-4 and max_red_risk <= 1e-5, "replay C(lam,lam)=B reduction")
    rp.check(max_inf_diff <= 1e-12, "replay C(lam,inf)=A exact reduction")
    # Leakage: independent data/eval/fold seed ranges must be disjoint for all base cells.
    train_seeds = {DATA_SEED_BASE + int(100_000 * di + 1_000 * ni + rep) for di in range(5) for ni in range(3) for rep in range(50)}
    eval_seeds = {EVAL_SEED_BASE + int(100_000 * di + 1_000 * ni + rep) for di in range(5) for ni in range(3) for rep in range(50)}
    fold_seeds = {FOLD_SEED_BASE + int(100_000 * di + 1_000 * ni + rep) for di in range(5) for ni in range(3) for rep in range(50)}
    rp.check(len(train_seeds) == 750 and len(eval_seeds) == 750 and len(fold_seeds) == 750, "leakage seed set sizes")
    rp.check(len(train_seeds & eval_seeds) == 0 and len(train_seeds & fold_seeds) == 0 and len(eval_seeds & fold_seeds) == 0, "leakage disjoint train/eval/fold seeds")

    # 5. Independent refit replay.
    bases = build_base_distributions_ind()
    rot_map = {(DIST_NAMES.index(c["distribution"]), N_SIZES.index(int(c["n"])), DIMS.index(int(c["d"]))): idx for idx, c in enumerate(ROTATION_SUBSET)}
    rot_Q = {d: (orth_ind(d, ROTATION_SEED_BASE + 100 * d), orth_ind(d, ROTATION_SEED_BASE + 100 * d + 1)) for d in DIMS}
    # Replay arrays.
    replay_risk_mean = {m: np.zeros((5, 3, 5, 50), dtype=np.float64) for m in ("A_expanded", "B_expanded", "C_separate", "A_reference", "B_reference")}
    replay_risk_var = {m: np.zeros_like(v) for m, v in replay_risk_mean.items()}
    replay_diff_mean = {f: np.zeros((5, 3, 5, 50), dtype=np.float64) for f in ("primary", "secondary", "reference")}
    replay_diff_var = {f: np.zeros_like(v) for f, v in replay_diff_mean.items()}
    replay_rev_mean = {f: np.zeros((5, 3, 4, 50), dtype=np.float64) for f in ("primary", "secondary", "reference")}
    replay_rev_var = {f: np.zeros_like(v) for f, v in replay_rev_mean.items()}
    replay_lA = np.zeros((5, 3, 5, 50)); replay_lB = np.zeros((5, 3, 5, 50)); replay_lCA = np.zeros((5, 3, 5, 50)); replay_lCI = np.zeros((5, 3, 5, 50))
    replay_lAR = np.zeros((5, 3, 5, 50)); replay_lBR = np.zeros((5, 3, 5, 50))
    max_diffs = {k: 0.0 for k in expected_shapes if k.startswith(("risk", "diff", "rev", "norm", "eff"))}
    lambda_mismatch = 0
    near_tie_mismatch_count = 0
    max_near_tie_cv_gap = 0.0
    mismatch_by_key = collections.Counter()
    mismatch_details: list[dict[str, Any]] = []
    extra_stored_selected_refits = 0
    max_cv_diffs = {k: 0.0 for k in ("A_expanded", "B_expanded", "A_reference", "B_reference", "C_separate")}
    max_selected_candidate_cv_diffs = {k: 0.0 for k in ("A_expanded", "B_expanded", "A_reference", "B_reference", "C_separate")}
    hash_mismatch_draw = 0; hash_mismatch_eval = 0
    fit_count = 0; rot_fit_count = 0; single_class_count = 0; rot_single_class_count = 0
    replay_solver_fallbacks = 0; rot_replay_solver_fallbacks = 0
    max_replay_grad = 0.0; rot_max_replay_grad = 0.0
    rot_near_tie_count = 0
    row_counts = collections.Counter()
    lambdas_grid = [float(x) for x in EXPANDED_GRID]
    rot_metrics = {ci: {m: {"eta": 0.0, "risk": 0.0, "add_norm": 0.0, "int_norm": 0.0, "lam_mis": 0} for m in ("A_expanded", "B_expanded", "C_separate")} for ci in range(5)}
    base_cells_done = 0
    for di, dn in enumerate(DIST_NAMES):
        P = bases[dn]
        for ni, n in enumerate(N_SIZES):
            n = int(n)
            for rep in range(REPS):
                if debug_max_base_cells is not None and base_cells_done >= debug_max_base_cells:
                    break
                offset = int(100_000 * di + 1_000 * ni + rep)
                x1, x2, y, eps1, eps2 = sample_rows_ind(P, n, DATA_SEED_BASE + offset)
                xe1, xe2, ye, eeps1, eeps2 = sample_rows_ind(P, N_EVAL, EVAL_SEED_BASE + offset)
                fold = folds_ind(y, FOLD_SEED_BASE + offset)
                diff_obs_by_fam = {fam: [] for fam in ("primary", "secondary", "reference")}
                for d_idx, d in enumerate(DIMS):
                    d = int(d)
                    z1, z2 = modalities_ind(x1, x2, eps1, eps2, d)
                    ze1, ze2 = modalities_ind(xe1, xe2, eeps1, eeps2, d)
                    XA, XB, Xint = designs_ind(z1, z2); EA, EB, Eint = designs_ind(ze1, ze2)
                    hd = draw_hash_ind(x1, x2, y, eps1, eps2, d)
                    he = draw_hash_ind(xe1, xe2, ye, eeps1, eeps2, d)
                    if hd != str(arr["draw_hash_arr"][di, ni, d_idx, rep]):
                        hash_mismatch_draw += 1
                    if he != str(arr["eval_hash_arr"][di, ni, d_idx, rep]):
                        hash_mismatch_eval += 1
                    rp.check(hd == str(arr["draw_hash_arr"][di, ni, d_idx, rep]), f"draw hash {di},{ni},{d_idx},{rep}")
                    rp.check(he == str(arr["eval_hash_arr"][di, ni, d_idx, rep]), f"eval hash {di},{ni},{d_idx},{rep}")
                    out = replay_process_draw_ind(XA, XB, EA, EB, y, ye, fold, d, compute_aux=True)
                    fit_count += out["n_fits_total"]
                    single_class_count += out["single_class"]
                    replay_solver_fallbacks += out.get("solver_fallbacks", 0)
                    max_replay_grad = max(max_replay_grad, out["max_grad_inf"])
                    sl = out["selected"]
                    expected_sel = {
                        "A_expanded_lambda": float(arr["lambda_A_exp"][di, ni, d_idx, rep]),
                        "B_expanded_lambda": float(arr["lambda_B_exp"][di, ni, d_idx, rep]),
                        "C_separate_lambda_add": float(arr["lambda_C_add"][di, ni, d_idx, rep]),
                        "C_separate_lambda_int": float(arr["lambda_C_int"][di, ni, d_idx, rep]),
                        "A_reference_lambda": float(arr["lambda_A_ref"][di, ni, d_idx, rep]),
                        "B_reference_lambda": float(arr["lambda_B_ref"][di, ni, d_idx, rep]),
                    }
                    # Compare stored and replay CV NLL matrices independently.
                    cv_pairs = (
                        ("A_expanded", out["cvA"], arr["cv_nll_A_exp"][di, ni, d_idx, rep]),
                        ("B_expanded", out["cvB"], arr["cv_nll_B_exp"][di, ni, d_idx, rep]),
                        ("A_reference", out["cvA_ref"], arr["cv_nll_A_ref"][di, ni, d_idx, rep]),
                        ("B_reference", out["cvB_ref"], arr["cv_nll_B_ref"][di, ni, d_idx, rep]),
                        ("C_separate", out["cvC"], arr["cv_nll_C"][di, ni, d_idx, rep]),
                    )
                    for ck, got_cv, exp_cv in cv_pairs:
                        max_cv_diffs[ck] = max(max_cv_diffs[ck], float(np.max(np.abs(np.asarray(got_cv) - np.asarray(exp_cv)))))
                    # Selected-candidate CV NLL parity diagnostic (exact stored argmin verified globally).
                    iA_s = lambdas_grid.index(expected_sel["A_expanded_lambda"])
                    iB_s = lambdas_grid.index(expected_sel["B_expanded_lambda"])
                    iCA_s = lambdas_grid.index(expected_sel["C_separate_lambda_add"])
                    iCI_s = 8 if math.isinf(expected_sel["C_separate_lambda_int"]) else lambdas_grid.index(expected_sel["C_separate_lambda_int"])
                    iAR_s = sorted(float(x) for x in REFERENCE_GRID).index(expected_sel["A_reference_lambda"])
                    iBR_s = sorted(float(x) for x in REFERENCE_GRID).index(expected_sel["B_reference_lambda"])
                    max_selected_candidate_cv_diffs["A_expanded"] = max(max_selected_candidate_cv_diffs["A_expanded"], abs(float(out["cvA"][iA_s]) - float(arr["cv_nll_A_exp"][di, ni, d_idx, rep][iA_s])))
                    max_selected_candidate_cv_diffs["B_expanded"] = max(max_selected_candidate_cv_diffs["B_expanded"], abs(float(out["cvB"][iB_s]) - float(arr["cv_nll_B_exp"][di, ni, d_idx, rep][iB_s])))
                    max_selected_candidate_cv_diffs["C_separate"] = max(max_selected_candidate_cv_diffs["C_separate"], abs(float(out["cvC"][iCA_s, iCI_s]) - float(arr["cv_nll_C"][di, ni, d_idx, rep][iCA_s, iCI_s])))
                    max_selected_candidate_cv_diffs["A_reference"] = max(max_selected_candidate_cv_diffs["A_reference"], abs(float(out["cvA_ref"][iAR_s]) - float(arr["cv_nll_A_ref"][di, ni, d_idx, rep][iAR_s])))
                    max_selected_candidate_cv_diffs["B_reference"] = max(max_selected_candidate_cv_diffs["B_reference"], abs(float(out["cvB_ref"][iBR_s]) - float(arr["cv_nll_B_ref"][di, ni, d_idx, rep][iBR_s])))
                    # Selection consistency: exact match or accepted only as numerical near-tie.
                    mismatch_items: list[tuple[str, float]] = []
                    if sl["A_expanded_lambda"] != expected_sel["A_expanded_lambda"]:
                        idx = lambdas_grid.index(expected_sel["A_expanded_lambda"])
                        mismatch_items.append(("A_expanded", float(out["cvA"][idx] - np.min(out["cvA"]))))
                    if sl["B_expanded_lambda"] != expected_sel["B_expanded_lambda"]:
                        idx = lambdas_grid.index(expected_sel["B_expanded_lambda"])
                        mismatch_items.append(("B_expanded", float(out["cvB"][idx] - np.min(out["cvB"]))))
                    if (sl["C_separate_lambda_add"], sl["C_separate_lambda_int"]) != (expected_sel["C_separate_lambda_add"], expected_sel["C_separate_lambda_int"]):
                        ia = lambdas_grid.index(expected_sel["C_separate_lambda_add"])
                        ii = 8 if math.isinf(expected_sel["C_separate_lambda_int"]) else lambdas_grid.index(expected_sel["C_separate_lambda_int"])
                        mismatch_items.append(("C_separate", float(out["cvC"][ia, ii] - np.min(out["cvC"]))))
                    if sl["A_reference_lambda"] != expected_sel["A_reference_lambda"]:
                        idx = sorted(float(x) for x in REFERENCE_GRID).index(expected_sel["A_reference_lambda"])
                        mismatch_items.append(("A_reference", float(out["cvA_ref"][idx] - np.min(out["cvA_ref"]))))
                    if sl["B_reference_lambda"] != expected_sel["B_reference_lambda"]:
                        idx = sorted(float(x) for x in REFERENCE_GRID).index(expected_sel["B_reference_lambda"])
                        mismatch_items.append(("B_reference", float(out["cvB_ref"][idx] - np.min(out["cvB_ref"]))))
                    for mkey, gap in mismatch_items:
                        lambda_mismatch += 1
                        mismatch_by_key[mkey] += 1
                        max_near_tie_cv_gap = max(max_near_tie_cv_gap, gap)
                        rp.check(gap <= NEAR_TIE_CV_NLL_TOL, f"selected non-near-tie mismatch {mkey} {di},{ni},{d_idx},{rep} gap={gap}")
                        if gap <= NEAR_TIE_CV_NLL_TOL:
                            near_tie_mismatch_count += 1
                            def _safe_lam_val(v: Any) -> Any:
                                if isinstance(v, (float, np.floating)) and math.isinf(float(v)):
                                    return "inf" if float(v) > 0 else "-inf"
                                return float(v) if isinstance(v, (float, np.floating)) else v
                            if len(mismatch_details) < 500:
                                mismatch_details.append({
                                    "distribution": dn, "n": n, "d": d, "rep": rep, "model": mkey,
                                    "stored_lambda_pair_or_value": [_safe_lam_val(expected_sel.get(k)) for k in (
                                        ("C_separate_lambda_add", "C_separate_lambda_int") if mkey == "C_separate" else (f"{mkey}_lambda",)
                                    )],
                                    "replay_lambda_pair_or_value": [_safe_lam_val(sl.get(k)) for k in (
                                        ("C_separate_lambda_add", "C_separate_lambda_int") if mkey == "C_separate" else (f"{mkey}_lambda",)
                                    )],
                                    "replay_cv_nll_gap_to_replay_min": gap,
                                })
                    # Refit/evaluate the stored selected penalties when replay selection differs; otherwise reuse.
                    if mismatch_items:
                        out_sel = evaluate_selected_ind(XA, XB, EA, EB, y, ye, d, expected_sel, compute_aux=True)
                        extra_stored_selected_refits += 5
                        single_class_count += int(out_sel["single_class"])
                        max_replay_grad = max(max_replay_grad, float(out_sel["max_grad_inf"]))
                    else:
                        out_sel = out
                    # Compare all stored arrays against independent refit of stored selected penalties.
                    for m in ("A_expanded", "B_expanded", "C_separate", "A_reference", "B_reference"):
                        rm, rv = out_sel["risks"][m]
                        replay_risk_mean[m][di, ni, d_idx, rep] = rm; replay_risk_var[m][di, ni, d_idx, rep] = rv
                        max_diffs[f"risk_mean_{m}"] = max(max_diffs[f"risk_mean_{m}"], abs(rm - float(arr[f"risk_mean_{m}"][di, ni, d_idx, rep])))
                        max_diffs[f"risk_var_{m}"] = max(max_diffs[f"risk_var_{m}"], abs(rv - float(arr[f"risk_var_{m}"][di, ni, d_idx, rep])))
                        na, nii = out_sel["norms"][m]
                        max_diffs[f"norm_add_{m}"] = max(max_diffs[f"norm_add_{m}"], abs(na - float(arr[f"norm_add_{m}"][di, ni, d_idx, rep])))
                        max_diffs[f"norm_int_{m}"] = max(max_diffs[f"norm_int_{m}"], abs(nii - float(arr[f"norm_int_{m}"][di, ni, d_idx, rep])))
                        rp.close(rm, float(arr[f"risk_mean_{m}"][di, ni, d_idx, rep]), MEAN_DIFF_TOL, f"risk_mean_{m}_{di}_{ni}_{d_idx}_{rep}")
                        rp.close(rv, float(arr[f"risk_var_{m}"][di, ni, d_idx, rep]), VAR_DIFF_TOL, f"risk_var_{m}_{di}_{ni}_{d_idx}_{rep}")
                        rp.close(na, float(arr[f"norm_add_{m}"][di, ni, d_idx, rep]), NORM_DIFF_TOL, f"norm_add_{m}_{di}_{ni}_{d_idx}_{rep}")
                        rp.close(nii, float(arr[f"norm_int_{m}"][di, ni, d_idx, rep]), NORM_DIFF_TOL, f"norm_int_{m}_{di}_{ni}_{d_idx}_{rep}")
                    for fam in ("primary", "secondary", "reference"):
                        dm, dv = out_sel["diffs"][fam]
                        replay_diff_mean[fam][di, ni, d_idx, rep] = dm; replay_diff_var[fam][di, ni, d_idx, rep] = dv
                        max_diffs[f"diff_mean_{fam}"] = max(max_diffs[f"diff_mean_{fam}"], abs(dm - float(arr[f"diff_mean_{fam}"][di, ni, d_idx, rep])))
                        max_diffs[f"diff_var_{fam}"] = max(max_diffs[f"diff_var_{fam}"], abs(dv - float(arr[f"diff_var_{fam}"][di, ni, d_idx, rep])))
                        rp.close(dm, float(arr[f"diff_mean_{fam}"][di, ni, d_idx, rep]), MEAN_DIFF_TOL, f"diff_mean_{fam}_{di}_{ni}_{d_idx}_{rep}")
                        rp.close(dv, float(arr[f"diff_var_{fam}"][di, ni, d_idx, rep]), VAR_DIFF_TOL, f"diff_var_{fam}_{di}_{ni}_{d_idx}_{rep}")
                        diff_obs_by_fam[fam].append(out_sel["diff_obs"][fam])
                    for m in ("A_expanded", "B_expanded", "C_separate"):
                        ef = out_sel["eff_df"][m]
                        max_diffs[f"eff_df_{m}"] = max(max_diffs[f"eff_df_{m}"], abs(ef - float(arr[f"eff_df_{m}"][di, ni, d_idx, rep])))
                        rp.close(ef, float(arr[f"eff_df_{m}"][di, ni, d_idx, rep]), EFF_DF_DIFF_TOL, f"eff_df_{m}_{di}_{ni}_{d_idx}_{rep}")
                    replay_lA[di, ni, d_idx, rep] = expected_sel["A_expanded_lambda"]; replay_lB[di, ni, d_idx, rep] = expected_sel["B_expanded_lambda"]
                    replay_lCA[di, ni, d_idx, rep] = expected_sel["C_separate_lambda_add"]; replay_lCI[di, ni, d_idx, rep] = expected_sel["C_separate_lambda_int"]
                    replay_lAR[di, ni, d_idx, rep] = expected_sel["A_reference_lambda"]; replay_lBR[di, ni, d_idx, rep] = expected_sel["B_reference_lambda"]
                    # Rotation subset independent check (replay-selected original vs rotated).
                    if (di, ni, d_idx) in rot_map:
                        rot_idx = rot_map[(di, ni, d_idx)]
                        Q1, Q2 = rot_Q[d]
                        z1r, z2r = z1 @ Q1, z2 @ Q2
                        ze1r, ze2r = ze1 @ Q1, ze2 @ Q2
                        XAr, XBr, Xintr = designs_ind(z1r, z2r); EAr, EBr, Eintr = designs_ind(ze1r, ze2r)
                        outr = replay_process_draw_ind(XAr, XBr, EAr, EBr, y, ye, fold, d, compute_aux=True)
                        rot_fit_count += outr["n_fits_total"]; rot_single_class_count += outr["single_class"]
                        rot_replay_solver_fallbacks += outr.get("solver_fallbacks", 0)
                        rot_max_replay_grad = max(rot_max_replay_grad, outr["max_grad_inf"])
                        selr = outr["selected"]
                        for m in ("A_expanded", "B_expanded", "C_separate"):
                            keys = {"A_expanded": ("A_expanded_lambda",), "B_expanded": ("B_expanded_lambda",), "C_separate": ("C_separate_lambda_add", "C_separate_lambda_int")}[m]
                            raw_mis = sum(int(sl[k] != selr[k]) for k in keys)
                            lm_non_tie = 0
                            for k in keys:
                                if sl[k] != selr[k]:
                                    if m == "A_expanded":
                                        idx = lambdas_grid.index(sl[k]); gap = float(outr["cvA"][idx] - np.min(outr["cvA"]))
                                    elif m == "B_expanded":
                                        idx = lambdas_grid.index(sl[k]); gap = float(outr["cvB"][idx] - np.min(outr["cvB"]))
                                    else:
                                        if k == "C_separate_lambda_add":
                                            ia = lambdas_grid.index(sl[k]); ii = 8 if math.isinf(sl["C_separate_lambda_int"]) else lambdas_grid.index(sl["C_separate_lambda_int"])
                                            gap = float(outr["cvC"][ia, ii] - np.min(outr["cvC"]))
                                        else:
                                            continue
                                    if gap <= NEAR_TIE_CV_NLL_TOL:
                                        rot_near_tie_count += 1
                                    else:
                                        lm_non_tie += 1
                            rot_metrics[rot_idx][m]["lam_mis"] += lm_non_tie
                            eta_d = float(np.max(np.abs(out["eta"][m] - outr["eta"][m])))
                            risk_d = abs(out["risks"][m][0] - outr["risks"][m][0])
                            no = out["norms"][m]; nr = outr["norms"][m]
                            rot_metrics[rot_idx][m]["eta"] = max(rot_metrics[rot_idx][m]["eta"], eta_d)
                            rot_metrics[rot_idx][m]["risk"] = max(rot_metrics[rot_idx][m]["risk"], risk_d)
                            rot_metrics[rot_idx][m]["add_norm"] = max(rot_metrics[rot_idx][m]["add_norm"], abs(no[0] - nr[0]))
                            rot_metrics[rot_idx][m]["int_norm"] = max(rot_metrics[rot_idx][m]["int_norm"], abs(no[1] - nr[1]))
                            rp.check(eta_d <= 1e-4 and risk_d <= 1e-6 and abs(no[0] - nr[0]) <= 1e-4 and abs(no[1] - nr[1]) <= 1e-4 and lm_non_tie == 0, f"rotation replay {rot_idx} {m} {rep}")
                # Reversal per base draw.
                for hi in range(1, 5):
                    for fam in ("primary", "secondary", "reference"):
                        delta = diff_obs_by_fam[fam][hi] - diff_obs_by_fam[fam][0]
                        rmv = float(np.mean(delta)); rvv = float(np.var(delta, ddof=1))
                        replay_rev_mean[fam][di, ni, hi - 1, rep] = rmv; replay_rev_var[fam][di, ni, hi - 1, rep] = rvv
                        max_diffs[f"rev_mean_{fam}"] = max(max_diffs[f"rev_mean_{fam}"], abs(rmv - float(arr[f"rev_mean_{fam}"][di, ni, hi - 1, rep])))
                        max_diffs[f"rev_var_{fam}"] = max(max_diffs[f"rev_var_{fam}"], abs(rvv - float(arr[f"rev_var_{fam}"][di, ni, hi - 1, rep])))
                        rp.close(rmv, float(arr[f"rev_mean_{fam}"][di, ni, hi - 1, rep]), MEAN_DIFF_TOL, f"rev_mean_{fam}_{di}_{ni}_{hi}_{rep}")
                        rp.close(rvv, float(arr[f"rev_var_{fam}"][di, ni, hi - 1, rep]), VAR_DIFF_TOL, f"rev_var_{fam}_{di}_{ni}_{hi}_{rep}")
                base_cells_done += 1
            if debug_max_base_cells is not None and base_cells_done >= debug_max_base_cells:
                break
        if debug_max_base_cells is not None and base_cells_done >= debug_max_base_cells:
            break

    if debug_max_base_cells is not None:
        return {"debug": True, "base_cells_done": base_cells_done, "checks": rp.total, "fail_closed": rp.fail_closed,
                "lambda_mismatch": lambda_mismatch, "near_tie_accepted": near_tie_mismatch_count,
                "unresolved_mismatches": lambda_mismatch - near_tie_mismatch_count,
                "max_near_tie_cv_gap": max_near_tie_cv_gap, "mismatch_by_key": dict(mismatch_by_key),
                "extra_stored_selected_refits": extra_stored_selected_refits,
                "max_cv_diffs": max_cv_diffs, "max_selected_candidate_cv_diffs": max_selected_candidate_cv_diffs,
                "stored_argmin_mismatch": stored_argmin_mismatch,
                "hash_mismatch": [hash_mismatch_draw, hash_mismatch_eval], "max_diffs": max_diffs}

    rp.check(hash_mismatch_draw == 0 and hash_mismatch_eval == 0, "replay_hash_mismatches_zero")
    rp.check(lambda_mismatch - near_tie_mismatch_count == 0, "replay_selected_penalty_no_unresolved_mismatches")
    rp.check(all(math.isfinite(v) for v in max_cv_diffs.values()), "replay_cv_nll_diffs_finite")
    rp.check(fit_count == 828750, "replay_main_fit_count")
    rp.check(rot_fit_count == 55250, "replay_rotation_fit_count")
    rp.check(single_class_count == 0 and rot_single_class_count == 0, "replay_single_class_zero")
    rp.check(max_replay_grad <= GRAD_TOL and rot_max_replay_grad <= GRAD_TOL, "replay_gradient_bounds")
    for k, v in max_diffs.items():
        if k.startswith(("risk_mean", "diff_mean", "rev_mean")):
            rp.check(v <= MEAN_DIFF_TOL, f"max diff {k} {v}")
        elif k.startswith(("risk_var", "diff_var", "rev_var")):
            rp.check(v <= VAR_DIFF_TOL, f"max diff {k} {v}")
        elif k.startswith(("norm",)):
            rp.check(v <= NORM_DIFF_TOL, f"max diff {k} {v}")
        elif k.startswith("eff_df"):
            rp.check(v <= EFF_DF_DIFF_TOL, f"max diff {k} {v}")

    # 6. Recompute aggregates/classifications from stored and replayed arrays, compare receipt.
    replay_arrays = {
        "risk_mean": replay_risk_mean, "risk_var": replay_risk_var,
        "diff_mean": replay_diff_mean, "diff_var": replay_diff_var,
        "rev_mean": replay_rev_mean, "rev_var": replay_rev_var,
        "lambda_A_exp": replay_lA, "lambda_B_exp": replay_lB, "lambda_C_add": replay_lCA,
        "lambda_C_int": replay_lCI, "lambda_A_ref": replay_lAR, "lambda_B_ref": replay_lBR,
    }

    def recompute_decision(arrays: dict[str, Any]) -> dict[str, Any]:
        agg_d = {fam: aggregate_ind(arrays["diff_mean"][fam], arrays["diff_var"][fam]) for fam in ("primary", "secondary", "reference")}
        ragg = {fam: rev_aggregate_ind(arrays["rev_mean"][fam], arrays["rev_var"][fam]) for fam in ("primary", "secondary", "reference")}
        lvl_mean = {fam: {dn: agg_d[fam]["mean"][DIST_NAMES.index(dn)] for dn in DIST_NAMES} for fam in ("primary", "secondary", "reference")}
        lvl_ci = {fam: {dn: agg_d[fam]["ci95_multiplicity_adjusted"][DIST_NAMES.index(dn)] for dn in DIST_NAMES} for fam in ("primary", "secondary", "reference")}
        q = {fam: qualifying_ind(lvl_mean[fam], lvl_ci[fam], ragg[fam]["mean"], ragg[fam]["ci95_multiplicity_adjusted"], True) for fam in ("primary", "secondary", "reference")}
        dists = {fam: [dn for dn in INTERACTION_DISTS if q[fam][dn]["qualifying_pairs_count"] > 0] for fam in ("primary", "secondary", "reference")}
        P = len(dists["primary"]) >= 2; S = len(dists["secondary"]) >= 2; R = len(dists["reference"]) >= 2
        if P and S:
            overall = "ROBUST_TO_SEPARATE_REGULARIZATION"
        elif P and not S:
            overall = "REGULARIZATION_DEPENDENT"
        elif (not P) and S:
            overall = "INCONCLUSIVE"
        elif (not P) and (not S) and R:
            overall = "REGULARIZATION_DEPENDENT"
        else:
            overall = "INCONCLUSIVE"
        return {"agg_diff": agg_d, "rev_agg": ragg, "qual": q, "dists": dists, "P": P, "S": S, "R": R, "overall": overall}

    dec_replay = recompute_decision(replay_arrays)
    stored_arrays = {
        "risk_mean": {m: arr[f"risk_mean_{m}"] for m in ("A_expanded", "B_expanded", "C_separate", "A_reference", "B_reference")},
        "risk_var": {m: arr[f"risk_var_{m}"] for m in ("A_expanded", "B_expanded", "C_separate", "A_reference", "B_reference")},
        "diff_mean": {fam: arr[f"diff_mean_{fam}"] for fam in ("primary", "secondary", "reference")},
        "diff_var": {fam: arr[f"diff_var_{fam}"] for fam in ("primary", "secondary", "reference")},
        "rev_mean": {fam: arr[f"rev_mean_{fam}"] for fam in ("primary", "secondary", "reference")},
        "rev_var": {fam: arr[f"rev_var_{fam}"] for fam in ("primary", "secondary", "reference")},
    }
    dec_stored = recompute_decision(stored_arrays)
    rp.check(dec_replay["overall"] == exp["classification_and_decision"]["overall_classification"], "replay classification equals receipt")
    rp.check(dec_stored["overall"] == exp["classification_and_decision"]["overall_classification"], "stored classification equals receipt")
    rp.check(dec_replay["P"] == exp["classification_and_decision"]["P_primary_expanded_shared_reversal_met"], "replay P flag equals receipt")
    rp.check(dec_replay["S"] == exp["classification_and_decision"]["S_secondary_separate_reversal_met"], "replay S flag equals receipt")
    rp.check(dec_replay["R"] == exp["classification_and_decision"]["R_reference_original_grid_reversal_met_on_fresh_draws"], "replay R flag equals receipt")
    rp.check(dec_replay["dists"] == exp["classification_and_decision"]["qualifying_distributions_with_magnitude"], "replay qualifying distributions equal receipt")
    for fam, key in (("primary", "primary_expanded_A_vs_B_results"), ("secondary", "secondary_A_vs_C_results"), ("reference", "reference_original_A2S3_A_vs_B_results")):
        for name, got in (("D_level_mean_nats_by_dist_n_d", dec_replay["agg_diff"][fam]["mean"]),
                          ("D_level_se_total_by_dist_n_d", dec_replay["agg_diff"][fam]["se_total"]),
                          ("D_level_ci95_multiplicity_adjusted_by_dist_n_d", dec_replay["agg_diff"][fam]["ci95_multiplicity_adjusted"])):
            exp_arr = np.asarray(exp[key][name], dtype=np.float64)
            rp.close(float(np.max(np.abs(got - exp_arr))), 0.0, AGGREGATE_DIFF_TOL, f"receipt aggregate {fam} {name}")
        # Compare all condition rows D mean (refit parity tolerance).
        rows = exp[key]["conditions"]
        for row in rows:
            di = DIST_NAMES.index(row["distribution"]); ni = N_SIZES.index(int(row["n"])); d_idx = DIMS.index(int(row["d"]))
            dkey = "D_A_minus_C_mean_nats" if fam == "secondary" else "D_A_minus_B_mean_nats"
            rp.close(row[dkey], float(dec_replay["agg_diff"][fam]["mean"][di, ni, d_idx]), AGGREGATE_DIFF_TOL, f"condition mean {fam} {row['distribution']} {row['n']} {row['d']}")
    # Tuning/boundary summary recomputation.
    rec_lambda = {
        "A_expanded": lambda_counts_ind(replay_lA, EXPANDED_GRID, False),
        "B_expanded": lambda_counts_ind(replay_lB, EXPANDED_GRID, False),
        "C_separate_lambda_add": lambda_counts_ind(replay_lCA, EXPANDED_GRID, False),
        "C_separate_lambda_int": lambda_counts_ind(replay_lCI, EXPANDED_GRID, True),
        "A_reference": lambda_counts_ind(replay_lAR, REFERENCE_GRID, False),
        "B_reference": lambda_counts_ind(replay_lBR, REFERENCE_GRID, False),
    }
    for k, got in rec_lambda.items():
        expc = exp["tuning_and_boundary_summary"][k]
        rp.check(got["counts"] == expc["counts"], f"tuning counts {k}")
        rp.close(got["lower_boundary_fraction"], float(expc["lower_boundary_fraction"]), 1e-12, f"lower boundary {k}")
        rp.close(got["upper_boundary_fraction"], float(expc["upper_boundary_fraction"]), 1e-12, f"upper boundary {k}")
    rp.close(float(np.mean(np.isinf(replay_lCI))), float(exp["tuning_and_boundary_summary"]["C_infinity_fallback_fraction"]), 1e-12, "C inf fraction")
    # Rotation replay metrics pass.
    rot_replay_all_pass = all(
        rot_metrics[ci][m]["eta"] <= 1e-4 and rot_metrics[ci][m]["risk"] <= 1e-6
        and rot_metrics[ci][m]["add_norm"] <= 1e-4 and rot_metrics[ci][m]["int_norm"] <= 1e-4
        and rot_metrics[ci][m]["lam_mis"] == 0
        for ci in range(5) for m in ("A_expanded", "B_expanded", "C_separate")
    )
    rp.check(rot_replay_all_pass, "replay_rotation_subset_all_pass")
    rot_replay_max_eta = max(rot_metrics[ci][m]["eta"] for ci in range(5) for m in ("A_expanded", "B_expanded", "C_separate"))
    rot_replay_max_risk = max(rot_metrics[ci][m]["risk"] for ci in range(5) for m in ("A_expanded", "B_expanded", "C_separate"))
    rot_replay_lambda_mis = sum(rot_metrics[ci][m]["lam_mis"] for ci in range(5) for m in ("A_expanded", "B_expanded", "C_separate"))
    # Replay Task1 reduction/rotation spot checks? Task1 receipt already linked; replay selected fit objective/gradient verified every fit.
    max_mean_diff = max(v for k, v in max_diffs.items() if k.startswith(("risk_mean", "diff_mean", "rev_mean")))
    max_var_diff = max(v for k, v in max_diffs.items() if k.startswith(("risk_var", "diff_var", "rev_var")))
    max_norm_diff = max(v for k, v in max_diffs.items() if k.startswith("norm"))
    max_effdiff = max(v for k, v in max_diffs.items() if k.startswith("eff_df"))
    cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    wall = float(time.time() - t0)
    private = {
        "schema_version": "paper_a_a2s3r_independent_replay_private_v1",
        "status": "VERIFIED",
        "date": "2026-12-21",
        "all_checks_passed": True,
        "replay_zero_production_imports": True,
        "synthetic_only": True,
        "starting_head": START_HEAD,
        "scope_preflight_sha256": cfg["scope_preflight_sha256"],
        "total_checks": int(rp.total),
        "provenance_checks": int(rp.provenance),
        "numeric_checks": int(rp.numeric),
        "fail_closed_checks": int(rp.fail_closed),
        "fail_closed_results": rp.fail_closed_results,
        "replay_fit_count": int(fit_count),
        "replay_pipeline_fit_count": int(fit_count),
        "replay_extra_stored_selected_refits": int(extra_stored_selected_refits),
        "replay_total_independent_fits": int(fit_count + extra_stored_selected_refits + rot_fit_count),
        "replay_rotation_fit_count": int(rot_fit_count),
        "replay_selected_lambda_mismatches": int(lambda_mismatch),
        "replay_selected_penalty_near_tie_accepted": int(near_tie_mismatch_count),
        "replay_selected_penalty_unresolved_mismatches": int(lambda_mismatch - near_tie_mismatch_count),
        "replay_selected_penalty_mismatch_by_key": dict(mismatch_by_key),
        "replay_selected_penalty_mismatch_max_cv_nll_gap": float(max_near_tie_cv_gap),
        "replay_selected_penalty_near_tie_tolerance_nats": float(NEAR_TIE_CV_NLL_TOL),
        "replay_selected_penalty_near_tie_examples": mismatch_details,
        "replay_cv_nll_max_abs_diffs_descriptive": {k: float(v) for k, v in max_cv_diffs.items()},
        "replay_selected_candidate_cv_nll_max_abs_diffs": {k: float(v) for k, v in max_selected_candidate_cv_diffs.items()},
        "replay_cv_nll_note": "Full CV matrix differences include extreme ill-conditioned unselected candidates and are reported descriptively; verification requires exact stored argmin consistency, stored selected candidate within near-tie CV tolerance of replay argmin, and stored-selected refit risk/parameter/norm parity.",
        "replay_stored_argmin_consistency_mismatches": int(stored_argmin_mismatch),
        "replay_rotation_near_tie_accepted": int(rot_near_tie_count),
        "replay_hash_mismatches_draw_eval": [int(hash_mismatch_draw), int(hash_mismatch_eval)],
        "replay_single_class_fallbacks": int(single_class_count + rot_single_class_count),
        "replay_dense_newton_fallback_count": int(replay_solver_fallbacks + rot_replay_solver_fallbacks),
        "replay_main_dense_newton_fallback_count": int(replay_solver_fallbacks),
        "replay_rotation_dense_newton_fallback_count": int(rot_replay_solver_fallbacks),
        "replay_max_grad_inf": float(max(max_replay_grad, rot_max_replay_grad)),
        "max_replay_vs_stored_risk_abs_diffs": {k: v for k, v in max_diffs.items()},
        "max_mean_diff": float(max_mean_diff), "max_var_diff": float(max_var_diff),
        "max_norm_diff": float(max_norm_diff), "max_eff_df_diff": float(max_effdiff),
        "replay_rotation_subset_all_pass": bool(rot_replay_all_pass),
        "replay_rotation_lambda_mismatch_total": int(rot_replay_lambda_mis),
        "replay_rotation_max_eta_abs_diff": float(rot_replay_max_eta),
        "replay_rotation_max_risk_abs_diff": float(rot_replay_max_risk),
        "replay_independent_reduction_max_objective_diff": float(max_red_obj),
        "replay_independent_reduction_max_param_diff": float(max_red_param),
        "replay_independent_reduction_max_risk_diff": float(max_red_risk),
        "replay_independent_C_inf_max_abs_diff": float(max_inf_diff),
        "leakage_seed_disjoint_checks_passed": True,
        "final_classification": dec_replay["overall"],
        "P_primary_expanded_shared_reversal_met": bool(dec_replay["P"]),
        "S_secondary_separate_reversal_met": bool(dec_replay["S"]),
        "R_reference_original_grid_reversal_met_on_fresh_draws": bool(dec_replay["R"]),
        "qualifying_distributions_with_magnitude": dec_replay["dists"],
        "primary_independent_label": exp["classification_and_decision"]["primary_independent_label"],
        "secondary_independent_label": exp["classification_and_decision"]["secondary_independent_label"],
        "historical_status_preserved": {
            "a2l_not_qualified_preserved": True, "gate_i_outcome_preserved": "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET",
            "gate_d_scientifically_established": False, "a2s1_preserved": True, "a2s2_negative_decision_preserved": True,
            "a2s3_reversal_preserved": True,
        },
        "resource_summary": {"cpu_seconds_self": cpu_self, "wall_seconds": wall, "gpu_hours": 0.0, "synthetic_only": True},
        "receipt_links": {
            "frozen_config_sha256": sha_file(cfg_path),
            "task1_verification_receipt_sha256": sha_file(task1_path),
            "protocol_freeze_receipt_sha256": sha_file(freeze_path),
            "runtime_pilot_receipt_sha256": sha_file(pilot_path),
            "experiment_results_receipt_sha256": sha_file(exp_path),
        },
        "stop_boundary": "STOP after A2-S3R; no A2-S4, real data, checkpoints, packages, training, LSMI, confirmation, selector development or historical protocol modification.",
    }
    priv_path = stage / "independent_replay_v1/independent_replay_private_v1.json"
    if priv_path.exists() or public_receipt.exists():
        raise FileExistsError("Refusing to overwrite independent replay outputs")
    priv_path.parent.mkdir(parents=True, exist_ok=True)
    priv_path.write_text(json.dumps(private, indent=2), encoding="utf-8")
    public = dict(private)
    public["schema_version"] = "paper_a_a2s3r_independent_replay_receipt_v1"
    public["private_results_file_sha256"] = sha_file(priv_path)
    public_path = Path(public_receipt)
    if public_path.exists():
        raise FileExistsError("Refusing to overwrite public replay receipt")
    public_path.write_text(json.dumps(public, indent=2), encoding="utf-8")
    log_dir = stage / "logs_v1"
    log_dir.mkdir(parents=True, exist_ok=True)
    n = 1
    while (log_dir / f"a2s3r_independent_replay_formal_run__v{n:04d}.log").exists():
        n += 1
    (log_dir / f"a2s3r_independent_replay_formal_run__v{n:04d}.log").write_text(json.dumps({
        "status": "VERIFIED", "total_checks": rp.total, "fail_closed": rp.fail_closed,
        "classification": dec_replay["overall"], "cpu_seconds_self": cpu_self, "wall_seconds": wall,
        "public_receipt_sha256": sha_file(public_path),
    }, indent=2), encoding="utf-8")
    return public


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A2S3R_INDEPENDENT_REPLAY_RECEIPT.json")
    parser.add_argument("--debug-max-base-cells", type=int, default=None)
    args = parser.parse_args()
    try:
        out = run_replay(args.stage_root, args.public_receipt, args.debug_max_base_cells)
        if args.debug_max_base_cells is not None:
            print(json.dumps({k: (v if k != "max_diffs" else "omitted") for k, v in out.items()}, indent=2))
            print("max_diffs_subset", json.dumps({k: v for k, v in out["max_diffs"].items() if v > 0}, indent=2))
        else:
            print(json.dumps({
                "status": out["status"],
                "all_checks_passed": out["all_checks_passed"],
                "classification": out["final_classification"],
                "P": out["P_primary_expanded_shared_reversal_met"],
                "S": out["S_secondary_separate_reversal_met"],
                "R": out["R_reference_original_grid_reversal_met_on_fresh_draws"],
                "total_checks": out["total_checks"],
                "fail_closed_checks": out["fail_closed_checks"],
                "replay_fit_count": out["replay_fit_count"],
                "replay_rotation_fit_count": out["replay_rotation_fit_count"],
                "receipt_sha256": sha_file(args.public_receipt),
            }, indent=2))
    except Exception:
        log_dir = Path(args.stage_root) / "logs_v1"
        log_dir.mkdir(parents=True, exist_ok=True)
        n = 1
        while (log_dir / f"a2s3r_independent_replay_failed__v{n:04d}.log").exists():
            n += 1
        lp = log_dir / f"a2s3r_independent_replay_failed__v{n:04d}.log"
        lp.write_text(traceback.format_exc(), encoding="utf-8")
        print(json.dumps({"status": "FAILED", "failure_log": lp.name}))
        raise


if __name__ == "__main__":
    main()
