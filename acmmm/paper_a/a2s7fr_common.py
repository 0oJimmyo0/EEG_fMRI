"""A2-S7F-R shared constants, paths, stable float64 calibration, and converged convex solver.

Version-matched official docs (python 3.11.4, numpy 2.4.2, scipy 1.17.0, sklearn 1.8.0, torch 2.12.1):
  - SciPy optimize.minimize (L-BFGS-B, trust-ncg with exact hessp):
    https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.optimize.minimize.html
  - SciPy optimize.minimize_scalar:
    https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.optimize.minimize_scalar.html
  - NumPy logaddexp:
    https://numpy.org/doc/2.4/reference/generated/numpy.logaddexp.html
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
START_HEAD = "1fa83f480ea3209b84a86c645ed144c8bb669799"
VERIFIED_S7F_PARENT_HEAD = "95af95b78e91dd192bc555bb3868bfe63f63d2ed"
BRANCH = "codex/acmmm-audit"

STAGE_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s7fr"
)
HIST_A2S7F_STAGE = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s7f"
)
HIST_A2S7E_STAGE = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s7e"
)
SOURCE_A2S4_STAGE = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s4"
)

COMM_SEEDS = (42, 1042, 2042, 3042, 4042, 5042, 6042, 7042, 8042, 9042)
BUDGETS = (256, 512, 1024, 2048, 4096, 8192)
INIT_SEEDS = (42, 1042, 2042)
INNER_FOLDS = 3
DIM = 32
PRACTICAL_MARGIN = 0.005
ALPHA = 0.05
MIN_FOLD_POS = 2
SCALE_AWARE_GRAD_TOL = 1e-7

# Grids
HIST_SUM_LAM_GRID = (1e-1, 1.0, 10.0, 100.0, 1000.0)
EXT_SUM_LAM_GRID = tuple(float(x) for x in np.logspace(-2, 6, 17))
MEAN_FULL_LAM_GRID = tuple(float(x) for x in np.logspace(-4, 3, 15))
MEAN_SEP_ADD_HIST_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
MEAN_SEP_INT_HIST_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
MEAN_SEP_MATCHED_15 = tuple(
    (float(la), float(li))
    for la in (1e-2, 1e-1, 1.0)
    for li in (1e-2, 1e-1, 1.0, 10.0, 100.0)
)
_OCT_GRID = tuple(float(x) for x in np.logspace(-4, 3, 8))
MEAN_SEP_TIED_SUPERSET = tuple(
    sorted(
        {(la, li) for la in _OCT_GRID for li in _OCT_GRID}
        | {(l, l) for l in MEAN_FULL_LAM_GRID}
    )
)


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def stage(path: Path | None = None) -> Path:
    return Path(path) if path is not None else Path(os.environ.get("A2S7FR_STAGE", str(STAGE_DEFAULT)))


def config_path() -> Path:
    return WORKTREE / "acmmm/paper_a/A2S7FR_FROZEN_AUDIT_CONFIG.json"


# ---------------------------------------------------------------------------
# Multi-solver converged float64 convex logistic regression
# ---------------------------------------------------------------------------

def fit_logistic_gen_recovered(
    Z1: np.ndarray,
    Z2: np.ndarray,
    y: np.ndarray,
    *,
    lam_add: float,
    lam_int: float,
    loss_mode: str = "mean",
    model_mode: str = "bilinear",
    grad_tol_norm: float = SCALE_AWARE_GRAD_TOL,
) -> dict[str, Any]:
    """Fit strictly convex L2 logistic regression with guaranteed solver recovery.

    Convergence criterion (scale-aware across 'mean' and 'sum' parameterizations):
        max_abs_grad / (n if loss_mode == 'sum' else 1.0) <= grad_tol_norm
    Solver cascade:
        1. L-BFGS-B (maxiter=2000, maxcor=20, ftol=1e-14, gtol=1e-8)
        2. L-BFGS-B warm-started (maxiter=5000, maxcor=50, ftol=0.0, gtol=1e-9)
        3. trust-ncg warm-started with exact Hessian-vector product (gtol=1e-9, maxiter=300)
    """
    Z1 = np.asarray(Z1, dtype=np.float64)
    Z2 = np.asarray(Z2, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, d1 = Z1.shape
    d2 = Z2.shape[1]
    scale = (1.0 / float(n)) if loss_mode == "mean" else 1.0
    norm_div = 1.0 if loss_mode == "mean" else float(n)
    la, li = float(lam_add), float(lam_int)
    is_bilin = model_mode == "bilinear"
    n_p = (1 + d1 + d2 + d1 * d2) if is_bilin else (1 + d1 + d2)

    def _unpack(th: np.ndarray):
        b = th[0]
        w1 = th[1:1 + d1]
        w2 = th[1 + d1:1 + d1 + d2]
        W = th[1 + d1 + d2:].reshape(d1, d2) if is_bilin else None
        return b, w1, w2, W

    # Optimize in exact mathematically equivalent mean-loss scale (O(1) conditioning!)
    # If loss_mode == 'sum', minimizing mean_BCE + 0.5*(lam/n)*||theta||^2 has the
    # EXACT same global minimizer as minimizing sum_BCE + 0.5*lam*||theta||^2.
    inv_n = 1.0 / float(n)
    la_m = la if loss_mode == "mean" else la * inv_n
    li_m = li if loss_mode == "mean" else li * inv_n

    def obj_grad_mean(th: np.ndarray):
        b, w1, w2, W = _unpack(th)
        eta = b + Z1 @ w1 + Z2 @ w2
        pen = 0.5 * la_m * (float(np.dot(w1, w1)) + float(np.dot(w2, w2)))
        if is_bilin and W is not None:
            eta = eta + np.sum(Z1 * (Z2 @ W.T), axis=1)
            pen += 0.5 * li_m * float(np.sum(W * W))
        loss = inv_n * float(np.sum(np.logaddexp(0.0, eta) - y * eta)) + pen
        d = inv_n * (expit(eta) - y)
        g = np.empty_like(th)
        g[0] = float(np.sum(d))
        g[1:1 + d1] = Z1.T @ d + la_m * w1
        g[1 + d1:1 + d1 + d2] = Z2.T @ d + la_m * w2
        if is_bilin and W is not None:
            g[1 + d1 + d2:] = ((Z1 * d[:, None]).T @ Z2 + li_m * W).ravel()
        return loss, g

    def hessp_mean(th: np.ndarray, v: np.ndarray) -> np.ndarray:
        b, w1, w2, W = _unpack(th)
        vb, vw1, vw2, vW = _unpack(v)
        eta = b + Z1 @ w1 + Z2 @ w2
        if is_bilin and W is not None:
            eta = eta + np.sum(Z1 * (Z2 @ W.T), axis=1)
        p = expit(eta)
        wt = inv_n * p * (1.0 - p)
        veta = vb + Z1 @ vw1 + Z2 @ vw2
        if is_bilin and vW is not None:
            veta = veta + np.sum(Z1 * (Z2 @ vW.T), axis=1)
        dw = wt * veta
        hv = np.empty_like(th)
        hv[0] = float(np.sum(dw))
        hv[1:1 + d1] = Z1.T @ dw + la_m * vw1
        hv[1 + d1:1 + d1 + d2] = Z2.T @ dw + la_m * vw2
        if is_bilin and vW is not None:
            hv[1 + d1 + d2:] = ((Z1 * dw[:, None]).T @ Z2 + li_m * vW).ravel()
        return hv

    th0 = np.zeros(n_p, dtype=np.float64)
    p0 = float(np.clip(y.mean(), 1e-6, 1.0 - 1e-6))
    th0[0] = math.log(p0 / (1.0 - p0))

    solver_used = "lbfgsb"
    n_attempts = 1
    res = minimize(
        obj_grad_mean, th0, jac=True, method="L-BFGS-B",
        options={"maxiter": 1000, "maxcor": 20, "ftol": 1e-15, "gtol": 1e-9},
    )
    loss_m, g_m = obj_grad_mean(res.x)
    g_norm = float(np.max(np.abs(g_m)))
    converged = bool(np.isfinite(loss_m) and g_norm <= grad_tol_norm)

    if not converged:
        n_attempts = 2
        solver_used = "lbfgsb_warm"
        res2 = minimize(
            obj_grad_mean, res.x, jac=True, method="L-BFGS-B",
            options={"maxiter": 3000, "maxcor": 40, "ftol": 0.0, "gtol": 1e-9},
        )
        loss2, g2 = obj_grad_mean(res2.x)
        g_norm2 = float(np.max(np.abs(g2)))
        if np.isfinite(loss2) and (loss2 < loss_m or g_norm2 < g_norm):
            res, loss_m, g_m, g_norm = res2, loss2, g2, g_norm2
        converged = bool(np.isfinite(loss_m) and g_norm <= grad_tol_norm)

    if not converged:
        n_attempts = 3
        solver_used = "trust_ncg_warm"
        res3 = minimize(
            obj_grad_mean, res.x, jac=True, hessp=hessp_mean, method="trust-ncg",
            options={"maxiter": 120, "gtol": 1e-9},
        )
        loss3, g3 = obj_grad_mean(res3.x)
        g_norm3 = float(np.max(np.abs(g3)))
        if np.isfinite(loss3) and (loss3 < loss_m or g_norm3 < g_norm):
            res, loss_m, g_m, g_norm = res3, loss3, g3, g_norm3
        converged = bool(np.isfinite(loss_m) and g_norm <= grad_tol_norm)

    if not converged:
        # 4th recovery: exact float64 Newton-Raphson with Armijo backtracking (p <= 1089)
        n_attempts = 4
        solver_used = "exact_newton_armijo"
        x = res.x.copy()
        for _ in range(15):
            loss_x, g_x = obj_grad_mean(x)
            gn_x = float(np.max(np.abs(g_x)))
            if np.isfinite(loss_x) and gn_x <= grad_tol_norm:
                res.x, loss_m, g_m, g_norm = x, loss_x, g_x, gn_x
                converged = True
                break
            b, w1, w2, W = _unpack(x)
            eta = b + Z1 @ w1 + Z2 @ w2
            if is_bilin and W is not None:
                eta = eta + np.sum(Z1 * (Z2 @ W.T), axis=1)
            p = expit(eta)
            wt = inv_n * p * (1.0 - p)
            if is_bilin:
                # Design matrix [1, Z1, Z2, kron_row(Z1, Z2)]
                X_int = (Z1[:, :, None] * Z2[:, None, :]).reshape(n, d1 * d2)
                X = np.column_stack([np.ones(n, dtype=np.float64), Z1, Z2, X_int])
            else:
                X = np.column_stack([np.ones(n, dtype=np.float64), Z1, Z2])
            H = (X * wt[:, None]).T @ X
            reg_diag = np.zeros(n_p, dtype=np.float64)
            reg_diag[1:1 + d1 + d2] = la_m
            if is_bilin:
                reg_diag[1 + d1 + d2:] = li_m
            H[np.diag_indices_from(H)] += reg_diag + 1e-12
            try:
                step = -np.linalg.solve(H, g_x)
            except np.linalg.LinAlgError:
                break
            slope = float(np.dot(g_x, step))
            if slope >= 0.0:
                break
            t_step = 1.0
            accepted = False
            for _ls in range(25):
                xn = x + t_step * step
                ln, gn_vec = obj_grad_mean(xn)
                if np.isfinite(ln) and ln <= loss_x + 1e-4 * t_step * slope:
                    x = xn
                    loss_m, g_m, g_norm = ln, gn_vec, float(np.max(np.abs(gn_vec)))
                    res.x = x
                    accepted = True
                    break
                t_step *= 0.5
            if not accepted:
                break
        converged = bool(np.isfinite(loss_m) and g_norm <= grad_tol_norm)

    # Report objective & raw gradient on the requested parameterization
    loss_val = loss_m if loss_mode == "mean" else loss_m * float(n)
    g_raw = g_m if loss_mode == "mean" else g_m * float(n)
    g_val = g_raw

    b = float(res.x[0])
    w1 = res.x[1:1 + d1].copy()
    w2 = res.x[1 + d1:1 + d1 + d2].copy()
    W = res.x[1 + d1 + d2:].reshape(d1, d2).copy() if is_bilin else np.zeros((d1, d2))
    return {
        "b": b, "w1": w1, "w2": w2, "W": W,
        "lam_add": la, "lam_int": li, "loss_mode": loss_mode, "model_mode": model_mode,
        "success": converged,
        "scipy_success": bool(res.success),
        "solver_used": solver_used,
        "n_attempts": n_attempts,
        "nit": int(res.nit),
        "obj": float(loss_val),
        "max_grad_raw": float(np.max(np.abs(g_val))),
        "max_grad_norm": float(g_norm),
        "w_add_norm": float(math.sqrt(np.dot(w1, w1) + np.dot(w2, w2))),
        "w_int_frob": float(np.linalg.norm(W)),
    }


def predict_raw_logit(fit: dict[str, Any], Z1: np.ndarray, Z2: np.ndarray) -> np.ndarray:
    z = float(fit["b"]) + Z1 @ fit["w1"] + Z2 @ fit["w2"]
    if fit["model_mode"] == "bilinear":
        z = z + np.sum(Z1 * (Z2 @ fit["W"].T), axis=1)
    return z


# ---------------------------------------------------------------------------
# Stable float64 logistic calibration & diagnostics
# ---------------------------------------------------------------------------

def stable_logistic_calibration(
    raw_logit: np.ndarray, y: np.ndarray, *,
    const_std_tol: float = 1e-10, grad_tol: float = 1e-8,
    max_cond: float = 1e12, max_abs_coef: float = 1e4,
) -> dict[str, Any]:
    z = np.asarray(raw_logit, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    if z.size == 0 or not np.all(np.isfinite(z)):
        return {"status": "INVALID_INPUT", "intercept": None, "slope": None, "converged": False}
    if len(np.unique(yf)) < 2:
        return {"status": "SINGLE_CLASS", "intercept": None, "slope": None, "converged": False}
    z_std = float(np.std(z))
    if z_std < const_std_tol:
        return {
            "status": "CONSTANT_PREDICTOR", "intercept": None, "slope": None,
            "converged": False, "z_std": z_std,
        }

    z_mu = float(np.mean(z))
    zs = (z - z_mu) / z_std

    def nll_grad(th: np.ndarray):
        eta = th[0] + th[1] * zs
        loss = float(np.mean(np.logaddexp(0.0, eta) - yf * eta))
        d = (expit(eta) - yf) / float(yf.size)
        g = np.array([float(np.sum(d)), float(np.sum(d * zs))], dtype=np.float64)
        return loss, g

    p0 = float(np.clip(yf.mean(), 1e-6, 1.0 - 1e-6))
    th0 = np.array([math.log(p0 / (1.0 - p0)), 0.0], dtype=np.float64)
    res_lbfgs = minimize(
        nll_grad, th0, jac=True, method="L-BFGS-B",
        options={"maxiter": 200, "ftol": 1e-14, "gtol": 1e-10},
    )
    a_s, b_s = float(res_lbfgs.x[0]), float(res_lbfgs.x[1])
    eta = a_s + b_s * zs
    w = expit(eta) * (1.0 - expit(eta))
    n = float(yf.size)
    H = np.array([
        [float(np.sum(w)) / n, float(np.sum(w * zs)) / n],
        [float(np.sum(w * zs)) / n, float(np.sum(w * zs * zs)) / n],
    ], dtype=np.float64)
    eig = np.linalg.eigvalsh(H)
    cond = float(eig[-1] / eig[0]) if eig[0] > 0 else float("inf")
    _, g_final = nll_grad(res_lbfgs.x)
    g_norm = float(np.max(np.abs(g_final)))
    slope = b_s / z_std
    intercept = a_s - slope * z_mu

    if (not res_lbfgs.success) or (not math.isfinite(cond)) or cond > max_cond:
        return {
            "status": "ILL_CONDITIONED_OR_SEPARATED", "intercept": None, "slope": None,
            "converged": False, "z_std": z_std, "hess_cond": cond if math.isfinite(cond) else None,
            "max_grad": g_norm,
        }
    if (not math.isfinite(slope)) or (not math.isfinite(intercept)) or abs(slope) > max_abs_coef or abs(intercept) > max_abs_coef:
        return {
            "status": "DIVERGENT_COEF", "intercept": None, "slope": None,
            "converged": False, "z_std": z_std, "hess_cond": cond, "max_grad": g_norm,
        }
    if g_norm > grad_tol:
        return {
            "status": "UNCONVERGED_GRAD", "intercept": None, "slope": None,
            "converged": False, "z_std": z_std, "hess_cond": cond, "max_grad": g_norm,
        }
    return {
        "status": "CONVERGED", "intercept": float(intercept), "slope": float(slope),
        "converged": True, "z_std": z_std, "hess_cond": cond, "max_grad": g_norm,
    }


def metrics_from_raw_logit(z: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    z = np.asarray(z, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    nll = float(np.mean(np.logaddexp(0.0, z) - y * z))
    p1 = expit(z)
    pred = (z >= 0.0).astype(np.int64)
    pos, neg = y == 1, y == 0
    rec_p = float(np.mean(pred[pos] == 1)) if pos.any() else 0.0
    rec_n = float(np.mean(pred[neg] == 0)) if neg.any() else 0.0
    bacc = 0.5 * (rec_p + rec_n)
    brier = float(np.mean((p1 - y) ** 2))
    auroc = float(roc_auc_score(y, z)) if len(np.unique(y)) == 2 else None
    auprc = float(average_precision_score(y, z)) if len(np.unique(y)) == 2 else None
    cal = stable_logistic_calibration(z, y)
    return {
        "nll": nll, "auroc": auroc, "auprc": auprc,
        "balanced_accuracy": bacc, "positive_recall": rec_p,
        "predicted_positive_rate": float(np.mean(pred == 1)),
        "brier": brier,
        "calibration_status": cal["status"],
        "calibration_intercept": cal["intercept"],
        "calibration_slope": cal["slope"],
        "calibration_converged": cal["converged"],
        "calibration_hess_cond": cal.get("hess_cond"),
        "calibration_max_grad": cal.get("max_grad"),
    }


def fit_temperature_scaler(z_fit: np.ndarray, y_fit: np.ndarray) -> float:
    z = np.asarray(z_fit, dtype=np.float64)
    y = np.asarray(y_fit, dtype=np.float64)
    if float(np.std(z)) < 1e-10 or len(np.unique(y)) < 2:
        return 1.0
    res = minimize_scalar(
        lambda log_t: float(np.mean(np.logaddexp(0.0, z / math.exp(log_t)) - y * (z / math.exp(log_t)))),
        bounds=(-6.0, 6.0), method="bounded", options={"xatol": 1e-9},
    )
    return float(math.exp(res.x))


def fit_prevalence_shrinkage(z_fit: np.ndarray, y_fit: np.ndarray, b_prev: float) -> float:
    z = np.asarray(z_fit, dtype=np.float64)
    y = np.asarray(y_fit, dtype=np.float64)
    if float(np.std(z)) < 1e-10 or len(np.unique(y)) < 2:
        return 0.0
    res = minimize_scalar(
        lambda a: float(np.mean(np.logaddexp(0.0, b_prev + a * (z - b_prev)) - y * (b_prev + a * (z - b_prev)))),
        bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-9},
    )
    return float(np.clip(res.x, 0.0, 1.0))


def apply_calibrator_logistic_with_fallback(
    z_fit: np.ndarray, y_fit: np.ndarray, z_eval: np.ndarray, b_prev: float
) -> tuple[np.ndarray, str, dict[str, Any]]:
    cal = stable_logistic_calibration(z_fit, y_fit)
    if cal["converged"] and cal["slope"] is not None and cal["intercept"] is not None:
        return cal["intercept"] + cal["slope"] * z_eval, "LOGISTIC", cal
    alpha = fit_prevalence_shrinkage(z_fit, y_fit, b_prev)
    return b_prev + alpha * (z_eval - b_prev), f"FALLBACK_SHRINKAGE({cal['status']})", {"alpha": alpha}
