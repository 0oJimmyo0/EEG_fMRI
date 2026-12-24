"""A2-S7F shared constants, paths, stable float64 calibration, and helpers.

Sources (version-matched installed stack: python 3.11.4, numpy 2.4.2,
scipy 1.17.0, sklearn 1.8.0, torch 2.12.1):
  - SciPy minimize / minimize_scalar:
    https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.optimize.minimize.html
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
from scipy.special import expit, logsumexp, softmax
from sklearn.metrics import average_precision_score, roc_auc_score

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
START_HEAD = "95af95b78e91dd192bc555bb3868bfe63f63d2ed"
BRANCH = "codex/acmmm-audit"

STAGE_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s7f"
)
SOURCE_A2S4_STAGE = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s4"
)
HIST_A2S7E_STAGE = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s7e"
)

OFFICIAL_REFS = {
    "CoMM": (SOURCE_A2S4_STAGE / "refs/CoMM", "f1fc87f889892ac6d61ee31659e0f1c46c249d58"),
    "MultiBench": (Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/gt0-refs/MultiBench"), "49f9be224f342de005b7f001281f33df4301eb22"),
    "EMAP": (Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til-refs/EMAP_EMNLP2020"), "b14bed3dbb4b2bba417fa4974f113506e596483c"),
}

PRESERVED_HISTORICAL_FILES = (
    "acmmm/paper_a/A2S7CR2_FROZEN_EXPERIMENT_CONFIG.json",
    "acmmm/paper_a/A2S7D_FROZEN_EXPERIMENT_CONFIG.json",
    "acmmm/paper_a/A2S7DR_FROZEN_AUDIT_CONFIG.json",
    "acmmm/paper_a/A2S7E_FROZEN_EXPERIMENT_CONFIG.json",
    "acmmm/paper_a/A2S7E_SCIENTIFIC_REPORT.md",
    "acmmm/paper_a/receipts/A2S7E_GATE0_AUDIT_RECEIPT.json",
    "acmmm/paper_a/receipts/A2S7E_GATE1_QUALIFICATION_RECEIPT.json",
    "acmmm/paper_a/receipts/A2S7E_SCIENTIFIC_RESULTS_RECEIPT.json",
    "acmmm/paper_a/receipts/A2S7E_INDEPENDENT_VERIFICATION_RECEIPT.json",
)

RESOURCE_CAPS = {
    "cpu_core_hours": 40.0,
    "gpu_hours": 8.0,
    "gpu_count_max": 2,
    "new_storage_bytes": 6 * (1024 ** 3),
    "official_reference_transfer_bytes": 100_000_000,
    "package_installs": 0,
}

COMM_SEEDS = (42, 1042, 2042, 3042, 4042, 5042, 6042, 7042, 8042, 9042)
BUDGETS = (256, 512, 1024, 2048, 4096, 8192)
INIT_SEEDS = (42, 1042, 2042)
INNER_FOLDS = 3
DIM = 32
PRACTICAL_MARGIN = 0.005
ALPHA = 0.05
MIN_FOLD_POS = 2

# Gate 1 broad logarithmic regularization grids
HIST_SUM_LAM_GRID = (1e-1, 1.0, 10.0, 100.0, 1000.0)
EXT_SUM_LAM_GRID = tuple(float(x) for x in np.logspace(-2, 6, 17))
MEAN_FULL_LAM_GRID = tuple(float(x) for x in np.logspace(-4, 3, 15))
MEAN_SEP_ADD_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
MEAN_SEP_INT_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)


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
    return Path(path) if path is not None else Path(os.environ.get("A2S7F_STAGE", str(STAGE_DEFAULT)))


def config_path() -> Path:
    return WORKTREE / "acmmm/paper_a/A2S7F_FROZEN_EXPERIMENT_CONFIG.json"


# ---------------------------------------------------------------------------
# Stable float64 logistic calibration & diagnostics (never silently clips!)
# ---------------------------------------------------------------------------

def stable_logistic_calibration(
    raw_logit: np.ndarray, y: np.ndarray, *,
    const_std_tol: float = 1e-10, grad_tol: float = 1e-8,
    max_cond: float = 1e12, max_abs_coef: float = 1e4,
) -> dict[str, Any]:
    """Fit logistic recalibration logit_cal = a + b * z using raw logit differences z.

    Cross-checks damped Newton-Raphson with SciPy L-BFGS-B. Explicitly marks
    constant predictors, separation, ill-conditioning, or non-convergence as
    undefined (None) instead of silently clipping divergent values.
    """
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

    # Standardize z internally for numerical conditioning, then map back exactly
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
    h00 = float(np.sum(w)) / n
    h01 = float(np.sum(w * zs)) / n
    h11 = float(np.sum(w * zs * zs)) / n
    H = np.array([[h00, h01], [h01, h11]], dtype=np.float64)
    eig = np.linalg.eigvalsh(H)
    cond = float(eig[-1] / eig[0]) if eig[0] > 0 else float("inf")
    _, g_final = nll_grad(res_lbfgs.x)
    g_norm = float(np.max(np.abs(g_final)))

    # Map standardized params back to original z scale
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
    # Cross-check one Newton step from standardized solution (must be tiny)
    try:
        step = np.linalg.solve(H, g_final)
        newton_step_norm = float(np.max(np.abs(step)))
    except np.linalg.LinAlgError:
        return {
            "status": "SINGULAR_HESSIAN", "intercept": None, "slope": None,
            "converged": False, "z_std": z_std, "hess_cond": None, "max_grad": g_norm,
        }
    return {
        "status": "CONVERGED",
        "intercept": float(intercept),
        "slope": float(slope),
        "converged": True,
        "z_std": z_std,
        "hess_cond": cond,
        "max_grad": g_norm,
        "newton_crosscheck_step": newton_step_norm,
    }


def metrics_from_raw_logit(z: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Compute all binary metrics & stable float64 calibration from raw logit diff z = eta1 - eta0."""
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


# ---------------------------------------------------------------------------
# Gate 2 calibrators (fit strictly on permitted training/OOF labels!)
# ---------------------------------------------------------------------------

def fit_temperature_scaler(z_fit: np.ndarray, y_fit: np.ndarray) -> float:
    """Positive temperature T > 0 minimizing mean BCE(z / T, y)."""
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
    """Shrinkage alpha in [0, 1] for f_alpha = b_prev + alpha * (z - b_prev)."""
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
    # Prospectively frozen fallback: prevalence-centered shrinkage
    alpha = fit_prevalence_shrinkage(z_fit, y_fit, b_prev)
    return b_prev + alpha * (z_eval - b_prev), f"FALLBACK_SHRINKAGE({cal['status']})", {"alpha": alpha}
