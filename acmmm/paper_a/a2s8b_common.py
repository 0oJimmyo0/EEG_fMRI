"""A2-S8B shared constants, paths, exact binary/multiclass bilinear solvers, and helpers.

Version-matched official stack (python 3.11.4, numpy 2.4.2, scipy 1.17.0,
sklearn 1.8.0, torch 2.12.1):
  - SciPy minimize (L-BFGS-B / trust-ncg):
    https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.optimize.minimize.html
  - SciPy special logsumexp / expit / softmax:
    https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.special.logsumexp.html
  - MultiBench MultiplicativeInteractions2Modal (commit 49f9be22...):
    acmmm/paper_a/a2s6b_official_common_fusions.py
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
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
START_HEAD = "8b29443c90c8354129b66d07db217283c2513769"
BRANCH = "codex/acmmm-audit"

STAGE_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s8b"
)
A2S5_PREP = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s5/prepared"
)

TASKS = ("enrico_sw", "har_ag", "mosi_lv", "mosi_la")
TASK_K = {"enrico_sw": 20, "har_ag": 6, "mosi_lv": 2, "mosi_la": 2}
TASK_CODE = {"enrico_sw": 1, "har_ag": 2, "mosi_lv": 3, "mosi_la": 3}  # mosi_lv == mosi_la shared ordering!
PRACTICAL_MARGINS = {"enrico_sw": 0.015, "har_ag": 0.010, "mosi_lv": 0.005, "mosi_la": 0.005}
BUDGET_PCTS = (25, 50, 100)
ORDERINGS = (0, 1, 2)
OUTER_FOLDS = 5
INNER_FOLDS = 3
INIT_SEEDS = (42, 1042, 2042)
DIM = 32
ALPHA = 0.05
PREV_SMOOTH_ALPHA = 1.0  # Laplace smoothing for K-class PREV (handles absent rare classes)
SCALE_AWARE_GRAD_TOL = 1e-6

EXT_SUM_LAM_GRID = tuple(float(x) for x in np.logspace(-2, 6, 17))
MEAN_FULL_LAM_GRID = tuple(float(x) for x in np.logspace(-4, 3, 15))
NEURAL_HP_GRID = ((3e-3, 1e-4), (3e-3, 1e-2), (1e-3, 1e-4), (1e-3, 1e-2))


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


def stage() -> Path:
    return Path(os.environ.get("A2S8B_STAGE", str(STAGE_DEFAULT)))


def load_task_arrays(task: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load authorized exposed development arrays ONLY (never test/reserve!)."""
    if task == "enrico_sw":
        z = np.load(A2S5_PREP / "enrico_dev_features_private_v1.npz", allow_pickle=False)
        return (
            z["screenshot_features"].astype(np.float64),
            z["wireframe_features"].astype(np.float64),
            z["y"].astype(np.int64),
            z["group_names"].astype(str),
        )
    if task == "har_ag":
        z = np.load(A2S5_PREP / "har_dev_features_private_v1.npz", allow_pickle=False)
        return (
            z["accelerometer"].astype(np.float64),
            z["gyroscope"].astype(np.float64),
            z["y"].astype(np.int64),
            z["groups"].astype(str),
        )
    if task in ("mosi_lv", "mosi_la"):
        z = np.load(A2S5_PREP / "mosi_dev_features_private_v1.npz", allow_pickle=False)
        x1 = z["text"].astype(np.float64) if "text" in z.files else z["language"].astype(np.float64)
        k2 = ("vision" if task == "mosi_lv" else "audio")
        x2 = z[k2].astype(np.float64)
        return x1, x2, z["y"].astype(np.int64), z["groups"].astype(str)
    raise ValueError(f"Unknown task: {task}")


def preprocess_pair_train_only(
    X1_tr: np.ndarray, X2_tr: np.ndarray,
    X1_ev: np.ndarray, X2_ev: np.ndarray,
    dim: int = DIM,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Train-only median imputation -> PCA(d) -> train-only PC standardization (ddof=0, floor 1e-8)."""
    def _imp(A_tr: np.ndarray, A_ev: np.ndarray):
        med = np.nanmedian(A_tr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        B_tr = np.where(np.isfinite(A_tr), A_tr, med[None, :])
        B_ev = np.where(np.isfinite(A_ev), A_ev, med[None, :])
        return B_tr, B_ev

    B1_tr, B1_ev = _imp(X1_tr, X1_ev)
    B2_tr, B2_ev = _imp(X2_tr, X2_ev)
    d_eff = int(min(dim, B1_tr.shape[0] - 1, B1_tr.shape[1], B2_tr.shape[0] - 1, B2_tr.shape[1]))
    assert d_eff == dim, f"Requested d={dim} exceeds effective rank cap d_eff={d_eff}"

    p1 = PCA(n_components=dim, svd_solver="full").fit(B1_tr)
    p2 = PCA(n_components=dim, svd_solver="full").fit(B2_tr)
    Z1_tr, Z1_ev = p1.transform(B1_tr), p1.transform(B1_ev)
    Z2_tr, Z2_ev = p2.transform(B2_tr), p2.transform(B2_ev)
    s1 = np.maximum(np.std(Z1_tr, axis=0, ddof=0), 1e-8)
    s2 = np.maximum(np.std(Z2_tr, axis=0, ddof=0), 1e-8)
    Z1_tr, Z1_ev = Z1_tr / s1[None, :], Z1_ev / s1[None, :]
    Z2_tr, Z2_ev = Z2_tr / s2[None, :], Z2_ev / s2[None, :]
    meta = {
        "n_tr": int(X1_tr.shape[0]),
        "dim": int(dim),
        "pca1_sha": hashlib.sha256(np.ascontiguousarray(p1.components_).tobytes()).hexdigest(),
        "pca2_sha": hashlib.sha256(np.ascontiguousarray(p2.components_).tobytes()).hexdigest(),
    }
    return Z1_tr, Z2_tr, Z1_ev, Z2_ev, meta


def build_design(Z1: np.ndarray, Z2: np.ndarray, mode: str) -> np.ndarray:
    """Build feature design matrix for linear/bilinear convex logistic models."""
    if mode == "u1":
        return Z1
    if mode == "u2":
        return Z2
    if mode == "add":
        return np.column_stack([Z1, Z2])
    if mode == "bilinear":
        n, d1 = Z1.shape
        d2 = Z2.shape[1]
        X_int = (Z1[:, :, None] * Z2[:, None, :]).reshape(n, d1 * d2)
        return np.column_stack([Z1, Z2, X_int])
    raise ValueError(mode)


def fit_convex_logistic(
    X: np.ndarray, y: np.ndarray, K: int, *,
    lam: float, loss_mode: str = "mean",
    grad_tol_norm: float = SCALE_AWARE_GRAD_TOL,
) -> dict[str, Any]:
    """Exact float64 L2-regularized binary/multiclass logistic regression (mean-scale conditioning).

    For K >= 2 uses symmetric K-class softmax with L2 penalty on all slope weights
    (unpenalized intercepts). At optimality, sum_k W_k = 0 and sum_k b_k = 0
    automatically (exact class-centered softmax gauge!).

    Equivalent sum/mean scaling:
        loss_mode='sum' with lam_sum == n * lam_mean gives the EXACT same solution.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    n, p = X.shape
    inv_n = 1.0 / float(n)
    lam_m = float(lam) if loss_mode == "mean" else float(lam) * inv_n

    # One-hot targets over full 0..K-1 (handles absent rare classes cleanly!)
    Y = np.zeros((n, K), dtype=np.float64)
    Y[np.arange(n), y] = 1.0
    counts = Y.sum(axis=0)
    p0 = (counts + 0.5) / (float(n) + 0.5 * K)
    b0 = np.log(p0) - np.mean(np.log(p0))

    # Row-space SVD reduction when p > n + 20 (exact identical objective in r <= n dims!)
    use_svd = bool(p > n + 20 and K > 2)
    if use_svd:
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
        keep = s > 1e-12 * max(1.0, float(s[0]))
        Xr = U[:, keep] * s[keep][None, :]
        Vk = Vt[keep]
        pr = Xr.shape[1]
    else:
        Xr, Vk, pr = X, None, p

    n_params = K * (1 + pr)

    def _fg(th: np.ndarray):
        B = th[:K]
        W = th[K:].reshape(K, pr)
        L = Xr @ W.T + B[None, :]
        lse = logsumexp(L, axis=1)
        P = np.exp(L - lse[:, None])
        bce = float(np.mean(lse - np.sum(Y * L, axis=1)))
        pen = 0.5 * lam_m * float(np.sum(W * W))
        D = (P - Y) * inv_n
        gB = D.sum(axis=0)
        gW = D.T @ Xr + lam_m * W
        return bce + pen, np.concatenate([gB, gW.ravel()])

    th0 = np.zeros(n_params, dtype=np.float64)
    th0[:K] = b0
    solver = "lbfgsb"
    res = minimize(_fg, th0, jac=True, method="L-BFGS-B", options={"maxiter": 800, "maxcor": 20, "ftol": 1e-14, "gtol": 1e-8})
    lv, gv = _fg(res.x)
    gn = float(np.max(np.abs(gv)))
    ok = bool(np.isfinite(lv) and gn <= grad_tol_norm)

    if not ok:
        solver = "lbfgsb_warm"
        res2 = minimize(_fg, res.x, jac=True, method="L-BFGS-B", options={"maxiter": 2500, "maxcor": 40, "ftol": 0.0, "gtol": 1e-9})
        l2, g2 = _fg(res2.x)
        gn2 = float(np.max(np.abs(g2)))
        if np.isfinite(l2) and (l2 < lv or gn2 < gn):
            res, lv, gv, gn = res2, l2, g2, gn2
        ok = bool(np.isfinite(lv) and gn <= grad_tol_norm)

    b_fit = res.x[:K].copy()
    b_fit -= np.mean(b_fit)
    Wr = res.x[K:].reshape(K, pr)
    W_fit = (Wr @ Vk) if use_svd and Vk is not None else Wr.copy()
    return {
        "b": b_fit, "W": W_fit, "K": int(K),
        "lam": float(lam), "loss_mode": loss_mode,
        "success": ok, "solver_used": solver, "used_svd": use_svd,
        "nit": int(res.nit),
        "obj_mean": float(lv),
        "max_grad_norm": gn,
        "w_frob": float(np.linalg.norm(W_fit)),
    }


def predict_cvx_logits(fit: dict[str, Any], X: np.ndarray) -> np.ndarray:
    L = X @ fit["W"].T + fit["b"][None, :]
    return L - np.mean(L, axis=1, keepdims=True)


def metrics_from_logits(logits: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None) -> dict[str, Any]:
    """Compute observation-weighted AND group-balanced proper/discrimination metrics."""
    L = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    K = L.shape[1]
    lse = logsumexp(L, axis=1)
    nll_vec = lse - L[np.arange(y.size), y]
    P = np.exp(L - lse[:, None])
    Y = np.zeros_like(P)
    Y[np.arange(y.size), y] = 1.0
    brier_vec = np.sum((P - Y) ** 2, axis=1)
    pred = np.argmax(L, axis=1)

    obs_nll = float(np.mean(nll_vec))
    obs_brier = float(np.mean(brier_vec))
    if groups is not None:
        g_nlls = []
        g_briers = []
        uniq_g = np.unique(groups)
        for g in uniq_g:
            m = groups == g
            g_nlls.append(float(np.mean(nll_vec[m])))
            g_briers.append(float(np.mean(brier_vec[m])))
        grp_nll = float(np.mean(g_nlls))
        grp_brier = float(np.mean(g_briers))
    else:
        grp_nll, grp_brier = obs_nll, obs_brier

    # Balanced accuracy (over present classes) & macro-F1
    recalls = []
    for k in range(K):
        mk = y == k
        if mk.any():
            recalls.append(float(np.mean(pred[mk] == k)))
    bacc = float(np.mean(recalls)) if recalls else 0.0
    macro_f1 = float(f1_score(y, pred, average="macro", zero_division=0))

    auroc = None
    auprc = None
    if K == 2 and len(np.unique(y)) == 2:
        z = L[:, 1] - L[:, 0]
        auroc = float(roc_auc_score(y, z))
        auprc = float(average_precision_score(y, z))
    return {
        "group_nll": grp_nll,
        "obs_nll": obs_nll,
        "group_brier": grp_brier,
        "obs_brier": obs_brier,
        "balanced_accuracy": bacc,
        "macro_f1": macro_f1,
        "auroc": auroc,
        "auprc": auprc,
    }


def group_nll_by_group(logits: np.ndarray, y: np.ndarray, groups: np.ndarray) -> dict[str, float]:
    """Return exact per-group mean NLL dict (for paired group-level statistical inference)."""
    L = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    nll_vec = logsumexp(L, axis=1) - L[np.arange(y.size), y]
    out: dict[str, float] = {}
    for g in np.unique(groups):
        out[str(g)] = float(np.mean(nll_vec[groups == g]))
    return out


# ---------------------------------------------------------------------------
# Gate 3: Scalar multiclass temperature & prevalence-centered logit shrinkage
# ---------------------------------------------------------------------------

def fit_temp_multiclass(L_fit: np.ndarray, y_fit: np.ndarray) -> float:
    L = np.asarray(L_fit, dtype=np.float64)
    y = np.asarray(y_fit, dtype=np.int64)
    if float(np.std(L)) < 1e-10:
        return 1.0
    res = minimize_scalar(
        lambda log_t: float(np.mean(logsumexp(L / math.exp(log_t), axis=1) - (L / math.exp(log_t))[np.arange(y.size), y])),
        bounds=(-5.0, 5.0), method="bounded", options={"xatol": 1e-8},
    )
    return float(math.exp(res.x))


def fit_shrink_multiclass(L_fit: np.ndarray, y_fit: np.ndarray, b_prev: np.ndarray) -> float:
    L = np.asarray(L_fit, dtype=np.float64)
    y = np.asarray(y_fit, dtype=np.int64)
    bp = np.asarray(b_prev, dtype=np.float64)[None, :]
    if float(np.std(L - bp)) < 1e-10:
        return 0.0
    res = minimize_scalar(
        lambda a: float(np.mean(logsumexp(bp + a * (L - bp), axis=1) - (bp + a * (L - bp))[np.arange(y.size), y])),
        bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-8},
    )
    return float(np.clip(res.x, 0.0, 1.0))


def prev_logits_from_counts(y_tr: np.ndarray, K: int, alpha_s: float = PREV_SMOOTH_ALPHA) -> np.ndarray:
    cnt = np.bincount(np.asarray(y_tr, dtype=np.int64), minlength=K)[:K].astype(np.float64)
    p = (cnt + alpha_s) / (float(cnt.sum()) + alpha_s * K)
    lp = np.log(p)
    return lp - np.mean(lp)
