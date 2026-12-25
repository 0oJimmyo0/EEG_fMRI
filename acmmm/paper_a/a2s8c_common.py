"""A2-S8C shared constants, mathematically well-posed convex bilinear solvers, and helpers.

Version-matched official stack (python 3.11.4, numpy 2.4.2, scipy 1.17.0,
sklearn 1.8.0, torch 2.12.1):
  - SciPy minimize (L-BFGS-B / trust-ncg):
    https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.optimize.minimize.html
  - SciPy special logsumexp / softmax:
    https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.special.logsumexp.html
  - Ensemble KL / ambiguity decomposition (JMLR 2023):
    https://www.jmlr.org/papers/v24/23-0041.html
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
from scipy.special import logsumexp
from scipy.stats import t as tdist
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
START_HEAD = "a06869d91f0436fd47bd4ace5387f02cd44fc0b1"
FROZEN_PROTOCOL_HEAD = "1499d2d2a30fbd8d0c1bc63e9a904812808c7e1f"
BRANCH = "codex/acmmm-audit"

S8B_STAGE = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s8b"
)
STAGE_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s8c"
)
A2S5_PREP = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s5/prepared"
)

TASKS = ("enrico_sw", "har_ag", "mosi_lv", "mosi_la")
TASK_K = {"enrico_sw": 20, "har_ag": 6, "mosi_lv": 2, "mosi_la": 2}
TASK_CODE = {"enrico_sw": 1, "har_ag": 2, "mosi_lv": 3, "mosi_la": 3}
PRACTICAL_MARGINS = {"enrico_sw": 0.015, "har_ag": 0.010, "mosi_lv": 0.005, "mosi_la": 0.005}
BUDGET_PCTS = (25, 50, 100)
ORDERINGS = (0, 1, 2)
OUTER_FOLDS = 5
INNER_FOLDS = 3
INIT_SEEDS = (42, 1042, 2042)
DIM = 32
ALPHA = 0.05
PREV_SMOOTH_ALPHA = 1.0
PRIMARY_LAM_B = 1e-4
SENSITIVITY_LAM_B = (1e-6, 1e-4, 1e-2)
SCALE_AWARE_GRAD_TOL = 1e-6

TIED_LAM_GRID_15 = tuple(float(x) for x in np.logspace(-4, 3, 15))
EXT_SUM_LAM_GRID_17 = tuple(float(x) for x in np.logspace(-2, 6, 17))
SEP_LAM_ADD_GRID_8 = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
SEP_LAM_INT_GRID_10 = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)
NEURAL_HP_GRID = ((3e-3, 1e-4), (3e-3, 1e-2), (1e-3, 1e-4), (1e-3, 1e-2))


def build_sep_grid(*, include_inf: bool = False) -> list[tuple[float, float]]:
    """Build deterministic (lam_add, lam_int) grid including ALL 15 tied grid pairs."""
    pairs: set[tuple[float, float]] = set()
    for la in SEP_LAM_ADD_GRID_8:
        for li in SEP_LAM_INT_GRID_10:
            pairs.add((float(la), float(li)))
    for lam in TIED_LAM_GRID_15:
        pairs.add((float(lam), float(lam)))
    if include_inf:
        for la in SEP_LAM_ADD_GRID_8:
            pairs.add((float(la), float("inf")))
        for lam in TIED_LAM_GRID_15:
            pairs.add((float(lam), float("inf")))
    # Deterministic ordering: larger lam_int first (prefers simpler model on ties), then larger lam_add
    return sorted(pairs, key=lambda p: (p[0], 0 if math.isinf(p[1]) else 1, -p[1]))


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
    return Path(os.environ.get("A2S8C_STAGE", str(STAGE_DEFAULT)))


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
        x2 = z["vision" if task == "mosi_lv" else "audio"].astype(np.float64)
        return x1, x2, z["y"].astype(np.int64), z["groups"].astype(str)
    raise ValueError(f"Unknown task: {task}")


def preprocess_pair_train_only(
    X1_tr: np.ndarray, X2_tr: np.ndarray,
    X1_ev: np.ndarray, X2_ev: np.ndarray,
    dim: int = DIM,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    def _imp(A_tr: np.ndarray, A_ev: np.ndarray):
        med = np.nanmedian(A_tr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        return (
            np.where(np.isfinite(A_tr), A_tr, med[None, :]),
            np.where(np.isfinite(A_ev), A_ev, med[None, :]),
        )

    B1_tr, B1_ev = _imp(X1_tr, X1_ev)
    B2_tr, B2_ev = _imp(X2_tr, X2_ev)
    d_eff = int(min(dim, B1_tr.shape[0] - 1, B1_tr.shape[1], B2_tr.shape[0] - 1, B2_tr.shape[1]))
    assert d_eff == dim, f"Requested d={dim} exceeds d_eff={d_eff}"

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


def fit_convex_sep_reg(
    X_add: np.ndarray,
    X_int: np.ndarray | None,
    y: np.ndarray,
    K: int,
    *,
    lam_add: float,
    lam_int: float | None = None,
    lam_b: float = PRIMARY_LAM_B,
    loss_mode: str = "mean",
    grad_tol_norm: float = SCALE_AWARE_GRAD_TOL,
    use_svd: bool | None = None,
) -> dict[str, Any]:
    """Strictly convex float64 softmax logistic regression with regularized intercepts
    and optional separate additive vs interaction L2 penalties.

    Objective (mean-loss scale):
        mean_i CE(b + W_add x_add,i + W_int x_int,i, y_i)
        + 0.5 * lam_b * ||b||_2^2
        + 0.5 * lam_add * ||W_add||_F^2
        + 0.5 * lam_int * ||W_int||_F^2

    Exact gauge property:
        Because CE is shift-invariant and 0.5*lam_b*||b||_2^2 is strictly convex
        and minimized at sum_k b_k = 0, the global optimum is UNIQUE and FINITE
        even when one or more training classes are absent (count_k == 0)!

    When lam_int is None or math.isinf(lam_int) or X_int is None, solves the
    EXACT additive model (W_int = 0).

    For separate finite (lam_add, lam_int), exact scaled-feature reduction
        X_tilde = [X_add / sqrt(lam_add), X_int / sqrt(lam_int)]
    reduces the objective to isotropic penalty 0.5 * ||W_tilde||_F^2! That allows
    exact row-space SVD reduction even when lam_add != lam_int!
    """
    X_add = np.asarray(X_add, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    n, p_add = X_add.shape
    inv_n = 1.0 / float(n)
    la_m = float(lam_add) if loss_mode == "mean" else float(lam_add) * inv_n
    lb_m = float(lam_b) if loss_mode == "mean" else float(lam_b) * inv_n
    assert la_m > 0.0 and lb_m >= 0.0

    has_int = (X_int is not None) and (lam_int is not None) and (not math.isinf(float(lam_int)))
    if has_int:
        X_int = np.asarray(X_int, dtype=np.float64)
        p_int = X_int.shape[1]
        li_m = float(lam_int) if loss_mode == "mean" else float(lam_int) * inv_n
        assert li_m > 0.0
    else:
        p_int = 0
        li_m = float("inf")

    Y = np.zeros((n, K), dtype=np.float64)
    Y[np.arange(n), y] = 1.0
    counts = Y.sum(axis=0)
    p0 = (counts + 0.5) / (float(n) + 0.5 * K)
    b0 = np.log(p0) - np.mean(np.log(p0))

    # Build scaled feature matrix so penalty is isotropic 0.5 * ||W_s||_F^2
    sa = 1.0 / math.sqrt(la_m)
    if has_int:
        si = 1.0 / math.sqrt(li_m)
        Xs = np.column_stack([X_add * sa, X_int * si])
    else:
        Xs = X_add * sa
    ps = Xs.shape[1]

    if use_svd is None:
        do_svd = bool(ps > n + 20 and K >= 2)
    else:
        do_svd = bool(use_svd)

    if do_svd:
        U, s, Vt = np.linalg.svd(Xs, full_matrices=False)
        keep = s > 1e-12 * max(1.0, float(s[0]))
        Xr = U[:, keep] * s[keep][None, :]
        Vk = Vt[keep]
        pr = Xr.shape[1]
    else:
        Xr, Vk, pr = Xs, None, ps

    n_params = K * (1 + pr)

    def _fg(th: np.ndarray):
        B = th[:K]
        W = th[K:].reshape(K, pr)
        L = Xr @ W.T + B[None, :]
        lse = logsumexp(L, axis=1)
        P = np.exp(L - lse[:, None])
        bce = float(np.mean(lse - np.sum(Y * L, axis=1)))
        pen = 0.5 * lb_m * float(np.sum(B * B)) + 0.5 * float(np.sum(W * W))
        D = (P - Y) * inv_n
        gB = D.sum(axis=0) + lb_m * B
        gW = D.T @ Xr + W
        return bce + pen, np.concatenate([gB, gW.ravel()])

    def _hessp(th: np.ndarray, v: np.ndarray):
        B = th[:K]
        W = th[K:].reshape(K, pr)
        vB = v[:K]
        vW = v[K:].reshape(K, pr)
        L = Xr @ W.T + B[None, :]
        lse = logsumexp(L, axis=1)
        P = np.exp(L - lse[:, None])
        vL = Xr @ vW.T + vB[None, :]
        dot = np.sum(P * vL, axis=1, keepdims=True)
        HvL = P * (vL - dot) * inv_n
        hB = HvL.sum(axis=0) + lb_m * vB
        hW = HvL.T @ Xr + vW
        return np.concatenate([hB, hW.ravel()])

    th0 = np.zeros(n_params, dtype=np.float64)
    th0[:K] = b0
    solver = "lbfgsb"
    res = minimize(
        _fg, th0, jac=True, method="L-BFGS-B",
        options={"maxiter": 800, "maxcor": 20, "ftol": 1e-14, "gtol": 1e-8},
    )
    lv, gv = _fg(res.x)
    gn = float(np.max(np.abs(gv)))
    ok = bool(np.isfinite(lv) and gn <= grad_tol_norm)

    if not ok:
        solver = "lbfgsb_warm"
        res2 = minimize(
            _fg, res.x, jac=True, method="L-BFGS-B",
            options={"maxiter": 2500, "maxcor": 40, "ftol": 0.0, "gtol": 1e-9},
        )
        l2, g2 = _fg(res2.x)
        gn2 = float(np.max(np.abs(g2)))
        if np.isfinite(l2) and (l2 < lv or gn2 < gn):
            res, lv, gv, gn = res2, l2, g2, gn2
        ok = bool(np.isfinite(lv) and gn <= grad_tol_norm)

    if not ok:
        solver = "trust_ncg"
        res3 = minimize(
            _fg, res.x, jac=True, hessp=_hessp, method="trust-ncg",
            options={"maxiter": 100, "gtol": 1e-9},
        )
        l3, g3 = _fg(res3.x)
        gn3 = float(np.max(np.abs(g3)))
        if np.isfinite(l3) and (l3 < lv or gn3 < gn):
            res, lv, gv, gn = res3, l3, g3, gn3
        ok = bool(np.isfinite(lv) and gn <= grad_tol_norm)

    b_fit = res.x[:K].copy()
    if lb_m == 0.0:
        b_fit -= np.mean(b_fit)
    Wr = res.x[K:].reshape(K, pr)
    Ws = (Wr @ Vk) if (do_svd and Vk is not None) else Wr.copy()

    # Unscale back to original feature coordinates
    W_add = Ws[:, :p_add] * sa
    if has_int:
        W_int = Ws[:, p_add:] * si
        W_full = np.column_stack([W_add, W_int])
    else:
        W_int = np.zeros((K, 0), dtype=np.float64)
        W_full = W_add

    return {
        "b": b_fit,
        "W_add": W_add,
        "W_int": W_int,
        "W": W_full,
        "K": int(K),
        "lam_add": float(lam_add),
        "lam_int": float("inf") if not has_int else float(lam_int),
        "lam_b": float(lam_b),
        "loss_mode": loss_mode,
        "success": ok,
        "solver_used": solver,
        "used_svd": do_svd,
        "nit": int(res.nit),
        "obj_mean": float(lv),
        "max_grad_norm": gn,
        "b_sum": float(np.sum(b_fit)),
        "w_add_frob": float(np.linalg.norm(W_add)),
        "w_int_frob": float(np.linalg.norm(W_int)) if has_int else 0.0,
    }


def predict_cvx_logits(fit: dict[str, Any], X: np.ndarray) -> np.ndarray:
    W = fit["W"]
    L = X[:, :W.shape[1]] @ W.T + fit["b"][None, :]
    return L - np.mean(L, axis=1, keepdims=True)


def metrics_from_logits(logits: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None) -> dict[str, Any]:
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
        uniq_g = np.unique(groups)
        grp_nll = float(np.mean([float(np.mean(nll_vec[groups == g])) for g in uniq_g]))
        grp_brier = float(np.mean([float(np.mean(brier_vec[groups == g])) for g in uniq_g]))
    else:
        grp_nll, grp_brier = obs_nll, obs_brier

    recalls = [float(np.mean(pred[y == k] == k)) for k in range(K) if (y == k).any()]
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
    L = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    nll_vec = logsumexp(L, axis=1) - L[np.arange(y.size), y]
    return {str(g): float(np.mean(nll_vec[groups == g])) for g in np.unique(groups)}


def paired_group_ci(vals: np.ndarray, *, M: int, margin: float = 0.0, alpha: float = ALPHA) -> dict[str, Any]:
    """Paired Bonferroni Student-t CI over independent source groups."""
    v = np.asarray(vals, dtype=np.float64)
    n = int(v.size)
    mean = float(np.mean(v))
    sd = float(np.std(v, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 0 else 0.0
    t_crit = float(tdist.ppf(1.0 - alpha / (2.0 * max(1, int(M))), max(1, n - 1)))
    lo = mean - t_crit * se
    hi = mean + t_crit * se
    return {
        "n_groups": n,
        "M": int(M),
        "mean": mean,
        "se": se,
        "ci95_adj": [lo, hi],
        "stat_pos": bool(lo > 0.0),
        "stat_neg": bool(hi < 0.0),
        "prac_pos": bool(lo > margin),
        "prac_neg": bool(hi < -margin),
        "margin": float(margin),
    }


def ensemble_kl_decomp(init_logits_list: list[np.ndarray], y: np.ndarray) -> dict[str, Any]:
    """Verify exact JMLR 2023 ensemble KL / ambiguity decomposition per observation:

        J(z_1..S, y) = mean_s CE(z_s, y) - CE(mean_s z_s, y)
                     = mean_s KL(softmax(mean_s z_s) || softmax(z_s))

    Source: https://www.jmlr.org/papers/v24/23-0041.html
    """
    S = len(init_logits_list)
    Z = np.stack([np.asarray(L, dtype=np.float64) for L in init_logits_list], axis=0)  # (S, N, K)
    y = np.asarray(y, dtype=np.int64)
    N = y.size
    Z_bar = np.mean(Z, axis=0)  # (N, K)

    lse_bar = logsumexp(Z_bar, axis=1)
    log_p_bar = Z_bar - lse_bar[:, None]
    p_bar = np.exp(log_p_bar)
    ce_bar = lse_bar - Z_bar[np.arange(N), y]

    ce_ind = np.empty((S, N), dtype=np.float64)
    kl_ind = np.empty((S, N), dtype=np.float64)
    for s in range(S):
        lse_s = logsumexp(Z[s], axis=1)
        log_p_s = Z[s] - lse_s[:, None]
        ce_ind[s] = lse_s - Z[s, np.arange(N), y]
        kl_ind[s] = np.sum(p_bar * (log_p_bar - log_p_s), axis=1)

    J_ce = np.mean(ce_ind, axis=0) - ce_bar
    J_kl = np.mean(kl_ind, axis=0)
    max_id_err = float(np.max(np.abs(J_ce - J_kl)))
    min_j = float(np.min(J_kl))
    return {
        "J_ce_vec": J_ce,
        "J_kl_vec": J_kl,
        "mean_J_ce": float(np.mean(J_ce)),
        "mean_J_kl": float(np.mean(J_kl)),
        "max_identity_err": max_id_err,
        "min_J_per_obs": min_j,
        "mean_logit_norm": float(np.mean(np.linalg.norm(Z - Z_bar[None, :, :], axis=-1))),
    }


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
