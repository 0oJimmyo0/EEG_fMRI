"""CMST-0D independent replay: no production scoring imports.

Re-derives frozen parameters/data/operators/observed measurements/coefficients/
trust-region extrema/witnesses/certificates/small exhaustive support gaps/gates
from the committed protocol formulas using independent NumPy code. Reads only
private artifacts written by CMST-0C and writes a private replay receipt.

Protocol: acmmm/paper_b/cmst/CMST_0_PROTOCOL_FREEZE.md
"""

from __future__ import annotations

import ast
import hashlib
import json
import resource
import subprocess
import time
import traceback
from datetime import datetime, timezone
from itertools import combinations, product
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

# Frozen protocol constants (copied independently from the committed protocol text)
BASE_SEED = 20261221
PARAM_SEED = 20261222
SEEDS = tuple(range(30000, 30030))
SMALL_SEEDS = tuple(range(31000, 31008))
T = 8
R_LATENT = 6
D_VIEW = 12
N_GROUPS = 24
GROUP_SIZE = 4
N_OBS = N_GROUPS * GROUP_SIZE
N_TRAIN_OBS = 16 * GROUP_SIZE
N_TEST_OBS = 8 * GROUP_SIZE
RIDGE_LAMBDA = 1.0
GROUP_WEIGHT = 0.7
OBS_WEIGHT = 0.7
TASK_ALPHA = 1.5
SCENARIO_NAMES = ("informative_view1_better", "reversed_view2_better", "no_signal")
SCENARIO_SIGMAS = {
    "informative_view1_better": (0.30, 1.50),
    "reversed_view2_better": (1.50, 0.30),
    "no_signal": (0.90, 0.90),
}
BLOCK_SIZES = (1, 2, 4, 8)
CONDITIONS = ("full_train_partial_test", "partial_train_partial_test")

ALG_TOL = 1e-10
PARITY_TOL = 1e-7
CONSTRAINT_TOL = 1e-9
KKT_TOL = 1e-7
ENUM_TOL = 1e-9
CERT_EPS = 1e-9
SIGN_EPS = 1e-12
SVD_RCOND = 1e-10
CONSISTENCY_TOL = 1e-9
STD_FLOOR = 1e-12
REPLAY_OP_TOL = 1e-9
REPLAY_HIDDEN_DELTA_TOL = 1e-8

FROZEN_HASHES = {
    "L1": "1de214ff97a6c3f3e173a94699bae051845e3ecccb45428a7ec75fdd52f8c67e",
    "L2": "3253889666dfd3d2e9e42889373e008fa08688c45d0272e2fe751cdb955a34df",
    "B": "82edff2c3eaaa3644087d0fa712b14f1db67f11b06a2005093b42df7f0d5ee47",
    "bias": "9fdda94498e9b49c6bbeec11acce5d56a497f6303b172cc676122c87f054af7a",
}

WORKTREE = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = WORKTREE / "acmmm/paper_b/cmst/CMST_0_PROTOCOL_FREEZE.md"
PRIVATE_ROOT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmst0"
)
FREEZE_RECEIPT = PRIVATE_ROOT / "cmst0_freeze_receipt_v1.json"
RESULTS_JSON = PRIVATE_ROOT / "cmst0_private_results_v1.json"
PUBLIC_SUMMARY = PRIVATE_ROOT / "cmst0_public_summary_v1.json"
RESOURCE_RECEIPT = PRIVATE_ROOT / "cmst0_resource_receipt_v1.json"
OBSERVED_NPZ = PRIVATE_ROOT / "cmst0_private_arrays_v1.npz"
REPLAY_RECEIPT = PRIVATE_ROOT / "cmst0_replay_receipt_v1.json"
STORAGE_CAP_BYTES = 500_000_000
CPU_CORE_HOURS_CAP = 2.0

METHOD_KEYS = (
    "minimum_norm_completion_ranking",
    "conservative_direct_contrast_bound",
    "separate_individual_energy_ball_bounds",
    "dense_joint_trust_region",
    "lowrank_joint_trust_region",
)
DETERMINISTIC_METHODS = (
    "conservative_direct_contrast_bound",
    "separate_individual_energy_ball_bounds",
    "dense_joint_trust_region",
    "lowrank_joint_trust_region",
)


class ReplayError(RuntimeError):
    """Fail-closed replay consistency error."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def array_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(arr, dtype=np.float64)).tobytes()).hexdigest()


def generate_parameters() -> dict[str, Any]:
    rng = np.random.default_rng(PARAM_SEED)
    raw1 = rng.standard_normal((D_VIEW, R_LATENT))
    Q1, _ = np.linalg.qr(raw1)
    L1 = np.asarray(Q1[:, :R_LATENT], dtype=np.float64)
    raw2 = rng.standard_normal((D_VIEW, R_LATENT))
    Q2, _ = np.linalg.qr(raw2)
    L2 = np.asarray(Q2[:, :R_LATENT], dtype=np.float64)
    rawB = rng.standard_normal((T, R_LATENT))
    B = np.asarray(rawB / np.linalg.norm(rawB, axis=1, keepdims=True), dtype=np.float64)
    bias = np.asarray(0.2 * rng.standard_normal(T), dtype=np.float64)
    hashes = {
        "L1": array_sha256(L1),
        "L2": array_sha256(L2),
        "B": array_sha256(B),
        "bias": array_sha256(bias),
    }
    return {"L1": L1, "L2": L2, "B": B, "bias": bias, "sha256": hashes}


def generate_base(seed: int) -> dict[str, np.ndarray]:
    def stream(code: int) -> np.random.Generator:
        return np.random.default_rng([BASE_SEED, int(seed), int(code)])

    U_g = stream(10).standard_normal((N_GROUPS, R_LATENT)).astype(np.float64)
    E_obs = stream(11).standard_normal((N_OBS, R_LATENT)).astype(np.float64)
    U_y = stream(12).random((N_OBS, T)).astype(np.float64)
    E_v1 = stream(13).standard_normal((N_OBS, D_VIEW)).astype(np.float64)
    E_v2 = stream(14).standard_normal((N_OBS, D_VIEW)).astype(np.float64)
    gidx = np.repeat(np.arange(N_GROUPS, dtype=np.int64), GROUP_SIZE)
    G = GROUP_WEIGHT * U_g[gidx] + OBS_WEIGHT * E_obs
    return {"U_g": U_g, "E_obs": E_obs, "U_y": U_y, "E_v1": E_v1, "E_v2": E_v2, "G": G}


def generate_views(
    base: Mapping[str, np.ndarray], scenario: str, params: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    s1, s2 = SCENARIO_SIGMAS[scenario]
    G = np.asarray(base["G"], dtype=np.float64)
    X1 = G @ np.asarray(params["L1"]).T + s1 * np.asarray(base["E_v1"], dtype=np.float64)
    X2 = G @ np.asarray(params["L2"]).T + s2 * np.asarray(base["E_v2"], dtype=np.float64)
    return np.asarray(X1, dtype=np.float64), np.asarray(X2, dtype=np.float64)


def generate_hidden_labels(
    base: Mapping[str, np.ndarray], scenario: str, params: Mapping[str, Any]
) -> np.ndarray:
    U_y = np.asarray(base["U_y"], dtype=np.float64)
    if scenario == "no_signal":
        return (U_y < 0.5).astype(np.float64)
    G = np.asarray(base["G"], dtype=np.float64)
    logits = TASK_ALPHA * (G @ np.asarray(params["B"]).T) + np.asarray(params["bias"])[None, :]
    probs = 1.0 / (1.0 + np.exp(-logits))
    return (U_y < probs).astype(np.float64)


def independent_ridge_H(X_train_raw: np.ndarray, X_test_raw: np.ndarray) -> np.ndarray:
    """Independent explicit centered ridge mapping train labels -> test predictions."""
    Xtr = np.asarray(X_train_raw, dtype=np.float64)
    Xte = np.asarray(X_test_raw, dtype=np.float64)
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0, ddof=0)
    sd = np.where(sd < STD_FLOOR, 1.0, sd)
    Ztr = (Xtr - mu) / sd
    Zte = (Xte - mu) / sd
    col_mean = Ztr.mean(axis=0)
    A = Ztr - col_mean
    B = Zte - col_mean
    n_tr = A.shape[0]
    n_te = B.shape[0]
    P = np.eye(n_tr, dtype=np.float64) - np.ones((n_tr, n_tr), dtype=np.float64) / float(n_tr)
    Gram = A.T @ A + float(RIDGE_LAMBDA) * np.eye(A.shape[1], dtype=np.float64)
    G = np.linalg.solve(Gram, A.T @ P)
    H = np.ones((n_te, n_tr), dtype=np.float64) / float(n_tr) + B @ G
    if float(np.max(np.abs(H @ np.ones(n_tr) - np.ones(n_te)))) > 1e-8:
        raise ReplayError("independent H failed affine row-sum invariant")
    return np.asarray(H, dtype=np.float64)


def measurement_matrix(
    n_train_obs: int,
    n_test_obs: int,
    target_len: int,
    block_size: int,
    condition: str,
) -> tuple[np.ndarray, list[int]]:
    if target_len % block_size != 0:
        raise ValueError("block size must divide target length")
    if condition not in CONDITIONS:
        raise ValueError("unknown condition")
    n_total = n_train_obs + n_test_obs
    n_labels = n_total * target_len
    rows: list[np.ndarray] = []
    sizes: list[int] = []

    def add_identity_entry(obs: int, t: int) -> None:
        row = np.zeros(n_labels, dtype=np.float64)
        row[obs * target_len + t] = 1.0
        rows.append(row)
        sizes.append(1)

    def add_block_mean(obs: int, start: int, b: int) -> None:
        row = np.zeros(n_labels, dtype=np.float64)
        idx = np.arange(obs * target_len + start, obs * target_len + start + b, dtype=np.int64)
        row[idx] = 1.0 / float(b)
        rows.append(row)
        sizes.append(int(b))

    if condition == "full_train_partial_test":
        for obs in range(n_train_obs):
            for t in range(target_len):
                add_identity_entry(obs, t)
        for obs in range(n_train_obs, n_total):
            for start in range(0, target_len, block_size):
                add_block_mean(obs, start, block_size)
    else:
        for obs in range(n_total):
            for start in range(0, target_len, block_size):
                add_block_mean(obs, start, block_size)
    A = np.vstack(rows).astype(np.float64)
    return A, sizes


def block_radius_squared(b: int, mean: float) -> float:
    if b <= 0:
        raise ValueError("block size must be positive")
    if mean < -1e-9 or mean > 1.0 + 1e-9:
        raise ValueError("block mean outside [0,1]")
    m = min(1.0, max(0.0, float(mean)))
    s = float(b) * m
    near = int(round(s))
    if abs(s - float(near)) <= 1e-10:
        k = min(max(near, 0), int(b))
        frac = 0.0
    else:
        k = int(np.floor(s))
        k = min(max(k, 0), int(b))
        frac = min(1.0, max(0.0, s - float(k)))
    rho2 = float(k) + frac * frac - float(b) * m * m
    if rho2 < 0.0 and rho2 > -1e-9:
        rho2 = 0.0
    return max(0.0, rho2)


def support_radius(sizes: Sequence[int], means: Sequence[float]) -> float:
    if len(sizes) != len(means):
        raise ValueError("sizes/means length mismatch")
    val = sum(block_radius_squared(int(b), float(m)) for b, m in zip(sizes, means))
    return float(np.sqrt(max(0.0, val)))


def parameterize_partial(A: np.ndarray, c: np.ndarray) -> dict[str, Any]:
    """Independent SVD min-norm completion a and orthonormal nullspace N with fail-closed checks."""
    A = np.asarray(A, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    m, n = A.shape
    if c.shape != (m,):
        raise ValueError("measurement vector length mismatch")
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(c))):
        raise ValueError("non-finite measurement data")
    if m == 0:
        if float(np.linalg.norm(c)) > CONSISTENCY_TOL:
            raise ReplayError("inconsistent empty measurement system")
        return {
            "a": np.zeros(n), "N": np.eye(n), "rank": 0, "null_dim": n,
            "singular_values": np.zeros(0), "residual": 0.0,
        }
    U, s, Vt = np.linalg.svd(A, full_matrices=True)
    rank = 0 if s.size == 0 or s[0] == 0.0 else int(np.sum(s > SVD_RCOND * s[0]))
    if rank:
        a = Vt[:rank, :].T @ ((U[:, :rank].T @ c) / s[:rank])
    else:
        a = np.zeros(n, dtype=np.float64)
    N = np.asarray(Vt[rank:, :].T, dtype=np.float64)
    if N.shape[1] > 0:
        if float(np.max(np.abs(N.T @ N - np.eye(N.shape[1])))) > 1e-9:
            raise ReplayError("nullspace N not orthonormal")
        if float(np.max(np.abs(N.T @ a))) > 1e-8:
            a = a - N @ (N.T @ a)
    resid = float(np.linalg.norm(A @ a - c))
    scale = max(1.0, float(np.linalg.norm(c)))
    if resid > CONSISTENCY_TOL * scale:
        raise ReplayError(f"inconsistent measurement residual {resid}")
    if N.shape[1] > 0:
        an_max = float(np.max(np.abs(A @ N)))
        if an_max > max(CONSISTENCY_TOL, 1e-9) * max(1.0, float(np.max(np.abs(A)))):
            raise ReplayError(f"nullspace validation failed: max|AN|={an_max}")
    return {
        "a": np.asarray(a, dtype=np.float64), "N": N, "rank": rank,
        "null_dim": int(N.shape[1]), "singular_values": s, "residual": resid,
    }


def coeff_dense(
    H1: np.ndarray, H2: np.ndarray, A: np.ndarray, c: np.ndarray, target_len: int,
    par: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Literal dense extended L_j formation and coefficient extraction."""
    H1 = np.asarray(H1, dtype=np.float64)
    H2 = np.asarray(H2, dtype=np.float64)
    n_tr, n_te = H1.shape[1], H1.shape[0]
    if par is None:
        par = parameterize_partial(A, c)
    a, N = par["a"], par["N"]
    eye_te = np.eye(n_te, dtype=np.float64)
    L1_obs = np.hstack([-H1, eye_te])
    L2_obs = np.hstack([-H2, eye_te])
    eye_t = np.eye(target_len, dtype=np.float64)
    L1 = np.kron(L1_obs, eye_t)
    L2 = np.kron(L2_obs, eye_t)
    Gap = L1.T @ L1 - L2.T @ L2
    Gap = 0.5 * (Gap + Gap.T)
    denom = float(n_te * target_len)
    c0 = float(a @ (Gap @ a) / denom)
    b = np.asarray(N.T @ (Gap @ a) / denom, dtype=np.float64)
    M = np.asarray(N.T @ (Gap @ N) / denom, dtype=np.float64)
    M = 0.5 * (M + M.T)
    return {"c0": c0, "b": b, "M": M, "denom": denom, "a": a, "N": N, "par": par}


def coeff_lowrank(
    H1: np.ndarray, H2: np.ndarray, A: np.ndarray, c: np.ndarray, target_len: int,
    par: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Independent test-test-cancellation low-rank coefficient construction (per-target loops)."""
    H1 = np.asarray(H1, dtype=np.float64)
    H2 = np.asarray(H2, dtype=np.float64)
    n_tr, n_te = H1.shape[1], H1.shape[0]
    if par is None:
        par = parameterize_partial(A, c)
    a, N = par["a"], par["N"]
    d = N.shape[1]
    denom = float(n_te * target_len)
    a_tr = a[: n_tr * target_len].reshape(n_tr, target_len)
    a_te = a[n_tr * target_len :].reshape(n_te, target_len)
    N_tr = N[: n_tr * target_len, :].reshape(n_tr, target_len, d)
    N_te = N[n_tr * target_len :, :].reshape(n_te, target_len, d)
    D = H2 - H1
    S = H1 + H2
    L_trtr = -0.5 * (D.T @ S + S.T @ D)
    DtS_plus_StD = D.T @ S + S.T @ D
    c0_acc = 0.0
    b_acc = np.zeros(d, dtype=np.float64)
    M_acc = np.zeros((d, d), dtype=np.float64)
    for t in range(target_len):
        ytr = a_tr[:, t]
        yte = a_te[:, t]
        Dtr = D @ ytr
        Str = S @ ytr
        c0_acc += float(Dtr @ (2.0 * yte - Str))
        g_tr = 2.0 * (D.T @ yte) - DtS_plus_StD @ ytr
        g_te = 2.0 * Dtr
        Ntr_t = N_tr[:, t, :]
        Nte_t = N_te[:, t, :]
        b_acc += Ntr_t.T @ g_tr + Nte_t.T @ g_te
        M_acc += (
            Ntr_t.T @ (L_trtr @ Ntr_t)
            + Ntr_t.T @ (D.T @ Nte_t)
            + Nte_t.T @ (D @ Ntr_t)
        )
    c0 = c0_acc / denom
    b = b_acc / (2.0 * denom)
    M = M_acc / denom
    M = 0.5 * (M + M.T)
    return {"c0": c0, "b": b, "M": M, "denom": denom, "a": a, "N": N, "par": par}


def coeff_risk(
    H: np.ndarray, A: np.ndarray, c: np.ndarray, target_len: int,
    par: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Coefficients of R_j(y)=||L_j y||^2/denom by explicit L_j action."""
    H = np.asarray(H, dtype=np.float64)
    n_tr, n_te = H.shape[1], H.shape[0]
    if par is None:
        par = parameterize_partial(A, c)
    a, N = par["a"], par["N"]
    L_obs = np.hstack([-H, np.eye(n_te, dtype=np.float64)])
    L_ext = np.kron(L_obs, np.eye(target_len, dtype=np.float64))
    denom = float(n_te * target_len)
    La = L_ext @ a
    LN = L_ext @ N
    c0 = float(La @ La / denom)
    b = np.asarray(LN.T @ La / denom, dtype=np.float64)
    M = np.asarray(LN.T @ LN / denom, dtype=np.float64)
    M = 0.5 * (M + M.T)
    return {"c0": c0, "b": b, "M": M, "denom": denom, "a": a, "N": N, "par": par}


def direct_bound(coeffs: Mapping[str, Any], radius: float) -> tuple[float, float, dict[str, float]]:
    c0 = float(coeffs["c0"])
    b = np.asarray(coeffs["b"], dtype=np.float64)
    M = np.asarray(coeffs["M"], dtype=np.float64)
    nb = float(np.linalg.norm(b, 2))
    if M.size:
        spec = float(np.max(np.abs(np.linalg.eigvalsh(0.5 * (M + M.T)))))
    else:
        spec = 0.0
    rad = float(2.0 * nb * radius + spec * radius * radius)
    return c0 - rad, c0 + rad, {"error_radius": rad, "norm_b": nb, "spectral_norm_M": spec}


def _secular_root_tau(s: np.ndarray, h: np.ndarray, r: float) -> float:
    """Solve ||h/(s+tau)||_2 = r with tau>0, s>=0, norm decreasing in tau."""
    def norm_x(tau: float) -> float:
        return float(np.linalg.norm(h / (s + tau)))

    hi = max(1.0, float(r))
    while norm_x(hi) > r:
        hi *= 2.0
        if hi > 1e200:
            raise ReplayError("secular bracketing failed")
    lo = 0.0
    for _ in range(140):
        mid = 0.5 * (lo + hi)
        if norm_x(mid) > r:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-15 * max(1.0, hi):
            break
    tau = 0.5 * (lo + hi)
    for _ in range(5):
        denom = s + tau
        x = -h / denom
        val = float(x @ x - r * r)
        deriv = float(-2.0 * np.sum((h * h) / (denom ** 3)))
        if deriv == 0.0:
            break
        step = val / deriv
        new_tau = tau - step
        if new_tau <= 0.0:
            break
        tau = new_tau
        if abs(val) <= 1e-14 * max(1.0, r * r):
            break
    return float(max(tau, 0.0))


def trust_region_min_independent(M: np.ndarray, g: np.ndarray, r: float) -> dict[str, Any]:
    """Independent exact global minimization of x^T M x + 2 g^T x over ||x||<=r."""
    M = np.asarray(M, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    r = float(r)
    if M.ndim != 2 or M.shape[0] != M.shape[1] or g.shape != (M.shape[0],):
        raise ValueError("trust-region dimension mismatch")
    if r < 0.0 or not np.isfinite(r) or not np.all(np.isfinite(M)) or not np.all(np.isfinite(g)):
        raise ValueError("invalid trust-region input")
    d = M.shape[0]
    M_sym = 0.5 * (M + M.T)
    if d == 0:
        return {
            "w": np.zeros(0), "value": 0.0, "mu": 0.0, "interior": True, "hard_case": False,
            "norm": 0.0, "stationarity_residual": 0.0, "dual_min_eig": 0.0,
            "complementarity": 0.0, "primal_feasible": True, "dual_feasible": True,
            "stationarity_applicable": False, "r_zero": True, "kkt_pass": True,
        }
    if r == 0.0:
        w = np.zeros(d, dtype=np.float64)
        min_eig = float(np.linalg.eigvalsh(M_sym)[0])
        station = float(np.max(np.abs(g)))
        # Singleton feasible set {0}: witness w=0 is exact by definition; standard
        # KKT stationarity is degenerate at radius zero, so primal/witness-exactness governs.
        return {
            "w": w, "value": 0.0, "mu": 0.0, "interior": True, "hard_case": False,
            "norm": 0.0, "stationarity_residual": station, "dual_min_eig": min_eig,
            "complementarity": 0.0, "primal_feasible": True, "dual_feasible": True,
            "stationarity_applicable": False, "r_zero": True, "kkt_pass": True,
        }
    vals, Q = np.linalg.eigh(M_sym)
    h = Q.T @ g
    scale = max(
        1.0,
        float(np.max(np.abs(vals))),
        float(np.linalg.norm(h, 2)),
    )
    eig_tol = 1e-11 * scale
    h_tol = 1e-12 * scale
    r_tol = 1e-12 * max(1.0, r)
    vmin = float(vals[0])

    def finish(y_rot: np.ndarray, mu: float, interior: bool, hard: bool) -> dict[str, Any]:
        w = Q @ y_rot
        norm = float(np.linalg.norm(w))
        value = float(w @ (M_sym @ w) + 2.0 * np.dot(g, w))
        shifted = 0.5 * (M_sym + M_sym.T) + float(mu) * np.eye(d, dtype=np.float64)
        resid = float(np.max(np.abs(shifted @ w + g)))
        dual_min_eig = float(np.linalg.eigvalsh(shifted)[0])
        comp = float(abs(float(mu) * (r - norm)))
        kkt_scale = max(1.0, float(np.linalg.norm(M_sym, ord="fro")), float(np.linalg.norm(g, 2)))
        primal_ok = bool(norm <= r + 1e-7 * max(1.0, r))
        stat_ok = bool(resid <= KKT_TOL * kkt_scale)
        dual_ok = bool(dual_min_eig >= -KKT_TOL)
        comp_ok = bool(comp <= KKT_TOL * max(1.0, r))
        return {
            "w": w,
            "value": value,
            "mu": float(mu),
            "interior": bool(interior),
            "hard_case": bool(hard),
            "norm": norm,
            "stationarity_residual": resid,
            "dual_min_eig": dual_min_eig,
            "complementarity": comp,
            "primal_feasible": primal_ok,
            "dual_feasible": dual_ok,
            "stationarity_applicable": True,
            "r_zero": False,
            "kkt_pass": bool(primal_ok and stat_ok and dual_ok and comp_ok),
            "kkt_scale": kkt_scale,
        }

    if vmin >= -eig_tol:
        s = np.maximum(vals, 0.0)
        zero_mask = s <= eig_tol
        pos_mask = s > eig_tol
        if not np.any(zero_mask & (np.abs(h) > h_tol)):
            y0 = np.zeros(d, dtype=np.float64)
            if np.any(pos_mask):
                y0[pos_mask] = -h[pos_mask] / s[pos_mask]
            if float(np.linalg.norm(y0)) <= r + r_tol:
                return finish(y0, 0.0, True, False)
        tau = _secular_root_tau(s, h, r)
        y = -h / (s + tau)
        return finish(y, tau, False, False)

    mu_low = -vmin
    s = np.maximum(vals - vmin, 0.0)
    min_mask = s <= eig_tol
    nonmin = ~min_mask
    y_nonmin = np.zeros(d, dtype=np.float64)
    if np.any(nonmin):
        y_nonmin[nonmin] = -h[nonmin] / s[nonmin]
    norm0 = float(np.linalg.norm(y_nonmin))
    h_min = np.abs(h[min_mask]) if np.any(min_mask) else np.zeros(0)
    if (not np.any(h_min > h_tol)):
        if norm0 <= r + r_tol:
            y = y_nonmin.copy()
            rem = max(0.0, r * r - norm0 * norm0)
            if rem > 0.0:
                idx = int(np.flatnonzero(min_mask)[0])
                y[idx] += np.sqrt(rem)
            return finish(y, mu_low, False, True)
        tau = _secular_root_tau(s, h, r)
        y = -h / (s + tau)
        return finish(y, mu_low + tau, False, False)
    tau = _secular_root_tau(s, h, r)
    y = -h / (s + tau)
    return finish(y, mu_low + tau, False, False)


def quadratic_extrema_independent(
    M: np.ndarray, b: np.ndarray, c0: float, r: float
) -> dict[str, Any]:
    M = np.asarray(M, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    min_sol = trust_region_min_independent(M, b, r)
    max_neg_sol = trust_region_min_independent(-M, -b, r)
    w_min = min_sol["w"]
    w_max = max_neg_sol["w"]
    d = b.shape[0]
    if d == 0:
        min_wit = float(c0)
        max_wit = float(c0)
    else:
        min_wit = float(c0 + 2.0 * np.dot(b, w_min) + w_min @ (0.5 * (M + M.T) @ w_min))
        max_wit = float(c0 + 2.0 * np.dot(b, w_max) + w_max @ (0.5 * (M + M.T) @ w_max))
    min_state_ok = bool(abs(min_sol["value"] - (min_wit - c0)) <= PARITY_TOL * max(1.0, abs(min_wit), abs(c0)))
    max_state_ok = bool(abs((-max_neg_sol["value"]) - (max_wit - c0)) <= PARITY_TOL * max(1.0, abs(max_wit), abs(c0)))
    return {
        "min": min_wit,
        "max": max_wit,
        "w_min": w_min,
        "w_max": w_max,
        "min_solver": min_sol,
        "max_solver": max_neg_sol,
        "min_witness_objective": min_wit,
        "max_witness_objective": max_wit,
        "kkt_pass": bool(min_sol["kkt_pass"] and max_neg_sol["kkt_pass"] and min_state_ok and max_state_ok),
        "witness_state_ok": bool(min_state_ok and max_state_ok),
    }


def certificate_from_interval_independent(L: float, U: float) -> int:
    if U < L - 1e-7:
        raise ValueError("invalid interval")
    if L > CERT_EPS:
        return 1
    if U < -CERT_EPS:
        return -1
    return 0


def solve_deterministic(
    H1: np.ndarray,
    H2: np.ndarray,
    A: np.ndarray,
    c: np.ndarray,
    target_len: int,
    radius: float,
) -> dict[str, Any]:
    """Compute all four deterministic outer bounds independently."""
    par = parameterize_partial(A, c)
    dco = coeff_dense(H1, H2, A, c, target_len, par=par)
    lco = coeff_lowrank(H1, H2, A, c, target_len, par=par)
    parity = {
        "c0": abs(float(dco["c0"] - lco["c0"])),
        "b_max_abs": float(np.max(np.abs(dco["b"] - lco["b"]))) if dco["b"].size else 0.0,
        "M_max_abs": float(np.max(np.abs(dco["M"] - lco["M"]))) if dco["M"].size else 0.0,
        "b_norm": abs(float(np.linalg.norm(dco["b"]) - np.linalg.norm(lco["b"]))),
        "M_fro": abs(float(np.linalg.norm(dco["M"], ord="fro") - np.linalg.norm(lco["M"], ord="fro"))),
    }
    ext_d = quadratic_extrema_independent(dco["M"], dco["b"], dco["c0"], radius)
    ext_l = quadratic_extrema_independent(lco["M"], lco["b"], lco["c0"], radius)
    Ld, Ud, direct_meta = direct_bound(lco, radius)
    r1 = coeff_risk(H1, A, c, target_len, par=par)
    r2 = coeff_risk(H2, A, c, target_len, par=par)
    e1 = quadratic_extrema_independent(r1["M"], r1["b"], r1["c0"], radius)
    e2 = quadratic_extrema_independent(r2["M"], r2["b"], r2["c0"], radius)
    sep_min = float(e1["min"] - e2["max"])
    sep_max = float(e1["max"] - e2["min"])
    intervals = {
        "dense_joint_trust_region": (float(ext_d["min"]), float(ext_d["max"])),
        "lowrank_joint_trust_region": (float(ext_l["min"]), float(ext_l["max"])),
        "conservative_direct_contrast_bound": (float(Ld), float(Ud)),
        "separate_individual_energy_ball_bounds": (sep_min, sep_max),
    }
    certs = {m: certificate_from_interval_independent(L, U) for m, (L, U) in intervals.items()}
    kkt = {
        "dense_joint_trust_region": bool(ext_d["kkt_pass"]),
        "lowrank_joint_trust_region": bool(ext_l["kkt_pass"]),
        "separate_individual_energy_ball_bounds": bool(e1["kkt_pass"] and e2["kkt_pass"]),
    }
    kkt["all_pass"] = bool(all(kkt.values()))
    return {
        "par": par,
        "dense_coeffs": dco,
        "lowrank_coeffs": lco,
        "dense_extrema": ext_d,
        "lowrank_extrema": ext_l,
        "direct_meta": direct_meta,
        "risk1_extrema": e1,
        "risk2_extrema": e2,
        "intervals": intervals,
        "certificates": certs,
        "coeff_parity": parity,
        "kkt": kkt,
        "minnorm_point_estimate": float(dco["c0"]),
        "coeff_norms": {
            "dense": {
                "b_norm": float(np.linalg.norm(dco["b"])),
                "M_fro": float(np.linalg.norm(dco["M"], ord="fro")),
                "c0_abs": abs(float(dco["c0"])),
            },
            "lowrank": {
                "b_norm": float(np.linalg.norm(lco["b"])),
                "M_fro": float(np.linalg.norm(lco["M"], ord="fro")),
                "c0_abs": abs(float(lco["c0"])),
            },
        },
    }


def full_label_delta_independent(
    H1: np.ndarray, H2: np.ndarray, Y_train: np.ndarray, Y_test: np.ndarray
) -> float:
    Ytr = np.asarray(Y_train, dtype=np.float64)
    Yte = np.asarray(Y_test, dtype=np.float64)
    if Ytr.ndim == 1:
        Ytr = Ytr[:, None]
    if Yte.ndim == 1:
        Yte = Yte[:, None]
    denom = float(Yte.shape[0] * Yte.shape[1])
    r1 = float(np.sum((Yte - H1 @ Ytr) ** 2) / denom)
    r2 = float(np.sum((Yte - H2 @ Ytr) ** 2) / denom)
    return r1 - r2


def delta_for_stacked_labels(
    H1: np.ndarray, H2: np.ndarray, n_train_obs: int, target_len: int, Z: np.ndarray
) -> np.ndarray:
    Z = np.asarray(Z, dtype=np.float64)
    if Z.ndim == 1:
        Z = Z[None, :]
    n_te = H1.shape[0]
    Ytr = Z[:, : n_train_obs * target_len].reshape(Z.shape[0], n_train_obs, target_len)
    Yte = Z[:, n_train_obs * target_len :].reshape(Z.shape[0], n_te, target_len)
    denom = float(n_te * target_len)
    P1 = np.einsum("ij,mjt->mit", H1, Ytr)
    P2 = np.einsum("ij,mjt->mit", H2, Ytr)
    r1 = np.sum((Yte - P1) ** 2, axis=(1, 2)) / denom
    r2 = np.sum((Yte - P2) ** 2, axis=(1, 2)) / denom
    return r1 - r2


def enumerate_binary_independent(
    A: np.ndarray, c: np.ndarray, n_labels: int, max_completions: int = 200000
) -> np.ndarray:
    """Independent exhaustive binary enumeration for disjoint normalized block rows."""
    A = np.asarray(A, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    m, n = A.shape
    if n != n_labels:
        raise ValueError("label length mismatch")
    blocks: list[tuple[np.ndarray, float]] = []
    covered = np.zeros(n, dtype=np.int64)
    for r in range(m):
        idx = np.flatnonzero(np.abs(A[r]) > 1e-12)
        if idx.size == 0:
            if abs(c[r]) > 1e-9:
                raise ValueError("inconsistent zero row")
            continue
        vals = A[r, idx]
        if float(np.max(np.abs(vals - vals[0]))) > 1e-10:
            raise ValueError("only uniform block-average rows supported")
        if abs(float(vals[0] * idx.size) - 1.0) > 1e-8:
            raise ValueError("block row not normalized to sum 1")
        blocks.append((idx, float(c[r])))
        covered[idx] += 1
    if np.any(covered != 1):
        raise ValueError("rows do not partition labels")
    choices: list[list[tuple[int, ...]]] = []
    for idx, mean in blocks:
        b = int(idx.size)
        s = mean * b
        k = int(round(s))
        if abs(s - k) > 1e-9 * max(1, b) or k < 0 or k > b:
            raise ValueError("mean incompatible with binary block")
        choices.append([tuple(comb) for comb in combinations(range(b), k)])
    total = 1
    for pats in choices:
        total *= len(pats)
        if total > max_completions:
            raise ValueError("completion cap exceeded")
    out = np.zeros((total, n_labels), dtype=np.float64)
    for row_idx, selection in enumerate(product(*choices)):
        for (idx, _), pat in zip(blocks, selection):
            if pat:
                out[row_idx, idx[np.asarray(pat, dtype=np.int64)]] = 1.0
    if total and float(np.max(np.abs(out @ A.T - c[None, :]))) > 1e-7:
        raise ReplayError("enumerated completions violate constraints")
    if np.any((out != 0.0) & (out != 1.0)):
        raise ReplayError("non-binary completion produced")
    return out


def swap_within_mixed_block(hidden: np.ndarray, A: np.ndarray) -> np.ndarray | None:
    z = hidden.reshape(-1)
    for row in A:
        idx = np.flatnonzero(np.abs(row) > 1e-12)
        if idx.size <= 1:
            continue
        vals = z[idx]
        zeros = idx[vals == 0.0]
        ones = idx[vals == 1.0]
        if zeros.size and ones.size:
            z2 = z.copy()
            z2[zeros[0]] = 1.0
            z2[ones[0]] = 0.0
            return z2.reshape(hidden.shape)
    return None


def build_small_case(seed: int) -> dict[str, Any]:
    rng_h = np.random.default_rng([BASE_SEED, int(seed), 98])
    delta1 = float(rng_h.uniform(-0.4, 0.4))
    delta2 = float(rng_h.uniform(-0.4, 0.4))
    if abs(delta1 - delta2) < 0.15:
        delta2 = float(np.clip(delta2 + 0.3 * (-1.0 if delta2 > delta1 else 1.0), -0.45, 0.45))
    H1 = np.array([[0.5 + delta1, 0.5 - delta1]], dtype=np.float64)
    H2 = np.array([[0.5 + delta2, 0.5 - delta2]], dtype=np.float64)
    rng_y = np.random.default_rng([BASE_SEED, int(seed), 99])
    hidden = (rng_y.random((3, T)) < 0.5).astype(np.float64)
    return {"seed": int(seed), "H1": H1, "H2": H2, "hidden": hidden, "delta1": delta1, "delta2": delta2}


def _source_import_guard() -> dict[str, Any]:
    src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    banned_prefixes = ("acmmm.cmst.cmst0_core", "acmmm.cmst.cmst0_runner", "acmmm.cmst")
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.append(node.module)
    bad = [m for m in imports if any(m == b or m.startswith(b + ".") for b in ("acmmm.cmst", "acmmm"))]
    return {"imports": sorted(set(imports)), "production_imports_found": sorted(set(bad)), "passed": len(bad) == 0}


def _run_self_checks() -> dict[str, Any]:
    """Analytical fixture and KKT checks for this independent implementation."""
    checks: list[dict[str, Any]] = []
    M_pos = np.diag([0.6, -0.6])
    b_pos = np.array([0.6, 0.0])
    ep = quadratic_extrema_independent(M_pos, b_pos, 0.6, 0.5)
    checks.append({
        "name": "positive_fixture_exact_0.15_1.35",
        "passed": bool(
            abs(ep["min"] - 0.15) <= ALG_TOL
            and abs(ep["max"] - 1.35) <= ALG_TOL
            and float(np.max(np.abs(ep["w_min"] - np.array([-0.5, 0.0])))) <= 1e-8
            and float(np.max(np.abs(ep["w_max"] - np.array([0.5, 0.0])))) <= 1e-8
            and ep["kkt_pass"]
        ),
        "min": ep["min"], "max": ep["max"], "kkt_pass": ep["kkt_pass"],
    })
    er = quadratic_extrema_independent(M_pos, np.zeros(2), 0.05, 0.5)
    checks.append({
        "name": "reversal_fixture_exact_minus0.10_0.20",
        "passed": bool(
            abs(er["min"] - (-0.10)) <= ALG_TOL and abs(er["max"] - 0.20) <= ALG_TOL and er["kkt_pass"]
        ),
        "min": er["min"], "max": er["max"], "kkt_pass": er["kkt_pass"],
    })
    ea = quadratic_extrema_independent(np.diag([0.4, -0.4]), np.zeros(2), 0.0, 0.5)
    checks.append({
        "name": "ambiguous_fixture_exact_minus0.10_0.10",
        "passed": bool(
            abs(ea["min"] - (-0.10)) <= ALG_TOL and abs(ea["max"] - 0.10) <= ALG_TOL
            and ea["kkt_pass"] and certificate_from_interval_independent(ea["min"], ea["max"]) == 0
        ),
        "min": ea["min"], "max": ea["max"], "kkt_pass": ea["kkt_pass"],
    })
    # Hard case analytic: min x^T diag(-2,4)x + 2(0,1)^T x with r=1.
    # mu=2, x1=-1/6, x0=±sqrt(1-1/36), objective -2 + 6*(1/36) + 2*(-1/6) = -13/6.
    eh = quadratic_extrema_independent(np.diag([-2.0, 4.0]), np.array([0.0, 1.0]), 0.0, 1.0)
    exact_h = -13.0 / 6.0
    checks.append({
        "name": "hard_case_analytic_fixture",
        "passed": bool(
            abs(eh["min"] - exact_h) <= ALG_TOL and eh["min_solver"]["hard_case"]
            and eh["kkt_pass"] and abs(eh["w_min"][0]) <= np.sqrt(1.0 - (1.0 / 6.0) ** 2) + 1e-9
        ),
        "min": eh["min"], "exact": exact_h, "hard_case": bool(eh["min_solver"]["hard_case"]),
    })
    return {"passed": bool(all(c["passed"] for c in checks)), "checks": checks}


def _aggregate_replay(
    cell_data: dict[str, list[dict[str, Any]]]
) -> dict[str, dict[str, Any]]:
    cells: dict[str, dict[str, Any]] = {}
    for key, rows in sorted(cell_data.items()):
        scenario, condition, bstr = key.split("|")
        block_size_int = int(bstr[1:]) if bstr.startswith("b") else int(bstr)
        n = len(rows)
        methods_out: dict[str, Any] = {}
        for method in METHOD_KEYS:
            if method == "minimum_norm_completion_ranking":
                signs = [int(r["point_sign"]) for r in rows]
                nonzero = sum(1 for s in signs if s != 0)
                incorrect = sum(1 for r in rows if bool(r["point_incorrect"]))
                acc = (
                    float(np.mean([1.0 if not r["point_incorrect"] else 0.0 for r in rows if r["point_sign"] != 0]))
                    if nonzero else None
                )
                methods_out[method] = {
                    "type": "point_ranking_not_certificate",
                    "nonzero_sign_rate": float(nonzero / n),
                    "point_ranking_incorrect_count": int(incorrect),
                    "point_ranking_accuracy_excl_ties": acc,
                    "abstention_rate": float(1.0 - nonzero / n),
                    "width_mean_all": 0.0,
                    "certificate_rate": None,
                    "incorrect_deterministic_certificates": None,
                    "contains_hidden_violations": 0,
                }
            else:
                intervals = [r["intervals"][method] for r in rows]
                certs = [int(r["certs"][method]) for r in rows]
                widths = [float(U - L) for L, U in intervals]
                nonzero = sum(1 for s in certs if s != 0)
                incorrect = sum(1 for L, U, s, h in [
                    (r["intervals"][method][0], r["intervals"][method][1], r["certs"][method], r["hidden"])
                    for r in rows
                ] if (s > 0 and h <= 0) or (s < 0 and h >= 0))
                contains_viol = sum(1 for r in rows if not r["contains"][method])
                methods_out[method] = {
                    "type": "deterministic_outer_bound",
                    "certificate_rate": float(nonzero / n),
                    "abstention_rate": float(1.0 - nonzero / n),
                    "incorrect_deterministic_certificates": int(incorrect),
                    "contains_hidden_violations": int(contains_viol),
                    "width_mean_all": float(np.mean(widths)),
                    "width_median_all": float(np.median(widths)),
                    "min_mean": float(np.mean([L for L, _ in intervals])),
                    "max_mean": float(np.mean([U for _, U in intervals])),
                    "certificate_sign_counts": {
                        "-1": int(sum(1 for s in certs if s == -1)),
                        "0": int(sum(1 for s in certs if s == 0)),
                        "+1": int(sum(1 for s in certs if s == 1)),
                    },
                }
        rate_joint = methods_out["lowrank_joint_trust_region"]["certificate_rate"]
        rate_sep = methods_out["separate_individual_energy_ball_bounds"]["certificate_rate"]
        width_sep = methods_out["separate_individual_energy_ball_bounds"]["width_mean_all"]
        width_joint = methods_out["lowrank_joint_trust_region"]["width_mean_all"]
        cells[key] = {
            "scenario": scenario, "condition": condition, "block_size": block_size_int, "n_seeds": n,
            "methods": methods_out,
            "dense_lowrank_max_abs_diff_min": max(r["dense_lowrank_parity"][0] for r in rows),
            "dense_lowrank_max_abs_diff_max": max(r["dense_lowrank_parity"][1] for r in rows),
            "dense_lowrank_cert_match_all": all(r["dense_lowrank_cert_match"] for r in rows),
            "joint_minus_separate_certification_rate_pp": float(100.0 * (rate_joint - rate_sep)),
            "joint_minus_separate_width_mean": float(width_sep - width_joint),
            "joint_over_separate_width_ratio": float(width_joint / width_sep) if width_sep > 0 else None,
        }
    return cells


def _compare_aggregate_cells(
    replay_cells: dict[str, dict[str, Any]], stored_cells: dict[str, dict[str, Any]]
) -> list[str]:
    failures: list[str] = []
    if sorted(replay_cells.keys()) != sorted(stored_cells.keys()):
        return ["aggregate cell key set mismatch"]
    tol = 1e-10
    for key, rc in replay_cells.items():
        sc = stored_cells[key]
        for field in ("scenario", "condition", "block_size", "n_seeds"):
            if rc[field] != sc[field]:
                failures.append(f"aggregate {key} field {field} mismatch")
        for method in METHOD_KEYS:
            rm = rc["methods"][method]
            sm = sc["methods"][method]
            for field in (
                "type", "nonzero_sign_rate", "point_ranking_incorrect_count",
                "point_ranking_accuracy_excl_ties", "abstention_rate",
                "certificate_rate", "incorrect_deterministic_certificates",
                "contains_hidden_violations", "width_mean_all", "width_median_all",
                "min_mean", "max_mean", "certificate_sign_counts",
            ):
                rv, sv = rm.get(field), sm.get(field)
                if isinstance(rv, float) or isinstance(sv, float):
                    if rv is None or sv is None:
                        if rv != sv:
                            failures.append(f"aggregate {key} {method} {field} mismatch")
                    elif abs(float(rv) - float(sv)) > tol * max(1.0, abs(float(sv))):
                        failures.append(f"aggregate {key} {method} {field} replay={rv} stored={sv}")
                elif rv != sv:
                    failures.append(f"aggregate {key} {method} {field} replay={rv} stored={sv}")
        for field in (
            "dense_lowrank_max_abs_diff_min", "dense_lowrank_max_abs_diff_max",
            "dense_lowrank_cert_match_all", "joint_minus_separate_certification_rate_pp",
            "joint_minus_separate_width_mean", "joint_over_separate_width_ratio",
        ):
            rv, sv = rc[field], sc[field]
            if isinstance(rv, float) or isinstance(sv, float):
                if rv is None or sv is None:
                    if rv != sv:
                        failures.append(f"aggregate {key} {field} mismatch")
                elif abs(float(rv) - float(sv)) > tol * max(1.0, abs(float(sv))):
                    failures.append(f"aggregate {key} {field} replay={rv} stored={sv}")
            elif rv != sv:
                failures.append(f"aggregate {key} {field} replay={rv} stored={sv}")
    return failures


def write_blocked_receipt(message: str, extra: dict[str, Any] | None = None) -> None:
    PRIVATE_ROOT.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "BLOCKED",
        "error": message,
        "extra": extra or {},
    }
    REPLAY_RECEIPT.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def run_replay(write_receipt: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    failures: list[str] = []
    max_diffs: dict[str, float] = {
        "operator_H_abs": 0.0,
        "observed_c_abs": 0.0,
        "radius_abs": 0.0,
        "hidden_contrast_abs": 0.0,
        "point_estimate_abs": 0.0,
        "direct_min_abs": 0.0,
        "direct_max_abs": 0.0,
        "separate_min_abs": 0.0,
        "separate_max_abs": 0.0,
        "dense_min_abs": 0.0,
        "dense_max_abs": 0.0,
        "lowrank_min_abs": 0.0,
        "lowrank_max_abs": 0.0,
        "dense_witness_min_abs": 0.0,
        "dense_witness_max_abs": 0.0,
        "lowrank_witness_min_abs": 0.0,
        "lowrank_witness_max_abs": 0.0,
        "coeff_c0_abs": 0.0,
        "coeff_b_norm_abs": 0.0,
        "coeff_M_fro_abs": 0.0,
        "replay_dense_lowrank_endpoint_abs": 0.0,
        "replay_dense_lowrank_coeff_abs": 0.0,
        "hidden_completion_norm_minus_radius_abs": 0.0,
        "mutation_c_abs": 0.0,
        "mutation_interval_abs": 0.0,
        "small_interval_abs": 0.0,
        "small_support_abs": 0.0,
        "small_width_gap_abs": 0.0,
        "small_dense_lowrank_abs": 0.0,
        "small_hidden_contrast_abs": 0.0,
    }

    def check(cond: bool, msg: str) -> bool:
        if not cond and len(failures) < 500:
            failures.append(msg)
        return bool(cond)

    try:
        # ------------------------------------------------------------------
        # Load frozen protocol and private artifacts; bind hashes.
        # ------------------------------------------------------------------
        for required in (PROTOCOL_PATH, FREEZE_RECEIPT, RESULTS_JSON, PUBLIC_SUMMARY, RESOURCE_RECEIPT, OBSERVED_NPZ):
            if not required.exists():
                raise ReplayError(f"missing required artifact {required}")
        protocol_sha = sha256_file(PROTOCOL_PATH)
        freeze_receipt = json.loads(FREEZE_RECEIPT.read_text(encoding="utf-8"))
        results = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        public_summary = json.loads(PUBLIC_SUMMARY.read_text(encoding="utf-8"))
        resource_receipt = json.loads(RESOURCE_RECEIPT.read_text(encoding="utf-8"))
        check(freeze_receipt.get("protocol_sha256") == protocol_sha, "protocol SHA mismatch vs freeze receipt")
        protocol_commit = subprocess.check_output(
            ["git", "-C", str(WORKTREE), "log", "-1", "--format=%H", "--",
             str(PROTOCOL_PATH.relative_to(WORKTREE))],
            text=True,
        ).strip()
        check(freeze_receipt.get("protocol_commit") == protocol_commit, "protocol commit mismatch vs freeze receipt")
        check(results.get("protocol_freeze_receipt") == freeze_receipt, "results freeze receipt mismatch")
        check(public_summary.get("protocol_freeze_receipt") == freeze_receipt, "summary freeze receipt mismatch")
        check(resource_receipt.get("protocol_freeze") == freeze_receipt, "resource receipt freeze mismatch")
        check(resource_receipt.get("artifact_sha256", {}).get("results_json") == sha256_file(RESULTS_JSON), "results SHA mismatch")
        check(resource_receipt.get("artifact_sha256", {}).get("public_summary") == sha256_file(PUBLIC_SUMMARY), "summary SHA mismatch")
        check(resource_receipt.get("artifact_sha256", {}).get("private_arrays_npz") == sha256_file(OBSERVED_NPZ), "npz SHA mismatch")

        params = generate_parameters()
        check(params["sha256"] == FROZEN_HASHES, "frozen parameter hashes mismatch")
        check(results.get("frozen_parameters_sha256") == FROZEN_HASHES, "results parameter hashes mismatch")
        rank_concat = int(np.linalg.matrix_rank(np.hstack([params["L1"], params["L2"]])))
        check(rank_concat == 12, f"[L1,L2] rank {rank_concat} != 12")
        check(float(np.max(np.abs(params["L1"].T @ params["L1"] - np.eye(R_LATENT)))) <= 1e-10, "L1 not orthonormal")
        check(float(np.max(np.abs(params["L2"].T @ params["L2"] - np.eye(R_LATENT)))) <= 1e-10, "L2 not orthonormal")

        # Frozen constants block must match protocol values.
        fc = results.get("frozen_constants", {})
        expected_fc = {
            "CMST_SEEDS": list(SEEDS), "SMALL_SEEDS": list(SMALL_SEEDS),
            "T_TARGET": T, "R_LATENT": R_LATENT, "D_VIEW": D_VIEW,
            "N_GROUPS": N_GROUPS, "GROUP_SIZE": GROUP_SIZE, "N_TRAIN_OBS": N_TRAIN_OBS,
            "N_TEST_OBS": N_TEST_OBS, "RIDGE_LAMBDA": RIDGE_LAMBDA,
            "SCENARIO_SIGMAS": {k: list(v) for k, v in SCENARIO_SIGMAS.items()},
            "BLOCK_SIZES": list(BLOCK_SIZES), "CONDITIONS": list(CONDITIONS),
            "TASK_ALPHA": TASK_ALPHA, "GROUP_WEIGHT": GROUP_WEIGHT, "OBS_WEIGHT": OBS_WEIGHT,
            "TOLERANCES": {
                "ALG_TOL": ALG_TOL, "PARITY_TOL": PARITY_TOL,
                "CONSTRAINT_TOL": CONSTRAINT_TOL, "KKT_TOL": KKT_TOL,
                "ENUM_TOL": ENUM_TOL, "CERT_EPS": CERT_EPS, "SIGN_EPS": SIGN_EPS,
            },
        }
        check(fc == expected_fc, "results frozen_constants mismatch")

        # ------------------------------------------------------------------
        # Independent NPZ storage/hidden-isolation inspection
        # ------------------------------------------------------------------
        npz = np.load(OBSERVED_NPZ, allow_pickle=False)
        allowed_npz_keys = {
            "c_values", "c_offsets", "c_cell_indices", "H1_all", "H2_all", "seeds", "scenario_names",
        }
        check(set(npz.files).issubset(allowed_npz_keys), f"unexpected NPZ keys {set(npz.files) - allowed_npz_keys}")
        c_values = np.asarray(npz["c_values"], dtype=np.float64)
        c_offsets = np.asarray(npz["c_offsets"], dtype=np.int64)
        c_cell_indices = np.asarray(npz["c_cell_indices"], dtype=np.int64)
        H1_all_stored = np.asarray(npz["H1_all"], dtype=np.float64)
        H2_all_stored = np.asarray(npz["H2_all"], dtype=np.float64)
        check(np.array_equal(np.asarray(npz["seeds"], dtype=np.int64), np.asarray(SEEDS, dtype=np.int64)), "NPZ seeds mismatch")
        check(tuple(str(x) for x in npz["scenario_names"]) == SCENARIO_NAMES, "NPZ scenario names mismatch")
        check(H1_all_stored.shape == (len(SEEDS), len(SCENARIO_NAMES), N_TEST_OBS, N_TRAIN_OBS), "H1_all shape mismatch")
        check(H2_all_stored.shape == (len(SEEDS), len(SCENARIO_NAMES), N_TEST_OBS, N_TRAIN_OBS), "H2_all shape mismatch")
        check(c_offsets.shape == (len(c_cell_indices) + 1,), "NPZ c_offsets shape mismatch")
        check(int(c_offsets[-1]) == int(c_values.size), "NPZ c offsets terminal mismatch")
        stored_c_map: dict[int, np.ndarray] = {}
        for pos, cell_idx in enumerate(c_cell_indices.tolist()):
            arr = c_values[int(c_offsets[pos]) : int(c_offsets[pos + 1])]
            if int(cell_idx) in stored_c_map:
                check(False, f"duplicate NPZ c cell index {cell_idx}")
            stored_c_map[int(cell_idx)] = np.asarray(arr, dtype=np.float64)
        check(c_cell_indices.size == 0 or int(np.max(c_cell_indices)) < 720, "NPZ cell index out of range")
        # Raw c persistence must exclude all b=1 cells (which would equal full hidden label vectors).
        records = results.get("seed_records", [])
        check(len(records) == 720, f"seed_records count {len(records)} != 720")
        check(len(results.get("cells", {})) == 24, "aggregate cells count != 24")
        stored_records_by_key: dict[tuple[int, str, str, int], dict[str, Any]] = {}
        record_index_by_key: dict[tuple[int, str, str, int], int] = {}
        for idx, rec in enumerate(records):
            key = (int(rec["seed"]), str(rec["scenario"]), str(rec["condition"]), int(rec["block_size"]))
            if key in stored_records_by_key:
                check(False, f"duplicate seed record key {key}")
            stored_records_by_key[key] = rec
            record_index_by_key[key] = idx
            if int(rec["block_size"]) == 1:
                check(not bool(rec.get("observed_c_persisted", False)), f"b=1 cell {key} marked persisted")
                check(idx not in stored_c_map, f"b=1 cell index {idx} present in raw c NPZ")
            else:
                check(bool(rec.get("observed_c_persisted", False)), f"b>=2 cell {key} not marked persisted")
                check(idx in stored_c_map, f"b>=2 cell index {idx} missing from raw c NPZ")
        check(set(stored_c_map.keys()) == {i for i, r in enumerate(records) if int(r["block_size"]) >= 2}, "NPZ c cell indices mismatch")
        check("Y_hidden" not in json.dumps(results, sort_keys=True) and "hidden_labels" not in json.dumps(results, sort_keys=True),
              "private results JSON unexpectedly includes hidden tensor key")

        # Production-import guard and self-contained analytical checks.
        import_guard = _source_import_guard()
        check(import_guard["passed"], f"replay imports production modules: {import_guard['production_imports_found']}")
        self_checks = _run_self_checks()
        check(self_checks["passed"], "replay analytical self-checks failed")

        # ------------------------------------------------------------------
        # Measurement-system cache and independent screen replay
        # ------------------------------------------------------------------
        A_cache: dict[tuple[str, int], tuple[np.ndarray, list[int]]] = {}
        for condition in CONDITIONS:
            for b in BLOCK_SIZES:
                A_cache[(condition, b)] = measurement_matrix(N_TRAIN_OBS, N_TEST_OBS, T, b, condition)

        cell_data: dict[str, list[dict[str, Any]]] = {}
        replay_cells_keys = [f"{s}|{c}|b{b}" for s in SCENARIO_NAMES for c in CONDITIONS for b in BLOCK_SIZES]
        for k in replay_cells_keys:
            cell_data[k] = []
        n_cells_done = 0
        n_mutation_performed = 0
        n_mutation_skipped_unique = 0
        mutation_failures = 0
        all_replay_incorrect = 0
        all_replay_containment_viol = 0
        replay_kkt_all_pass = True
        max_replay_stationarity = 0.0
        max_replay_dual_violation = 0.0
        max_replay_complementarity = 0.0
        all_prod_kkt_pass = True
        all_prod_incorrect_zero = True
        all_prod_containment_true = True
        produced_finite = True
        max_prod_parity_min = 0.0
        max_prod_parity_max = 0.0
        max_replay_parity = 0.0
        n_prod_cert_mismatch = 0
        n_replay_cert_mismatch = 0

        for si, seed in enumerate(SEEDS):
            base = generate_base(seed)
            gidx = np.repeat(np.arange(N_GROUPS, dtype=np.int64), GROUP_SIZE)
            G_expected = GROUP_WEIGHT * base["U_g"][gidx] + OBS_WEIGHT * base["E_obs"]
            check(float(np.max(np.abs(base["G"] - G_expected))) <= 1e-12, f"seed {seed} group latent mismatch")
            for sci, scenario in enumerate(SCENARIO_NAMES):
                X1, X2 = generate_views(base, scenario, params)
                check(X1.shape == (N_OBS, D_VIEW) and X2.shape == (N_OBS, D_VIEW), f"view shape mismatch seed {seed} {scenario}")
                H1 = independent_ridge_H(X1[:N_TRAIN_OBS], X1[N_TRAIN_OBS:])
                H2 = independent_ridge_H(X2[:N_TRAIN_OBS], X2[N_TRAIN_OBS:])
                max_diffs["operator_H_abs"] = max(
                    max_diffs["operator_H_abs"],
                    float(np.max(np.abs(H1 - H1_all_stored[si, sci]))),
                    float(np.max(np.abs(H2 - H2_all_stored[si, sci]))),
                )
                check(
                    float(np.max(np.abs(H1 - H1_all_stored[si, sci]))) <= REPLAY_OP_TOL
                    and float(np.max(np.abs(H2 - H2_all_stored[si, sci]))) <= REPLAY_OP_TOL,
                    f"H mismatch seed {seed} {scenario}",
                )
                hidden = generate_hidden_labels(base, scenario, params)
                check(hidden.shape == (N_OBS, T), f"hidden label shape mismatch seed {seed} {scenario}")
                check(bool(set(np.unique(hidden).tolist()).issubset({0.0, 1.0})), "non-binary hidden labels")
                hidden_delta = full_label_delta_independent(H1, H2, hidden[:N_TRAIN_OBS], hidden[N_TRAIN_OBS:])
                for condition in CONDITIONS:
                    for b in BLOCK_SIZES:
                        key_tuple = (int(seed), scenario, condition, int(b))
                        key = f"{scenario}|{condition}|b{b}"
                        rec = stored_records_by_key.get(key_tuple)
                        if rec is None:
                            check(False, f"missing stored cell {key_tuple}")
                            continue
                        n_cells_done += 1
                        A, sizes = A_cache[(condition, b)]
                        c = np.asarray(A @ hidden.reshape(-1), dtype=np.float64)
                        obs_hash = hashlib.sha256(np.ascontiguousarray(c, dtype=np.float64).tobytes()).hexdigest()
                        check(obs_hash == rec.get("observed_c_sha256"), f"observed c hash mismatch {key_tuple}")
                        stored_idx = record_index_by_key[key_tuple]
                        if b >= 2:
                            c_stored = stored_c_map[stored_idx]
                            if c_stored.shape != c.shape:
                                check(False, f"stored c shape mismatch {key_tuple}")
                            else:
                                cdiff = float(np.max(np.abs(c_stored - c)))
                                max_diffs["observed_c_abs"] = max(max_diffs["observed_c_abs"], cdiff)
                                check(cdiff <= ALG_TOL, f"observed c mismatch {key_tuple}: {cdiff}")
                        r_indep = support_radius(sizes, c.tolist())
                        check(abs(r_indep - float(rec["radius"])) <= ALG_TOL,
                              f"radius mismatch {key_tuple}: {r_indep} vs {rec['radius']}")
                        max_diffs["radius_abs"] = max(max_diffs["radius_abs"], abs(r_indep - float(rec["radius"])))
                        orig_sol = solve_deterministic(H1, H2, A, c, T, r_indep)
                        a = orig_sol["par"]["a"]
                        hidden_norm = float(np.linalg.norm(hidden.reshape(-1) - a))
                        max_diffs["hidden_completion_norm_minus_radius_abs"] = max(
                            max_diffs["hidden_completion_norm_minus_radius_abs"], abs(hidden_norm - r_indep)
                        )
                        check(abs(hidden_norm - r_indep) <= 1e-7, f"binary completion norm != radius {key_tuple}")

                        # Hidden reference contrast and min-norm point ranking.
                        prod_minnorm = rec["methods"]["minimum_norm_completion_ranking"]
                        max_diffs["point_estimate_abs"] = max(
                            max_diffs["point_estimate_abs"],
                            abs(orig_sol["minnorm_point_estimate"] - float(prod_minnorm["point_estimate"])),
                        )
                        check(
                            abs(orig_sol["minnorm_point_estimate"] - float(prod_minnorm["point_estimate"])) <= PARITY_TOL,
                            f"minnorm point estimate mismatch {key_tuple}",
                        )
                        point_sign = (
                            1 if orig_sol["minnorm_point_estimate"] > SIGN_EPS
                            else (-1 if orig_sol["minnorm_point_estimate"] < -SIGN_EPS else 0)
                        )
                        point_incorrect = bool(
                            (point_sign > 0 and hidden_delta <= 0.0) or (point_sign < 0 and hidden_delta >= 0.0)
                        )
                        check(int(point_sign) == int(prod_minnorm["point_ranking_sign"]), f"point sign mismatch {key_tuple}")
                        check(bool(point_incorrect) == bool(prod_minnorm["point_ranking_incorrect"]), f"point incorrect mismatch {key_tuple}")
                        hc_diff = abs(hidden_delta - float(rec["reference_only_hidden_contrast"]))
                        max_diffs["hidden_contrast_abs"] = max(max_diffs["hidden_contrast_abs"], hc_diff)
                        check(hc_diff <= REPLAY_HIDDEN_DELTA_TOL, f"hidden reference contrast mismatch {key_tuple}: {hc_diff}")

                        # Compare deterministic methods.
                        contains_map: dict[str, bool] = {}
                        dense_par_min, dense_par_max = orig_sol["intervals"]["dense_joint_trust_region"]
                        low_par_min, low_par_max = orig_sol["intervals"]["lowrank_joint_trust_region"]
                        max_diffs["replay_dense_lowrank_endpoint_abs"] = max(
                            max_diffs["replay_dense_lowrank_endpoint_abs"],
                            abs(dense_par_min - low_par_min), abs(dense_par_max - low_par_max),
                        )
                        max_replay_parity = max(
                            max_replay_parity, abs(dense_par_min - low_par_min), abs(dense_par_max - low_par_max)
                        )
                        max_diffs["replay_dense_lowrank_coeff_abs"] = max(
                            max_diffs["replay_dense_lowrank_coeff_abs"],
                            orig_sol["coeff_parity"]["c0"],
                            orig_sol["coeff_parity"]["b_max_abs"],
                            orig_sol["coeff_parity"]["M_max_abs"],
                        )
                        check(
                            orig_sol["coeff_parity"]["c0"] <= PARITY_TOL
                            and orig_sol["coeff_parity"]["b_max_abs"] <= PARITY_TOL
                            and orig_sol["coeff_parity"]["M_max_abs"] <= PARITY_TOL,
                            f"replay dense/lowrank coeff parity {key_tuple}",
                        )
                        check(
                            abs(dense_par_min - low_par_min) <= PARITY_TOL
                            and abs(dense_par_max - low_par_max) <= PARITY_TOL,
                            f"replay dense/lowrank extrema parity {key_tuple}",
                        )
                        for method in DETERMINISTIC_METHODS:
                            L, U = orig_sol["intervals"][method]
                            prod_md = rec["methods"][method]
                            prov_L, prov_U = float(prod_md["min"]), float(prod_md["max"])
                            dL, dU = abs(L - prov_L), abs(U - prov_U)
                            key_map = {
                                "conservative_direct_contrast_bound": ("direct_min_abs", "direct_max_abs"),
                                "separate_individual_energy_ball_bounds": ("separate_min_abs", "separate_max_abs"),
                                "dense_joint_trust_region": ("dense_min_abs", "dense_max_abs"),
                                "lowrank_joint_trust_region": ("lowrank_min_abs", "lowrank_max_abs"),
                            }
                            kmin, kmax = key_map[method]
                            max_diffs[kmin] = max(max_diffs[kmin], dL)
                            max_diffs[kmax] = max(max_diffs[kmax], dU)
                            check(dL <= PARITY_TOL and dU <= PARITY_TOL, f"{method} endpoint mismatch {key_tuple}: {dL},{dU}")
                            cert = int(orig_sol["certificates"][method])
                            check(cert == int(prod_md["certificate_sign"]), f"{method} certificate mismatch {key_tuple}")
                            prod_incorrect = bool(prod_md.get("incorrect_certificate", False))
                            true_incorrect = bool((cert > 0 and hidden_delta <= 0.0) or (cert < 0 and hidden_delta >= 0.0))
                            all_replay_incorrect += int(true_incorrect)
                            if prod_incorrect or true_incorrect or (cert != int(prod_md["certificate_sign"])):
                                all_prod_incorrect_zero = False
                            check(not true_incorrect, f"{method} incorrect deterministic certificate {key_tuple}")
                            check(not prod_incorrect, f"production marked incorrect certificate {key_tuple} {method}")
                            contains = bool(L - CONSTRAINT_TOL <= hidden_delta <= U + CONSTRAINT_TOL)
                            contains_map[method] = contains
                            all_replay_containment_viol += int(not contains)
                            if not contains or not bool(prod_md.get("contains_hidden", False)):
                                all_prod_containment_true = False
                            check(contains, f"{method} does not contain hidden delta {key_tuple}: [{L},{U}] h={hidden_delta}")
                            check(bool(prod_md.get("contains_hidden", False)), f"production containment flag false {key_tuple} {method}")
                            for kname in ("min", "max", "width"):
                                if not np.isfinite(float(prod_md[kname])):
                                    produced_finite = False
                            if not (np.isfinite(L) and np.isfinite(U)):
                                produced_finite = False
                            if method != "conservative_direct_contrast_bound":
                                prod_kkt = bool(prod_md.get("kkt", {}).get("all_pass", False))
                                all_prod_kkt_pass = bool(all_prod_kkt_pass and prod_kkt)
                                check(prod_kkt, f"production KKT summary failed {key_tuple} {method}")
                        check(bool(orig_sol["kkt"]["all_pass"]), f"replay KKT summary failed {key_tuple}")
                        replay_kkt_all_pass = bool(replay_kkt_all_pass and orig_sol["kkt"]["all_pass"])
                        for ep in (orig_sol["kkt"]["dense_joint_trust_region"], orig_sol["kkt"]["lowrank_joint_trust_region"], orig_sol["kkt"]["separate_individual_energy_ball_bounds"]):
                            check(ep, f"replay KKT method flag false {key_tuple}")

                        # Witness objective parity and coefficient norms.
                        for label, prod_key in (("min", "min_witness_objective"), ("max", "max_witness_objective")):
                            dev_d = abs(float(orig_sol["dense_extrema"][prod_key]) - float(rec["methods"]["dense_joint_trust_region"][prod_key]))
                            dev_l = abs(float(orig_sol["lowrank_extrema"][prod_key]) - float(rec["methods"]["lowrank_joint_trust_region"][prod_key]))
                            max_diffs[f"dense_witness_{label}_abs"] = max(max_diffs[f"dense_witness_{label}_abs"], dev_d)
                            max_diffs[f"lowrank_witness_{label}_abs"] = max(max_diffs[f"lowrank_witness_{label}_abs"], dev_l)
                            check(dev_d <= PARITY_TOL and dev_l <= PARITY_TOL, f"witness objective mismatch {key_tuple} {label}")
                        max_diffs["coeff_c0_abs"] = max(
                            max_diffs["coeff_c0_abs"],
                            abs(orig_sol["dense_coeffs"]["c0"] - float(rec["methods"]["minimum_norm_completion_ranking"]["point_estimate"])),
                        )
                        check(abs(orig_sol["dense_coeffs"]["c0"] - float(rec["methods"]["minimum_norm_completion_ranking"]["point_estimate"])) <= PARITY_TOL,
                              f"c0 mismatch {key_tuple}")
                        for meth_name, coeff_key in (("dense_joint_trust_region", "dense"), ("lowrank_joint_trust_region", "lowrank")):
                            cn = rec["methods"][meth_name].get("coeff_norms", {})
                            if cn:
                                db = abs(orig_sol["coeff_norms"][coeff_key]["b_norm"] - float(cn["b_norm"]))
                                dm = abs(orig_sol["coeff_norms"][coeff_key]["M_fro"] - float(cn["M_fro_norm"]))
                                dc = abs(orig_sol["coeff_norms"][coeff_key]["c0_abs"] - float(cn["c0_abs"]))
                                max_diffs["coeff_b_norm_abs"] = max(max_diffs["coeff_b_norm_abs"], db)
                                max_diffs["coeff_M_fro_abs"] = max(max_diffs["coeff_M_fro_abs"], dm)
                                max_diffs["coeff_c0_abs"] = max(max_diffs["coeff_c0_abs"], dc)
                                check(db <= PARITY_TOL * max(1.0, abs(float(cn["b_norm"]))) and dm <= PARITY_TOL * max(1.0, abs(float(cn["M_fro_norm"]))) and dc <= PARITY_TOL * max(1.0, abs(float(cn["c0_abs"]))),
                                      f"coeff norm mismatch {key_tuple} {meth_name}")
                        prod_par_min = float(rec["dense_lowrank_abs_diff_min"])
                        prod_par_max = float(rec["dense_lowrank_abs_diff_max"])
                        max_prod_parity_min = max(max_prod_parity_min, prod_par_min)
                        max_prod_parity_max = max(max_prod_parity_max, prod_par_max)
                        if abs(dense_par_min - low_par_min) > PARITY_TOL or abs(dense_par_max - low_par_max) > PARITY_TOL:
                            all_replay_containment_viol += 0  # explicit parity check above
                        check(prod_par_min <= PARITY_TOL and prod_par_max <= PARITY_TOL, f"production parity exceeded {key_tuple}")
                        cert_match = bool(orig_sol["certificates"]["dense_joint_trust_region"] == orig_sol["certificates"]["lowrank_joint_trust_region"])
                        if not cert_match:
                            n_replay_cert_mismatch += 1
                        if not bool(rec.get("dense_lowrank_cert_match", False)):
                            n_prod_cert_mismatch += 1
                        check(cert_match, f"replay dense/lowrank cert mismatch {key_tuple}")
                        check(bool(rec.get("dense_lowrank_cert_match", False)), f"production dense/lowrank cert mismatch {key_tuple}")

                        # Record compact per-cell data for aggregate checks.
                        cell_data[key].append({
                            "hidden": float(hidden_delta),
                            "point_sign": int(point_sign),
                            "point_incorrect": bool(point_incorrect),
                            "intervals": {m: orig_sol["intervals"][m] for m in DETERMINISTIC_METHODS},
                            "certs": {m: int(orig_sol["certificates"][m]) for m in DETERMINISTIC_METHODS},
                            "contains": {m: bool(contains_map[m]) for m in DETERMINISTIC_METHODS},
                            "dense_lowrank_parity": (float(abs(dense_par_min - low_par_min)), float(abs(dense_par_max - low_par_max))),
                            "dense_lowrank_cert_match": bool(cert_match),
                        })
                        # Track replay trust-region KKT extremes.
                        for ext_block in (
                            orig_sol["dense_extrema"], orig_sol["lowrank_extrema"],
                            orig_sol["risk1_extrema"], orig_sol["risk2_extrema"],
                        ):
                            for sol_key in ("min_solver", "max_solver"):
                                st = ext_block[sol_key]
                                max_replay_stationarity = max(max_replay_stationarity, float(st["stationarity_residual"]))
                                max_replay_complementarity = max(max_replay_complementarity, float(st["complementarity"]))
                                max_replay_dual_violation = max(max_replay_dual_violation, max(0.0, -float(st["dual_min_eig"])))

                        # Hidden-label mutation isolation check on every non-unique cell.
                        hidden2 = swap_within_mixed_block(hidden, A)
                        if hidden2 is None:
                            n_mutation_skipped_unique += 1
                        else:
                            c2 = np.asarray(A @ hidden2.reshape(-1), dtype=np.float64)
                            r2 = support_radius(sizes, c2.tolist())
                            dc = float(np.max(np.abs(c2 - c)))
                            max_diffs["mutation_c_abs"] = max(max_diffs["mutation_c_abs"], dc)
                            alt_sol = solve_deterministic(H1, H2, A, c2, T, r2)
                            max_interval_diff = 0.0
                            certs_same = True
                            for method in DETERMINISTIC_METHODS:
                                L1m, U1m = orig_sol["intervals"][method]
                                L2m, U2m = alt_sol["intervals"][method]
                                max_interval_diff = max(max_interval_diff, abs(L1m - L2m), abs(U1m - U2m))
                                if orig_sol["certificates"][method] != alt_sol["certificates"][method]:
                                    certs_same = False
                            max_diffs["mutation_interval_abs"] = max(max_diffs["mutation_interval_abs"], max_interval_diff)
                            passed_mut = bool(dc <= ALG_TOL and max_interval_diff <= ALG_TOL and certs_same and alt_sol["kkt"]["all_pass"])
                            if not passed_mut:
                                mutation_failures += 1
                                check(False, f"hidden mutation changed outputs {key_tuple}: dc={dc}, dI={max_interval_diff}, cert={certs_same}")
                            n_mutation_performed += 1
                        if n_cells_done % 120 == 0:
                            print(f"replay: checked {n_cells_done}/720 cells; failures={len(failures)}", flush=True)

        check(n_cells_done == 720, f"replayed {n_cells_done} screen cells != 720")
        check(all_replay_incorrect == 0, f"replay incorrect certificates={all_replay_incorrect}")
        check(all_replay_containment_viol == 0, f"replay containment violations={all_replay_containment_viol}")
        check(all_prod_incorrect_zero, "production incorrect certificate check failed")
        check(all_prod_containment_true, "production containment check failed")
        check(produced_finite, "non-finite production outputs")
        check(all_prod_kkt_pass, "production KKT summary not all pass")
        check(replay_kkt_all_pass, "replay KKT not all pass")

        # ------------------------------------------------------------------
        # Aggregate metrics comparison (all 24 configuration cells)
        # ------------------------------------------------------------------
        replay_cells = _aggregate_replay(cell_data)
        failures.extend(_compare_aggregate_cells(replay_cells, results["cells"]))
        check(len(replay_cells) == 24, "replay aggregate cells != 24")

        # ------------------------------------------------------------------
        # Small exhaustive support-constrained replay (32 records)
        # ------------------------------------------------------------------
        small_stored = results.get("small_exhaustive_cases", {})
        small_records_stored = small_stored.get("records", [])
        small_by_key = {
            (int(r["small_seed"]), str(r["condition"]), int(r["block_size"])): r
            for r in small_records_stored
        }
        check(len(small_records_stored) == 32, f"stored small records {len(small_records_stored)} != 32")
        small_cache: dict[tuple[str, int], tuple[np.ndarray, list[int]]] = {}
        for condition in CONDITIONS:
            for b in (2, 4):
                small_cache[(condition, b)] = measurement_matrix(2, 1, T, b, condition)
        small_replay_records: list[dict[str, Any]] = []
        small_total_completions = 0
        small_completion_checks = 0
        small_containment_viol = 0
        small_incorrect = 0
        method_width_gaps: dict[str, list[float]] = {m: [] for m in DETERMINISTIC_METHODS}
        for seed in SMALL_SEEDS:
            case = build_small_case(seed)
            H1, H2, hidden = case["H1"], case["H2"], case["hidden"]
            for condition in CONDITIONS:
                for b in (2, 4):
                    A, sizes = small_cache[(condition, b)]
                    c = np.asarray(A @ hidden.reshape(-1), dtype=np.float64)
                    r = support_radius(sizes, c.tolist())
                    sol = solve_deterministic(H1, H2, A, c, T, r)
                    comps = enumerate_binary_independent(A, c, hidden.size, max_completions=200000)
                    n_comp = int(comps.shape[0])
                    small_total_completions += n_comp
                    vals = delta_for_stacked_labels(H1, H2, 2, T, comps)
                    support_min = float(np.min(vals))
                    support_max = float(np.max(vals))
                    support_width = float(support_max - support_min)
                    hidden_delta = full_label_delta_independent(H1, H2, hidden[:2], hidden[2:])
                    stored_rec = small_by_key.get((int(seed), condition, b))
                    check(stored_rec is not None, f"missing stored small record {(seed, condition, b)}")
                    if stored_rec is None:
                        continue
                    hidden_ref_diff = abs(hidden_delta - float(stored_rec.get("reference_only_hidden_contrast", np.nan)))
                    max_diffs["small_hidden_contrast_abs"] = max(max_diffs["small_hidden_contrast_abs"], hidden_ref_diff)
                    check(hidden_ref_diff <= REPLAY_HIDDEN_DELTA_TOL, f"small hidden reference contrast mismatch {(seed, condition, b)}")
                    check(n_comp == int(stored_rec["n_completions"]), f"small completion count mismatch {(seed, condition, b)}")
                    max_diffs["small_support_abs"] = max(
                        max_diffs["small_support_abs"],
                        abs(support_min - float(stored_rec["support_min"])),
                        abs(support_max - float(stored_rec["support_max"])),
                        abs(support_width - float(stored_rec["support_width"])),
                    )
                    check(
                        abs(support_min - float(stored_rec["support_min"])) <= ENUM_TOL
                        and abs(support_max - float(stored_rec["support_max"])) <= ENUM_TOL
                        and abs(support_width - float(stored_rec["support_width"])) <= ENUM_TOL,
                        f"small support mismatch {(seed, condition, b)}",
                    )
                    check(float(np.max(np.abs(comps @ A.T - c[None, :]))) <= 1e-9, f"small completions infeasible {(seed, condition, b)}")
                    check(bool(set(np.unique(comps).tolist()).issubset({0.0, 1.0})), f"small completions non-binary {(seed, condition, b)}")
                    # Dense/lowrank parity and all-interval containment of every completion.
                    dmin, dmax = sol["intervals"]["dense_joint_trust_region"]
                    lmin, lmax = sol["intervals"]["lowrank_joint_trust_region"]
                    max_diffs["small_dense_lowrank_abs"] = max(
                        max_diffs["small_dense_lowrank_abs"], abs(dmin - lmin), abs(dmax - lmax)
                    )
                    check(abs(dmin - lmin) <= PARITY_TOL and abs(dmax - lmax) <= PARITY_TOL,
                          f"small dense/lowrank parity {(seed, condition, b)}")
                    check(abs(float(stored_rec["dense_lowrank_abs_diff_min"])) <= PARITY_TOL
                          and abs(float(stored_rec["dense_lowrank_abs_diff_max"])) <= PARITY_TOL,
                          f"stored small dense/lowrank parity {(seed, condition, b)}")
                    cell_width_gaps: dict[str, float] = {}
                    for method in DETERMINISTIC_METHODS:
                        L, U = sol["intervals"][method]
                        width_gap = float((U - L) - support_width)
                        lower_gap = float(support_min - L)
                        upper_gap = float(U - support_max)
                        max_diffs["small_width_gap_abs"] = max(
                            max_diffs["small_width_gap_abs"],
                            abs(width_gap - float(stored_rec["support_relaxation_width_gap"][method])),
                        )
                        check(abs(width_gap - float(stored_rec["support_relaxation_width_gap"][method])) <= PARITY_TOL,
                              f"small width gap mismatch {(seed, condition, b)} {method}")
                        check(width_gap >= -ENUM_TOL, f"small width relaxation negative {(seed, condition, b)} {method}")
                        check(lower_gap >= -ENUM_TOL and upper_gap >= -ENUM_TOL,
                              f"small outer interval excludes support extremum {(seed, condition, b)} {method}")
                        # Every feasible completion is between support min/max, hence contained if endpoints pass.
                        if float(np.min(vals)) < L - ENUM_TOL or float(np.max(vals)) > U + ENUM_TOL:
                            small_containment_viol += 1
                            check(False, f"small completion exclusion {(seed, condition, b)} {method}")
                        if not (L - CONSTRAINT_TOL <= hidden_delta <= U + CONSTRAINT_TOL):
                            small_containment_viol += 1
                            check(False, f"small hidden exclusion {(seed, condition, b)} {method}")
                        small_completion_checks += n_comp
                        cert = int(sol["certificates"][method])
                        true_inc = bool((cert > 0 and hidden_delta <= 0.0) or (cert < 0 and hidden_delta >= 0.0))
                        if true_inc:
                            small_incorrect += 1
                        check(not true_inc, f"small incorrect certificate {(seed, condition, b)} {method}")
                        method_width_gaps[method].append(width_gap)
                        cell_width_gaps[method] = width_gap
                    # Compare stored small dense/lowrank endpoint diff and support values already done.
                    small_replay_records.append({
                        "small_seed": int(seed), "condition": condition, "block_size": int(b),
                        "n_completions": n_comp, "support_min": support_min, "support_max": support_max,
                        "support_width": support_width,
                        "support_relaxation_width_gap": cell_width_gaps,
                        "dense_lowrank_abs_diff_min": abs(dmin - lmin),
                        "dense_lowrank_abs_diff_max": abs(dmax - lmax),
                    })
                    check(bool(sol["kkt"]["all_pass"]), f"small KKT fail {(seed, condition, b)}")
                    replay_kkt_all_pass = bool(replay_kkt_all_pass and sol["kkt"]["all_pass"])
        check(small_total_completions == sum(int(r["n_completions"]) for r in small_records_stored),
              "small total completions mismatch stored")
        check(small_containment_viol == 0, f"small containment violations {small_containment_viol}")
        check(small_incorrect == 0, f"small incorrect certificates {small_incorrect}")
        check(int(small_stored.get("summary", {}).get("n_records", -1)) == 32, "stored small summary n_records != 32")
        check(int(small_stored.get("summary", {}).get("containment_violations", -1)) == 0, "stored small containment violations != 0")
        check(int(small_stored.get("summary", {}).get("incorrect_certificates", -1)) == 0, "stored small incorrect certificates != 0")
        for method, vals_g in method_width_gaps.items():
            stored_g = small_stored.get("summary", {}).get("support_relaxation_width_gap_summary", {}).get(method, {})
            check(abs(float(np.mean(vals_g)) - float(stored_g.get("mean", np.nan))) <= 1e-7,
                  f"stored small width gap mean mismatch {method}")
            check(abs(float(np.max(vals_g)) - float(stored_g.get("max", np.nan))) <= 1e-7,
                  f"stored small width gap max mismatch {method}")
            check(abs(float(np.min(vals_g)) - float(stored_g.get("min", np.nan))) <= 1e-7,
                  f"stored small width gap min mismatch {method}")

        # ------------------------------------------------------------------
        # Production hidden-isolation check receipt + full replay mutation coverage
        # ------------------------------------------------------------------
        prod_hidden_iso = results.get("hidden_isolation_check", {})
        check(bool(prod_hidden_iso.get("passed", False)), "production representative hidden isolation failed")
        check(bool(prod_hidden_iso.get("certificates_identical_all", False)), "production hidden isolation certs differ")
        check(n_mutation_performed > 0, "no hidden mutation checks performed")
        check(mutation_failures == 0, f"mutation failures={mutation_failures}")
        # For every cell either mutated or skipped because no mixed observed block exists.
        check(n_mutation_performed + n_mutation_skipped_unique == 720, "mutation coverage count != 720")

        # ------------------------------------------------------------------
        # Technical checks and exact frozen practical gates/decision mapping
        # ------------------------------------------------------------------
        stored_tsc = results.get("technical_screen_checks", {})
        replay_tsc = {
            "finite_outputs": bool(produced_finite),
            "dense_lowrank_parity_max_abs_endpoint_diff": float(max_replay_parity),
            "dense_lowrank_parity_pass": bool(max_replay_parity <= PARITY_TOL and n_replay_cert_mismatch == 0),
            "dense_lowrank_certificate_mismatch_count": int(n_replay_cert_mismatch),
            "all_deterministic_incorrect_certificates": int(all_replay_incorrect),
            "all_containment_violations": int(all_replay_containment_viol),
            "small_exhaustive_pass": bool(small_containment_viol == 0 and small_incorrect == 0 and len(small_replay_records) == 32),
            "hidden_isolation_pass": bool(mutation_failures == 0 and prod_hidden_iso.get("passed", False)),
            "kkt_primal_witness_pass": bool(replay_kkt_all_pass and all_prod_kkt_pass),
        }
        for field in (
            "finite_outputs", "dense_lowrank_parity_max_abs_endpoint_diff",
            "dense_lowrank_parity_pass", "dense_lowrank_certificate_mismatch_count",
            "all_deterministic_incorrect_certificates", "all_containment_violations",
            "small_exhaustive_pass", "hidden_isolation_pass", "kkt_primal_witness_pass",
        ):
            rv, sv = replay_tsc[field], stored_tsc.get(field)
            if isinstance(rv, float) or isinstance(sv, float):
                check(abs(float(rv) - float(sv)) <= 1e-10 * max(1.0, abs(float(sv))),
                      f"technical check {field} mismatch replay={rv} stored={sv}")
            else:
                check(rv == sv, f"technical check {field} mismatch replay={rv} stored={sv}")
        check(bool(stored_tsc.get("technical_pass", False)), "stored technical_pass not true")
        replay_technical_pass = bool(
            replay_tsc["finite_outputs"] and replay_tsc["dense_lowrank_parity_pass"]
            and replay_tsc["all_deterministic_incorrect_certificates"] == 0
            and replay_tsc["all_containment_violations"] == 0
            and replay_tsc["small_exhaustive_pass"] and replay_tsc["hidden_isolation_pass"]
            and replay_tsc["kkt_primal_witness_pass"]
        )
        check(replay_technical_pass, "replay technical verification failed")

        primary_key = "informative_view1_better|partial_train_partial_test|b2"
        primary_rc = replay_cells[primary_key]
        r_joint_low = float(primary_rc["methods"]["lowrank_joint_trust_region"]["certificate_rate"])
        r_joint_dense = float(primary_rc["methods"]["dense_joint_trust_region"]["certificate_rate"])
        r_sep = float(primary_rc["methods"]["separate_individual_energy_ball_bounds"]["certificate_rate"])
        improvement_pp = float(100.0 * (r_joint_low - r_sep))
        check(r_joint_low == r_joint_dense, "primary dense/lowrank certificate rates differ")
        g1 = bool(r_joint_low >= 0.20)
        g2 = bool(improvement_pp >= 10.0)
        g3 = bool(all_replay_incorrect == 0 and all_replay_containment_viol == 0 and small_incorrect == 0 and small_containment_viol == 0)
        replay_gates = {
            "primary_cell": primary_key,
            "R_joint_lowrank": r_joint_low,
            "R_joint_dense": r_joint_dense,
            "R_separate": r_sep,
            "improvement_pp": improvement_pp,
            "G1_R_joint_ge_20pct": g1,
            "G2_improvement_ge_10pp": g2,
            "G3_zero_incorrect": g3,
            "provisional": False,
            "thresholds_frozen": {"G1": 0.20, "G2_pp": 10.0, "G3_incorrect": 0},
        }
        stored_gates = results.get("practical_gates", {})
        for field in ("primary_cell", "G1_R_joint_ge_20pct", "G2_improvement_ge_10pp", "G3_zero_incorrect", "provisional", "thresholds_frozen"):
            check(replay_gates[field] == stored_gates.get(field), f"practical gate field {field} mismatch")
        for field in ("R_joint_lowrank", "R_joint_dense", "R_separate", "improvement_pp"):
            check(abs(float(replay_gates[field]) - float(stored_gates.get(field, np.nan))) <= 1e-10,
                  f"practical gate numeric {field} mismatch")
        if not replay_technical_pass:
            replay_decision = "IMPLEMENTATION OR VERIFICATION BLOCKED"
        elif g1 and g2 and g3:
            replay_decision = "TECHNICALLY VERIFIED AND PRACTICALLY INFORMATIVE"
        else:
            replay_decision = "TECHNICALLY VERIFIED BUT PRACTICALLY UNINFORMATIVE"
        check(replay_decision == results.get("screen_decision_after_replay_required"),
              "decision mapping mismatch vs stored provisional decision")
        check(public_summary.get("screen_decision_after_replay_required") == replay_decision,
              "public summary decision mismatch")
        check(public_summary.get("practical_gates") == results.get("practical_gates"),
              "public summary practical gates differ from private results")

        # ------------------------------------------------------------------
        # Resource caps and storage audit
        # ------------------------------------------------------------------
        res = results.get("resources", {})
        check(int(res.get("gpu_hours", -1)) == 0, "GPU hours not 0")
        check(float(res.get("cpu_core_hours_estimate", 1e9)) <= CPU_CORE_HOURS_CAP, "screen CPU core-hours exceeded cap")
        check(int(res.get("n_seeds", -1)) == 30, "screen n_seeds != 30")
        check(int(res.get("n_seed_cells", -1)) == 720, "screen n_seed_cells != 720")
        check(int(res.get("n_small_records", -1)) == 32, "screen n_small_records != 32")
        caps = res.get("resource_caps", {})
        check(int(caps.get("gpu_hours", -1)) == 0, "resource cap gpu_hours mismatch")
        check(int(caps.get("cpu_core_hours_max", -1)) == 2, "resource cap cpu mismatch")
        check(int(caps.get("additional_private_storage_bytes_max", -1)) == 500_000_000, "resource cap storage mismatch")
        check(int(caps.get("new_dataset_checkpoint_downloads", -1)) == 0, "resource cap downloads mismatch")
        private_bytes_before_receipt = sum(f.stat().st_size for f in PRIVATE_ROOT.rglob("*") if f.is_file())
        check(private_bytes_before_receipt <= STORAGE_CAP_BYTES,
              f"private storage {private_bytes_before_receipt} exceeds cap")

        ru1 = resource.getrusage(resource.RUSAGE_SELF)
        wall = float(time.perf_counter() - t0)
        replay_cpu_user = float(ru1.ru_utime - ru0.ru_utime)
        replay_cpu_sys = float(ru1.ru_stime - ru0.ru_stime)
        replay_cpu_total = replay_cpu_user + replay_cpu_sys
        screen_cpu = float(res.get("cpu_total_seconds", 0.0))
        combined_cpu_core_hours = (screen_cpu + replay_cpu_total) / 3600.0
        check(combined_cpu_core_hours <= CPU_CORE_HOURS_CAP,
              f"combined screen+replay CPU {combined_cpu_core_hours} exceeds cap")

        status = "VERIFIED" if not failures else "BLOCKED"
        receipt = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "status": status,
            "failures": failures,
            "protocol_sha256": protocol_sha,
            "protocol_commit": protocol_commit,
            "freeze_receipt": freeze_receipt,
            "input_artifact_sha256": {
                "protocol_freeze_md": protocol_sha,
                "private_results_json": sha256_file(RESULTS_JSON),
                "public_summary_json": sha256_file(PUBLIC_SUMMARY),
                "private_arrays_npz": sha256_file(OBSERVED_NPZ),
                "resource_receipt_json": sha256_file(RESOURCE_RECEIPT),
            },
            "production_import_guard": import_guard,
            "self_checks": self_checks,
            "replayed_counts": {
                "screen_cells": int(n_cells_done),
                "aggregate_cells": int(len(replay_cells)),
                "small_records": int(len(small_replay_records)),
                "small_completions_enumerated": int(small_total_completions),
                "small_completion_method_containment_checks": int(small_completion_checks),
                "hidden_mutation_cells_checked": int(n_mutation_performed),
                "hidden_mutation_cells_skipped_unique": int(n_mutation_skipped_unique),
                "hidden_mutation_failures": int(mutation_failures),
                "incorrect_deterministic_certificates_screen": int(all_replay_incorrect),
                "containment_violations_screen": int(all_replay_containment_viol),
                "incorrect_deterministic_certificates_small": int(small_incorrect),
                "containment_violations_small": int(small_containment_viol),
                "replay_kkt_all_pass": bool(replay_kkt_all_pass),
                "production_kkt_all_pass": bool(all_prod_kkt_pass),
            },
            "max_differences": max_diffs,
            "replay_kkt_maxima": {
                "stationarity_residual": float(max_replay_stationarity),
                "dual_min_eig_violation": float(max_replay_dual_violation),
                "complementarity": float(max_replay_complementarity),
            },
            "replay_technical_checks": replay_tsc,
            "replay_practical_gates": replay_gates,
            "decision": replay_decision,
            "failure_count": int(len(failures)),
            "resources": {
                "replay_wall_seconds": wall,
                "replay_cpu_user_seconds": replay_cpu_user,
                "replay_cpu_system_seconds": replay_cpu_sys,
                "replay_cpu_total_seconds": replay_cpu_total,
                "replay_cpu_core_hours_estimate": replay_cpu_total / 3600.0,
                "screen_cpu_total_seconds": screen_cpu,
                "combined_screen_plus_replay_cpu_total_seconds": screen_cpu + replay_cpu_total,
                "combined_screen_plus_replay_cpu_core_hours_estimate": combined_cpu_core_hours,
                "peak_rss_kb": int(ru1.ru_maxrss),
                "private_storage_bytes_before_replay_receipt": int(private_bytes_before_receipt),
                "private_storage_cap_bytes": STORAGE_CAP_BYTES,
                "gpu_hours": 0,
                "new_dataset_checkpoint_downloads": 0,
            },
            "verification_statement": (
                "Independent replay regenerated frozen parameters, synthetic data, operators, observed "
                "measurements/support radii, dense/low-rank/joint/separate coefficients, exact trust-region "
                "extrema/witnesses/KKT certificates, all 24 aggregate configuration cells, all 8 small "
                "exhaustive binary-support cells (all feasible completions contained), hidden-label mutation "
                "invariance across every non-unique cell, frozen practical gates and exact decision mapping "
                "without importing production scoring modules."
            ),
        }
        if write_receipt:
            REPLAY_RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        return receipt
    except Exception as exc:  # fail closed; preserve failure details in private receipt
        if write_receipt:
            write_blocked_receipt(str(exc), {"traceback": traceback.format_exc(), "failures": failures})
        raise


if __name__ == "__main__":
    receipt = run_replay(write_receipt=True)
    print(json.dumps({
        "status": receipt["status"],
        "failures": receipt["failures"][:10],
        "decision": receipt["decision"],
        "replayed_counts": receipt["replayed_counts"],
        "max_differences": receipt["max_differences"],
        "resources": receipt["resources"],
    }, indent=2, sort_keys=True))
    if receipt["status"] != "VERIFIED":
        raise SystemExit(2)
