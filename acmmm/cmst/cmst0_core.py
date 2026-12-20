"""CMST-0 core: fixed affine ridge H_j, partial-measurement quadratic contrast,
exact trust-region extrema/witnesses, dense/low-rank coefficient routes, support radii,
block-average supervision, and isolated synthetic-screen generators/reference helpers.

Protocol: acmmm/paper_b/cmst/CMST_0_PROTOCOL_FREEZE.md
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import scipy.linalg

# Frozen protocol constants / tolerances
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
TRUST_DEFAULT_TOL = 1e-12

CMST_BASE_SEED = 20261221
CMST_PARAM_SEED = 20261222
CMST_SEEDS = tuple(range(30000, 30030))
SMALL_SEEDS = tuple(range(31000, 31008))

T_TARGET = 8
R_LATENT = 6
D_VIEW = 12
N_GROUPS = 24
GROUP_SIZE = 4
N_OBS = N_GROUPS * GROUP_SIZE
N_GROUPS_TRAIN = 16
N_GROUPS_TEST = 8
N_TRAIN_OBS = N_GROUPS_TRAIN * GROUP_SIZE
N_TEST_OBS = N_GROUPS_TEST * GROUP_SIZE
RIDGE_LAMBDA = 1.0
GROUP_WEIGHT = 0.7
OBS_WEIGHT = 0.7
TASK_ALPHA = 1.5
SCENARIO_SIGMAS = {
    "informative_view1_better": (0.30, 1.50),
    "reversed_view2_better": (1.50, 0.30),
    "no_signal": (0.90, 0.90),
}
BLOCK_SIZES = (1, 2, 4, 8)
CONDITIONS = ("full_train_partial_test", "partial_train_partial_test")


class InconsistentMeasurementsError(ValueError):
    """Raised when Az=c has no exact solution within frozen tolerance."""


# ---------------------------------------------------------------------------
# Fixed affine ridge readout operator H_j (train-only preprocessing)
# ---------------------------------------------------------------------------

def ridge_prediction_operator(
    X_train_raw: np.ndarray,
    X_test_raw: np.ndarray,
    lam: float = RIDGE_LAMBDA,
    standardize: bool = True,
) -> dict[str, Any]:
    """Compute H_j mapping training target columns to test predictions.

    Unpenalized intercept; train-only feature standardization (population std);
    λ penalizes feature weights only. Target values do not enter H_j.
    """
    Xtr_raw = np.asarray(X_train_raw, dtype=np.float64)
    Xte_raw = np.asarray(X_test_raw, dtype=np.float64)
    if Xtr_raw.ndim != 2 or Xte_raw.ndim != 2 or Xtr_raw.shape[1] != Xte_raw.shape[1]:
        raise ValueError("invalid feature shapes")
    if not (np.all(np.isfinite(Xtr_raw)) and np.all(np.isfinite(Xte_raw))):
        raise ValueError("non-finite features")
    if standardize:
        mu = np.mean(Xtr_raw, axis=0)
        sd = np.std(Xtr_raw, axis=0, ddof=0)
        sd = np.where(sd < STD_FLOOR, 1.0, sd)
    else:
        mu = np.zeros(Xtr_raw.shape[1], dtype=np.float64)
        sd = np.ones(Xtr_raw.shape[1], dtype=np.float64)
    Xtr = (Xtr_raw - mu) / sd
    Xte = (Xte_raw - mu) / sd
    n_tr = Xtr.shape[0]
    n_te = Xte.shape[0]
    mean_tr = np.mean(Xtr, axis=0)
    A = Xtr - mean_tr
    B = Xte - mean_tr
    d = Xtr.shape[1]
    # Unpenalized intercept: center targets/features; ridge weights on centered A.
    G = scipy.linalg.solve(A.T @ A + float(lam) * np.eye(d), A.T, assume_a="pos")
    # H = mean-prediction term + test-centered features * G * A.T * (I - mean projector)
    P = np.eye(n_tr, dtype=np.float64) - np.ones((n_tr, n_tr), dtype=np.float64) / float(n_tr)
    H = (np.ones((n_te, n_tr), dtype=np.float64) / float(n_tr)
         + B @ G @ P)
    H = np.asarray(H, dtype=np.float64)
    # Defensive exact row-sum check (affine intercept => constant targets predicted constantly).
    if np.max(np.abs(H @ np.ones(n_tr) - np.ones(n_te))) > 1e-8:
        raise RuntimeError("ridge prediction operator failed affine row-sum invariant")
    return {
        "H": H,
        "mu": mu,
        "sd": sd,
        "lam": float(lam),
        "standardize": bool(standardize),
        "n_train": int(n_tr),
        "n_test": int(n_te),
        "n_features": int(d),
    }


# ---------------------------------------------------------------------------
# Partial measurements, SVD min-norm completion, orthonormal nullspace
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MeasurementSystem:
    """Cached SVD/parameterization data derived only from A (no labels)."""

    A: np.ndarray
    s: np.ndarray
    U: np.ndarray | None
    Vt: np.ndarray | None
    rank: int
    N: np.ndarray
    A_pinv: np.ndarray
    rcond: float
    consistency_tol: float

    def parameterize(self, c: np.ndarray) -> dict[str, Any]:
        c = np.asarray(c, dtype=np.float64)
        if c.ndim != 1 or c.shape[0] != self.A.shape[0]:
            raise ValueError("c must be 1D with length A.shape[0]")
        if not np.all(np.isfinite(c)):
            raise ValueError("non-finite measurements")
        n = self.A.shape[1]
        if self.A.shape[0] == 0:
            if float(np.linalg.norm(c)) > self.consistency_tol:
                raise InconsistentMeasurementsError("non-zero c with zero measurement rows")
            a = np.zeros(n, dtype=np.float64)
            N = self.N
            resid = 0.0
        else:
            a = self.A_pinv @ c
            N = self.N
            if N.shape[1] > 0:
                a = a - N @ (N.T @ a)
            resid = float(np.linalg.norm(self.A @ a - c))
            scale = max(1.0, float(np.linalg.norm(c)))
            if resid > float(self.consistency_tol) * scale:
                raise InconsistentMeasurementsError(
                    f"inconsistent measurements: residual {resid} exceeds tolerance "
                    f"{self.consistency_tol * scale}"
                )
            if N.shape[1] > 0:
                nres = float(np.max(np.abs(self.A @ N)))
                if nres > max(float(self.consistency_tol), 1e-9) * max(1.0, float(np.max(np.abs(self.A)))):
                    raise RuntimeError(f"nullspace validation failed: ||AN||_max={nres}")
        return {
            "a": a,
            "N": N,
            "rank": self.rank,
            "null_dim": int(N.shape[1]),
            "singular_values": self.s,
            "residual": resid,
        }


def prepare_measurement_system(
    A: np.ndarray,
    rcond: float = SVD_RCOND,
    consistency_tol: float = CONSISTENCY_TOL,
) -> MeasurementSystem:
    """SVD/factorization cache for A; label-independent and reusable across c vectors."""
    A = np.asarray(A, dtype=np.float64)
    if A.ndim != 2:
        raise ValueError("A must be 2D")
    if not np.all(np.isfinite(A)):
        raise ValueError("non-finite A")
    n = A.shape[1]
    m = A.shape[0]
    if m == 0:
        return MeasurementSystem(
            A=A, s=np.zeros(0, dtype=np.float64), U=None, Vt=None, rank=0,
            N=np.eye(n, dtype=np.float64), A_pinv=np.zeros((n, 0), dtype=np.float64),
            rcond=float(rcond), consistency_tol=float(consistency_tol),
        )
    U, s, Vt = np.linalg.svd(A, full_matrices=True)
    if s.size == 0 or s[0] == 0.0:
        rank = 0
    else:
        rank = int(np.sum(s > float(rcond) * s[0]))
    if rank > 0:
        A_pinv = (Vt[:rank, :].T / s[:rank]) @ U[:, :rank].T
    else:
        A_pinv = np.zeros((n, m), dtype=np.float64)
    N_raw = np.asarray(Vt[rank:, :].T, dtype=np.float64)
    if N_raw.shape[1] != n - rank:
        raise RuntimeError("nullspace dimension mismatch")
    if N_raw.shape[1] > 0:
        N, _ = np.linalg.qr(N_raw)
    else:
        N = np.zeros((n, 0), dtype=np.float64)
    return MeasurementSystem(
        A=A, s=s, U=U, Vt=Vt, rank=rank, N=N, A_pinv=A_pinv,
        rcond=float(rcond), consistency_tol=float(consistency_tol),
    )


def partial_measurement_parameters(
    A: np.ndarray,
    c: np.ndarray,
    rcond: float = SVD_RCOND,
    consistency_tol: float = CONSISTENCY_TOL,
    system: MeasurementSystem | None = None,
) -> dict[str, Any]:
    """Given exact partial measurements A z = c, return a,N via SVD with fail-closed checks."""
    A = np.asarray(A, dtype=np.float64)
    if A.ndim != 2:
        raise ValueError("A must be 2D")
    if system is not None:
        if system.A.shape != A.shape or float(np.max(np.abs(system.A - A))) > 1e-12:
            raise ValueError("MeasurementSystem does not match A")
        return system.parameterize(c)
    sysm = prepare_measurement_system(A, rcond=rcond, consistency_tol=consistency_tol)
    return sysm.parameterize(c)


# ---------------------------------------------------------------------------
# Dense and exact low-rank quadratic contrast coefficients
# ---------------------------------------------------------------------------

def _symmetric(M: np.ndarray) -> np.ndarray:
    return 0.5 * (M + M.T)


def dense_extended_gap_observation(H1: np.ndarray, H2: np.ndarray) -> np.ndarray:
    """Build dense observation-level L_gap,obs = L1,obs^T L1,obs - L2,obs^T L2,obs."""
    H1 = np.asarray(H1, dtype=np.float64)
    H2 = np.asarray(H2, dtype=np.float64)
    n_tr = H1.shape[1]
    n_te = H1.shape[0]
    if H2.shape != H1.shape:
        raise ValueError("H1/H2 shape mismatch")
    I = np.eye(n_te, dtype=np.float64)
    L1 = np.hstack([-H1, I])
    L2 = np.hstack([-H2, I])
    return _symmetric(L1.T @ L1 - L2.T @ L2)


def dense_contrast_coefficients(
    H1: np.ndarray,
    H2: np.ndarray,
    A: np.ndarray,
    c: np.ndarray,
    T: int,
    precomputed: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Conventional dense extended-label contrast coefficients c0+2b^Tw+w^TMw."""
    H1 = np.asarray(H1, dtype=np.float64)
    H2 = np.asarray(H2, dtype=np.float64)
    n_tr, n_te = H1.shape[1], H1.shape[0]
    if n_tr != H2.shape[1] or n_te != H2.shape[0]:
        raise ValueError("H shape mismatch")
    n_labels = (n_tr + n_te) * T
    if A.shape[1] != n_labels:
        raise ValueError("A label width mismatch")
    if precomputed is not None:
        par = dict(precomputed)
        a, N = par["a"], par["N"]
    else:
        par = partial_measurement_parameters(A, c)
        a, N = par["a"], par["N"]
    # Explicit full dense extended label-space gap matrix (Kronecker identity equals
    # literal L_ext^T L_ext difference; dense reference forms the full matrix).
    G_obs = dense_extended_gap_observation(H1, H2)
    Gap_ext = np.kron(G_obs, np.eye(T, dtype=np.float64))
    denom = float(n_te * T)
    c0 = float(a @ (Gap_ext @ a) / denom)
    b = np.asarray(N.T @ (Gap_ext @ a) / denom, dtype=np.float64)
    M = _symmetric(np.asarray(N.T @ (Gap_ext @ N) / denom, dtype=np.float64))
    return {
        "c0": c0,
        "b": b,
        "M": M,
        "denom": denom,
        "a": a,
        "N": N,
        "rank": par["rank"],
        "null_dim": par["null_dim"],
        "measurement_residual": par["residual"],
    }


def lowrank_contrast_coefficients(
    H1: np.ndarray,
    H2: np.ndarray,
    A: np.ndarray,
    c: np.ndarray,
    T: int,
    precomputed: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Exact low-rank/test-test-cancellation coefficients without full label-space gap."""
    H1 = np.asarray(H1, dtype=np.float64)
    H2 = np.asarray(H2, dtype=np.float64)
    n_tr, n_te = H1.shape[1], H1.shape[0]
    n_labels = (n_tr + n_te) * T
    if A.shape[1] != n_labels:
        raise ValueError("A label width mismatch")
    if precomputed is not None:
        par = dict(precomputed)
        a, N = par["a"], par["N"]
    else:
        par = partial_measurement_parameters(A, c)
        a, N = par["a"], par["N"]
    d = N.shape[1]
    denom = float(n_te * T)
    a_tr = a[: n_tr * T].reshape(n_tr, T)
    a_te = a[n_tr * T :].reshape(n_te, T)
    if d == 0:
        c0 = float(sum(
            (H2 - H1) @ a_tr[:, t] @ (2 * a_te[:, t] - (H1 + H2) @ a_tr[:, t])
            for t in range(T)
        ) / denom)
        return {
            "c0": c0, "b": np.zeros(0), "M": np.zeros((0, 0)), "denom": denom,
            "a": a, "N": N, "rank": par["rank"], "null_dim": 0, "measurement_residual": par["residual"],
        }
    N_tr = N[: n_tr * T, :].reshape(n_tr, T, d)
    N_te = N[n_tr * T :, :].reshape(n_te, T, d)
    U = H2 - H1
    S = H1 + H2
    Ltrtr = -0.5 * (U.T @ S + S.T @ U)

    Uatr = U @ a_tr
    Satr = S @ a_tr
    c0 = float(np.sum(Uatr * (2.0 * a_te - Satr)) / denom)

    # Gradient of scalar Q(y)=sum_t (U y_tr,t)^T(2y_te,t-S y_tr,t) wrt y_tr,y_te
    g_tr = 2.0 * (U.T @ a_te) - (U.T @ S + S.T @ U) @ a_tr
    g_te = 2.0 * (U @ a_tr)
    g_w = (
        np.einsum("itd,it->d", N_tr, g_tr)
        + np.einsum("itd,it->d", N_te, g_te)
    )
    b = np.asarray(g_w / (2.0 * denom), dtype=np.float64)

    # M = N^T L_gap,ext N / denom using blocks; no explicit full label-space gap.
    Z_tr = (
        np.einsum("ij,jtd->itd", Ltrtr, N_tr)
        + np.einsum("ji,jtd->itd", U, N_te)
    )
    Z_te = np.einsum("ij,jtd->itd", U, N_tr)
    M = (
        np.einsum("itd,itf->df", N_tr, Z_tr)
        + np.einsum("itd,itf->df", N_te, Z_te)
    ) / denom
    M = _symmetric(np.asarray(M, dtype=np.float64))
    return {
        "c0": c0,
        "b": b,
        "M": M,
        "denom": denom,
        "a": a,
        "N": N,
        "rank": par["rank"],
        "null_dim": d,
        "measurement_residual": par["residual"],
        "U": U,
        "S": S,
    }


def dense_individual_risk_coefficients(
    H: np.ndarray,
    A: np.ndarray,
    c: np.ndarray,
    T: int,
    precomputed: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Dense coefficients for R_j(y)=y^T L_j^T L_j y/(n_test T)."""
    H = np.asarray(H, dtype=np.float64)
    n_tr, n_te = H.shape[1], H.shape[0]
    n_labels = (n_tr + n_te) * T
    if A.shape[1] != n_labels:
        raise ValueError("A width mismatch")
    if precomputed is not None:
        par = dict(precomputed)
        a, N = par["a"], par["N"]
    else:
        par = partial_measurement_parameters(A, c)
        a, N = par["a"], par["N"]
    L_obs = np.hstack([-H, np.eye(n_te, dtype=np.float64)])
    G_obs = _symmetric(L_obs.T @ L_obs)
    G_ext = np.kron(G_obs, np.eye(T, dtype=np.float64))
    denom = float(n_te * T)
    c0 = float(a @ (G_ext @ a) / denom)
    b = np.asarray(N.T @ (G_ext @ a) / denom, dtype=np.float64)
    M = _symmetric(np.asarray(N.T @ (G_ext @ N) / denom, dtype=np.float64))
    return {"c0": c0, "b": b, "M": M, "denom": denom, "a": a, "N": N}


# ---------------------------------------------------------------------------
# Exact trust-region solver for min_{||x||<=r} 2 g^T x + x^T A x
# ---------------------------------------------------------------------------

def trust_region_min(
    A: np.ndarray,
    g: np.ndarray,
    r: float,
    tol: float = TRUST_DEFAULT_TOL,
) -> dict[str, Any]:
    """Exact global minimum of φ(x)=x^T A x + 2 g^T x over ||x||_2 <= r (float64)."""
    A = np.asarray(A, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    r = float(r)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or g.shape != (A.shape[0],):
        raise ValueError("invalid trust-region dimensions")
    if r < 0 or not np.isfinite(r) or not np.all(np.isfinite(A)) or not np.all(np.isfinite(g)):
        raise ValueError("invalid trust-region input")
    d = A.shape[0]
    A_sym = _symmetric(A)
    if d == 0:
        return {
            "w": np.zeros(0), "value": 0.0, "mu": 0.0, "interior": True, "hard_case": False,
            "norm": 0.0, "primal_feasible": True, "stationarity_residual": 0.0,
            "dual_feasible": True, "complementarity": 0.0,
        }
    if r == 0.0:
        w = np.zeros(d)
        res = float(np.max(np.abs(g))) if d else 0.0
        return {
            "w": w, "value": 0.0, "mu": 0.0, "interior": True, "hard_case": False,
            "norm": 0.0, "primal_feasible": True, "stationarity_residual": res,
            "dual_feasible": True, "complementarity": 0.0,
        }
    vals, Q = np.linalg.eigh(A_sym)
    h = Q.T @ g
    scale = max(1.0, float(np.max(np.abs(vals))) if d else 1.0, float(np.linalg.norm(h, 2)))
    eig_tol = 1e-11 * scale
    h_tol = 1e-12 * scale
    r_tol = 1e-12 * max(1.0, r)

    def finish(x_rot: np.ndarray, mu: float, interior: bool, hard: bool) -> dict[str, Any]:
        w = Q @ x_rot
        val = float(np.dot(vals * x_rot, x_rot) + 2.0 * np.dot(h, x_rot))
        norm = float(np.linalg.norm(x_rot))
        resid = float(np.max(np.abs((A_sym + mu * np.eye(d)) @ w + g))) if d else 0.0
        dual_min_eig = float(np.linalg.eigvalsh(A_sym + mu * np.eye(d))[0]) if d else 0.0
        comp = float(abs(mu * (r - norm)))
        return {
            "w": w,
            "value": val,
            "mu": float(mu),
            "interior": bool(interior),
            "hard_case": bool(hard),
            "norm": norm,
            "primal_feasible": bool(norm <= r + 1e-8 * max(1.0, r)),
            "stationarity_residual": resid,
            "dual_feasible": bool(dual_min_eig >= -1e-8 * max(1.0, abs(mu), float(np.max(np.abs(vals))))),
            "complementarity": comp,
        }

    vmin = float(vals[0])
    pos_mask = vals > eig_tol
    zero_mask = np.abs(vals) <= eig_tol
    # Interior minimizer for PSD A with compatible range (or SPD A).
    if vmin >= -eig_tol:
        if not np.any(zero_mask & (np.abs(h) > h_tol)):
            x_int = np.zeros(d, dtype=np.float64)
            if np.any(pos_mask):
                x_int[pos_mask] = -h[pos_mask] / vals[pos_mask]
            if float(np.linalg.norm(x_int)) <= r + r_tol:
                # Ensure exact stationarity for zero eigen components (h~0).
                return finish(x_int, 0.0, True, False)
        # boundary root with shifted nonnegative vals, mu_low=0.
        mu_low = 0.0
        svals = np.maximum(vals, 0.0)
        zero_denom_mask = svals <= eig_tol
        h_zero_nonzero = bool(np.any(zero_denom_mask & (np.abs(h) > h_tol)))
        # If h on zero-curvature modes is nonzero, norm -> inf as tau -> 0+.
        tau = _secular_tau(svals, h, r)
        x_rot = -h / (svals + tau)
        return finish(x_rot, mu_low + tau, False, False)

    # Indefinite A: vmin < -eig_tol. Boundary or hard case with mu_low=-vmin.
    mu_low = -vmin
    min_mask = np.abs(vals - vmin) <= eig_tol
    h_min_norm = float(np.linalg.norm(h[min_mask]))
    svals = vals + mu_low
    svals = np.maximum(svals, 0.0)
    if h_min_norm <= h_tol:
        # Hard-case test: solve on non-minimal eigenspace at mu_low.
        x_nonmin = np.zeros(d, dtype=np.float64)
        nonmin_mask = ~min_mask
        if np.any(nonmin_mask):
            x_nonmin[nonmin_mask] = -h[nonmin_mask] / svals[nonmin_mask]
        norm0 = float(np.linalg.norm(x_nonmin))
        if norm0 <= r + r_tol:
            # Fill remaining norm in minimal eigenspace (negative curvature direction).
            rem = max(0.0, r * r - norm0 * norm0)
            x_rot = x_nonmin.copy()
            if rem > 0:
                idx_min = np.flatnonzero(min_mask)[0]
                x_rot[idx_min] += np.sqrt(rem)
            return finish(x_rot, mu_low, False, True)
        # norm0 > r: root with mu > mu_low (non-minimal directions shrink).
        tau = _secular_tau(svals, h, r)
        x_rot = -h / (svals + tau)
        return finish(x_rot, mu_low + tau, False, False)
    # h has nonzero component in min eigenspace: norm -> inf as tau->0+, unique tau>0.
    tau = _secular_tau(svals, h, r)
    x_rot = -h / (svals + tau)
    return finish(x_rot, mu_low + tau, False, False)


def _secular_tau(svals: np.ndarray, h: np.ndarray, r: float) -> float:
    """Solve ||h/(svals+tau)||_2 = r for tau>0 with svals>=0 (or tau=0 if possible)."""

    def norm_of(tau: float) -> float:
        denom = svals + tau
        # Avoid exact zero denominators at tau=0; nonzero h produces inf.
        if np.any(denom <= 0):
            return float("inf")
        return float(np.linalg.norm(h / denom))

    if r == 0.0:
        return float("inf")
    # Quick check tau=0 finite root.
    if np.all(svals > 0):
        n0 = norm_of(0.0)
        if n0 <= r:
            return 0.0
    # If denominators zero at tau=0 and corresponding h are zero, tau=0 might work:
    zero_mask = svals == 0
    if np.all(np.abs(h[zero_mask]) == 0):
        # finite limit at tau=0 from positive svals
        pos = svals > 0
        n0 = float(np.linalg.norm(h[pos] / svals[pos])) if np.any(pos) else 0.0
        if n0 <= r:
            return 0.0
    # Bracket tau_hi with norm<r. Norm strictly decreasing in tau.
    hi = max(1.0, float(r))
    safety = 0
    while norm_of(hi) > r:
        hi *= 2.0
        safety += 1
        if safety > 200:
            raise RuntimeError("secular equation bracketing failed")
    lo = 1e-15 * max(1.0, hi)
    # If norm at lo still <=r due all h zero? handle zero h separately.
    if float(np.linalg.norm(h)) == 0.0:
        return 0.0
    while norm_of(lo) < r:
        lo *= 0.1
        if lo < 1e-300:
            break
    # Bisection + Newton polish on f(tau)=1/||x(tau)|| - 1/r? Use monotone norm.
    target = r
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if norm_of(mid) > target:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-14 * max(1.0, hi):
            break
    tau = 0.5 * (lo + hi)
    # Newton polish on g(tau)=||x||^2 - r^2 derivative = -2 sum h_i^2/(svals_i+tau)^3
    for _ in range(5):
        if any(svals + tau <= 0):
            break
        x = -h / (svals + tau)
        val = float(np.dot(x, x) - r * r)
        deriv = float(-2.0 * np.sum((h * h) / (svals + tau) ** 3))
        if deriv == 0.0:
            break
        step = val / deriv
        new_tau = tau - step
        if new_tau <= 0:
            break
        tau = new_tau
        if abs(val) <= 1e-14 * max(1.0, r * r):
            break
    return float(max(tau, 0.0))


def quadratic_extrema_over_ball(
    M: np.ndarray,
    b: np.ndarray,
    c0: float,
    r: float,
    tol: float = TRUST_DEFAULT_TOL,
) -> dict[str, Any]:
    """Return exact min/max of c0+2b^Tw+w^TMw over ||w||<=r with witnesses/certs."""
    M = np.asarray(M, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if M.ndim != 2 or M.shape[0] != M.shape[1] or b.shape != (M.shape[0],):
        raise ValueError("quadratic dimension mismatch")
    min_res = trust_region_min(M, b, r, tol=tol)
    max_neg = trust_region_min(-M, -b, r, tol=tol)
    max_val = -max_neg["value"]
    L = float(c0 + min_res["value"])
    U = float(c0 + max_val)
    # Witness objective direct evaluation (from original M,b)
    wmin, wmax = min_res["w"], max_neg["w"]
    val_min_witness = float(c0 + 2.0 * np.dot(b, wmin) + wmin @ (M @ wmin)) if wmin.size else float(c0)
    val_max_witness = float(c0 + 2.0 * np.dot(b, wmax) + wmax @ (M @ wmax)) if wmax.size else float(c0)
    return {
        "min": L,
        "max": U,
        "w_min": wmin,
        "w_max": wmax,
        "min_solver": min_res,
        "max_solver": max_neg,
        "min_witness_objective": val_min_witness,
        "max_witness_objective": val_max_witness,
    }


# ---------------------------------------------------------------------------
# Bounds, certificates, dense/lowrank wrappers
# ---------------------------------------------------------------------------

def conservative_direct_contrast_bound(
    c0: float, b: np.ndarray, M: np.ndarray, r: float
) -> dict[str, Any]:
    b = np.asarray(b, dtype=np.float64)
    M = np.asarray(M, dtype=np.float64)
    nb = float(np.linalg.norm(b, 2))
    nspec = float(np.max(np.abs(np.linalg.eigvalsh(_symmetric(M))))) if M.size else 0.0
    rad = float(2.0 * nb * r + nspec * r * r)
    return {
        "min": float(c0 - rad),
        "max": float(c0 + rad),
        "c0": float(c0),
        "error_radius": rad,
        "norm_b": nb,
        "spectral_norm_M": nspec,
    }


def separate_individual_energy_ball_bounds(
    H1: np.ndarray,
    H2: np.ndarray,
    A: np.ndarray,
    c: np.ndarray,
    T: int,
    r: float,
    precomputed: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    r1 = dense_individual_risk_coefficients(H1, A, c, T, precomputed=precomputed)
    r2 = dense_individual_risk_coefficients(H2, A, c, T, precomputed=precomputed)
    e1 = quadratic_extrema_over_ball(r1["M"], r1["b"], r1["c0"], r)
    e2 = quadratic_extrema_over_ball(r2["M"], r2["b"], r2["c0"], r)
    return {
        "min": float(e1["min"] - e2["max"]),
        "max": float(e1["max"] - e2["min"]),
        "risk1_interval": [float(e1["min"]), float(e1["max"])],
        "risk2_interval": [float(e2["min"]), float(e2["max"])],
        "risk1_coeffs": r1,
        "risk2_coeffs": r2,
        "extrema1": e1,
        "extrema2": e2,
    }


def dense_joint_trust_region(
    H1: np.ndarray,
    H2: np.ndarray,
    A: np.ndarray,
    c: np.ndarray,
    T: int,
    r: float,
    precomputed: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    co = dense_contrast_coefficients(H1, H2, A, c, T, precomputed=precomputed)
    ext = quadratic_extrema_over_ball(co["M"], co["b"], co["c0"], r)
    return {"coeffs": co, "extrema": ext, "min": ext["min"], "max": ext["max"]}


def lowrank_joint_trust_region(
    H1: np.ndarray,
    H2: np.ndarray,
    A: np.ndarray,
    c: np.ndarray,
    T: int,
    r: float,
    precomputed: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    co = lowrank_contrast_coefficients(H1, H2, A, c, T, precomputed=precomputed)
    ext = quadratic_extrema_over_ball(co["M"], co["b"], co["c0"], r)
    return {"coeffs": co, "extrema": ext, "min": ext["min"], "max": ext["max"]}


def certificate_from_interval(
    L: float,
    U: float,
    cert_eps: float = CERT_EPS,
) -> int:
    """Return +1 (favors rep2), -1 (favors rep1), or 0 (abstain)."""
    if U < L - 1e-7:
        raise ValueError(f"invalid interval [{L},{U}]")
    if L > cert_eps:
        return 1
    if U < -cert_eps:
        return -1
    return 0


def full_label_contrast(
    H1: np.ndarray,
    H2: np.ndarray,
    Y_train: np.ndarray,
    Y_test: np.ndarray,
) -> float:
    """Exact finite-cohort Δ(Y) for scalar or vector targets (reference only)."""
    H1 = np.asarray(H1, dtype=np.float64)
    H2 = np.asarray(H2, dtype=np.float64)
    Ytr = np.asarray(Y_train, dtype=np.float64)
    Yte = np.asarray(Y_test, dtype=np.float64)
    if Ytr.ndim == 1:
        Ytr = Ytr[:, None]
    if Yte.ndim == 1:
        Yte = Yte[:, None]
    if Ytr.shape[0] != H1.shape[1] or Yte.shape[0] != H1.shape[0] or Ytr.shape[1] != Yte.shape[1]:
        raise ValueError("target/H shape mismatch")
    denom = float(Yte.shape[0] * Yte.shape[1])
    r1 = float(np.sum((Yte - H1 @ Ytr) ** 2) / denom)
    r2 = float(np.sum((Yte - H2 @ Ytr) ** 2) / denom)
    return r1 - r2


# ---------------------------------------------------------------------------
# Support-derived radii and block-average measurement construction
# ---------------------------------------------------------------------------

def block_radius_squared_from_mean(b: int, m: float) -> float:
    """Exact max squared deviation from constant mean m for [0,1]^b block sum=bm."""
    b = int(b)
    m = float(m)
    if b <= 0:
        raise ValueError("block size must be positive")
    # Clip tiny numerical drift only; reject materially out-of-support means.
    if m < -1e-9 or m > 1.0 + 1e-9:
        raise ValueError(f"observed block mean {m} outside [0,1]")
    m_c = min(1.0, max(0.0, m))
    s = b * m_c
    k_near = round(s)
    if abs(s - k_near) <= 1e-10:
        k = int(min(max(k_near, 0), b))
        f = 0.0
    else:
        k = int(np.floor(s))
        if k < 0:
            k = 0
        if k > b:
            k = b
        f = s - k
        if f < 0:
            f = 0.0
        if f > 1.0:
            f = 1.0
    rho2 = float(k + f * f - b * m_c * m_c)
    if rho2 < 0 and rho2 > -1e-9:
        rho2 = 0.0
    return max(0.0, rho2)


def support_radius_from_observed_blocks(
    block_sizes: Sequence[int], block_means: Sequence[float]
) -> float:
    if len(block_sizes) != len(block_means):
        raise ValueError("block size/mean length mismatch")
    total = sum(block_radius_squared_from_mean(b, m) for b, m in zip(block_sizes, block_means))
    return float(np.sqrt(max(0.0, total)))


@dataclass(frozen=True)
class ObservedBlockSupervision:
    """Certificate-visible observed data only (no hidden full labels stored)."""

    n_train_obs: int
    n_test_obs: int
    T: int
    block_size: int
    condition: str
    A: np.ndarray
    c: np.ndarray
    block_sizes: tuple[int, ...]
    radius: float
    measurement_system: MeasurementSystem | None = None


def block_average_measurement_matrix(
    n_train_obs: int,
    n_test_obs: int,
    T: int,
    block_size: int,
    condition: str,
) -> tuple[np.ndarray, list[int], list[np.ndarray]]:
    """Build exact measurement matrix A and block metadata (without labels)."""
    if T % block_size != 0:
        raise ValueError("T must be divisible by block_size")
    if condition not in CONDITIONS:
        raise ValueError("unknown condition")
    n_total = n_train_obs + n_test_obs
    n_labels = n_total * T
    rows: list[np.ndarray] = []
    sizes: list[int] = []
    row_indices: list[np.ndarray] = []

    def add_block(indices: np.ndarray, b: int) -> None:
        row = np.zeros(n_labels, dtype=np.float64)
        row[indices] = 1.0 / float(b)
        rows.append(row)
        sizes.append(int(b))
        row_indices.append(indices.astype(np.int64))

    if condition == "full_train_partial_test":
        # Exact coordinate constraints for all training entries.
        for obs in range(n_train_obs):
            for t in range(T):
                idx = np.array([obs * T + t], dtype=np.int64)
                add_block(idx, 1)
        # Block means for test observations.
        for obs in range(n_train_obs, n_total):
            for start in range(0, T, block_size):
                idx = np.arange(obs * T + start, obs * T + start + block_size, dtype=np.int64)
                add_block(idx, block_size)
    else:
        for obs in range(n_total):
            for start in range(0, T, block_size):
                idx = np.arange(obs * T + start, obs * T + start + block_size, dtype=np.int64)
                add_block(idx, block_size)
    A = np.vstack(rows) if rows else np.zeros((0, n_labels), dtype=np.float64)
    return A, sizes, row_indices


def make_observed_block_supervision_for_split(
    Y_hidden: np.ndarray,
    n_train_obs: int,
    block_size: int,
    condition: str,
    measurement_system: MeasurementSystem | None = None,
) -> ObservedBlockSupervision:
    """Build observed supervision from hidden labels for explicit train/test split.

    Hidden labels are used only to compute observed c; returned object stores only A,c,metadata.
    """
    Y = np.asarray(Y_hidden, dtype=np.float64)
    if Y.ndim != 2:
        raise ValueError("Y_hidden must be n_obs x T")
    n_total, T = Y.shape
    if n_train_obs <= 0 or n_train_obs >= n_total:
        raise ValueError("invalid train/test split")
    n_test_obs = n_total - n_train_obs
    if measurement_system is None:
        A, sizes, idxs = block_average_measurement_matrix(
            n_train_obs, n_test_obs, T, block_size, condition
        )
        system = prepare_measurement_system(A)
    else:
        system = measurement_system
        A = system.A
        sizes = [int(np.count_nonzero(np.abs(row) > 1e-12)) for row in A]
    z = Y.reshape(-1)
    c = A @ z
    # Every row is a normalized block mean (or exact entry mean), so c_i is its observed mean.
    radius = support_radius_from_observed_blocks(sizes, [float(v) for v in c])
    return ObservedBlockSupervision(
        n_train_obs=int(n_train_obs),
        n_test_obs=int(n_test_obs),
        T=int(T),
        block_size=int(block_size),
        condition=str(condition),
        A=A,
        c=c,
        block_sizes=tuple(int(s) for s in sizes),
        radius=radius,
        measurement_system=system,
    )


def solution_from_observed(
    H1: np.ndarray,
    H2: np.ndarray,
    obs: ObservedBlockSupervision,
) -> dict[str, Any]:
    """Certificate-visible wrapper computing both dense and low-rank exact solutions/bounds."""
    if not isinstance(obs, ObservedBlockSupervision):
        raise TypeError("certificate solver accepts only ObservedBlockSupervision")
    r = float(obs.radius)
    system = obs.measurement_system
    if system is None:
        system = prepare_measurement_system(obs.A)
    precomputed = system.parameterize(obs.c)
    dense = dense_joint_trust_region(H1, H2, obs.A, obs.c, obs.T, r, precomputed=precomputed)
    lowrank = lowrank_joint_trust_region(H1, H2, obs.A, obs.c, obs.T, r, precomputed=precomputed)
    direct = conservative_direct_contrast_bound(
        dense["coeffs"]["c0"], dense["coeffs"]["b"], dense["coeffs"]["M"], r
    )
    separate = separate_individual_energy_ball_bounds(H1, H2, obs.A, obs.c, obs.T, r, precomputed=precomputed)
    return {
        "radius": r,
        "dense": dense,
        "lowrank": lowrank,
        "direct": direct,
        "separate": separate,
        "min_norm_ranking": float(dense["coeffs"]["c0"]),
    }


# ---------------------------------------------------------------------------
# Exhaustive binary completions and sharp support extrema (small cases/reference)
# ---------------------------------------------------------------------------

def enumerate_feasible_binary_completions(
    A: np.ndarray,
    c: np.ndarray,
    n_labels: int,
    max_completions: int = 1_000_000,
    tol: float = 1e-9,
) -> np.ndarray:
    """Enumerate all binary z in {0,1}^n_labels satisfying A z = c (small cases).

    General exact enumeration via constraint block structure used in screen/small cases:
    A rows are treated as arbitrary linear equations; for tractability this implementation
    uses block-average structure by inferring disjoint constraint blocks when A rows are
    block means/identity. It rejects non-disjoint/ambiguous row supports.
    """
    A = np.asarray(A, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    m, n = A.shape
    if n != n_labels:
        raise ValueError("n_labels mismatch")
    # Identify rows that are normalized block averages on pairwise-disjoint supports.
    blocks: list[np.ndarray] = []
    covered = np.zeros(n, dtype=np.int64)
    for row_i in range(m):
        nz = np.flatnonzero(np.abs(A[row_i]) > 1e-12)
        if nz.size == 0:
            if abs(c[row_i]) > tol:
                raise ValueError("inconsistent zero row")
            continue
        vals = A[row_i, nz]
        if np.max(np.abs(vals - vals[0])) > 1e-10:
            raise ValueError("enumerator only supports uniform block-average/identity rows")
        # Normalize to sample mean representation: sum/nz.size==mean => scale = vals[0]*b
        scale = float(vals[0] * nz.size)
        if abs(scale - 1.0) > 1e-8:
            raise ValueError("row not normalized to block mean/exact entry")
        blocks.append(nz)
        covered[nz] += 1
    if np.any(covered != 1):
        raise ValueError("observed constraints must partition labels into disjoint blocks")
    # For each block derive feasible binary patterns matching observed sum c_i*b.
    choices: list[list[tuple[int, ...]]] = []
    offsets: list[int] = []
    for nz in blocks:
        # find corresponding c row via unique overlap
        row_indices = [i for i in range(m) if np.array_equal(np.flatnonzero(np.abs(A[i]) > 1e-12), nz)]
        if len(row_indices) != 1:
            raise ValueError("duplicate/ambiguous block row")
        ci = float(c[row_indices[0]])
        b = int(nz.size)
        s = ci * b
        k = int(round(s))
        if abs(s - k) > tol * max(1.0, b) or k < 0 or k > b:
            raise ValueError("block mean not compatible with binary labels")
        pats = [tuple(comb) for comb in combinations(range(b), k)]
        choices.append(pats)
        offsets.append(b)
    # recursive product
    total = 1
    for pats in choices:
        total *= len(pats)
        if total > max_completions:
            raise ValueError(f"exhaustive completions exceed cap {max_completions}: {total}")
    out = np.zeros((total, n), dtype=np.float64)
    # Fill slices row-wise via iterative product index
    for row_idx in range(total):
        rem = row_idx
        for bi, (nz, pats) in enumerate(zip(blocks, choices)):
            base = len(pats)
            sel = pats[rem % base]
            rem //= base
            if sel:
                out[row_idx, nz[list(sel)]] = 1.0
    # Verify constraints and binary range defensively (fail closed)
    if out.shape[0] and np.max(np.abs(out @ A.T - c[None, :])) > 1e-7:
        raise RuntimeError("enumerated completions violate A z=c")
    if np.any((out != 0.0) & (out != 1.0)):
        raise RuntimeError("non-binary completion generated")
    return out


def contrast_from_labels(
    H1: np.ndarray, H2: np.ndarray, n_train_obs: int, T: int, z_labels: np.ndarray
) -> np.ndarray:
    """Compute Δ for one or many stacked label vectors (shape n_labels or (m,n_labels))."""
    z = np.asarray(z_labels, dtype=np.float64)
    single = z.ndim == 1
    if single:
        z = z[None, :]
    n_tr = n_train_obs
    n_te = H1.shape[0]
    if z.shape[1] != (n_tr + n_te) * T:
        raise ValueError("label width mismatch")
    Ytr = z[:, : n_tr * T].reshape(z.shape[0], n_tr, T)
    Yte = z[:, n_tr * T :].reshape(z.shape[0], n_te, T)
    # prediction per batch: (m,n_te,T) = einsum('ij,mjt->mit', H, Ytr)
    pred1 = np.einsum("ij,mjt->mit", H1, Ytr)
    pred2 = np.einsum("ij,mjt->mit", H2, Ytr)
    denom = float(n_te * T)
    r1 = np.sum((Yte - pred1) ** 2, axis=(1, 2)) / denom
    r2 = np.sum((Yte - pred2) ** 2, axis=(1, 2)) / denom
    out = r1 - r2
    return out[0] if single else out


def exhaustive_support_reference(
    H1: np.ndarray,
    H2: np.ndarray,
    A: np.ndarray,
    c: np.ndarray,
    T: int,
    n_train_obs: int,
    max_completions: int = 1_000_000,
) -> dict[str, Any]:
    """Exact binary-support extrema via exhaustive enumeration (small cases only)."""
    n_tr = H1.shape[1]
    n_te = H1.shape[0]
    z_hidden_removed = np.zeros((n_tr + n_te) * T, dtype=np.float64)
    comps = enumerate_feasible_binary_completions(A, c, z_hidden_removed.size, max_completions=max_completions)
    vals = contrast_from_labels(H1, H2, n_train_obs, T, comps)
    return {
        "n_completions": int(comps.shape[0]),
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
        "values": vals,
        "completions": comps,
    }


# ---------------------------------------------------------------------------
# Frozen screen generator and isolated hidden-reference helpers
# ---------------------------------------------------------------------------

def build_frozen_parameters() -> dict[str, Any]:
    """Fixed loading matrices L1,L2,B,bias from CMST_PARAM_SEED and exact hashes."""
    rng = np.random.default_rng(CMST_PARAM_SEED)
    raw1 = rng.standard_normal((D_VIEW, R_LATENT))
    Q1, _ = np.linalg.qr(raw1)
    L1 = np.asarray(Q1[:, :R_LATENT], dtype=np.float64)
    raw2 = rng.standard_normal((D_VIEW, R_LATENT))
    Q2, _ = np.linalg.qr(raw2)
    L2 = np.asarray(Q2[:, :R_LATENT], dtype=np.float64)
    Braw = rng.standard_normal((T_TARGET, R_LATENT))
    B = np.asarray(Braw / np.linalg.norm(Braw, axis=1, keepdims=True), dtype=np.float64)
    bias = np.asarray(0.2 * rng.standard_normal(T_TARGET), dtype=np.float64)
    return {
        "L1": L1, "L2": L2, "B": B, "bias": bias,
        "param_seed": CMST_PARAM_SEED,
        "sha256": {
            "L1": hashlib.sha256(np.ascontiguousarray(L1).tobytes()).hexdigest(),
            "L2": hashlib.sha256(np.ascontiguousarray(L2).tobytes()).hexdigest(),
            "B": hashlib.sha256(np.ascontiguousarray(B).tobytes()).hexdigest(),
            "bias": hashlib.sha256(np.ascontiguousarray(bias).tobytes()).hexdigest(),
        },
    }


def generate_screen_base(seed: int) -> dict[str, np.ndarray]:
    """Generate per-seed latent/group/view-noise/target-uniform base arrays."""
    def rng(code: int) -> np.random.Generator:
        return np.random.default_rng([CMST_BASE_SEED, int(seed), int(code)])

    U_g = rng(10).standard_normal((N_GROUPS, R_LATENT)).astype(np.float64)
    E_obs = rng(11).standard_normal((N_OBS, R_LATENT)).astype(np.float64)
    U_y = rng(12).random((N_OBS, T_TARGET)).astype(np.float64)
    E_v1 = rng(13).standard_normal((N_OBS, D_VIEW)).astype(np.float64)
    E_v2 = rng(14).standard_normal((N_OBS, D_VIEW)).astype(np.float64)
    group_idx = np.arange(N_OBS) // GROUP_SIZE
    G = GROUP_WEIGHT * U_g[group_idx] + OBS_WEIGHT * E_obs
    return {"U_g": U_g, "E_obs": E_obs, "U_y": U_y, "E_v1": E_v1, "E_v2": E_v2, "G": G}


def generate_hidden_labels(base: Mapping[str, np.ndarray], scenario: str, params: Mapping[str, Any]) -> np.ndarray:
    """Isolated generator for hidden full binary labels (never passed to certificate solvers)."""
    if scenario not in SCENARIO_SIGMAS:
        raise ValueError("unknown scenario")
    U_y = np.asarray(base["U_y"], dtype=np.float64)
    G = np.asarray(base["G"], dtype=np.float64)
    if scenario == "no_signal":
        return (U_y < 0.5).astype(np.float64)
    logits = TASK_ALPHA * (G @ np.asarray(params["B"]).T) + np.asarray(params["bias"])[None, :]
    probs = 1.0 / (1.0 + np.exp(-logits))
    return (U_y < probs).astype(np.float64)


def generate_screen_views(
    base: Mapping[str, np.ndarray], scenario: str, params: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    if scenario not in SCENARIO_SIGMAS:
        raise ValueError("unknown scenario")
    G = np.asarray(base["G"], dtype=np.float64)
    sigma1, sigma2 = SCENARIO_SIGMAS[scenario]
    X1 = G @ np.asarray(params["L1"]).T + float(sigma1) * np.asarray(base["E_v1"], dtype=np.float64)
    X2 = G @ np.asarray(params["L2"]).T + float(sigma2) * np.asarray(base["E_v2"], dtype=np.float64)
    return np.asarray(X1, dtype=np.float64), np.asarray(X2, dtype=np.float64)


def compute_screen_ridge_operators(
    X1: np.ndarray, X2: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], dict[str, Any]]:
    fit1 = ridge_prediction_operator(X1[:N_TRAIN_OBS], X1[N_TRAIN_OBS:], lam=RIDGE_LAMBDA, standardize=True)
    fit2 = ridge_prediction_operator(X2[:N_TRAIN_OBS], X2[N_TRAIN_OBS:], lam=RIDGE_LAMBDA, standardize=True)
    return fit1["H"], fit2["H"], fit1, fit2


def build_small_case_operators_and_labels(seed: int) -> dict[str, Any]:
    """Frozen dedicated small exhaustive case (2 train + 1 test obs, T=8)."""
    rng_h = np.random.default_rng([CMST_BASE_SEED, int(seed), 98])
    delta1 = float(rng_h.uniform(-0.4, 0.4))
    delta2 = float(rng_h.uniform(-0.4, 0.4))
    if abs(delta1 - delta2) < 0.15:
        delta2 = float(np.clip(delta2 + 0.3 * (-1.0 if delta2 > delta1 else 1.0), -0.45, 0.45))
    H1 = np.array([[0.5 + delta1, 0.5 - delta1]], dtype=np.float64)
    H2 = np.array([[0.5 + delta2, 0.5 - delta2]], dtype=np.float64)
    rng_y = np.random.default_rng([CMST_BASE_SEED, int(seed), 99])
    Y_hidden = (rng_y.random((3, T_TARGET)) < 0.5).astype(np.float64)
    return {"seed": int(seed), "H1": H1, "H2": H2, "Y_hidden": Y_hidden, "delta1": delta1, "delta2": delta2}


def file_sha256(path: Any) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
