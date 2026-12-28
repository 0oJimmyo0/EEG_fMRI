#!/usr/bin/env python3
"""PB-R2C Task 1 — Independent derivation and synthetic verification of feasibility certificates.

Checks:
  1. Universal softmax gap bounds log(K) and LambertW((K-1)/e) across K in [2, 3, 5, 19, 50],
     verified against numerical optimization of the exact gap function max(z) - softmax(z).z.
  2. Sharp stationary threshold sqrt(W((K-1)/e) / lambda) for K=19, lambda=1/600 (~29.9094).
  3. Exact certificate gradient identity D = lambda||W||^2 - E[gap] - <W,gW> - b.gb.
  4. Synthetic cases cross-checked against explicit primal feasibility LP (scipy HiGHS):
       - Feasible constructed soft labels (D <= 0, LP feasible).
       - Incompatible targets (D > 0 certified, LP infeasible).
       - Convex mixture of feasible moments (feasible).
       - Near-boundary case (LP marginally feasible / infeasible).
       - Label permutation invariance.
       - Intercept gauge invariance b -> b + c*1.
       - Regularized optimum identity & residual-adjusted margin accounting.
"""
from __future__ import annotations

import math
import os
import resource
import sys
import time

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.sparse import csc_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbr2c_common as C  # noqa: E402
import pbr2b_common as B  # noqa: E402


def _solve_primal_feasibility_lp(U: np.ndarray, a: np.ndarray, M: np.ndarray, mq: np.ndarray):
    """Exact primal LP: find r_{jk} >= 0, sum_k r_{jk} = 1, sum_j a_j r_{jk} = mq_k, sum_j a_j r_{jk} u_j = M_k."""
    m, d = U.shape
    K = M.shape[0]
    n_var = m * K

    rows_i, cols_j, vals = [], [], []
    b_eq = []
    eq_idx = 0

    # 1. Row simplex: sum_k r_{jk} = 1
    for j in range(m):
        for k in range(K):
            rows_i.append(eq_idx)
            cols_j.append(j * K + k)
            vals.append(1.0)
        b_eq.append(1.0)
        eq_idx += 1

    # 2. Class marginal: sum_j a_j r_{jk} = mq_k (keep K-1 rows; last is implied by row sums)
    for k in range(K - 1):
        for j in range(m):
            rows_i.append(eq_idx)
            cols_j.append(j * K + k)
            vals.append(float(a[j]))
        b_eq.append(float(mq[k]))
        eq_idx += 1

    # 3. Feature moment: sum_j a_j r_{jk} u_{jl} = M_{kl}
    for k in range(K):
        for l in range(d):
            for j in range(m):
                rows_i.append(eq_idx)
                cols_j.append(j * K + k)
                vals.append(float(a[j] * U[j, l]))
            b_eq.append(float(M[k, l]))
            eq_idx += 1

    A_eq = csc_matrix((vals, (rows_i, cols_j)), shape=(eq_idx, n_var))
    b_eq_arr = np.asarray(b_eq, dtype=np.float64)
    c_zero = np.zeros(n_var, dtype=np.float64)
    res = linprog(c_zero, A_eq=A_eq, b_eq=b_eq_arr, bounds=(0.0, None), method="highs")
    max_resid = None
    if res.success and res.x is not None:
        max_resid = float(np.max(np.abs(A_eq @ res.x - b_eq_arr)))
    return {
        "feasible": bool(res.success),
        "status": int(res.status),
        "message": str(res.message),
        "max_eq_residual": max_resid,
    }


def _check_softmax_gap_bounds():
    results = {}
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261240])))
    for K in (2, 3, 5, 19, 50):
        b_logk = C.gap_bound_logk(K)
        b_lw = C.gap_bound_lambertw(K)
        # Theoretical maximizer: z_0 = 0, z_k = -(1 + W((K-1)/e)) for k >= 1
        t_star = 1.0 + b_lw
        z_star = np.zeros(K, dtype=np.float64)
        z_star[1:] = -t_star
        p_star = C.softmax_np(z_star[None, :])[0]
        gap_at_star = float(np.max(z_star) - np.dot(p_star, z_star))
        # Numeric check over 1D symmetric family
        ts = np.linspace(0.0, 10.0, 20001)
        vals = ((K - 1.0) * ts * np.exp(-ts)) / (1.0 + (K - 1.0) * np.exp(-ts))
        num_max_1d = float(np.max(vals))
        # Random + L-BFGS-B adversarial check in K-1 dim (fix z_0 = 0, z_k <= 0)
        best_rnd = 0.0
        for _ in range(2000):
            z = -np.abs(rng.normal(0.0, 2.5, size=K))
            z[0] = 0.0
            p = C.softmax_np(z[None, :])[0]
            g = float(np.max(z) - np.dot(p, z))
            if g > best_rnd:
                best_rnd = g
        def neg_gap(t):
            z = np.concatenate([[0.0], -t])
            p = C.softmax_np(z[None, :])[0]
            return -float(np.max(z) - np.dot(p, z))
        opt = minimize(neg_gap, np.full(K - 1, t_star + 0.3), bounds=[(0.0, None)] * (K - 1), method="L-BFGS-B")
        opt_gap = -float(opt.fun)
        results[str(K)] = {
            "logK": b_logk,
            "lambertw": b_lw,
            "t_star": t_star,
            "gap_at_t_star": gap_at_star,
            "gap_at_star_minus_lambertw": abs(gap_at_star - b_lw),
            "numeric_1d_grid_max": num_max_1d,
            "random_max_2000": best_rnd,
            "lbfgs_max": opt_gap,
            "all_le_lambertw": bool(
                gap_at_star <= b_lw + 1e-13
                and num_max_1d <= b_lw + 1e-12
                and best_rnd <= b_lw + 1e-13
                and opt_gap <= b_lw + 1e-10
            ),
            "lambertw_le_logK": bool(b_lw <= b_logk),
            "passed": bool(
                abs(gap_at_star - b_lw) <= 1e-13
                and num_max_1d <= b_lw + 1e-12
                and opt_gap <= b_lw + 1e-10
                and b_lw <= b_logk
            ),
        }
    return results


def main():
    t0 = time.perf_counter()
    c0 = time.process_time()
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261241])))

    gap_checks = _check_softmax_gap_bounds()
    thresholds = {
        "K": C.NUM_CLASSES,
        "lambda": C.CONST_LAMBDA,
        "lambertw_18_over_e": C.GAP_BOUND_LAMBERTW,
        "log_19": C.GAP_BOUND_LOGK,
        "sharp_stationary_threshold": C.NORM_THRESH_LAMBERTW,
        "weak_stationary_threshold": C.NORM_THRESH_LOGK,
        "sharp_matches_29_9094": bool(abs(C.NORM_THRESH_LAMBERTW - 29.909412655549698) < 1e-10),
    }

    # Small synthetic cases cross-checked with exact primal LP
    m, d, K = 30, 3, 5
    lam = C.CONST_LAMBDA
    U = rng.normal(0.0, 1.0, size=(m, d))
    a_unif = np.full(m, 1.0 / float(m), dtype=np.float64)
    a_dir = rng.dirichlet(np.ones(m))  # non-uniform weights tested separately for identity/invariance

    # Case 1: Feasible constructed soft labels (uniform weights matching fit_moment_gauge)
    Q_feas = C.softmax_np(rng.normal(0.0, 1.0, size=(m, K)))
    mq_feas = a_unif @ Q_feas
    M_feas = (Q_feas * a_unif[:, None]).T @ U
    fit_feas = B.fit_moment_gauge(U, M_feas, mq_feas, lam=lam)
    cert_feas = C.compute_certificate(fit_feas["W"], fit_feas["b"], U, a_unif, M_feas, mq_feas, lam=lam)
    lp_feas = _solve_primal_feasibility_lp(U, a_unif, M_feas, mq_feas)

    # Case 2: Strongly incompatible target (amplified centered cross-moment)
    mx = a_unif @ U
    S_feas = M_feas - np.outer(mq_feas, mx)
    M_incomp = 15.0 * S_feas + np.outer(mq_feas, mx)
    fit_incomp = B.fit_moment_gauge(U, M_incomp, mq_feas, lam=lam)
    cert_incomp = C.compute_certificate(fit_incomp["W"], fit_incomp["b"], U, a_unif, M_incomp, mq_feas, lam=lam)
    lp_incomp = _solve_primal_feasibility_lp(U, a_unif, M_incomp, mq_feas)

    # Case 3: Convex mixture of two feasible targets (SHRINK-like 0.5*Q + 0.5*mq)
    Q_mix = 0.5 * Q_feas + 0.5 * mq_feas[None, :]
    M_mix = (Q_mix * a_unif[:, None]).T @ U
    fit_mix = B.fit_moment_gauge(U, M_mix, mq_feas, lam=lam)
    cert_mix = C.compute_certificate(fit_mix["W"], fit_mix["b"], U, a_unif, M_mix, mq_feas, lam=lam)
    lp_mix = _solve_primal_feasibility_lp(U, a_unif, M_mix, mq_feas)

    # Case 4: Near-boundary case (push M slightly past feasibility)
    lo, hi = 1.0, 15.0
    for _ in range(20):
        mid = 0.5 * (lo + hi)
        if _solve_primal_feasibility_lp(U, a_unif, mid * S_feas + np.outer(mq_feas, mx), mq_feas)["feasible"]:
            lo = mid
        else:
            hi = mid
    M_bnd_feas = lo * S_feas + np.outer(mq_feas, mx)
    M_bnd_infeas = (hi * 1.15) * S_feas + np.outer(mq_feas, mx)
    fit_bf = B.fit_moment_gauge(U, M_bnd_feas, mq_feas, lam=lam)
    cert_bf = C.compute_certificate(fit_bf["W"], fit_bf["b"], U, a_unif, M_bnd_feas, mq_feas, lam=lam)
    fit_bi = B.fit_moment_gauge(U, M_bnd_infeas, mq_feas, lam=lam)
    cert_bi = C.compute_certificate(fit_bi["W"], fit_bi["b"], U, a_unif, M_bnd_infeas, mq_feas, lam=lam)
    lp_bf = _solve_primal_feasibility_lp(U, a_unif, M_bnd_feas, mq_feas)
    lp_bi = _solve_primal_feasibility_lp(U, a_unif, M_bnd_infeas, mq_feas)

    # Non-uniform weighted certificate identity check (Dirichlet a_dir)
    mq_dir = a_dir @ Q_feas
    M_dir = (Q_feas * a_dir[:, None]).T @ U
    cert_dir = C.compute_certificate(fit_feas["W"], fit_feas["b"], U, a_dir, M_dir, mq_dir, lam=lam)
    lp_dir = _solve_primal_feasibility_lp(U, a_dir, M_dir, mq_dir)

    # Case 5: Label permutation invariance
    perm = np.array([3, 0, 4, 1, 2])
    cert_perm = C.compute_certificate(
        fit_incomp["W"][perm], fit_incomp["b"][perm], U, a_unif, M_incomp[perm], mq_feas[perm], lam=lam
    )
    perm_check = {
        "D_abs_diff": abs(cert_perm["D_direct"] - cert_incomp["D_direct"]),
        "identity_err_diff": abs(cert_perm["identity_abs_err"] - cert_incomp["identity_abs_err"]),
        "passed": bool(abs(cert_perm["D_direct"] - cert_incomp["D_direct"]) < 1e-11),
    }

    # Case 6: Gauge invariance b -> b + c*1
    cert_gauge = C.compute_certificate(
        fit_incomp["W"], fit_incomp["b"] + 7.25, U, a_unif, M_incomp, mq_feas, lam=lam
    )
    gauge_check = {
        "shift": 7.25,
        "D_abs_diff": abs(cert_gauge["D_direct"] - cert_incomp["D_direct"]),
        "W_fro_diff": abs(cert_gauge["W_fro"] - cert_incomp["W_fro"]),
        "passed": bool(abs(cert_gauge["D_direct"] - cert_incomp["D_direct"]) < 1e-11),
    }

    all_passed = bool(
        all(v["passed"] for v in gap_checks.values())
        and thresholds["sharp_matches_29_9094"]
        and lp_feas["feasible"]
        and not cert_feas["certified_incompatible_direct"]
        and (not lp_incomp["feasible"])
        and cert_incomp["certified_incompatible_direct"]
        and cert_incomp["certified_incompatible_lambertw_adj"]
        and lp_mix["feasible"]
        and not cert_mix["certified_incompatible_direct"]
        and lp_bf["feasible"]
        and not cert_bf["certified_incompatible_direct"]
        and not lp_bi["feasible"]
        and cert_bi["certified_incompatible_direct"]
        and lp_dir["feasible"]
        and not cert_dir["certified_incompatible_direct"]
        and perm_check["passed"]
        and gauge_check["passed"]
        and max(
            cert_feas["identity_abs_err"],
            cert_incomp["identity_abs_err"],
            cert_mix["identity_abs_err"],
            cert_bf["identity_abs_err"],
            cert_bi["identity_abs_err"],
            cert_dir["identity_abs_err"],
        ) < 1e-11
    )

    out = {
        "schema": "pbr2c-task1-synthetic-v1",
        "numerical_environment": C.numerical_environment(),
        "softmax_gap_bounds": gap_checks,
        "thresholds": thresholds,
        "synthetic_cases": {
            "feasible_constructed": {"cert": cert_feas, "lp": lp_feas},
            "incompatible_15x_S": {"cert": cert_incomp, "lp": lp_incomp},
            "convex_mixture_feasible": {"cert": cert_mix, "lp": lp_mix},
            "boundary_feasible": {"scale_lo": lo, "cert": cert_bf, "lp": lp_bf},
            "boundary_infeasible": {"scale_hi": hi * 1.15, "cert": cert_bi, "lp": lp_bi},
            "nonuniform_dirichlet_feasible": {"cert": cert_dir, "lp": lp_dir},
        },
        "invariance_checks": {"label_permutation": perm_check, "intercept_gauge": gauge_check},
        "all_passed": all_passed,
        "runtime": {
            "wall_s": time.perf_counter() - t0,
            "cpu_s": time.process_time() - c0,
            "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
        },
    }
    out_path = os.path.join(C.PBR2C_STAGE_PUBLIC, "CMJ_PBR2C_TASK1_SYNTHETIC.json")
    C.save_json_atomic(out_path, out)
    print(f"PBR2C_TASK1_DONE all_passed={all_passed} wall={out['runtime']['wall_s']:.2f}s", flush=True)
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
