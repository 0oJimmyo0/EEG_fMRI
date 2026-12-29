#!/usr/bin/env python3
"""PB-R2D Task 1 — Mathematical and synthetic validation of barycentric projection.

Validates:
  1. Feasible identity (when mu_c <=_c nu_U, optimal objective == 0).
  2. Incompatible repair (strictly positive optimal objective, exact FW/dual gap).
  3. Cross-check against independent constrained QP solver (scipy SLSQP).
  4. Objective and gradient check vs central finite differences.
  5. Label permutation invariance & covariate translation gauge invariance.
  6. Exact zero-mass class handling (pi[k,:] = 0, no NaN/clipping).
  7. Soft-target equivalence: R_jk = pi_kj / a_j -> ordinary soft distillation
     objective/gradient/optimum matches moment formulation identically.
"""
from __future__ import annotations

import os
import resource
import sys
import time

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbr2d_common as C  # noqa: E402
import pbr2b_common as B  # noqa: E402


def _independent_slsqp_qp(U: np.ndarray, mq: np.ndarray, S_cross: np.ndarray, a: np.ndarray):
    """Independent reference solver using dense SLSQP on the small synthetic problem."""
    N, d = U.shape
    K = mq.shape[0]
    mu_u = a @ U
    C_tgt = mu_u[None, :] + S_cross / mq[:, None]

    def obj_grad(x):
        pi = x.reshape(K, N)
        ubar = (pi @ U) / mq[:, None]
        diff = ubar - C_tgt
        val = float(np.sum(mq * np.sum(diff * diff, axis=1)))
        grad = 2.0 * (diff @ U.T)
        return val, grad.reshape(-1)

    cons = []
    for k in range(K):
        def row_c(x, k_=k):
            return float(np.sum(x.reshape(K, N)[k_, :]) - mq[k_])
        cons.append({"type": "eq", "fun": row_c})
    for j in range(N - 1):
        def col_c(x, j_=j):
            return float(np.sum(x.reshape(K, N)[:, j_]) - a[j_])
        cons.append({"type": "eq", "fun": col_c})

    x0 = np.outer(mq, a).reshape(-1)
    res = minimize(obj_grad, x0, method="SLSQP", jac=True, bounds=[(0.0, None)] * (K * N), constraints=cons,
                   options={"ftol": 1e-12, "maxiter": 500})
    return {"success": bool(res.success), "obj": float(res.fun), "pi": res.x.reshape(K, N), "message": str(res.message)}


def main():
    t0 = time.perf_counter()
    c0 = time.process_time()
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261246])))

    N, d, K = 24, 3, 4
    U = rng.normal(0.0, 1.0, size=(N, d))
    a = np.full(N, 1.0 / float(N), dtype=np.float64)
    mu_u = a @ U

    # 1. Feasible case (constructed from actual softmax targets on U)
    Q_feas = B.softmax_np(rng.normal(0.0, 1.2, size=(N, K)))
    _, mq_f, S_f = B.compute_moments(U, Q_feas)
    sol_f = C.solve_barycentric_projection(U, mq_f, S_f, a=a, max_iter=500, rel_gap_tol=1e-8, abs_gap_tol=1e-9)

    # 2. Incompatible case (scale S by 8x so class barycenters lie far outside convex hull)
    S_inc = 8.0 * S_f
    sol_inc = C.solve_barycentric_projection(U, mq_f, S_inc, a=a, max_iter=C.FW_MAX_ITER, rel_gap_tol=C.QUAL_REL_GAP_TOL, abs_gap_tol=C.QUAL_ABS_GAP_TOL, keep_history=True)
    slsqp_inc = _independent_slsqp_qp(U, mq_f, S_inc, a)

    # 3. Gradient finite-difference check on objective
    pi_t = np.outer(mq_f, a)
    C_tgt = mu_u[None, :] + S_inc / mq_f[:, None]
    def phi(pi_):
        ubar = (pi_ @ U) / mq_f[:, None]
        diff = ubar - C_tgt
        return float(np.sum(mq_f * np.sum(diff * diff, axis=1)))
    diff_t = (pi_t @ U) / mq_f[:, None] - C_tgt
    g_an = 2.0 * (diff_t @ U.T)
    eps = 1e-6
    g_fd = np.zeros_like(g_an)
    for k in range(K):
        for j in range(N):
            p1 = pi_t.copy(); p1[k, j] += eps
            p2 = pi_t.copy(); p2[k, j] -= eps
            g_fd[k, j] = (phi(p1) - phi(p2)) / (2.0 * eps)
    grad_fd_err = float(np.max(np.abs(g_an - g_fd)))

    # 4. Label permutation invariance
    perm = np.array([2, 0, 3, 1])
    sol_perm = C.solve_barycentric_projection(U, mq_f[perm], S_inc[perm], a=a, max_iter=1000, rel_gap_tol=1e-7, abs_gap_tol=1e-9)
    perm_obj_diff = abs(sol_perm["obj_final"] - sol_inc["obj_final"])

    # 5. Covariate translation invariance (U -> U + shift leaves S, obj unchanged)
    U_shift = U + np.array([5.0, -3.0, 2.0])[None, :]
    sol_shift = C.solve_barycentric_projection(U_shift, mq_f, S_inc, a=a, max_iter=1000, rel_gap_tol=1e-7, abs_gap_tol=1e-9)
    shift_obj_diff = abs(sol_shift["obj_final"] - sol_inc["obj_final"])

    # 6. Zero-mass class handling (class 2 exactly zero)
    mq_z = np.array([0.4, 0.35, 0.0, 0.25], dtype=np.float64)
    S_z = np.vstack([S_inc[0], S_inc[1], np.zeros(d), S_inc[3]])
    S_z[3] = -(S_z[0] + S_z[1])  # keep sum_k S_k = 0
    sol_z = C.solve_barycentric_projection(U, mq_z, S_z, a=a, max_iter=C.FW_MAX_ITER, rel_gap_tol=C.QUAL_REL_GAP_TOL, abs_gap_tol=C.QUAL_ABS_GAP_TOL)

    # 7. Soft-target equivalence: R = pi^T / a matches ordinary soft distillation moment formulation
    R_rep = sol_inc["R"]  # (N, K)
    _, mq_r, S_r = B.compute_moments(U, R_rep)
    M_r = S_r + np.outer(mq_r, mu_u)
    W_test = rng.normal(0.0, 0.1, size=(K, d))
    b_test = np.concatenate([rng.normal(0.0, 0.1, size=K - 1), np.zeros(1)])
    # Ordinary CE with soft target R_rep
    logits = U @ W_test.T + b_test[None, :]
    lse = B.row_logsumexp(logits)
    p_s = B.softmax_np(logits)
    obj_ce = 0.5 * C.CONST_LAMBDA * float(np.sum(W_test ** 2)) + float(np.mean(lse - np.sum(R_rep * logits, axis=1)))
    gW_ce = C.CONST_LAMBDA * W_test + ((p_s - R_rep).T @ U) / float(N)
    gb_ce = np.mean(p_s - R_rep, axis=0)
    # Moment formulation with M_r, mq_r
    obj_mom, gW_mom, gb_mom, _ = B.moment_obj_grad(W_test, b_test, U, M_r, mq_r, C.CONST_LAMBDA)
    soft_equiv = {
        "mq_abs_err": float(np.max(np.abs(mq_r - mq_f))),
        "obj_abs_err": float(abs(obj_ce - obj_mom)),
        "gW_abs_err": float(np.max(np.abs(gW_ce - gW_mom))),
        "gb_abs_err": float(np.max(np.abs(gb_ce - gb_mom))),
        "passed": bool(
            np.max(np.abs(mq_r - mq_f)) < 1e-12
            and abs(obj_ce - obj_mom) < 1e-13
            and np.max(np.abs(gW_ce - gW_mom)) < 1e-13
            and np.max(np.abs(gb_ce - gb_mom)) < 1e-13
        ),
    }

    def _strip(s):
        return {k: v for k, v in s.items() if k not in ("pi", "R", "history")}

    all_passed = bool(
        sol_f["obj_final"] <= 1e-9
        and sol_inc["converged"]
        and sol_inc["obj_final"] > 0.1
        and slsqp_inc["success"]
        and abs(sol_inc["obj_final"] - slsqp_inc["obj"]) <= 1e-5
        and sol_inc["row_marginal_max_resid"] <= 1e-10
        and sol_inc["col_marginal_max_resid"] <= 1e-10
        and sol_inc["min_pi"] >= -1e-15
        and grad_fd_err <= 1e-7
        and perm_obj_diff <= 1e-5
        and shift_obj_diff <= 1e-5
        and sol_z["zero_mass_classes"] == [2]
        and float(np.max(np.abs(sol_z["pi"][2, :]))) == 0.0
        and soft_equiv["passed"]
    )

    out = {
        "schema": "pbr2d-task1-synthetic-v1",
        "numerical_environment": C.numerical_environment(),
        "feasible_case": _strip(sol_f),
        "incompatible_case": _strip(sol_inc),
        "slsqp_reference": {"success": slsqp_inc["success"], "obj": slsqp_inc["obj"], "obj_abs_diff": abs(sol_inc["obj_final"] - slsqp_inc["obj"])},
        "gradient_fd_max_abs_err": grad_fd_err,
        "invariance": {"permutation_obj_diff": perm_obj_diff, "translation_obj_diff": shift_obj_diff},
        "zero_mass_case": _strip(sol_z),
        "soft_target_equivalence": soft_equiv,
        "all_passed": all_passed,
        "runtime": {
            "wall_s": time.perf_counter() - t0,
            "cpu_s": time.process_time() - c0,
            "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
        },
    }
    C.save_json_atomic(os.path.join(C.PBR2D_STAGE_PUBLIC, "CMJ_PBR2D_TASK1_SYNTHETIC.json"), out)
    print(
        f"PBR2D_TASK1_DONE all_passed={all_passed} feas_obj={sol_f['obj_final']:.2e} "
        f"inc_obj={sol_inc['obj_final']:.6f} slsqp_diff={abs(sol_inc['obj_final']-slsqp_inc['obj']):.2e} "
        f"gap_fw={sol_inc['gap_fw']:.2e} wall={out['runtime']['wall_s']:.2f}s",
        flush=True,
    )
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
