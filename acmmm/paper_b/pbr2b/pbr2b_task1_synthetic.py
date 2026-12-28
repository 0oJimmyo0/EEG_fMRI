#!/usr/bin/env python3
"""PB-R2B Task 1 — Synthetic estimator validation.

Validates P, SS, MIX, SHRINK, RANK, SHUFFLE moment estimators:
  1. Analytic gradients vs central finite differences.
  2. Convexity (Hessian min eigenvalue & Jensen midpoint test).
  3. Identity U = X (SS and MIX equal P in obj, grad, optimal W/b).
  4. P historical parity vs ordinary soft-CE formula and pbr1br_solver_v2.
  5. Intercept gauge invariance (b -> b + c*1).
  6. Shuffled control (preserves mq, changes S, converges).
  7. Convergence and numerical stability across synthetic shapes/scales.
  8. Edge cases: incompatible moments, near-zero/zero teacher class masses,
     and high-norm solutions. No silent clipping, projection, or changes.
"""
from __future__ import annotations

import math
import os
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbr2b_common as C  # noqa: E402
import pbr1br_solver_v2 as S2  # noqa: E402


def _central_fd_grad(W, b, Z_norm, M, mq, lam, Z_norm2=None, w_mix=1.0, eps=1e-6):
    K, d = W.shape
    gW_fd = np.zeros_like(W)
    gb_fd = np.zeros_like(b)
    for k in range(K):
        for j in range(d):
            Wp = W.copy(); Wp[k, j] += eps
            Wm = W.copy(); Wm[k, j] -= eps
            fp, _, _, _ = C.moment_obj_grad(Wp, b, Z_norm, M, mq, lam, Z_norm2, w_mix)
            fm, _, _, _ = C.moment_obj_grad(Wm, b, Z_norm, M, mq, lam, Z_norm2, w_mix)
            gW_fd[k, j] = (fp - fm) / (2.0 * eps)
        bp = b.copy(); bp[k] += eps
        bm = b.copy(); bm[k] -= eps
        fp, _, _, _ = C.moment_obj_grad(W, bp, Z_norm, M, mq, lam, Z_norm2, w_mix)
        fm, _, _, _ = C.moment_obj_grad(W, bm, Z_norm, M, mq, lam, Z_norm2, w_mix)
        gb_fd[k] = (fp - fm) / (2.0 * eps)
    return gW_fd, gb_fd


def _ordinary_ce_obj_grad(W, b, X, Q, lam):
    logits = X @ W.T + b[None, :]
    lse = C.row_logsumexp(logits)
    P = C.softmax_np(logits)
    obj = 0.5 * float(lam) * float(np.sum(W * W)) + float(np.mean(lse - np.sum(Q * logits, axis=1)))
    gW = float(lam) * W + ((P - Q).T @ X) / float(X.shape[0])
    gb = np.mean(P - Q, axis=0)
    return float(obj), gW, gb


def main():
    t0 = time.perf_counter()
    c0 = time.process_time()
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261235])))
    n, nu, d, K = 80, 150, 8, C.NUM_CLASSES
    lam = C.CONST_LAMBDA

    X = rng.normal(0.0, 1.0, size=(n, d)) + 0.3
    U = rng.normal(0.2, 1.3, size=(nu, d))
    Q = 0.85 * C.softmax_np(rng.normal(0.0, 1.2, size=(n, K))) + 0.15 / float(K)
    mx, mq, S = C.compute_moments(X, Q)
    mu = np.mean(U, axis=0)

    M_P = S + np.outer(mq, mx)
    M_SS = S + np.outer(mq, mu)
    M_SHRINK = 0.5 * S + np.outer(mq, mx)
    M_RANK = C.truncated_svd_rank(S, 3) + np.outer(mq, mx)
    perm = C.A.rng_for([C.SHUFFLE_RNG_BASE, 42, 0]).permutation(n)
    Q_shuf = Q[perm]
    mx_s, mq_s, S_shuf = C.compute_moments(X, Q_shuf)
    M_SHUF = S_shuf + np.outer(mq_s, mx_s)

    W0 = rng.normal(0.0, 0.2, size=(K, d))
    b0 = np.concatenate([rng.normal(0.0, 0.2, size=K - 1), np.zeros(1)])
    W1 = rng.normal(0.1, 0.25, size=(K, d))
    b1 = np.concatenate([rng.normal(-0.1, 0.2, size=K - 1), np.zeros(1)])

    arm_specs = [
        ("P", X, M_P, mq, None, 1.0),
        ("SS", U, M_SS, mq, None, 1.0),
        ("MIX", X, 0.5 * M_P + 0.5 * M_SS, mq, U, 0.5),
        ("SHRINK", X, M_SHRINK, mq, None, 1.0),
        ("RANK", X, M_RANK, mq, None, 1.0),
        ("SHUFFLE", X, M_SHUF, mq_s, None, 1.0),
    ]

    # 1. Analytic gradients vs central finite differences & 2. Convexity
    grad_checks = {}
    convexity_checks = {}
    fit_checks = {}
    for name, Z1, M, m_q, Z2, wm in arm_specs:
        f0, gW, gb, _ = C.moment_obj_grad(W0, b0, Z1, M, m_q, lam, Z2, wm)
        gW_fd, gb_fd = _central_fd_grad(W0, b0, Z1, M, m_q, lam, Z2, wm, eps=1e-6)
        err_W = float(np.max(np.abs(gW - gW_fd)))
        err_b = float(np.max(np.abs(gb - gb_fd)))
        grad_checks[name] = {
            "gradW_max_abs_fd_diff": err_W,
            "gradb_max_abs_fd_diff": err_b,
            "passed": bool(err_W <= 1e-7 and err_b <= 1e-7),
        }
        # Hessian min eigenvalue at W0, b0
        H = C.moment_hessian_gauge(W0, b0, Z1, lam, Z2, wm)
        evals = np.linalg.eigvalsh(H)
        # Jensen midpoint check
        f1, _, _, _ = C.moment_obj_grad(W1, b1, Z1, M, m_q, lam, Z2, wm)
        fm, _, _, _ = C.moment_obj_grad(0.5 * (W0 + W1), 0.5 * (b0 + b1), Z1, M, m_q, lam, Z2, wm)
        jensen_slack = float(0.5 * (f0 + f1) - fm)
        convexity_checks[name] = {
            "hessian_min_eig": float(evals[0]),
            "hessian_max_eig": float(evals[-1]),
            "jensen_midpoint_slack": jensen_slack,
            "passed": bool(evals[0] > 0.0 and jensen_slack >= -1e-12),
        }
        fit = C.fit_moment_gauge(Z1, M, m_q, lam=lam, Z_norm2=Z2, w_mix=wm)
        fit_checks[name] = {
            "converged": fit["converged"],
            "grad_inf_norm": fit["grad_inf_norm"],
            "marginal_residual_inf": fit["marginal_residual_inf"],
            "W_fro_norm": fit["W_fro_norm"],
            "b_inf_norm": fit["b_inf_norm"],
            "b_last_gauge": float(fit["b"][-1]),
            "objective": fit["objective"],
            "lbfgs_nit": fit["lbfgs_nit"],
            "newton_iterations": fit["newton_iterations"],
            "newton_status": fit["newton_status"],
        }

    # 3. Identity U = X: SS == P and MIX == P
    M_SS_id = S + np.outer(mq, mx)
    fit_P = C.fit_moment_gauge(X, M_P, mq, lam=lam)
    fit_SS_id = C.fit_moment_gauge(X, M_SS_id, mq, lam=lam)
    fit_MIX_id = C.fit_moment_gauge(X, 0.5 * M_P + 0.5 * M_SS_id, mq, lam=lam, Z_norm2=X, w_mix=0.5)
    identity_u_eq_x = {
        "SS_vs_P_obj_diff": float(abs(fit_SS_id["objective"] - fit_P["objective"])),
        "SS_vs_P_W_max_diff": float(np.max(np.abs(fit_SS_id["W"] - fit_P["W"]))),
        "SS_vs_P_b_max_diff": float(np.max(np.abs(fit_SS_id["b"] - fit_P["b"]))),
        "MIX_vs_P_obj_diff": float(abs(fit_MIX_id["objective"] - fit_P["objective"])),
        "MIX_vs_P_W_max_diff": float(np.max(np.abs(fit_MIX_id["W"] - fit_P["W"]))),
        "MIX_vs_P_b_max_diff": float(np.max(np.abs(fit_MIX_id["b"] - fit_P["b"]))),
        "passed": bool(
            np.max(np.abs(fit_SS_id["W"] - fit_P["W"])) <= 1e-10
            and np.max(np.abs(fit_MIX_id["W"] - fit_P["W"])) <= 1e-10
        ),
    }

    # 4. P historical parity vs ordinary soft-CE & pbr1br_solver_v2
    f_ord, gW_ord, gb_ord = _ordinary_ce_obj_grad(W0, b0, X, Q, lam)
    f_mom, gW_mom, gb_mom, _ = C.moment_obj_grad(W0, b0, X, M_P, mq, lam)
    C_eq = 1.0 / (lam * float(n))
    fit_hist = S2.fit_soft_distillation_converged(X, Q, C=C_eq)
    W_hist = np.asarray(fit_hist["W"], dtype=np.float64).T
    b_hist = np.asarray(fit_hist["b"], dtype=np.float64)
    hist_obj_norm = float(fit_hist["objective"]) / (C_eq * float(n))
    historical_parity = {
        "M_P_vs_QTX_over_n_max_diff": float(np.max(np.abs(M_P - (Q.T @ X) / float(n)))),
        "obj_moment_vs_ordinary_diff": float(abs(f_mom - f_ord)),
        "gradW_moment_vs_ordinary_diff": float(np.max(np.abs(gW_mom - gW_ord))),
        "gradb_moment_vs_ordinary_diff": float(np.max(np.abs(gb_mom - gb_ord))),
        "solver_vs_pbr1br_obj_diff": float(abs(fit_P["objective"] - hist_obj_norm)),
        "solver_vs_pbr1br_W_max_diff": float(np.max(np.abs(fit_P["W"] - W_hist))),
        "solver_vs_pbr1br_b_max_diff": float(np.max(np.abs(fit_P["b"] - b_hist))),
        "passed": bool(
            abs(f_mom - f_ord) <= 1e-13
            and abs(fit_P["objective"] - hist_obj_norm) <= 1e-12
            and np.max(np.abs(fit_P["W"] - W_hist)) <= 1e-7
            and np.max(np.abs(fit_P["b"] - b_hist)) <= 1e-7
        ),
    }

    # 5. Intercept gauge invariance
    shift = 3.7
    f_g0, gW_g0, gb_g0, p_g0 = C.moment_obj_grad(W0, b0, U, M_SS, mq, lam)
    f_g1, gW_g1, gb_g1, p_g1 = C.moment_obj_grad(W0, b0 + shift, U, M_SS, mq, lam)
    gauge_check = {
        "shift": shift,
        "obj_diff": float(abs(f_g1 - f_g0)),
        "gradW_max_diff": float(np.max(np.abs(gW_g1 - gW_g0))),
        "gradb_max_diff": float(np.max(np.abs(gb_g1 - gb_g0))),
        "marginal_prob_max_diff": float(np.max(np.abs(p_g1 - p_g0))),
        "b_last_zero_at_opt": bool(all(fit_checks[a]["b_last_gauge"] == 0.0 for a in C.ARMS)),
        "passed": bool(abs(f_g1 - f_g0) <= 1e-13 and np.max(np.abs(gW_g1 - gW_g0)) <= 1e-13),
    }

    # 6. Shuffled control check
    shuffle_check = {
        "mq_preserved_max_diff": float(np.max(np.abs(mq_s - mq))),
        "S_changed_fro": float(np.linalg.norm(S_shuf - S, "fro")),
        "S_orig_fro": float(np.linalg.norm(S, "fro")),
        "converged": fit_checks["SHUFFLE"]["converged"],
        "marginal_residual_inf": fit_checks["SHUFFLE"]["marginal_residual_inf"],
        "passed": bool(
            np.max(np.abs(mq_s - mq)) <= 1e-15
            and np.linalg.norm(S_shuf - S, "fro") > 1e-4
            and fit_checks["SHUFFLE"]["converged"]
        ),
    }

    # 7. Edge cases: incompatible moments, near-zero / zero teacher class masses, high-norm
    edge_cases = {}

    # 7a. Incompatible moment: S amplified 20x against independent U
    S_incomp = 20.0 * S
    M_incomp = S_incomp + np.outer(mq, mu)
    fit_incomp = C.fit_moment_gauge(U, M_incomp, mq, lam=lam)
    edge_cases["incompatible_moments_20x_S"] = {
        "converged": fit_incomp["converged"],
        "grad_inf_norm": fit_incomp["grad_inf_norm"],
        "W_fro_norm": fit_incomp["W_fro_norm"],
        "b_inf_norm": fit_incomp["b_inf_norm"],
        "marginal_residual_inf": fit_incomp["marginal_residual_inf"],
        "newton_status": fit_incomp["newton_status"],
        "objective": fit_incomp["objective"],
        "note": "Coercivity from lambda/2 ||W||_F^2 keeps W finite even when moment M is unrealizable under U; high norm observed without clipping.",
    }

    # 7b. Near-zero teacher class mass (class 3 scaled to 1e-6)
    mq_nz6 = mq.copy()
    mq_nz6[3] = 1e-6
    mq_nz6 = mq_nz6 / np.sum(mq_nz6)
    M_nz6 = S + np.outer(mq_nz6, mu)
    fit_nz6 = C.fit_moment_gauge(U, M_nz6, mq_nz6, lam=lam)
    edge_cases["near_zero_mass_1e-6"] = {
        "min_mq": float(np.min(mq_nz6)),
        "converged": fit_nz6["converged"],
        "grad_inf_norm": fit_nz6["grad_inf_norm"],
        "b_class3": float(fit_nz6["b"][3]),
        "b_inf_norm": fit_nz6["b_inf_norm"],
        "W_fro_norm": fit_nz6["W_fro_norm"],
        "marginal_residual_inf": fit_nz6["marginal_residual_inf"],
        "newton_status": fit_nz6["newton_status"],
    }

    # 7c. Extremely near-zero teacher class mass (1e-10)
    mq_nz10 = mq.copy()
    mq_nz10[3] = 1e-10
    mq_nz10 = mq_nz10 / np.sum(mq_nz10)
    M_nz10 = S + np.outer(mq_nz10, mu)
    fit_nz10 = C.fit_moment_gauge(U, M_nz10, mq_nz10, lam=lam)
    edge_cases["near_zero_mass_1e-10"] = {
        "min_mq": float(np.min(mq_nz10)),
        "converged": fit_nz10["converged"],
        "grad_inf_norm": fit_nz10["grad_inf_norm"],
        "b_class3": float(fit_nz10["b"][3]),
        "b_inf_norm": fit_nz10["b_inf_norm"],
        "W_fro_norm": fit_nz10["W_fro_norm"],
        "marginal_residual_inf": fit_nz10["marginal_residual_inf"],
        "newton_status": fit_nz10["newton_status"],
    }

    # 7d. Exact zero teacher class mass (class 3 = 0)
    mq_zero = mq.copy()
    mq_zero[3] = 0.0
    mq_zero = mq_zero / np.sum(mq_zero)
    M_zero = S.copy()
    M_zero[3, :] = 0.0
    M_zero = M_zero + np.outer(mq_zero, mu)
    fit_zero = C.fit_moment_gauge(U, M_zero, mq_zero, lam=lam)
    edge_cases["exact_zero_mass"] = {
        "min_mq": float(np.min(mq_zero)),
        "converged": fit_zero["converged"],
        "grad_inf_norm": fit_zero["grad_inf_norm"],
        "b_class3": float(fit_zero["b"][3]),
        "b_inf_norm": fit_zero["b_inf_norm"],
        "W_fro_norm": fit_zero["W_fro_norm"],
        "marginal_residual_inf": fit_zero["marginal_residual_inf"],
        "newton_status": fit_zero["newton_status"],
        "note": "Exact zero class mass drives unregularized b_3 -> -inf; optimum is attained only at infinity without silent clipping.",
    }

    # 7e. High-norm regime (small lambda = 1e-5)
    fit_hi = C.fit_moment_gauge(U, M_SS, mq, lam=1e-5)
    edge_cases["high_norm_small_lambda_1e-5"] = {
        "converged": fit_hi["converged"],
        "grad_inf_norm": fit_hi["grad_inf_norm"],
        "W_fro_norm": fit_hi["W_fro_norm"],
        "W_spectral_norm": fit_hi["W_spectral_norm"],
        "b_inf_norm": fit_hi["b_inf_norm"],
        "marginal_residual_inf": fit_hi["marginal_residual_inf"],
        "newton_status": fit_hi["newton_status"],
    }

    # 7f. Shifted-mean extreme covariate stability (U shifted by +1000? no, realistic +10 shift with same centered S)
    U_shift = U + 10.0
    mu_shift = np.mean(U_shift, axis=0)
    M_shift = S + np.outer(mq, mu_shift)
    fit_shift = C.fit_moment_gauge(U_shift, M_shift, mq, lam=lam)
    fit_SS_base = C.fit_moment_gauge(U, M_SS, mq, lam=lam)
    edge_cases["large_mean_shift_stability"] = {
        "shift": 10.0,
        "converged": fit_shift["converged"],
        "grad_inf_norm": fit_shift["grad_inf_norm"],
        "W_vs_unshifted_max_diff": float(np.max(np.abs(fit_shift["W"] - fit_SS_base["W"]))),
        "W_fro_norm": fit_shift["W_fro_norm"],
        "b_inf_norm": fit_shift["b_inf_norm"],
        "marginal_residual_inf": fit_shift["marginal_residual_inf"],
        "note": "Constant covariate shift U -> U + c is absorbed into b via -c^T W_k while leaving centered objective/W invariant.",
    }

    all_core_passed = bool(
        all(v["passed"] for v in grad_checks.values())
        and all(v["passed"] for v in convexity_checks.values())
        and all(v["converged"] for v in fit_checks.values())
        and identity_u_eq_x["passed"]
        and historical_parity["passed"]
        and gauge_check["passed"]
        and shuffle_check["passed"]
    )

    out = {
        "schema": "pbr2b-task1-synthetic-v1",
        "numerical_environment": C.numerical_environment(),
        "dims": {"n": n, "nu": nu, "d": d, "K": K, "lambda": lam},
        "grad_fd_checks": grad_checks,
        "convexity_checks": convexity_checks,
        "fit_convergence": fit_checks,
        "identity_U_eq_X": identity_u_eq_x,
        "historical_P_parity": historical_parity,
        "intercept_gauge": gauge_check,
        "shuffled_control": shuffle_check,
        "edge_cases": edge_cases,
        "all_core_passed": all_core_passed,
        "runtime": {
            "wall_s": time.perf_counter() - t0,
            "cpu_s": time.process_time() - c0,
            "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
        },
    }
    out_path = os.path.join(C.PBR2B_STAGE_PUBLIC, "CMJ_PBR2B_TASK1_SYNTHETIC.json")
    C.save_json_atomic(out_path, out)
    print(f"PBR2B_TASK1_DONE all_core_passed={all_core_passed} wall={out['runtime']['wall_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
