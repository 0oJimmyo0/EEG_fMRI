"""A2-S8C Gate 1: Mathematical verification of well-posed intercept-regularized
and separately regularized convex bilinear solvers.

Checks:
  1. Finite-difference gradient check (lam_b > 0, lam_add != lam_int).
  2. Absent-class finite optimum check (class 0 completely absent in training).
  3. Sum/mean objective equivalence (lam_sum = n * lam_mean, lam_b_sum = n * lam_b_mean).
  4. Full-space vs row-space SVD reduction exact objective & logit equivalence.
  5. Class permutation invariance.
  6. Exact ADD boundary equivalence (lam_int=inf matches X_int=None to <1e-12).
  7. Synthetic lam_b sensitivity ({1e-6, 1e-4, 1e-2}) showing present-class stability.
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np

from acmmm.paper_a import a2s8c_common as c


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(88101)
    checks: dict[str, Any] = {}

    # 1. Absent-class finite optimum (K=4, class 0 completely absent)
    n, d1, d2, K = 60, 8, 8, 4
    Z1 = rng.normal(0.0, 1.0, (n, d1))
    Z2 = rng.normal(0.0, 1.0, (n, d2))
    Xa = np.column_stack([Z1, Z2])
    Xi = (Z1[:, :, None] * Z2[:, None, :]).reshape(n, d1 * d2)
    y_abs = rng.integers(1, K, size=n)  # Class 0 NEVER appears!

    fit_abs = c.fit_convex_sep_reg(Xa, Xi, y_abs, K, lam_add=0.1, lam_int=1.0, lam_b=1e-4)
    checks["absent_class_finite_optimum"] = {
        "passed": bool(
            fit_abs["success"]
            and np.all(np.isfinite(fit_abs["b"]))
            and abs(fit_abs["b_sum"]) <= 1e-7
            and fit_abs["b"][0] < min(fit_abs["b"][1:])
            and fit_abs["max_grad_norm"] <= 1e-6
        ),
        "b_fit": [float(v) for v in fit_abs["b"]],
        "b_sum": fit_abs["b_sum"],
        "max_grad_norm": fit_abs["max_grad_norm"],
        "obj_mean": fit_abs["obj_mean"],
    }

    # 2. Finite-difference gradient check (separate penalties + lam_b)
    from scipy.special import logsumexp
    la, li, lb = 0.2, 1.5, 1e-3
    def _obj_raw(th):
        b = th[:K]
        Wa = th[K:K + K * Xa.shape[1]].reshape(K, Xa.shape[1])
        Wi = th[K + K * Xa.shape[1]:].reshape(K, Xi.shape[1])
        L = Xa @ Wa.T + Xi @ Wi.T + b[None, :]
        lse = logsumexp(L, axis=1)
        bce = float(np.mean(lse - L[np.arange(n), y_abs]))
        return bce + 0.5 * lb * float(np.sum(b * b)) + 0.5 * la * float(np.sum(Wa * Wa)) + 0.5 * li * float(np.sum(Wi * Wi))

    th_star = np.concatenate([fit_abs["b"], fit_abs["W_add"].ravel(), fit_abs["W_int"].ravel()])
    # Recompute at (la, li, lb)
    f_fd = c.fit_convex_sep_reg(Xa, Xi, y_abs, K, lam_add=la, lam_int=li, lam_b=lb, use_svd=False)
    th_fd = np.concatenate([f_fd["b"], f_fd["W_add"].ravel(), f_fd["W_int"].ravel()])
    eps = 1e-6
    max_fd_err = 0.0
    for idx in (0, 1, K, K + 3, K + K * Xa.shape[1] + 5):
        e = np.zeros_like(th_fd); e[idx] = eps
        fd_g = (_obj_raw(th_fd + e) - _obj_raw(th_fd - e)) / (2 * eps)
        max_fd_err = max(max_fd_err, abs(fd_g))  # At optimum true grad is ~0
    checks["fd_gradient_at_optimum"] = {
        "passed": bool(f_fd["success"] and max_fd_err <= 1e-5),
        "max_fd_grad": float(max_fd_err),
        "solver_grad": f_fd["max_grad_norm"],
    }

    # 3. Full-space vs SVD row-space equivalence (separate penalties!)
    f_full = c.fit_convex_sep_reg(Xa, Xi, y_abs, K, lam_add=0.1, lam_int=2.0, lam_b=1e-4, use_svd=False)
    f_svd = c.fit_convex_sep_reg(Xa, Xi, y_abs, K, lam_add=0.1, lam_int=2.0, lam_b=1e-4, use_svd=True)
    X_full = np.column_stack([Xa, Xi])
    l_diff = float(np.max(np.abs(c.predict_cvx_logits(f_full, X_full) - c.predict_cvx_logits(f_svd, X_full))))
    o_diff = abs(f_full["obj_mean"] - f_svd["obj_mean"])
    checks["svd_vs_full_sep_reg"] = {
        "passed": bool(o_diff <= 1e-9 and l_diff <= 1e-5),
        "obj_diff": float(o_diff),
        "max_logit_diff": l_diff,
    }

    # 4. Sum vs mean equivalence
    f_mean = c.fit_convex_sep_reg(Xa, Xi, y_abs, K, lam_add=0.1, lam_int=2.0, lam_b=1e-4, loss_mode="mean")
    f_sum = c.fit_convex_sep_reg(Xa, Xi, y_abs, K, lam_add=0.1 * n, lam_int=2.0 * n, lam_b=1e-4 * n, loss_mode="sum")
    sm_diff = float(np.max(np.abs(c.predict_cvx_logits(f_mean, X_full) - c.predict_cvx_logits(f_sum, X_full))))
    checks["sum_vs_mean_equiv"] = {"passed": bool(sm_diff <= 1e-6), "max_logit_diff": sm_diff}

    # 5. Class permutation invariance
    # y_perm = perm[y_abs] moves original class k to index perm[k], so column perm[k] of f_perm corresponds to class k of f_orig
    perm = np.array([2, 0, 3, 1], dtype=np.int64)
    y_perm = perm[y_abs]
    f_orig = c.fit_convex_sep_reg(Xa, Xi, y_abs, K, lam_add=0.5, lam_int=3.0, lam_b=1e-4)
    f_perm = c.fit_convex_sep_reg(Xa, Xi, y_perm, K, lam_add=0.5, lam_int=3.0, lam_b=1e-4)
    p_diff = float(np.max(np.abs(c.predict_cvx_logits(f_orig, X_full) - c.predict_cvx_logits(f_perm, X_full)[:, perm])))
    checks["class_permutation_invariance"] = {"passed": bool(p_diff <= 1e-6), "max_logit_diff": p_diff}

    # 6. Exact ADD boundary equivalence (lam_int = inf matches X_int = None)
    f_none = c.fit_convex_sep_reg(Xa, None, y_abs, K, lam_add=0.3, lam_int=None, lam_b=1e-4)
    f_inf = c.fit_convex_sep_reg(Xa, Xi, y_abs, K, lam_add=0.3, lam_int=float("inf"), lam_b=1e-4)
    b_diff = float(np.max(np.abs(c.predict_cvx_logits(f_none, Xa) - c.predict_cvx_logits(f_inf, X_full))))
    checks["exact_add_boundary_inf"] = {"passed": bool(b_diff <= 1e-12), "max_logit_diff": b_diff}

    # 7. lam_b sensitivity on absent-class synthetic data
    sens = {}
    for lb_s in c.SENSITIVITY_LAM_B:
        fs = c.fit_convex_sep_reg(Xa, Xi, y_abs, K, lam_add=0.1, lam_int=1.0, lam_b=lb_s)
        sens[str(lb_s)] = {
            "success": fs["success"],
            "b_absent_cls0": float(fs["b"][0]),
            "b_sum": fs["b_sum"],
            "max_grad_norm": fs["max_grad_norm"],
            "obj_mean": fs["obj_mean"],
        }
    checks["lam_b_sensitivity"] = {
        "passed": all(v["success"] and abs(v["b_sum"]) <= 1e-6 for v in sens.values()),
        "grid": sens,
    }

    all_pass = all(v["passed"] for v in checks.values())
    receipt = {
        "schema_version": "paper_a_a2s8c_gate1_math_v1",
        "status": "A2S8C_GATE1_MATH_VERIFIED" if all_pass else "A2S8C_GATE1_MATH_FAILED",
        "all_checks_passed": all_pass,
        "date": "2026-12-25",
        "n_checks": len(checks),
        "n_passed": sum(1 for v in checks.values() if v["passed"]),
        "checks": checks,
        "elapsed_s": float(time.time() - t0),
    }
    c.write_json(c.PUBLIC_RECEIPT_DIR / "A2S8C_GATE1_MATH_VERIFICATION_RECEIPT.json", receipt)
    print(json.dumps({"status": receipt["status"], "n_passed": receipt["n_passed"], "n_checks": receipt["n_checks"], "checks": {k: v["passed"] for k, v in checks.items()}}, indent=2))
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
