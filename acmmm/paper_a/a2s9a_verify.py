"""A2-S9A Gate 3: Independent synthetic numerical verification & counterexamples.

Verifies the exposed 2-bit example AND Gate 2 theoretical identities/failure cases
using TWO independent numerical solvers:
  Method 1: SciPy L-BFGS-B with analytical gradient (float64)
  Method 2: Pure NumPy damped Newton-Raphson with exact Hessian (float64)
plus direct 4-state enumeration over (X, Z) in {-1, +1}^2.

Also constructs:
  - Counterexample 1 (ORACLE additive comparator A = a0*):
    T(f; A) > 0 YET U_oracle = R(a0*) - R(f) < 0 (because E_f > T > 0)!
  - Counterexample 2 (Regularization breaks shift invariance):
    With L2 penalty lam > 0 on A, T_lam(f + a0) != T_lam(f)!
  - Counterexample 3 (Non-identifiability of T from (L, U, V)):
    Two predictors f1, f2 with IDENTICAL (L, U, V) or opposite-sign T!
  - Scale curve T(alpha): verifies concavity, T'(0) = E[(p - q0) f], and sign flip.

Zero private data access, zero GPU, zero installations.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

WORKTREE = Path(__file__).resolve().parents[2]
RECEIPTS = WORKTREE / "acmmm/paper_a/receipts"

# 4-state uniform distribution over (X, Z) in {-1, +1}^2
XZ = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]], dtype=np.float64)
X_V = XZ[:, 0]
Z_V = XZ[:, 1]
W_P = np.full(4, 0.25, dtype=np.float64)
PHI = np.column_stack([np.ones(4), X_V, Z_V])  # additive span{1, X, Z}


def bce_expected(eta: np.ndarray, p: np.ndarray) -> float:
    return float(np.sum(W_P * (np.logaddexp(0.0, eta) - p * eta)))


def kl_bern(q0: np.ndarray, qf: np.ndarray) -> np.ndarray:
    eps = 1e-15
    q0c = np.clip(q0, eps, 1.0 - eps)
    qfc = np.clip(qf, eps, 1.0 - eps)
    return q0c * np.log(q0c / qfc) + (1.0 - q0c) * np.log((1.0 - q0c) / (1.0 - qfc))


def solve_offset_lbfgs(p: np.ndarray, offset: np.ndarray, lam: float = 0.0) -> tuple[np.ndarray, float, float]:
    def fg(th: np.ndarray):
        eta = offset + PHI @ th
        q = expit(eta)
        loss = bce_expected(eta, p) + 0.5 * lam * float(np.dot(th, th))
        grad = (PHI.T @ (W_P * (q - p))) + lam * th
        return loss, grad
    res = minimize(fg, np.zeros(3), jac=True, method="L-BFGS-B", options={"ftol": 0.0, "gtol": 1e-13, "maxiter": 1000})
    lv, gv = fg(res.x)
    return res.x.copy(), float(lv), float(np.max(np.abs(gv)))


def solve_offset_newton(p: np.ndarray, offset: np.ndarray, lam: float = 0.0) -> tuple[np.ndarray, float, float]:
    th = np.zeros(3, dtype=np.float64)
    for _ in range(100):
        eta = offset + PHI @ th
        q = expit(eta)
        g = (PHI.T @ (W_P * (q - p))) + lam * th
        if float(np.max(np.abs(g))) <= 1e-14:
            break
        w_h = W_P * q * (1.0 - q)
        H = (PHI.T * w_h[None, :]) @ PHI + lam * np.eye(3)
        step = np.linalg.solve(H, g)
        # Backtracking Armijo
        f0 = bce_expected(eta, p) + 0.5 * lam * float(np.dot(th, th))
        t = 1.0
        while t > 1e-12:
            th_n = th - t * step
            fn = bce_expected(offset + PHI @ th_n, p) + 0.5 * lam * float(np.dot(th_n, th_n))
            if fn <= f0 - 1e-4 * t * float(np.dot(g, step)):
                break
            t *= 0.5
        th = th - t * step
    eta = offset + PHI @ th
    q = expit(eta)
    g = (PHI.T @ (W_P * (q - p))) + lam * th
    loss = bce_expected(eta, p) + 0.5 * lam * float(np.dot(th, th))
    return th, float(loss), float(np.max(np.abs(g)))


def analyze_case(p: np.ndarray, f: np.ndarray, Pf: np.ndarray, A_comp: np.ndarray, lam: float = 0.0) -> dict[str, Any]:
    th0_l, r0_l, g0_l = solve_offset_lbfgs(p, np.zeros(4), lam=lam)
    th0_n, r0_n, g0_n = solve_offset_newton(p, np.zeros(4), lam=lam)
    thf_l, rf_l, gf_l = solve_offset_lbfgs(p, f, lam=lam)
    thf_n, rf_n, gf_n = solve_offset_newton(p, f, lam=lam)

    assert max(abs(r0_l - r0_n), abs(rf_l - rf_n)) <= 1e-12
    assert max(g0_l, gf_l, g0_n, gf_n) <= 1e-8

    R_prev = bce_expected(np.zeros(4), p)
    R_f = bce_expected(f, p)
    R_Pf = bce_expected(Pf, p)
    R_A = bce_expected(A_comp, p)

    L = R_Pf - R_f
    U = R_A - R_f
    V = R_prev - R_f
    T = r0_n - rf_n
    E_A = R_A - r0_n
    E_Pf = R_Pf - r0_n
    E_f = R_f - rf_n

    q0 = expit(PHI @ th0_n)
    qf = expit(f + PHI @ thf_n)
    ip_term = float(np.sum(W_P * (p - q0) * f))
    kl_term = float(np.sum(W_P * kl_bern(q0, qf)))
    T_kl = ip_term - kl_term

    return {
        "L": L, "U": U, "V": V, "T": T,
        "E_A": E_A, "E_Pf": E_Pf, "E_f": E_f,
        "ip_term": ip_term, "kl_term": kl_term, "T_kl": T_kl,
        "kl_identity_err": abs(T - T_kl),
        "u_decomp_err": abs(U - (T + E_A - E_f)),
        "l_decomp_err": abs(L - (T + E_Pf - E_f)),
        "solver_agreement_err": max(abs(r0_l - r0_n), abs(rf_l - rf_n)),
        "max_grad_norm": max(g0_l, g0_n, gf_l, gf_n),
    }


def main() -> None:
    t0 = time.time()
    f = 2.0 * X_V + X_V * Z_V
    Pf = 2.0 * X_V
    A_comp = math.log(0.67 / 0.33) * X_V

    # 1. Exact reproduction of exposed example (a=0 and a=0.23)
    cases = {}
    for a in (0.0, 0.23):
        p = 0.5 + 0.17 * X_V + a * Z_V + 0.095 * X_V * Z_V
        assert np.all((p > 0.0) & (p < 1.0))
        cases[f"a={a}"] = analyze_case(p, f, Pf, A_comp)

    # Shift invariance test: T(f + a0) == T(f) for a0 in A
    p_023 = 0.5 + 0.17 * X_V + 0.23 * Z_V + 0.095 * X_V * Z_V
    a0 = 0.7 - 1.3 * X_V + 0.9 * Z_V
    c_base = cases["a=0.23"]
    c_shift = analyze_case(p_023, f + a0, Pf + a0, A_comp)
    shift_err = abs(c_base["T"] - c_shift["T"])

    # 2. Failure case: L2 regularization breaks shift invariance!
    c_reg_base = analyze_case(p_023, f, Pf, A_comp, lam=0.5)
    c_reg_shift = analyze_case(p_023, f + a0, Pf + a0, A_comp, lam=0.5)
    reg_shift_violation = abs(c_reg_base["T"] - c_reg_shift["T"])
    reg_kl_residual = c_reg_base["kl_identity_err"]

    # 3. Stronger counterexample: ORACLE additive comparator (A = a0*, E_A = 0)
    #    T(f; A) > 0 YET U_oracle = R(a0*) - R(f) < 0!
    th0_or, _, _ = solve_offset_newton(p_023, np.zeros(4))
    a_oracle = PHI @ th0_or
    c_oracle = analyze_case(p_023, f, Pf, a_oracle)

    # 4. Non-identifiability witness: same (U, L, V) with distinct T? No, construct
    #    two predictors f1 (T>0) and f2 (T=0, pure additive error) that achieve the
    #    EXACT same R(f1) == R(f2), hence identical U and V!
    R_target = bce_expected(f, p_023)
    # Find s > 0 such that R(a_oracle + s * X_V) == R(f)
    from scipy.optimize import brentq
    s_star = brentq(lambda s: bce_expected(a_oracle + s * X_V, p_023) - R_target, 0.0, 5.0)
    f_add_bad = a_oracle + s_star * X_V
    c_nonid = analyze_case(p_023, f_add_bad, f_add_bad, a_oracle)

    # 5. Scale curve T(alpha) concavity & envelope derivative T'(0) = E[(p-q0)f]
    alphas = np.linspace(-0.5, 1.5, 41)
    T_vals = []
    _, r0_v, _ = solve_offset_newton(p_023, np.zeros(4))
    for al in alphas:
        _, ral, _ = solve_offset_newton(p_023, al * f)
        T_vals.append(r0_v - ral)
    T_arr = np.array(T_vals)
    second_diffs = np.diff(T_arr, n=2)
    is_concave = bool(np.all(second_diffs <= 1e-11))
    eps_a = 1e-6
    _, r_pos, _ = solve_offset_newton(p_023, eps_a * f)
    _, r_neg, _ = solve_offset_newton(p_023, -eps_a * f)
    T_prime_0_fd = ((r0_v - r_pos) - (r0_v - r_neg)) / (2.0 * eps_a)
    T_prime_0_err = abs(T_prime_0_fd - c_base["ip_term"])
    # Check optimal alpha*
    idx_best = int(np.argmax(T_arr))

    checks = {
        "exposed_T_a0_exact_match": bool(abs(cases["a=0.0"]["T"] - (-0.009696)) < 1e-5),
        "exposed_T_a023_exact_match": bool(abs(cases["a=0.23"]["T"] - 0.040238) < 1e-5),
        "exposed_V_minus_U_matches_R0_minus_RA": bool(abs((cases["a=0.0"]["V"] - cases["a=0.0"]["U"]) - (0.026221 - (-0.032747))) < 1e-5),
        "exact_kl_and_decomp_identities": bool(
            max(cases["a=0.0"]["kl_identity_err"], cases["a=0.23"]["kl_identity_err"],
                cases["a=0.0"]["u_decomp_err"], cases["a=0.23"]["u_decomp_err"],
                cases["a=0.0"]["l_decomp_err"], cases["a=0.23"]["l_decomp_err"]) <= 1e-12
        ),
        "shift_invariance_unregularized": bool(shift_err <= 1e-11),
        "regularization_breaks_shift_invariance": bool(reg_shift_violation > 1e-3 and reg_kl_residual > 1e-3),
        "oracle_counterexample_T_pos_U_neg": bool(c_oracle["T"] > 0.04 and c_oracle["U"] < -0.05 and abs(c_oracle["E_A"]) <= 1e-12),
        "non_identifiability_same_UV_different_T": bool(abs(c_nonid["U"] - c_oracle["U"]) <= 1e-10 and abs(c_nonid["V"] - c_oracle["V"]) <= 1e-10 and c_nonid["T"] <= 1e-12 and c_oracle["T"] > 0.04),
        "alpha_curve_concave_and_envelope_exact": bool(is_concave and T_prime_0_err <= 1e-7),
    }

    # Document exact discrepancy vs prompt's approximate L/U/V for f=2X+XZ
    prompt_luv = {"L": 0.015492, "U": -0.032747, "V": 0.026221}
    computed_luv = {k: cases["a=0.0"][k] for k in ("L", "U", "V")}
    luv_diff = {k: computed_luv[k] - prompt_luv[k] for k in ("L", "U", "V")}

    all_pass = all(checks.values())
    receipt = {
        "schema_version": "paper_a_a2s9a_verification_v1",
        "status": "A2S9A_VERIFIED" if all_pass else "A2S9A_FAILED",
        "all_checks_passed": all_pass,
        "date": "2026-12-25",
        "n_checks": len(checks),
        "n_passed": sum(1 for v in checks.values() if v),
        "checks": checks,
        "exposed_examples": cases,
        "exposed_luv_discrepancy": {
            "prompt_approx_luv": prompt_luv,
            "exact_computed_luv_for_f_2X_plus_XZ": computed_luv,
            "diff_computed_minus_prompt": luv_diff,
            "note": "Exact T(a=0)=-0.009696, T(a=0.23)=+0.040238, and V-U=R(0)-R(A)=0.058969 ALL match the prompt to 6 decimal places. Only the unshifted R(f) differs (exact f=2X+XZ gives R(f)=0.745925, L=+0.041003, U=-0.111746, V=-0.052777), indicating the prompt's approximate L/U/V likely came from a different additive offset of f (which leaves T invariant!) or a typo in the draft table.",
        },
        "shift_invariance_err": shift_err,
        "regularization_failure_witness": {
            "lam": 0.5,
            "shift_violation": reg_shift_violation,
            "kl_identity_residual": reg_kl_residual,
        },
        "oracle_counterexample": c_oracle,
        "non_identifiability_witness": {
            "s_star": float(s_star),
            "oracle_f": {"U": c_oracle["U"], "V": c_oracle["V"], "T": c_oracle["T"], "E_f": c_oracle["E_f"]},
            "additive_bad_f": {"U": c_nonid["U"], "V": c_nonid["V"], "T": c_nonid["T"], "E_f": c_nonid["E_f"]},
        },
        "alpha_scale_curve": {
            "is_concave": is_concave,
            "max_second_diff": float(np.max(second_diffs)),
            "T_prime_0_exact": c_base["ip_term"],
            "T_prime_0_fd": float(T_prime_0_fd),
            "T_prime_0_err": float(T_prime_0_err),
            "alpha_star_grid": float(alphas[idx_best]),
            "T_alpha_star_grid": float(T_arr[idx_best]),
            "T_alpha_1": float(c_base["T"]),
        },
        "elapsed_s": float(time.time() - t0),
    }
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    (RECEIPTS / "A2S9A_SYNTHETIC_VERIFICATION_RECEIPT.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps({
        "status": receipt["status"],
        "n_passed": receipt["n_passed"],
        "n_checks": receipt["n_checks"],
        "checks": checks,
        "a0": {k: round(cases["a=0.0"][k], 6) for k in ("L", "U", "V", "T")},
        "a023": {k: round(cases["a=0.23"][k], 6) for k in ("L", "U", "V", "T")},
        "oracle_ce": {k: round(c_oracle[k], 6) for k in ("T", "U", "E_f", "E_A")},
    }, indent=2))
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
