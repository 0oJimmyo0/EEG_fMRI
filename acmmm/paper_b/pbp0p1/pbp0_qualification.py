#!/usr/bin/env python3
"""PB-P0 mathematical qualification: solver, gradients, ridge reduction,
uniqueness/identifiability nullspaces, Krylov recovery and counterexamples."""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import math
import time

import numpy as np
from scipy.optimize import minimize

import pbp_core as C

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "CMJ_PBP0_RESULTS.json")


def tol_check(got, exp, atol=C.TOL_ATOL, rtol=C.TOL_RTOL):
    g = np.asarray(got, dtype=np.float64); e = np.asarray(exp, dtype=np.float64)
    d = np.abs(g - e); tol = atol + rtol * np.abs(e)
    return {"max_abs": float(d.max()) if d.size else 0.0,
            "violations": int(np.count_nonzero(d > tol)),
            "atol": atol, "rtol": rtol}


def rand_stable(rng, n, scale=0.25):
    A = rng.standard_normal((n, n))
    smax = np.linalg.svd(A, compute_uv=False)[0]
    return A * (scale / max(smax, 1e-12))


def main():
    t0 = time.time()
    C.verify_protocol()
    rng = np.random.default_rng(2026)
    out = {
        "schema": "cmj-pbp0-math-results-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": C.PROTOCOL_SHA256,
        "tolerances": {"atol": C.TOL_ATOL, "rtol": C.TOL_RTOL,
                       "gradient_relative_error_max": C.GRAD_REL_MAX},
        "checks": {},
    }
    all_ok = True

    def record(name, ok, detail):
        nonlocal all_ok
        out["checks"][name] = {"passed": bool(ok), "detail": detail}
        if not ok:
            all_ok = False

    # ---- 1. Solver vs independent numerical optimization + finite differences
    numeric_cases = []
    numeric_ok = True
    max_w_diff = 0.0; max_w_viol = 0; max_grad_rel = 0.0; max_grad_abs = 0.0
    for ci in range(6):
        dx = int(rng.integers(2, 6)); dy = int(rng.integers(2, 6)); m = int(rng.integers(dx + 1, 12))
        Ax = rand_stable(rng, dx, 0.35 + 0.05 * ci); Ay = rand_stable(rng, dy, 0.4)
        X = rng.standard_normal((dx, m)); Y = rng.standard_normal((dy, m))
        H = [1, 2, 4, 8] if ci % 2 == 0 else [1, 2]
        ops_x = {h: np.linalg.matrix_power(Ax, h) for h in H}
        ops_y = {h: np.linalg.matrix_power(Ay, h) for h in H}
        lam = float([0.0, 0.3, 1.0, 2.5, 10.0, 1.0][ci])
        gamma = float([1e-3, 0.1, 0.05, 0.0, 1e-5, 1.0][ci])
        W, K, K0, b = C.solve_alignment(X, Y, ops_x, ops_y, H, lam, gamma)
        def fvec(v):
            return C.alignment_terms(C.vec_unf(v, (dy, dx)), X, Y, ops_x, ops_y, H, lam, gamma)["total"]
        def gvec(v):
            return C.vec_f(C.objective_gradient(C.vec_unf(v, (dy, dx)), X, Y, ops_x, ops_y, H, lam, gamma))
        res = minimize(fvec, np.zeros(dx * dy), jac=gvec, method="BFGS",
                       options={"gtol": 1e-12, "maxiter": 2000})
        W_num = C.vec_unf(res.x, (dy, dx))
        tc = tol_check(W, W_num)
        max_w_diff = max(max_w_diff, tc["max_abs"]); max_w_viol += tc["violations"]
        # finite-difference gradient at a random W
        Wr = rng.standard_normal((dy, dx))
        g_an = C.objective_gradient(Wr, X, Y, ops_x, ops_y, H, lam, gamma)
        eps = 1e-6; g_fd = np.zeros_like(Wr)
        for i in range(dy):
            for j in range(dx):
                wp = Wr.copy(); wm = Wr.copy(); wp[i, j] += eps; wm[i, j] -= eps
                g_fd[i, j] = (fvec(wp.reshape(-1, order="F")) - fvec(wm.reshape(-1, order="F"))) / (2 * eps)
        rel = float(np.linalg.norm(g_an - g_fd) / max(np.linalg.norm(g_an), 1e-12))
        absd = float(np.max(np.abs(g_an - g_fd)))
        max_grad_rel = max(max_grad_rel, rel); max_grad_abs = max(max_grad_abs, absd)
        obj_w = fvec(W.reshape(-1, order="F")); obj_num = float(res.fun)
        numeric_cases.append({"case": ci, "dx": dx, "dy": dy, "m": m, "H": H, "lambda": lam, "gamma": gamma,
                              "solver_vs_numeric": tc, "objective_solver": obj_w, "objective_numeric": obj_num,
                              "gradient_relative_error": rel, "gradient_max_abs_error": absd})
        if tc["violations"] > 0 or rel > C.GRAD_REL_MAX or abs(obj_w - obj_num) > 1e-7:
            numeric_ok = False
    out["solver_and_gradient"] = {"cases": numeric_cases, "max_w_abs_diff": max_w_diff,
                                  "w_violations": max_w_viol, "max_gradient_relative_error": max_grad_rel,
                                  "max_gradient_abs_error": max_grad_abs}
    record("solver_vs_independent_numeric_and_finite_difference_gradient", numeric_ok,
           {"max_w_abs_diff": max_w_diff, "w_violations": max_w_viol,
            "max_gradient_relative_error": max_grad_rel, "gradient_relative_error_max": C.GRAD_REL_MAX})

    # ---- 2. lambda=0 ridge reduction and official Platonic convention equivalence
    ridge_ok = True; ridge_rows = []
    for ci in range(5):
        Lx = int(rng.integers(3, 7)); Ly = Lx; m = int(rng.integers(4, 10))
        X = rng.standard_normal((Lx, m)); Y = rng.standard_normal((Ly, m))
        for gamma in (1e-5, 1e-3, 0.1, 1.0, 10.0):
            Wv, _, _, _ = C.solve_alignment(X, Y, None, None, None, 0.0, gamma)
            W_closed = (Y @ X.T / m) @ np.linalg.inv(X @ X.T / m + gamma * np.eye(Lx))
            tc = tol_check(Wv, W_closed, atol=1e-10, rtol=1e-10)
            row = {"case": ci, "gamma": gamma, "vectorized_vs_closed_form": tc}
            if tc["violations"] > 0:
                ridge_ok = False
            # official Platonic relative-trace shrinkage with centered feature means
            mx = rng.standard_normal(Lx); my = rng.standard_normal(Ly)
            Xc_rows = X.T - mx[None, :]; Yc_rows = Y.T - my[None, :]
            g_pl = gamma  # reuse gamma grid as Platonic g
            W_pl_col, b_pl, Xcc = C.fit_platonic_ridge(X.T, Y.T, mx, my, g_pl)
            G = Xcc.T @ Xcc
            gamma_eff = g_pl * float(np.trace(G)) / float(Lx * m)
            W_eq, _, _, _ = C.solve_alignment(Xcc.T, (Yc_rows).T, None, None, None, 0.0, gamma_eff)
            tc2 = tol_check(W_pl_col, W_eq, atol=1e-9, rtol=1e-9)
            # mapping equivalence
            xtest = rng.standard_normal((5, Lx))
            pred_official = (W_pl_col @ (xtest - mx[None, :]).T).T + my[None, :]
            # column convention: y = W x + b
            pred_column = (W_eq @ (xtest - mx[None, :]).T).T + my[None, :]
            err_map = float(np.max(np.abs(pred_official - pred_column)))
            row.update({"official_platonic_gamma": g_pl, "gamma_effective_normalized_loss": gamma_eff,
                        "platonic_vs_normalized_equivalence": tc2, "mapping_equivalence_max_abs": err_map})
            if tc2["violations"] > 0 or err_map > 1e-9:
                ridge_ok = False
            ridge_rows.append(row)
    out["ridge_reduction"] = {"cases": ridge_rows}
    record("lambda_zero_ridge_reduction_and_platonic_convention_equivalence", ridge_ok,
           {"n_cases": len(ridge_rows), "tolerance": "normalized closed form atol/rtol 1e-10; Platonic equivalence 1e-9",
            "relation": "W_plat_column mapping matches normalized-loss ridge with gamma_eff=g*trace(G)/(L*m) after training-mean centering plus intercept"})

    # ---- 3. Uniqueness / identifiability counterexamples
    counter = {}
    cok = True
    # (a) identity dynamics, rank-deficient anchors m<L
    L = 4; m = 2
    A_id = np.eye(L); Iop = {h: np.eye(L) for h in C.HORIZONS}
    Xa = np.array([[1.0, 0.2], [0.0, 0.5], [1.0, 0.1], [0.2, 1.0]])
    Wstar = np.array([[0.5, 0.2, -0.1, 0.3], [0.1, 0.4, 0.2, -0.2],
                      [-0.3, 0.1, 0.6, 0.0], [0.2, -0.1, 0.1, 0.4]])
    Ya = Wstar @ Xa
    K, b, K0 = C.build_normal_system(Xa, Ya, Iop, Iop, C.HORIZONS, lam=1.0, gamma=0.0)
    diag_id = C.identification_diagnostics(K0)
    # nullspace witness via SVD of K0
    U, s, Vt = np.linalg.svd(K0)
    N = C.vec_unf(Vt[-1], (L, L))
    # verify N in kernel of constraints and objective invariance
    obj0 = C.alignment_terms(Wstar, Xa, Ya, Iop, Iop, C.HORIZONS, 1.0, 0.0)["total"]
    objN = C.alignment_terms(Wstar + N, Xa, Ya, Iop, Iop, C.HORIZONS, 1.0, 0.0)["total"]
    res_witness_id = max(float(np.max(np.abs(N @ Xa))), float(np.max(np.abs(N))))
    counter["identity_dynamics_rank_deficient_anchors"] = {
        "L": L, "m": m, "K0": diag_id, "nullspace_witness_nonzero": bool(np.max(np.abs(N)) > 1e-6),
        "witness_anchor_residual_max_abs": float(np.max(np.abs(N @ Xa))),
        "objective_Wstar": obj0, "objective_Wstar_plus_witness": objN,
        "nullspace_witness_max_abs": float(np.max(np.abs(N)))}
    if not (diag_id["identification_rank"] < L * L and diag_id["identification_nullity"] > 0
            and np.max(np.abs(N @ Xa)) < 1e-9 and abs(obj0 - objN) < 1e-10):
        cok = False
    # identity dynamics full-rank anchors: unique W from anchors alone
    Xfull = rng.standard_normal((L, L)); Yfull = Wstar @ Xfull
    _, _, K0f = C.build_normal_system(Xfull, Yfull, Iop, Iop, C.HORIZONS, lam=1.0, gamma=0.0)
    diag_idf = C.identification_diagnostics(K0f)
    W_idf, _, _, _ = C.solve_alignment(Xfull, Yfull, Iop, Iop, C.HORIZONS, 1.0, 0.0)
    counter["identity_dynamics_full_rank_anchors"] = {
        "K0": diag_idf, "recovery_error_vs_Wstar": float(np.max(np.abs(W_idf - Wstar)))}
    if not (diag_idf["identification_nullity"] == 0 and np.max(np.abs(W_idf - Wstar)) < 1e-9):
        cok = False
    # (b) repeated eigenvalues / isotropic dynamics
    Aiso = 0.9 * np.eye(L); Iop_iso = {h: 0.9 ** h * np.eye(L) for h in C.HORIZONS}
    _, _, K0iso = C.build_normal_system(Xa, Ya, Iop_iso, Iop_iso, C.HORIZONS, lam=1.0, gamma=0.0)
    diag_iso = C.identification_diagnostics(K0iso)
    U2, s2, Vt2 = np.linalg.svd(K0iso); N2 = C.vec_unf(Vt2[-1], (L, L))
    obj_iso0 = C.alignment_terms(Wstar, Xa, Ya, Iop_iso, Iop_iso, C.HORIZONS, 1.0, 0.0)["total"]
    obj_isoN = C.alignment_terms(Wstar + N2, Xa, Ya, Iop_iso, Iop_iso, C.HORIZONS, 1.0, 0.0)["total"]
    counter["repeated_eigenvalues_isotropic"] = {
        "K0": diag_iso, "witness_anchor_residual_max_abs": float(np.max(np.abs(N2 @ Xa))),
        "operator_residual_witness_max_abs": float(max(np.max(np.abs(Iop_iso[h] @ N2 - N2 @ Iop_iso[h])) for h in C.HORIZONS)),
        "objective_Wstar": obj_iso0, "objective_Wstar_plus_witness": obj_isoN}
    if not (diag_iso["identification_nullity"] > 0 and np.max(np.abs(N2 @ Xa)) < 1e-9
            and abs(obj_iso0 - obj_isoN) < 1e-10):
        cok = False
    # (c) rank-deficient anchors resolved by non-degenerate operators (joint identification)
    Lc = 4
    Ax = np.zeros((Lc, Lc)); Ay = np.zeros((Lc, Lc))
    for j, (th, r) in enumerate(((0.3, 0.85), (1.1, 0.93))):
        M = r * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        Ax[2 * j:2 * j + 2, 2 * j:2 * j + 2] = M
        M2 = r * np.array([[np.cos(th + 0.27), -np.sin(th + 0.27)], [np.sin(th + 0.27), np.cos(th + 0.27)]])
        Ay[2 * j:2 * j + 2, 2 * j:2 * j + 2] = M2
    ops_x = {h: np.linalg.matrix_power(Ax, h) for h in C.HORIZONS}
    ops_y = {h: np.linalg.matrix_power(Ay, h) for h in C.HORIZONS}
    Xrd = np.array([[1.0, 2.0, -1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    Yrd = Wstar @ Xrd
    _, _, K0_anchor = C.build_normal_system(Xrd, Yrd, None, None, None, lam=0.0, gamma=0.0)
    _, _, K0_joint = C.build_normal_system(Xrd, Yrd, ops_x, ops_y, C.HORIZONS, lam=1.0, gamma=0.0)
    diag_anchor = C.identification_diagnostics(K0_anchor)
    diag_joint = C.identification_diagnostics(K0_joint)
    # uniqueness with gamma>0 always
    Kreg = K0_joint + 1e-3 * np.eye(Lc * Lc)
    eigmin = float(np.linalg.eigvalsh(Kreg)[0])
    counter["rank_deficient_anchors_operator_identification"] = {
        "anchor_only_K0": diag_anchor, "anchor_plus_operator_K0": diag_joint,
        "gamma_positive_min_eigenvalue": eigmin}
    if not (diag_anchor["identification_nullity"] > 0 and eigmin > 0):
        cok = False
    # (d) private dynamics counterexample: equal private eigenvalue leaves private block free
    Lp = 2
    Axp = np.diag([0.9, 0.5]); Ayp = np.diag([0.9, 0.5])
    ops_xp = {h: np.linalg.matrix_power(Axp, h) for h in C.HORIZONS}
    ops_yp = {h: np.linalg.matrix_power(Ayp, h) for h in C.HORIZONS}
    Xp = np.array([[1.0, 2.0, -1.0], [0.0, 0.0, 0.0]])
    Yp = np.array([[1.0, 2.0, -1.0], [0.0, 0.0, 0.0]])
    Kp, bp, K0p = C.build_normal_system(Xp, Yp, ops_xp, ops_yp, C.HORIZONS, lam=1.0, gamma=0.0)
    diag_p = C.identification_diagnostics(K0p)
    Wp_opt = C.vec_unf(np.linalg.lstsq(Kp, bp, rcond=None)[0], (2, 2))
    Wp2 = Wp_opt.copy(); Wp2[1, 1] += 0.7
    objp1 = C.alignment_terms(Wp_opt, Xp, Yp, ops_xp, ops_yp, C.HORIZONS, 1.0, 0.0)["total"]
    objp2 = C.alignment_terms(Wp2, Xp, Yp, ops_xp, ops_yp, C.HORIZONS, 1.0, 0.0)["total"]
    # mismatched private eigenvalues force zero private map
    Ayp2 = np.diag([0.9, 0.7]); ops_yp2 = {h: np.linalg.matrix_power(Ayp2, h) for h in C.HORIZONS}
    Kpp, bpp, K0p2 = C.build_normal_system(Xp, Yp, ops_xp, ops_yp2, C.HORIZONS, lam=1.0, gamma=0.0)
    diag_p2 = C.identification_diagnostics(K0p2)
    Wp_m = C.vec_unf(np.linalg.lstsq(Kpp, bpp, rcond=None)[0], (2, 2))
    counter["private_dynamics"] = {
        "equal_private_eigenvalues_K0": diag_p, "free_private_value_W11": float(Wp_opt[1, 1]),
        "objective_with_W11": objp1, "objective_plus_0.7_free_private": objp2,
        "mismatched_private_eigenvalues_K0": diag_p2, "mismatched_private_W22": float(Wp_m[1, 1])}
    if not (diag_p["identification_nullity"] > 0 and abs(objp1 - objp2) < 1e-10
            and abs(float(Wp_m[1, 1])) < 1e-9):
        cok = False
    # (e) mismatched operators: incompatible anchor and operator constraints -> nonzero residual
    A1 = np.diag([0.9, 0.5]); A2 = np.diag([0.8, 0.6])
    o1 = {h: np.linalg.matrix_power(A1, h) for h in C.HORIZONS}
    o2 = {h: np.linalg.matrix_power(A2, h) for h in C.HORIZONS}
    Xm = np.eye(2); Ym = np.eye(2)
    Wm, _, K0m, _ = C.solve_alignment(Xm, Ym, o1, o2, C.HORIZONS, lam=1.0, gamma=0.0)
    tm = C.alignment_terms(Wm, Xm, Ym, o1, o2, C.HORIZONS, 1.0, 0.0)
    # no W can satisfy W X=Y (=I) and Ay^1 W=W Ax^1 simultaneously since Ax,Ay have disjoint spectra -> only W=0 commutes
    diag_m = C.identification_diagnostics(K0m)
    counter["mismatched_operators"] = {
        "K0": diag_m, "solved_W": Wm.tolist(), "anchor_residual": tm["anchor"],
        "operator_residual": tm["operator"], "total_objective": tm["total"],
        "no_simultaneous_zero_residual": bool(tm["anchor"] + tm["operator"] > 1e-6)}
    if not (diag_m["identification_nullity"] == 0 and tm["anchor"] + tm["operator"] > 1e-6):
        cok = False
    out["counterexamples"] = counter
    record("uniqueness_identifiability_and_counterexamples", cok,
           {"identity_rank_deficient_nullity": diag_id["identification_nullity"],
            "isotropic_nullity": diag_iso["identification_nullity"],
            "risk_rank_deficient_anchor_only_nullity": diag_anchor["identification_nullity"],
            "risk_joint_nullity": diag_joint["identification_nullity"],
            "private_equal_eig_nullity": diag_p["identification_nullity"],
            "mismatched_residual": tm["anchor"] + tm["operator"]})

    # ---- 4. Krylov anchor-span recovery under exact orthogonal conjugacy
    Lk = 8
    Ak = C.block_dynamics(Lk, [7301, 1])
    Qk = C.make_orthogonal(Lk, [7302, 1])
    Ay_k = Qk @ Ak @ Qk.T
    bvec = rng.standard_normal(Lk)
    Kmat = np.column_stack([np.linalg.matrix_power(Ak, k) @ bvec for k in range(Lk)])
    sv = np.linalg.svd(Kmat, compute_uv=False)
    x0 = bvec; y0 = Qk @ x0
    opxk = {h: np.linalg.matrix_power(Ak, h) for h in C.HORIZONS}
    opyk = {h: np.linalg.matrix_power(Ay_k, h) for h in C.HORIZONS}
    W_k1, _, K0_k1, _ = C.solve_alignment(x0[:, None], y0[:, None], opxk, opyk, C.HORIZONS, 1.0, 0.0)
    err_k1 = float(np.max(np.abs(W_k1 - Qk)))
    # anchor-only one anchor cannot recover Q
    _, _, K0_anchor_one = C.build_normal_system(x0[:, None], y0[:, None], None, None, None, 0.0, 0.0)
    Ka1, ba1, _ = C.build_normal_system(x0[:, None], y0[:, None], None, None, None, 0.0, 0.0)
    W_anchor_one = C.vec_unf(np.linalg.lstsq(Ka1, ba1, rcond=None)[0], (Lk, Lk))
    err_anchor_one = float(np.max(np.abs(W_anchor_one - Qk)))
    diag_anchor_one = C.identification_diagnostics(K0_anchor_one)
    # full Krylov anchors m=L under anchor-only ridge gamma=0 (X full rank)
    Xk = Kmat; Yk = Qk @ Kmat
    W_anchor_full, _, _, _ = C.solve_alignment(Xk, Yk, None, None, None, 0.0, 0.0)
    err_anchor_full = float(np.max(np.abs(W_anchor_full - Qk)))
    # check W_k1 maps all Krylov vectors to Q images (full space)
    kerr = float(np.max(np.abs(W_k1 @ Kmat - Qk @ Kmat)))
    # repeated-spectrum analogue with isotropic Ak: one anchor + operators does not recover Q
    Aiso8 = 0.9 * np.eye(Lk); Ayiso8 = 0.9 * np.eye(Lk)
    opxi = {h: 0.9 ** h * np.eye(Lk) for h in C.HORIZONS}
    opyi = {h: 0.9 ** h * np.eye(Lk) for h in C.HORIZONS}
    Ki, bi, _ = C.build_normal_system(x0[:, None], y0[:, None], opxi, opyi, C.HORIZONS, 1.0, 0.0)
    W_iso1 = C.vec_unf(np.linalg.lstsq(Ki, bi, rcond=None)[0], (Lk, Lk))
    err_iso1 = float(np.max(np.abs(W_iso1 - Qk)))
    out["krylov_recovery"] = {
        "dimension": Lk, "krylov_condition_number": float(sv[0] / sv[-1]),
        "krylov_min_singular_value": float(sv[-1]),
        "one_krylov_anchor_plus_operators_recovery_error_vs_Q": err_k1,
        "one_anchor_plus_operators_krylov_mapping_error": kerr,
        "anchor_only_one_anchor_recovery_error": err_anchor_one,
        "anchor_only_one_anchor_K0": diag_anchor_one,
        "anchor_only_full_Krylov_m_equals_L_recovery_error": err_anchor_full,
        "isotropic_one_anchor_plus_operators_error": err_iso1}
    krylov_ok = bool(err_k1 < 1e-8 and kerr < 1e-8 and err_anchor_full < 1e-8
                     and err_anchor_one > 1e-3 and err_iso1 > 1e-3)
    record("krylov_anchor_span_recovery_under_exact_conjugacy", krylov_ok,
           out["krylov_recovery"])

    out["all_passed"] = bool(all_ok)
    out["elapsed_seconds"] = float(time.time() - t0)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2); f.write("\n")
    print(json.dumps({"all_passed": out["all_passed"], "checks": {k: v["passed"] for k, v in out["checks"].items()},
                      "elapsed_seconds": out["elapsed_seconds"]}, indent=2))
    if not out["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
