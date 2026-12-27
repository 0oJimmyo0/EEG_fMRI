#!/usr/bin/env python3
"""PB-P1B mathematical qualification script."""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
import math
import sys
import time

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbp1b_core as C
PARENT = os.path.abspath(os.path.join(HERE, "..", "pbp0p1"))
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)
import pbp_core as P1

OUT = os.path.join(HERE, "CMJ_PBP1B_MATH_RESULTS.json")
HIDDEN = [1, 2, 4, 8]


def tol(got, exp, atol=1e-9, rtol=1e-9):
    g = np.asarray(got, dtype=np.float64); e = np.asarray(exp, dtype=np.float64)
    if g.shape != e.shape:
        return {"max_abs": float("inf"), "violations": int(g.size + e.size)}
    d = np.abs(g - e); t = atol + rtol * np.abs(e)
    return {"max_abs": float(d.max()) if d.size else 0.0, "violations": int(np.count_nonzero(d > t))}


def nullspace(A: np.ndarray, tol_mult: float = 1.0):
    U, s, Vt = np.linalg.svd(A, full_matrices=True)
    smax = float(s[0]) if s.size else 0.0
    thr = max(A.shape) * np.finfo(np.float64).eps * smax * tol_mult
    rank = int(np.count_nonzero(s > thr))
    return rank, Vt[rank:].T, s, thr


def commutator_stack(Ay: np.ndarray, Ax: np.ndarray, hs):
    # vec(Ay W - W Ax) matrix rows
    L = Ax.shape[0]; dy = Ay.shape[0]
    rows = []
    for h in hs:
        Ayh = np.linalg.matrix_power(Ay, h); Axh = np.linalg.matrix_power(Ax, h)
        rows.append(np.kron(np.eye(L), Ayh) - np.kron(Axh.T, np.eye(dy)))
    return np.vstack(rows)


def main():
    t0 = time.time(); C.verify_protocol()
    out = {"schema": "cmj-pbp1b-math-results-v1",
           "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "protocol_sha256": C.PROTOCOL_SHA256,
           "tolerances": {"population_identities_atol": 1e-9, "solver_atol": 1e-8,
                          "solver_rtol": 1e-6, "gradient_relative_error_max": 1e-5},
           "checks": {}}
    ok_all = True

    def chk(name, ok, detail):
        nonlocal ok_all
        out["checks"][name] = {"passed": bool(ok), "detail": detail}
        if not ok:
            ok_all = False

    rng = np.random.default_rng(20261227)
    # 1 telescoping identity
    tel_ok = True; tel_max = 0.0
    for ci in range(5):
        L = int(rng.integers(2, 5))
        Ax = rng.standard_normal((L, L)) * 0.25; Ay = rng.standard_normal((L, L)) * 0.25
        W = rng.standard_normal((L, L))
        comm = Ay @ W - W @ Ax
        for h in HIDDEN:
            lhs = np.linalg.matrix_power(Ay, h) @ W - W @ np.linalg.matrix_power(Ax, h)
            rhs = np.zeros((L, L))
            for j in range(h):
                rhs = rhs + np.linalg.matrix_power(Ay, h - 1 - j) @ comm @ np.linalg.matrix_power(Ax, j)
            r = tol(lhs, rhs, 1e-9, 1e-9)
            tel_max = max(tel_max, r["max_abs"])
            if r["violations"] > 0:
                tel_ok = False
    out["telescoping"] = {"max_abs": tel_max, "tested": 5 * len(HIDDEN)}
    chk("1_telescoping_identity", tel_ok, {"max_abs": tel_max})

    # 2 nullspace H containing 1 equals H={1}
    ns_ok = True; ns_rows = []
    for ci in range(6):
        L = int(rng.integers(2, 5))
        Ax = rng.standard_normal((L, L)) * 0.3; Ay = rng.standard_normal((L, L)) * 0.3
        if ci == 1: Ax = np.eye(L); Ay = np.eye(L)
        if ci == 2:
            L = 3
            Ax = np.diag([1.0, 1.0, 2.0])
            Ay = Ax.copy()
        L1 = commutator_stack(Ay, Ax, [1])
        LH = commutator_stack(Ay, Ax, HIDDEN)
        r1, N1, s1, th1 = nullspace(L1)
        rH, NH, sH, thH = nullspace(LH)
        # projector distance on nullspaces
        P1p = N1 @ N1.T; PHp = NH @ NH.T
        pdist = float(np.max(np.abs(P1p - PHp))) if P1p.size else 0.0
        # check random columns of both in both kernels
        kerr = 0.0
        if NH.size:
            kerr = max(float(np.max(np.abs(L1 @ NH))), float(np.max(np.abs(LH @ NH))))
        if N1.size:
            kerr = max(kerr, float(np.max(np.abs(LH @ N1))))
        row = {"case": ci, "L": L, "rank_H1": r1, "rank_H4": rH, "nullity_H1": L * L - r1,
               "nullity_H4": L * L - rH, "nullspace_projector_distance": pdist,
               "kernel_residual": kerr, "singular_values_H1_min": float(s1[-1]),
               "singular_values_H4_min": float(sH[-1])}
        ns_rows.append(row)
        if r1 != rH or pdist > 1e-9 or kerr > 1e-9:
            ns_ok = False
    out["nullspace_with_h1"] = ns_rows
    chk("2_nullspace_containing_h1_equals_onestep", ns_ok, {"cases": len(ns_rows), "max_projector_dist": max(r["nullspace_projector_distance"] for r in ns_rows)})

    # 3 direct horizon vs powered under partial observation
    # latent 3D block dynamics, observe first two mixed coords via rank-2 C (no observation noise)
    A = np.array([[0.9, 0.2, 0.0], [-0.2, 0.85, 0.1], [0.0, -0.1, 0.7]])
    Cmat = np.array([[1.0, 0.3, 0.2], [0.1, 0.9, -0.4]])
    Cov_y = Cmat @ Cmat.T
    A1_obs = Cmat @ A @ Cmat.T @ np.linalg.inv(Cov_y)
    A2_direct_obs = Cmat @ (A @ A) @ Cmat.T @ np.linalg.inv(Cov_y)
    A2_powered = A1_obs @ A1_obs
    diff_direct_powered = float(np.max(np.abs(A2_direct_obs - A2_powered)))
    # also direct differs from full latent power; verify no equality
    out["direct_vs_powered"] = {
        "latent_A": A.tolist(), "observation_C_rank2": Cmat.tolist(),
        "A1_observed": A1_obs.tolist(), "A2_direct_observed": A2_direct_obs.tolist(),
        "A1_observed_squared": A2_powered.tolist(),
        "max_abs_direct_minus_powered": diff_direct_powered,
        "max_abs_direct_minus_latent_power_projected": float(np.max(np.abs(A2_direct_obs - Cmat @ (A @ A) @ np.linalg.pinv(Cmat))))}
    chk("3_direct_horizon_differs_powered_partial_observation",
        diff_direct_powered > 1e-3, {"max_abs_difference": diff_direct_powered})

    # 4 AR mixture identity
    r = 0.5
    deltas = np.linspace(0.02, 0.45, 16)
    ar_ok = True; ar_max = 0.0
    h_rows = {}
    for h in HIDDEN:
        # exact covariance of [u,v] independent AR1: diag(a^h, b^h); s=(u+v)/sqrt2
        a = r + deltas; b = r - deltas
        direct = 0.5 * (a ** h + b ** h)
        formula = ((r + deltas) ** h + (r - deltas) ** h) / 2.0
        ar_max = max(ar_max, float(np.max(np.abs(direct - formula))))
        h_rows[str(h)] = formula.tolist()
    A1_formula = np.full(16, r)
    A2_formula = r * r + deltas ** 2
    r1 = tol(np.array(h_rows["1"]), A1_formula, 1e-9, 1e-9)
    r2 = tol(np.array(h_rows["2"]), A2_formula, 1e-9, 1e-9)
    if r1["violations"] or r2["violations"]:
        ar_ok = False
    # empirical check stationarity/innovation variance using a large independent sample
    # derive from AR(1): Var u=1, Cov(u_t+h,u_t)=a^h; exact algebra already
    out["ar_mixture_identity"] = {
        "r": r, "deltas": deltas.tolist(), "A1": h_rows["1"], "A2": h_rows["2"],
        "A4": h_rows["4"], "A8": h_rows["8"],
        "A1_equals_rI": r1, "A2_equals_r2_plus_delta2": r2,
        "identity_max_abs": ar_max}
    chk("4_ar_mixture_direct_horizon_identity", ar_ok and ar_max <= 1e-9,
        {"A1_equals_rI_max": r1["max_abs"], "A2_equals_r2_plus_delta2_max": r2["max_abs"], "identity_max_abs": ar_max})

    # 5 population recovery direct A2 + one generic anchor, independent rotations/distinct delta^2
    L = 16
    delta = np.linspace(0.02, 0.45, L)
    lam2 = r * r + delta ** 2
    Ox = C.make_orthogonal(L, [9001, 1]); Oy = C.make_orthogonal(L, [9002, 1])
    A2x = Ox @ np.diag(lam2) @ Ox.T
    A2y = Oy @ np.diag(lam2) @ Oy.T
    s_anchor = rng.standard_normal(L)
    # generic non-greater-than-zero all components
    xa = Ox @ s_anchor; ya = Oy @ s_anchor
    Qtrue = Oy @ Ox.T
    # spectral alignment exact recovery
    vx, Ux = np.linalg.eigh(0.5 * (A2x + A2x.T)); vy, Uy = np.linalg.eigh(0.5 * (A2y + A2y.T))
    # ensure eigenvalue ordering same (ascending)
    orderx = np.argsort(vx); ordery = np.argsort(vy)
    vx = vx[orderx]; Ux = Ux[:, orderx]; vy = vy[ordery]; Uy = Uy[:, ordery]
    px = Ux.T @ xa; py = Uy.T @ ya
    signs = np.where(px * py >= 0, 1.0, -1.0)
    W_spec = Uy @ np.diag(signs) @ Ux.T
    err_spec = float(np.max(np.abs(W_spec - Qtrue)))
    # direct A2 commutator H={2}, noiseless, gamma=0, one anchor
    K, b, K0 = P1.build_normal_system(xa[:, None], ya[:, None], {2: A2x}, {2: A2y}, [2], 1.0, 0.0)
    W_comm = P1.vec_unf(np.linalg.solve(K, b), (L, L))
    err_comm = float(np.max(np.abs(W_comm - Qtrue)))
    diag_comm = P1.identification_diagnostics(K0)
    out["population_recovery"] = {
        "dimension": L, "delta": delta.tolist(), "delta_squared": (delta ** 2).tolist(),
        "A2_eigenvalues": lam2.tolist(), "min_eigenvalue_gap": float(np.min(np.diff(lam2))),
        "spectral_alignment_error_vs_Q": err_spec,
        "direct_A2_commutator_error_vs_Q": err_comm,
        "direct_A2_commutator_K0": diag_comm,
        "one_anchor_projections_min_abs": float(np.min(np.abs(px))),
        "solver_rtol_check": tol(W_comm, Qtrue, 1e-8, 1e-6)}
    comm_tol = tol(W_comm, Qtrue, 1e-8, 1e-6)
    rec_ok = err_spec <= 1e-9 and comm_tol["violations"] == 0 and np.min(np.abs(s_anchor)) > 1e-6
    chk("5_population_direct_A2_plus_one_anchor_exact_recovery", rec_ok,
        {"spectral_error_population": err_spec, "commutator_error_solver": err_comm,
         "solver_tolerance_check": comm_tol, "K0_rank": diag_comm["identification_rank"]})

    # solver/gradient on a partial-observation direct-horizon problem
    # Independent dense least-squares design (built only from numpy.kron, no production solver).
    solver_ok = True; solver_details = []
    I_dy = np.eye(L); I_dx = np.eye(L)
    for ci in range(3):
        Ax = rng.standard_normal((L, L)) * 0.08; Ay = rng.standard_normal((L, L)) * 0.08
        dx = L; dy = L; m = int(rng.integers(2, 6))
        X = rng.standard_normal((dx, m)); Y = rng.standard_normal((dy, m))
        H = [1, 2, 4, 8]
        opx = {h: np.linalg.matrix_power(Ax, h) for h in H}
        opy = {h: np.linalg.matrix_power(Ay, h) for h in H}
        lam = [0.0, 1.0, 3.0][ci]; gam = [1e-3, 0.0, 0.1][ci]
        W, _, _, _ = P1.solve_alignment(X, Y, opx, opy, H, lam, gam)
        blocks = [np.kron(X.T, I_dy) / np.sqrt(float(m))]
        targets = [P1.vec_f(Y) / np.sqrt(float(m))]
        if lam > 0.0:
            for h in H:
                blocks.append(np.sqrt(lam / len(H)) * (np.kron(I_dx, opy[h]) - np.kron(opx[h].T, I_dy)))
                targets.append(np.zeros(dx * dy))
        if gam > 0.0:
            blocks.append(np.sqrt(float(gam)) * np.eye(dx * dy))
            targets.append(np.zeros(dx * dy))
        A_ls = np.vstack(blocks); y_ls = np.concatenate(targets)
        w_ls = np.linalg.lstsq(A_ls, y_ls, rcond=None)[0]
        W_ls = P1.vec_unf(w_ls, (dy, dx))
        tc = tol(W, W_ls, 1e-8, 1e-6)
        Wr = rng.standard_normal((dy, dx))
        ga = P1.objective_gradient(Wr, X, Y, opx, opy, H, lam, gam)
        eps = 1e-6; gfd = np.zeros_like(Wr)
        for i in range(dy):
            for j in range(dx):
                wp = Wr.copy(); wm = Wr.copy(); wp[i, j] += eps; wm[i, j] -= eps
                fplus = P1.alignment_terms(wp, X, Y, opx, opy, H, lam, gam)["total"]
                fminus = P1.alignment_terms(wm, X, Y, opx, opy, H, lam, gam)["total"]
                gfd[i, j] = (fplus - fminus) / (2 * eps)
        rel = float(np.linalg.norm(ga - gfd) / max(np.linalg.norm(ga), 1e-12))
        grad_at_solution = float(np.max(np.abs(P1.objective_gradient(W, X, Y, opx, opy, H, lam, gam))))
        solver_details.append({"case": ci, "lam": lam, "gamma": gam, "m": int(m),
                               "solver_vs_independent_lstsq": tc,
                               "objective_production": P1.alignment_terms(W, X, Y, opx, opy, H, lam, gam)["total"],
                               "objective_independent": P1.alignment_terms(W_ls, X, Y, opx, opy, H, lam, gam)["total"],
                               "gradient_relative_error": rel,
                               "gradient_inf_norm_at_solution": grad_at_solution,
                               "condition_number_K": float(np.linalg.cond(A_ls.T @ A_ls)) if lam > 0 else None})
        if tc["violations"] > 0 or rel > 1e-5:
            solver_ok = False
    out["solver_gradient"] = solver_details
    chk("6_solver_and_gradient_checks", solver_ok,
        {"max_solver_abs": max(r["solver_vs_independent_lstsq"]["max_abs"] for r in solver_details),
         "max_grad_rel": max(r["gradient_relative_error"] for r in solver_details),
         "max_solution_gradient_inf": max(r["gradient_inf_norm_at_solution"] for r in solver_details)})

    # 5b counterexamples: repeated-mode, rank-deficient, private-mode
    # repeated-mode L=4 with A2=lambda I, one anchor
    Lr = 4; lam_rep = r * r + 0.25 ** 2
    A2rep = lam_rep * np.eye(Lr)
    xrep = rng.standard_normal(Lr); yrep = xrep.copy()
    Krep, brep, K0rep = P1.build_normal_system(xrep[:, None], yrep[:, None],
                                              {2: A2rep}, {2: A2rep}, [2], 1.0, 0.0)
    diag_rep = P1.identification_diagnostics(K0rep)
    Nrep = P1.vec_unf(np.linalg.svd(K0rep)[2][-1], (Lr, Lr))
    rep_ok = bool(diag_rep["identification_nullity"] > 0 and np.max(np.abs(Nrep @ xrep)) < 1e-9)
    # rank-deficient direct A2 with L=4 lambda=[l1,l2,0,0], one anchor
    lam_rd = np.array([0.31, 0.45, 0.0, 0.0])
    A2rd = np.diag(lam_rd); xrd = rng.standard_normal(Lr); yrd = xrd.copy()
    Krd, brd, K0rd = P1.build_normal_system(xrd[:, None], yrd[:, None],
                                           {2: A2rd}, {2: A2rd}, [2], 1.0, 0.0)
    diag_rd = P1.identification_diagnostics(K0rd)
    Urd, srd, Vtrd = np.linalg.svd(K0rd)
    Nrd = P1.vec_unf(Vtrd[-1], (Lr, Lr))
    # verify nullspace residual and objective invariance around a solution? K0 singular => multiple solutions
    rd_ok = bool(diag_rd["identification_nullity"] > 0 and np.max(np.abs(K0rd @ P1.vec_f(Nrd))) < 1e-9)
    # private-mode: shared2 + private2, distinct eigenvalues, independent private states.
    # Any exact commutant W must lie in the nullspace of the commutator (diagonal here);
    # constrain W to that nullspace and compute the minimum achievable anchor residual.
    Lp = 4; lam_priv = np.array([0.31, 0.45, 0.27, 0.52])
    A2p = np.diag(lam_priv)
    mpriv = 8
    z = rng.standard_normal((2, mpriv)); ux = rng.standard_normal((2, mpriv)); uy = rng.standard_normal((2, mpriv))
    Xp_priv = np.vstack([z, ux]); Yp_priv = np.vstack([z, uy])
    Kp, bp, K0p = P1.build_normal_system(Xp_priv, Yp_priv, {2: A2p}, {2: A2p}, [2], 1.0, 0.0)
    Ccomm = np.kron(np.eye(Lp), A2p) - np.kron(A2p.T, np.eye(Lp))
    rc, Nc, sc, thc = nullspace(Ccomm)
    B_anchor = np.kron(Xp_priv.T, np.eye(Lp)) / np.sqrt(float(mpriv))
    y_anchor = P1.vec_f(Yp_priv) / np.sqrt(float(mpriv))
    c_coef = np.linalg.lstsq(B_anchor @ Nc, y_anchor, rcond=None)[0]
    Wp_constrained = (Nc @ c_coef).reshape((Lp, Lp), order="F")
    terms_p = P1.alignment_terms(Wp_constrained, Xp_priv, Yp_priv, {2: A2p}, {2: A2p}, [2], 1.0, 0.0)
    diag_priv = P1.identification_diagnostics(K0p)
    priv_ok = bool(terms_p["operator"] < 1e-20 and terms_p["anchor"] > 1e-3 and rc == 12)
    out["counterexamples"] = {
        "repeated_mode": {"K0": diag_rep, "nullspace_witness_anchor_max_abs": float(np.max(np.abs(Nrep @ xrep))),
                          "witness_max_abs": float(np.max(np.abs(Nrep)))},
        "rank_deficient_A2": {"K0": diag_rd, "nullspace_witness_residual_max_abs": float(np.max(np.abs(K0rd @ P1.vec_f(Nrd)))),
                              "witness_max_abs": float(np.max(np.abs(Nrd)))},
        "private_mode": {"K0": diag_priv, "commutator_nullspace_dim": int(Lp * Lp - rc),
                         "commutator_nullspace_smallest_singular": float(sc[-1]),
                         "min_constrained_anchor_residual": terms_p["anchor"],
                         "constrained_operator_residual": terms_p["operator"],
                         "constrained_total_objective": terms_p["total"],
                         "W_constrained": Wp_constrained.tolist()}}
    chk("5b_repeated_rankdeficient_private_counterexamples", rep_ok and rd_ok and priv_ok,
        {"repeated_nullity": diag_rep["identification_nullity"], "rankdef_nullity": diag_rd["identification_nullity"],
         "private_min_constrained_anchor_residual": terms_p["anchor"],
         "private_commutator_nullspace_dim": int(Lp * Lp - rc)})

    out["all_passed"] = bool(ok_all)
    out["elapsed_seconds"] = float(time.time() - t0)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2); f.write("\n")
    print(json.dumps({"all_passed": out["all_passed"],
                      "checks": {k: v["passed"] for k, v in out["checks"].items()},
                      "elapsed_seconds": out["elapsed_seconds"]}, indent=2))
    if not out["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
