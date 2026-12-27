#!/usr/bin/env python3
"""Versioned PB-P1B erratum v1 reference helpers (do not overwrite frozen outputs).

Two confirmed frozen-artifact defects are separated here:
1. SOBI-style method L inverse-whitening/whitened-sign formula.
2. Condition-10 finite-T within-trajectory permutation population covariance.

Frozen protocol and frozen private/public scoring artifacts remain unchanged;
these helpers document and test the corrected conventions for a versioned
erratum and future authorized correction only.
"""
from __future__ import annotations

import math
import os

import numpy as np
from scipy.optimize import linear_sum_assignment

import sys
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbp1b_core as C


# ---------------------------------------------------------------------------
# Corrected SOBI-style alignment: W = Py^{-1} Vy Pi^T S Vx^T Px
# ---------------------------------------------------------------------------
def sobi_preprocess_corrected(U, horizons=None):
    horizons = list(C.HORIZONS if horizons is None else horizons)
    L = U.shape[2]
    rows = U.reshape(-1, L)
    rows = rows - rows.mean(axis=0, keepdims=True)
    N = rows.shape[0]
    C0 = (rows.T @ rows) / float(N)
    vals, vecs = np.linalg.eigh(0.5 * (C0 + C0.T))
    vals_clipped = np.maximum(vals, 1e-12)
    P = vecs @ np.diag(1.0 / np.sqrt(vals_clipped)) @ vecs.T   # C0^{-1/2}
    Pinv = vecs @ np.diag(np.sqrt(vals_clipped)) @ vecs.T      # C0^{1/2}
    Bs = []
    for h in horizons:
        prev = U[:, :-h, :].reshape(-1, L)
        nxt = U[:, h:, :].reshape(-1, L)
        prev = prev - prev.mean(axis=0, keepdims=True)
        nxt = nxt - nxt.mean(axis=0, keepdims=True)
        Rh = (nxt.T @ prev) / float(prev.shape[0])
        Sh = 0.5 * (Rh + Rh.T)
        Bs.append(P @ Sh @ P)
    V, sweeps, rel = C.joint_diagonalize_jacobi(Bs)
    sig = np.stack([np.diag(V.T @ B @ V) for B in Bs], axis=0)
    return {"P": P, "Pinv": Pinv, "V": V, "sig": sig, "sweeps": int(sweeps),
            "jacobi_rel_change": float(rel),
            "cov_eig_min": float(vals_clipped.min()), "cov_eig_max": float(vals_clipped.max()),
            "P_cond": float(vals_clipped.max() ** 0.5 / vals_clipped.min() ** 0.5)}


def fit_sobi_alignment_corrected(sysp, Xa, Ya, horizons=None):
    horizons = list(C.HORIZONS if horizons is None else horizons)
    L = sysp["L"]
    x = sobi_preprocess_corrected(sysp["unpaired_std_x"], horizons)
    y = sobi_preprocess_corrected(sysp["unpaired_std_y"], horizons)
    Vx, Vy, Px, Py = x["V"], y["V"], x["P"], y["P"]
    Sx, Sy = x["sig"], y["sig"]
    cost = np.sum((Sx[:, :, None] - Sy[:, None, :]) ** 2, axis=0)
    ri, ci = linear_sum_assignment(cost)
    assign = {int(i): int(j) for i, j in zip(ri, ci)}  # x index i -> y index j
    Vy_m = np.column_stack([Vy[:, assign[i]] for i in range(L)])
    # Whitened anchor coordinates; diagonal coordinates V^T P anchor
    pxw = Vx.T @ (Px @ Xa.T)
    pyw = Vy_m.T @ (Py @ Ya.T)
    signs = np.where(np.sum(pxw * pyw, axis=1) >= 0.0, 1.0, -1.0)
    W = y["Pinv"] @ (Vy_m @ (signs[:, None] * (Vx.T @ Px)))
    total_cost = float(sum(cost[i, assign[i]] for i in range(L)))
    orth = float(max(np.max(np.abs(Vx.T @ Vx - np.eye(L))),
                     np.max(np.abs(Vy.T @ Vy - np.eye(L)))))
    aux = {
        "sobi_assignment_cost": total_cost,
        "sobi_jacobi_sweeps": int(max(x["sweeps"], y["sweeps"])),
        "sobi_orthogonality_error": orth,
        "sobi_matched_assignment": [assign[i] for i in range(L)],
        "sobi_signs": signs.tolist(),
        "sobi_whitening_Px_cond": x["P_cond"],
        "sobi_whitening_Py_cond": y["P_cond"],
        "sobi_cov_eig_min_x": x["cov_eig_min"], "sobi_cov_eig_max_x": x["cov_eig_max"],
        "sobi_cov_eig_min_y": y["cov_eig_min"], "sobi_cov_eig_max_y": y["cov_eig_max"],
    }
    return W, None, aux


def frozen_sobi_aux_compare(sysp, Xa, Ya, horizons=None):
    """Return frozen (buggy) vs corrected W comparison for diagnostics."""
    horizons = list(C.HORIZONS if horizons is None else horizons)
    x = sobi_preprocess_corrected(sysp["unpaired_std_x"], horizons)
    y = sobi_preprocess_corrected(sysp["unpaired_std_y"], horizons)
    L = sysp["L"]
    Vx, Vy = x["V"], y["V"]
    cost = np.sum((x["sig"][:, :, None] - y["sig"][:, None, :]) ** 2, axis=0)
    ri, ci = linear_sum_assignment(cost)
    assign = {int(i): int(j) for i, j in zip(ri, ci)}
    Vy_m = np.column_stack([Vy[:, assign[i]] for i in range(L)])
    px = Vx.T @ Xa.T; py = Vy_m.T @ Ya.T
    signs_old = np.where(np.sum(px * py, axis=1) >= 0.0, 1.0, -1.0)
    W_old = Vy_m @ np.diag(signs_old) @ Vx.T
    W_new, _, aux = fit_sobi_alignment_corrected(sysp, Xa, Ya, horizons)
    return {
        "W_frozen": W_old, "W_corrected": W_new, "aux_corrected": aux,
        "frozen_signs": signs_old.tolist(),
        "sign_flips": int(np.count_nonzero(np.asarray(aux["sobi_signs"]) != signs_old)),
        "w_max_abs_diff": float(np.max(np.abs(W_old - W_new))),
        "w_rel_diff": float(np.linalg.norm(W_old - W_new) / max(np.linalg.norm(W_new), 1e-12)),
    }


def sobi_nonidentity_synthetic_test(seed=7):
    """Exact mixture with strongly nonidentity whitening: frozen fails, corrected recovers."""
    rng = np.random.default_rng(seed)
    L = 6; T = 256; n = 8
    rho = np.array([0.1, 0.25, 0.4, 0.55, 0.7, 0.85])
    z = np.empty((n, T, L)); z[:, 0, :] = rng.standard_normal((n, L))
    for t in range(1, T):
        z[:, t, :] = rho[None, :] * z[:, t - 1, :] + np.sqrt(1 - rho ** 2)[None, :] * rng.standard_normal((n, L))
    Ax = rng.standard_normal((L, L)) @ np.diag(np.linspace(0.5, 2.0, L)) @ rng.standard_normal((L, L)).T
    Ay = rng.standard_normal((L, L)) @ np.diag(np.linspace(0.7, 1.8, L))
    Wtrue = Ay @ np.linalg.inv(Ax)
    X = z @ Ax.T; Y = z @ Ay.T
    za = rng.standard_normal((32, L)); Xa = za @ Ax.T; Ya = za @ Ay.T
    ze = rng.standard_normal((100, L)); xe = ze @ Ax.T; ye = ze @ Ay.T
    sysp = {"L": L, "unpaired_std_x": X, "unpaired_std_y": Y}
    cmp = frozen_sobi_aux_compare(sysp, Xa, Ya)
    Wold = cmp["W_frozen"]; Wnew = cmp["W_corrected"]
    # check algebra W = Py^{-1} Vy Pi S Vx^T Px on synthetic using function outputs
    # compute diagonal-coordinate mapping error: Vy_m^T Py W x == S Vx^T Px x for all x
    xp = sobi_preprocess_corrected(X); yp = sobi_preprocess_corrected(Y)
    Vx, Vy = xp["V"], yp["V"]; Px, Py = xp["P"], yp["P"]
    cost = np.sum((xp["sig"][:, :, None] - yp["sig"][:, None, :]) ** 2, axis=0)
    ri, ci = linear_sum_assignment(cost); assign = {int(i): int(j) for i, j in zip(ri, ci)}
    Vy_m = np.column_stack([Vy[:, assign[i]] for i in range(L)])
    sn = np.asarray(cmp["aux_corrected"]["sobi_signs"])
    diag_identity_err = float(np.max(np.abs(Vy_m.T @ (Py @ (Wnew @ xe.T)) - sn[:, None] * (Vx.T @ (Px @ xe.T)))))
    return {
        "seed": int(seed), "L": L, "T": T,
        "whitening_cov_eig_min_x": xp["cov_eig_min"], "whitening_cov_eig_max_x": xp["cov_eig_max"],
        "whitening_Px_minus_I_norm": float(np.linalg.norm(Px - np.eye(L))),
        "frozen_W_error_vs_true": float(np.max(np.abs(Wold - Wtrue))),
        "frozen_eval_relative_error": float(np.linalg.norm(xe @ Wold.T - ye) / np.linalg.norm(ye)),
        "corrected_W_error_vs_true": float(np.max(np.abs(Wnew - Wtrue))),
        "corrected_eval_relative_error": float(np.linalg.norm(xe @ Wnew.T - ye) / np.linalg.norm(ye)),
        "corrected_diagonal_coordinate_identity_error": diag_identity_err,
        "frozen_w_rel_diff_vs_corrected": cmp["w_rel_diff"],
        "passed": bool(float(np.max(np.abs(Wnew - Wtrue))) <= 1e-8
                       and float(np.linalg.norm(xe @ Wnew.T - ye) / np.linalg.norm(ye)) <= 1e-8
                       and float(np.max(np.abs(Wold - Wtrue))) > 1e-2),
    }


# ---------------------------------------------------------------------------
# Condition-10 corrected finite-T uniform-permutation population
# ---------------------------------------------------------------------------
def permuted_latent_lag_covariance(deltas, T=128, r=C.R):
    """Gamma_perm = sum_{k=1}^{T-1}(T-k)(Gamma_k + Gamma_k^T)/(T(T-1))."""
    d = np.asarray(deltas, dtype=np.float64)
    b = np.zeros_like(d)
    for k in range(1, int(T)):
        lam = 0.5 * ((r + d) ** k + (r - d) ** k)
        b += (T - k) * (2.0 * lam)
    return b / float(T * (T - 1))


def condition10_population_operator(sysp, modality, h, T=128, r=C.R):
    """Correct standardized population direct operator including noise/scales."""
    L = sysp["L"]; sigma = float(sysp["noise_sd"])
    Ox = sysp["O_x"] if modality == 0 else sysp["O_y"]
    scale = sysp["sx"] if modality == 0 else sysp["sy"]
    if modality == 0:
        delta = sysp["delta_x"][:L] if sysp.get("delta_x") is not None else C.SHARED_DELTA
    else:
        delta = sysp["delta_y"][:L] if sysp.get("delta_y") is not None else C.SHARED_DELTA
    bperm = permuted_latent_lag_covariance(delta, T=T, r=r)
    D = np.diag(1.0 / scale); Dinv = np.diag(scale)
    return (1.0 / (1.0 + sigma ** 2)) * (D @ Ox @ np.diag(bperm) @ Ox.T @ Dinv)


def condition10_population_formula_check(seed=11):
    """Finite-T formula check via exact covariance average over a large permutation/time grid."""
    rng = np.random.default_rng(seed)
    T = 128; r = C.R
    deltas = C.SHARED_DELTA
    # Exact finite-T check: average covariance over all ordered distinct pairs
    # using stationary AR-mixture covariance Gamma_{a-b}; verify formula vs direct sum.
    # Gamma_{-k}=Gamma_k for symmetric diagonal AR-mixture lag covariance
    lam = np.stack([0.5 * ((r + deltas) ** abs(k) + (r - deltas) ** abs(k))
                    for k in range(-(T - 1), T)], axis=0)
    # index k=-(T-1)..T-1; direct ordered pair differences (including both signs)
    direct = np.zeros_like(deltas)
    for a in range(T):
        for b in range(T):
            if a == b:
                continue
            direct += lam[(a - b) + (T - 1)]
    direct /= float(T * (T - 1))
    formula = permuted_latent_lag_covariance(deltas, T=T, r=r)
    # Monte Carlo permutation average of a finite zero-mean sample matrix? covariance algebra check only
    return {
        "T": T, "r": r, "deltas": deltas.tolist(),
        "bperm_formula": formula.tolist(),
        "direct_ordered_pair_average": direct.tolist(),
        "max_abs_formula_vs_direct": float(np.max(np.abs(formula - direct))),
        "formula_positive": bool(np.all(formula > 0)),
        "nonzero_retained": bool(np.all(formula > 0)),
        "passed": bool(np.max(np.abs(formula - direct)) <= 1e-9 and np.all(formula > 0)),
    }


def frozen_vs_corrected_condition10_sample(cond='10_ar_temporal_permutation', seed=42, draw=0, m=4):
    """Compare frozen zero population vs corrected finite-T population on a sample."""
    base = C.make_base_system(cond, int(seed), int(draw))
    S = C.preprocess_system(base)
    L = S['L']
    delta_x = S.get('delta_x'); delta_y = S.get('delta_y')
    # correct population ops
    def pop_corr(mod, h):
        Ox = S['O_x'] if mod == 0 else S['O_y']
        scale = S['sx'] if mod == 0 else S['sy']
        d = (delta_x if mod == 0 else delta_y)
        b = permuted_latent_lag_covariance(d[:L], T=C.STEPS, r=C.R)
        D = np.diag(1.0 / scale); Dinv = np.diag(scale)
        return (1.0 / (1.0 + float(S['noise_sd']) ** 2)) * (D @ Ox @ np.diag(b) @ Ox.T @ Dinv)
    ops_corr_x = {h: pop_corr(0, h) for h in C.HORIZONS}
    ops_corr_y = {h: pop_corr(1, h) for h in C.HORIZONS}
    Xa, Ya = S['anchors_std'][int(m)]; Xc = Xa.T; Yc = Ya.T
    W_frozen, _, _, _ = C.P1.solve_alignment(Xc, Yc, S['ops_J_x'], S['ops_J_y'], C.HORIZONS, 1.0, C.GAMMA)
    W_corr, _, _, _ = C.P1.solve_alignment(Xc, Yc, ops_corr_x, ops_corr_y, C.HORIZONS, 1.0, C.GAMMA)
    K0f = C.K0_linear(Xc, S['ops_J_x'], S['ops_J_y'], C.HORIZONS, 1.0)
    K0c = C.K0_linear(Xc, ops_corr_x, ops_corr_y, C.HORIZONS, 1.0)
    S_corr = dict(S); S_corr['ops_pop_x'] = ops_corr_x; S_corr['ops_pop_y'] = ops_corr_y
    mf = C.compute_metrics(W_frozen, None, S, Xa, Ya, S['ops_J_x'], S['ops_J_y'], C.HORIZONS, K0f, 'J', len(C.HORIZONS))
    mc = C.compute_metrics(W_corr, None, S_corr, Xa, Ya, ops_corr_x, ops_corr_y, C.HORIZONS, K0c, 'J', len(C.HORIZONS))
    return {
        "condition": cond, "seed": int(seed), "draw": int(draw), "m": int(m),
        "bperm_shared": permuted_latent_lag_covariance(C.SHARED_DELTA, T=C.STEPS, r=C.R).tolist(),
        "frozen_pop_norm_x_h1": float(np.linalg.norm(S['ops_J_x'][1])),
        "corrected_pop_norm_x_h1": float(np.linalg.norm(ops_corr_x[1])),
        "frozen_J_recall_at_1": float(mf['recall_at_1']),
        "corrected_J_recall_at_1": float(mc['recall_at_1']),
        "frozen_J_shared_reconstruction_error": float(mf['shared_reconstruction_error']),
        "corrected_J_shared_reconstruction_error": float(mc['shared_reconstruction_error']),
        "frozen_J_operator_commutator_residual_arm": float(mf['operator_commutator_residual_arm']),
        "corrected_J_operator_commutator_residual_arm": float(mc['operator_commutator_residual_arm']),
        "frozen_J_operator_commutator_residual_population": float(mf['operator_commutator_residual_population']),
        "corrected_J_operator_commutator_residual_population": float(mc['operator_commutator_residual_population']),
        "frozen_J_identification_rank": int(mf['identification_rank']),
        "corrected_J_identification_rank": int(mc['identification_rank']),
        "frozen_J_identification_nullity": int(mf['identification_nullity']),
        "corrected_J_identification_nullity": int(mc['identification_nullity']),
        "W_relative_difference": float(np.linalg.norm(W_frozen - W_corr) / max(np.linalg.norm(W_corr), 1e-12)),
    }


def delay_block_indexing_synthetic_test(seed=0):
    """Verify lag-2 row indexing and top-left power blocks against known A^h."""
    rng = np.random.default_rng(seed)
    L = 4; T = 200; n = 100
    A = np.array([[0.8, 0.1, 0.0, 0.0],
                  [0.0, 0.7, 0.1, 0.0],
                  [0.0, 0.0, -0.6, 0.0],
                  [0.0, 0.0, 0.1, 0.5]])
    # Exact one-step delay matrix built as in production: prev=[x_t;x_{t-1}], next=[x_{t+1};x_t]
    Dtrue = np.zeros((2 * L, 2 * L)); Dtrue[:L, :L] = A; Dtrue[L:, :L] = np.eye(L)
    prev = rng.standard_normal((n * T, 2 * L))
    nxt = prev @ Dtrue.T
    rho = 1e-10; N = prev.shape[0]
    Dfit = np.linalg.solve(prev.T @ prev + (N * rho) * np.eye(2 * L), prev.T @ nxt).T
    errs = {}
    for h in C.HORIZONS:
        errs[str(h)] = float(np.max(np.abs(np.linalg.matrix_power(Dfit, h)[:L, :L] - np.linalg.matrix_power(A, h))))
    # Also test production fit_delay_block_operators on a long stationary VAR(1) sample
    # with independent innovations, comparing the top-left blocks to A^h (finite-sample).
    n2 = 600; T2 = 64
    x = np.empty((n2, T2, L))
    x[:, 0, :] = rng.standard_normal((n2, L)) @ np.linalg.cholesky(np.eye(L)).T
    for t in range(1, T2):
        x[:, t, :] = x[:, t - 1, :] @ A.T + 1.0 * rng.standard_normal((n2, L))
    sysp = {"L": L, "unpaired_std_x": x, "unpaired_std_y": x}
    odx, ody = C.fit_delay_block_operators(sysp)
    errs_recurrence = {}
    for h in C.HORIZONS:
        errs_recurrence[str(h)] = float(np.max(np.abs(odx[h] - np.linalg.matrix_power(A, h))))
    ok = all(v <= 1e-8 for v in errs.values()) and all(v <= 0.15 for v in errs_recurrence.values())
    return {"matrix_delay_errors": errs, "production_delay_operator_errors": errs_recurrence,
            "row_order": "[x_t;x_{t-1}] -> [x_{t+1};x_t]", "passed": bool(ok)}


if __name__ == "__main__":
    import json
    out = {
        "sobi_nonidentity_synthetic": sobi_nonidentity_synthetic_test(),
        "condition10_formula": condition10_population_formula_check(),
        "condition10_sample": frozen_vs_corrected_condition10_sample(),
        "delay_block_indexing": delay_block_indexing_synthetic_test(),
    }
    print(json.dumps(out, indent=2))
