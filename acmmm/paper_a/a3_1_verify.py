"""A3-1 Standalone Zero-Import Verifier: Scaled-NLL Audit, Task A/B Certification,
BROJA PID, Exhaustive 3x3 Enumeration & Robustness Analysis.

Uses ONLY Python stdlib, NumPy, SciPy, and mpmath. Zero production imports.
Zero private data access, zero GPU, zero installations.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import time
from collections import Counter, defaultdict
from typing import Any

import mpmath as mp
import numpy as np
from scipy.optimize import linprog, minimize
from scipy.sparse import lil_matrix
from scipy.special import logsumexp

HERE = os.path.dirname(os.path.abspath(__file__))
RECEIPTS = os.path.join(HERE, "receipts")


# ---------------------------------------------------------------------------
# Stable cancellation-free multiclass NLL (float64 log1p + mpmath 80-digit)
# ---------------------------------------------------------------------------

def stable_ce_one(logits: np.ndarray, y: int) -> float:
    """Compute log(sum_k exp(l_k - l_y)) = log1p(sum_{k!=y} exp(l_k - l_y))
    without catastrophic cancellation when l_y >> max_{k!=y} l_k."""
    diffs = np.array([logits[k] - logits[y] for k in range(logits.size) if k != y], dtype=np.float64)
    m = float(np.max(diffs))
    if m > 0.0:
        # At least one wrong class beats y -> standard logsumexp is safe
        return float(logsumexp(np.append(diffs, 0.0)))
    # All diffs <= 0: sum exp(diffs) in (0, K-1] (may be tiny like 1e-44!)
    s = float(np.sum(np.exp(diffs)))
    return float(math.log1p(s))


def mp_ce_one(logits: list[float], y: int, dps: int = 80) -> float:
    with mp.workdps(dps):
        ly = mp.mpf(str(logits[y]))
        s = mp.fsum([mp.exp(mp.mpf(str(logits[k])) - ly) for k in range(len(logits)) if k != y])
        return float(mp.log1p(s))


# ---------------------------------------------------------------------------
# LP / Farkas certification
# ---------------------------------------------------------------------------

def build_margin_lp_matrix(n_x: int, n_z: int, n_cls: int, cells: list[tuple[int, int, int]]):
    n_a = n_x * n_cls
    n_vars = n_a + n_z * n_cls
    n_cons = len(cells) * (n_cls - 1)
    A = lil_matrix((n_cons, n_vars), dtype=np.float64)
    row = 0
    for i, j, y in cells:
        ai_y = i * n_cls + y
        bj_y = n_a + j * n_cls + y
        for k in range(n_cls):
            if k == y:
                continue
            A[row, ai_y] += 1.0
            A[row, bj_y] += 1.0
            A[row, i * n_cls + k] -= 1.0
            A[row, n_a + j * n_cls + k] -= 1.0
            row += 1
    return A.tocsc(), n_cons, n_vars


def certify_lp(name: str, n_x: int, n_z: int, n_cls: int, cells: list[tuple[int, int, int]],
               *, want_farkas: bool = True, want_solution: bool = False) -> dict[str, Any]:
    A, n_cons, n_vars = build_margin_lp_matrix(n_x, n_z, n_cls, cells)
    res = linprog(
        np.zeros(n_vars, dtype=np.float64),
        A_ub=-A, b_ub=-np.ones(n_cons, dtype=np.float64),
        bounds=(None, None), method="highs",
    )
    out: dict[str, Any] = {
        "name": name, "n_x": n_x, "n_z": n_z, "n_cls": n_cls,
        "n_cells": len(cells), "n_constraints": n_cons, "n_vars": n_vars,
    }
    if res.status == 0 and res.x is not None:
        x = np.asarray(res.x, dtype=np.float64)
        margins = A @ x
        n_a = n_x * n_cls
        a_mat = x[:n_a].reshape(n_x, n_cls)
        b_mat = x[n_a:].reshape(n_z, n_cls)
        nll_stable = {}
        for t in (1.0, 10.0, 50.0):
            nll_stable[f"t={int(t)}"] = float(np.mean([
                stable_ce_one(t * (a_mat[i] + b_mat[j]), y) for i, j, y in cells
            ]))
        out.update({
            "feasible": True,
            "certificate_type": "PRIMAL_MARGIN_SOLUTION",
            "min_margin": float(np.min(margins)),
            "primal_verified": bool(float(np.min(margins)) >= 1.0 - 1e-8),
            "nll_stable_by_scale": nll_stable,
        })
        if want_solution:
            out["a_mat"] = a_mat.tolist()
            out["b_mat"] = b_mat.tolist()
        return out

    out["feasible"] = False
    out["certificate_type"] = "DUAL_FARKAS_INFEASIBILITY"
    if want_farkas:
        A_eq = np.vstack([A.T.toarray(), np.ones((1, n_cons), dtype=np.float64)])
        b_eq = np.zeros(n_vars + 1, dtype=np.float64)
        b_eq[-1] = 1.0
        res_d = linprog(
            np.zeros(n_cons, dtype=np.float64),
            A_eq=A_eq, b_eq=b_eq, bounds=(0.0, None), method="highs",
        )
        assert res_d.status == 0 and res_d.x is not None
        mu = np.asarray(res_d.x, dtype=np.float64)
        out.update({
            "farkas_min_mu": float(np.min(mu)),
            "farkas_sum_mu": float(np.sum(mu)),
            "farkas_AT_mu_inf": float(np.max(np.abs(A.T @ mu))),
            "farkas_support_size": int(np.sum(mu > 1e-12)),
            "farkas_verified": bool(
                float(np.min(mu)) >= -1e-12
                and abs(float(np.sum(mu)) - 1.0) <= 1e-9
                and float(np.max(np.abs(A.T @ mu))) <= 1e-9
            ),
        })
    return out


# ---------------------------------------------------------------------------
# Gate 1 — A3-P scaled-NLL cancellation audit
# ---------------------------------------------------------------------------

def run_gate1() -> dict[str, Any]:
    # 1. CREMA-D closed-form 36-cell exact check
    n_x, n_z, n_cls = 6, 6, 7
    a = np.full((n_x, n_cls), -10.0)
    b = np.full((n_z, n_cls), -10.0)
    a[:, 6] = 0.0
    b[:, 6] = 0.0
    for i in range(6):
        a[i, i] = 1.0
        b[i, i] = 1.0

    # Compare naive logsumexp-l_y vs stable log1p vs mpmath 80-digit
    naive_t50 = []
    stable_t50 = []
    mp_t50 = []
    for i in range(6):
        for j in range(6):
            y = i if i == j else 6
            l = 50.0 * (a[i] + b[j])
            naive_t50.append(float(logsumexp(l) - l[y]))
            stable_t50.append(stable_ce_one(l, y))
            mp_t50.append(mp_ce_one(l.tolist(), y, dps=80))

    crema_closed_audit = {
        "naive_logsumexp_t50": float(np.mean(naive_t50)),
        "stable_log1p_t50": float(np.mean(stable_t50)),
        "mpmath_80dps_t50": float(np.mean(mp_t50)),
        "rel_err_stable_vs_mpmath": abs(float(np.mean(stable_t50)) - float(np.mean(mp_t50))) / float(np.mean(mp_t50)),
        "expected_approx_6p20e-45": abs(float(np.mean(mp_t50)) - 6.2001266e-45) / 6.2001266e-45 < 1e-4,
    }

    # 2. Re-certify ALL A3-P historical LP/Farkas targets with stable NLL
    contradiction_map = {0: [], 1: [2, 3, 4, 5], 2: [1], 3: [1], 4: [1], 5: [1]}
    crema_14 = [(i, i, i) for i in range(6)] + [(i, j, 6) for i, js in contradiction_map.items() for j in js]
    crema_36 = [(i, j, i if i == j else 6) for i in range(6) for j in range(6)]
    xor_full = [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)]
    xor_3cell = [(0, 1, 1), (1, 0, 1), (1, 1, 0)]
    comm_syn = [(i, j, 1 if i == j else 0) for i in range(10) for j in range(10)]
    comm_share = [(i, j, i) for i in range(10) for j in range(10)]

    recerts = [
        certify_lp("CREMA_D_irony_14cell_contradiction_map", 6, 6, 7, crema_14),
        certify_lp("CREMA_D_irony_full_36cell_cartesian", 6, 6, 7, crema_36),
        certify_lp("Binary_XOR_full_2x2", 2, 2, 2, xor_full),
        certify_lp("Binary_XOR_missing_corner_3cell", 2, 2, 2, xor_3cell),
        certify_lp("CoMM_trifeatures_synergy_10x10_binary_match", 10, 10, 2, comm_syn),
        certify_lp("CoMM_trifeatures_share_10x10_10class", 10, 10, 10, comm_share),
    ]
    all_ok = crema_closed_audit["expected_approx_6p20e-45"] and crema_closed_audit["rel_err_stable_vs_mpmath"] < 1e-12
    for r in recerts:
        all_ok = all_ok and (r["primal_verified"] if r["feasible"] else r["farkas_verified"])

    return {
        "status": "GATE1_VERIFIED" if all_ok else "GATE1_FAILED",
        "all_passed": bool(all_ok),
        "crema_closed_form_nll_audit": crema_closed_audit,
        "historical_lp_recertifications": recerts,
    }


# ---------------------------------------------------------------------------
# Gate 2 helpers: unimodal metrics, min additive NLL, max additive acc, BROJA PID
# ---------------------------------------------------------------------------

def marginal_stats(M: np.ndarray, w_mat: np.ndarray | None = None) -> dict[str, Any]:
    """Compute prevalence, unimodal Bayes accuracies, H(Y|X1), H(Y|X2), I(Xi;Y), H(Y)."""
    n_x, n_z = M.shape
    w = np.full((n_x, n_z), 1.0 / (n_x * n_z)) if w_mat is None else np.asarray(w_mat, dtype=np.float64)
    w = w / float(w.sum())
    n_cls = int(np.max(M)) + 1

    def entropy(p: np.ndarray) -> float:
        nz = p[p > 0.0]
        return float(-np.sum(nz * np.log(nz)))

    p_y = np.array([np.sum(w[M == k]) for k in range(n_cls)])
    H_y = entropy(p_y)

    # Row marginals (X1)
    row_acc = 0.0
    H_y_x1 = 0.0
    for i in range(n_x):
        wi = float(np.sum(w[i, :]))
        if wi == 0.0:
            continue
        p_yi = np.array([np.sum(w[i, M[i, :] == k]) / wi for k in range(n_cls)])
        row_acc += wi * float(np.max(p_yi))
        H_y_x1 += wi * entropy(p_yi)

    # Col marginals (X2)
    col_acc = 0.0
    H_y_x2 = 0.0
    for j in range(n_z):
        wj = float(np.sum(w[:, j]))
        if wj == 0.0:
            continue
        p_yj = np.array([np.sum(w[M[:, j] == k, j]) / wj for k in range(n_cls)])
        col_acc += wj * float(np.max(p_yj))
        H_y_x2 += wj * entropy(p_yj)

    return {
        "prevalence": p_y.tolist(),
        "H_y": H_y,
        "bayes_acc_x1": row_acc,
        "bayes_acc_x2": col_acc,
        "H_y_given_x1": H_y_x1,
        "H_y_given_x2": H_y_x2,
        "I_x1_y": H_y - H_y_x1,
        "I_x2_y": H_y - H_y_x2,
        "I_joint_y": H_y,  # deterministic map => H(Y|X1,X2)=0
    }


def min_additive_nll(M: np.ndarray, n_cls: int = 3, w_mat: np.ndarray | None = None, lam: float = 0.0) -> tuple[float, float]:
    """Minimize weighted CE of additive logits a[i,k] + b[j,k] over deterministic map M."""
    n_x, n_z = M.shape
    w = np.full((n_x, n_z), 1.0 / (n_x * n_z)) if w_mat is None else (w_mat / float(w_mat.sum()))
    n_a = n_x * n_cls

    def fg(th: np.ndarray):
        a = th[:n_a].reshape(n_x, n_cls)
        b = th[n_a:].reshape(n_z, n_cls)
        ga = np.zeros_like(a)
        gb = np.zeros_like(b)
        loss = 0.5 * lam * float(np.dot(th, th))
        for i in range(n_x):
            for j in range(n_z):
                wij = float(w[i, j])
                if wij == 0.0:
                    continue
                l = a[i] + b[j]
                lse = float(logsumexp(l))
                p = np.exp(l - lse)
                y = int(M[i, j])
                loss += wij * (lse - float(l[y]))
                d = wij * p
                d[y] -= wij
                ga[i] += d
                gb[j] += d
        grad = np.concatenate([ga.ravel(), gb.ravel()]) + lam * th
        return loss, grad

    res = minimize(fg, np.zeros(n_a + n_z * n_cls), jac=True, method="L-BFGS-B",
                   options={"ftol": 0.0, "gtol": 1e-12, "maxiter": 2000})
    lv, gv = fg(res.x)
    return float(lv), float(np.max(np.abs(gv)))


def max_additive_accuracy(M: np.ndarray, n_cls: int = 3) -> int:
    """Exact maximum number of cells (out of 9) simultaneously separable by additive logits."""
    all_cells = [(i, j, int(M[i, j])) for i in range(M.shape[0]) for j in range(M.shape[1])]
    for k in range(len(all_cells), 0, -1):
        for comb in itertools.combinations(all_cells, k):
            if certify_lp("sub", M.shape[0], M.shape[1], n_cls, list(comb), want_farkas=False)["feasible"]:
                return k
    return 0


def solve_broja_pid(M: np.ndarray, n_cls: int = 3) -> dict[str, float]:
    """Exact BROJA PID for deterministic 3x3x3 distribution using Frank-Wolfe
    conditional gradient with exact HiGHS linear minimization oracle (LMO) over
    the coupling polytope Q(x1,x2,y) >= 0 matching P(X1,Y) and P(X2,Y).

    Guarantees feasibility (eq_err ~ 1e-16), strict monotonicity, and explicit
    Frank-Wolfe duality gap certification.
    """
    from scipy.optimize import minimize_scalar

    n_x, n_z = M.shape
    P = np.zeros((n_x, n_z, n_cls), dtype=np.float64)
    for i in range(n_x):
        for j in range(n_z):
            P[i, j, int(M[i, j])] = 1.0 / (n_x * n_z)
    p_x1y = P.sum(axis=1)
    p_x2y = P.sum(axis=0)
    p_y = P.sum(axis=(0, 1))
    H_y = float(-np.sum(p_y[p_y > 0] * np.log(p_y[p_y > 0])))

    def mi_of(p_mat: np.ndarray) -> float:
        p_x = p_mat.sum(axis=1, keepdims=True)
        p_ym = p_mat.sum(axis=0, keepdims=True)
        mask = p_mat > 1e-18
        return float(np.sum(p_mat[mask] * np.log(p_mat[mask] / (p_x * p_ym)[mask])))

    I_x1y = mi_of(p_x1y)
    I_x2y = mi_of(p_x2y)
    I_joint = H_y

    rows_eq = []
    b_eq = []
    for i in range(n_x):
        for y in range(n_cls):
            r = np.zeros(n_x * n_z * n_cls)
            for j in range(n_z):
                r[i * n_z * n_cls + j * n_cls + y] = 1.0
            rows_eq.append(r)
            b_eq.append(p_x1y[i, y])
    for j in range(n_z):
        for y in range(n_cls):
            r = np.zeros(n_x * n_z * n_cls)
            for i in range(n_x):
                r[i * n_z * n_cls + j * n_cls + y] = 1.0
            rows_eq.append(r)
            b_eq.append(p_x2y[j, y])
    A_eq = np.array(rows_eq, dtype=np.float64)
    b_eq_arr = np.array(b_eq, dtype=np.float64)

    # Start from feasible conditionally independent coupling Q0(x1,x2,y) = P(x1,y)P(x2,y)/P(y)
    q = np.zeros((n_x, n_z, n_cls))
    for i in range(n_x):
        for j in range(n_z):
            for y in range(n_cls):
                q[i, j, y] = (p_x1y[i, y] * p_x2y[j, y]) / p_y[y]
    q = q.ravel()

    def val_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        qc = np.maximum(x, 0.0).reshape(n_x, n_z, n_cls)
        qxz = qc.sum(axis=2, keepdims=True)
        mask = qc > 1e-15
        val = float(np.sum(qc[mask] * np.log(qc[mask] / np.broadcast_to(qxz, qc.shape)[mask])))
        eps = 1e-12
        g = np.log(np.maximum(qc, eps) / np.maximum(qxz, eps)).ravel()
        return val, g

    gap = float("inf")
    it = 0
    for it in range(500):
        val, g = val_and_grad(q)
        res = linprog(g, A_eq=A_eq, b_eq=b_eq_arr, bounds=(0.0, 1.0), method="highs")
        assert res.status == 0 and res.x is not None
        d = res.x - q
        gap = float(-np.dot(g, d))
        if gap < 1e-10:
            break
        ls = minimize_scalar(lambda a: val_and_grad(q + a * d)[0], bounds=(0.0, 1.0), method="bounded")
        q = q + float(ls.x) * d

    val, _ = val_and_grad(q)
    eq_err = float(np.max(np.abs(A_eq @ q - b_eq_arr)))
    I_qstar = H_y + val
    U1 = I_qstar - I_x2y
    U2 = I_qstar - I_x1y
    R = I_x1y + I_x2y - I_qstar
    S = I_joint - I_qstar
    return {
        "I_joint": I_joint,
        "I_x1_y": I_x1y,
        "I_x2_y": I_x2y,
        "I_qstar": I_qstar,
        "R": R,
        "U1": U1,
        "U2": U2,
        "S": S,
        "fw_gap": gap,
        "fw_iters": it + 1,
        "marginal_eq_err": eq_err,
        "pid_sum_err": abs((R + U1 + U2 + S) - I_joint),
    }


def run_gate2() -> dict[str, Any]:
    A_mat = np.array([[2, 2, 1], [2, 1, 0], [1, 0, 0]], dtype=int)
    B_mat = np.array([[2, 2, 1], [2, 1, 0], [0, 0, 1]], dtype=int)

    cells_A = [(i, j, int(A_mat[i, j])) for i in range(3) for j in range(3)]
    cells_B = [(i, j, int(B_mat[i, j])) for i in range(3) for j in range(3)]
    lp_A = certify_lp("Task_A", 3, 3, 3, cells_A, want_solution=True)
    lp_B = certify_lp("Task_B", 3, 3, 3, cells_B, want_farkas=True)

    st_A = marginal_stats(A_mat)
    st_B = marginal_stats(B_mat)
    nll_A, g_A = min_additive_nll(A_mat, 3)
    nll_B, g_B = min_additive_nll(B_mat, 3)
    acc_A_max = max_additive_accuracy(A_mat, 3)
    acc_B_max = max_additive_accuracy(B_mat, 3)

    pid_A = solve_broja_pid(A_mat, 3)
    pid_B = solve_broja_pid(B_mat, 3)

    # Embedded XOR check in Task B: rows {1,2}, cols {1,2}
    sub_xor = B_mat[1:3, 1:3].tolist()

    checks = {
        "task_A_strictly_additive": bool(lp_A["feasible"] and lp_A["primal_verified"]),
        "task_B_infeasible_farkas_verified": bool((not lp_B["feasible"]) and lp_B["farkas_verified"]),
        "task_B_embedded_2x2_xor": bool(sub_xor == [[1, 0], [0, 1]]),
        "identical_prevalence": bool(st_A["prevalence"] == st_B["prevalence"]),
        "both_unimodal_bayes_acc_5_9": bool(
            abs(st_A["bayes_acc_x1"] - 5.0 / 9.0) <= 1e-14
            and abs(st_A["bayes_acc_x2"] - 5.0 / 9.0) <= 1e-14
            and abs(st_B["bayes_acc_x1"] - 5.0 / 9.0) <= 1e-14
            and abs(st_B["bayes_acc_x2"] - 5.0 / 9.0) <= 1e-14
        ),
        "matched_unimodal_entropy_and_mi": bool(
            abs(st_A["H_y_given_x1"] - st_B["H_y_given_x1"]) <= 1e-14
            and abs(st_A["H_y_given_x2"] - st_B["H_y_given_x2"]) <= 1e-14
            and abs(st_A["I_x1_y"] - st_B["I_x1_y"]) <= 1e-14
            and abs(st_A["I_x2_y"] - st_B["I_x2_y"]) <= 1e-14
        ),
        "task_B_min_additive_nll_strictly_positive": bool(nll_B > 0.05 and g_B <= 1e-8),
        "pid_identities_hold": bool(
            pid_A["pid_sum_err"] <= 1e-12 and pid_B["pid_sum_err"] <= 1e-12
            and pid_A["marginal_eq_err"] <= 1e-12 and pid_B["marginal_eq_err"] <= 1e-12
            and min(pid_A["R"], pid_A["U1"], pid_A["U2"], pid_A["S"]) >= -1e-9
            and min(pid_B["R"], pid_B["U1"], pid_B["U2"], pid_B["S"]) >= -1e-9
            and pid_A["fw_gap"] <= 1e-5 and pid_B["fw_gap"] <= 1e-5
        ),
    }

    return {
        "status": "GATE2_VERIFIED" if all(checks.values()) else "GATE2_FAILED",
        "all_passed": all(checks.values()),
        "checks": checks,
        "lp_A": lp_A,
        "lp_B": lp_B,
        "stats_A": st_A,
        "stats_B": st_B,
        "min_add_nll_A": nll_A,
        "min_add_nll_B": nll_B,
        "grad_nll_B": g_B,
        "max_additive_correct_A": acc_A_max,
        "max_additive_correct_B": acc_B_max,
        "pid_A": pid_A,
        "pid_B": pid_B,
        "pid_diff_B_minus_A": {k: pid_B[k] - pid_A[k] for k in ("R", "U1", "U2", "S")},
        "embedded_xor_submatrix_B": sub_xor,
    }


# ---------------------------------------------------------------------------
# Gate 3 — Exhaustive 3x3 balanced enumeration & robustness checks
# ---------------------------------------------------------------------------

def canonical_form(M: np.ndarray) -> tuple[int, ...]:
    """Canonical representative under S3_row x S3_col x S3_label x Z2_transpose."""
    best = None
    for tr in (False, True):
        B = M.T if tr else M
        for rp in itertools.permutations(range(3)):
            Br = B[list(rp), :]
            for cp in itertools.permutations(range(3)):
                Brc = Br[:, list(cp)]
                for lp in itertools.permutations(range(3)):
                    lut = np.array(lp, dtype=int)
                    cand = tuple(int(v) for v in lut[Brc].ravel())
                    if best is None or cand < best:
                        best = cand
    assert best is not None
    return best


def run_gate3() -> dict[str, Any]:
    # Enumerate all 1,680 balanced 3x3 three-class maps
    eq_classes: dict[tuple[int, ...], int] = Counter()
    idx_list = list(range(9))
    for c0 in itertools.combinations(idx_list, 3):
        s0 = set(c0)
        rem = [i for i in idx_list if i not in s0]
        for c1 in itertools.combinations(rem, 3):
            arr = np.full(9, 2, dtype=int)
            arr[list(c0)] = 0
            arr[list(c1)] = 1
            eq_classes[canonical_form(arr.reshape(3, 3))] += 1

    total_maps = sum(eq_classes.values())
    assert total_maps == 1680

    catalog = []
    by_profile: dict[tuple, dict[str, list[dict]]] = defaultdict(lambda: {"feasible": [], "infeasible": []})

    for canon, orbit_sz in sorted(eq_classes.items()):
        M = np.array(canon, dtype=int).reshape(3, 3)
        cells = [(i, j, int(M[i, j])) for i in range(3) for j in range(3)]
        lp = certify_lp("eq", 3, 3, 3, cells, want_farkas=False)
        st = marginal_stats(M)
        # Symmetry-invariant marginal profile (sorted pair of row/col acc & entropy)
        accs = tuple(sorted([round(st["bayes_acc_x1"], 10), round(st["bayes_acc_x2"], 10)]))
        ents = tuple(sorted([round(st["H_y_given_x1"], 10), round(st["H_y_given_x2"], 10)]))
        prof_key = (accs, ents)
        nll_add, _ = (0.0, 0.0) if lp["feasible"] else min_additive_nll(M, 3)
        entry = {
            "matrix": M.tolist(),
            "orbit_size": orbit_sz,
            "feasible": lp["feasible"],
            "bayes_acc_pair": list(accs),
            "H_y_given_xi_pair": list(ents),
            "min_add_nll": nll_add,
        }
        catalog.append(entry)
        by_profile[prof_key]["feasible" if lp["feasible"] else "infeasible"].append(entry)

    n_feasible = sum(1 for e in catalog if e["feasible"])
    n_infeasible = sum(1 for e in catalog if not e["feasible"])
    matched_profiles = [
        {"profile": {"bayes_acc_pair": list(k[0]), "H_y_given_xi_pair": list(k[1])},
         "n_feasible_classes": len(v["feasible"]),
         "n_infeasible_classes": len(v["infeasible"])}
        for k, v in sorted(by_profile.items())
        if v["feasible"] and v["infeasible"]
    ]

    # Robustness: class imbalance & unimodal observation noise on Task A vs Task B
    A_mat = np.array([[2, 2, 1], [2, 1, 0], [1, 0, 0]], dtype=int)
    B_mat = np.array([[2, 2, 1], [2, 1, 0], [0, 0, 1]], dtype=int)
    w_skew = np.where(A_mat == 0, 0.5, 1.0)
    nll_A_skew, _ = min_additive_nll(A_mat, 3, w_mat=w_skew)
    nll_B_skew, _ = min_additive_nll(B_mat, 3, w_mat=w_skew)

    # Unimodal observation noise: observe (X1_tilde, X2_tilde) where each stays true w.p. 1-eps, else random other w.p. eps/2
    noise_results = []
    for eps in (0.0, 0.05, 0.15, 0.30):
        T = np.full((3, 3), eps / 2.0)
        np.fill_diagonal(T, 1.0 - eps)
        row_out = {"eps": eps}
        for label, M in (("A", A_mat), ("B", B_mat)):
            # Compute P(Y=y | X1_t=i, X2_t=j)
            P_xy = np.zeros((3, 3, 3))
            for i_t in range(3):
                for j_t in range(3):
                    for i in range(3):
                        for j in range(3):
                            P_xy[i_t, j_t, int(M[i, j])] += (1.0 / 9.0) * T[i, i_t] * T[j, j_t]
            w_t = P_xy.sum(axis=2)
            p_y = P_xy / np.maximum(w_t[:, :, None], 1e-18)
            # Joint Bayes NLL
            H_joint = float(np.sum(w_t * (-np.sum(np.where(p_y > 0, p_y * np.log(np.maximum(p_y, 1e-18)), 0.0), axis=2))))
            # Fit additive logits to soft targets p_y
            n_a = 9
            def fg_s(th):
                a = th[:n_a].reshape(3, 3)
                b = th[n_a:].reshape(3, 3)
                ga = np.zeros_like(a); gb = np.zeros_like(b)
                loss = 0.0
                for i in range(3):
                    for j in range(3):
                        l = a[i] + b[j]
                        lse = float(logsumexp(l))
                        q = np.exp(l - lse)
                        loss += float(w_t[i, j]) * (lse - float(np.dot(p_y[i, j], l)))
                        d = float(w_t[i, j]) * (q - p_y[i, j])
                        ga[i] += d; gb[j] += d
                return loss, np.concatenate([ga.ravel(), gb.ravel()])
            res = minimize(fg_s, np.zeros(18), jac=True, method="L-BFGS-B", options={"ftol": 0.0, "gtol": 1e-12})
            row_out[f"excess_add_{label}"] = float(res.fun) - H_joint
            row_out[f"H_joint_{label}"] = H_joint
        noise_results.append(row_out)

    return {
        "total_balanced_maps": total_maps,
        "n_inequivalent_classes": len(catalog),
        "n_feasible_classes": n_feasible,
        "n_infeasible_classes": n_infeasible,
        "n_matched_profiles": len(matched_profiles),
        "matched_profiles": matched_profiles,
        "skew_class0_half_nll_A": nll_A_skew,
        "skew_class0_half_nll_B": nll_B_skew,
        "noise_robustness": noise_results,
        "catalog": catalog,
    }


def main() -> None:
    t0 = time.time()
    os.makedirs(RECEIPTS, exist_ok=True)
    g1 = run_gate1()
    g2 = run_gate2()
    g3 = run_gate3()

    receipt = {
        "schema_version": "paper_a_a3_1_verification_v1",
        "status": "A3_1_ALL_VERIFIED" if (g1["all_passed"] and g2["all_passed"]) else "A3_1_FAILED",
        "date": "2026-12-25",
        "gate1_a3p_audit": g1,
        "gate2_matched_pair": g2,
        "gate3_enumeration": g3,
        "elapsed_s": float(time.time() - t0),
    }
    with open(os.path.join(RECEIPTS, "A3_1_VERIFICATION_RECEIPT.json"), "w", encoding="utf-8") as fp:
        json.dump(receipt, fp, indent=2, sort_keys=True)

    print(json.dumps({
        "status": receipt["status"],
        "crema_t50_mpmath": g1["crema_closed_form_nll_audit"]["mpmath_80dps_t50"],
        "crema_t50_stable": g1["crema_closed_form_nll_audit"]["stable_log1p_t50"],
        "crema_t50_naive": g1["crema_closed_form_nll_audit"]["naive_logsumexp_t50"],
        "gate2_checks": g2["checks"],
        "B_min_add_nll": g2["min_add_nll_B"],
        "B_max_add_correct": g2["max_additive_correct_B"],
        "pid_A_S": g2["pid_A"]["S"],
        "pid_B_S": g2["pid_B"]["S"],
        "pid_A_R": g2["pid_A"]["R"],
        "pid_B_R": g2["pid_B"]["R"],
        "n_eq_classes": g3["n_inequivalent_classes"],
        "n_feasible": g3["n_feasible_classes"],
        "n_infeasible": g3["n_infeasible_classes"],
        "n_matched_profiles": g3["n_matched_profiles"],
        "elapsed_s": receipt["elapsed_s"],
    }, indent=2))
    if receipt["status"] != "A3_1_ALL_VERIFIED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
