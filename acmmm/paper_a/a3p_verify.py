"""A3-P Standalone Zero-Import Verifier: LP Additive-Logit Certification & Matched-Task Feasibility.

Uses ONLY Python standard library, NumPy, and SciPy. Zero production imports.
Zero private data access, zero GPU, zero installations.

Certifies:
  1. CREMA-D irony (14-cell contradiction map, full 36-cell 6x6 Cartesian map,
     and explicit closed-form additive construction verifying 100% accuracy and
     NLL -> 0 as logit scale t -> inf).
  2. Binary XOR on full 2x2 support (LP-INFEASIBLE + exact Farkas dual certificate)
     vs missing-corner 3-cell support (LP-FEASIBLE).
  3. CoMM Trifeatures synergy (10x10 binary match -> LP-INFEASIBLE + exact 4-cell
     Farkas dual certificate) vs share (10x10 10-class -> LP-FEASIBLE).
  4. A2-S1 matched-PID pair P vs Q (identical K, prevalence, support, unimodal
     marginals, H(Y|X1,X2), BROJA PID, yet additive excess risk 0.0 vs 0.086292).
  5. Gate 3 matched-task feasibility & deterministic binary incompatibility proof.
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Any

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.sparse import lil_matrix
from scipy.special import expit, logsumexp

HERE = os.path.dirname(os.path.abspath(__file__))
RECEIPTS = os.path.join(HERE, "receipts")


# ---------------------------------------------------------------------------
# Finite-support multiclass additive-logit LP feasibility & Farkas verifier
# ---------------------------------------------------------------------------

def build_margin_lp_matrix(
    n_x: int, n_z: int, n_cls: int, cells: list[tuple[int, int, int]]
) -> tuple[Any, int, int]:
    """Build sparse constraint matrix A for:
        (a[i, y*] + b[j, y*]) - (a[i, k] + b[j, k]) >= 1  for all (i, j, y*) in cells, k != y*.
    Variables: a[0..n_x-1, 0..n_cls-1] followed by b[0..n_z-1, 0..n_cls-1].
    """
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


def certify_additive_separability(
    name: str, n_x: int, n_z: int, n_cls: int, cells: list[tuple[int, int, int]]
) -> dict[str, Any]:
    """Solve primal feasibility LP; if infeasible, compute & independently verify
    a normalized Farkas dual certificate mu >= 0, A^T mu = 0, 1^T mu = 1.
    """
    A, n_cons, n_vars = build_margin_lp_matrix(n_x, n_z, n_cls, cells)
    c_zero = np.zeros(n_vars, dtype=np.float64)
    # linprog solves A_ub x <= b_ub, so -A x <= -1
    res = linprog(
        c_zero, A_ub=-A, b_ub=-np.ones(n_cons, dtype=np.float64),
        bounds=(None, None), method="highs",
    )
    out: dict[str, Any] = {
        "name": name,
        "n_x": n_x,
        "n_z": n_z,
        "n_cls": n_cls,
        "n_cells": len(cells),
        "n_constraints": n_cons,
        "n_vars": n_vars,
    }
    if res.status == 0 and res.x is not None:
        # Independent primal margin & scaled-NLL verification
        x = np.asarray(res.x, dtype=np.float64)
        margins = A @ x
        min_margin = float(np.min(margins))
        n_a = n_x * n_cls
        a_mat = x[:n_a].reshape(n_x, n_cls)
        b_mat = x[n_a:].reshape(n_z, n_cls)
        # Check argmax accuracy & NLL at scale t = 1, 10, 50
        nll_by_scale = {}
        correct = 0
        for i, j, y in cells:
            logits = a_mat[i] + b_mat[j]
            if int(np.argmax(logits)) == y:
                correct += 1
        for t in (1.0, 10.0, 50.0):
            tot = 0.0
            for i, j, y in cells:
                logits = t * (a_mat[i] + b_mat[j])
                tot += float(logsumexp(logits) - logits[y])
            nll_by_scale[f"t={int(t)}"] = tot / float(len(cells))
        out.update({
            "feasible": True,
            "certificate_type": "PRIMAL_MARGIN_SOLUTION",
            "min_margin": min_margin,
            "primal_verified": bool(min_margin >= 1.0 - 1e-8 and correct == len(cells)),
            "accuracy": correct / float(len(cells)),
            "nll_by_logit_scale": nll_by_scale,
        })
    else:
        # Solve explicit normalized Farkas dual LP:
        # Find mu >= 0 s.t. A^T mu = 0, sum(mu) = 1
        A_eq = np.vstack([A.T.toarray(), np.ones((1, n_cons), dtype=np.float64)])
        b_eq = np.zeros(n_vars + 1, dtype=np.float64)
        b_eq[-1] = 1.0
        res_d = linprog(
            np.zeros(n_cons, dtype=np.float64),
            A_eq=A_eq, b_eq=b_eq, bounds=(0.0, None), method="highs",
        )
        assert res_d.status == 0 and res_d.x is not None, f"Farkas dual failed for {name}: {res_d.message}"
        mu = np.asarray(res_d.x, dtype=np.float64)
        at_mu_inf = float(np.max(np.abs(A.T @ mu)))
        sum_mu = float(np.sum(mu))
        min_mu = float(np.min(mu))
        n_support = int(np.sum(mu > 1e-12))
        out.update({
            "feasible": False,
            "certificate_type": "DUAL_FARKAS_INFEASIBILITY",
            "farkas_min_mu": min_mu,
            "farkas_sum_mu": sum_mu,
            "farkas_AT_mu_inf": at_mu_inf,
            "farkas_support_size": n_support,
            "farkas_verified": bool(min_mu >= -1e-12 and abs(sum_mu - 1.0) <= 1e-9 and at_mu_inf <= 1e-9),
        })
    return out


# ---------------------------------------------------------------------------
# Closed-form CREMA-D irony additive construction check (all 36 cells!)
# ---------------------------------------------------------------------------

def verify_crema_closed_form_additive() -> dict[str, Any]:
    """Explicit closed-form additive logits for ALL 36 cells of 7-class CREMA-D irony:
       y(i, j) = i if i == j else 6  (i, j in {0..5}).
    Set a[i, 6] = b[j, 6] = 0; for k in {0..5}:
       a[i, k] = +1 if k == i else -10,  b[j, k] = +1 if k == j else -10.
    Check:
      - Diagonal (i, i): logit[i] = +2, logit[6] = 0, logit[k!=i,6] = -20  (margin >= 2!)
      - Off-diag (i, j): logit[6] = 0, logit[i] = logit[j] = -9, others -20 (margin >= 9!)
    """
    n_x, n_z, n_cls = 6, 6, 7
    a = np.full((n_x, n_cls), -10.0)
    b = np.full((n_z, n_cls), -10.0)
    a[:, 6] = 0.0
    b[:, 6] = 0.0
    for i in range(6):
        a[i, i] = 1.0
        b[i, i] = 1.0

    min_diag_margin = float("inf")
    min_off_margin = float("inf")
    correct = 0
    for i in range(6):
        for j in range(6):
            y = i if i == j else 6
            logits = a[i] + b[j]
            if int(np.argmax(logits)) == y:
                correct += 1
            best_other = max(logits[k] for k in range(n_cls) if k != y)
            m = float(logits[y] - best_other)
            if i == j:
                min_diag_margin = min(min_diag_margin, m)
            else:
                min_off_margin = min(min_off_margin, m)

    # NLL at scale t = 50
    tot_nll = 0.0
    for i in range(6):
        for j in range(6):
            y = i if i == j else 6
            logits = 50.0 * (a[i] + b[j])
            tot_nll += float(logsumexp(logits) - logits[y])
    return {
        "n_cells": 36,
        "accuracy": correct / 36.0,
        "min_diag_margin": min_diag_margin,
        "min_off_margin": min_off_margin,
        "nll_at_scale_50": tot_nll / 36.0,
        "verified": bool(correct == 36 and min_diag_margin >= 2.0 and min_off_margin >= 9.0 and tot_nll / 36.0 < 1e-12),
    }


# ---------------------------------------------------------------------------
# A2-S1 matched-PID verification (independent re-computation)
# ---------------------------------------------------------------------------

def h_bin(p: float) -> float:
    return -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p))


def verify_a2s1_pair() -> dict[str, Any]:
    """Verify A2-S1 matched-PID pair P(s=0.5261384521848657) vs Q(t=0.53, u=0.69)."""
    t, u = 0.53, 0.69
    s = 0.5261384521848657

    def joint_mat(tv: float, uv: float) -> np.ndarray:
        # Exact A2-S1 definition: P(x1,x2,y=0)=0.5*p0(t), P(x1,x2,y=1)=0.5*p1(u)
        # Rows: (0,0), (0,1), (1,0), (1,1); cols: y in {0,1}
        return np.array([
            [tv / 2.0, (uv - 0.5) / 2.0],
            [(0.75 - tv) / 2.0, (0.75 - uv) / 2.0],
            [(0.75 - tv) / 2.0, (0.75 - uv) / 2.0],
            [(tv - 0.5) / 2.0, uv / 2.0],
        ], dtype=np.float64)

    P = joint_mat(s, s)
    Q = joint_mat(t, u)

    def cond_ent_and_add_excess(J: np.ndarray) -> tuple[float, float, float]:
        w = J.sum(axis=1)
        p1 = J[:, 1] / w
        H_cond = float(np.sum(w * (-(p1 * np.log(p1) + (1.0 - p1) * np.log(1.0 - p1)))))
        Phi = np.array([[1.0, -1.0, -1.0], [1.0, -1.0, 1.0], [1.0, 1.0, -1.0], [1.0, 1.0, 1.0]])

        def fg(th):
            eta = Phi @ th
            q = expit(eta)
            loss = float(np.sum(w * (np.logaddexp(0.0, eta) - p1 * eta)))
            grad = Phi.T @ (w * (q - p1))
            return loss, grad

        res = minimize(fg, np.zeros(3), jac=True, method="L-BFGS-B", options={"ftol": 0.0, "gtol": 1e-13})
        R_add = float(res.fun)
        return H_cond, R_add, R_add - H_cond

    Hp, Rp_add, exc_p = cond_ent_and_add_excess(P)
    Hq, Rq_add, exc_q = cond_ent_and_add_excess(Q)
    # Marginals
    def marg_x1y(J):
        return np.array([J[0] + J[1], J[2] + J[3]])
    def marg_x2y(J):
        return np.array([J[0] + J[2], J[1] + J[3]])

    marg_diff = max(
        float(np.max(np.abs(marg_x1y(P) - marg_x1y(Q)))),
        float(np.max(np.abs(marg_x2y(P) - marg_x2y(Q)))),
    )
    return {
        "P_sum": float(P.sum()),
        "Q_sum": float(Q.sum()),
        "P_H_cond": Hp,
        "Q_H_cond": Hq,
        "H_cond_diff": abs(Hp - Hq),
        "marginal_diff": marg_diff,
        "P_additive_excess_risk": exc_p,
        "Q_additive_excess_risk": exc_q,
        "I_unimodal_nats": math.log(2.0) - h_bin(0.25),
        "S_broja_nats": h_bin(0.25) - Hp,
        "verified": bool(
            abs(P.sum() - 1.0) <= 1e-14
            and abs(Q.sum() - 1.0) <= 1e-14
            and abs(Hp - Hq) <= 1e-12
            and marg_diff <= 1e-15
            and exc_p <= 1e-12
            and abs(exc_q - 0.0862923069749) <= 1e-7
        ),
    }


# ---------------------------------------------------------------------------
# Gate 3 — Matched-task deterministic multiclass pair on identical 3x3 inputs
# ---------------------------------------------------------------------------

def verify_deterministic_matched_3x3() -> dict[str, Any]:
    """Check whether identical uniform 3x3 inputs (K=3, balanced 3 cells/class)
    support a deterministic pair differing in additive-logit feasibility while
    matching exact unimodal Bayes accuracy & H(Y|X_i).
    """
    # Task A (additive): Y = x1 (H(Y|X1)=0, H(Y|X2)=ln3) -> strictly unimodal, not symmetric.
    # Task B (cyclic Latin square): Y = (x1 + x2) mod 3 (H(Y|X1)=ln3, H(Y|X2)=ln3, H(Y|X1,X2)=0).
    cells_add = [(i, j, i) for i in range(3) for j in range(3)]
    cells_latin = [(i, j, (i + j) % 3) for i in range(3) for j in range(3)]
    c_add = certify_additive_separability("3x3_deterministic_additive_Y_eq_X1", 3, 3, 3, cells_add)
    c_latin = certify_additive_separability("3x3_deterministic_latin_square_mod3", 3, 3, 3, cells_latin)

    # Compare binary XOR (full 2x2) with deterministic additive function matching H(Y|Xi)=ln2?
    # Impossible for deterministic balanced binary on 2x2: prove by exhaustive enumeration!
    all_det_2x2 = []
    for bits in range(16):
        y = [(bits >> t) & 1 for t in range(4)]
        if sum(y) != 2:
            continue
        # H(Y|X1) == ln 2 iff row sums are both 1; H(Y|X2) == ln 2 iff col sums are both 1
        row_ok = (y[0] + y[1] == 1) and (y[2] + y[3] == 1)
        col_ok = (y[0] + y[2] == 1) and (y[1] + y[3] == 1)
        if row_ok and col_ok:
            all_det_2x2.append(y)
    # Check every one of them is LP-infeasible!
    n_feasible_balanced_zero_uni = 0
    for y in all_det_2x2:
        cells = [(0, 0, y[0]), (0, 1, y[1]), (1, 0, y[2]), (1, 1, y[3])]
        if certify_additive_separability("enum", 2, 2, 2, cells)["feasible"]:
            n_feasible_balanced_zero_uni += 1

    return {
        "det_3x3_additive_feasible": c_add["feasible"],
        "det_3x3_latin_feasible": c_latin["feasible"],
        "det_3x3_latin_farkas_verified": c_latin.get("farkas_verified", False),
        "binary_2x2_balanced_zero_unimodal_count": len(all_det_2x2),
        "binary_2x2_balanced_zero_unimodal_additive_feasible_count": n_feasible_balanced_zero_uni,
        "incompatibility_theorem_verified": bool(len(all_det_2x2) == 2 and n_feasible_balanced_zero_uni == 0),
    }


def main() -> None:
    t0 = time.time()
    os.makedirs(RECEIPTS, exist_ok=True)

    # Gate 2: LP certifications
    contradiction_map = {0: [], 1: [2, 3, 4, 5], 2: [1], 3: [1], 4: [1], 5: [1]}
    crema_14 = [(i, i, i) for i in range(6)] + [
        (i, j, 6) for i, js in contradiction_map.items() for j in js
    ]
    crema_36 = [(i, j, i if i == j else 6) for i in range(6) for j in range(6)]
    xor_full = [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)]
    xor_3cell = [(0, 1, 1), (1, 0, 1), (1, 1, 0)]
    comm_syn_10 = [(i, j, 1 if i == j else 0) for i in range(10) for j in range(10)]
    comm_share_10 = [(i, j, i) for i in range(10) for j in range(10)]

    certs = [
        certify_additive_separability("CREMA_D_irony_14cell_contradiction_map", 6, 6, 7, crema_14),
        certify_additive_separability("CREMA_D_irony_full_36cell_cartesian", 6, 6, 7, crema_36),
        certify_additive_separability("Binary_XOR_full_2x2", 2, 2, 2, xor_full),
        certify_additive_separability("Binary_XOR_missing_corner_3cell", 2, 2, 2, xor_3cell),
        certify_additive_separability("CoMM_trifeatures_synergy_10x10_binary_match", 10, 10, 2, comm_syn_10),
        certify_additive_separability("CoMM_trifeatures_share_10x10_10class", 10, 10, 10, comm_share_10),
    ]
    cert_map = {c["name"]: c for c in certs}
    closed_form = verify_crema_closed_form_additive()
    a2s1 = verify_a2s1_pair()
    matched = verify_deterministic_matched_3x3()

    checks = {
        "crema_14_additively_separable_primal": bool(cert_map["CREMA_D_irony_14cell_contradiction_map"]["feasible"] and cert_map["CREMA_D_irony_14cell_contradiction_map"]["primal_verified"]),
        "crema_36_full_cartesian_additively_separable_primal": bool(cert_map["CREMA_D_irony_full_36cell_cartesian"]["feasible"] and cert_map["CREMA_D_irony_full_36cell_cartesian"]["primal_verified"]),
        "crema_36_closed_form_nll_below_1e-12": closed_form["verified"],
        "xor_full_infeasible_farkas_verified": bool((not cert_map["Binary_XOR_full_2x2"]["feasible"]) and cert_map["Binary_XOR_full_2x2"]["farkas_verified"]),
        "xor_3cell_feasible_primal": bool(cert_map["Binary_XOR_missing_corner_3cell"]["feasible"] and cert_map["Binary_XOR_missing_corner_3cell"]["primal_verified"]),
        "comm_synergy_10x10_infeasible_farkas_verified": bool((not cert_map["CoMM_trifeatures_synergy_10x10_binary_match"]["feasible"]) and cert_map["CoMM_trifeatures_synergy_10x10_binary_match"]["farkas_verified"]),
        "comm_share_10x10_feasible_primal": bool(cert_map["CoMM_trifeatures_share_10x10_10class"]["feasible"] and cert_map["CoMM_trifeatures_share_10x10_10class"]["primal_verified"]),
        "a2s1_matched_pid_pair_verified": a2s1["verified"],
        "binary_2x2_deterministic_incompatibility_verified": matched["incompatibility_theorem_verified"],
        "latin_3x3_infeasible_farkas_verified": bool((not matched["det_3x3_latin_feasible"]) and matched["det_3x3_latin_farkas_verified"]),
    }

    receipt = {
        "schema_version": "paper_a_a3p_verification_v1",
        "status": "A3P_ALL_VERIFIED" if all(checks.values()) else "A3P_FAILED",
        "all_checks_passed": all(checks.values()),
        "n_checks": len(checks),
        "n_passed": sum(1 for v in checks.values() if v),
        "date": "2026-12-25",
        "checks": checks,
        "lp_certifications": certs,
        "crema_36_closed_form": closed_form,
        "a2s1_matched_pid_pair": a2s1,
        "gate3_matched_task_checks": matched,
        "elapsed_s": float(time.time() - t0),
    }
    with open(os.path.join(RECEIPTS, "A3P_VERIFICATION_RECEIPT.json"), "w", encoding="utf-8") as fp:
        json.dump(receipt, fp, indent=2, sort_keys=True)

    print(json.dumps({
        "status": receipt["status"],
        "n_passed": receipt["n_passed"],
        "n_checks": receipt["n_checks"],
        "checks": checks,
        "elapsed_s": receipt["elapsed_s"],
    }, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
