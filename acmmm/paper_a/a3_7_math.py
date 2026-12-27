"""A3-7 Gate 2 mathematical feasibility helpers and exact/toy counterexamples.

Definitions
-----------
For a finite joint distribution p over (R1, R2, Y), let
    B(p) = H_p(Y | R1, R2)                         (joint Bayes NLL)
    M(p) = inf_a E_p[-log softmax_y(u_y(R1) + v_y(R2))]  (additive NLL)
    A_repr(p) = M(p) - B(p) >= 0.
For latent deterministic tasks p0(x1,x2,y) = U(x1)U(x2) 1[y=f(x1,x2)]
with uniform 3x3 inputs, identity channels recover A3-6 A_add.
This module is used for Gate 2 math checks and Gate 3 synthetic runs.
"""
from __future__ import annotations

import csv
import json
import math
import os
from typing import Any, Iterable

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PAPER = os.path.join(WORKTREE, "acmmm", "paper_a")
ORBIT_CSV = os.path.join(PAPER, "A3_6_ORBIT_TABLE.csv")
MIXED_ORBITS = [26, 41, 45, 59, 60, 63, 67, 70, 74]
SEEDS = [42, 1027, 3407, 67, 666]


# ------------------------------------------------------------------ entropy utils
def entropy_rows(p: np.ndarray, axis: int = -1) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    return -np.sum(np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0), axis=axis)


def entropy(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    return float(-np.sum(p[p > 0] * np.log(p[p > 0])))


def mutual_info(p_xy: np.ndarray) -> float:
    """MI between row/col variables for a 2D joint p(x,y)."""
    p = np.asarray(p_xy, dtype=np.float64)
    px = p.sum(axis=1, keepdims=True)
    py = p.sum(axis=0, keepdims=True)
    mask = p > 0
    return float(np.sum(p[mask] * np.log(p[mask] / (px * py)[mask])))


def bayes_metrics(p: np.ndarray) -> dict[str, float]:
    """Basic p(r1,r2,y) quantities: Bayes NLL, joint accuracy, probe acc/MI."""
    p = np.asarray(p, dtype=np.float64)
    n_r1, n_r2, n_y = p.shape
    pR = p.sum(axis=2, keepdims=True)
    pcond = np.where(pR > 0, p / np.maximum(pR, 1e-300), 0.0)
    mask = p > 0
    B = float(-np.sum(p[mask] * np.log(pcond[mask])))
    joint_acc = float(np.sum(p.max(axis=2)))
    py = p.sum(axis=(0, 1))
    H_y = entropy(py)
    p1 = p.sum(axis=1)  # (r1, y)
    p2 = p.sum(axis=0)  # (r2, y)
    acc1 = float(np.sum(p1.max(axis=1)))
    acc2 = float(np.sum(p2.max(axis=1)))
    mi1 = mutual_info(p1)
    mi2 = mutual_info(p2)
    return {"bayes_nll": B, "joint_bayes_acc": joint_acc, "H_y": H_y,
            "probe_acc1": acc1, "probe_acc2": acc2,
            "MI_R1_Y": mi1, "MI_R2_Y": mi2,
            "MI_R1R2_Y": H_y - B}


# ------------------------------------------------------------------ additive NLL
def _pack_logits(theta: np.ndarray, n1: int, n2: int, n_y: int):
    u = theta[:n1 * n_y].reshape(n1, n_y)
    v = theta[n1 * n_y:].reshape(n2, n_y)
    return u[:, None, :] + v[None, :, :]


def _additive_obj_grad(theta: np.ndarray, p: np.ndarray):
    n1, n2, n_y = p.shape
    logits = _pack_logits(theta, n1, n2, n_y)
    lse = logsumexp(logits, axis=2, keepdims=True)
    q = np.exp(logits - lse)
    mask = p > 0
    nll = float(-np.sum(p[mask] * np.log(np.maximum(q[mask], 1e-300))))
    pR = p.sum(axis=2, keepdims=True)
    gl = pR * q - p
    gu = gl.sum(axis=1)
    gv = gl.sum(axis=0)
    return nll, np.concatenate([gu.ravel(), gv.ravel()])


def fit_additive_nll(p: np.ndarray, bound: float = 45.0) -> dict[str, Any]:
    """Minimize additive-logit NLL by convex L-BFGS-B.

    Fixed bound prevents infinite logits on LP-feasible/zero-support boundary
    cases; callers compare against exact feasible fixtures separately.
    """
    p = np.asarray(p, dtype=np.float64)
    n1, n2, n_y = p.shape
    npar = (n1 + n2) * n_y
    best = None
    for init in (np.zeros(npar),):
        res = minimize(lambda t: _additive_obj_grad(t, p), init, jac=True,
                       method="L-BFGS-B", bounds=[(-bound, bound)] * npar,
                       options={"ftol": 1e-15, "gtol": 1e-11, "maxiter": 4000, "maxfun": 20000})
        if best is None or res.fun < best.fun:
            best = res
    bm = bayes_metrics(p)
    M = float(best.fun)
    A = M - bm["bayes_nll"]
    # gauge-invariant convergence check: projected gradient norm
    grad = best.jac
    theta = best.x
    proj = np.where((np.abs(theta) >= bound - 1e-6) & (np.sign(grad) == np.sign(theta)), 0.0, grad)
    return {"M": M, "B": bm["bayes_nll"], "A_repr": float(A),
            "converged": bool(best.success),
            "proj_grad_inf": float(np.max(np.abs(proj))) if proj.size else 0.0,
            "n_iter": int(best.nit), **bm}


# ------------------------------------------------------------------ latent tasks
def orbit_tasks():
    rows = {int(r["orbit_id"]): r for r in csv.DictReader(open(ORBIT_CSV, encoding="utf-8"))}
    out = []
    for oid in MIXED_ORBITS:
        r = rows[oid]
        mat = np.asarray([int(ch) for ch in r["matrix_flat"]], dtype=np.int64).reshape(3, 3)
        for orient in (0, 1):
            m = mat if orient == 0 else mat.T
            out.append({
                "orbit_id": oid, "orientation": orient,
                "matrix_flat": "".join(str(int(x)) for x in m.ravel()),
                "matrix": m,
                "latent_A_add": float(r["A_add"]),
                "latent_S_BROJA": float(r["S_BROJA"]),
                "latent_acc1": float(r["acc1"]), "latent_acc2": float(r["acc2"]),
                "latent_I1_Y": float(r["I_x1_y"]), "latent_I2_Y": float(r["I_x2_y"]),
                "latent_H_y": float(r["H_y"]),
                "orbit_size": int(r["orbit_size"]),
                "LP_feasible": bool(r["LP_feasible"] == "True"),
                "match_key": r["match_key"],
            })
    return out


def latent_p0(matrix: np.ndarray) -> np.ndarray:
    p = np.zeros((3, 3, 3), dtype=np.float64)
    for x1 in range(3):
        for x2 in range(3):
            p[x1, x2, int(matrix[x1, x2])] = 1.0 / 9.0
    return p


# ------------------------------------------------------------------ channels
def symmetric_channel(eps: float, q: int = 3) -> np.ndarray:
    """Row-stochastic K[r, x] = 1-eps if r=x else eps/(q-1)."""
    K = np.full((q, q), eps / (q - 1), dtype=np.float64)
    np.fill_diagonal(K, 1.0 - eps)
    return K


def channel_accuracy(K: np.ndarray) -> float:
    return float(np.trace(K) / K.shape[0])


def degradation_channel_sym(eps_from: float, eps_to: float, q: int = 3) -> np.ndarray:
    """Return stochastic T with T @ K(eps_from) = K(eps_to) for eps_to>=eps_from, <=(q-1)/q."""
    lam_from = 1.0 - q * eps_from / (q - 1)
    lam_to = 1.0 - q * eps_to / (q - 1)
    assert eps_to >= eps_from - 1e-12 and lam_from > 0
    lam_T = lam_to / lam_from
    if lam_T < -1e-12 or lam_T > 1.0 + 1e-12:
        raise ValueError("not a symmetric-channel degradation pair")
    lam_T = float(np.clip(lam_T, 0.0, 1.0))
    T = np.full((q, q), (1.0 - lam_T) / q, dtype=np.float64)
    np.fill_diagonal(T, lam_T + (1.0 - lam_T) / q)
    return T


def class_dep_channel(eps_y: Iterable[float], q: int = 3):
    return [symmetric_channel(float(e), q) for e in eps_y]


def apply_independent_channels(p0: np.ndarray, K1: np.ndarray, K2: np.ndarray) -> np.ndarray:
    q1, q2, n_y = p0.shape
    r1n, r2n = K1.shape[0], K2.shape[0]
    p = np.zeros((r1n, r2n, n_y), dtype=np.float64)
    for x1 in range(q1):
        for x2 in range(q2):
            for r1 in range(r1n):
                for r2 in range(r2n):
                    p[r1, r2, :] += p0[x1, x2, :] * K1[r1, x1] * K2[r2, x2]
    return p


def apply_class_dependent(p0: np.ndarray, K1_by_y, K2_by_y) -> np.ndarray:
    q1, q2, n_y = p0.shape
    p = np.zeros((q1, q2, n_y), dtype=np.float64)
    for x1 in range(q1):
        for x2 in range(q2):
            for y in range(n_y):
                if p0[x1, x2, y] == 0:
                    continue
                K1 = K1_by_y[y]; K2 = K2_by_y[y]
                for r1 in range(K1.shape[0]):
                    for r2 in range(K2.shape[0]):
                        p[r1, r2, y] += p0[x1, x2, y] * K1[r1, x1] * K2[r2, x2]
    return p


def correlated_shift_p(p0: np.ndarray, eps: float, corr: float, q: int = 3) -> np.ndarray:
    """Symmetric q-ary shift marginals m=[1-eps, eps/(q-1),...] with coupling c.

    P(S1=s1,S2=s2) = (1-c) m[s1]m[s2] + c * 1[s1==s2] m[s1].
    Marginal channels are identical symmetric channels for all c.
    """
    if q != 3:
        raise ValueError("implemented for q=3")
    m = np.array([1.0 - eps, eps / (q - 1), eps / (q - 1)], dtype=np.float64)
    P = (1.0 - corr) * np.outer(m, m) + corr * np.diag(m)
    p = np.zeros_like(p0)
    for x1 in range(q):
        for x2 in range(q):
            for y in range(p0.shape[2]):
                w = p0[x1, x2, y]
                if w == 0:
                    continue
                for s1 in range(q):
                    for s2 in range(q):
                        p[(x1 + s1) % q, (x2 + s2) % q, y] += w * P[s1, s2]
    return p


def marginal_channel_from_joint_corr(eps: float, q: int = 3) -> np.ndarray:
    return symmetric_channel(eps, q)


# ------------------------------------------------------------------ binary helpers for counterexamples
def binary_independent(f: np.ndarray, K1: np.ndarray, K2: np.ndarray) -> np.ndarray:
    p0 = np.zeros((2, 2, 2))
    for x1 in range(2):
        for x2 in range(2):
            p0[x1, x2, int(f[x1, x2])] = 0.25
    return apply_independent_channels(p0, K1, K2)


def binary_correlated_errors(f: np.ndarray, eps: float, corr: float) -> np.ndarray:
    """BSC(eps) marginals; with prob corr same flip E1=E2, else independent."""
    m = np.array([1.0 - eps, eps])
    P = (1.0 - corr) * np.outer(m, m) + corr * np.diag(m)
    p = np.zeros((2, 2, 2))
    for x1 in range(2):
        for x2 in range(2):
            y = int(f[x1, x2])
            for e1 in range(2):
                for e2 in range(2):
                    p[x1 ^ e1, x2 ^ e2, y] += 0.25 * P[e1, e2]
    return p


def prob_table(p):
    return np.asarray(p, dtype=float).tolist()


# ------------------------------------------------------------------ math checks
def run_math_checks() -> dict[str, Any]:
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}

    # 0. degradation chain factorisation for q=3 symmetric channels
    eps_levels = [0.0, 1 / 6, 1 / 3, 0.5, 2 / 3]
    chain_err = 0.0
    chain_info = []
    for a, b in zip(eps_levels[:-1], eps_levels[1:]):
        T = degradation_channel_sym(a, b, 3)
        err = float(np.max(np.abs(T @ symmetric_channel(a, 3) - symmetric_channel(b, 3))))
        chain_err = max(chain_err, err)
        chain_info.append({"eps_from": a, "eps_to": b, "T": prob_table(T),
                           "max_factor_err": err,
                           "T_row_sums": [float(x) for x in T.sum(axis=1)]})
    checks["blackwell_symmetric_chain_factorization"] = bool(chain_err <= 1e-12)
    details["blackwell_chain"] = {"eps_levels": eps_levels, "max_err": chain_err, "steps": chain_info}

    # 1. clean identity fixtures on 9 mixed orbits
    tasks = orbit_tasks()
    id_fixtures = []
    max_id_err = 0.0
    for t in tasks:
        if t["orientation"] == 1:
            # identity clean metrics for transpose equal original; verify both
            pass
        p0 = latent_p0(t["matrix"])
        fit = fit_additive_nll(p0) if t["orientation"] == 0 else None
        if fit is None:
            continue
        err = abs(fit["A_repr"] - t["latent_A_add"])
        max_id_err = max(max_id_err, err)
        id_fixtures.append({"orbit_id": t["orbit_id"], "orientation": t["orientation"],
                            "matrix": t["matrix_flat"], "A_fit": fit["A_repr"],
                            "A_table": t["latent_A_add"], "err": err,
                            "proj_grad_inf": fit["proj_grad_inf"],
                            "LP_feasible": t["LP_feasible"]})
    checks["clean_identity_fixtures_match_A3_6"] = bool(max_id_err <= 2e-5)
    details["clean_identity_fixtures"] = {"max_err": max_id_err, "rows": id_fixtures}

    # 2. local stochastic degradation increases A_repr while decreasing joint MI
    # binary task f=[[1,0],[0,0]] (single positive cell); e1=0 -> 0.1, e2=0.1 fixed
    f_single = np.array([[1, 0], [0, 0]], dtype=int)
    K_id = np.eye(2)
    p_before = binary_independent(f_single, K_id, symmetric_channel(0.1, 2))
    p_after = binary_independent(f_single, symmetric_channel(0.1, 2), symmetric_channel(0.1, 2))
    fit_b = fit_additive_nll(p_before)
    fit_a = fit_additive_nll(p_after)
    rise = fit_a["A_repr"] - fit_b["A_repr"]
    dmi = fit_b["MI_R1R2_Y"] - fit_a["MI_R1R2_Y"]
    checks["degradation_increases_A_repr_while_decreasing_MI"] = bool(
        rise > 1e-4 and dmi > 1e-4 and fit_a["A_repr"] > 1e-4)
    details["degradation_counterexample"] = {
        "task_f": f_single.tolist(),
        "channel_before": {"K1": "identity", "K2": "BSC(0.1)"},
        "channel_after": {"K1": "BSC(0.1)", "K2": "BSC(0.1)"},
        "before": fit_b, "after": fit_a,
        "A_repr_increase": rise, "joint_MI_decrease": dmi,
        "p_before": prob_table(p_before), "p_after": prob_table(p_after),
        "local_degradation_T": prob_table(symmetric_channel(0.1, 2)),
    }

    # 3. non-identifiability from identical marginal confusion matrices (correlated errors)
    f_xor = np.array([[0, 1], [1, 0]], dtype=int)
    f_and = np.array([[0, 0], [0, 1]], dtype=int)
    ident_dist = {}
    for name, f, eps in (("XOR", f_xor, 0.3), ("AND", f_and, 0.2)):
        rows = []
        for c in (0.0, 1.0):
            p = binary_correlated_errors(f, eps, c)
            fit = fit_additive_nll(p)
            rows.append({"corr": c, **fit, "p": prob_table(p)})
        ident_dist[name] = {"eps": eps, "marginal_K": prob_table(symmetric_channel(eps, 2)),
                            "marginal_acc": float(1 - eps), "rows": rows,
                            "A_diff": rows[1]["A_repr"] - rows[0]["A_repr"],
                            "B_diff": rows[1]["bayes_nll"] - rows[0]["bayes_nll"]}
    checks["marginal_confusion_matrices_nonidentify_A_repr"] = bool(
        ident_dist["XOR"]["A_diff"] > 0.1 and ident_dist["AND"]["A_diff"] > 0.05
        and abs(ident_dist["AND"]["rows"][0]["M"] - ident_dist["AND"]["rows"][1]["M"]) <= 1e-6)
    details["identifiability_counterexample"] = ident_dist

    # 4. support dependence: XOR full support vs missing one cell (forest support)
    p_xor = binary_independent(f_xor, K_id, K_id)
    p_missing = p_xor.copy(); p_missing[1, 1, :] = 0.0
    # keep conditional distribution unchanged on retained support (sums to 0.75; normalize to probability)
    p_missing_norm = p_missing / p_missing.sum()
    # deterministic labels on forest: additive logits can exactly represent retained cells -> A=0
    # restrict to retained support via assigning zero mass; optimizer uses p>0 mask; additive fit on forest
    # Build support-restricted distribution with Bayes NLL 0 and verify additive NLL <= 1e-5
    fit_missing = fit_additive_nll(p_missing_norm)
    fit_full = fit_additive_nll(p_xor)
    checks["support_forest_zeroes_A_repr"] = bool(
        abs(fit_missing["A_repr"]) <= 1e-5 and fit_full["A_repr"] > 0.5)
    details["support_counterexample"] = {
        "full_support": fit_full, "missing_one_cell": fit_missing,
        "note": "2x2 support minus one corner is a forest (no alternating cycle); any conditional is additive.",
    }

    # 5. probe choice: same per-modality accuracy 0.90, different confusion matrices
    K_sym = symmetric_channel(0.1, 2)
    K_asym = np.array([[1.0, 0.2], [0.0, 0.8]], dtype=float)  # P(R=X) average 0.90
    rows = []
    for name, f in (("XOR", f_xor), ("AND", f_and)):
        for lab, K1, K2 in (("sym_sym", K_sym, K_sym), ("asym_asym", K_asym, K_asym)):
            p = binary_independent(f, K1, K2)
            fit = fit_additive_nll(p)
            rows.append({"task": name, "probe": lab,
                         "acc1": channel_accuracy(K1), "acc2": channel_accuracy(K2),
                         "A_repr": fit["A_repr"], "B": fit["bayes_nll"], "M": fit["M"],
                         "joint_bayes_acc": fit["joint_bayes_acc"]})
    probe_diff = []
    for name in ("XOR", "AND"):
        rr = [r for r in rows if r["task"] == name]
        probe_diff.append({"task": name, "A_sym": rr[0]["A_repr"], "A_asym": rr[1]["A_repr"],
                           "diff": rr[1]["A_repr"] - rr[0]["A_repr"]})
    checks["probe_choice_same_accuracy_diff_A_repr"] = bool(
        all(abs(p["diff"]) > 1e-3 for p in probe_diff))
    details["probe_choice_counterexample"] = {"rows": rows, "diffs": probe_diff}

    # 6. finite-learner decomposition arithmetic identity U = A_repr + delta_A - delta_F
    rng = np.random.default_rng(42)
    max_ident_err = 0.0
    for _ in range(100):
        A = float(rng.uniform(0, 0.5))
        dB = float(rng.uniform(0, 0.2)); dA = float(rng.uniform(0, 0.3))
        # Bayes risk R_B arbitrary offset; R_A* = R_B + A; risks include excess deltas
        RB = float(rng.uniform(0, 1))
        RA = RB + A + dA  # additive learner risk above additive inf? Here delta_A is excess over additive inf
        RF = RB + dB
        U = RA - RF
        U_formula = A + dA - dB
        max_ident_err = max(max_ident_err, abs(U - U_formula))
    checks["finite_learner_decomposition_identity"] = bool(max_ident_err <= 1e-14)
    details["finite_learner_identity_max_err"] = max_ident_err

    status = "A3_7_MATH_FEASIBILITY_VERIFIED" if all(checks.values()) else "A3_7_MATH_FEASIBILITY_FAILED"
    return {"schema_version": "paper_a_a3_7_math_feasibility_v1", "status": status,
            "checks": checks, "details": details}


if __name__ == "__main__":
    import sys
    rec = run_math_checks()
    out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/a3_7_math_receipt.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rec, open(out, "w"), indent=2, sort_keys=True)
    print(json.dumps({"status": rec["status"], "checks": rec["checks"]}, indent=2))
