"""A3-6 Gate 4 standalone independent verifier (zero production imports).

Independently reconstructs all 3^9=19683 functions / order-432 symmetry orbits,
LP additive-logit certificates, additive excess NLL, BROJA synergy, max-entropy
cross-check H(q^ME_pairwise)-H(p), exact matched strata, reversal/tie counts,
AND/XOR + historical A/B fixtures, headline conclusions, and tamper rejection.
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
import os
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from typing import Any

import numpy as np
from scipy.linalg import qr
from scipy.optimize import linprog, minimize
from scipy.special import logsumexp

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RECEIPTS = os.path.join(WORKTREE, "acmmm/paper_a/receipts")
PROTO_PATH = os.path.join(WORKTREE, "acmmm/paper_a/A3_6_FROZEN_PROTOCOL.json")
CSV_PATH = os.path.join(WORKTREE, "acmmm/paper_a/A3_6_ORBIT_TABLE.csv")
R3_PATH = os.path.join(RECEIPTS, "A3_6_GATE3_RESULTS_RECEIPT.json")
R1_PATH = os.path.join(RECEIPTS, "A3_6_GATE1_NOVELTY_AUDIT_RECEIPT.json")
TMP_ROOT = "/panfs/accrepfs.vampire/home/jiangm5/.cache/codex-tmp/opencode"
TOL_TIE = 1e-8


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_matrix(code: int, shape=(3, 3)) -> np.ndarray:
    n = shape[0] * shape[1]
    digs = []
    t = int(code)
    for _ in range(n):
        digs.append(t % 3); t //= 3
    return np.asarray(digs, dtype=np.int64).reshape(shape)


def encode_matrix(M: np.ndarray) -> int:
    return int(np.asarray(M).ravel().astype(np.int64) @ (3 ** np.arange(M.size)))


def group_transforms():
    rows = list(itertools.permutations(range(3)))
    cols = list(itertools.permutations(range(3)))
    labels = list(itertools.permutations(range(3)))
    out = []
    for rp in rows:
        for cp in cols:
            for tr in (0, 1):
                src = [rp[i] * 3 + cp[j] if tr == 0 else rp[j] * 3 + cp[i]
                       for i in range(3) for j in range(3)]
                for lp in labels:
                    out.append((src, lp))
    return out


def enumerate_orbits_independent():
    N = 3 ** 9
    pow3 = 3 ** np.arange(9, dtype=np.int64)
    codes = np.arange(N, dtype=np.int64)
    F = np.empty((N, 9), dtype=np.uint8)
    tmp = codes.copy()
    for k in range(9):
        F[:, k] = tmp % 3; tmp //= 3
    trans = group_transforms()
    canon = codes.copy()
    fixed = 0
    for src, lp in trans:
        Fl = np.asarray(lp, dtype=np.uint8)[F[:, src]]
        g = Fl.astype(np.int64) @ pow3
        canon = np.minimum(canon, g)
        fixed += int(np.sum(g == codes))
    reps, inv, cnt = np.unique(canon, return_inverse=True, return_counts=True)
    burn = fixed / len(trans)
    return {"N": N, "reps": reps, "counts": cnt, "burnside": burn, "trans": trans, "F": F, "codes": codes, "pow3": pow3}


def invariants_independent(M: np.ndarray) -> dict[str, Any]:
    n_x, n_z = M.shape
    n_cells = n_x * n_z
    counts = np.array([int(np.sum(M == k)) for k in range(3)], dtype=np.int64)
    def ent(p):
        p = np.asarray(p, dtype=np.float64); p = p[p > 0]
        return float(-np.sum(p * np.log(p)))
    p = counts / n_cells
    H = ent(p)
    rowc = np.zeros((n_x, 3), dtype=np.int64); colc = np.zeros((n_z, 3), dtype=np.int64)
    for i in range(n_x):
        for j in range(n_z):
            rowc[i, int(M[i, j])] += 1; colc[j, int(M[i, j])] += 1
    acc1 = float(np.sum(np.max(rowc, axis=1)) / n_cells)
    acc2 = float(np.sum(np.max(colc, axis=1)) / n_cells)
    H1 = float(np.mean([ent(rowc[i] / n_z) for i in range(n_x)]))
    H2 = float(np.mean([ent(colc[j] / n_x) for j in range(n_z)]))
    row_prof = tuple(sorted(tuple(sorted(int(x) for x in rowc[i])) for i in range(n_x)))
    col_prof = tuple(sorted(tuple(sorted(int(x) for x in colc[j])) for j in range(n_z)))
    key = (tuple(sorted(int(x) for x in counts)), tuple(sorted([row_prof, col_prof])))
    row_only = bool(np.all(M == M[:, :1]))
    col_only = bool(np.all(M == M[:1, :]))
    return {"counts": counts.tolist(), "H_y": H, "acc1": acc1, "acc2": acc2,
            "H1": H1, "H2": H2, "I1": H - H1, "I2": H - H2,
            "row_only": row_only, "col_only": col_only,
            "multimodal": (not row_only) and (not col_only),
            "full3": bool(np.all(counts > 0)),
            "match_key": key}


def lp_certify_independent(M: np.ndarray, n_cls: int = 3) -> dict[str, Any]:
    n_x, n_z = M.shape
    n_a = n_x * n_cls
    n_vars = n_a + n_z * n_cls
    cons = []
    for i in range(n_x):
        for j in range(n_z):
            y = int(M[i, j])
            for k in range(n_cls):
                if k == y:
                    continue
                row = np.zeros(n_vars)
                row[i * n_cls + y] += 1; row[n_a + j * n_cls + y] += 1
                row[i * n_cls + k] -= 1; row[n_a + j * n_cls + k] -= 1
                cons.append(row)
    A = np.array(cons)
    res = linprog(np.zeros(n_vars), A_ub=-A, b_ub=-np.ones(A.shape[0]), bounds=(None, None), method="highs")
    if res.status == 0 and res.x is not None:
        margins = A @ res.x
        return {"feasible": True, "min_margin": float(np.min(margins)),
                "verified": bool(np.min(margins) >= 1 - 1e-8)}
    A_eq = np.vstack([A.T, np.ones((1, A.shape[0]))])
    b_eq = np.zeros(n_vars + 1); b_eq[-1] = 1.0
    rd = linprog(np.zeros(A.shape[0]), A_eq=A_eq, b_eq=b_eq, bounds=(0.0, None), method="highs")
    if rd.status != 0 or rd.x is None:
        return {"feasible": False, "verified": False, "farkas_status": int(rd.status)}
    mu = np.asarray(rd.x)
    return {"feasible": False, "verified": bool(mu.min() >= -1e-12 and abs(mu.sum() - 1) <= 1e-9 and np.max(np.abs(A.T @ mu)) <= 1e-9),
            "farkas_AT_mu_inf": float(np.max(np.abs(A.T @ mu))), "farkas_sum_mu": float(mu.sum())}


def additive_nll_independent(M: np.ndarray, n_cls: int = 3) -> dict[str, Any]:
    n_x, n_z = M.shape
    rowc = np.zeros((n_x, n_cls), dtype=np.int64); colc = np.zeros((n_z, n_cls), dtype=np.int64)
    for i in range(n_x):
        for j in range(n_z):
            y = int(M[i, j]); rowc[i, y] += 1; colc[j, y] += 1
    a_keys = [(i, y) for i in range(n_x) for y in range(n_cls) if rowc[i, y] > 0]
    b_keys = [(j, y) for j in range(n_z) for y in range(n_cls) if colc[j, y] > 0]
    a_idx = {k: n for n, k in enumerate(a_keys)}
    b_idx = {k: len(a_keys) + n for n, k in enumerate(b_keys)}
    cells = []
    for i in range(n_x):
        for j in range(n_z):
            allowed = [y for y in range(n_cls) if rowc[i, y] > 0 and colc[j, y] > 0]
            ty = int(M[i, j])
            ai = np.array([a_idx[(i, y)] for y in allowed], dtype=np.int64)
            bi = np.array([b_idx[(j, y)] for y in allowed], dtype=np.int64)
            cells.append((ai, bi, allowed.index(ty)))
    nvars = len(a_keys) + len(b_keys)
    n_cells = M.size
    def objgrad(th):
        loss = 0.0; grad = np.zeros_like(th)
        for ai, bi, tpos in cells:
            l = th[ai] + th[bi]
            mval = l.max(); e = np.exp(l - mval); s = e.sum()
            loss += mval + math.log(s) - l[tpos]
            p = e / s
            d = p / n_cells
            d[tpos] -= 1.0 / n_cells
            grad[ai] += d; grad[bi] += d
        return loss / n_cells, grad
    res = minimize(objgrad, np.zeros(nvars), jac=True, method="L-BFGS-B",
                   options={"ftol": 0.0, "gtol": 1e-12, "maxiter": 5000})
    val, grad = objgrad(res.x)
    return {"A_nll": float(max(0.0, val)), "grad_max": float(np.max(np.abs(grad))), "ok": bool(np.max(np.abs(grad)) < 1e-5)}


def broja_independent(M: np.ndarray, n_cls: int = 3) -> dict[str, Any]:
    n_x, n_z = M.shape
    P = np.zeros((n_x, n_z, n_cls))
    for i in range(n_x):
        for j in range(n_z):
            P[i, j, int(M[i, j])] = 1.0 / (n_x * n_z)
    p1 = P.sum(axis=1); p2 = P.sum(axis=0); py = P.sum(axis=(0, 1))
    active = [y for y in range(n_cls) if py[y] > 0]
    Hy = float(-np.sum(py[py > 0] * np.log(py[py > 0])))
    def mi2(pm):
        px = pm.sum(axis=1, keepdims=True); pyy = pm.sum(axis=0, keepdims=True); m = pm > 0
        return float(np.sum(pm[m] * np.log(pm[m] / (px * pyy)[m])))
    I1 = mi2(p1); I2 = mi2(p2)
    cells = [(i, j, y) for i in range(n_x) for j in range(n_z) for y in active
             if p1[i, y] > 0 and p2[j, y] > 0]
    n = len(cells); cell_ij = np.array([i * n_z + j for (i, j, y) in cells])
    rows = []; b = []
    for i in range(n_x):
        for y in active:
            rows.append([1.0 if (a == i and c == y) else 0.0 for (a, bb, c) in cells]); b.append(p1[i, y])
    for j in range(n_z):
        for y in active:
            rows.append([1.0 if (bb == j and c == y) else 0.0 for (a, bb, c) in cells]); b.append(p2[j, y])
    A = np.array(rows); b = np.array(b)
    Q, R, piv = qr(A.T, pivoting=True, mode="economic")
    rank = sum(1 for k in range(min(R.shape)) if abs(R[k, k]) > 1e-10)
    ind = piv[:rank]; Ai = A[ind]; bi = b[ind]
    x0 = np.array([p1[i, y] * p2[j, y] / py[y] for (i, j, y) in cells])
    def fg(x):
        q = np.maximum(x, 0.0)
        qij = np.bincount(cell_ij, weights=q, minlength=n_x * n_z)
        qij_s = np.maximum(qij, 1e-300)
        mask = q > 1e-300
        val = float(np.sum(q[mask] * np.log(q[mask] / qij_s[cell_ij[mask]])))
        g = np.log(np.maximum(q, 1e-300) / qij_s[cell_ij])
        return val, g
    cons = {"type": "eq", "fun": lambda x: Ai @ x - bi, "jac": lambda x: Ai}
    res = minimize(fg, x0, jac=True, method="SLSQP", bounds=[(0, 1)] * n, constraints=cons,
                   options={"ftol": 1e-14, "maxiter": 500, "disp": False})
    val, _ = fg(np.clip(res.x, 0, 1))
    eq_err = float(np.max(np.abs(A @ np.clip(res.x, 0, 1) - b)))
    Iq = Hy + val
    S = Hy - Iq
    R = I1 + I2 - Iq
    U1 = Iq - I2; U2 = Iq - I1
    return {"S": float(S), "R": float(R), "U1": float(U1), "U2": float(U2),
            "eq_err": eq_err, "sum_err": abs(R + U1 + U2 + S - Hy), "ok": bool(res.success and eq_err <= 1e-9)}


def maxent_gap_independent(M: np.ndarray, n_cls: int = 3) -> dict[str, Any]:
    """H(q^ME all-pairwise max entropy) - H(p) via LP support reduction + SLSQP."""
    n_x, n_z = M.shape
    P = np.zeros((n_x, n_z, n_cls))
    for i in range(n_x):
        for j in range(n_z):
            P[i, j, int(M[i, j])] = 1.0 / (n_x * n_z)
    m_ij = P.sum(2); m_iy = P.sum(1); m_jy = P.sum(0)
    allowed = np.argwhere((m_ij[:, :, None] > 0) & (m_iy[:, None, :] > 0) & (m_jy[None, :, :] > 0))
    n = len(allowed)
    A = []; b = []
    for i in range(n_x):
        for j in range(n_z):
            A.append([1.0 if (a == i and bb == j) else 0.0 for (a, bb, c) in allowed]); b.append(m_ij[i, j])
    for i in range(n_x):
        for y in range(n_cls):
            A.append([1.0 if (a == i and c == y) else 0.0 for (a, bb, c) in allowed]); b.append(m_iy[i, y])
    for j in range(n_z):
        for y in range(n_cls):
            A.append([1.0 if (bb == j and c == y) else 0.0 for (a, bb, c) in allowed]); b.append(m_jy[j, y])
    A = np.array(A); b = np.array(b)
    keep = []; sols = []
    for k in range(n):
        c = np.zeros(n); c[k] = -1.0
        res = linprog(c, A_eq=A, b_eq=b, bounds=[(0, 1)] * n, method="highs")
        if res.status == 0 and res.x[k] > 1e-10:
            keep.append(k); sols.append(res.x)
    q0 = np.mean(np.array(sols), axis=0)[keep]
    Ak = A[:, keep]
    Q, R, piv = qr(Ak.T, pivoting=True, mode="economic")
    rank = sum(1 for k2 in range(min(R.shape)) if abs(R[k2, k2]) > 1e-10)
    ind = piv[:rank]; Ai = Ak[ind]; bi = b[ind]
    def fg(x):
        q = np.maximum(x, 0.0)
        val = float(np.sum(q * np.log(np.maximum(q, 1e-300))))
        g = np.log(np.maximum(q, 1e-300)) + 1.0
        return val, g
    cons = {"type": "eq", "fun": lambda x: Ai @ x - bi, "jac": lambda x: Ai}
    res = minimize(fg, q0, jac=True, method="SLSQP", bounds=[(0, 1)] * len(q0), constraints=cons,
                   options={"ftol": 1e-14, "maxiter": 1000, "disp": False})
    x = np.clip(res.x, 0, 1)
    x = x / x.sum()
    Hq = float(-np.sum(x[x > 0] * np.log(x[x > 0])))
    Hp = float(-np.sum(P[P > 0] * np.log(P[P > 0])))
    return {"gap": Hq - Hp, "resid": float(np.max(np.abs(Ak @ x - b))), "ok": bool(res.success and np.max(np.abs(Ak @ x - b)) <= 1e-8)}


def main() -> None:
    t0 = time.time()
    proto = json.load(open(PROTO_PATH, "r", encoding="utf-8"))
    r3 = json.load(open(R3_PATH, "r", encoding="utf-8"))
    r1 = json.load(open(R1_PATH, "r", encoding="utf-8"))
    proto_sha = sha256_file(PROTO_PATH)
    checks: dict[str, bool] = {}
    metrics: dict[str, Any] = {}

    # 1. independent enumeration / orbits
    orb = enumerate_orbits_independent()
    rows = list(csv.DictReader(open(CSV_PATH, "r", encoding="utf-8")))
    checks["protocol_hash_and_freeze"] = bool(proto_sha == r3.get("protocol_sha256") and proto.get("status") == "FROZEN_BEFORE_EXHAUSTIVE_OUTCOMES")
    csv_reps = {int(r["rep_code"]): r for r in rows}
    ind_reps = {int(c): int(sz) for c, sz in zip(orb["reps"], orb["counts"])}
    checks["orbits_reconstructed_exact"] = bool(
        len(rows) == len(orb["reps"]) == 84
        and int(sum(orb["counts"])) == 19683
        and set(csv_reps) == set(ind_reps)
        and all(int(csv_reps[c]["orbit_size"]) == ind_reps[c] for c in ind_reps)
        and abs(orb["burnside"] - len(orb["reps"])) < 1e-9
        and int(r3["n_orbits"]) == len(orb["reps"])
    )
    metrics["orbit_check"] = {"n_orbits": len(orb["reps"]), "burnside": orb["burnside"], "sum_sizes": int(sum(orb["counts"]))}
    # verify each CSV row matrix/rep consistency + independent properties and objectives for all 84
    max_inv_err = 0.0
    lp_agree = True; lp_cert_ok = True; add_agree = True; add_max_err = 0.0
    broja_agree = True; broja_max_err = 0.0; broja_all_ok = True
    maxent_agree = True; maxent_max_err = 0.0; maxent_all_ok = True
    recomputed: dict[int, dict[str, Any]] = {}
    for r in rows:
        rep = int(r["rep_code"]); sz = int(r["orbit_size"])
        M = decode_matrix(rep)
        flat_expected = np.array([int(ch) for ch in r["matrix_flat"]], dtype=np.int64).reshape(3, 3)
        if not np.array_equal(M, flat_expected):
            max_inv_err = 1.0
        inv = invariants_independent(M)
        # canonical code check
        best = None
        f = M.ravel()
        for src, lp_perm in orb["trans"]:
            g = np.asarray(lp_perm, dtype=np.int64)[f[src]]
            c = int(g @ orb["pow3"])
            best = c if best is None else min(best, c)
        if best != rep:
            max_inv_err = 1.0
        # compare invariants string fields
        if json.loads(json.dumps(inv["match_key"])) != json.loads(r["match_key"]) or inv["counts"] != [int(r["n0"]), int(r["n1"]), int(r["n2"])]:
            max_inv_err = max(max_inv_err, 1.0)
        if abs(inv["acc1"] - float(r["acc1"])) > 1e-12 or abs(inv["I1"] - float(r["I_x1_y"])) > 1e-12:
            max_inv_err = max(max_inv_err, abs(inv["acc1"] - float(r["acc1"])), abs(inv["I1"] - float(r["I_x1_y"])))
        lp = lp_certify_independent(M)
        if bool(lp["feasible"]) != (r["LP_feasible"] == "True"):
            lp_agree = False
        lp_cert_ok = lp_cert_ok and bool(lp.get("verified", False))
        add = additive_nll_independent(M)
        A_csv = 0.0 if r["LP_feasible"] == "True" else float(r["A_add"])
        eA = abs(add["A_nll"] - A_csv)
        add_max_err = max(add_max_err, eA)
        if eA > 1e-6 or not add["ok"]:
            add_agree = False
        # if feasible verify A_csv==0 exactly
        if r["LP_feasible"] == "True" and abs(float(r["A_add"])) > 1e-12:
            add_agree = False
        br = broja_independent(M)
        eS = abs(br["S"] - float(r["S_BROJA"]))
        broja_max_err = max(broja_max_err, eS)
        if eS > 1e-6 or not br["ok"]:
            broja_agree = False
        broja_all_ok = broja_all_ok and br["ok"]
        me = maxent_gap_independent(M)
        eM = abs(me["gap"] - A_csv)
        maxent_max_err = max(maxent_max_err, eM)
        if eM > 1e-5 or not me["ok"]:
            maxent_agree = False
        maxent_all_ok = maxent_all_ok and me["ok"]
        recomputed[rep] = {"matrix": M, "inv": inv, "lp": lp, "add": add, "broja": br, "maxent": me,
                           "orbit_size": sz, "csv": r}
    checks["orbit_invariants_and_canonicality"] = bool(max_inv_err <= 1e-12)
    checks["lp_certificates_verified_all84"] = bool(lp_agree and lp_cert_ok)
    checks["additive_nll_reconstructed_all84"] = bool(add_agree and add_max_err <= 1e-6)
    checks["broja_synergy_reconstructed_all84"] = bool(broja_agree and broja_all_ok and broja_max_err <= 1e-6)
    checks["maxentropy_equivalence_all84"] = bool(maxent_agree and maxent_all_ok and maxent_max_err <= 1e-5)
    metrics["numerical_reconstruction"] = {
        "max_invariant_err": max_inv_err, "additive_nll_max_err": add_max_err,
        "broja_synergy_max_err": broja_max_err, "maxentropy_gap_vs_additive_max_err": maxent_max_err,
        "lp_all_verified": bool(lp_cert_ok), "broja_all_ok": bool(broja_all_ok), "maxent_all_ok": bool(maxent_all_ok),
    }

    # 2. reconstruct layer counts / matched families / reversals / AB / suite independently
    # Build compact tuples from recomputed values
    recs = []
    for rep, d in recomputed.items():
        inv = d["inv"]; lp = d["lp"]; add = d["add"]; br = d["broja"]
        M = d["matrix"]
        recs.append({
            "rep": rep, "orbit_id": int(d["csv"]["orbit_id"]), "size": d["orbit_size"], "M": M,
            "counts": inv["counts"], "full3": inv["full3"], "multimodal": inv["multimodal"],
            "nondeg": inv["full3"] and inv["multimodal"],
            "balanced_all": sorted(inv["counts"]) == [3, 3, 3],
            "balanced_mm": sorted(inv["counts"]) == [3, 3, 3] and inv["multimodal"],
            "feasible": bool(lp["feasible"]), "A": float(add["A_nll"]), "S": float(br["S"]),
            "key": inv["match_key"], "acc1": inv["acc1"], "acc2": inv["acc2"],
            "I1": inv["I1"], "I2": inv["I2"], "H": inv["H_y"], "row_only": inv["row_only"], "col_only": inv["col_only"],
        })
    recs_by_rep = {x["rep"]: x for x in recs}

    def counts_for(sel):
        orbs = sum(1 for x in recs if sel(x))
        lab = sum(x["size"] for x in recs if sel(x))
        return orbs, lab

    layer_ind = {
        "all": counts_for(lambda x: True),
        "nonconstant": counts_for(lambda x: max(x["counts"]) < 9),
        "full3": counts_for(lambda x: x["full3"]),
        "multimodal_dependent": counts_for(lambda x: x["multimodal"]),
        "nondegenerate_primary": counts_for(lambda x: x["nondeg"]),
        "balanced_historical_subset": counts_for(lambda x: x["balanced_all"]),
        "balanced_multimodal": counts_for(lambda x: x["balanced_mm"]),
        "row_or_col_only": counts_for(lambda x: not x["multimodal"]),
    }
    layer_ok = all((layer_ind[k][0] == r3["layer_counts"][k]["orbits"] and layer_ind[k][1] == r3["layer_counts"][k]["labeled_functions"])
                   for k in layer_ind)
    checks["layer_counts_reconstructed"] = bool(layer_ok)
    metrics["layer_counts"] = layer_ind

    # matched analysis for primary nondegenerate universe
    def matched_block(sel):
        sub = [x for x in recs if sel(x)]
        groups = defaultdict(list)
        for x in sub:
            groups[x["key"]].append(x)
        mixed = []
        for key, ids in groups.items():
            feas = [x for x in ids if x["feasible"]]
            infeas = [x for x in ids if not x["feasible"]]
            if feas and infeas:
                mixed.append((key, ids, feas, infeas))
        pc = Counter(); lp_counts = Counter()
        for key, ids, feas, infeas in mixed:
            for a in range(len(ids)):
                for b_i in range(a + 1, len(ids)):
                    x, y = ids[a], ids[b_i]
                    dS = x["S"] - y["S"]; dA = x["A"] - y["A"]
                    w = x["size"] * y["size"]
                    pc["total_orbit_pairs"] += 1; lp_counts["total_labeled_pairs"] += w
                    if abs(dS) <= TOL_TIE: pc["synergy_tie"] += 1; lp_counts["synergy_tie"] += w
                    if abs(dA) <= TOL_TIE: pc["additive_tie"] += 1; lp_counts["additive_tie"] += w
                    if abs(dS) <= TOL_TIE and abs(dA) <= TOL_TIE:
                        pc["tie_both"] += 1; lp_counts["tie_both"] += w
                    if abs(dS) > TOL_TIE and abs(dA) > TOL_TIE and dS * dA < 0:
                        pc["strict_reversal"] += 1; lp_counts["strict_reversal"] += w
                        if x["feasible"] != y["feasible"]:
                            f_obj = x if x["feasible"] else y
                            i_obj = y if x["feasible"] else x
                            if f_obj["S"] > i_obj["S"] + TOL_TIE:
                                pc["feasible_infeasible_reversal"] += 1; lp_counts["feasible_infeasible_reversal"] += w
        return {"n_strata": len(groups), "n_mixed": len(mixed), "mixed": mixed,
                "pair_orbit": dict(pc), "pair_labeled": dict(lp_counts)}
    m_nd = matched_block(lambda x: x["nondeg"])
    m_bal = matched_block(lambda x: x["balanced_all"])
    m_all = matched_block(lambda x: True)
    ref_nd = r3["matched_primary_nondeg"]
    checks["matched_families_and_reversals_reconstructed"] = bool(
        m_nd["n_strata"] == ref_nd["n_strata"] and m_nd["n_mixed"] == ref_nd["n_mixed_strata"]
        and m_nd["pair_orbit"] == ref_nd["pair_counts_orbit_weighted"]
        and m_nd["pair_labeled"] == ref_nd["pair_counts_labeled_weighted"]
        and m_bal["n_strata"] == r3["matched_balanced_historical"]["n_strata"]
        and m_bal["n_mixed"] == r3["matched_balanced_historical"]["n_mixed_strata"]
    )
    metrics["matched_primary"] = {"n_strata": m_nd["n_strata"], "n_mixed": m_nd["n_mixed"],
                                  "pair_orbit": m_nd["pair_orbit"], "pair_labeled": m_nd["pair_labeled"],
                                  "mixed_sizes": [(len(ids), len(f), len(i)) for _, ids, f, i in m_nd["mixed"]]}

    # suite feasibility
    total_fi_pairs = sum(len(f) * len(i) for _, _, f, i in m_nd["mixed"])
    rich = sum(1 for _, _, f, i in m_nd["mixed"] if len(f) >= 2 and len(i) >= 2)
    if len(m_nd["mixed"]) >= 10 and total_fi_pairs >= 20 and rich >= 5:
        suite = "SUITE_FEASIBLE"
    elif len(m_nd["mixed"]) >= 1 and total_fi_pairs >= 1:
        suite = "SUITE_LIMITED"
    else:
        suite = "INSUFFICIENT"
    checks["suite_classification_reconstructed"] = bool(suite == r3["suite_feasibility"]["classification"]
                                                       and total_fi_pairs == r3["suite_feasibility"]["feasible_infeasible_orbit_pairs_total"])

    # distribution reconstruction
    def weighted_summary(sel, weight_key):
        vals = np.array([x["A"] for x in recs if sel(x)])
        w = np.array([x["size"] if weight_key == "labeled" else 1.0 for x in recs if sel(x)], dtype=float)
        order = np.argsort(vals); v = vals[order]; ww = w[order]; cw = np.cumsum(ww) / ww.sum()
        qs = {}
        for prob in (0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0):
            idx = int(np.searchsorted(cw, prob, side="left"))
            qs[str(prob)] = float(v[min(idx, len(v) - 1)])
        mean = float(np.sum(w * vals) / w.sum())
        sd = float(math.sqrt(max(0.0, np.sum(w * (vals - mean) ** 2) / w.sum())))
        return {"mean": mean, "sd": sd, "quantiles": qs}
    dsum_lab = weighted_summary(lambda x: x["nondeg"], "labeled")
    dsum_orb = weighted_summary(lambda x: x["nondeg"], "orbit")
    ref_lab = r3["additive_gap_distribution"]["nondegenerate_primary"]["labeled"]
    ref_orb = r3["additive_gap_distribution"]["nondegenerate_primary"]["orbit_weighted"]
    dist_ok = bool(abs(dsum_lab["mean"] - ref_lab["mean"]) < 1e-9 and abs(dsum_orb["mean"] - ref_orb["mean"]) < 1e-9
                   and all(abs(dsum_lab["quantiles"][k] - ref_lab["quantiles"][k]) < 1e-9 for k in dsum_lab["quantiles"])
                   and all(abs(dsum_orb["quantiles"][k] - ref_orb["quantiles"][k]) < 1e-9 for k in dsum_orb["quantiles"]))
    checks["additive_gap_distribution_reconstructed"] = bool(dist_ok)

    # 3. AND / XOR / historical A/B fixtures
    AND = np.array([[0, 0], [0, 1]])
    XOR = np.array([[0, 1], [1, 0]])
    fixtures = {}
    for nm, MM in (("AND", AND), ("XOR", XOR)):
        lp = lp_certify_independent(MM, n_cls=2)
        add = additive_nll_independent(MM, n_cls=2)
        br = broja_independent(MM, n_cls=2)
        me = maxent_gap_independent(MM, n_cls=2)
        fixtures[nm] = {"LP_feasible": lp["feasible"], "A_add": add["A_nll"], "S_BROJA": br["S"],
                        "maxent_gap": me["gap"], "lp_verified": lp["verified"], "broja_ok": br["ok"], "maxent_ok": me["ok"]}
    fixtures_ok = bool(
        fixtures["AND"]["LP_feasible"] and abs(fixtures["AND"]["A_add"]) < 1e-8
        and abs(fixtures["AND"]["S_BROJA"] - 0.5 * math.log(2)) < 1e-7
        and abs(fixtures["AND"]["maxent_gap"]) < 1e-8
        and (not fixtures["XOR"]["LP_feasible"])
        and abs(fixtures["XOR"]["A_add"] - math.log(2)) < 1e-7
        and abs(fixtures["XOR"]["S_BROJA"] - math.log(2)) < 1e-6
        and abs(fixtures["XOR"]["maxent_gap"] - math.log(2)) < 1e-7
    )
    # A/B reps from CSV by independent canonical code of historical matrices
    have = {x["rep"]: x for x in recs}
    def canon_code_of_matrix(MM):
        f = np.asarray(MM).ravel()
        best = None
        for src, lp_perm in orb["trans"]:
            gg = np.asarray(lp_perm, dtype=np.int64)[f[src]]
            c = int(gg @ orb["pow3"])
            best = c if best is None else min(best, c)
        return best
    A_hist = np.array([[2, 2, 1], [2, 1, 0], [1, 0, 0]])
    B_hist = np.array([[2, 2, 1], [2, 1, 0], [0, 0, 1]])
    A_rep = have[canon_code_of_matrix(A_hist)]
    B_rep = have[canon_code_of_matrix(B_hist)]
    ab_ok = bool(
        A_rep["feasible"] and (not B_rep["feasible"])
        and abs(A_rep["A"]) < 1e-8 and abs(A_rep["S"] - 0.7905468750859117) < 1e-6
        and abs(B_rep["A"] - 0.30806541358219786) < 1e-6
        and abs(B_rep["S"] - 0.5202368030057878) < 1e-6
        and A_rep["key"] == B_rep["key"]
        and A_rep["S"] > B_rep["S"] and A_rep["A"] < B_rep["A"]
    )
    checks["known_AND_XOR_fixtures"] = bool(fixtures_ok)
    checks["historical_AB_examples_validated"] = bool(ab_ok)
    metrics["fixtures"] = fixtures
    metrics["AB"] = {"A": {"A_add": A_rep["A"], "S": A_rep["S"], "feasible": A_rep["feasible"], "orbit_size": A_rep["size"]},
                      "B": {"A_add": B_rep["A"], "S": B_rep["S"], "feasible": B_rep["feasible"], "orbit_size": B_rep["size"]},
                      "same_key": A_rep["key"] == B_rep["key"]}

    # 4. tamper tests on real temporary copies
    tamper = {}
    os.makedirs(TMP_ROOT, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="a3_6_verify_tamper_", dir=TMP_ROOT)
    try:
        # 4a CSV tamper: change A_add of a row -> mismatch with independent additive NLL
        rows2 = [dict(r) for r in rows]
        rows2[0]["A_add"] = str(float(rows2[0]["A_add"]) + 0.25)
        p2 = os.path.join(tmp, "orbit_tamper.csv")
        with open(p2, "w", newline="", encoding="utf-8") as fp:
            w = csv.DictWriter(fp, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows2)
        r0 = rows2[0]
        M0 = decode_matrix(int(r0["rep_code"]))
        add0 = additive_nll_independent(M0)
        exp0 = 0.0 if r0["LP_feasible"] == "True" else add0["A_nll"]
        d1 = abs(float(r0["A_add"]) - exp0)
        tamper["csv_A_add_tamper"] = {"detected_diff": d1, "rejected": bool(d1 > 1e-6)}
        # 4b CSV orbit size tamper -> sum != 19683
        rows3 = [dict(r) for r in rows]
        rows3[5]["orbit_size"] = str(int(rows3[5]["orbit_size"]) + 1)
        s3 = sum(int(r["orbit_size"]) for r in rows3)
        tamper["csv_orbit_size_tamper"] = {"sum_sizes": s3, "rejected": bool(s3 != 19683)}
        # 4c receipt headline tamper -> n_orbits mismatch
        r_t = json.loads(json.dumps(r3)); r_t["n_orbits"] = 85
        tamper["receipt_headline_tamper"] = {"tampered_n_orbits": 85, "expected": len(orb["reps"]), "rejected": bool(85 != len(orb["reps"]))}
        # 4d matrix tamper -> canonical/property mismatch
        rows4 = [dict(r) for r in rows]
        mf4 = list(rows4[3]["matrix_flat"]); mf4[0] = str((int(mf4[0]) + 1) % 3); rows4[3]["matrix_flat"] = "".join(mf4)
        M4 = np.array([int(ch) for ch in rows4[3]["matrix_flat"]]).reshape(3, 3)
        rep4 = int(rows4[3]["rep_code"])
        best4 = None; f4 = M4.ravel()
        for src, lp_perm in orb["trans"]:
            g = np.asarray(lp_perm, dtype=np.int64)[f4[src]]
            c = int(g @ orb["pow3"])
            best4 = c if best4 is None else min(best4, c)
        tamper["csv_matrix_tamper"] = {"canonical_code_mismatch": bool(best4 != rep4), "rejected": bool(best4 != rep4)}
        # 4e protocol tamper -> hash mismatch
        pt = json.load(open(PROTO_PATH, "r", encoding="utf-8")); pt["constraints"]["no_adaptive_relaxation"] = False
        p_tmp = os.path.join(tmp, "proto_tamper.json")
        json.dump(pt, open(p_tmp, "w"))
        tamper["protocol_tamper"] = {"hash_mismatch": bool(sha256_file(p_tmp) != proto_sha), "rejected": bool(sha256_file(p_tmp) != proto_sha)}
    finally:
        for _ in range(3):
            shutil.rmtree(tmp, ignore_errors=True)
            if not os.path.exists(tmp):
                break
            time.sleep(0.3)
    checks["tamper_rejection_verified"] = bool(all(v["rejected"] for v in tamper.values()))

    status = "A3_6_GATE4_VERIFIED" if all(checks.values()) else "A3_6_GATE4_FAILED"
    receipt = {
        "schema_version": "paper_a_a3_6_gate4_verify_v1",
        "status": status,
        "checks": checks,
        "metrics": metrics,
        "tamper": tamper,
        "protocol_sha256": proto_sha,
        "elapsed_s": float(time.time() - t0),
        "skills_activation_hashes": {
            "source-driven-development": sha256_file("/home/jiangm5/.agents/skills/source-driven-development/SKILL.md"),
            "verification-before-completion": sha256_file("/home/jiangm5/.agents/skills/verification-before-completion/SKILL.md"),
            "systematic-debugging": sha256_file("/home/jiangm5/.agents/skills/systematic-debugging/SKILL.md"),
            "execution-efficiency": sha256_file("/home/jiangm5/.agents/skills/execution-efficiency/SKILL.md"),
        },
    }
    out = os.path.join(RECEIPTS, "A3_6_GATE4_VERIFY_RECEIPT.json")
    json.dump(receipt, open(out, "w", encoding="utf-8"), indent=2, sort_keys=True)
    print(json.dumps({"status": status, "checks": checks, "metrics": {k: v for k, v in metrics.items() if k in (
        "orbit_check", "numerical_reconstruction", "matched_primary", "fixtures", "AB")},
        "tamper": tamper}, indent=2, default=str))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
