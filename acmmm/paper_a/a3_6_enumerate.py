"""A3-6 Gate 3: exhaustive characterization of all 3^9 = 19683 uniform 3x3->3 tasks.

CPU-only, outcome-blind. Saves per-orbit results to private stage and writes public
aggregate tables/receipt per A3_6_FROZEN_PROTOCOL.json.
"""
from __future__ import annotations

import csv
import itertools
import json
import math
import os
import time
from collections import Counter, defaultdict
from typing import Any

import numpy as np
from scipy.optimize import linprog, minimize, minimize_scalar
from scipy.sparse import lil_matrix
from scipy.special import logsumexp

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RECEIPTS = os.path.join(WORKTREE, "acmmm/paper_a/receipts")
DATA_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
STAGE = os.path.join(DATA_ROOT, "paper_a-a3_6")
PROTO_PATH = os.path.join(WORKTREE, "acmmm/paper_a/A3_6_FROZEN_PROTOCOL.json")

TOL_TIE = 1e-8
QUANTS = [0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.0]
HIST_EDGES = [0.0, 0.05, 0.10, 0.20, 0.40, float("inf")]


def build_orbit_data():
    N = 3 ** 9
    codes = np.arange(N, dtype=np.int64)
    F = np.empty((N, 9), dtype=np.uint8)
    tmp = codes.copy()
    for k in range(9):
        F[:, k] = tmp % 3
        tmp //= 3
    pow3 = 3 ** np.arange(9, dtype=np.int64)
    rows = list(itertools.permutations(range(3)))
    cols = list(itertools.permutations(range(3)))
    labels = list(itertools.permutations(range(3)))
    # spatial mappings: 6*6*2=72; label perms: 6 -> 432
    spatial = []
    for rp in rows:
        for cp in cols:
            for tr in (0, 1):
                src = []
                for i in range(3):
                    for j in range(3):
                        src.append(rp[i] * 3 + cp[j] if tr == 0 else rp[j] * 3 + cp[i])
                spatial.append(tuple(src))
    canonical = codes.copy()
    fixed_sum = 0
    gcount = 0
    for src in spatial:
        Fs = F[:, list(src)]
        for lp in labels:
            lp_arr = np.asarray(lp, dtype=np.uint8)
            Fl = lp_arr[Fs]
            c = Fl.astype(np.int64) @ pow3
            canonical = np.minimum(canonical, c)
            fixed_sum += int(np.sum(c == codes))
            gcount += 1
    reps, inv, counts = np.unique(canonical, return_inverse=True, return_counts=True)
    burnside = fixed_sum / gcount
    assert abs(burnside - len(reps)) < 1e-9, (burnside, len(reps))
    assert int(counts.sum()) == N
    return {"N": N, "F": F, "reps": reps, "inv": inv, "counts": counts, "burnside": burnside}


def decode(codes: np.ndarray) -> np.ndarray:
    out = np.empty((len(codes), 9), dtype=np.uint8)
    tmp = codes.copy()
    for k in range(9):
        out[:, k] = tmp % 3
        tmp //= 3
    return out


def build_lp_matrix(M: np.ndarray):
    n_x, n_z, n_cls = 3, 3, 3
    n_a = n_x * n_cls
    cells = [(i, j, int(M[i, j])) for i in range(n_x) for j in range(n_z)]
    n_cons = len(cells) * (n_cls - 1)
    A = lil_matrix((n_cons, n_a + n_z * n_cls), dtype=np.float64)
    row = 0
    for i, j, y in cells:
        ai_y = i * n_cls + y; bj_y = n_a + j * n_cls + y
        for k in range(n_cls):
            if k == y:
                continue
            A[row, ai_y] += 1.0
            A[row, bj_y] += 1.0
            A[row, i * n_cls + k] -= 1.0
            A[row, n_a + j * n_cls + k] -= 1.0
            row += 1
    return A.tocsc(), cells


def certify_lp(M: np.ndarray) -> dict[str, Any]:
    A, cells = build_lp_matrix(M)
    res = linprog(np.zeros(A.shape[1]), A_ub=-A, b_ub=-np.ones(A.shape[0]), bounds=(None, None), method="highs")
    if res.status == 0 and res.x is not None:
        margins = A @ res.x
        return {"feasible": True, "min_margin": float(np.min(margins)),
                "primal_verified": bool(float(np.min(margins)) >= 1.0 - 1e-8),
                "hiGHS_status": int(res.status)}
    A_eq = np.vstack([A.T.toarray(), np.ones((1, A.shape[0]))])
    b_eq = np.zeros(A.shape[1] + 1); b_eq[-1] = 1.0
    res_d = linprog(np.zeros(A.shape[0]), A_eq=A_eq, b_eq=b_eq, bounds=(0.0, None), method="highs")
    assert res_d.status == 0 and res_d.x is not None, (res.status, res_d.status)
    mu = np.asarray(res_d.x, dtype=np.float64)
    return {"feasible": False, "farkas_mu_min": float(mu.min()),
            "farkas_mu_sum": float(mu.sum()),
            "farkas_AT_mu_inf": float(np.max(np.abs(A.T @ mu))),
            "farkas_support": int(np.sum(mu > 1e-12)),
            "farkas_verified": bool(mu.min() >= -1e-12 and abs(mu.sum() - 1.0) <= 1e-9 and np.max(np.abs(A.T @ mu)) <= 1e-9),
            "hiGHS_status": int(res.status)}


def additive_excess_nll(M: np.ndarray) -> dict[str, Any]:
    """Infimum additive-logit conditional CE on allowed support (structural zeros at -inf)."""
    n_x, n_z, n_cls = 3, 3, 3
    rowc = np.zeros((n_x, n_cls), dtype=np.int64)
    colc = np.zeros((n_z, n_cls), dtype=np.int64)
    for i in range(n_x):
        for j in range(n_z):
            y = int(M[i, j])
            rowc[i, y] += 1; colc[j, y] += 1
    a_list = [(i, y) for i in range(n_x) for y in range(n_cls) if rowc[i, y] > 0]
    b_list = [(j, y) for j in range(n_z) for y in range(n_cls) if colc[j, y] > 0]
    a_idx = {k: n for n, k in enumerate(a_list)}
    b_idx = {k: len(a_list) + n for n, k in enumerate(b_list)}
    nvars = len(a_list) + len(b_list)
    # per-cell allowed labels and true label
    cells = []
    for i in range(n_x):
        for j in range(n_z):
            allowed = [y for y in range(n_cls) if rowc[i, y] > 0 and colc[j, y] > 0]
            true_y = int(M[i, j])
            assert true_y in allowed
            aidx = np.array([m_idx := a_idx[(i, y)] for y in allowed], dtype=np.int64)
            bidx = np.array([b_idx[(j, y)] for y in allowed], dtype=np.int64)
            tpos = allowed.index(true_y)
            cells.append((aidx, bidx, tpos, allowed))

    def fg(theta):
        loss = 0.0
        grad = np.zeros_like(theta)
        for aidx, bidx, tpos, allowed in cells:
            l = theta[aidx] + theta[bidx]
            m = l.max()
            e = np.exp(l - m)
            s = e.sum()
            lse = m + math.log(s)
            loss += lse - l[tpos]
            p = e / s
            d = p / 9.0
            d[tpos] -= 1.0 / 9.0
            grad[aidx] += d
            grad[bidx] += d
        return float(loss / 9.0), grad

    # L-BFGS-B with multiple starts if gradient not small
    best = None
    starts = [np.zeros(nvars)]
    rng = np.random.default_rng(12345)
    starts += [rng.normal(scale=0.5, size=nvars) for _ in range(2)]
    for x0 in starts:
        res = minimize(fg, x0, jac=True, method="L-BFGS-B", options={"ftol": 0.0, "gtol": 1e-12, "maxiter": 5000})
        val, g = fg(res.x)
        gmax = float(np.max(np.abs(g)))
        if best is None or val < best[0] - 1e-13:
            best = (val, gmax, res.success, res.nit)
        if gmax < 1e-7:
            break
    val, gmax, ok, nit = best
    return {"A_add": float(max(0.0, val)), "grad_max": float(gmax), "converged": bool(gmax < 1e-5), "nit": int(nit)}


def solve_broja(M: np.ndarray, max_iters: int = 500) -> dict[str, Any]:
    """BROJA synergy via reduced SLSQP on Delta_p (active target-label support)."""
    from scipy.linalg import qr
    n_x, n_z, n_cls = 3, 3, 3
    P = np.zeros((n_x, n_z, n_cls), dtype=np.float64)
    for i in range(n_x):
        for j in range(n_z):
            P[i, j, int(M[i, j])] = 1.0 / 9.0
    p_x1y = P.sum(axis=1); p_x2y = P.sum(axis=0); p_y = P.sum(axis=(0, 1))
    active_y = [y for y in range(n_cls) if p_y[y] > 0]
    H_y = float(-np.sum(p_y[p_y > 0] * np.log(p_y[p_y > 0])))
    def mi2(pmat):
        px = pmat.sum(axis=1, keepdims=True); py = pmat.sum(axis=0, keepdims=True)
        mask = pmat > 0
        return float(np.sum(pmat[mask] * np.log(pmat[mask] / (px * py)[mask])))
    I_x1y = mi2(p_x1y); I_x2y = mi2(p_x2y); I_joint = H_y
    if len(active_y) == 1:
        return {"I_joint": I_joint, "I_x1_y": I_x1y, "I_x2_y": I_x2y, "I_qstar": 0.0,
                "R": 0.0, "U1": 0.0, "U2": 0.0, "S_BROJA": 0.0, "fw_gap": 0.0,
                "fw_iters": 0, "marginal_eq_err": 0.0, "pid_sum_err": 0.0,
                "broja_ok": True, "bounded_active": True}
    cells = [(i, j, y) for i in range(n_x) for j in range(n_z) for y in active_y
             if p_x1y[i, y] > 0 and p_x2y[j, y] > 0]
    n = len(cells)
    ii = np.array([c[0] for c in cells]); jj = np.array([c[1] for c in cells])
    cell_ij = ii * 3 + jj
    rows = []; b = []
    for i in range(n_x):
        for y in active_y:
            rows.append([1.0 if (a == i and c == y) else 0.0 for (a, bb, c) in cells]); b.append(p_x1y[i, y])
    for j in range(n_z):
        for y in active_y:
            rows.append([1.0 if (bb == j and c == y) else 0.0 for (a, bb, c) in cells]); b.append(p_x2y[j, y])
    A = np.array(rows); b = np.array(b)
    Q, R, piv = qr(A.T, pivoting=True, mode="economic")
    rank = sum(1 for k in range(len(R)) if abs(R[k, k]) > 1e-10)
    ind = piv[:rank]; Ai = A[ind]; bi = b[ind]
    x0 = np.zeros(n)
    for t, (i, j, y) in enumerate(cells):
        x0[t] = p_x1y[i, y] * p_x2y[j, y] / p_y[y]
    def fg(x):
        q = np.maximum(x, 0.0)
        qij = np.bincount(cell_ij, weights=q, minlength=9)
        qij_s = np.maximum(qij, 1e-300)
        mask = q > 1e-300
        val = float(np.sum(q[mask] * np.log(q[mask] / qij_s[cell_ij[mask]])))
        g = np.log(np.maximum(q, 1e-300) / qij_s[cell_ij])
        return val, g
    cons = {"type": "eq", "fun": lambda x: Ai @ x - bi, "jac": lambda x: Ai}
    res = minimize(fg, x0, jac=True, method="SLSQP", bounds=[(0, 1)] * n, constraints=cons,
                   options={"ftol": 1e-14, "maxiter": max_iters, "disp": False})
    x = np.clip(res.x, 0.0, 1.0)
    val, _ = fg(x)
    eq_err = float(np.max(np.abs(A @ x - b)))
    I_qstar = H_y + val
    U1 = I_qstar - I_x2y; U2 = I_qstar - I_x1y; R = I_x1y + I_x2y - I_qstar; S = I_joint - I_qstar
    ok = bool(res.success and eq_err <= 1e-9)
    return {"I_joint": I_joint, "I_x1_y": I_x1y, "I_x2_y": I_x2y, "I_qstar": float(I_qstar),
            "R": float(R), "U1": float(U1), "U2": float(U2), "S_BROJA": float(S),
            "fw_gap": float(eq_err), "fw_iters": int(res.nit),
            "marginal_eq_err": eq_err, "pid_sum_err": float(abs((R + U1 + U2 + S) - I_joint)),
            "broja_ok": ok, "bounded_active": bool(np.any(x <= 1e-12))}


def invariants(M: np.ndarray) -> dict[str, Any]:
    n_x, n_z = 3, 3
    counts = np.array([np.sum(M == k) for k in range(3)], dtype=np.int64)
    p = counts / 9.0
    def H(pv):
        nz = pv[pv > 0]
        return float(-np.sum(nz * np.log(nz)))
    H_y = H(p)
    rowc = np.zeros((3, 3), dtype=np.int64)
    colc = np.zeros((3, 3), dtype=np.int64)
    for i in range(3):
        for j in range(3):
            y = int(M[i, j]); rowc[i, y] += 1; colc[j, y] += 1
    acc1 = float(np.sum(np.max(rowc, axis=1)) / 9.0)
    acc2 = float(np.sum(np.max(colc, axis=1)) / 9.0)
    def condH(cnt):
        h = 0.0
        for idx in range(3):
            pv = cnt[idx] / 3.0
            h += H(pv) / 3.0
        return float(h)
    H_y_x1 = condH(rowc); H_y_x2 = condH(colc)
    row_only = bool(np.all(M == M[:, :1]))  # each row constant across columns
    col_only = bool(np.all(M == M[:1, :]))  # each col constant across rows
    row_profiles = tuple(sorted(tuple(sorted(int(x) for x in rowc[i])) for i in range(3)))
    col_profiles = tuple(sorted(tuple(sorted(int(x) for x in colc[j])) for j in range(3)))
    pair = tuple(sorted([row_profiles, col_profiles]))
    match_key = (tuple(sorted(int(x) for x in counts)), pair)
    return {
        "counts": counts.tolist(), "H_y": H_y, "acc1": acc1, "acc2": acc2,
        "H_y_x1": H_y_x1, "H_y_x2": H_y_x2,
        "I_x1_y": float(H_y - H_y_x1), "I_x2_y": float(H_y - H_y_x2),
        "row_only": row_only, "col_only": col_only,
        "multimodal_dependent": bool((not row_only) and (not col_only)),
        "full3": bool(np.all(counts > 0)),
        "match_key": match_key,
    }


def qsummary(vals: np.ndarray, weights: np.ndarray | None = None) -> dict[str, Any]:
    vals = np.asarray(vals, dtype=np.float64)
    if weights is None:
        weights = np.ones_like(vals)
    weights = np.asarray(weights, dtype=np.float64)
    order = np.argsort(vals)
    v = vals[order]; w = weights[order]
    cw = np.cumsum(w); cw = cw / cw[-1]
    def q(prob):
        idx = int(np.searchsorted(cw, prob, side="left"))
        return float(v[min(idx, len(v) - 1)])
    mean = float(np.sum(weights * vals) / np.sum(weights))
    var = float(np.sum(weights * (vals - mean) ** 2) / np.sum(weights))
    hist = {}
    for a, b in zip(HIST_EDGES[:-1], HIST_EDGES[1:]):
        if a == 0.0:
            m = vals == 0.0
            lab = "[0 exact]"
        elif b == float("inf"):
            m = vals > a
            lab = f"({a},inf)"
        else:
            m = (vals > a) & (vals <= b)
            lab = f"({a},{b}]"
        hist[lab] = float(np.sum(weights[m]) / np.sum(weights))
    return {"n_weight": float(np.sum(w)), "mean": mean, "sd": math.sqrt(max(0.0, var)),
            "min": float(vals.min()), "max": float(vals.max()),
            "quantiles": {str(prob): q(prob) for prob in QUANTS}, "histogram": hist}


def main() -> None:
    os.makedirs(STAGE, exist_ok=True)
    os.makedirs(RECEIPTS, exist_ok=True)
    t0 = time.time()
    proto = json.load(open(PROTO_PATH, "r", encoding="utf-8"))
    proto_sha = __import__("hashlib").sha256(open(PROTO_PATH, "rb").read()).hexdigest()
    orb = build_orbit_data()
    reps = orb["reps"]; counts = orb["counts"]; inv = orb["inv"]
    M_all = decode(reps).reshape(-1, 3, 3)
    records = []
    # Validation fixtures first (historical Task A/B) are part of orbit table too
    for idx, M in enumerate(M_all):
        invs = invariants(M)
        lp = certify_lp(M)
        if lp["feasible"]:
            add = {"A_add": 0.0, "grad_max": 0.0, "converged": True, "nit": 0}
        else:
            add = additive_excess_nll(M)
        broja = solve_broja(M)
        rec = {
            "orbit_id": int(idx), "rep_code": int(reps[idx]), "orbit_size": int(counts[idx]),
            "matrix": M.tolist(), **invs, **{k: v for k, v in lp.items()},
            **add, **broja,
        }
        rec["layer_flags"] = {
            "nonconstant": bool(len(set(invs["counts"])) > 0 and max(invs["counts"]) < 9),
            "binary": bool(sum(1 for c in invs["counts"] if c > 0) == 2),
            "full3": invs["full3"],
            "multimodal_dependent": invs["multimodal_dependent"],
            "nondegenerate_primary": bool(invs["full3"] and invs["multimodal_dependent"]),
            "balanced_all": bool(sorted(invs["counts"]) == [3, 3, 3]),
            "balanced_historical_subset": bool(sorted(invs["counts"]) == [3, 3, 3]),
            "balanced_multimodal": bool(sorted(invs["counts"]) == [3, 3, 3] and invs["multimodal_dependent"]),
        }
        records.append(rec)
        if (idx + 1) % 10 == 0:
            print(f"[orbit {idx+1}/{len(M_all)}] elapsed={time.time()-t0:.1f}s", flush=True)
    # serialize match keys (tuples) to JSON-friendly strings
    for rec in records:
        rec["match_key_str"] = json.dumps(rec["match_key"], separators=(",", ":"))
        del rec["match_key"]
    # save private per-orbit table
    np.savez(os.path.join(STAGE, "orbit_results.npz"),
             records_json=json.dumps(records))
    # ---------------- aggregation ----------------
    def layer_mask(recs, layer):
        if layer == "all":
            return [True] * len(recs)
        if layer == "nondegenerate_primary":
            return [r["layer_flags"]["nondegenerate_primary"] for r in recs]
        if layer == "full3":
            return [r["layer_flags"]["full3"] for r in recs]
        if layer == "multimodal_dependent":
            return [r["layer_flags"]["multimodal_dependent"] for r in recs]
        if layer == "nonconstant":
            return [r["layer_flags"]["nonconstant"] for r in recs]
        if layer in ("balanced_historical_subset", "balanced_all"):
            return [r["layer_flags"]["balanced_historical_subset"] for r in recs]
        if layer == "balanced_multimodal":
            return [r["layer_flags"]["balanced_multimodal"] for r in recs]
        if layer == "row_or_col_only":
            return [not r["multimodal_dependent"] for r in recs]
        raise ValueError(layer)

    # labels counts / orbit counts per layer
    layers = ["all", "nonconstant", "full3", "multimodal_dependent", "nondegenerate_primary", "balanced_historical_subset", "balanced_multimodal", "row_or_col_only"]
    layer_counts = {}
    for layer in layers:
        mask = layer_mask(records, layer)
        n_orbs = int(sum(mask))
        n_lab = int(sum(records[i]["orbit_size"] for i in range(len(records)) if mask[i]))
        layer_counts[layer] = {"orbits": n_orbs, "labeled_functions": n_lab,
                               "labeled_fraction_of_19683": n_lab / 19683.0,
                               "orbit_fraction_of_84": n_orbs / len(records)}

    # additive NLL distribution per layer (labeled & orbit)
    add_dist = {}
    for layer in layers:
        mask = layer_mask(records, layer)
        vals = np.array([records[i]["A_add"] for i in range(len(records)) if mask[i]], dtype=np.float64)
        wts = np.array([records[i]["orbit_size"] for i in range(len(records)) if mask[i]], dtype=np.float64)
        add_dist[layer] = {"labeled": qsummary(vals, wts), "orbit_weighted": qsummary(vals)}

    # LP feasibility counts per layer
    lp_counts = {}
    for layer in layers:
        mask = layer_mask(records, layer)
        inds = [i for i in range(len(records)) if mask[i]]
        feas_lab = int(sum(records[i]["orbit_size"] for i in inds if records[i]["feasible"]))
        tot_lab = int(sum(records[i]["orbit_size"] for i in inds))
        lp_counts[layer] = {
            "feasible_orbits": int(sum(1 for i in inds if records[i]["feasible"])),
            "infeasible_orbits": int(sum(1 for i in inds if not records[i]["feasible"])),
            "total_orbits": len(inds),
            "feasible_labeled": feas_lab, "total_labeled": tot_lab,
            "feasible_labeled_fraction": feas_lab / tot_lab if tot_lab else 0.0,
            "feasible_orbit_fraction": (sum(1 for i in inds if records[i]["feasible"]) / len(inds)) if inds else 0.0,
        }

    # matched strata (group by match_key_str) within primary nondegenerate and all
    def matched_analysis(layer):
        mask = layer_mask(records, layer)
        inds = [i for i in range(len(records)) if mask[i]]
        groups = defaultdict(list)
        for i in inds:
            groups[records[i]["match_key_str"]].append(i)
        strata = []
        mixed = []
        for key, ids in groups.items():
            feas = [i for i in ids if records[i]["feasible"]]
            infeas = [i for i in ids if not records[i]["feasible"]]
            ent = {
                "match_key": key,
                "orbits": len(ids), "labeled_functions": int(sum(records[i]["orbit_size"] for i in ids)),
                "feasible_orbits": len(feas), "infeasible_orbits": len(infeas),
                "feasible_labeled": int(sum(records[i]["orbit_size"] for i in feas)),
                "infeasible_labeled": int(sum(records[i]["orbit_size"] for i in infeas)),
                "A_add_min": float(min(records[i]["A_add"] for i in ids)),
                "A_add_max": float(max(records[i]["A_add"] for i in ids)),
                "S_BROJA_min": float(min(records[i]["S_BROJA"] for i in ids)),
                "S_BROJA_max": float(max(records[i]["S_BROJA"] for i in ids)),
                "orbit_ids": sorted(ids),
            }
            strata.append(ent)
            if feas and infeas:
                mixed.append((key, ids, feas, infeas, ent))
        # reversal/ties over unordered distinct orbit pairs within mixed strata
        counts_pair = Counter()
        labeled_pair = Counter()
        rev_details = []
        for key, ids, feas, infeas, ent in mixed:
            for a_pos in range(len(ids)):
                for b_pos in range(a_pos + 1, len(ids)):
                    i, j = ids[a_pos], ids[b_pos]
                    Si, Sj = records[i]["S_BROJA"], records[j]["S_BROJA"]
                    Ai, Aj = records[i]["A_add"], records[j]["A_add"]
                    dS = Si - Sj; dA = Ai - Aj
                    w = records[i]["orbit_size"] * records[j]["orbit_size"]
                    counts_pair["total_orbit_pairs"] += 1
                    labeled_pair["total_labeled_pairs"] += w
                    if abs(dS) <= TOL_TIE and abs(dA) <= TOL_TIE:
                        counts_pair["tie_both"] += 1; labeled_pair["tie_both"] += w
                    if abs(dS) <= TOL_TIE:
                        counts_pair["synergy_tie"] += 1; labeled_pair["synergy_tie"] += w
                    if abs(dA) <= TOL_TIE:
                        counts_pair["additive_tie"] += 1; labeled_pair["additive_tie"] += w
                    if abs(dS) > TOL_TIE and abs(dA) > TOL_TIE and dS * dA < 0:
                        counts_pair["strict_reversal"] += 1; labeled_pair["strict_reversal"] += w
                        fi, fj = records[i]["feasible"], records[j]["feasible"]
                        if fi != fj:
                            feas_idx = i if fi else j
                            if records[feas_idx]["S_BROJA"] > records[i if not fi else j]["S_BROJA"] + TOL_TIE:
                                counts_pair["feasible_infeasible_reversal"] += 1
                                labeled_pair["feasible_infeasible_reversal"] += w
                        else:
                            counts_pair["same_status_reversal"] += 1; labeled_pair["same_status_reversal"] += w
        return {
            "n_strata": len(strata),
            "n_mixed_strata": len(mixed),
            "mixed_strata": [ent for _, _, _, _, ent in mixed],
            "all_strata_summary": strata,
            "pair_counts_orbit_weighted": dict(counts_pair),
            "pair_counts_labeled_weighted": dict(labeled_pair),
        }

    matched_nd = matched_analysis("nondegenerate_primary")
    matched_all = matched_analysis("all")
    matched_bal = matched_analysis("balanced_historical_subset")
    matched_bal_mm = matched_analysis("balanced_multimodal")

    # existing A/B representativeness
    A = np.array([[2, 2, 1], [2, 1, 0], [1, 0, 0]])
    B = np.array([[2, 2, 1], [2, 1, 0], [0, 0, 1]])
    def find_orbit(M):
        for r in records:
            if np.array_equal(np.array(r["matrix"]), M):
                return r
        # canonical rep may not equal A; find via canonical code transform
        # compute canonical code of M using orbit data inv mapping
        code = int(np.sum((M.ravel().astype(np.int64)) * (3 ** np.arange(9))))
        # find min transformed code using group -> search matching canonical rep
        # simple: use mapping from inv? canonical code = canonical[code] may not stored; recompute matches by orbit rep canonicalization
        # find record whose orbit contains code via canonicalization
        rows = list(itertools.permutations(range(3))); cols = list(itertools.permutations(range(3))); labels = list(itertools.permutations(range(3)))
        best = None
        f = M.ravel()
        for rp in rows:
            for cp in cols:
                for tr in (0, 1):
                    src = [rp[i] * 3 + cp[j] if tr == 0 else rp[j] * 3 + cp[i] for i in range(3) for j in range(3)]
                    for lp in labels:
                        g = np.asarray(lp)[f[src]]
                        c = int(g.astype(np.int64) @ (3 ** np.arange(9)))
                        best = c if best is None else min(best, c)
        for r in records:
            if r["rep_code"] == best:
                return r
        raise KeyError("orbit not found")
    rA, rB = find_orbit(A), find_orbit(B)
    def rep_summary(r):
        return {"orbit_id": r["orbit_id"], "orbit_size": r["orbit_size"], "matrix": r["matrix"],
                "LP_feasible": r["feasible"], "A_add": r["A_add"], "S_BROJA": r["S_BROJA"],
                "R_BROJA": r["R"], "U1": r["U1"], "U2": r["U2"],
                "counts": r["counts"], "acc1": r["acc1"], "acc2": r["acc2"],
                "I_x1_y": r["I_x1_y"], "I_x2_y": r["I_x2_y"], "H_y": r["H_y"],
                "match_key": r["match_key_str"]}
    # rank/percentile of A/B within mixed stratum and primary nondeg
    def rank_info(r, universe_mask):
        vals = np.array([records[i]["A_add"] for i in range(len(records)) if universe_mask(i)])
        w = np.array([records[i]["orbit_size"] for i in range(len(records)) if universe_mask(i)])
        Sv = np.array([records[i]["S_BROJA"] for i in range(len(records)) if universe_mask(i)])
        def pct_leq(v, arr):
            return float(np.sum(arr <= v + 1e-12) / len(arr))
        return {
            "A_add_percentile_orbit": pct_leq(r["A_add"], vals),
            "A_add_percentile_labeled": float(np.sum(w[vals <= r["A_add"] + 1e-12]) / np.sum(w)),
            "S_BROJA_percentile_orbit": pct_leq(r["S_BROJA"], Sv),
            "S_BROJA_percentile_labeled": float(np.sum(w[Sv <= r["S_BROJA"] + 1e-12]) / np.sum(w)),
        }
    # stratum lookup
    def stratum_info(r, matched):
        for ent in matched["all_strata_summary"]:
            if ent["match_key"] == r["match_key_str"]:
                return {k: ent[k] for k in ("orbits", "labeled_functions", "feasible_orbits", "infeasible_orbits", "feasible_labeled", "infeasible_labeled", "A_add_min", "A_add_max", "S_BROJA_min", "S_BROJA_max")}
        return None
    primary_mask = lambda i: records[i]["layer_flags"]["nondegenerate_primary"]
    ab_rep = {
        "Task_A": rep_summary(rA), "Task_B": rep_summary(rB),
        "same_match_key": bool(rA["match_key_str"] == rB["match_key_str"]),
        "A_vs_B_synergy_necessity_reversal": bool(rA["S_BROJA"] > rB["S_BROJA"] + TOL_TIE and rA["A_add"] < rB["A_add"] - TOL_TIE),
        "stratum_primary": {"Task_A": stratum_info(rA, matched_nd), "Task_B": stratum_info(rB, matched_nd)},
        "stratum_all": {"Task_A": stratum_info(rA, matched_all), "Task_B": stratum_info(rB, matched_all)},
        "primary_nondeg_percentiles": {"Task_A": rank_info(rA, primary_mask), "Task_B": rank_info(rB, primary_mask)},
        "historical_values_check": {
            "BROJA_stats_sum_err_max": float(max(rA["pid_sum_err"], rB["pid_sum_err"])),
            "A_add_A": rA["A_add"], "A_add_B": rB["A_add"],
            "S_BROJA_A": rA["S_BROJA"], "S_BROJA_B": rB["S_BROJA"],
        },
    }
    # suite feasibility
    mixed_nd = matched_nd["mixed_strata"]
    pair_counts = matched_nd["pair_counts_orbit_weighted"]
    n_mixed = len(mixed_nd)
    fi_pairs = int(pair_counts.get("feasible_infeasible_reversal", 0))
    # total feasible-infeasible pairs regardless reversal direction:
    tot_fi_pairs = 0
    rich_strata = 0
    for ent in mixed_nd:
        tot_fi_pairs += ent["feasible_orbits"] * ent["infeasible_orbits"]
        if ent["feasible_orbits"] >= 2 and ent["infeasible_orbits"] >= 2:
            rich_strata += 1
    if n_mixed >= 10 and tot_fi_pairs >= 20 and rich_strata >= 5:
        suite = "SUITE_FEASIBLE"
    elif n_mixed >= 1 and tot_fi_pairs >= 1:
        suite = "SUITE_LIMITED"
    else:
        suite = "INSUFFICIENT"
    suite_info = {
        "mixed_strata": n_mixed, "feasible_infeasible_orbit_pairs_total": int(tot_fi_pairs),
        "rich_strata_ge2feas_ge2infeas": rich_strata,
        "feasible_infeasible_reversal_pairs": fi_pairs,
        "classification": suite,
        "criteria": proto["suite_feasibility_criteria"],
    }
    # validation examples check
    val = {}
    # AND binary: create 2x2 type not in 3x3 table except check formula via 3-label with label2 absent? Use dedicated binary helper below? Evaluate known formulas using our functions on 2x2? Our functions assume 3 classes but p_y zero active labels handle; encode AND as 3x3? Historical AND is binary; we validate separately in Gate4 verifier. Here record 3x3 flags only.
    # Orbit robustness stats
    max_fw_gap = max(r["fw_gap"] for r in records)
    max_eq_err = max(r["marginal_eq_err"] for r in records)
    max_pid_err = max(r["pid_sum_err"] for r in records)
    max_grad = max(r["grad_max"] for r in records)
    infeas_min_A = min((r["A_add"] for r in records if not r["feasible"]), default=0.0)
    n_nonconv_add = sum(1 for r in records if not r["converged"])
    n_unverified_farkas = sum(1 for r in records if (not r["feasible"]) and not r.get("farkas_verified", False))
    n_unverified_primal = sum(1 for r in records if r["feasible"] and not r.get("primal_verified", False))
    n_broja_bad = sum(1 for r in records if not r.get("broja_ok", False))

    receipt = {
        "schema_version": "paper_a_a3_6_gate3_results_v1",
        "status": "A3_6_GATE3_RESULTS_COMPUTED",
        "protocol_sha256": proto_sha,
        "n_orbits": len(records), "n_labeled_functions": int(sum(r["orbit_size"] for r in records)),
        "burnside_orbit_count": orb["burnside"],
        "orbit_size_distribution": {str(int(k)): int(v) for k, v in zip(*np.unique(counts, return_counts=True))},
        "layer_counts": layer_counts,
        "lp_counts": lp_counts,
        "additive_gap_distribution": add_dist,
        "matched_primary_nondeg": matched_nd,
        "matched_all": matched_all,
        "matched_balanced_historical": matched_bal,
        "matched_balanced_multimodal": matched_bal_mm,
        "ab_representativeness": ab_rep,
        "suite_feasibility": suite_info,
        "numerical_quality": {
            "max_fw_gap": max_fw_gap, "max_marginal_eq_err": max_eq_err,
            "max_pid_sum_err": max_pid_err, "max_additive_grad_max": max_grad,
            "min_infeasible_A_add": float(infeas_min_A), "n_add_nonconverged": n_nonconv_add,
            "n_primal_unverified": n_unverified_primal, "n_farkas_unverified": n_unverified_farkas,
            "n_broja_not_ok": n_broja_bad, "max_broja_marginal_eq_err": max_eq_err,
        },
        "elapsed_s": float(time.time() - t0),
    }
    json.dump(receipt, open(os.path.join(RECEIPTS, "A3_6_GATE3_RESULTS_RECEIPT.json"), "w", encoding="utf-8"), indent=2, sort_keys=True)
    # public summary CSV orbit table (mathematical tasks only; no private data)
    csv_path = os.path.join(WORKTREE, "acmmm/paper_a/A3_6_ORBIT_TABLE.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fp:
        cols = ["orbit_id", "rep_code", "orbit_size", "matrix_flat", "n0", "n1", "n2", "H_y", "acc1", "acc2",
                "I_x1_y", "I_x2_y", "row_only", "col_only", "multimodal_dependent", "full3",
                "nondegenerate_primary", "balanced_historical_subset", "balanced_multimodal", "LP_feasible", "A_add", "S_BROJA",
                "R_BROJA", "U1", "U2", "fw_gap", "fw_iters", "match_key"]
        wri = csv.DictWriter(fp, fieldnames=cols)
        wri.writeheader()
        for r in records:
            wri.writerow({
                "orbit_id": r["orbit_id"], "rep_code": r["rep_code"], "orbit_size": r["orbit_size"],
                "matrix_flat": "".join(str(x) for x in np.array(r["matrix"]).ravel()),
                "n0": r["counts"][0], "n1": r["counts"][1], "n2": r["counts"][2],
                "H_y": r["H_y"], "acc1": r["acc1"], "acc2": r["acc2"],
                "I_x1_y": r["I_x1_y"], "I_x2_y": r["I_x2_y"],
                "row_only": r["row_only"], "col_only": r["col_only"],
                "multimodal_dependent": r["multimodal_dependent"], "full3": r["full3"],
                "nondegenerate_primary": r["layer_flags"]["nondegenerate_primary"],
                "balanced_historical_subset": r["layer_flags"]["balanced_historical_subset"],
                "balanced_multimodal": r["layer_flags"]["balanced_multimodal"],
                "LP_feasible": r["feasible"], "A_add": r["A_add"], "S_BROJA": r["S_BROJA"],
                "R_BROJA": r["R"], "U1": r["U1"], "U2": r["U2"],
                "fw_gap": r["fw_gap"], "fw_iters": r["fw_iters"], "match_key": r["match_key_str"],
            })
    print(json.dumps({
        "elapsed_s": receipt["elapsed_s"], "n_orbits": len(records),
        "layer_counts": layer_counts, "lp_counts": lp_counts,
        "matched_primary": {"n_strata": matched_nd["n_strata"], "n_mixed": matched_nd["n_mixed_strata"],
                            "pair_orbit": matched_nd["pair_counts_orbit_weighted"],
                            "pair_labeled": matched_nd["pair_counts_labeled_weighted"]},
        "suite": suite, "numerical_quality": receipt["numerical_quality"],
        "ab": ab_rep,
    }, indent=2)[:12000])


if __name__ == "__main__":
    main()
