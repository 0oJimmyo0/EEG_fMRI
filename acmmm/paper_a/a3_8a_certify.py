"""A3-8A certification: identical-example CREMA-D seven-class, direct binary,
and collapsed seven-class decisions; LP/Farkas witnesses, additive NLL,
support variants, general k-category construction, supervision and nonlinear
aggregation effects. CPU-only, no training or new data.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.special import logsumexp

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
STAGE = os.path.join(DATA, "paper_a-a3_8a")
PROTO = os.path.join(P, "A3_8A_FROZEN_PROTOCOL.json")
FREEZE = os.path.join(R, "A3_8A_FROZEN_PROTOCOL_RECEIPT.json")
OUT = os.path.join(R, "A3_8A_CERTIFICATION_RECEIPT.json")
ROLE_NAMES = ["source_train", "source_select", "source_assess", "development_assess"]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def build_support_data():
    man_path = os.path.join(DATA, "paper_a-a1e0r2/role_dataset/protocol_r_role_manifest_private_v1.json")
    d = json.load(open(man_path))
    rows = d["rows"]
    # map clip -> original emotion based on video clips (all donor clips exist as video clips)
    clip_emo = {}
    for r in rows:
        clip_emo.setdefault(str(r["video_clip_id"]), int(r["original_emotion"]))
    missing = 0
    role_counts = {r: np.zeros((6, 6, 7), dtype=np.int64) for r in ROLE_NAMES}
    role_support = {r: set() for r in ROLE_NAMES}
    label_rows = {r: [] for r in ROLE_NAMES}
    for rr in ROLE_NAMES:
        sub = sorted([r for r in rows if r["role"] == rr], key=lambda x: int(x["row_index_in_role"]))
        for r in sub:
            i = int(r["original_emotion"])
            cid = str(r["audio_source_clip_id"])
            if cid not in clip_emo:
                missing += 1
                continue
            j = int(clip_emo[cid])
            y = int(r["label"])
            role_counts[rr][i, j, y] += 1
            role_support[rr].add((i, j))
            label_rows[rr].append((i, j, y, bool(r["is_ironic"])))
    # compare construction counts file
    cf = np.load(os.path.join(DATA, "paper_a-a1e1c/construction_v1/construction_joint_counts_private_v1.npz"))
    count_mismatch = 0
    for rr in ROLE_NAMES:
        if not np.array_equal(role_counts[rr], cf[rr + "__counts"]):
            count_mismatch += 1
    support19 = sorted(role_support["source_train"])
    support_same = all(role_support[rr] == set(support19) for rr in ROLE_NAMES)
    return {"manifest_path": man_path, "manifest_sha256": sha(man_path),
            "missing_donor_clips": missing, "role_counts": role_counts,
            "support19": support19, "support_same_all_roles": support_same,
            "counts_match_a1e1c": count_mismatch == 0, "label_rows": label_rows,
            "all_rows": rows}


def a3p_support14():
    cmap = {0: [], 1: [2, 3, 4, 5], 2: [1], 3: [1], 4: [1], 5: [1]}
    cells = [(i, i) for i in range(6)] + [(i, j) for i, js in cmap.items() for j in js]
    return sorted(cells)


def build_constraints(cells, labels, n_x=6, n_z=6, K=2):
    """LP constraint rows for margin>=1: (a_iy+b_jy)-(a_ik+b_jk)>=1."""
    # variables ordered a[i,k] (n_x*K) then b[j,k] (n_z*K)
    nvar = (n_x + n_z) * K
    A_rows = []
    b_rows = []
    for (i, j), y in zip(cells, labels):
        for k in range(K):
            if k == y:
                continue
            row = np.zeros(nvar, dtype=float)
            # y positive, k negative
            row[i * K + y] += 1.0
            row[n_x * K + j * K + y] += 1.0
            row[i * K + k] -= 1.0
            row[n_x * K + j * K + k] -= 1.0
            A_rows.append(row); b_rows.append(1.0)
    return np.asarray(A_rows), np.asarray(b_rows), nvar


def solve_lp(cells, labels, n_x=6, n_z=6, K=2, tol=1e-9):
    A, b, nvar = build_constraints(cells, labels, n_x, n_z, K)
    # primal feasibility A x >= 1 -> -A x <= -1
    res_p = linprog(np.zeros(nvar), A_ub=-A, b_ub=-b, bounds=[(None, None)] * nvar,
                    method="highs")
    feasible = False
    primal_margin = None
    primal_x = None
    if res_p.status == 0:
        x = np.asarray(res_p.x)
        # constraints are A x >= b=1; margin is min(A x), not min(A x - b)
        margins = A @ x
        primal_margin = float(np.min(margins))
        feasible = bool(primal_margin >= 1.0 - tol)
        primal_x = x
    # dual Farkas: mu >=0, A^T mu=0, sum mu=1
    m = A.shape[0]
    A_eq = np.vstack([A.T, np.ones((1, m))])
    b_eq = np.concatenate([np.zeros(nvar), [1.0]])
    res_d = linprog(np.zeros(m), A_eq=A_eq, b_eq=b_eq, bounds=[(0, None)] * m, method="highs")
    dual_ok = False; dual_res = None; dual_mu = None
    if res_d.status == 0:
        mu = np.asarray(res_d.x)
        dual_res = float(np.max(np.abs(A.T @ mu)))
        dual_ok = bool(dual_res <= 1e-8 and abs(mu.sum() - 1.0) <= 1e-10 and mu.min() >= -1e-12)
        dual_mu = mu
    # certificate: exactly one of primal feasible or dual Farkas feasible
    return {
        "status_primal": int(res_p.status), "primal_feasible": bool(feasible),
        "primal_min_margin": primal_margin, "primal_x": None if primal_x is None else primal_x.tolist(),
        "status_dual": int(res_d.status), "dual_farkas_ok": bool(dual_ok),
        "dual_max_abs_ATmu": dual_res, "dual_sum_mu": None if dual_mu is None else float(dual_mu.sum()),
        "dual_support_size": None if dual_mu is None else int(np.sum(dual_mu > 1e-12)),
        "dual_mu": None if dual_mu is None else dual_mu.tolist(),
        "n_constraints": int(m), "n_vars": int(nvar),
        "certificate_ok": bool((feasible and not dual_ok) or ((not feasible) and dual_ok)),
    }


def additive_nll(p, bound=250.0):
    """p shape (n_x,n_z,Y) weighted joint (sums to 1), stable convex fit."""
    p = np.asarray(p, dtype=np.float64)
    n1, n2, ny = p.shape
    dim = (n1 + n2) * ny

    def obj(th):
        u = th[:n1 * ny].reshape(n1, ny); v = th[n1 * ny:].reshape(n2, ny)
        L = u[:, None, :] + v[None, :, :]
        lse = logsumexp(L, axis=2, keepdims=True)
        q = np.exp(L - lse)
        mask = p > 0
        nll = float(-np.sum(p[mask] * np.log(np.maximum(q[mask], 1e-300))))
        pR = p.sum(2, keepdims=True)
        gl = pR * q - p
        return nll, np.concatenate([gl.sum(1).ravel(), gl.sum(0).ravel()])

    res = minimize(obj, np.zeros(dim), jac=True, method="L-BFGS-B",
                   bounds=[(-bound, bound)] * dim,
                   options={"ftol": 1e-16, "gtol": 1e-13, "maxiter": 10000, "maxfun": 50000})
    return {"nll": float(res.fun), "success": bool(res.success),
            "proj_grad_inf": float(np.max(np.abs(res.jac)))}


def build_p(cells, labels, K, weights=None):
    p = np.zeros((6, 6, K), dtype=np.float64)
    if weights is None:
        w = 1.0 / len(cells)
        for (i, j), y in zip(cells, labels):
            p[i, j, y] += w
    else:
        for (i, j), y in zip(cells, labels):
            p[i, j, y] += float(weights[(i, j)])
    return p


def construction_logits(k, M):
    """k base classes + contradiction class k; matrices a (k,K), b (k,K)."""
    K = k + 1
    a = np.zeros((k, K), dtype=float)
    b = np.zeros((k, K), dtype=float)
    for i in range(k):
        for y in range(k):
            a[i, y] = 1.0 if y == i else -float(M)
            b[i, y] = 1.0 if y == i else -float(M)
    return a, b


def margins_for_construction(k, M, scale=1.0):
    a, b = construction_logits(k, M)
    logits = (np.einsum("iy,jy->ijy", a, b) if False else None)
    # logits[i,j,y]=a[i,y]+b[j,y]
    L = a[:, None, :] + b[None, :, :]
    L = L * scale
    margins = []
    for i in range(k):
        for j in range(k):
            y = i if i == j else k
            others = np.delete(L[i, j], y)
            margins.append(float(L[i, j, y] - np.max(others)))
    # nonlinear collapse margins: f_k - logsumexp(base)
    lse_margins = []
    max_margins = []
    prob_mean_margins = []
    for i in range(k):
        for j in range(k):
            base = L[i, j, :k]; irony = L[i, j, k]
            lse = float(logsumexp(base))
            lse_margins.append(float(irony - lse))
            max_margins.append(float(irony - float(np.max(base))))
            probs = np.exp(L[i, j] - logsumexp(L[i, j]))
            prob_mean_margins.append(float(probs[k] - np.mean(probs[:k])))
    return {"min_argmax_margin": float(min(margins)),
            "min_logsumexp_collapse_margin": float(min(lse_margins)),
            "min_max_collapse_margin": float(min(max_margins)),
            "min_meanprob_collapse_margin": float(min(prob_mean_margins))}


def stable_nll_from_logits(logits, labels):
    """logits shape (N,K), labels (N,) or matrix; returns at cell level stable."""
    out = []
    for L, y in zip(logits, labels):
        Ly = L[y]
        # stable log1p(sum_{k!=y} exp(L_k-Ly))
        vals = np.delete(L, y) - Ly
        out.append(float(np.log1p(np.sum(np.exp(vals)))))
    return out


def main():
    t0 = __import__("time").time()
    proto = json.load(open(PROTO)); fr = json.load(open(FREEZE))
    assert fr["protocol_sha256"] == sha(PROTO)
    sd = build_support_data()
    cells14 = a3p_support14()
    cells19 = sd["support19"]
    cells36 = [(i, j) for i in range(6) for j in range(6)]

    def labels_for(cells, task):
        labs = []
        for i, j in cells:
            if task == "seven_class":
                labs.append(i if i == j else 6)
            elif task in ("direct_binary", "collapsed_label_collapse"):
                labs.append(0 if i == j else 1)
            else:
                raise ValueError(task)
        return labs

    # empirical role weights over (i,j): sum counts over labels
    role_cell_counts = {rr: sd["role_counts"][rr].sum(axis=2).astype(float) for rr in ROLE_NAMES}
    role_cell_weights = {}
    for rr in ROLE_NAMES:
        tot = role_cell_counts[rr].sum()
        role_cell_weights[rr] = {(i, j): float(role_cell_counts[rr][i, j] / tot)
                                 for i in range(6) for j in range(6) if role_cell_counts[rr][i, j] > 0}

    results = {"schema_version": "paper_a_a3_8a_cert_analysis_v1",
               "support_info": {
                   "A3P14_cells": cells14, "A3P14_count": len(cells14),
                   "CACHED19_cells": cells19, "CACHED19_count": len(cells19),
                   "CARTESIAN36_count": len(cells36),
                   "support_same_all_roles": sd["support_same_all_roles"],
                   "counts_match_a1e1c": sd["counts_match_a1e1c"],
                   "missing_donor_clips": sd["missing_donor_clips"],
                   "missing_from_A3P14": sorted(set(cells19) - set(cells14)),
                   "role_label_counts": {rr: {str(k): int(v) for k, v in Counter(
                       int(y) for row in sd["label_rows"][rr] for y in [row[2]]).items()} for rr in ROLE_NAMES},
               }}
    # support per-role counts summary
    results["support_info"]["role_cell_count_stats"] = {
        rr: {"min": float(min(role_cell_counts[rr][i, j] for i, j in cells19)),
             "max": float(max(role_cell_counts[rr][i, j] for i, j in cells19)),
             "total": float(role_cell_counts[rr].sum()),
             "min_cell": min(cells19, key=lambda c: role_cell_counts[rr][c]),
             "max_cell": max(cells19, key=lambda c: role_cell_counts[rr][c])}
        for rr in ROLE_NAMES}

    # support variants x task LP
    support_defs = {"A3P14": cells14, "CACHED19": cells19, "CARTESIAN36": cells36}
    lp_results = {}
    for sname, cells in support_defs.items():
        for task in ("seven_class", "direct_binary", "collapsed_label_collapse"):
            labs = labels_for(cells, task)
            K = 7 if task == "seven_class" else 2
            cert = solve_lp(cells, labs, K=K)
            # drop bulky x/mu from public summary, keep key verification values
            lp_results[f"{sname}__{task}"] = {
                "n_cells": len(cells), "K": K,
                "primal_feasible": cert["primal_feasible"],
                "primal_min_margin": cert["primal_min_margin"],
                "dual_farkas_ok": cert["dual_farkas_ok"],
                "dual_max_abs_ATmu": cert["dual_max_abs_ATmu"],
                "dual_sum_mu": cert["dual_sum_mu"],
                "dual_support_size": cert["dual_support_size"],
                "certificate_ok": cert["certificate_ok"],
                "status_primal": cert["status_primal"], "status_dual": cert["status_dual"],
            }
    results["lp_results"] = lp_results

    # explicit 7-class construction on all supports and finite-scale NLLs
    a7,b7=construction_logits(6,10)
    construction_checks = {}
    for sname, cells in support_defs.items():
        L = []
        labs7 = labels_for(cells,"seven_class")
        for (i,j),y in zip(cells,labs7):
            L.append((a7[i,:]+b7[j,:]).tolist())
        margins = [max(row[y]-max(np.delete(row,y)) for y in [labs7[idx]]) for idx,row in enumerate(L)]
        st50 = stable_nll_from_logits(np.array(L)*50.0,labs7)
        st10 = stable_nll_from_logits(np.array(L)*10.0,labs7)
        st1 = stable_nll_from_logits(np.array(L)*1.0,labs7)
        construction_checks[sname] = {
            "all_7class_correct_argmax": bool(all(m>0 for m in margins)),
            "min_7class_margin": float(min(margins)),
            "mean_stable_nll_t1_t10_t50": [float(np.mean(st1)),float(np.mean(st10)),float(np.mean(st50))],
            "max_stable_nll_t50": float(np.max(st50)),
        }
    results["seven_class_construction"] = construction_checks

    # additive NLL fits for direct binary on supports with uniform and role empirical weights
    nll_results = {}
    for sname, cells in support_defs.items():
        labs_bin = labels_for(cells, "direct_binary")
        unw = additive_nll(build_p(cells, labs_bin, 2))
        nll_results[f"{sname}__uniform_binary"] = unw
        for rr in ROLE_NAMES:
            # role weights restricted to cells; only supports containing role support (19) get exact empirical
            if sname == "CACHED19":
                w = role_cell_weights[rr]
                fit = additive_nll(build_p(cells, labs_bin, 2, weights=w))
                nll_results[f"CACHED19__{rr}_empirical_binary"] = fit
            elif sname == "A3P14":
                # all 14 cells present in each role support? check counts >0 each cell all roles
                rset = set(sd["support19"])
                # role counts for cells14; renormalize over included cells (role mass excluded)
                if all((i, j) in rset for i, j in cells):
                    pass
    # also seven-class NLL infimum is 0 by LP feasible; report explicitly
    nll_results["seven_class_additive_infimum"] = 0.0
    nll_results["seven_class_finite_scale_nll_note"] = "construction t=50 stable mean/max per support above"
    results["additive_nll"] = nll_results

    # collapsed output-level analysis on explicit 7-class construction (t grid)
    collapse_results = {}
    for sname, cells in support_defs.items():
        labs_bin = labels_for(cells, "direct_binary")
        labs7 = labels_for(cells, "seven_class")
        rows = []
        for t in (0.5, 1.0, 5.0, 10.0, 50.0):
            L = np.array([a7[i, :] + b7[j, :] for i, j in cells]) * t
            # shape N x 7
            pred_argmax = np.argmax(L, axis=1)
            dec_argmax = (pred_argmax == 6).astype(int).tolist()
            L_lin = L_normal = None
            lse_irony = L[:, 6] - logsumexp(L[:, :6], axis=1)
            max_margin = L[:, 6] - np.max(L[:, :6], axis=1)
            probs = np.exp(L - logsumexp(L, axis=1, keepdims=True))
            meanprob_margin = probs[:, 6] - np.mean(probs[:, :6], axis=1)
            lin_margin = L[:, 6] - np.mean(L[:, :6], axis=1)
            dec_lse = (lse_irony > 0).astype(int).tolist()
            dec_max = (max_margin > 0).astype(int).tolist()
            dec_meanprob = (meanprob_margin > 0).astype(int).tolist()
            dec_lin = (lin_margin > 0).astype(int).tolist()
            rows.append({
                "t": t,
                "collapse_accuracy_argmax": float(np.mean(np.array(dec_argmax) == np.array(labs_bin))),
                "collapse_accuracy_logsumexp": float(np.mean(np.array(dec_lse) == np.array(labs_bin))),
                "collapse_accuracy_maxmargin": float(np.mean(np.array(dec_max) == np.array(labs_bin))),
                "collapse_accuracy_meanprob": float(np.mean(np.array(dec_meanprob) == np.array(labs_bin))),
                "collapse_accuracy_linear_logit": float(np.mean(np.array(dec_lin) == np.array(labs_bin))),
                "min_signed_margin_logsumexp": float(np.min((2 * np.array(labs_bin) - 1) * lse_irony)),
                "min_signed_margin_max": float(np.min((2 * np.array(labs_bin) - 1) * max_margin)),
                "min_signed_margin_meanprob": float(np.min((2 * np.array(labs_bin) - 1) * meanprob_margin)),
                "min_signed_margin_linear": float(np.min((2 * np.array(labs_bin) - 1) * lin_margin)),
            })
        collapse_results[sname] = rows
    results["collapsed_seven_output"] = collapse_results

    # support/weight comparison: exact differences 14 vs 19 vs 36 counts and binary NLL
    results["support_comparison"] = {
        "A3P14_cells": cells14, "CACHED19_cells": cells19,
        "missing_neutral_base_cells": sorted(set(cells19) - set(cells14)),
        "counts_per_role_neutral_base_cells": {
            rr: {f"({i},{j})": int(sd["role_counts"][rr][i, j].sum()) for i, j in sorted(set(cells19) - set(cells14))}
            for rr in ROLE_NAMES},
        "nll_14_vs_19_vs_36_uniform_binary": {
            "A3P14": nll_results["A3P14__uniform_binary"]["nll"],
            "CACHED19": nll_results["CACHED19__uniform_binary"]["nll"],
            "CARTESIAN36": nll_results["CARTESIAN36__uniform_binary"]["nll"]},
    }

    # general k construction
    genk = {}
    for k in [2, 3, 4, 5, 6, 10]:
        M = int(math.ceil(math.log(2 * k))) + 5
        margins = margins_for_construction(k, M)
        # explicit LP on k x k feasible K=k+1
        cells_k = [(i, j) for i in range(k) for j in range(k)]
        labs_k = [i if i == j else k for i, j in cells_k]
        cert_feas = solve_lp(cells_k, labs_k, n_x=k, n_z=k, K=k + 1)
        # binary mismatch LP on k x k
        labs_bin = [0 if i == j else 1 for i, j in cells_k]
        cert_bin = solve_lp(cells_k, labs_bin, n_x=k, n_z=k, K=2)
        # explicit nonlinear collapse at t=1 and t=10 using construction
        a, b = construction_logits(k, M)
        L = (a[:, None, :] + b[None, :, :])
        acc_lse = []; min_lse_margin = 10.0
        for i in range(k):
            for j in range(k):
                base = L[i, j, :k]; irony = L[i, j, k]
                lse = float(logsumexp(base))
                # predicted irony vs non-irony
                pred = 1 if irony - lse > 0 else 0
                gold = 0 if i == j else 1
                acc_lse.append(pred == gold)
                margin = (irony - lse) if gold == 1 else (lse - irony)
                min_lse_margin = min(min_lse_margin, margin)
        genk[str(k)] = {
            "M": M, "construction_margins": margins,
            "feasible_k_plus_1_lp": {"feasible": cert_feas["primal_feasible"],
                                     "min_margin_lp": cert_feas["primal_min_margin"],
                                     "certificate_ok": cert_feas["certificate_ok"]},
            "binary_mismatch_lp": {"primal_feasible": cert_bin["primal_feasible"],
                                   "farkas_ok": cert_bin["dual_farkas_ok"],
                                   "farkas_max_abs": cert_bin["dual_max_abs_ATmu"],
                                   "certificate_ok": cert_bin["certificate_ok"]},
            "nonlinear_logsumexp_collapse_accuracy": float(np.mean(acc_lse)),
            "nonlinear_collapse_min_margin": float(min_lse_margin),
        }
    results["general_k"] = genk

    # checks
    checks = {
        "support_19_identical_all_roles": bool(sd["support_same_all_roles"]),
        "cached_counts_match_A1E1C": bool(sd["counts_match_a1e1c"]),
        "no_missing_donor_clips": bool(sd["missing_donor_clips"] == 0),
        "A3P14_is_subset_of_CACHED19": bool(set(cells14).issubset(set(cells19)) and len(cells14) == 14 and len(cells19) == 19),
        "seven_class_feasible_all_supports": bool(all(lp_results[f"{s}__seven_class"]["primal_feasible"] and lp_results[f"{s}__seven_class"]["certificate_ok"] for s in support_defs)),
        "direct_binary_infeasible_all_supports": bool(all((not lp_results[f"{s}__direct_binary"]["primal_feasible"]) and lp_results[f"{s}__direct_binary"]["dual_farkas_ok"] and lp_results[f"{s}__direct_binary"]["certificate_ok"] for s in support_defs)),
        "collapsed_label_map_equals_direct_binary_lp": bool(all(lp_results[f"{s}__collapsed_label_collapse"]["dual_farkas_ok"] and not lp_results[f"{s}__collapsed_label_collapse"]["primal_feasible"] for s in support_defs)),
        "seven_class_explicit_construction_perfect": bool(all(construction_checks[s]["all_7class_correct_argmax"] and construction_checks[s]["min_7class_margin"] >= 1 - 1e-9 for s in support_defs)),
        "binary_additive_nll_positive_uniform": bool(all(nll_results[f"{s}__uniform_binary"]["nll"] > 1e-6 for s in support_defs)),
        "nonlinear_collapse_works_vs_linear_fails": bool(all(any(r["collapse_accuracy_logsumexp"] == 1.0 for r in collapse_results[s]) and all(r["collapse_accuracy_linear_logit"] < 1.0 for r in collapse_results[s]) for s in support_defs)),
        "general_k_all_certificates_ok": bool(all(v["feasible_k_plus_1_lp"]["feasible"] and v["feasible_k_plus_1_lp"]["certificate_ok"] and v["binary_mismatch_lp"]["farkas_ok"] and not v["binary_mismatch_lp"]["primal_feasible"] and v["nonlinear_logsumexp_collapse_accuracy"] == 1.0 and v["nonlinear_collapse_min_margin"] > 0 for v in genk.values())),
    }
    status = "A3_8A_CERTIFICATION_VERIFIED" if all(checks.values()) else "A3_8A_CERTIFICATION_FAILED"
    out = {"schema_version": "paper_a_a3_8a_certification_v1", "status": status,
           "protocol_sha256": sha(PROTO), "checks": checks, "results": results,
           "elapsed_s": __import__("time").time() - t0}
    os.makedirs(R, exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=2, sort_keys=True)
    print(json.dumps({"status": status, "checks": checks,
                      "support_info": {k: v for k, v in results["support_info"].items() if k not in ("role_label_counts",)},
                      "nll_uniform_binary": results["support_comparison"]["nll_14_vs_19_vs_36_uniform_binary"],
                      "elapsed_s": out["elapsed_s"]}, indent=2, default=str))
    if not all(checks.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
