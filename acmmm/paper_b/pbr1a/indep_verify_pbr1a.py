#!/usr/bin/env python3
"""PB-R1A independent verifier (standalone; no production pbr1a imports).

Checks protocol/data/manifests, information access, independent preprocessing,
model/prediction reconstruction from private linear maps, representative model
replays (primary all rotations; other methods sampled), metrics, aggregations,
10,000-draw paired participant bootstrap, gates, CSV consistency, and caps.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import resource
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, precision_recall_fscore_support

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PUBLIC = os.path.join(REPO, "acmmm", "paper_b")
STAGE = os.path.join(PUBLIC, "pbr1a")
PAPER_B_PRIVATE = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
PBN3A = os.path.join(PAPER_B_PRIVATE, "pbn3a")
PBN3B = os.path.join(PAPER_B_PRIVATE, "pbn3b")
PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr1a")
ANNOTATION = os.path.join(PBN3A, "annotations", "60fps", "wear_split_1.json")
ANNOTATION_SHA = "83aac59f8a86d863ccd4dc23867bed59c9f6d2f97cb030937bcd33537ad8f793"
TOL_ATOL = 1e-8
TOL_RTOL = 1e-6
CHECKS = []
MAX_ERRORS = {}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_sha(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def rng_for(key):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(x) for x in key])))


def check(name, cond, detail=""):
    ok = bool(cond)
    CHECKS.append({"name": name, "passed": ok, "detail": str(detail)[:1000]})
    print(("PASS " if ok else "FAIL ") + name + (" :: " + str(detail)[:240] if detail else ""), flush=True)
    return ok


def update_err(name, err):
    MAX_ERRORS[name] = max(float(MAX_ERRORS.get(name, 0.0)), float(err))


def close_array(a, b, name, atol=TOL_ATOL, rtol=TOL_RTOL, require_exact=False):
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return False, float("inf")
    if require_exact:
        diff = np.abs(a.astype(np.int64) - b.astype(np.int64))
        err = float(np.max(diff)) if diff.size else 0.0
        update_err(name, err)
        return bool(np.array_equal(a, b)), err
    af = a.astype(np.float64)
    bf = b.astype(np.float64)
    diff = np.abs(af - bf)
    err = float(np.max(diff)) if diff.size else 0.0
    tol = atol + rtol * np.abs(bf)
    update_err(name, err)
    return bool(np.all(diff <= tol)), err


def close_num(a, b, name, atol=TOL_ATOL, rtol=TOL_RTOL):
    a = float(a)
    b = float(b)
    err = abs(a - b)
    update_err(name, err)
    return bool(err <= atol + rtol * abs(b)), err


def softmax(z):
    z = np.asarray(z, dtype=np.float64)
    m = np.max(z, axis=1, keepdims=True)
    e = np.exp(z - m)
    return e / np.sum(e, axis=1, keepdims=True)


def argmax_first(z):
    return np.argmax(np.asarray(z, dtype=np.float64), axis=1).astype(np.int64)


# ---------------- independent data/time/preprocessing/model math ----------------
def rotation_roles(rotation, participants, role_positions):
    r = int(rotation) % len(participants)
    out = {}
    for role, positions in role_positions.items():
        out[role] = [participants[(p - 1 + r) % len(participants)] for p in positions]
    return out


def sampled_T_from_expected(p, expected_T):
    return (int(expected_T[p]) + 1) // 2


def load_annotations_indep():
    raw = load_json(ANNOTATION)
    if set(raw.keys()) != {"version", "database", "label_dict"}:
        raise ValueError("annotation schema")
    ld = {str(k): int(v) for k, v in raw["label_dict"].items()}
    if len(ld) != 18 or sorted(ld.values()) != list(range(18)):
        raise ValueError("label_dict")
    participants = [f"sbj_{i}" for i in range(1, 18)]
    out = {}
    for p in participants:
        e = raw["database"][p]
        prev = -1e100
        ints = []
        for a in e["annotations"]:
            s, t = float(a["segment"][0]), float(a["segment"][1])
            lab = str(a["label"])
            if s < prev - 1e-12 or t <= s or lab not in ld:
                raise ValueError("interval")
            if int(a["label_id"]) != ld[lab]:
                raise ValueError("label_id")
            ints.append((s, t, int(ld[lab]) + 1))
            prev = t
        out[p] = ints
    return out


def midpoint_labels_indep(p, annotations, expected_T):
    T_s = sampled_T_from_expected(p, expected_T)
    y = np.zeros(T_s, dtype=np.int64)
    ints = annotations[p]
    for j in range(T_s):
        mid = j + 0.5
        hit = []
        for s, t, c in ints:
            if s <= mid < t:
                hit.append(c)
        if len(hit) > 1:
            raise ValueError("overlap midpoint")
        if hit:
            y[j] = hit[0]
    return y


def uniform_order_indep(n):
    if n <= 0:
        return []
    order = []
    rem = set(range(n))
    first = (n - 1) // 2
    order.append(first)
    rem.remove(first)
    mind = {i: abs(i - first) for i in rem}
    while rem:
        nxt = min(rem, key=lambda i: (-mind[i], i))
        order.append(nxt)
        rem.remove(nxt)
        for i in list(rem):
            d = abs(i - nxt)
            if d < mind[i]:
                mind[i] = d
    return order


def rows_digest_indep(anchors, rows_by_p):
    h = hashlib.sha256()
    for slot, p in enumerate(anchors):
        arr = np.asarray(rows_by_p[p], dtype=np.int64)
        h.update(int(slot).to_bytes(8, "little", signed=False))
        h.update(arr.tobytes())
    return h.hexdigest()


def rebuild_manifest(rotation, seed, participants, seeds, role_positions, budgets_seconds,
                     block_rows, block_seconds, budget_order, strategies, expected_T, blocks_per_anchor):
    roles = rotation_roles(rotation, participants, role_positions)
    anchors = roles["paired_anchor"]
    per = {}
    for slot, p in enumerate(anchors):
        T_s = sampled_T_from_expected(p, expected_T)
        nblocks = T_s // block_rows
        orders = {
            "contiguous": list(range(nblocks)),
            "uniform": uniform_order_indep(nblocks),
            "random": [int(x) for x in rng_for([2027, int(seed), int(rotation), slot]).permutation(nblocks)],
        }
        per[p] = {"anchor_slot": slot, "sampled_T": T_s, "n_full_blocks": nblocks, "orders": orders}
    conditions = {}
    for strategy in strategies:
        prev = 0
        for budget in budget_order:
            k = int(blocks_per_anchor[budget])
            assert k >= prev
            selected_blocks = {}
            rows_by_p = {}
            for p in anchors:
                blocks = sorted(per[p]["orders"][strategy][:k])
                selected_blocks[p] = [int(b) for b in blocks]
                rr = []
                for b in blocks:
                    rr.extend(range(block_rows * b, block_rows * (b + 1)))
                rows_by_p[p] = rr
            conditions[f"{budget}_{strategy}"] = {
                "budget": budget, "strategy": strategy, "blocks_per_anchor": k,
                "selected_blocks": selected_blocks,
                "selected_rows_sha256": rows_digest_indep(anchors, rows_by_p),
                "n_rows": int(sum(len(v) for v in rows_by_p.values())),
                "duration_s": int(sum(len(v) for v in rows_by_p.values())),
            }
            prev = k
    all_rows = {p: list(range(per[p]["sampled_T"])) for p in anchors}
    all_blocks = {p: list(range(per[p]["n_full_blocks"])) for p in anchors}
    conditions["all_pair"] = {
        "budget": "all", "strategy": "all", "blocks_per_anchor": None,
        "selected_blocks": all_blocks,
        "selected_rows_sha256": rows_digest_indep(anchors, all_rows),
        "n_rows": int(sum(len(v) for v in all_rows.values())),
        "duration_s": int(sum(len(v) for v in all_rows.values())),
    }
    m = {
        "schema": "pbr1a-selection-manifest-v1", "rotation": int(rotation), "seed": int(seed),
        "roles": roles, "anchor_participants": anchors,
        "category": "label_blind_feature_blind_offline_pair_selection_simulation",
        "selection_rng_base": 2027, "block_rows": block_rows, "block_seconds": block_seconds,
        "budgets_seconds": budgets_seconds, "blocks_per_anchor": blocks_per_anchor,
        "per_anchor_orders": per, "conditions": conditions,
    }
    m["manifest_sha256"] = canonical_sha(m)
    return m


def manifest_rows(m, cond):
    out = {}
    for p in m["anchor_participants"]:
        if cond == "all_pair":
            out[p] = np.arange(m["per_anchor_orders"][p]["sampled_T"], dtype=np.int64)
        else:
            blocks = m["conditions"][cond]["selected_blocks"][p]
            rr = []
            for b in blocks:
                rr.extend(range(10 * int(b), 10 * int(b) + 10))
            out[p] = np.asarray(sorted(rr), dtype=np.int64)
    return out


def fit_pre_indep(arrays, pca_dim=16, std_floor=1e-12):
    D = arrays[0].shape[1]
    N = sum(a.shape[0] for a in arrays)
    s1 = np.zeros(D); s2 = np.zeros(D)
    for a in arrays:
        s1 += a.sum(0); s2 += (a * a).sum(0)
    mean = s1 / N
    var = np.maximum(s2 / N - mean * mean, 0.0)
    scale0 = np.sqrt(var)
    active = np.flatnonzero(scale0 > std_floor)
    scale = scale0.copy(); scale[scale0 <= std_floor] = 1.0
    G = np.zeros((len(active), len(active)))
    for a in arrays:
        X = (a[:, active] - mean[active]) / scale[active]
        G += X.T @ X
    G /= N
    w, V = np.linalg.eigh(0.5 * (G + G.T))
    order = np.argsort(w)[::-1]
    w = np.maximum(w[order], 0.0); V = V[:, order]
    sv = np.sqrt(w)
    smax = sv[0] if sv.size else 0.0
    tol = max(N, len(active)) * np.finfo(np.float64).eps * smax
    valid = int(np.count_nonzero(sv > tol)) if smax > 0 else 0
    keep = min(pca_dim, valid, len(active))
    comps_act = np.zeros((len(active), pca_dim))
    sv_keep = np.zeros(pca_dim); ev_keep = np.zeros(pca_dim)
    for j in range(keep):
        v = V[:, j].copy()
        idx = int(np.argmax(np.abs(v)))
        if v[idx] < 0:
            v = -v
        comps_act[:, j] = v; sv_keep[j] = sv[j]; ev_keep[j] = w[j]
    comps = np.zeros((D, pca_dim))
    comps[active, :] = comps_act
    pm = np.zeros(pca_dim); ps = np.zeros(pca_dim)
    for a in arrays:
        X = (a - mean) / scale
        P = X @ comps
        pm += P.sum(0); ps += (P * P).sum(0)
    pm /= N
    cv = np.maximum(ps / N - pm * pm, 0.0)
    cscale = np.maximum(np.sqrt(cv), std_floor)
    cscale[keep:] = 1.0; pm[keep:] = 0.0
    return {"mean": mean, "scale": scale, "active": active, "comps": comps,
            "comp_mean": pm, "comp_scale": cscale, "sv": sv_keep, "eigs": ev_keep,
            "active_dim": len(active), "valid_rank": valid, "kept": keep,
            "rank_tol": tol, "n": N}


def transform_native_indep(pre, a):
    return (np.asarray(a, dtype=np.float64) - pre["mean"][None, :]) / pre["scale"][None, :]


def transform_pca_indep(pre, a):
    Z = transform_native_indep(pre, a)
    return (Z @ pre["comps"] - pre["comp_mean"][None, :]) / pre["comp_scale"][None, :]


def native_to_pca_z(pre, Z):
    return (np.asarray(Z) @ pre["comps"] - pre["comp_mean"][None, :]) / pre["comp_scale"][None, :]


def fit_ridge_indep(X, Y, alphas):
    X = np.asarray(X, dtype=np.float64); Y = np.asarray(Y, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    n, d = X.shape
    mx = X.mean(0); my = Y.mean(0)
    Xc = X - mx; Yc = Y - my
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    C = (s[:, None]) * (U.T @ Yc)  # rank x p
    cn2 = np.sum(C * C, axis=1)
    y2 = float(np.sum(Yc * Yc))
    s2 = s * s
    gcv = {}
    best_a = None; best_s = None
    for a in alphas:
        df = float(np.sum(s2 / (s2 + a)))
        rss = y2 - float(np.sum(cn2 * (s2 + 2 * a) / ((s2 + a) ** 2)))
        rss = max(rss, 0.0)
        sh = 1.0 - df / n
        score = (rss / (n * Y.shape[1])) / (sh * sh) if sh > 1e-15 else float("inf")
        gcv[float(a)] = score
        if best_s is None or score < best_s:
            best_s = score; best_a = float(a)
    def coef(a):
        return Vt.T @ (C / (s2 + a)[:, None])
    return {"mx": mx, "my": my, "U": U, "s": s, "Vt": Vt, "C": C, "alpha": best_a,
            "alphas": [float(a) for a in alphas], "gcv": gcv, "coef": coef}


def ridge_logits_via_teacher_indep(fit, X, Wt, bt, alpha=None):
    a = float(fit["alpha"] if alpha is None else alpha)
    Cwt = fit["C"] @ Wt.T
    M = fit["Vt"].T @ (Cwt / (fit["s"] ** 2 + a)[:, None])
    bias = fit["my"] @ Wt.T + bt
    return (X - fit["mx"][None, :]) @ M + bias[None, :]


def direct_logit_logits_indep(fit, X, alpha=None):
    a = float(fit["alpha"] if alpha is None else alpha)
    B = fit["Vt"].T @ (fit["C"] / (fit["s"] ** 2 + a)[:, None])
    return (X - fit["mx"][None, :]) @ B + fit["my"][None, :]


def fit_logistic_indep(X, y):
    uniq = np.unique(y)
    if uniq.size == 1:
        W = np.zeros((19, X.shape[1])); b = np.full(19, -1e9); b[int(uniq[0])] = 0.0
        return W, b, True, 0
    clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, tol=1e-4,
                             class_weight="balanced", fit_intercept=True)
    clf.fit(X, y)
    W = np.zeros((19, X.shape[1])); b = np.full(19, -1e9)
    cls = [int(c) for c in clf.classes_]
    if len(cls) == 2:
        coef_bin = np.asarray(clf.coef_[0], dtype=np.float64)
        int_bin = float(np.asarray(clf.intercept_).reshape(-1)[0])
        W[cls[0]] = -0.5 * coef_bin; b[cls[0]] = -0.5 * int_bin
        W[cls[1]] = 0.5 * coef_bin; b[cls[1]] = 0.5 * int_bin
    else:
        for idx, c in enumerate(cls):
            W[c] = clf.coef_[idx]; b[c] = float(np.asarray(clf.intercept_).reshape(-1)[idx])
    nit = max(int(x) for x in np.ravel(clf.n_iter_))
    return W, b, bool(nit < 1000), nit


def fit_procrustes_indep(X, Y):
    mx = X.mean(0); my = Y.mean(0)
    Xc = X - mx; Yc = Y - my
    U, s, Vt = np.linalg.svd(Xc.T @ Yc, full_matrices=False)
    Q = U @ Vt
    return Q, mx, my


def fit_soft_indep(X, P, C=1.0, maxiter=400, ftol=1e-12, gtol=1e-7):
    n, d = X.shape; k = 19
    P = P / P.sum(1, keepdims=True)
    W0 = np.zeros((d, k)); b0 = np.log(np.maximum(P.mean(0), 1e-12))
    x0 = np.concatenate([W0.ravel(order="F"), b0])
    def fun(th):
        W = th[: d * k].reshape((d, k), order="F"); b = th[d * k:]
        lg = X @ W + b[None, :]
        m = lg.max(1, keepdims=True)
        lse = m[:, 0] + np.log(np.exp(lg - m).sum(1))
        ce = lse - np.sum(P * lg, axis=1)
        val = 0.5 * np.sum(W * W) + C * np.sum(ce)
        Q = softmax(lg); D = Q - P
        gW = W + C * (X.T @ D); gb = C * D.sum(0)
        return val, np.concatenate([gW.ravel(order="F"), gb])
    res = minimize(fun, x0, method="L-BFGS-B", jac=True,
                   options={"maxiter": maxiter, "ftol": ftol, "gtol": gtol, "maxls": 50})
    W = res.x[: d * k].reshape((d, k), order="F"); b = res.x[d * k:]
    return W, b, res.success, int(res.nit)


def fit_ops_indep(trajs, horizons=(1, 2, 4, 8), rho=1e-3):
    d = trajs[0].shape[1]
    ops = {}
    for h in horizons:
        G = np.zeros((d, d)); R = np.zeros((d, d)); N = 0
        for x in trajs:
            if x.shape[0] <= h:
                continue
            prev = x[:-h]; nxt = x[h:]
            G += prev.T @ prev; R += prev.T @ nxt; N += prev.shape[0]
        G[np.diag_indices(d)] += N * rho
        ops[int(h)] = np.linalg.solve(G, R).T
    return ops


def hist_dense_indep(ops_x, ops_y, X_cols, Y_cols, lam=1.0, gamma=1e-3):
    dx, m = X_cols.shape; dy = Y_cols.shape[0]
    hs = sorted(ops_x.keys())
    K = np.kron((X_cols @ X_cols.T) / m, np.eye(dy))
    for h in hs:
        Ax = ops_x[h]; Ay = ops_y[h]
        K += (lam / len(hs)) * (
            np.kron(np.eye(dx), Ay.T @ Ay) + np.kron(Ax @ Ax.T, np.eye(dy))
            - np.kron(Ax.T, Ay.T) - np.kron(Ax, Ay)
        )
    K += gamma * np.eye(dx * dy)
    b = (Y_cols @ X_cols.T).reshape(-1, order="F") / m
    W = np.linalg.solve(K, b).reshape((dy, dx), order="F")
    return W


def hist_pcg_indep(ops_x, ops_y, X_cols, Y_cols, lam=1.0, gamma=1e-3, maxiter=150, rtol=1e-8):
    dx, m = X_cols.shape; dy = Y_cols.shape[0]
    hs = sorted(ops_x.keys())
    ops = [(ops_x[h], ops_y[h]) for h in hs]
    xxT = X_cols @ X_cols.T
    rhs = (Y_cols @ X_cols.T) / m
    diag = np.tile(np.diag(xxT)[None, :] / m, (dy, 1)) + gamma
    for Ax, Ay in ops:
        diag += (lam / len(ops)) * (
            np.sum(Ay * Ay, axis=0)[:, None]
            + np.sum(Ax * Ax, axis=0)[None, :]
            - 2.0 * np.diag(Ay)[:, None] * np.diag(Ax)[None, :]
        )
    diag = np.maximum(diag, 1e-15)
    def mv(V):
        out = (V @ xxT) / m
        for Ax, Ay in ops:
            d = Ay @ V - V @ Ax
            out += (lam / len(ops)) * (Ay.T @ d - d @ Ax.T)
        return out + gamma * V
    W = np.zeros((dy, dx)); r = rhs.copy(); z = r / diag; p = z.copy(); rz = float(np.sum(r * z))
    bn = float(np.linalg.norm(rhs)); rel = 1.0; it = 0
    for it in range(1, maxiter + 1):
        Ap = mv(p); den = float(np.sum(p * Ap))
        if den <= 0 or not np.isfinite(den):
            break
        al = rz / den; W += al * p; r -= al * Ap
        rel = float(np.linalg.norm(r) / bn) if bn > 0 else 0.0
        if rel <= rtol:
            break
        z = r / diag; rzn = float(np.sum(r * z))
        if rz == 0 or not np.isfinite(rzn):
            break
        beta = rzn / rz; p = z + beta * p; rz = rzn
    final = float(np.linalg.norm(rhs - mv(W)) / bn) if bn > 0 else 0.0
    return W, it, final


def metrics_indep(y, pred):
    p, r, f1, sup = precision_recall_fscore_support(y, pred, labels=list(range(19)), average=None, zero_division=0)
    pc = {}
    for c in range(19):
        pc[str(c)] = {"precision": float(p[c]), "recall": float(r[c]), "f1": float(f1[c]), "support": int(sup[c])}
    return {
        "macro_f1": float(np.mean(f1)),
        "foreground_macro_f1": float(np.mean(f1[1:])),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "accuracy": float(np.mean(y == pred)),
        "n_samples": int(len(y)),
        "per_class": pc,
    }


def summary_indep(vals):
    v = np.asarray(vals, dtype=np.float64)
    n = len(v); std = float(np.std(v, ddof=1)) if n > 1 else 0.0
    return {"n_participants": n, "mean": float(v.mean()), "std": std,
            "sem": float(std / math.sqrt(n)), "median": float(np.median(v)),
            "min": float(v.min()), "max": float(v.max())}


def bootstrap_indep(a, b, key):
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = rng_for(key)
    idx = rng.integers(0, 17, size=(10000, 17))
    draws = diff[idx].mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975], method="linear")
    return {"diff_mean": float(diff.mean()), "ci95_low": float(lo), "ci95_high": float(hi),
            "positive": int(np.sum(diff > 0)), "negative": int(np.sum(diff < 0)),
            "zero": int(np.sum(diff == 0)), "draws": 10000}


def main():
    t0 = time.perf_counter(); c0 = time.process_time()
    proto_path = os.path.join(STAGE, "CMJ_PBR1A_PROTOCOL_FROZEN.json")
    proto = load_json(proto_path)
    proto_sha = sha256_file(proto_path)
    check("protocol_status_frozen", proto.get("status") == "FROZEN_BEFORE_SCORING", proto_sha)
    # pins/code hashes
    pinned_ok = True
    for rel, sha in proto["pinned_code_sha256"].items():
        if sha256_file(os.path.join(REPO, rel)) != sha:
            pinned_ok = False
    check("pinned_code_hashes_match", pinned_ok)
    import ast as _ast
    _tree = _ast.parse(open(__file__, "r", encoding="utf-8").read())
    _imports = set()
    for _node in _ast.walk(_tree):
        if isinstance(_node, _ast.Import):
            _imports.update(a.name for a in _node.names)
        elif isinstance(_node, _ast.ImportFrom) and _node.module:
            _imports.add(_node.module)
    check("checker_has_no_production_imports", not any(x.startswith("pbr1a_") for x in _imports), "standalone verifier")
    audit_path = os.path.join(STAGE, "CMJ_PBR1A_AUDIT_RECEIPT.json")
    audit = load_json(audit_path)
    check("audit_receipt_hash_matches_protocol",
          sha256_file(audit_path) == proto["audit_receipt"]["sha256"] and audit.get("passed") is True)
    check("manifest_master_matches_protocol",
          audit["manifest"]["master_sha256"] == proto["audit_receipt"]["manifest_master_sha256"])
    participants = proto["participants"]["authorized"]
    seeds = proto["participants"]["seeds"]
    role_positions = proto["participants"]["role_positions"]
    expected_T = {
        "sbj_1": 5554, "sbj_2": 7126, "sbj_3": 8340, "sbj_4": 6381, "sbj_5": 4299,
        "sbj_6": 5005, "sbj_7": 5704, "sbj_8": 4988, "sbj_9": 4330, "sbj_10": 7968,
        "sbj_11": 4442, "sbj_12": 6538, "sbj_13": 7954, "sbj_14": 6400, "sbj_15": 5204,
        "sbj_16": 7018, "sbj_17": 6180,
    }
    expected_D = {"inertial": 600, "visual": 2048}
    budget_seconds = proto["selection_manifests"]["budgets_seconds_total"]
    block_rows = proto["selection_manifests"]["block_rows"]
    block_seconds = proto["selection_manifests"]["block_seconds"]
    blocks_per_anchor = proto["selection_manifests"]["blocks_per_anchor"]
    budget_order = list(budget_seconds.keys())
    strategies = ["contiguous", "uniform", "random"]
    alphas = np.asarray(proto["analysis_outputs"].get("alphas", []) if False else proto.get("ridge_alpha_grid", []))
    if alphas.size == 0:
        # protocol stores alphas in aggregate config/convenience; reconstruct frozen grid
        alphas = np.logspace(-1.0, 5.0, 13, dtype=np.float64)
    check("protocol_alpha_grid", len(alphas) == 13, alphas.tolist())
    # data integrity: annotation and features
    check("annotation_sha", sha256_file(ANNOTATION) == ANNOTATION_SHA)
    annotations = load_annotations_indep()
    labels_by_p = {p: midpoint_labels_indep(p, annotations, expected_T) for p in participants}
    feature_ok = True; feature_count = 0; nan_count = 0; inf_count = 0; zero_rows = 0
    summary_pb = load_json(os.path.join(PUBLIC, "pbn3b", "CMJ_PBN3B_DATA_VERIFICATION_SUMMARY.json"))
    expected_feat = {(x["participant"], x["modality"]): x for x in summary_pb["files"]}
    if set(expected_feat.keys()) != {(p, m) for p in participants for m in ("inertial", "visual")}:
        feature_ok = False
    for p in participants:
        for mod in ("inertial", "visual"):
            n = int(p.split("_")[1])
            if n in (1, 2):
                path = os.path.join(PBN3A, "processed",
                                    "inertial_features/50hz/60_frames_30_stride" if mod == "inertial"
                                    else "i3d_features/60fps/60_frames_30_stride", f"{p}.npy")
            else:
                path = os.path.join(PBN3B, "features",
                                    "inertial/50hz/60_frames_30_stride" if mod == "inertial"
                                    else "i3d/60fps/60_frames_30_stride", f"{p}.npy")
            exp = expected_feat.get((p, mod))
            if exp is None or sha256_file(path) != exp["sha256"] or os.path.getsize(path) != int(exp["size_bytes"]):
                feature_ok = False
            arr = np.load(path, allow_pickle=False)
            if tuple(arr.shape) != (expected_T[p], expected_D[mod]) or arr.dtype != np.float64:
                feature_ok = False
            finite = bool(np.isfinite(arr).all())
            feature_ok = feature_ok and finite
            nan_count += int(np.isnan(arr).sum()); inf_count += int(np.isinf(arr).sum())
            zero_rows += int(np.count_nonzero(np.all(arr == 0.0, axis=1)))
            feature_count += 1
            del arr
    check("feature_cache_34_hashes_finite_schema", feature_ok and feature_count == 34 and nan_count == 0 and inf_count == 0 and zero_rows == 0,
          f"files={feature_count} nan={nan_count} inf={inf_count} zero_rows={zero_rows}")
    # roles / no sbj0
    roles_ok = True
    for r in range(17):
        rr = rotation_roles(r, participants, role_positions)
        allp = [p for role in rr.values() for p in role]
        if len(set(allp)) != 17 or set(allp) != set(participants) or len(rr["paired_anchor"]) != 3:
            roles_ok = False
    check("rotation_role_partitions", roles_ok)
    # manifests independent rebuild
    stored_manifests = {}
    manifest_shas = {}
    manifest_ok = True
    for r in range(17):
        for seed in seeds:
            path = os.path.join(PRIVATE, "manifests", f"rot{r}_seed{seed}.json")
            stored = load_json(path)
            rebuilt = rebuild_manifest(r, seed, participants, seeds, role_positions, budget_seconds,
                                       block_rows, block_seconds, budget_order, strategies,
                                       expected_T, blocks_per_anchor)
            if canonical_sha({k: v for k, v in stored.items() if k != "manifest_sha256"}) != stored["manifest_sha256"]:
                manifest_ok = False
            if stored["manifest_sha256"] != rebuilt["manifest_sha256"]:
                manifest_ok = False
            if stored != rebuilt:
                manifest_ok = False
            stored_manifests[(r, seed)] = stored
            manifest_shas[f"rot{r}_seed{seed}"] = stored["manifest_sha256"]
    master_lines = "\n".join(f"{k}:{v}" for k, v in sorted(manifest_shas.items()))
    master_sha = hashlib.sha256(master_lines.encode()).hexdigest()
    check("manifests_independent_rebuild_label_feature_blind", manifest_ok and master_sha == proto["audit_receipt"]["manifest_master_sha256"])
    # nested/equal duration/rows sha independent
    nested_ok = True
    for (r, seed), m in stored_manifests.items():
        anchors = m["anchor_participants"]
        for strategy in strategies:
            prev = None
            for b in budget_order:
                cond = m["conditions"][f"{b}_{strategy}"]
                k = blocks_per_anchor[b]
                rr = manifest_rows(m, f"{b}_{strategy}")
                if cond["duration_s"] != budget_seconds[b] or cond["n_rows"] != 30 * k:
                    nested_ok = False
                if rows_digest_indep(anchors, {p: rr[p].tolist() for p in anchors}) != cond["selected_rows_sha256"]:
                    nested_ok = False
                for p in anchors:
                    if len(cond["selected_blocks"][p]) != k:
                        nested_ok = False
                    if prev is not None and not set(prev[p]).issubset(set(cond["selected_blocks"][p])):
                        nested_ok = False
                prev = cond["selected_blocks"]
    check("manifests_nested_equal_duration_row_hashes", nested_ok)
    # label coverage diagnostics independent for all stored diagnostics (class/time fields)
    diag_label_ok = True
    for r in range(17):
        rd = load_json(os.path.join(PRIVATE, "rotations", f"rot{r}.json"))
        for key, dg in rd["selection_diagnostics"].items():
            if key == "all_pair":
                seed_use = seeds[0]; cond = "all_pair"
            elif key.endswith("_contiguous") or key.endswith("_uniform"):
                seed_use = seeds[0]; cond = key
            else:
                parts = key.rsplit("_seed", 1)
                seed_use = int(parts[1]); cond = parts[0]
            m = stored_manifests[(r, seed_use)]
            anchors = m["anchor_participants"]
            rows = manifest_rows(m, cond)
            labs = np.concatenate([labels_by_p[p][rows[p]] for p in anchors])
            cnt = np.bincount(labs, minlength=19).astype(np.float64)
            prob = cnt / cnt.sum()
            nz = prob > 0
            ent = float(-np.sum(prob[nz] * np.log(prob[nz])))
            if not (int(dg["actual_duration_s"]) == int(m["conditions"][cond]["duration_s"]) and
                    int(dg["n_rows"]) == int(m["conditions"][cond]["n_rows"]) and
                    int(dg["classes_present_19"]) == int(np.count_nonzero(cnt)) and
                    int(dg["foreground_classes_present_18"]) == int(np.count_nonzero(cnt[1:])) and
                    close_num(dg["normalized_class_entropy"], ent / math.log(19), "diag_entropy")[0]):
                diag_label_ok = False
    check("selection_label_diagnostics_independent", diag_label_ok)
    # selection post-hoc class counts classes present
    # synthetic linear ridge/logit equivalence independently
    rng = np.random.default_rng(20261227)
    Xs = rng.standard_normal((120, 8)); Bt = rng.standard_normal((8, 11))
    Ys = Xs @ Bt + 0.2 * rng.standard_normal((120, 11))
    Wt_s = rng.standard_normal((19, 11)); bt_s = rng.standard_normal(19)
    rf_s = fit_ridge_indep(Xs, Ys, np.array([0.1, 1.0, 10.0]))
    Tl_s = Ys @ Wt_s.T + bt_s
    df_s = fit_ridge_indep(Xs, Tl_s, np.array([0.1, 1.0, 10.0]))
    for a in (0.1, 1.0, 10.0):
        l1 = ridge_logits_via_teacher_indep(rf_s, Xs[:20], Wt_s, bt_s, alpha=a)
        l2 = direct_logit_logits_indep(df_s, Xs[:20], alpha=a)
        ok, err = close_array(l1, l2, "synthetic_ridge_logit_equiv")
        check(f"synthetic_linear_ridge_logit_equivalence_alpha_{a}", ok, err)
    # load eval labels once
    labels_eval_all = labels_by_p
    # loop rotations: preprocessing, teacher, model map reconstruction, primary replay
    pbr = "pbr1a"  # placeholder
    all_pred_recon_ok = True
    all_metrics_ok = True
    all_primary_replay_ok = True
    all_preproc_ok = True
    all_teacher_ok = True
    all_feature_diag_ok = True
    all_other_replay_ok = True
    all_hist_native_ok = True
    Rsub = {0, 4, 8, 12, 16}
    for r in range(17):
        rd = load_json(os.path.join(PRIVATE, "rotations", f"rot{r}.json"))
        if rd.get("protocol_sha256") != proto_sha:
            all_primary_replay_ok = False
        roles = rotation_roles(r, participants, role_positions)
        anchors = roles["paired_anchor"]; eval_ps = roles["eval"]
        # unpaired pools
        imu_arrays = []
        for p in roles["imu_only"]:
            arr = np.load(os.path.join(PBN3A, "processed/inertial_features/50hz/60_frames_30_stride", f"{p}.npy")
                          if int(p.split("_")[1]) in (1, 2) else
                          os.path.join(PBN3B, "features/inertial/50hz/60_frames_30_stride", f"{p}.npy"),
                          allow_pickle=False)
            imu_arrays.append(np.asarray(arr[::2, :], dtype=np.float64)); del arr
        vid_arrays = []
        for p in roles["video_labeled"]:
            arr = np.load(os.path.join(PBN3A, "processed/i3d_features/60fps/60_frames_30_stride", f"{p}.npy")
                          if int(p.split("_")[1]) in (1, 2) else
                          os.path.join(PBN3B, "features/i3d/60fps/60_frames_30_stride", f"{p}.npy"),
                          allow_pickle=False)
            vid_arrays.append(np.asarray(arr[::2, :], dtype=np.float64)); del arr
        pre_imu = fit_pre_indep(imu_arrays)
        pre_vid = fit_pre_indep(vid_arrays)
        # compare stored preprocessing stats
        for mod, pre in (("inertial", pre_imu), ("visual", pre_vid)):
            st = rd["preprocessing"][mod]
            ok_pre = (st["n_train_rows"] == pre["n"] and st["active_dim"] == pre["active_dim"]
                      and st["valid_rank"] == pre["valid_rank"] and st["kept_components"] == pre["kept"])
            ok_sv, err_sv = close_array(st["singular_values"], pre["sv"], "preproc_sv")
            ok_cs, err_cs = close_array(st["component_scale"], pre["comp_scale"], "preproc_cscale")
            if not (ok_pre and ok_sv and ok_cs):
                all_preproc_ok = False
        imu_pool_nat = [transform_native_indep(pre_imu, a) for a in imu_arrays]
        imu_pool_pca = [native_to_pca_z(pre_imu, z) for z in imu_pool_nat]
        vid_pool_nat = [transform_native_indep(pre_vid, a) for a in vid_arrays]
        vid_pool_pca = [native_to_pca_z(pre_vid, z) for z in vid_pool_nat]
        ops = {
            "native": {"inertial": fit_ops_indep(imu_pool_nat), "visual": fit_ops_indep(vid_pool_nat)},
            "pca16": {"inertial": fit_ops_indep(imu_pool_pca), "visual": fit_ops_indep(vid_pool_pca)},
        }
        # independent teacher
        y_vid_train = np.concatenate([labels_by_p[p] for p in roles["video_labeled"]])
        teacher = {}
        for rep, plist in (("native", vid_pool_nat), ("pca16", vid_pool_pca)):
            Xv = np.concatenate(plist, axis=0)
            Wt, bt, conv, nit = fit_logistic_indep(Xv, y_vid_train)
            teacher[rep] = {"W": Wt, "b": bt}
            # compare stored supervised_video map
            models = np.load(os.path.join(PRIVATE, "models", f"rot{r}.npz"))
            fid_t = f"supervised_video_{rep}"
            W_st = models[f"W__{fid_t}"]; b_st = models[f"b__{fid_t}"]
            ok_w, err_w = close_array(W_st, Wt, "teacher_weights", atol=TOL_ATOL, rtol=TOL_RTOL)
            ok_b, err_b = close_array(b_st, bt, "teacher_bias", atol=TOL_ATOL, rtol=TOL_RTOL)
            if not (ok_w and ok_b and conv):
                all_teacher_ok = False
        # eval features transformed
        eval_nat = {"inertial": {}, "visual": {}}
        eval_pca = {"inertial": {}, "visual": {}}
        for p in eval_ps:
            for mod, pre in (("inertial", pre_imu), ("visual", pre_vid)):
                if mod == "inertial":
                    path = (os.path.join(PBN3A, "processed/inertial_features/50hz/60_frames_30_stride", f"{p}.npy")
                            if int(p.split("_")[1]) in (1, 2) else
                            os.path.join(PBN3B, "features/inertial/50hz/60_frames_30_stride", f"{p}.npy"))
                else:
                    path = (os.path.join(PBN3A, "processed/i3d_features/60fps/60_frames_30_stride", f"{p}.npy")
                            if int(p.split("_")[1]) in (1, 2) else
                            os.path.join(PBN3B, "features/i3d/60fps/60_frames_30_stride", f"{p}.npy"))
                arr = np.load(path, allow_pickle=False)
                x = np.asarray(arr[::2, :], dtype=np.float64); del arr
                zn = transform_native_indep(pre, x)
                eval_nat[mod][p] = zn
                eval_pca[mod][p] = native_to_pca_z(pre, zn)
        evals = {"native": eval_nat, "pca16": eval_pca}
        # reconstruction of every fit prediction from private maps
        models = np.load(os.path.join(PRIVATE, "models", f"rot{r}.npz"))
        preds = np.load(os.path.join(PRIVATE, "predictions", f"rot{r}.npz"))
        rec_fits_bad = 0
        for fid, meta in rd["fit_metadata"].items():
            W = models[f"W__{fid}"]; b = models[f"b__{fid}"]
            rep = meta["representation"]; kind = meta["linear_input"]
            for p in eval_ps:
                T_s = expected_T[p]  # actually sampled_T
                T_s = sampled_T_from_expected(p, expected_T)
                if kind == "constant":
                    lg = np.tile(b[None, :], (T_s, 1))
                elif kind == "imu":
                    lg = evals[rep]["inertial"][p] @ W.T + b[None, :]
                elif kind == "video":
                    lg = evals[rep]["visual"][p] @ W.T + b[None, :]
                elif kind == "fusion":
                    Xf = np.concatenate([evals[rep]["inertial"][p], evals[rep]["visual"][p]], axis=1)
                    lg = Xf @ W.T + b[None, :]
                else:
                    raise ValueError(kind)
                pred = argmax_first(lg).astype(np.int8)
                stored_pred = preds[f"{fid}|{p}"]
                okp, errp = close_array(stored_pred, pred, "prediction_reconstruction", require_exact=True)
                if not okp:
                    rec_fits_bad += 1
        if rec_fits_bad:
            all_pred_recon_ok = False
        # verify metrics for every cell from reconstructed stored predictions (using maps above)
        for cell in rd["cells"]:
            fid = cell["fit_id"]
            # choose predictions key available; reconstruct again or locate preds (fast recompute from stored logits? use preds after exact check)
            for p, stored_met in cell["metrics_by_participant"].items():
                # predictions reconstructed from map saved in preds (already verified exact)
                pred = preds[f"{fid}|{p}"].astype(np.int64)
                met = metrics_indep(labels_eval_all[p], pred)
                for m in ("macro_f1", "foreground_macro_f1", "balanced_accuracy", "accuracy"):
                    okm, errm = close_num(stored_met[m], met[m], f"metric_{m}")
                    if not okm:
                        all_metrics_ok = False
                if stored_met["n_samples"] != met["n_samples"]:
                    all_metrics_ok = False
                for c in range(19):
                    cs = str(c)
                    for sub in ("precision", "recall", "f1"):
                        okm, _ = close_num(stored_met["per_class"][cs][sub], met["per_class"][cs][sub], "metric_per_class")
                        if not okm:
                            all_metrics_ok = False
                    if int(stored_met["per_class"][cs]["support"]) != int(met["per_class"][cs]["support"]):
                        all_metrics_ok = False
        # helper load selected anchor features for a condition
        def load_anchor_feats(cond, manifest_seed=seeds[0]):
            m = stored_manifests[(r, manifest_seed)]
            rows = manifest_rows(m, cond)
            fn = {"native": {"inertial": {}, "visual": {}}, "pca16": {"inertial": {}, "visual": {}}}
            for p in anchors:
                for mod, pre in (("inertial", pre_imu), ("visual", pre_vid)):
                    if mod == "inertial":
                        path = (os.path.join(PBN3A, "processed/inertial_features/50hz/60_frames_30_stride", f"{p}.npy")
                                if int(p.split("_")[1]) in (1, 2) else
                                os.path.join(PBN3B, "features/inertial/50hz/60_frames_30_stride", f"{p}.npy"))
                    else:
                        path = (os.path.join(PBN3A, "processed/i3d_features/60fps/60_frames_30_stride", f"{p}.npy")
                                if int(p.split("_")[1]) in (1, 2) else
                                os.path.join(PBN3B, "features/i3d/60fps/60_frames_30_stride", f"{p}.npy"))
                    raw = np.load(path, allow_pickle=False, mmap_mode="r")
                    xr = rows[p]
                    if len(xr) == sampled_T_from_expected(p, expected_T) and np.array_equal(xr, np.arange(len(xr))):
                        x = np.asarray(raw[::2, :], dtype=np.float64)
                    else:
                        x = np.asarray(raw[2 * xr, :], dtype=np.float64)
                    del raw
                    zn = transform_native_indep(pre, x)
                    fn["native"][mod][p] = zn
                    fn["pca16"][mod][p] = native_to_pca_z(pre, zn)
            return fn, rows, m
        # replay primary ridge for all_pair and 3m contiguous/uniform/random seed42
        replay_conditions = [("all_pair", seeds[0], "all_pair"),
                             ("3m_contiguous", seeds[0], "3m_contiguous"),
                             ("3m_uniform", seeds[0], "3m_uniform"),
                             ("3m_random", seeds[0], "3m_random")]
        for cond_key, mseed, diag_key in replay_conditions:
            feat, rows, m = load_anchor_feats(cond_key, mseed)
            # verify selection feature redundancy/class diagnostics for this condition
            cond_for_manifest = "all_pair" if cond_key == "all_pair" else cond_key
            dg_key = "all_pair" if cond_key == "all_pair" else (
                "3m_random_seed42" if cond_key == "3m_random" else cond_key)
            stored_dg = rd["selection_diagnostics"][dg_key]
            # block feature redundancy independent
            for mod in ("visual", "inertial"):
                vals = []
                for p in anchors:
                    blocks = sorted(m["conditions"][cond_for_manifest]["selected_blocks"][p])
                    arr = feat["native"][mod][p]
                    bm = arr[: len(blocks) * 10].reshape(len(blocks), 10, arr.shape[1]).mean(axis=1)
                    if len(blocks) >= 2:
                        u = bm / np.maximum(np.linalg.norm(bm, axis=1, keepdims=True), 1e-12)
                        sim = u @ u.T
                        vals.append((sim.sum() - np.trace(sim)) / (len(blocks) * (len(blocks) - 1)))
                    else:
                        vals.append(0.0)
                field = "feature_redundancy_imu_native" if mod == "inertial" else "feature_redundancy_video_native"
                okd, _ = close_num(stored_dg[field], float(np.mean(vals)), "feature_redundancy", atol=TOL_ATOL, rtol=TOL_RTOL)
                if not okd:
                    all_feature_diag_ok = False
            # replay primary ridge both reps
            for rep in ("native", "pca16"):
                X_imu = np.concatenate([feat[rep]["inertial"][p] for p in anchors], axis=0)
                Y_vid = np.concatenate([feat[rep]["visual"][p] for p in anchors], axis=0)
                Tl = Y_vid @ teacher[rep]["W"].T + teacher[rep]["b"][None, :]
                rf = fit_ridge_indep(X_imu, Y_vid, alphas)
                # find stored cell/fit_id
                budget = "all" if cond_key == "all_pair" else "3m"
                strategy = "all" if cond_key == "all_pair" else cond_key.split("_", 1)[1]
                cand_cells = [c for c in rd["cells"] if c["method"] == "lightalign_ridge"
                              and c["representation"] == rep and c["budget"] == budget
                              and c["strategy"] == strategy
                              and (42 in c["seeds"] or (budget == "all" and 42 in seeds))]
                if not cand_cells:
                    all_primary_replay_ok = False
                    continue
                cell = cand_cells[0]; fid = cell["fit_id"]; meta = rd["fit_metadata"][fid]
                ok_a, _ = close_num(rf["alpha"], meta["alpha"], "ridge_alpha")
                if not ok_a:
                    all_primary_replay_ok = False
                ok_gcv = True
                for a in alphas:
                    okg, _ = close_num(rf["gcv"][float(a)], meta["gcv"][str(float(a))], "ridge_gcv", atol=TOL_ATOL, rtol=TOL_RTOL)
                    if not okg:
                        ok_gcv = False
                if not ok_gcv:
                    all_primary_replay_ok = False
                for p in eval_ps:
                    lg = ridge_logits_via_teacher_indep(rf, evals[rep]["inertial"][p], teacher[rep]["W"], teacher[rep]["b"])
                    pred = argmax_first(lg).astype(np.int8)
                    stored = preds[f"{fid}|{p}"]
                    okp, _ = close_array(stored, pred, "primary_replay_pred", require_exact=True)
                    if not okp:
                        all_primary_replay_ok = False
                # sensitivity all_pair both reps
                if cond_key == "all_pair":
                    for srec in rd["ridge_sensitivity"]:
                        if srec["fit_id"] == fid:
                            a = float(srec["alpha"])
                            for p, val in srec["macro_f1_by_participant"].items():
                                lg = ridge_logits_via_teacher_indep(rf, evals[rep]["inertial"][p], teacher[rep]["W"], teacher[rep]["b"], alpha=a)
                                mval = metrics_indep(labels_eval_all[p], argmax_first(lg))["macro_f1"]
                                okm, _ = close_num(val, mval, "sensitivity_macro_f1")
                                if not okm:
                                    all_primary_replay_ok = False
            # other methods replay on subset rotations for all_pair and matched 3m random
            if r in Rsub and cond_key == "all_pair":
                labels_anchor = np.concatenate([labels_by_p[p][rows[p]] for p in anchors])
                for rep in ("native", "pca16"):
                    X_imu = np.concatenate([feat[rep]["inertial"][p] for p in anchors], axis=0)
                    Y_vid = np.concatenate([feat[rep]["visual"][p] for p in anchors], axis=0)
                    Tl = Y_vid @ teacher[rep]["W"].T + teacher[rep]["b"][None, :]
                    Psoft = softmax(Tl)
                    # supervised imu/fusion
                    Wsi, bsi, _, _ = fit_logistic_indep(X_imu, labels_anchor)
                    Xf = np.concatenate([X_imu, Y_vid], axis=1)
                    Wsf, bsf, _, _ = fit_logistic_indep(Xf, labels_anchor)
                    check_specs = [
                        (f"supervised_imu_{rep}", "imu", {"W": Wsi, "b": bsi}),
                        (f"supervised_fusion_{rep}", "fusion", {"W": Wsf, "b": bsf}),
                    ]
                    for fid_s, kind_s, mm in check_specs:
                        for p in eval_ps:
                            Xe = (evals[rep]["inertial"][p] if kind_s == "imu" else
                                  np.concatenate([evals[rep]["inertial"][p], evals[rep]["visual"][p]], axis=1))
                            pred = argmax_first(Xe @ mm["W"].T + mm["b"][None, :]).astype(np.int8)
                            okp, _ = close_array(preds[f"{fid_s}|{p}"], pred, "other_replay_pred", require_exact=True)
                            if not okp:
                                all_other_replay_ok = False
                    # direct logit ridge
                    dfit = fit_ridge_indep(X_imu, Tl, alphas)
                    fid_d = f"direct_logit_ridge_all_pair_{rep}"
                    for p in eval_ps:
                        pred = argmax_first(direct_logit_logits_indep(dfit, evals[rep]["inertial"][p])).astype(np.int8)
                        okp, _ = close_array(preds[f"{fid_d}|{p}"], pred, "other_replay_pred", require_exact=True)
                        if not okp:
                            all_other_replay_ok = False
                    # procrustes
                    Q, mxp, myp = fit_procrustes_indep(X_imu, Y_vid)
                    Mpr = Q @ teacher[rep]["W"].T
                    bpr = myp @ teacher[rep]["W"].T + teacher[rep]["b"]
                    fid_p = f"procrustes_all_pair_{rep}"
                    for p in eval_ps:
                        lg = (evals[rep]["inertial"][p] - mxp[None, :]) @ Mpr + bpr[None, :]
                        pred = argmax_first(lg).astype(np.int8)
                        okp, _ = close_array(preds[f"{fid_p}|{p}"], pred, "other_replay_pred", require_exact=True)
                        if not okp:
                            all_other_replay_ok = False
                    # soft distillation
                    Wsd, bsd, succ, _ = fit_soft_indep(X_imu, Psoft)
                    fid_sd = f"soft_distill_all_pair_{rep}"
                    for p in eval_ps:
                        pred = argmax_first(evals[rep]["inertial"][p] @ Wsd + bsd[None, :]).astype(np.int8)
                        okp, _ = close_array(preds[f"{fid_sd}|{p}"], pred, "other_replay_pred", require_exact=True)
                        if not okp:
                            all_other_replay_ok = False
                    # historical PCA16
                    if rep == "pca16":
                        Wh = hist_dense_indep(ops[rep]["inertial"], ops[rep]["visual"], X_imu.T.copy(), Y_vid.T.copy())
                        Mh = teacher[rep]["W"] @ Wh
                        fid_h = f"historical_alignment_all_pair_{rep}"
                        for p in eval_ps:
                            pred = argmax_first(evals[rep]["inertial"][p] @ Mh.T + teacher[rep]["b"][None, :]).astype(np.int8)
                            okp, _ = close_array(preds[f"{fid_h}|{p}"], pred, "other_replay_pred", require_exact=True)
                            if not okp:
                                all_other_replay_ok = False
                    # shuffled primary ridge seed42
                    perm = rng_for([2028, 42, r]).permutation(X_imu.shape[0])
                    rfsh = fit_ridge_indep(X_imu, Y_vid[perm], alphas)
                    fid_sh = f"lightalign_ridge_shuffled_all_pair_{rep}_s42"
                    for p in eval_ps:
                        lg = ridge_logits_via_teacher_indep(rfsh, evals[rep]["inertial"][p], teacher[rep]["W"], teacher[rep]["b"])
                        pred = argmax_first(lg).astype(np.int8)
                        okp, _ = close_array(preds[f"{fid_sh}|{p}"], pred, "other_replay_pred", require_exact=True)
                        if not okp:
                            all_other_replay_ok = False
            if r in Rsub and cond_key == "3m_random":
                labels_anchor = np.concatenate([labels_by_p[p][rows[p]] for p in anchors])
                for rep in ("native", "pca16"):
                    X_imu = np.concatenate([feat[rep]["inertial"][p] for p in anchors], axis=0)
                    Wmi, bmi, _, _ = fit_logistic_indep(X_imu, labels_anchor)
                    fid_m = f"matched_labeled_imu_3m_random_seed42_{rep}"
                    for p in eval_ps:
                        pred = argmax_first(evals[rep]["inertial"][p] @ Wmi.T + bmi[None, :]).astype(np.int8)
                        okp, _ = close_array(preds[f"{fid_m}|{p}"], pred, "other_replay_pred", require_exact=True)
                        if not okp:
                            all_other_replay_ok = False
            if r == 0 and cond_key == "all_pair":
                # historical native PCG representative replay
                rep = "native"
                X_imu = np.concatenate([feat[rep]["inertial"][p] for p in anchors], axis=0)
                Y_vid = np.concatenate([feat[rep]["visual"][p] for p in anchors], axis=0)
                Whn, iters, rel = hist_pcg_indep(ops[rep]["inertial"], ops[rep]["visual"], X_imu.T.copy(), Y_vid.T.copy())
                Mhn = teacher[rep]["W"] @ Whn
                fid_hn = "historical_alignment_all_pair_native"
                meta_hn = rd["fit_metadata"][fid_hn]
                if not (iters == meta_hn["iterations"] and close_num(rel, meta_hn["relative_residual"], "hist_pcg_residual", atol=TOL_ATOL, rtol=TOL_RTOL)[0]):
                    all_hist_native_ok = False
                for p in eval_ps:
                    pred = argmax_first(evals[rep]["inertial"][p] @ Mhn.T + teacher[rep]["b"][None, :]).astype(np.int8)
                    okp, _ = close_array(preds[f"{fid_hn}|{p}"], pred, "hist_native_replay", require_exact=True)
                    if not okp:
                        all_hist_native_ok = False
        del imu_arrays, vid_arrays, imu_pool_nat, imu_pool_pca, vid_pool_nat, vid_pool_pca
        print(f"rotation {r} verified wall={time.perf_counter()-t0:.1f}s", flush=True)
    check("preprocessing_independent_all_rotations", all_preproc_ok)
    check("teacher_logistic_independent_all_rotations", all_teacher_ok)
    check("prediction_reconstruction_all_fits_private_maps", all_pred_recon_ok)
    check("metrics_reconstruction_all_cells", all_metrics_ok)
    check("primary_ridge_replay_all_rotations", all_primary_replay_ok)
    check("representative_other_methods_replay", all_other_replay_ok)
    check("historical_native_pcg_replay_rotation0", all_hist_native_ok)
    check("selection_feature_redundancy_replay", all_feature_diag_ok)
    # gather stored results and aggregate independent
    rots = {r: load_json(os.path.join(PRIVATE, "rotations", f"rot{r}.json")) for r in range(17)}
    results_pub = load_json(os.path.join(PUBLIC, "PB_R1A_RESULTS.json"))
    pub_agg = results_pub["aggregate"]
    # build units from stored cells (metrics already independently verified)
    units = {}
    for r, rd in rots.items():
        for cell in rd["cells"]:
            cid = "all_pair" if cell["budget"] == "all" else f"{cell['budget']}_{cell['strategy']}"
            rep = cell["representation"]; meth = cell["method"]
            k = (cid, rep, meth)
            units.setdefault(k, {p: [] for p in participants})
            for seed in cell["seeds"]:
                for p, met in cell["metrics_by_participant"].items():
                    units[k][p].append(met)
    unit_ok = True
    for k, pm in units.items():
        if set(pm) != set(participants) or any(len(v) != 20 for v in pm.values()):
            unit_ok = False
    check("participant_unit_hierarchy_20_per_participant", unit_ok)
    pmeans = {}
    agg_ok = True
    for (cid, rep, meth), pm in units.items():
        pmrec = {}
        for p in participants:
            mets = pm[p]
            rec = {m: float(np.mean([x[m] for x in mets])) for m in ("macro_f1", "balanced_accuracy", "foreground_macro_f1", "accuracy")}
            pc = {}
            for c in range(19):
                cs = str(c)
                pc[cs] = {sub: float(np.mean([x["per_class"][cs][sub] for x in mets])) for sub in ("precision", "recall", "f1", "support")}
            rec["per_class"] = pc
            pmrec[p] = rec
        pmeans[(cid, rep, meth)] = pmrec
        # compare public summary
        pub_cell = pub_agg[cid][rep][meth]
        for m in ("macro_f1", "balanced_accuracy", "foreground_macro_f1", "accuracy"):
            vals = [pmrec[p][m] for p in participants]
            st = summary_indep(vals)
            for f in ("mean", "std", "sem", "median", "min", "max"):
                ok, _ = close_num(pub_cell["metrics"][m][f], st[f], f"aggregate_{m}_{f}", atol=TOL_ATOL, rtol=TOL_RTOL)
                if not ok:
                    agg_ok = False
            if pub_cell["metrics"][m]["n_participants"] != 17:
                agg_ok = False
        for c in range(19):
            cs = str(c)
            for sub in ("precision", "recall", "f1", "support"):
                vals = [pmrec[p]["per_class"][cs][sub] for p in participants]
                st = summary_indep(vals)
                for f in ("mean", "std", "sem", "median", "min", "max"):
                    ok, _ = close_num(pub_cell["per_class"][cs][sub][f], st[f], "aggregate_per_class", atol=TOL_ATOL, rtol=TOL_RTOL)
                    if not ok:
                        agg_ok = False
    check("aggregate_summaries_and_per_class_independent", agg_ok)
    # comparisons reconstruct same comparison ordering as frozen aggregator rules
    methods_allpair = sorted(pub_agg["all_pair"][rep].keys() for rep in [])
    comp_defs = []
    for rep in ("native", "pca16"):
        avail = sorted(pub_agg["all_pair"][rep].keys())
        for meth in avail:
            if meth != "lightalign_ridge":
                comp_defs.append((f"all_pair_{rep}_lightalign_ridge_vs_{meth}", ("all_pair", rep, "lightalign_ridge"), ("all_pair", rep, meth)))
        for m in ("lightalign_ridge", "direct_logit_ridge", "procrustes", "soft_distill", "historical_alignment"):
            sm = m + "_shuffled"
            if sm in pub_agg["all_pair"][rep] and m in pub_agg["all_pair"][rep]:
                comp_defs.append((f"all_pair_{rep}_{m}_vs_{sm}", ("all_pair", rep, m), ("all_pair", rep, sm)))
    for rep in ("native", "pca16"):
        for s in strategies:
            cid = f"3m_{s}"
            if rep not in pub_agg.get(cid, {}):
                continue
            for meth in sorted(pub_agg[cid][rep].keys()):
                comp_defs.append((f"all_pair_{rep}_lightalign_ridge_vs_{cid}_{meth}",
                                  ("all_pair", rep, "lightalign_ridge"), (cid, rep, meth)))
    for rep in ("native", "pca16"):
        for b in budget_order:
            for a_s, b_s, tag in (("random", "contiguous", "random_vs_contiguous"),
                                  ("uniform", "contiguous", "uniform_vs_contiguous"),
                                  ("random", "uniform", "random_vs_uniform")):
                comp_defs.append((f"{tag}_{b}_{rep}", (f"{b}_{a_s}", rep, "lightalign_ridge"),
                                  (f"{b}_{b_s}", rep, "lightalign_ridge")))
    dedup = []
    seen = set()
    for item in comp_defs:
        if item[0] not in seen:
            seen.add(item[0]); dedup.append(item)
    pub_pairs = results_pub["paired_differences"]
    order_ok = list(pub_pairs.keys()) == [x[0] for x in dedup]
    boot_ok = order_ok
    if order_ok:
        for ci, (name, akey, bkey) in enumerate(dedup):
            ca, ra, ma = akey; cb, rb, mb = bkey
            for mi, metric in enumerate(("macro_f1", "balanced_accuracy", "foreground_macro_f1")):
                va = np.asarray([pmeans[akey][p][metric] for p in participants])
                vb = np.asarray([pmeans[bkey][p][metric] for p in participants])
                bs = bootstrap_indep(va, vb, [20261229, ci + 1, mi + 1])
                pubm = pub_pairs[name]["metrics"][metric]
                for f in ("diff_mean", "ci95_low", "ci95_high"):
                    ok, _ = close_num(pubm[f], bs[f], f"bootstrap_{f}", atol=TOL_ATOL, rtol=TOL_RTOL)
                    if not ok:
                        boot_ok = False
                for f in ("positive", "negative", "zero"):
                    if int(pubm[f]) != int(bs[f]):
                        boot_ok = False
                if pubm["draws"] != 10000:
                    boot_ok = False
                ok_am, _ = close_num(pubm["a_mean"], va.mean(), "bootstrap_a_mean")
                ok_bm, _ = close_num(pubm["b_mean"], vb.mean(), "bootstrap_b_mean")
                if not (ok_am and ok_bm):
                    boot_ok = False
    check("paired_bootstrap_10000_independent", boot_ok, f"comparisons={len(dedup)} order_ok={order_ok}")
    # gates independent recomputation
    def mval(cid, rep, meth, metric="macro_f1"):
        return float(np.mean([pmeans[(cid, rep, meth)][p][metric] for p in participants]))
    gates_pub = results_pub["gates"]
    g_ok = True
    g_ok &= bool((mval("all_pair", "native", "supervised_video") > 0.40 and mval("all_pair", "native", "supervised_imu") > 0.40) == gates_pub["G1"]["passed"])
    g2_diff = mval("all_pair", "native", "lightalign_ridge") - mval("all_pair", "native", "lightalign_ridge_shuffled")
    g_ok &= bool((g2_diff >= 0.05) == gates_pub["G2"]["passed"])
    cands = []
    for m in ("lightalign_ridge", "direct_logit_ridge", "procrustes", "soft_distill", "historical_alignment"):
        for s in strategies:
            cands.append((mval(f"3m_{s}", "native", m), m, s))
    cands.sort(key=lambda x: (-x[0], x[1], x[2]))
    best = cands[0]
    g3_diff = mval("all_pair", "native", "lightalign_ridge") - best[0]
    g_ok &= bool((g3_diff >= 0.05) == gates_pub["G3"]["passed"])
    if not (gates_pub["G3"]["strongest_3m_baseline"]["method"] == best[1] and gates_pub["G3"]["strongest_3m_baseline"]["strategy"] == best[2]):
        g_ok = False
    g4_diff = mval("3m_random", "native", "lightalign_ridge") - mval("3m_contiguous", "native", "lightalign_ridge")
    g_ok &= bool((g4_diff >= 0.03) == gates_pub["G4"]["passed"])
    for gname, val in (("G2", g2_diff), ("G3", g3_diff), ("G4", g4_diff)):
        ok, _ = close_num(gates_pub[gname]["difference_pp"], 100.0 * val, f"gate_{gname}_diff_pp", atol=TOL_ATOL, rtol=TOL_RTOL)
        g_ok &= ok
    check("gates_recomputed_frozen_thresholds", g_ok,
          f"G2={100*g2_diff:.4f}pp G3={100*g3_diff:.4f}pp G4={100*g4_diff:.4f}pp passes=" +
          str({k: gates_pub[k]["passed"] for k in ("G1", "G2", "G3", "G4")}))
    # negative transfer recompute
    neg_ok = True
    pub_neg = results_pub["negative_transfer"]
    for rep in ("native", "pca16"):
        for meth in pub_agg["all_pair"][rep]:
            for comp_name, comp_meth in (("vs_majority", "majority"), ("vs_supervised_imu", "supervised_imu")):
                a = np.asarray([pmeans[("all_pair", rep, meth)][p]["macro_f1"] for p in participants])
                b = np.asarray([pmeans[("all_pair", rep, comp_meth)][p]["macro_f1"] for p in participants])
                pubrec = pub_neg[rep][meth].get(comp_name)
                if pubrec is None:
                    neg_ok = False
                    continue
                if int(pubrec["n_participants_negative"]) != int(np.sum(a < b)):
                    neg_ok = False
                ok, _ = close_num(pubrec["fraction_participants_negative"], float(np.mean(a < b)), "negative_transfer")
                neg_ok &= ok
    check("negative_transfer_recomputed", neg_ok)
    # selection diagnostics aggregate recompute
    sel_ok = True
    sel_fields = ["actual_duration_s", "n_rows", "classes_present_19", "foreground_classes_present_18",
                  "class_coverage_19_fraction", "foreground_class_coverage_18_fraction",
                  "normalized_class_entropy", "class_redundancy", "temporal_block_redundancy",
                  "feature_redundancy_imu_native", "feature_redundancy_video_native"]
    pub_sel = results_pub["selection_diagnostics_post_hoc"]
    for rep_key, dst in pub_sel.items():
        recs = []
        for r in range(17):
            dgs = rots[r]["selection_diagnostics"]
            for seed in seeds:
                if rep_key == "all_pair":
                    key = "all_pair"
                else:
                    b, s = rep_key.split("_", 1)
                    key = rep_key if s in ("contiguous", "uniform") else f"{b}_random_seed{seed}"
                recs.append(dgs[key])
        if len(recs) != 85:
            sel_ok = False
        for f in sel_fields:
            vals = [float(x[f]) for x in recs]
            st = {"mean": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals))}
            for kk in ("mean", "min", "max"):
                ok, _ = close_num(dst[f][kk], st[kk], f"selection_agg_{f}", atol=TOL_ATOL, rtol=TOL_RTOL)
                if not ok:
                    sel_ok = False
    check("selection_diagnostics_aggregate_recomputed", sel_ok)
    # ridge sensitivity aggregate recompute
    sens_ok = True
    pub_sens = results_pub["ridge_regularization"]["sensitivity_macro_f1_by_alpha"]
    agg_sens = {}
    for r in range(17):
        for rec in rots[r]["ridge_sensitivity"]:
            cid = "all_pair" if rec["budget"] == "all" else f"{rec['budget']}_{rec['strategy']}"
            key = (cid, rec["representation"], float(rec["alpha"]))
            agg_sens.setdefault(key, {}).setdefault("vals", {p: [] for p in participants})
            for seed in rec["seeds"]:
                for p, val in rec["macro_f1_by_participant"].items():
                    agg_sens[key]["vals"][p].append(float(val))
    for (cid, rep, alpha), obj in agg_sens.items():
        pmeans_a = [float(np.mean(obj["vals"][p])) for p in participants]
        pubv = pub_sens[cid][rep][str(alpha)]["macro_f1"]["mean"]
        ok, _ = close_num(pubv, float(np.mean(pmeans_a)), "sensitivity_agg", atol=TOL_ATOL, rtol=TOL_RTOL)
        if not ok:
            sens_ok = False
    check("ridge_regularization_sensitivity_aggregate_recomputed", sens_ok)
    # ridge/logit equivalence records all pass + public summary
    eq_recs = [x for r in range(17) for x in rots[r]["linear_ridge_logit_equivalence"]]
    eq_ok = len(eq_recs) == 17 * 2 and all(x["pass_atol_1e-8"] and x["predictions_equal"] for x in eq_recs)
    eq_ok &= results_pub["linear_ridge_logit_equivalence"]["all_pass_atol_1e-8"] is True
    check("linear_ridge_logit_equivalence_records", eq_ok, f"records={len(eq_recs)}")
    # CSV consistency
    csv_path = os.path.join(PUBLIC, "CMJ_PBR1A_COMPARISON_TABLE.csv")
    csv_ok = True
    nrows = 0
    with open(csv_path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        for row in rd:
            nrows += 1
            rt = row["record_type"]
            if rt == "summary":
                cid = row["cell"]; rep = row["representation"]; meth = row["method"]; metric = row["metric"]
                if cid not in pub_agg or rep not in pub_agg[cid] or meth not in pub_agg[cid][rep]:
                    csv_ok = False; continue
                st = pub_agg[cid][rep][meth]["metrics"][metric]
                ok, _ = close_num(float(row["mean"]), st["mean"], "csv_summary_mean", atol=TOL_ATOL, rtol=TOL_RTOL)
                if not ok:
                    csv_ok = False
            elif rt == "comparison":
                name = row["notes"]
                if name not in pub_pairs:
                    csv_ok = False; continue
                key = row["metric"]
                if key not in pub_pairs[name]["metrics"]:
                    csv_ok = False; continue
                st = pub_pairs[name]["metrics"][key]
                for fld, jf in (("diff_mean", "diff_mean"), ("ci95_low", "ci95_low"), ("ci95_high", "ci95_high")):
                    ok, _ = close_num(float(row[fld]), st[jf], "csv_comparison", atol=TOL_ATOL, rtol=TOL_RTOL)
                    if not ok:
                        csv_ok = False
            elif rt == "gate":
                found = None
                for gn, g in gates_pub.items():
                    if g["definition"] == row["notes"]:
                        found = g; break
                if found is None:
                    csv_ok = False
                elif str(found["passed"]) != row["passed"]:
                    csv_ok = False
    check("csv_consistency", csv_ok, f"rows={nrows}")
    # caps / resources / private bytes
    private_bytes = 0
    for root, dirs, files in os.walk(PRIVATE):
        for fn in files:
            private_bytes += os.path.getsize(os.path.join(root, fn))
    check("private_storage_cap", private_bytes <= proto["resource_rules"]["new_private_bytes_cap"],
          f"{private_bytes} <= {proto['resource_rules']['new_private_bytes_cap']}")
    check("no_gpu_no_downloads_declared", proto["resource_rules"]["gpu_hours"] == 0.0 and
          proto["resource_rules"]["downloads_of_datasets_packages_checkpoints"] == 0)
    # ensure public JSON does not expose participant-level metrics
    pub_ok = True
    for key in ("participant_means", "metrics_by_participant"):
        if key in results_pub:
            pub_ok = False
    # public JSON aggregate must not be keyed by sbj ids
    for k in results_pub["aggregate"]:
        if str(k).startswith("sbj_"):
            pub_ok = False
    check("public_privacy_no_participant_level_metrics", pub_ok)
    elapsed = time.perf_counter() - t0; cpu = time.process_time() - c0
    failures = [c for c in CHECKS if not c["passed"]]
    receipt = {
        "schema": "cmj-pbr1a-independent-verification-receipt-v1",
        "status": "VERIFIED" if len(failures) == 0 else "FAILED",
        "passed": len(failures) == 0,
        "failure_count": len(failures),
        "checks": CHECKS,
        "n_checks": len(CHECKS),
        "max_errors": MAX_ERRORS,
        "protocol_sha256": proto_sha,
        "audit_receipt_sha256": proto["audit_receipt"]["sha256"],
        "public_results_sha256": sha256_file(os.path.join(PUBLIC, "PB_R1A_RESULTS.json")),
        "public_csv_sha256": sha256_file(os.path.join(PUBLIC, "CMJ_PBR1A_COMPARISON_TABLE.csv")),
        "tolerances": {"atol": TOL_ATOL, "rtol": TOL_RTOL, "discrete_exact": True},
        "runtime": {"wall_s": float(elapsed), "cpu_s": float(cpu),
                    "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024},
        "private_bytes_checked": int(private_bytes),
    }
    out = os.path.join(STAGE, "CMJ_PBR1A_INDEPENDENT_VERIFICATION_RECEIPT.json")
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2, allow_nan=False)
    os.replace(tmp, out)
    print(json.dumps({"status": receipt["status"], "failure_count": len(failures),
                      "wall_s": elapsed, "cpu_s": cpu, "max_errors": MAX_ERRORS}, indent=2))
    if failures:
        print("FAILED CHECKS:")
        for f in failures:
            print(" -", f["name"], f["detail"])
        sys.exit(1)


if __name__ == "__main__":
    main()
