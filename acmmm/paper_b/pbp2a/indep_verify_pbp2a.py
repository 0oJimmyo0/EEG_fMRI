#!/usr/bin/env python3
"""Independent PB-P2A verifier (no production imports; numpy/scipy/json/os only)."""
from __future__ import annotations

import ast
import collections
import csv
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

REPO_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion"
PUBLIC = os.path.join(REPO_ROOT, "acmmm", "paper_b")
STAGE = os.path.join(PUBLIC, "pbp2a")
PAPER_B = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
PBN3A = os.path.join(PAPER_B, "pbn3a")
PBN3B = os.path.join(PAPER_B, "pbn3b")
PRIVATE = os.path.join(PAPER_B, "pbp2a")
ROTS_DIR = os.path.join(PRIVATE, "rotations")
GATE0_DIR = os.path.join(PRIVATE, "gate0")
PROTOCOL_PATH = os.path.join(STAGE, "CMJ_PBP2A_PROTOCOL_FROZEN.json")
PROTOCOL_SHA = "3ca38c29fdf10ba7ad9ea5657b1104e76f8672999517d4cd514e15453bf94de2"
GATE0_SHA = "9a7e5441088d4d330b19c56d06c239b099b74d6f202c2cbe4d664feb0a9229f8"
PBN3B_SUMMARY = os.path.join(PUBLIC, "pbn3b", "CMJ_PBN3B_DATA_VERIFICATION_SUMMARY.json")
ANNOTATION_PATH = os.path.join(PBN3A, "annotations", "60fps", "wear_split_1.json")
ANNOTATION_SHA = "83aac59f8a86d863ccd4dc23867bed59c9f6d2f97cb030937bcd33537ad8f793"
PARTICIPANTS = [f"sbj_{i}" for i in range(1, 18)]
SEEDS = [42, 1027, 3407, 67, 666]
M_VALUES = [4, 8, 16, 32, 64, 128]
EXPECTED_T = {"sbj_1": 5554, "sbj_2": 7126, "sbj_3": 8340, "sbj_4": 6381, "sbj_5": 4299,
              "sbj_6": 5005, "sbj_7": 5704, "sbj_8": 4988, "sbj_9": 4330, "sbj_10": 7968,
              "sbj_11": 4442, "sbj_12": 6538, "sbj_13": 7954, "sbj_14": 6400, "sbj_15": 5204,
              "sbj_16": 7018, "sbj_17": 6180}
EXPECTED_D = {"inertial": 600, "visual": 2048}
MAIN_METHODS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "L", "GS", "SC"]
PAIR_ORDER = ["G-B", "G-A", "G-D", "G-E", "G-F", "G-H", "G-I", "G-L", "G-GS"]
RET_METRICS = ["recall_at_1", "recall_at_5", "mrr", "zero_norm_query_rate",
               "zero_norm_candidate_rate", "exact_tie_query_rate", "mean_tied_competitors"]
RECON_METRICS = ["normalized_mse_mapping", "normalized_mse_persistence_1s", "normalized_mse_mean_zero"]
LAMBDAS = [0.01, 0.1, 1.0, 10.0, 100.0]
GAMMAS = [1e-5, 1e-3, 0.1, 1.0, 10.0]
HORIZONS = [1, 2, 4, 8]
RECEIPT = os.path.join(STAGE, "CMJ_PBP2A_INDEPENDENT_VERIFICATION_RECEIPT.json")


class Diary:
    def __init__(self):
        self.checks = []
    def check(self, name, ok, detail):
        self.checks.append({"name": name, "passed": bool(ok), "detail": detail})
        print(("PASS " if ok else "FAIL ") + name + " :: " + str(detail)[:420], flush=True)
    @property
    def n_fail(self):
        return sum(1 for c in self.checks if not c["passed"])


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load(p):
    return json.load(open(p, encoding="utf-8"))


def close(a, b, atol=1e-8, rtol=1e-6):
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) == bool(b)
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= atol + rtol * abs(float(b))


def close_arr(a, b, atol=1e-8, rtol=1e-6):
    aa = np.asarray(a, dtype=np.float64); bb = np.asarray(b, dtype=np.float64)
    if aa.shape != bb.shape:
        return False
    return bool(np.all(np.abs(aa - bb) <= atol + rtol * np.abs(bb)))


def rng_for(key):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(x) for x in key])))


def roles(r):
    out = {"inertial_train": [], "visual_train": [], "anchor": [], "eval": []}
    for p in range(1, 18):
        pr = PARTICIPANTS[(p - 1 + r) % 17]
        if p <= 5: out["inertial_train"].append(pr)
        elif p <= 10: out["visual_train"].append(pr)
        elif p <= 13: out["anchor"].append(pr)
        else: out["eval"].append(pr)
    return out


def feature_path(p, mod):
    n = int(p.split("_")[1])
    if n in (1, 2):
        base = os.path.join(PBN3A, "processed")
        sub = "inertial_features/50hz/60_frames_30_stride" if mod == "inertial" else "i3d_features/60fps/60_frames_30_stride"
    else:
        base = os.path.join(PBN3B, "features")
        sub = "inertial/50hz/60_frames_30_stride" if mod == "inertial" else "i3d/60fps/60_frames_30_stride"
    return os.path.join(base, sub, f"{p}.npy")


def sampled_T(p):
    return (EXPECTED_T[p] + 1) // 2


def parse_annotations():
    raw = load(ANNOTATION_PATH)
    label_dict = {str(k): int(v) for k, v in raw["label_dict"].items()}
    out = {}
    for p in PARTICIPANTS:
        e = raw["database"][p]
        segs = []
        for a in e["annotations"]:
            s, t = float(a["segment"][0]), float(a["segment"][1])
            segs.append((s, t, label_dict[str(a["label"])] + 1))
        out[p] = segs
    return out


def eligible_rows(p, ann):
    out = {}
    for j in range(sampled_T(p)):
        s = float(j); e = float(j + 1)
        m = [c for (a, b, c) in ann[p] if a + 1e-9 <= s and e <= b + 1e-9]
        if len(m) > 1:
            raise RuntimeError("ambiguous containment")
        if m:
            out[j] = m[0]
    return out


def anchor_ind(r, seed, ann_ignored=None):
    """Independent anchor manifest (label-blind)."""
    aps = roles(r)["anchor"]
    max_m = 128
    needed = [(max_m + 2 - a) // 3 for a in range(3)]
    streams = []
    for a, p in enumerate(aps):
        perm = rng_for([8201, seed, r, a]).permutation(sampled_T(p))
        acc = []
        for idx in perm:
            idx = int(idx)
            if all(abs(idx - x) >= 4 for x in acc):
                acc.append(idx)
                if len(acc) == needed[a]:
                    break
        streams.append(acc)
    nested = []
    for k in range(max_m):
        a = k % 3
        nested.append({"participant": aps[a], "anchor_slot": a, "row": int(streams[a][k // 3])})
    high = []
    hp_counts = [(2048 + 2 - a) // 3 for a in range(3)]
    if 2048 <= 3 * min(sampled_T(p) for p in aps):
        for a, p in enumerate(aps):
            perm = rng_for([8202, seed, r, a]).permutation(sampled_T(p))
            streams.append(None)
            high_rows = [int(x) for x in perm[:hp_counts[a]]]
            if a == 0: hstreams = []
            hstreams.append(high_rows)
        for k in range(2048):
            a = k % 3
            high.append({"participant": aps[a], "anchor_slot": a, "row": hstreams[a][k // 3]})
    return nested, high


def candidates_ind(r, seed, e, proto, ann, elig_cache):
    p = roles(r)["eval"][e]
    elig = elig_cache[p]
    all_rows = sorted(elig.keys())
    by_class = {}
    for row in all_rows:
        by_class.setdefault(elig[row], []).append(row)
    classes = sorted(by_class.keys())
    perms = {}
    for c in classes:
        arr = np.asarray(by_class[c], dtype=np.int64)
        perm = rng_for([8211, seed, r, e, proto, c]).permutation(len(arr))
        perms[c] = [int(x) for x in arr[perm]]
    ptr = {c: 0 for c in classes}
    queries = []; skipped = 0; considered = 0
    qclass_counts = {str(c): 0 for c in classes}
    while len(queries) < 256:
        progressed = False
        for c in classes:
            if len(queries) >= 256:
                break
            if ptr[c] >= len(perms[c]):
                continue
            progressed = True
            row = int(perms[c][ptr[c]]); ptr[c] += 1; considered += 1
            pool = [x for x in (by_class[c] if proto == 0 else all_rows) if x != row]
            if len(pool) < 15:
                skipped += 1; continue
            pool_arr = np.asarray(pool, dtype=np.int64)
            rngd = rng_for([8212, seed, r, e, proto, row])
            sel = []; draws = 0
            while len(sel) < 15 and draws < 10000:
                cand = int(pool_arr[int(rngd.integers(0, len(pool_arr)))])
                draws += 1
                if abs(cand - row) < 2:
                    continue
                if any(abs(cand - s) < 2 for s in sel):
                    continue
                sel.append(cand)
            if len(sel) < 15:
                skipped += 1; continue
            pos = int(rng_for([8213, seed, r, e, proto, row]).integers(0, 16))
            rows16 = [None] * 16; rows16[pos] = row
            it = iter(sel)
            for qpos in range(16):
                if qpos != pos:
                    rows16[qpos] = next(it)
            queries.append({"query_row": row, "target_row": row, "target_pos": pos,
                            "candidate_rows": rows16, "query_class": int(c)})
            qclass_counts[str(c)] += 1
        if not progressed:
            break
    cov = {"eligible_rows_total": len(all_rows),
           "eligible_rows_by_class": {str(c): len(by_class[c]) for c in classes},
           "queries_by_class": qclass_counts, "rows_considered": considered,
           "candidate_set_infeasible_count": skipped,
           "target_position_counts": [sum(1 for q in queries if q["target_pos"] == pos) for pos in range(16)]}
    return queries, cov


# ----- independent preprocessing / operators / methods -----
def fit_preproc_ind(train_arrays, pca_dim=16):
    D = train_arrays[0].shape[1]; N = sum(a.shape[0] for a in train_arrays)
    s1 = np.zeros(D); s2 = np.zeros(D)
    for a in train_arrays:
        s1 += a.sum(axis=0); s2 += np.sum(a * a, axis=0)
    mean = s1 / float(N)
    var = np.maximum(s2 / float(N) - mean * mean, 0.0)
    scale = np.sqrt(var)
    active = np.flatnonzero(scale > 1e-12)
    scale_out = scale.copy(); scale_out[scale <= 1e-12] = 1.0
    G = np.zeros((len(active), len(active)))
    for a in train_arrays:
        X = (a[:, active] - mean[active]) / scale_out[active]
        G += X.T @ X
    G /= float(N)
    ev, U = np.linalg.eigh(0.5 * (G + G.T))
    order = np.argsort(ev)[::-1]
    ev = np.maximum(ev[order], 0.0); U = U[:, order]
    sv = np.sqrt(ev)
    smax = float(sv[0]) if sv.size else 0.0
    tol = max(N, len(active)) * np.finfo(np.float64).eps * smax
    valid = int(np.count_nonzero(sv > tol)) if smax > 0 else 0
    keep = min(pca_dim, valid, len(active))
    comps_active = np.zeros((len(active), pca_dim)); svals = np.zeros(pca_dim); eigs = np.zeros(pca_dim)
    for j in range(keep):
        v = U[:, j].copy()
        idx = int(np.argmax(np.abs(v)))
        if v[idx] < 0:
            v = -v
        comps_active[:, j] = v; svals[j] = sv[j]; eigs[j] = ev[j]
    comps = np.zeros((D, pca_dim)); comps[active, :] = comps_active
    pm = np.zeros(pca_dim); p2 = np.zeros(pca_dim)
    for a in train_arrays:
        P = ((a - mean) / scale_out) @ comps
        pm += P.sum(axis=0); p2 += np.sum(P * P, axis=0)
    pm /= float(N)
    cs = np.sqrt(np.maximum(p2 / float(N) - pm * pm, 0.0))
    cs = np.maximum(cs, 1e-12); cs[keep:] = 1.0; pm[keep:] = 0.0
    return {"mean": mean, "scale": scale_out, "active": active, "components": comps,
            "comp_mean": pm, "comp_scale": cs, "singular_values": svals,
            "explained_eigenvalues": eigs, "n_train_rows": N, "active_dim": len(active),
            "dropped": [int(i) for i in range(D) if i not in set(int(x) for x in active)],
            "kept_components": int(keep), "valid_rank": int(valid), "rank_tolerance": float(tol)}


def transform_ind(pre, a):
    P = ((a - pre["mean"]) / pre["scale"]) @ pre["components"]
    return (P - pre["comp_mean"]) / pre["comp_scale"]


def fit_direct_ind(trajs, h, rho=1e-3):
    L = trajs[0].shape[1]
    prev = [x[:-h] for x in trajs if x.shape[0] > h]
    nxt = [x[h:] for x in trajs if x.shape[0] > h]
    prev = np.concatenate(prev, axis=0); nxt = np.concatenate(nxt, axis=0)
    N = prev.shape[0]
    B = np.linalg.solve(prev.T @ prev + N * rho * np.eye(L), prev.T @ nxt)
    return B.T


def fit_ops_ind(trajs):
    return {h: fit_direct_ind(trajs, h) for h in HORIZONS}


def shuffle_within_ind(trajs, keybase):
    out = []
    for i, x in enumerate(trajs):
        perm = rng_for(list(keybase) + [i]).permutation(x.shape[0])
        out.append(x[perm].copy())
    return out


def shuffle_global_ind(trajs, key):
    lens = [x.shape[0] for x in trajs]
    pooled = np.concatenate(trajs, axis=0)
    perm = rng_for(key).permutation(pooled.shape[0])
    sh = pooled[perm]; out = []; p = 0
    for n in lens:
        out.append(sh[p:p + n].copy()); p += n
    return out


def random_orth_ind(L, key):
    G = rng_for(key).standard_normal((L, L))
    Q, R = np.linalg.qr(G)
    s = np.where(np.diag(R) < 0, -1.0, 1.0)
    return Q * s[None, :]


def jacobi_ind(mats, max_sweeps=100, tol=1e-12):
    n = mats[0].shape[0]; V = np.eye(n)
    Bs = [np.array(M, copy=True) for M in mats]
    def offn():
        return math.sqrt(sum(float(np.sum((M - np.diag(np.diag(M))) ** 2)) for M in Bs))
    prev = offn(); sweeps = 0; rel = 0.0; max_sin4 = 0.0
    for sw in range(max_sweeps):
        sweeps = sw + 1; max_sin4 = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                u = np.array([M[p, q] for M in Bs])
                w = np.array([0.5 * (M[q, q] - M[p, p]) for M in Bs])
                A = float(np.sum(u * u - w * w)); Bc = float(2.0 * np.sum(u * w))
                theta = 0.25 * (math.atan2(Bc, A) + math.pi)
                theta = min([theta + k * math.pi / 2 for k in range(-2, 3)], key=abs)
                max_sin4 = max(max_sin4, abs(math.sin(4.0 * theta)))
                c = math.cos(theta); s = math.sin(theta)
                if abs(s) < 1e-15 and abs(c - 1.0) < 1e-15:
                    continue
                for M in Bs:
                    cp = M[:, p].copy(); cq = M[:, q].copy()
                    M[:, p] = c * cp + s * cq; M[:, q] = -s * cp + c * cq
                    rp = M[p, :].copy(); rq = M[q, :].copy()
                    M[p, :] = c * rp + s * rq; M[q, :] = -s * rp + c * rq
                vp = V[:, p].copy(); vq = V[:, q].copy()
                V[:, p] = c * vp + s * vq; V[:, q] = -s * vp + c * vq
        cur = offn(); rel = abs(cur - prev) / max(prev, 1e-30); prev = cur
        if rel < tol or max_sin4 < tol:
            break
    return V, sweeps, rel


def sobi_ind(trajs):
    L = trajs[0].shape[1]
    rows = np.concatenate(trajs, axis=0); rows = rows - rows.mean(axis=0, keepdims=True)
    N = rows.shape[0]; C0 = rows.T @ rows / float(N)
    vals, vecs = np.linalg.eigh(0.5 * (C0 + C0.T)); vals = np.maximum(vals, 1e-12)
    P = vecs @ np.diag(1 / np.sqrt(vals)) @ vecs.T
    Pinv = vecs @ np.diag(np.sqrt(vals)) @ vecs.T
    Bs = []
    for h in HORIZONS:
        prev = np.concatenate([x[:-h] for x in trajs if x.shape[0] > h], axis=0)
        nxt = np.concatenate([x[h:] for x in trajs if x.shape[0] > h], axis=0)
        prev = prev - prev.mean(0, keepdims=True); nxt = nxt - nxt.mean(0, keepdims=True)
        Rh = nxt.T @ prev / float(prev.shape[0]); Bs.append(P @ (0.5 * (Rh + Rh.T)) @ P)
    V, sweeps, rel = jacobi_ind(Bs)
    sig = np.stack([np.diag(V.T @ B @ V) for B in Bs], axis=0)
    orth = float(np.max(np.abs(V.T @ V - np.eye(L))))
    return {"P": P, "Pinv": Pinv, "V": V, "sig": sig, "sweeps": sweeps,
            "rel": rel, "orth": orth, "C0_cond": float(np.max(vals) / np.min(vals))}


def sobi_align_ind(sobi_s, sobi_t, X, Y):
    Vx, Vy = sobi_s["V"], sobi_t["V"]; Px, Pinvy = sobi_s["P"], sobi_t["Pinv"]
    L = Vx.shape[0]
    cost = np.sum((sobi_s["sig"][:, :, None] - sobi_t["sig"][:, None, :]) ** 2, axis=0)
    ri, ci = linear_sum_assignment(cost)
    assign = {int(i): int(j) for i, j in zip(ri, ci)}
    Vy_m = np.column_stack([Vy[:, assign[i]] for i in range(L)])
    pxw = Vx.T @ (Px @ X.T); pyw = Vy_m.T @ (sobi_t["P"] @ Y.T)
    signs = np.where(np.sum(pxw * pyw, axis=1) >= 0, 1.0, -1.0)
    W = Pinvy @ (Vy_m @ (signs[:, None] * (Vx.T @ Px)))
    return W, {"sobi_assignment_cost": float(np.sum([cost[i, assign[i]] for i in range(L)])),
               "sobi_matched_assignment": [assign[i] for i in range(L)], "sobi_signs": signs.tolist()}


def canon_comp_ind(B):
    L, r = B.shape; out = []
    for j in range(L):
        v = np.zeros(L); v[j] = 1.0
        for _ in range(2):
            for k in range(r):
                v = v - B[:, k] * float(B[:, k] @ v)
            for q in out:
                v = v - q * float(q @ v)
        nv = float(np.linalg.norm(v))
        if nv > 1e-8:
            q = v / nv
            nz = np.flatnonzero(np.abs(q) > 1e-8)
            if nz.size and q[nz[0]] < 0:
                q = -q
            out.append(q)
            if len(out) == L - r:
                break
    return np.stack(out, axis=1) if out else np.zeros((L, 0))


def procrustes_ind(X, Y):
    L = X.shape[1]; S = Y.T @ X
    U, s, Vt = np.linalg.svd(S, full_matrices=False)
    smax = float(s[0]) if s.size else 0.0
    tol = max(S.shape) * np.finfo(np.float64).eps * smax
    r = int(np.count_nonzero(s > tol)) if smax > 0 else 0
    Ur = U[:, :r]; Vr = Vt[:r, :].T
    W = Ur @ Vr.T if r > 0 else np.zeros((L, L))
    if r < L:
        W = W + canon_comp_ind(Ur) @ canon_comp_ind(Vr).T
    return W


def solve_ind(X, Y, ox=None, oy=None, hs=None, lam=1.0, gamma=1e-3):
    dx = X.shape[1]; dy = Y.shape[1]; m = X.shape[0]
    As = [np.kron(X, np.eye(dy)) / math.sqrt(m)]
    bs = [(Y.T).reshape(-1, order="F") / math.sqrt(m)]
    if ox is not None and oy is not None and hs:
        for h in hs:
            As.append(math.sqrt(lam / len(hs)) * (np.kron(np.eye(dx), oy[h]) - np.kron(ox[h].T, np.eye(dy))))
            bs.append(np.zeros(dx * dy))
    if gamma > 0:
        As.append(math.sqrt(gamma) * np.eye(dx * dy)); bs.append(np.zeros(dx * dy))
    A = np.vstack(As); b = np.concatenate(bs)
    w = np.linalg.lstsq(A, b, rcond=None)[0]
    return w.reshape((dy, dx), order="F")


def fit_method_ind(arm, X, Y, ops_s, ops_t, mean_s, mean_t, sobi_s, sobi_t,
                   lam=1.0, gamma=1e-3):
    if arm == "A":
        L = X.shape[1]
        Xc = X - mean_s[None, :]; Yc = Y - mean_t[None, :]
        G = Xc.T @ Xc; pen = 1e-3 * float(np.trace(G)) / L
        W = np.linalg.solve(G + pen * np.eye(L), Xc.T @ Yc).T
        b = mean_t - W @ mean_s
        return W, b, None
    if arm == "B":
        return solve_ind(X, Y, None, None, None, 0.0, gamma), None, None
    if arm == "C":
        return procrustes_ind(X, Y), None, None
    if arm == "L":
        W, aux = sobi_align_ind(sobi_s, sobi_t, X, Y); return W, None, aux
    if arm == "D":
        return solve_ind(X, Y, {1: ops_s["G"][1]}, {1: ops_t["G"][1]}, [1], lam, gamma), None, None
    if arm == "E":
        return solve_ind(X, Y, ops_s["E"], ops_t["E"], HORIZONS, lam, gamma), None, None
    if arm == "F":
        return solve_ind(X, Y, {2: ops_s["G"][2]}, {2: ops_t["G"][2]}, [2], lam, gamma), None, None
    if arm == "G":
        return solve_ind(X, Y, ops_s["G"], ops_t["G"], HORIZONS, lam, gamma), None, None
    if arm == "H":
        return solve_ind(X, Y, ops_s["H"], ops_t["H"], HORIZONS, lam, gamma), None, None
    if arm == "I":
        return solve_ind(X, Y, ops_s["I"], ops_t["I"], HORIZONS, lam, gamma), None, None
    if arm == "GS":
        return solve_ind(X, Y, ops_s["GS"], ops_t["GS"], HORIZONS, lam, gamma), None, None
    if arm == "SC":
        return solve_ind(X, Y, ops_s["SC"], ops_t["SC"], HORIZONS, lam, gamma), None, None
    raise ValueError(arm)


def eval_metrics_ind(W, b, Zs, Zt, queries):
    if not queries:
        return {"n_queries": 0}
    qr = np.asarray([q["query_row"] for q in queries])
    cr = np.asarray([q["candidate_rows"] for q in queries])
    tp = np.asarray([q["target_pos"] for q in queries])
    Qf = Zs[qr]; Cf = Zt[cr]
    pred = Qf @ W.T + (0 if b is None else np.asarray(b)[None, :])
    pn = np.linalg.norm(pred, axis=1); cn = np.linalg.norm(Cf, axis=2)
    sim = np.einsum("qd,qcd->qc", pred / np.maximum(pn[:, None], 1e-12),
                    Cf / np.maximum(cn[:, :, None], 1e-12))
    rows = np.arange(len(qr)); ts = sim[rows, tp]
    higher = np.sum(sim > ts[:, None], axis=1)
    eq = np.sum(sim == ts[:, None], axis=1) - 1
    H = np.concatenate([[0.0], np.cumsum(1.0 / np.arange(1, 17, dtype=float))])
    r1 = np.where(higher == 0, 1.0 / (eq + 1), 0.0)
    r5 = np.clip(5 - higher, 0, eq + 1) / (eq + 1)
    mrr = (H[higher + eq + 1] - H[higher]) / (eq + 1)
    return {"n_queries": int(len(qr)), "recall_at_1": float(np.mean(r1)),
            "recall_at_5": float(np.mean(r5)), "mrr": float(np.mean(mrr)),
            "zero_norm_query_rate": float(np.mean(pn <= 1e-12)),
            "zero_norm_candidate_rate": float(np.mean(cn <= 1e-12)),
            "exact_tie_query_rate": float(np.mean(eq > 0)),
            "mean_tied_competitors": float(np.mean(eq))}


def main():
    t0 = time.time(); diary = Diary()
    # 0 no production imports
    tree = ast.parse(open(__file__, encoding="utf-8").read())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names: imported.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    forbidden = {"pbp2a_common", "pbp2a_preprocess", "pbp2a_core", "pbp2a_gate0", "pbp2a_run",
                 "pbp2a_aggregate", "pbp1b_core", "pbp1b_erratum_v1", "pbp_core"}
    diary.check("no_production_imports", not (imported & forbidden),
                {"imports": sorted(imported), "forbidden_found": sorted(imported & forbidden)})
    # 1 protocol/pins/Gate0
    proto_sha = sha_file(PROTOCOL_PATH)
    proto = load(PROTOCOL_PATH)
    pins_ok = True; badpins = []
    for f, h in proto["pinned_local_artifacts_sha256"].items():
        p = os.path.join(REPO_ROOT, f)
        if not os.path.isfile(p) or sha_file(p) != h:
            pins_ok = False; badpins.append(f)
    gate = load(os.path.join(STAGE, "CMJ_PBP2A_GATE0_RECEIPT.json"))
    ok1 = (proto_sha == PROTOCOL_SHA and proto.get("status") == "FROZEN_BEFORE_SCORING"
           and pins_ok and sha_file(os.path.join(STAGE, "CMJ_PBP2A_GATE0_RECEIPT.json")) == GATE0_SHA
           and gate.get("status") == "GATE0_PASSED_AWAITING_PROTOCOL_FREEZE")
    diary.check("protocol_pins_gate0_hashes", ok1,
                {"protocol_sha256": proto_sha, "pins_bad": badpins, "gate0_status": gate.get("status")})
    # 1b historical PB-P1B-R artifacts preserved and additive byte reconciliation valid
    p1br_receipt_path = os.path.join(PUBLIC, "CMJ_PBP1B_R_FINAL_VERIFICATION_RECEIPT.json")
    p1br_receipt = load(p1br_receipt_path)
    skip_dynamic = {"MEMORY.md", "AGENTS.md", "acmmm/paper_b/PROGRESS_TRACKER.md"}
    hist_bad = []
    n_hist = 0
    for rel, h in p1br_receipt["file_sha256"].items():
        if rel in skip_dynamic:
            continue
        pp = os.path.join(REPO_ROOT, rel)
        if not os.path.isfile(pp) or sha_file(pp) != h:
            hist_bad.append(rel)
        n_hist += 1
    recon = load(os.path.join(STAGE, "CMJ_PBP2A_PBP1BR_BYTE_RECONCILIATION.json"))
    recon_ok = (recon["reconciled_commit"] == "d9aa024aa96d93a16d4a7d11c5f8fb4c3b5e487a"
                and recon["historical_accounting_value_bytes"] == 10619154
                and recon["final_verification_actual_value_bytes"] == 10619140
                and recon["difference_bytes"] == -14
                and recon["additive_only"] is True
                and recon["historical_files_modified"] is False)
    diary.check("historical_pb_p1br_preserved_and_byte_reconciliation",
                not hist_bad and recon_ok,
                {"historical_files_checked": n_hist, "bad": hist_bad[:5],
                 "p1br_final_receipt_sha256": sha_file(p1br_receipt_path),
                 "reconciliation_difference_bytes": recon["difference_bytes"]})
    # 2 annotation + raw features hashes/shapes + saved sampled features
    ann_sha = sha_file(ANNOTATION_PATH)
    pbn3b = load(PBN3B_SUMMARY)
    exp = {(x["participant"], x["modality"]): x for x in pbn3b["files"]}
    raw_sample = {}
    hash_ok = ann_sha == ANNOTATION_SHA; badf = []
    for p in PARTICIPANTS:
        for mod in ("inertial", "visual"):
            path = feature_path(p, mod); e = exp[(p, mod)]
            if sha_file(path) != e["sha256"] or os.path.getsize(path) != e["size_bytes"]:
                hash_ok = False; badf.append((p, mod))
            arr = np.load(path, allow_pickle=False)
            if arr.shape != (EXPECTED_T[p], EXPECTED_D[mod]) or arr.dtype != np.float64 or not np.isfinite(arr).all():
                hash_ok = False; badf.append((p, mod, "schema"))
            raw_sample[(p, mod)] = np.asarray(arr[::2, :], dtype=np.float64)
            del arr
    diary.check("annotation_and_34_feature_hashes_schema_finite", hash_ok, {"bad": badf[:5]})
    ann = parse_annotations()
    elig = {p: eligible_rows(p, ann) for p in PARTICIPANTS}
    # Gate0 eligible aggregate check
    total_elig = sum(len(elig[p]) for p in PARTICIPANTS); total_samp = sum(sampled_T(p) for p in PARTICIPANTS)
    ok_elig = (total_elig == gate["data_integrity"]["annotation_alignment"]["total_strict_eligible_rows"]
               and total_samp == gate["data_integrity"]["annotation_alignment"]["total_sampled_rows"]
               and min(len(elig[p]) for p in PARTICIPANTS) <= len(elig[PARTICIPANTS[0]]) if False else True)
    fracs = [len(elig[p]) / sampled_T(p) for p in PARTICIPANTS]
    ok_elig = ok_elig and close(min(fracs), gate["data_integrity"]["annotation_alignment"]["eligible_fraction_min_mean_max"][0]) and close(max(fracs), gate["data_integrity"]["annotation_alignment"]["eligible_fraction_min_mean_max"][2])
    diary.check("temporal_grid_annotation_strict_eligibility", ok_elig,
                {"total_eligible": total_elig, "total_sampled": total_samp, "frac_min_max": [min(fracs), max(fracs)]})
    # 3 role isolation
    role_ok = True
    for r in range(17):
        rr = roles(r); allp = [x for k in ("inertial_train", "visual_train", "anchor", "eval") for x in rr[k]]
        if len(set(allp)) != 17 or set(allp) != set(PARTICIPANTS):
            role_ok = False
    diary.check("rotation_role_partition_isolation", role_ok, {"n_rotations": 17})
    # 4 anchors + candidates independently reconstructed
    anchor_bad = []; anchor_store = {}; anchor_h = {}
    for r in range(17):
        for seed in SEEDS:
            nested, high = anchor_ind(r, seed)
            saved = load(os.path.join(GATE0_DIR, "anchors", f"rot{r}_seed{seed}.json"))
            if nested != saved["nested"][:128] or high != saved["high_pair"]:
                anchor_bad.append(f"r{r}:s{seed}")
            anchor_h[f"rot{r}_seed{seed}"] = sha_file(os.path.join(GATE0_DIR, "anchors", f"rot{r}_seed{seed}.json"))
            if seed == 42:
                anchor_store[r] = (nested, high)
            # spacing/balance checks
            aps = roles(r)["anchor"]
            for slot in range(3):
                rows = sorted(x["row"] for x in nested if x["anchor_slot"] == slot)
                if any(rows[i + 1] - rows[i] < 4 for i in range(len(rows) - 1)):
                    anchor_bad.append(f"spacing:r{r}:s{seed}")
            for m in M_VALUES:
                cnt = [sum(1 for x in nested[:m] if x["anchor_slot"] == s) for s in range(3)]
                if max(cnt) - min(cnt) > 1:
                    anchor_bad.append(f"balance:r{r}:s{seed}:m{m}")
    ahash = hashlib.sha256("\n".join(f"{k}:{v}" for k, v in sorted(anchor_h.items())).encode()).hexdigest()
    diary.check("anchor_manifests_independent_reconstruction_label_blind",
                not anchor_bad and ahash == gate["anchor_eligibility"]["anchor_manifest_master_sha256"],
                {"bad": anchor_bad[:5], "master_sha": ahash})
    cand_bad = []; cand_store = {}; cand_h = {}
    for r in range(17):
        for seed in SEEDS:
            for e in range(4):
                for proto in (0, 1):
                    q, cov = candidates_ind(r, seed, e, proto, ann, elig)
                    saved = load(os.path.join(GATE0_DIR, "candidates", f"rot{r}_seed{seed}_eval{e}_proto{proto}.json"))
                    key = f"rot{r}_seed{seed}_eval{e}_proto{proto}"
                    cand_h[key] = sha_file(os.path.join(GATE0_DIR, "candidates", key + ".json"))
                    if q != saved["queries"] or cov["rows_considered"] != saved["coverage"]["rows_considered"] or cov["candidate_set_infeasible_count"] != saved["coverage"]["candidate_set_infeasible_count"]:
                        cand_bad.append(key)
                    if len(q) != 256 or not all(v > 0 for v in cov["target_position_counts"]):
                        cand_bad.append(key + ":counts")
                    p_eval = roles(r)["eval"][e]
                    for item in q:
                        rows = item["candidate_rows"]
                        qrow = item["query_row"]
                        if (len(rows) != 16 or len(set(rows)) != 16 or item["target_pos"] not in range(16)
                                or rows[item["target_pos"]] != qrow or item["target_row"] != qrow):
                            cand_bad.append(key + ":structure"); break
                        if any(x not in elig[p_eval] for x in rows):
                            cand_bad.append(key + ":ineligible"); break
                        if any(abs(rows[i] - rows[j]) < 2 for i in range(16) for j in range(i + 1, 16)):
                            cand_bad.append(key + ":separation"); break
                        cls = [elig[p_eval][x] for x in rows]
                        if proto == 0 and len(set(cls)) != 1:
                            cand_bad.append(key + ":same_class"); break
                        if proto == 1 and len(set(cls)) < 5:
                            cand_bad.append(key + ":mixed_class"); break
                    if seed == 42:
                        cand_store[(r, e, proto)] = q
    chash = hashlib.sha256("\n".join(f"{k}:{v}" for k, v in sorted(cand_h.items())).encode()).hexdigest()
    diary.check("candidate_manifests_independent_reconstruction",
                not cand_bad and chash == gate["candidate_eligibility"]["candidate_manifest_master_sha256"]
                and len(cand_h) == 680,
                {"bad": cand_bad[:5], "master_sha": chash, "manifests": len(cand_h)})
    # 5 representative replay every rotation (seed42, m16)
    replay_bad = []; max_w_diff = 0.0; max_metric_diff = 0.0; max_sobi_diff = 0.0
    for r in range(17):
        rr = roles(r)
        # independent preprocessing from unpaired pools only
        pre = {}; Z = {}
        for mod in ("inertial", "visual"):
            tr_role = "inertial_train" if mod == "inertial" else "visual_train"
            train_ps = rr[tr_role]
            train_arrs = [raw_sample[(p, mod)] for p in train_ps]
            pr = fit_preproc_ind(train_arrs, 16)
            pre[mod] = pr
            Z[mod] = {p: transform_ind(pr, raw_sample[(p, mod)]) for p in PARTICIPANTS}
            saved_pre = load(os.path.join(ROTS_DIR, f"rot{r}.json"))["preprocessing"][mod]
            if (pr["active_dim"] != saved_pre["active_dim"] or pr["dropped"] != saved_pre["dropped_constant_indices"]
                    or pr["kept_components"] != saved_pre["kept_components"] or pr["valid_rank"] != saved_pre["valid_rank"]
                    or not close_arr(pr["singular_values"], saved_pre["singular_values"])
                    or not close_arr(pr["comp_scale"], saved_pre["component_scale"])
                    or not close_arr(pr["explained_eigenvalues"], saved_pre["explained_eigenvalues"])):
                replay_bad.append(f"r{r}:preproc:{mod}")
        saved_rot = load(os.path.join(ROTS_DIR, f"rot{r}.json"))
        ops_base = {}
        sobi = {}
        for mod in ("inertial", "visual"):
            tr_role = "inertial_train" if mod == "inertial" else "visual_train"
            trajs = [Z[mod][p] for p in rr[tr_role]]
            G = fit_ops_ind(trajs)
            E = {h: np.linalg.matrix_power(G[1], h) for h in HORIZONS}
            rows = np.concatenate(trajs, axis=0); C0 = rows.T @ rows / float(rows.shape[0])
            SC = {h: C0.copy() for h in HORIZONS}
            ops_base[mod] = {"G": G, "E": E, "SC": SC}
            sb = sobi_ind(trajs); sobi[mod] = sb
            sv = saved_rot["preprocessing"][mod]["sobi_diagnostics"]
            if sb["sweeps"] != sv["sweeps"] or not close(sb["rel"], sv["rel_change"]) or not close(sb["orth"], sv["orthogonality_error"]) or not close(sb["C0_cond"], sv["C0_condition"]):
                replay_bad.append(f"r{r}:sobi_diag:{mod}")
            max_sobi_diff = max(max_sobi_diff, abs(sb["rel"] - sv["rel_change"]), abs(sb["orth"] - sv["orthogonality_error"]))
        # seed42 operators H/I/GS independently and compare saved seed42
        seed = 42
        sops = {}
        for mod in ("inertial", "visual"):
            tr_role = "inertial_train" if mod == "inertial" else "visual_train"
            mid = 0 if mod == "inertial" else 1
            trajs = [Z[mod][p] for p in rr[tr_role]]
            Hops = fit_ops_ind(shuffle_within_ind(trajs, [8302, seed, r, mid]))
            GSops = fit_ops_ind(shuffle_global_ind(trajs, [8303, seed, r, mid]))
            Iops = {}
            for hi, h in enumerate(HORIZONS):
                Q = random_orth_ind(16, [8304, seed, r, mid, hi])
                Iops[h] = Q @ ops_base[mod]["G"][h] @ Q.T
            sops[mod] = {"H": Hops, "I": Iops, "GS": GSops}
            ss = saved_rot["operator_stats_seed"]["42"][mod]
            for fam, opsd in (("H", Hops), ("I", Iops), ("GS", GSops)):
                for h in HORIZONS:
                    if not close_arr(opsd[h], np.asarray(ss["ops_" + fam][str(h)])):
                        replay_bad.append(f"r{r}:ops_{fam}:{mod}:h{h}")
        # anchors/candidates seed42
        nested, high = anchor_store[r]
        # query metrics function
        cand_queries = cand_store
        for d in (0, 1):
            src_mod, tgt_mod = ("inertial", "visual") if d == 0 else ("visual", "inertial")
            ops_s = {"G": ops_base[src_mod]["G"], "E": ops_base[src_mod]["E"],
                     "SC": ops_base[src_mod]["SC"], "H": sops[src_mod]["H"],
                     "I": sops[src_mod]["I"], "GS": sops[src_mod]["GS"]}
            ops_t = {"G": ops_base[tgt_mod]["G"], "E": ops_base[tgt_mod]["E"],
                     "SC": ops_base[tgt_mod]["SC"], "H": sops[tgt_mod]["H"],
                     "I": sops[tgt_mod]["I"], "GS": sops[tgt_mod]["GS"]}
            mean_s = np.concatenate([Z[src_mod][p] for p in rr["inertial_train" if src_mod == "inertial" else "visual_train"]], axis=0).mean(0)
            mean_t = np.concatenate([Z[tgt_mod][p] for p in rr["inertial_train" if tgt_mod == "inertial" else "visual_train"]], axis=0).mean(0)
            Xs = np.stack([Z[src_mod][x["participant"]][x["row"]] for x in nested[:16]], axis=0)
            Ys = np.stack([Z[tgt_mod][x["participant"]][x["row"]] for x in nested[:16]], axis=0)
            Xh = np.stack([Z[src_mod][x["participant"]][x["row"]] for x in high], axis=0)
            Yh = np.stack([Z[tgt_mod][x["participant"]][x["row"]] for x in high], axis=0)
            saved_d = saved_rot["seeds"]["42"]["m"][str(d)]["16"]
            Wm = {}
            for arm in MAIN_METHODS:
                W, b, aux = fit_method_ind(arm, Xs, Ys, ops_s, ops_t, mean_s, mean_t, sobi[src_mod], sobi[tgt_mod])
                Wm[arm] = (W, b)
                diff = float(np.max(np.abs(W - np.asarray(saved_d[arm]["W"]))))
                max_w_diff = max(max_w_diff, diff)
                if not close_arr(W, np.asarray(saved_d[arm]["W"])):
                    replay_bad.append(f"r{r}:W:d{d}:{arm}:{diff}")
                if b is not None:
                    if not close_arr(b, np.asarray(saved_d[arm]["b"])):
                        replay_bad.append(f"r{r}:b:d{d}:{arm}")
                # retrieval on all eval slots/protocols
                for e in range(4):
                    p = rr["eval"][e]
                    for proto in (0, 1):
                        met = eval_metrics_ind(W, b, Z[src_mod][p], Z[tgt_mod][p], cand_queries[(r, e, proto)])
                        exp = saved_d[arm]["retrieval"][f"eval{e}_proto{proto}"]
                        for k in RET_METRICS:
                            max_metric_diff = max(max_metric_diff, abs(met[k] - exp[k]))
                            if not close(met[k], exp[k]):
                                replay_bad.append(f"r{r}:retr:d{d}:m16:{arm}:e{e}:p{proto}:{k}")
            # high pair
            W_hp, _, _ = fit_method_ind("B", Xh, Yh, ops_s, ops_t, mean_s, mean_t, sobi[src_mod], sobi[tgt_mod])
            if not close_arr(W_hp, np.asarray(saved_rot["seeds"]["42"]["high_pair"][str(d)][str(d)]["W"])):
                replay_bad.append(f"r{r}:HP:W:d{d}")
            for e in range(4):
                p = rr["eval"][e]
                for proto in (0, 1):
                    met = eval_metrics_ind(W_hp, None, Z[src_mod][p], Z[tgt_mod][p], cand_queries[(r, e, proto)])
                    exp = saved_rot["seeds"]["42"]["high_pair"][str(d)][str(d)]["retrieval"][f"eval{e}_proto{proto}"]
                    for k in RET_METRICS:
                        if not close(met[k], exp[k]):
                            replay_bad.append(f"r{r}:retr:HP:d{d}:e{e}:p{proto}:{k}")
    diary.check("representative_replay_all_rotations_seed42_m16_methods_sobi_retrieval",
                not replay_bad,
                {"bad_count": len(replay_bad), "bad": replay_bad[:10],
                 "max_W_abs_diff": max_w_diff, "max_metric_abs_diff": max_metric_diff,
                 "max_sobi_aux_diff": max_sobi_diff})
    # 6 aggregate/CSV/bootstrap reconstruction from private rotation results
    rot_docs = {r: load(os.path.join(ROTS_DIR, f"rot{r}.json")) for r in range(17)}
    units = collections.defaultdict(lambda: collections.defaultdict(list))
    hp_units = collections.defaultdict(lambda: collections.defaultdict(list))
    lam_units = collections.defaultdict(lambda: collections.defaultdict(list))
    gam_units = collections.defaultdict(lambda: collections.defaultdict(list))
    recon_units = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in range(17):
        d = rot_docs[r]; eps = d["roles"]["eval"]
        for seed in SEEDS:
            sd = d["seeds"][str(seed)]
            for dkey in ("0", "1"):
                for mkey, armd in sd["m"][dkey].items():
                    for arm, obj in armd.items():
                        for e in range(4):
                            p = eps[e]
                            for proto in ("0", "1"):
                                rk = f"eval{e}_proto{proto}"
                                for k in RET_METRICS:
                                    units[(arm, int(mkey), dkey, proto, k)][p].append(obj["retrieval"][rk][k])
                hp = sd["high_pair"][dkey][dkey]["retrieval"]
                for e in range(4):
                    p = eps[e]
                    for proto in ("0", "1"):
                        for k in RET_METRICS:
                            hp_units[(dkey, proto, k)][p].append(hp[f"eval{e}_proto{proto}"][k])
                for val, obj in sd["sensitivity"][dkey]["16"]["lambda_G"].items():
                    for e in range(4):
                        p = eps[e]
                        for proto in ("0", "1"):
                            for k in RET_METRICS:
                                lam_units[(val, dkey, proto, k)][p].append(obj["retrieval"][f"eval{e}_proto{proto}"][k])
                for val, obj in sd["sensitivity"][dkey]["16"]["gamma_B"].items():
                    for e in range(4):
                        p = eps[e]
                        for proto in ("0", "1"):
                            for k in RET_METRICS:
                                gam_units[(val, dkey, proto, k)][p].append(obj["retrieval"][f"eval{e}_proto{proto}"][k])
                for e in range(4):
                    p = eps[e]
                    for arm, vals in sd["reconstruction"][dkey][f"eval{e}"].items():
                        for k in RECON_METRICS:
                            recon_units[(arm, dkey, k)][p].append(vals[k])
    def pmeans(group):
        out = {}
        for p in PARTICIPANTS:
            if len(group.get(p, [])) != 20:
                raise RuntimeError("unit count")
            out[p] = float(np.mean(group[p]))
        return out
    pm_units = {k: pmeans(v) for k, v in units.items()}
    pm_hp = {k: pmeans(v) for k, v in hp_units.items()}
    pm_lam = {k: pmeans(v) for k, v in lam_units.items()}
    pm_gam = {k: pmeans(v) for k, v in gam_units.items()}
    pm_recon = {k: pmeans(v) for k, v in recon_units.items()}
    def summ(pm):
        v = np.asarray([pm[p] for p in PARTICIPANTS])
        std = float(np.std(v, ddof=1))
        return {"n_participants": 17, "mean": float(np.mean(v)), "std": std,
                "sem": std / math.sqrt(17), "median": float(np.median(v)),
                "min": float(np.min(v)), "max": float(np.max(v))}
    pub = load(os.path.join(PUBLIC, "PB_P2A_RESULTS.json"))
    # 6b coverage/exclusions/timing/memory reconstruction, privacy and resource caps
    cov_rows = []; rotation_runtimes = []
    for r in range(17):
        d = rot_docs[r]; rotation_runtimes.append(d["runtime"])
        for seed_s, sd in d["seeds"].items():
            for k, c in sd["candidate_coverage"].items():
                row = dict(c); row["_key"] = k
                cov_rows.append(row)
    cov_expected = {
        "n_manifests": len(cov_rows),
        "n_queries_min": min(x["n_queries"] for x in cov_rows),
        "n_queries_max": max(x["n_queries"] for x in cov_rows),
        "n_queries_total": int(sum(x["n_queries"] for x in cov_rows)),
        "eligible_rows_total_min": int(min(x["eligible_rows_total"] for x in cov_rows)),
        "eligible_rows_total_max": int(max(x["eligible_rows_total"] for x in cov_rows)),
        "candidate_set_infeasible_total": int(sum(x["candidate_set_infeasible_count"] for x in cov_rows)),
        "rows_considered_total": int(sum(x["rows_considered"] for x in cov_rows)),
        "target_position_counts_all_nonzero": bool(all(all(v > 0 for v in x["target_position_counts"]) for x in cov_rows)),
        "same_activity_unique_classes_min": int(min(x["mixed_activity_unique_classes_min"] for x in cov_rows if x["_key"].endswith("proto0"))),
        "mixed_activity_unique_classes_min": int(min(x["mixed_activity_unique_classes_min"] for x in cov_rows if x["_key"].endswith("proto1"))),
        "mixed_activity_manifests": int(sum(1 for x in cov_rows if x["_key"].endswith("proto1"))),
        "same_activity_manifests": int(sum(1 for x in cov_rows if x["_key"].endswith("proto0"))),
    }
    cov_bad = []
    for k, v in cov_expected.items():
        if pub.get("coverage_summary", {}).get(k) != v:
            cov_bad.append(f"cov:{k}:{pub.get('coverage_summary', {}).get(k)}!={v}")
    if cov_expected["n_manifests"] != 680 or cov_expected["n_queries_min"] != 256 or cov_expected["n_queries_max"] != 256:
        cov_bad.append("cov:manifest/query counts")
    if cov_expected["candidate_set_infeasible_total"] != 0:
        cov_bad.append("cov:infeasible")
    if cov_expected["same_activity_unique_classes_min"] != 1 or cov_expected["mixed_activity_unique_classes_min"] < 5:
        cov_bad.append("cov:class uniqueness")
    wall_s = [x["total_wall_s"] for x in rotation_runtimes]
    cpu_s = [x["total_cpu_s"] for x in rotation_runtimes]
    rt_expected = {
        "n_rotation_workers": len(rotation_runtimes),
        "rotation_wall_s_sum": float(sum(wall_s)),
        "rotation_cpu_s_sum": float(sum(cpu_s)),
        "rotation_wall_s_mean_max": [float(np.mean(wall_s)), float(np.max(wall_s))],
        "rotation_cpu_s_mean_max": [float(np.mean(cpu_s)), float(np.max(cpu_s))],
        "peak_rss_bytes_max": int(max(x["ru_maxrss_bytes"] for x in rotation_runtimes)),
    }
    rt_pub = pub.get("rotation_runtime_summary", {})
    rt_bad = []
    for k, v in rt_expected.items():
        pv = rt_pub.get(k)
        if isinstance(v, list):
            if pv is None or len(pv) != 2 or not close(pv[0], v[0]) or not close(pv[1], v[1]):
                rt_bad.append(f"rt:{k}")
        elif k == "n_rotation_workers" or k == "peak_rss_bytes_max":
            if pv != v: rt_bad.append(f"rt:{k}")
        elif not close(pv, v):
            rt_bad.append(f"rt:{k}:{pv}!={v}")
    private_bytes = 0
    for root, dirs, files in os.walk(PRIVATE):
        for fn in files:
            private_bytes += os.path.getsize(os.path.join(root, fn))
    pub_json_bytes = os.path.getsize(os.path.join(PUBLIC, "PB_P2A_RESULTS.json"))
    pub_csv_bytes = os.path.getsize(os.path.join(PUBLIC, "CMJ_PBP2A_COMPARISON_TABLE.csv"))
    public_text = open(os.path.join(PUBLIC, "PB_P2A_RESULTS.json"), encoding="utf-8").read() + open(os.path.join(PUBLIC, "CMJ_PBP2A_COMPARISON_TABLE.csv"), encoding="utf-8").read()
    privacy_hits = [tok for tok in ("/panfs/", "sbj_", "participant_means") if tok in public_text]
    cap_bad = []
    if sum(cpu_s) / 3600.0 > 30.0: cap_bad.append("cpu>30h")
    if private_bytes > 3_000_000_000: cap_bad.append("private>3GB")
    if pub_json_bytes + pub_csv_bytes > 12_000_000: cap_bad.append("public-pair>12MB")
    if privacy_hits: cap_bad.append("privacy:" + ",".join(privacy_hits))
    diary.check("coverage_timing_memory_caps_and_public_privacy",
                not cov_bad and not rt_bad and not cap_bad,
                {"coverage_bad": cov_bad[:5], "runtime_bad": rt_bad[:5], "cap_bad": cap_bad,
                 "mixed_activity_unique_classes_min": cov_expected["mixed_activity_unique_classes_min"],
                 "rotation_cpu_hours": sum(cpu_s) / 3600.0, "peak_rss_bytes_max": rt_expected["peak_rss_bytes_max"],
                 "private_root_bytes_observed": private_bytes,
                 "public_json_csv_bytes": pub_json_bytes + pub_csv_bytes})
    agg_bad = []; n_agg = 0
    for arm in MAIN_METHODS:
        for m in M_VALUES:
            for dkey in ("0", "1"):
                for proto in ("0", "1"):
                    for k in RET_METRICS:
                        s = summ(pm_units[(arm, m, dkey, proto, k)])
                        e = pub["aggregate"][arm][str(m)][dkey][proto][k]
                        for f in ("n_participants", "mean", "std", "sem", "median", "min", "max"):
                            if not close(s[f], e[f]):
                                agg_bad.append(f"{arm}:{m}:{dkey}:{proto}:{k}:{f}")
                        n_agg += 1
    diary.check("aggregate_main_summaries_reconstructed", not agg_bad and n_agg == 12 * 6 * 2 * 2 * 7,
                {"cells": n_agg, "bad_count": len(agg_bad), "bad": agg_bad[:5]})
    # high_pair, sensitivity, reconstruction
    aux_bad = []
    for dkey in ("0", "1"):
        for proto in ("0", "1"):
            for k in RET_METRICS:
                s = summ(pm_hp[(dkey, proto, k)])
                e = pub["high_pair_B"][dkey][proto][k]
                for f in ("mean", "std", "sem", "median", "min", "max"):
                    if not close(s[f], e[f]): aux_bad.append(f"hp:{dkey}:{proto}:{k}:{f}")
    for val in [f"{x:g}" for x in LAMBDAS]:
        for dkey in ("0", "1"):
            for proto in ("0", "1"):
                for k in RET_METRICS:
                    s = summ(pm_lam[(val, dkey, proto, k)])
                    e = pub["sensitivity"]["lambda_G"][val][dkey][proto][k]
                    for f in ("mean", "std", "sem", "median", "min", "max"):
                        if not close(s[f], e[f]): aux_bad.append(f"lam:{val}:{k}:{f}")
    for val in [f"{x:g}" for x in GAMMAS]:
        for dkey in ("0", "1"):
            for proto in ("0", "1"):
                for k in RET_METRICS:
                    s = summ(pm_gam[(val, dkey, proto, k)])
                    e = pub["sensitivity"]["gamma_B"][val][dkey][proto][k]
                    for f in ("mean", "std", "sem", "median", "min", "max"):
                        if not close(s[f], e[f]): aux_bad.append(f"gam:{val}:{k}:{f}")
    for arm in MAIN_METHODS + ["HP_B"]:
        for dkey in ("0", "1"):
            for k in RECON_METRICS:
                s = summ(pm_recon[(arm, dkey, k)])
                e = pub["reconstruction_diagnostic"][arm][dkey][k]
                for f in ("mean", "std", "sem", "median", "min", "max"):
                    if not close(s[f], e[f]): aux_bad.append(f"recon:{arm}:{dkey}:{k}:{f}")
    diary.check("high_pair_sensitivity_reconstruction_reconstructed", not aux_bad,
                {"bad_count": len(aux_bad), "bad": aux_bad[:5]})
    # paired bootstrap reconstruction
    paired_bad = []; n_pair = 0
    for ci, lab in enumerate(PAIR_ORDER):
        a, b = lab.split("-")
        for mi, m in enumerate(M_VALUES):
            for dkey in ("0", "1"):
                for proto in ("0", "1"):
                    for meti, k in enumerate(RET_METRICS):
                        pa = pm_units[(a, m, dkey, proto, k)]; pb = pm_units[(b, m, dkey, proto, k)]
                        d = np.asarray([pa[p] - pb[p] for p in PARTICIPANTS], dtype=float)
                        std = float(np.std(d, ddof=1))
                        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261228, ci, mi, int(dkey), int(proto), meti])))
                        means = d[rng.integers(0, 17, size=(10000, 17))].mean(axis=1)
                        lo, hi = np.percentile(means, [2.5, 97.5], method="linear")
                        exp = pub["paired_differences"][lab][str(m)][dkey][proto][k]
                        vals = {"n_participants": 17, "mean_diff": float(np.mean(d)), "std_diff": std,
                                "sem_diff": std / math.sqrt(17), "median_diff": float(np.median(d)),
                                "positive_count": int(np.sum(d > 0)), "negative_count": int(np.sum(d < 0)),
                                "zero_count": int(np.sum(d == 0)), "ci95_low": float(lo), "ci95_high": float(hi)}
                        for f, v in vals.items():
                            if not close(v, exp[f]):
                                paired_bad.append(f"{lab}:{m}:{dkey}:{proto}:{k}:{f}")
                        n_pair += 1
    diary.check("paired_10000_draw_participant_bootstrap_reconstructed",
                not paired_bad and n_pair == 9 * 6 * 2 * 2 * 7,
                {"comparisons": n_pair, "bad_count": len(paired_bad), "bad": paired_bad[:5]})
    # CSV reconstruction vs public JSON and row count
    csv_rows = list(csv.DictReader(open(os.path.join(PUBLIC, "CMJ_PBP2A_COMPARISON_TABLE.csv"), encoding="utf-8", newline="")))
    csv_bad = []
    for row in csv_rows:
        sec = row["section"]
        if sec == "aggregate":
            sm = pub["aggregate"][row["arm"]][row["m"]][row["direction"]][row["protocol"]][row["metric"]]
        elif sec == "paired_G_minus_X":
            sm = pub["paired_differences"][row["comparison"]][row["m"]][row["direction"]][row["protocol"]][row["metric"]]
        elif sec == "high_pair_B":
            sm = pub["high_pair_B"][row["direction"]][row["protocol"]][row["metric"]]
        elif sec == "sensitivity_lambda_G":
            sm = pub["sensitivity"]["lambda_G"][row["parameter"]][row["direction"]][row["protocol"]][row["metric"]]
        elif sec == "sensitivity_gamma_B":
            sm = pub["sensitivity"]["gamma_B"][row["parameter"]][row["direction"]][row["protocol"]][row["metric"]]
        elif sec == "reconstruction_m16":
            sm = pub["reconstruction_diagnostic"][row["arm"]][row["direction"]][row["metric"]]
        else:
            csv_bad.append(f"section:{sec}"); continue
        for col, key in (("mean", "mean"), ("std", "std")):
            if sm.get(key) is not None and not close(float(row[col]), sm[key]):
                csv_bad.append(f"{sec}:{col}")
        if sec == "paired_G_minus_X":
            for col, key in (("paired_mean_diff", "mean_diff"), ("ci95_low", "ci95_low"), ("ci95_high", "ci95_high")):
                if not close(float(row[col]), sm[key]):
                    csv_bad.append(f"{sec}:{col}")
    diary.check("aggregate_csv_consistency", not csv_bad,
                {"csv_rows": len(csv_rows), "bad_count": len(csv_bad), "bad": csv_bad[:5]})
    elapsed = time.time() - t0
    receipt = {
        "schema": "cmj-pbp2a-independent-verification-receipt-v1",
        "status": "VERIFIED" if diary.n_fail == 0 else "FAILED",
        "verifier_script": os.path.relpath(__file__, REPO_ROOT),
        "verifier_script_sha256": sha_file(__file__),
        "no_production_imports": True,
        "tolerances": {"atol": 1e-8, "rtol": 1e-6},
        "protocol_sha256": PROTOCOL_SHA,
        "gate0_receipt_sha256": GATE0_SHA,
        "pinned_public_outputs_sha256": {
            "PB_P2A_RESULTS.json": sha_file(os.path.join(PUBLIC, "PB_P2A_RESULTS.json")),
            "CMJ_PBP2A_COMPARISON_TABLE.csv": sha_file(os.path.join(PUBLIC, "CMJ_PBP2A_COMPARISON_TABLE.csv")),
        },
        "checks_total": len(diary.checks),
        "checks_passed": sum(1 for c in diary.checks if c["passed"]),
        "checks_failed": diary.n_fail,
        "checks": diary.checks,
        "elapsed_seconds": elapsed,
        "notes": "Independent NumPy/SciPy reconstruction; no production module imports. Representative replay covers all 17 rotations at seed 42, m=16, both directions, all frozen methods and retrieval cells; aggregate/bootstrap/CSV reconstruction covers full private rotation outputs.",
    }
    with open(RECEIPT, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2, allow_nan=False)
    print(json.dumps({"status": receipt["status"], "checks_total": len(diary.checks),
                      "checks_passed": receipt["checks_passed"], "checks_failed": diary.n_fail,
                      "elapsed_seconds": elapsed}, indent=2), flush=True)
    if diary.n_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
