#!/usr/bin/env python3
"""PB-R1B independent verifier (standalone; no production pbr1a/pbr1b imports).

Stages 1-5 can run independently and write per-task verification receipts.
Tolerances: discrete/int/bool/predictions exact; float64 atol=1e-8, rtol=1e-6.
"""
from __future__ import annotations

import argparse
import ast
import collections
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
STAGE_PUBLIC = os.path.join(PUBLIC, "pbr1b")
STAGE_1A = os.path.join(PUBLIC, "pbr1a")
PAPER_B_PRIVATE = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
PBN3A = os.path.join(PAPER_B_PRIVATE, "pbn3a")
PBN3B = os.path.join(PAPER_B_PRIVATE, "pbn3b")
PRIV_1A = os.path.join(PAPER_B_PRIVATE, "pbr1a")
PRIV_1B = os.path.join(PAPER_B_PRIVATE, "pbr1b")
PROTO_PATH = os.path.join(STAGE_PUBLIC, "CMJ_PBR1B_PROTOCOL_FROZEN.json")
PROTO_1A_PATH = os.path.join(STAGE_1A, "CMJ_PBR1A_PROTOCOL_FROZEN.json")
RESULTS_1B = os.path.join(PUBLIC, "PB_R1B_RESULTS.json")
CSV_1B = os.path.join(PUBLIC, "CMJ_PBR1B_COMPARISON_TABLE.csv")
RESULTS_1A = os.path.join(PUBLIC, "PB_R1A_RESULTS.json")
ANNOTATION = os.path.join(PBN3A, "annotations", "60fps", "wear_split_1.json")
ANNOTATION_SHA = "83aac59f8a86d863ccd4dc23867bed59c9f6d2f97cb030937bcd33537ad8f793"
TASK1_AUDIT = os.path.join(STAGE_PUBLIC, "CMJ_PBR1B_TASK1_AUDIT.json")
TOL_ATOL = 1e-8
TOL_RTOL = 1e-6
PBR1A_PROTOCOL_SHA = "97adb0d547cc42cdc06979514bb841ca5f5f11445155e3e4ea0c6f4124b91dbb"

PARTICIPANTS = [f"sbj_{i}" for i in range(1, 18)]
SEEDS = [42, 1027, 3407, 67, 666]
ROLE_POSITIONS = {
    "imu_only": [1, 2, 3, 4, 5], "video_labeled": [6, 7, 8, 9, 10],
    "paired_anchor": [11, 12, 13], "eval": [14, 15, 16, 17],
}
ROLE_ORDER = ("imu_only", "video_labeled", "paired_anchor", "eval")
EXPECTED_T = {
    "sbj_1": 5554, "sbj_2": 7126, "sbj_3": 8340, "sbj_4": 6381, "sbj_5": 4299,
    "sbj_6": 5005, "sbj_7": 5704, "sbj_8": 4988, "sbj_9": 4330, "sbj_10": 7968,
    "sbj_11": 4442, "sbj_12": 6538, "sbj_13": 7954, "sbj_14": 6400, "sbj_15": 5204,
    "sbj_16": 7018, "sbj_17": 6180,
}
EXPECTED_D = {"inertial": 600, "visual": 2048}
NUM_CLASSES = 19
LABELS_ALL = list(range(NUM_CLASSES))
LABELS_FG = list(range(1, NUM_CLASSES))
BLOCK_ROWS = 10
BLOCK_SECONDS = 10
BUDGET_ORDER = ["1m", "3m", "10m", "30m"]
LEARNING_BUDGETS = ["1m", "3m", "10m", "30m"]
STRATEGIES = ["contiguous", "uniform", "random"]
LEARNING_CELL_ORDER = ["all_pair"] + [f"{b}_{s}" for b in LEARNING_BUDGETS for s in STRATEGIES]
DIM_LABELS = ["pca8", "pca16", "pca32", "pca64", "pca128", "native"]
DIM_VALUES = {"pca8": 8, "pca16": 16, "pca32": 32, "pca64": 64, "pca128": 128, "native": None}
TEMPERATURES = [1, 2, 4]
SENS_BUDGETS = ["3m", "10m"]
SELECTION_METHODS = ["kcenter_imu", "doptimal_imu"]
SELECTION_BUDGETS = ["3m", "10m"]
SELECTION_METHODS_ALL = ["uniform", "kcenter_imu", "doptimal_imu"]
BLOCKS_PER_ANCHOR = {"1m": 2, "3m": 6, "10m": 20, "30m": 60}
BOOT_METRICS = ["macro_f1", "balanced_accuracy", "foreground_macro_f1"]
BOOT_METRIC_INDEX = {"macro_f1": 1, "balanced_accuracy": 2, "foreground_macro_f1": 3}
BOOTSTRAP_RNG_BASE = 20261229
CORE_METRICS = ["macro_f1", "balanced_accuracy", "foreground_macro_f1", "accuracy"]
DOPT_LAMBDA = 1.0
SHUFFLE_RNG_BASE = 2028

CHECKS = []
MAX_ERRORS = {}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def rng_for(key):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(x) for x in key])))


def check(name, cond, detail=""):
    ok = bool(cond)
    CHECKS.append({"name": name, "passed": ok, "detail": str(detail)[:1200]})
    print(("PASS " if ok else "FAIL ") + name + (" :: " + str(detail)[:240] if detail else ""), flush=True)
    return ok


def update_err(name, err):
    MAX_ERRORS[name] = max(float(MAX_ERRORS.get(name, 0.0)), float(err))


def close_array(a, b, name, atol=TOL_ATOL, rtol=TOL_RTOL, require_exact=False):
    a = np.asarray(a); b = np.asarray(b)
    if a.shape != b.shape:
        return False, float("inf")
    if require_exact:
        diff = np.abs(a.astype(np.int64) - b.astype(np.int64))
        err = float(np.max(diff)) if diff.size else 0.0
        update_err(name, err)
        return bool(np.array_equal(a, b)), err
    af = a.astype(np.float64); bf = b.astype(np.float64)
    diff = np.abs(af - bf)
    err = float(np.max(diff)) if diff.size else 0.0
    tol = atol + rtol * np.abs(bf)
    update_err(name, err)
    return bool(np.all(diff <= tol)), err


def close_num(a, b, name, atol=TOL_ATOL, rtol=TOL_RTOL):
    err = abs(float(a) - float(b))
    update_err(name, err)
    return bool(err <= atol + rtol * abs(float(b))), err


def rotation_roles(r):
    return {role: [PARTICIPANTS[(p - 1 + int(r)) % 17] for p in ROLE_POSITIONS[role]] for role in ROLE_ORDER}


def feature_path(p, mod):
    n = int(p.split("_")[1])
    if n in (1, 2):
        base = os.path.join(PBN3A, "processed")
        sub = ("inertial_features/50hz/60_frames_30_stride" if mod == "inertial"
               else "i3d_features/60fps/60_frames_30_stride")
    else:
        base = os.path.join(PBN3B, "features")
        sub = ("inertial/50hz/60_frames_30_stride" if mod == "inertial"
               else "i3d/60fps/60_frames_30_stride")
    return os.path.join(base, sub, f"{p}.npy")


def load_labels():
    if sha256_file(ANNOTATION) != ANNOTATION_SHA:
        raise RuntimeError("annotation SHA mismatch")
    raw = load_json(ANNOTATION)
    label_dict = {str(k): int(v) for k, v in raw["label_dict"].items()}
    out = {}
    for p in PARTICIPANTS:
        ints = []
        for a in raw["database"][p]["annotations"]:
            s, t = float(a["segment"][0]), float(a["segment"][1])
            ints.append((s, t, label_dict[str(a["label"])] + 1))
        Ts = (EXPECTED_T[p] + 1) // 2
        labs = np.zeros(Ts, dtype=np.int64)
        for j in range(Ts):
            mid = j + 0.5
            for s, t, c in ints:
                if s <= mid < t:
                    labs[j] = c
                    break
        out[p] = labs
    return out


def metrics_indep(y_true, y_pred):
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS_ALL, average=None, zero_division=0
    )
    return {
        "macro_f1": float(np.mean(f1)),
        "foreground_macro_f1": float(np.mean(f1[LABELS_FG])),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "accuracy": float(np.mean(y_true == y_pred)),
        "per_class": {str(c): {"precision": float(p[c]), "recall": float(r[c]),
                               "f1": float(f1[c]), "support": int(sup[c])} for c in LABELS_ALL},
        "n_samples": int(len(y_true)),
    }


def bootstrap(a, b, key):
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    diff = a - b
    rng = rng_for(key)
    idx = rng.integers(0, 17, size=(10000, 17))
    draws = diff[idx].mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975], method="linear")
    return {"diff_mean": float(diff.mean()), "ci95_low": float(lo), "ci95_high": float(hi),
            "positive": int(np.sum(diff > 0)), "negative": int(np.sum(diff < 0)),
            "zero": int(np.sum(diff == 0)), "draws": 10000}


# ---------------- independent preprocessing/features ----------------
def fit_preprocess_indep(pool_arrays, pca_dim=16):
    D = pool_arrays[0].shape[1]
    N = sum(a.shape[0] for a in pool_arrays)
    s1 = np.zeros(D); s2 = np.zeros(D)
    for a in pool_arrays:
        a = np.asarray(a, dtype=np.float64)
        s1 += np.sum(a, axis=0); s2 += np.sum(a * a, axis=0)
    mean = s1 / N
    var = np.maximum(s2 / N - mean * mean, 0.0)
    scale = np.sqrt(var)
    active = np.flatnonzero(scale > 1e-12)
    scale_out = scale.copy(); scale_out[scale <= 1e-12] = 1.0
    G = np.zeros((len(active), len(active)), dtype=np.float64)
    for a in pool_arrays:
        X = (np.asarray(a, dtype=np.float64)[:, active] - mean[active]) / scale_out[active]
        G += X.T @ X
    G /= N
    ev, V = np.linalg.eigh(0.5 * (G + G.T))
    order = np.argsort(ev)[::-1]
    ev = np.maximum(ev[order], 0.0); V = V[:, order]
    svals = np.sqrt(ev)
    smax = float(svals[0]) if svals.size else 0.0
    rtol = max(N, len(active)) * np.finfo(np.float64).eps * smax
    valid = int(np.count_nonzero(svals > rtol)) if smax > 0 else 0
    keep = min(int(pca_dim), valid, len(active))
    comps = np.zeros((D, int(pca_dim)), dtype=np.float64)
    cmean = np.zeros(int(pca_dim)); cscale = np.ones(int(pca_dim)); svo = np.zeros(int(pca_dim))
    for j in range(keep):
        v = V[:, j].copy()
        idx = int(np.argmax(np.abs(v)))
        if v[idx] < 0:
            v = -v
        comps[active, j] = v
        svo[j] = svals[j]
    pm = np.zeros(int(pca_dim)); ps = np.zeros(int(pca_dim))
    for a in pool_arrays:
        X = (np.asarray(a, dtype=np.float64) - mean) / scale_out
        P = X @ comps
        pm += np.sum(P, axis=0); ps += np.sum(P * P, axis=0)
    pm /= N
    pv = np.maximum(ps / N - pm * pm, 0.0)
    cs = np.maximum(np.sqrt(pv), 1e-12)
    cs[keep:] = 1.0; pm[keep:] = 0.0
    return {"mean": mean, "scale": scale_out, "components": comps,
            "component_mean": pm, "component_scale": cs,
            "singular_values": svo, "n_train_rows": N,
            "active_dim": int(len(active)), "valid_rank": int(valid),
            "rank_tolerance": float(rtol)}


def transform_native(pre, raw):
    return (np.asarray(raw, dtype=np.float64) - pre["mean"]) / pre["scale"]


def transform_pca(pre, Z_native, d=16):
    return ((np.asarray(Z_native) @ pre["components"][:, :d]) -
            pre["component_mean"][:d]) / pre["component_scale"][:d]


def load_raw_native(pre, p, mod, rows=None):
    raw = np.load(feature_path(p, mod), allow_pickle=False, mmap_mode="r")
    if rows is None:
        x = np.asarray(raw[::2, :], dtype=np.float64)
    else:
        x = np.asarray(raw[2 * np.asarray(rows, dtype=np.int64), :], dtype=np.float64)
    del raw
    return transform_native(pre, x)


def pca_prefix(pre, Z, dim_label):
    if dim_label == "native":
        return Z
    return transform_pca(pre, Z, DIM_VALUES[dim_label])


def load_pool_raw(participants, mod):
    arrs = []
    for p in participants:
        raw = np.load(feature_path(p, mod), allow_pickle=False, mmap_mode="r")
        arrs.append(np.asarray(raw[::2, :], dtype=np.float64)); del raw
    return arrs


def manifest_rows(m, cond):
    out = {}
    if cond == "all_pair":
        for p in m["anchor_participants"]:
            out[p] = np.arange(int(m["per_anchor_orders"][p]["sampled_T"]), dtype=np.int64)
    else:
        c = m["conditions"][cond]
        for p in m["anchor_participants"]:
            rr = []
            for b in sorted(int(x) for x in c["selected_blocks"][p]):
                rr.extend(range(BLOCK_ROWS * b, BLOCK_ROWS * (b + 1)))
            out[p] = np.asarray(sorted(rr), dtype=np.int64)
    return out


def rows_digest(anchors, rows_by_p):
    h = hashlib.sha256()
    for slot, p in enumerate(anchors):
        arr = np.asarray(rows_by_p[p], dtype=np.int64)
        h.update(int(slot).to_bytes(8, "little", signed=False))
        h.update(arr.tobytes())
    return h.hexdigest()


def load_manifest(rotation, seed):
    return load_json(os.path.join(PRIV_1A, "manifests", f"rot{rotation}_seed{seed}.json"))


def load_pbr1a_models(rotation):
    return np.load(os.path.join(PRIV_1A, "models", f"rot{rotation}.npz"))


# ---------------- independent selection algorithms ----------------
def sel_kcenter(block_features):
    X = np.asarray(block_features, dtype=np.float64)
    n = X.shape[0]
    center = np.mean(X, axis=0)
    first = int(np.argmin(np.linalg.norm(X - center[None, :], axis=1)))
    order = [first]
    chosen = np.zeros(n, dtype=bool); chosen[first] = True
    mind = np.linalg.norm(X - X[first][None, :], axis=1)
    mind[first] = -1.0
    while len(order) < n:
        nxt = int(np.argmax(mind))
        order.append(nxt)
        chosen[nxt] = True
        mind = np.minimum(mind, np.linalg.norm(X - X[nxt][None, :], axis=1))
        mind[chosen] = -1.0
    return order


def sel_dopt(block_features, lam=1.0):
    X = np.asarray(block_features, dtype=np.float64)
    n, d = X.shape
    Z = np.concatenate([np.ones((n, 1)), X], axis=1)
    A = float(lam) * np.eye(d + 1)
    order = []
    remaining = list(range(n))
    while remaining:
        Zrem = Z[remaining]
        sol = np.linalg.solve(A, Zrem.T).T
        scores = np.sum(Zrem * sol, axis=1)
        pos = int(np.argmax(scores))
        best = int(remaining[pos])
        order.append(best)
        A = A + np.outer(Z[best], Z[best])
        remaining.pop(pos)
    return order


def block_means(features, n_full, block_rows=10):
    arr = np.asarray(features, dtype=np.float64)
    return arr[: int(n_full) * block_rows].reshape((int(n_full), block_rows, arr.shape[1])).mean(axis=1)


# ---------------- independent soft optimizer ----------------
def softmax_ind(z):
    z = np.asarray(z, dtype=np.float64)
    m = np.max(z, axis=1, keepdims=True)
    e = np.exp(z - m)
    return e / np.sum(e, axis=1, keepdims=True)


def fit_soft_ind(X, P, C=1.0, maxiter=400, ftol=1e-12, gtol=1e-7):
    X = np.asarray(X, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    P = P / np.sum(P, axis=1, keepdims=True)
    n, d = X.shape
    k = NUM_CLASSES
    init_W = np.zeros((d, k), dtype=np.float64)
    prior = np.maximum(np.mean(P, axis=0), 1e-12)
    init_b = np.log(prior)
    x0 = np.concatenate([init_W.reshape(-1, order="F"), init_b])

    def unpack(theta):
        return theta[:d * k].reshape((d, k), order="F"), theta[d * k:]

    def obj(theta):
        W, b = unpack(theta)
        logits = X @ W + b[None, :]
        m = np.max(logits, axis=1, keepdims=True)
        shifted = logits - m
        lse = m[:, 0] + np.log(np.sum(np.exp(shifted), axis=1))
        ce = lse - np.sum(P * logits, axis=1)
        loss = 0.5 * float(np.sum(W * W)) + float(C) * float(np.sum(ce))
        Q = softmax_ind(logits)
        diff = Q - P
        gW = W + float(C) * (X.T @ diff)
        gb = float(C) * np.sum(diff, axis=0)
        return loss, np.concatenate([gW.reshape(-1, order="F"), gb])

    res = minimize(obj, x0, method="L-BFGS-B", jac=True,
                   options={"maxiter": int(maxiter), "ftol": float(ftol), "gtol": float(gtol), "maxls": 50})
    W, b = unpack(res.x)
    return {"W": W, "b": b, "nit": int(res.nit), "success": bool(res.success), "fun": float(res.fun)}


def fit_logistic_ind(X, y):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    uniq = np.unique(y)
    W = np.zeros((NUM_CLASSES, X.shape[1]), dtype=np.float64)
    b = np.full(NUM_CLASSES, -1e9, dtype=np.float64)
    if uniq.size == 1:
        b[int(uniq[0])] = 0.0
        return W, b, [0]
    clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, tol=1e-4,
                             class_weight="balanced", fit_intercept=True)
    clf.fit(X, y)
    classes = [int(c) for c in clf.classes_]
    if len(classes) == 2:
        cb = np.asarray(clf.coef_[0]); ib = float(np.asarray(clf.intercept_).reshape(-1)[0])
        W[classes[0]] = -0.5 * cb; b[classes[0]] = -0.5 * ib
        W[classes[1]] = 0.5 * cb; b[classes[1]] = 0.5 * ib
    else:
        for i, c in enumerate(classes):
            W[c] = clf.coef_[i]; b[c] = float(np.asarray(clf.intercept_).reshape(-1)[i])
    return W, b, [int(x) for x in clf.n_iter_]


def argmax_first(z):
    return np.argmax(np.asarray(z, dtype=np.float64), axis=1).astype(np.int64)


def compile_checks(proto, check_protocol=True):
    if check_protocol:
        check("protocol_status_frozen", proto.get("status") == "FROZEN_BEFORE_SCORING", sha256_file(PROTO_PATH))
        pins_ok = True; bad = []
        for rel, sha in proto["pinned_code_sha256"].items():
            p = os.path.join(REPO, rel)
            if not os.path.isfile(p) or sha256_file(p) != sha:
                pins_ok = False; bad.append(rel)
        check("pinned_production_code_hashes", pins_ok, bad)
        reuse_ok = True
        for rel, sha in proto["prerequisites"]["pbr1a_reused_pinned_code_sha256"].items():
            p = os.path.join(REPO, rel)
            if not os.path.isfile(p) or sha256_file(p) != sha:
                reuse_ok = False
        check("reused_pbr1a_code_pins", reuse_ok)
        check("pbr1a_protocol_hash_preserved", sha256_file(PROTO_1A_PATH) == PBR1A_PROTOCOL_SHA)
        check("pbr1a_results_hash_preserved",
              sha256_file(RESULTS_1A) == proto["prerequisites"]["pbr1a_results_sha256"])
        # 85 manifest shas and master against PB-R1A protocol.
        proto1a = load_json(PROTO_1A_PATH)
        shas = {}
        man_ok = True
        for r in range(17):
            for s in SEEDS:
                m = load_manifest(r, s)
                if "manifest_sha256" not in m:
                    man_ok = False
                shas[f"rot{r}_seed{s}"] = m.get("manifest_sha256", "")
        lines = "\n".join(f"{k}:{v}" for k, v in sorted(shas.items()))
        master = hashlib.sha256(lines.encode()).hexdigest()
        check("manifest_master_matches_protocol",
              man_ok and master == proto["prerequisites"]["pbr1a_manifest_master_sha256"],
              master)
        import inspect
        tree = ast.parse(open(__file__, "r", encoding="utf-8").read())
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module)
        check("verifier_has_no_production_imports",
              not any(x.startswith(("pbr1a_", "pbr1b_")) for x in imports))


# ---------------- stage 1 ----------------
def stage1(proto):
    t0 = time.perf_counter(); c0 = time.process_time()
    compile_checks(proto)
    check("task1_audit_exists", os.path.isfile(TASK1_AUDIT), TASK1_AUDIT)
    audit = load_json(TASK1_AUDIT)
    check("task1_status_passed", audit.get("passed") is True and audit.get("status") == "PASSED",
          audit.get("status"))
    check("task1_protocol_hash", audit.get("protocol_sha256") == sha256_file(PROTO_PATH))
    # v1 failed task1 preserved; corrected v2 exists and audit output self-consistent
    check("task1_v1_failure_preserved",
          os.path.isfile(os.path.join(PRIV_1B, "attempts", "task1_attempt1_failed", "task1.log")))
    check("task1_v2_script_exists",
          os.path.isfile(os.path.join(STAGE_PUBLIC, "pbr1b_task1_audit_v2.py")))
    labels = load_labels()
    res1a = load_json(RESULTS_1A)
    # independent labels/metrics reconstruction from stored predictions
    recon_units = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in range(17):
        rd = load_json(os.path.join(PRIV_1A, "rotations", f"rot{r}.json"))
        preds = np.load(os.path.join(PRIV_1A, "predictions", f"rot{r}.npz"))
        roles = rotation_roles(r); eval_ps = roles["eval"]
        for cell in rd["cells"]:
            method = cell["method"]; budget = cell["budget"]; rep = cell["representation"]
            if method == "soft_distill" and not (budget == "all" or budget == "3m"):
                continue
            if method == "soft_distill_shuffled" and budget != "all":
                continue
            if method not in ("soft_distill", "soft_distill_shuffled"):
                continue
            cid = "all_pair" if budget == "all" else f"{budget}_{cell['strategy']}"
            fit_id = cell["fit_id"]
            for seed in cell["seeds"]:
                for p in eval_ps:
                    pred = preds[f"{fit_id}|{p}"].astype(np.int64)
                    met = metrics_indep(labels[p], pred)
                    recon_units[(cid, rep, method)][p].append(met)
    recon_pm = {}
    for key, pmap in recon_units.items():
        cid, rep, method = key
        pm = {}
        for p in PARTICIPANTS:
            recs = pmap[p]
            if len(recs) != 20:
                raise RuntimeError(f"recon units!=20 {key} {p}: {len(recs)}")
            pm[p] = {m: float(np.mean([x[m] for x in recs])) for m in CORE_METRICS}
        recon_pm[key] = pm
    # compare aggregate with task1 output and PB-R1A public aggregate
    agg_task1 = audit["reconstruction"]["aggregate_reconstructed"]
    ok_agg = True; max_agg_err = 0.0; ok_pub = True
    for key, pm in recon_pm.items():
        cid, rep, method = key
        kstr = f"{cid}|{rep}|{method}"
        if kstr not in agg_task1:
            ok_agg = False; continue
        for m in CORE_METRICS:
            vals = np.asarray([pm[p][m] for p in PARTICIPANTS])
            exp = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)),
                   "min": float(np.min(vals)), "max": float(np.max(vals))}
            for fld, val in exp.items():
                ok, err = close_num(val, agg_task1[kstr][m][fld], f"task1_agg_{fld}")
                max_agg_err = max(max_agg_err, err); ok_agg = ok_agg and ok
        pub = res1a["aggregate"].get(cid, {}).get(rep, {}).get(method)
        if pub is not None:
            for m in CORE_METRICS:
                ok, _ = close_num(float(np.mean([pm[p][m] for p in PARTICIPANTS])),
                                  pub["metrics"][m]["mean"], "task1_published_mean")
                ok_pub = ok_pub and ok
    check("task1_reconstruction_aggregate_parity", ok_agg, max_agg_err)
    check("task1_reconstruction_matches_pbr1a_published", ok_pub)
    # private participant means comparison
    priv = load_json(os.path.join(PRIV_1A, "aggregated", "participant_means_private.json"))["participant_means"]
    ok_priv = True; max_priv = 0.0; n_priv = 0
    for key, pm in recon_pm.items():
        cid, rep, method = key
        e = priv.get(cid, {}).get(rep, {}).get(method)
        if e is None:
            continue
        for p in PARTICIPANTS:
            for m in CORE_METRICS:
                err = abs(pm[p][m] - float(e[p][m]))
                max_priv = max(max_priv, err); n_priv += 1
                if err > TOL_ATOL + TOL_RTOL * abs(float(e[p][m])):
                    ok_priv = False
    check("task1_private_participant_mean_parity", ok_priv, f"n={n_priv} max={max_priv}")
    # independent contrasts/CIs
    comp_list = []
    for rep in ("native", "pca16"):
        comp_list.extend([
            (f"all_pair_{rep}_soft_minus_shuffled", "all_pair", rep, "soft_distill", "all_pair", rep, "soft_distill_shuffled"),
            (f"3m_{rep}_uniform_minus_contiguous", "3m_uniform", rep, "soft_distill", "3m_contiguous", rep, "soft_distill"),
            (f"3m_{rep}_random_minus_contiguous", "3m_random", rep, "soft_distill", "3m_contiguous", rep, "soft_distill"),
            (f"3m_{rep}_random_minus_uniform", "3m_random", rep, "soft_distill", "3m_uniform", rep, "soft_distill"),
            (f"all_pair_minus_3m_uniform_{rep}", "all_pair", rep, "soft_distill", "3m_uniform", rep, "soft_distill"),
            (f"all_pair_minus_3m_contiguous_{rep}", "all_pair", rep, "soft_distill", "3m_contiguous", rep, "soft_distill"),
            (f"all_pair_minus_3m_random_{rep}", "all_pair", rep, "soft_distill", "3m_random", rep, "soft_distill"),
        ])
    task1_contrasts = audit["reconstruction"]["contrasts_with_participant_ci"]
    ok_ci = True; max_ci_err = 0.0
    pub_paired_order = list(res1a["paired_differences"].keys())
    for idx, (name, ca, rep, ma, cb, _, mb) in enumerate(comp_list, start=1):
        if name not in task1_contrasts:
            ok_ci = False; continue
        for metric in BOOT_METRICS:
            va = np.asarray([recon_pm[(ca, rep, ma)][p][metric] for p in PARTICIPANTS])
            vb = np.asarray([recon_pm[(cb, rep, mb)][p][metric] for p in PARTICIPANTS])
            r = bootstrap(va, vb, [BOOTSTRAP_RNG_BASE, idx, BOOT_METRIC_INDEX[metric]])
            got = task1_contrasts[name]["metrics"][metric]
            for fld in ("diff_mean", "ci95_low", "ci95_high"):
                err = abs(r[fld] - float(got[fld]))
                max_ci_err = max(max_ci_err, err)
                if err > max(TOL_ATOL, TOL_RTOL * abs(r[fld])):
                    ok_ci = False
            for fld in ("positive", "negative", "zero", "draws"):
                if int(got[fld]) != int(r[fld]):
                    ok_ci = False
            if name.startswith("all_pair_") and "soft_minus_shuffled" in name:
                pub_name = f"all_pair_{rep}_soft_distill_vs_soft_distill_shuffled"
                oi = pub_paired_order.index(pub_name) + 1
                r2 = bootstrap(va, vb, [BOOTSTRAP_RNG_BASE, oi, BOOT_METRIC_INDEX[metric]])
                pubb = res1a["paired_differences"][pub_name]["metrics"][metric]
                for fld in ("diff_mean", "ci95_low", "ci95_high"):
                    if abs(r2[fld] - float(pubb[fld])) > TOL_ATOL + TOL_RTOL * abs(float(pubb[fld])):
                        ok_ci = False
                if not task1_contrasts[name].get("pbr1a_published_ci_reconstruction", {}).get(
                        "all_close_atol_1e-8_rtol_1e-6", False):
                    ok_ci = False
    check("task1_contrasts_and_participant_CIs_reconstructed", ok_ci, max_ci_err)
    # teacher metadata/convergence/teacher eval/student collapse from stored artifacts
    tmeta = {rep: {"n_rotations": 0, "n_converged": 0, "n_iter_min": 99999, "n_iter_max": 0,
                   "classes_all19": True} for rep in ("native", "pca16")}
    conv = {rep: {"n": 0, "success": 0, "hit400": 0, "nits": [], "grads": []} for rep in ("native", "pca16")}
    seen = {rep: set() for rep in ("native", "pca16")}
    teval_units = {rep: collections.defaultdict(list) for rep in ("native", "pca16")}
    collapse_units = collections.defaultdict(list)
    for r in range(17):
        rd = load_json(os.path.join(PRIV_1A, "rotations", f"rot{r}.json"))
        preds = np.load(os.path.join(PRIV_1A, "predictions", f"rot{r}.npz"))
        roles = rotation_roles(r); eval_ps = roles["eval"]
        for rep in ("native", "pca16"):
            tm = rd["teacher"][rep]
            st = tmeta[rep]; st["n_rotations"] += 1; st["n_converged"] += int(bool(tm["converged"]))
            nits = [int(x) for x in tm["n_iter"]]
            st["n_iter_min"] = min(st["n_iter_min"], min(nits)); st["n_iter_max"] = max(st["n_iter_max"], max(nits))
            if sorted(tm["classes"]) != LABELS_ALL:
                st["classes_all19"] = False
            fid = f"supervised_video_{rep}"
            for p in eval_ps:
                pred = preds[f"{fid}|{p}"].astype(np.int64)
                met = metrics_indep(labels[p], pred)
                counts = np.bincount(pred, minlength=NUM_CLASSES).astype(np.float64)
                prob = counts / max(counts.sum(), 1); nz = prob > 0
                ent = float(-np.sum(prob[nz] * np.log(prob[nz]))) if np.any(nz) else 0.0
                teval_units[rep][p].append({
                    "macro_f1": met["macro_f1"], "balanced_accuracy": met["balanced_accuracy"],
                    "foreground_macro_f1": met["foreground_macro_f1"], "accuracy": met["accuracy"],
                    "pred_background_fraction": float(prop := np.mean(pred == 0)),
                    "pred_foreground_fraction": float(1.0 - prop),
                    "predicted_classes_present": int(np.count_nonzero(counts)),
                    "predicted_foreground_classes_present": int(np.count_nonzero(counts[1:])),
                    "predicted_effective_classes": float(np.exp(ent)),
                    "predicted_max_class_share": float(np.max(prob)),
                    "true_background_fraction": float(np.mean(labels[p] == 0)),
                })
        for cell in rd["cells"]:
            if cell["method"] not in ("soft_distill", "soft_distill_shuffled"):
                continue
            rep = cell["representation"]; fid = cell["fit_id"]; meta = rd["fit_metadata"][fid]
            if fid not in seen[rep]:
                seen[rep].add(fid)
                c = conv[rep]; c["n"] += 1; c["success"] += int(bool(meta["success"]))
                c["hit400"] += int(int(meta["nit"]) >= 400)
                c["nits"].append(int(meta["nit"]))
                if meta.get("grad_inf_norm") is not None:
                    c["grads"].append(float(meta["grad_inf_norm"]))
            cid = "all_pair" if cell["budget"] == "all" else f"{cell['budget']}_{cell['strategy']}"
            if cell["method"] in ("soft_distill", "soft_distill_shuffled"):
                for seed in cell["seeds"]:
                    for p in eval_ps:
                        pred = preds[f"{fid}|{p}"].astype(np.int64)
                        met = metrics_indep(labels[p], pred)
                        counts = np.bincount(pred, minlength=NUM_CLASSES).astype(np.float64)
                        prob = counts / max(counts.sum(), 1); nz = prob > 0
                        ent = float(-np.sum(prob[nz] * np.log(prob[nz]))) if np.any(nz) else 0.0
                        collapse_units[(cid, rep, cell["method"])].append({
                            "macro_f1": met["macro_f1"],
                            "foreground_macro_f1": met["foreground_macro_f1"],
                            "balanced_accuracy": met["balanced_accuracy"],
                            "pred_background_fraction": float(np.mean(pred == 0)),
                            "true_background_fraction": float(np.mean(labels[p] == 0)),
                            "pred_foreground_fraction": float(np.mean(pred != 0)),
                            "predicted_classes_present": int(np.count_nonzero(counts)),
                            "predicted_foreground_classes_present": int(np.count_nonzero(counts[1:])),
                            "predicted_effective_classes": float(np.exp(ent)),
                            "predicted_max_class_share": float(np.max(prob)),
                            "foreground_zero_f1_classes": int(sum(1 for cc in LABELS_FG if met["per_class"][str(cc)]["f1"] == 0.0)),
                            "background_recall": float(met["per_class"]["0"]["recall"]),
                        })
    # compare teacher meta/convergence/teacher eval/student collapse to task1
    tq = audit["teacher_quality"]
    ok_meta = True
    for rep in ("native", "pca16"):
        got = tq["teacher_training_metadata"][rep]
        exp = tmeta[rep]
        ok_meta = ok_meta and got["n_rotations"] == exp["n_rotations"] and \
            got["n_converged"] == exp["n_converged"] and got["n_iter_min"] == exp["n_iter_min"] and \
            got["n_iter_max"] == exp["n_iter_max"] and got["classes_all19"] == exp["classes_all19"]
        exp_eval = {}
        for p in PARTICIPANTS:
            recs = teval_units[rep][p]
            exp_eval[p] = {k: float(np.mean([x[k] for x in recs])) for k in recs[0].keys()}
        for fld, val in tq["teacher_eval_video_privileged"][rep]["metrics"].items():
            expm = float(np.mean([exp_eval[p][fld] for p in PARTICIPANTS]))
            ok, _ = close_num(expm, val["mean"], "task1_teacher_eval_metric")
            ok_meta = ok_meta and ok
    check("task1_teacher_metadata_and_quality_reconstructed", ok_meta)
    ok_conv = True
    for rep in ("native", "pca16"):
        got = audit["optimization_convergence"][rep]
        exp = conv[rep]
        ok_conv = ok_conv and got["n_unique_soft_fits"] == exp["n"] and \
            got["n_success_true"] == exp["success"] and got["n_hit_maxiter_400"] == exp["hit400"] and \
            got["nit_min"] == min(exp["nits"]) and got["nit_max"] == max(exp["nits"])
        ok, _ = close_num(float(np.mean(exp["nits"])), got["nit_mean"], "task1_nit_mean")
        ok_conv = ok_conv and ok
        if exp["grads"]:
            ok, _ = close_num(float(np.mean(exp["grads"])), got["grad_inf_norm_mean"], "task1_grad_mean")
            ok_conv = ok_conv and ok
    check("task1_convergence_metadata_reconstructed", ok_conv)
    ok_coll = True
    collapse_summary = audit["background_collapse_and_class_coverage"]["student_prediction_audit_existing_cells"]
    for (cid, rep, method), recs in collapse_units.items():
        key = f"{cid}|{method}"
        got = collapse_summary.get(rep, {}).get(key)
        if got is None:
            ok_coll = False; continue
        if got["n_units"] != len(recs):
            ok_coll = False
        for fld in ("macro_f1", "foreground_macro_f1", "pred_background_fraction",
                    "predicted_foreground_classes_present", "predicted_effective_classes",
                    "foreground_zero_f1_classes", "background_recall"):
            ok, _ = close_num(float(np.mean([x[fld] for x in recs])), got["metrics"][fld]["mean"], "task1_collapse")
            ok_coll = ok_coll and ok
    check("task1_background_collapse_audit_reconstructed", ok_coll)
    # teacher soft-target and conditioning raw-feature replay (all rotations, independent).
    # Match task1 summary semantics.
    tsoft_records = collections.defaultdict(list)
    cond_rows_ind = []
    robust_y = None
    for r in range(17):
        roles = rotation_roles(r); anchors = roles["paired_anchor"]
        imu_pool = load_pool_raw(roles["imu_only"], "inertial")
        pre_imu = fit_preprocess_indep(imu_pool, pca_dim=16); del imu_pool
        vid_pool = load_pool_raw(roles["video_labeled"], "visual")
        pre_vid = fit_preprocess_indep(vid_pool, pca_dim=16)
        # independent conditioning same as task1
        X_imu_nat = np.concatenate([load_raw_native(pre_imu, p, "inertial", None) for p in anchors], axis=0)
        X_imu_pca = np.concatenate([transform_pca(pre_imu, load_raw_native(pre_imu, p, "inertial", None), 16)
                                    for p in anchors], axis=0)
        def cond_stats(X):
            G = X.T @ X / float(X.shape[0]); ev = np.maximum(np.linalg.eigvalsh(0.5 * (G + G.T)), 0.0)
            tr = float(np.sum(ev)); tr2 = float(np.sum(ev * ev))
            return {"condition_number": float(np.max(ev) / np.min(ev)),
                    "effective_rank_participation": float(tr * tr / tr2) if tr2 > 0 else None}
        cs_n = cond_stats(X_imu_nat); cs_p = cond_stats(X_imu_pca)
        del X_imu_nat, X_imu_pca
        vid_nat = [transform_native(pre_vid, x) for x in vid_pool]
        X_vid_nat = np.concatenate(vid_nat, axis=0)
        X_vid_pca = np.concatenate([transform_pca(pre_vid, z, 16) for z in vid_nat], axis=0)
        vs_n = cond_stats(X_vid_nat); vs_p = cond_stats(X_vid_pca)
        del X_vid_nat, X_vid_pca, vid_nat, vid_pool
        cond_rows_ind.append({"rotation": r,
                              "imu_native": cs_n, "imu_pca16": cs_p,
                              "video_native": vs_n, "video_pca16": vs_p})
        models = np.load(os.path.join(PRIV_1A, "models", f"rot{r}.npz"))
        teachers = {rep: (np.asarray(models[f"W__supervised_video_{rep}"], dtype=np.float64),
                          np.asarray(models[f"b__supervised_video_{rep}"], dtype=np.float64))
                    for rep in ("native", "pca16")}
        models.close()
        mans = {s: load_manifest(r, s) for s in SEEDS}
        specs = [("all_pair", "all_pair", 42), ("3m_contiguous", "3m_contiguous", 42),
                 ("3m_uniform", "3m_uniform", 42)]
        specs += [("3m_random", "3m_random", s) for s in SEEDS]
        for cell_id, cond_key, mseed in specs:
            rows = manifest_rows(mans[mseed], cond_key)
            acc = {rep: {"n": 0, "bg": 0.0, "ent": 0.0, "maxp": 0.0, "bg05": 0.0, "bg09": 0.0,
                         "hard": np.zeros(NUM_CLASSES, dtype=np.int64)} for rep in ("native", "pca16")}
            for p in anchors:
                Z = load_raw_native(pre_vid, p, "visual", None if cond_key == "all_pair" else rows[p])
                for rep in ("native", "pca16"):
                    Xr = Z if rep == "native" else transform_pca(pre_vid, Z, 16)
                    Wt, bt = teachers[rep]
                    lg = Xr @ Wt.T + bt[None, :]
                    mx = np.max(lg, axis=1, keepdims=True)
                    ex = np.exp(lg - mx); P = ex / np.sum(ex, axis=1, keepdims=True)
                    ent = -np.sum(P * np.log(np.maximum(P, 1e-300)), axis=1)
                    a = acc[rep]
                    a["n"] += int(P.shape[0]); a["bg"] += float(np.sum(P[:, 0]))
                    a["ent"] += float(np.sum(ent)); a["maxp"] += float(np.sum(np.max(P, axis=1)))
                    a["bg05"] += float(np.sum(P[:, 0] > 0.5)); a["bg09"] += float(np.sum(P[:, 0] > 0.9))
                    a["hard"] += np.bincount(np.argmax(P, axis=1), minlength=NUM_CLASSES).astype(np.int64)
                del Z
            for rep in ("native", "pca16"):
                a = acc[rep]; n = a["n"]
                rec = {
                    "n_rows_rotation_total": n,
                    "mean_soft_background_prob": a["bg"] / n,
                    "mean_soft_foreground_mass": 1.0 - a["bg"] / n,
                    "mean_normalized_entropy": (a["ent"] / n) / math.log(NUM_CLASSES),
                    "effective_classes_from_mean_entropy": float(math.exp(a["ent"] / n)),
                    "mean_max_prob": a["maxp"] / n,
                    "fraction_rows_soft_bg_gt_0.5": a["bg05"] / n,
                    "fraction_rows_soft_bg_gt_0.9": a["bg09"] / n,
                    "hard_argmax_background_fraction": float(a["hard"][0] / n),
                    "hard_argmax_foreground_classes_present": int(np.count_nonzero(a["hard"][1:])),
                    "hard_argmax_classes_present": int(np.count_nonzero(a["hard"])),
                    "hard_argmax_max_class_fraction": float(np.max(a["hard"]) / n),
                }
                tsoft_records[(rep, cell_id)].append(rec)
        del pre_imu, pre_vid
    # compare conditioning by_rotation
    ok_cond = True
    for r, got in enumerate(audit["representation_conditioning"]["by_rotation"]):
        exp = cond_rows_ind[r]
        for field in ("imu_native", "imu_pca16", "video_native", "video_pca16"):
            gotv = got["imu_anchor_all_pair_native" if field == "imu_native" else
                       "imu_anchor_all_pair_pca16" if field == "imu_pca16" else
                       "video_pool_native" if field == "video_native" else "video_pool_pca16"]
            for sub in ("condition_number", "effective_rank_participation"):
                if exp[field][sub] is None or gotv[sub] is None:
                    ok_cond = ok_cond and exp[field][sub] == gotv[sub]
                else:
                    ok, _ = close_num(exp[field][sub], gotv[sub], "task1_conditioning")
                    ok_cond = ok_cond and ok
    check("task1_representation_conditioning_reconstructed", ok_cond)
    # compare teacher soft summary
    ok_soft = True
    tsum = audit["teacher_quality"]["teacher_soft_targets_on_selected_anchor_video"]
    for (rep, cell_id), recs in tsoft_records.items():
        got = tsum.get(rep, {}).get(cell_id)
        if got is None:
            ok_soft = False; continue
        ok_soft = ok_soft and got["n_rotations"] == len(recs) and \
            got["n_rows_total"] == int(sum(x["n_rows_rotation_total"] for x in recs))
        for fld in ("mean_soft_background_prob", "mean_normalized_entropy",
                    "effective_classes_from_mean_entropy", "mean_max_prob",
                    "fraction_rows_soft_bg_gt_0.5", "fraction_rows_soft_bg_gt_0.9",
                    "hard_argmax_background_fraction", "hard_argmax_classes_all_placeholder"
                    if False else "hard_argmax_max_class_fraction"):
            vals = [float(x[fld]) for x in recs]
            ok, _ = close_num(float(np.mean(vals)), got[fld]["mean"], "task1_teacher_soft")
            ok_soft = ok_soft and ok
    check("task1_teacher_soft_targets_reconstructed", ok_soft)
    details = {
        "checks": CHECKS, "max_errors": MAX_ERRORS,
        "runtime": {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                    "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024},
    }
    return details


def write_receipt(stage, details):
    path = os.path.join(STAGE_PUBLIC, f"CMJ_PBR1B_TASK{stage}_VERIFICATION_RECEIPT.json")
    summary = {
        "schema": f"cmj-pbr1b-task{stage}-verification-receipt-v1",
        "stage": int(stage),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": sha256_file(PROTO_PATH),
        "verifier": "acmmm/paper_b/pbr1b/pbr1b_verify.py",
        "verifier_sha256": sha256_file(__file__),
        "tolerances": {"atol": TOL_ATOL, "rtol": TOL_RTOL, "discrete_exact": True},
        "status": "VERIFIED" if all(c["passed"] for c in details["checks"]) else "FAILED",
        "checks_total": len(details["checks"]),
        "failures": int(sum(1 for c in details["checks"] if not c["passed"])),
        "checks": details["checks"],
        "max_errors": details["max_errors"],
        "runtime": details["runtime"],
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    os.replace(tmp, path)
    print(f"RECEIPT stage={stage} status={summary['status']} checks={summary['checks_total']} failures={summary['failures']} path={path}", flush=True)
    return summary


def make_eval_feats(r, dims):
    roles = rotation_roles(r)
    imu_pool = load_pool_raw(roles["imu_only"], "inertial")
    pre = fit_preprocess_indep(imu_pool, pca_dim=128)
    del imu_pool
    out = {dim: {} for dim in dims}
    for p in roles["eval"]:
        zn = load_raw_native(pre, p, "inertial", None)
        for dim in dims:
            out[dim][p] = pca_prefix(pre, zn, dim)
    return pre, out


def pca16_preproc_parity(pre, r):
    rd = load_json(os.path.join(PRIV_1A, "rotations", f"rot{r}.json"))
    st = rd["preprocessing"]["inertial"]
    ok = (int(pre["n_train_rows"]) == int(st["n_train_rows"]) and
          int(pre["active_dim"]) == int(st["active_dim"]) and
          int(pre["valid_rank"]) == int(st["valid_rank"]))
    ok_sv, _ = close_array(np.asarray(pre["singular_values"][:16]), np.asarray(st["singular_values"]),
                           "verify_preproc_singular")
    ok_cs, _ = close_array(np.asarray(pre["component_scale"][:16]), np.asarray(st["component_scale"]),
                           "verify_preproc_component_scale")
    return bool(ok and ok_sv and ok_cs)


def compare_metrics_recursive(a, b, name):
    maxd = 0.0; ok = True
    if isinstance(b, dict):
        if not isinstance(a, dict) or set(a.keys()) != set(b.keys()):
            return False, float("inf")
        for k in b:
            o, d = compare_metrics_recursive(a[k], b[k], name)
            ok = ok and o; maxd = max(maxd, d)
        return ok, maxd
    if isinstance(b, (list, tuple)):
        if not isinstance(a, (list, tuple)) or len(a) != len(b):
            return False, float("inf")
        for x, y in zip(a, b):
            o, d = compare_metrics_recursive(x, y, name)
            ok = ok and o; maxd = max(maxd, d)
        return ok, maxd
    if isinstance(b, (bool, str)) or b is None or isinstance(b, (int, np.integer)):
        if isinstance(b, bool):
            eq = bool(a) == bool(b)
        elif b is None:
            eq = a is None
        else:
            try:
                eq = int(a) == int(b)
            except Exception:
                eq = a == b
        return eq, 0.0 if eq else float("inf")
    err = abs(float(a) - float(b))
    tol = TOL_ATOL + TOL_RTOL * abs(float(b))
    update_err(name, err)
    return bool(err <= tol), err


def stage2(proto):
    t0 = time.perf_counter(); c0 = time.process_time()
    compile_checks(proto)
    total_pairs = 0; max_pred_err = 0.0
    all_counts_ok = True; all_pred_ok = True; all_metric_ok = True
    all_reuse_ok = True; all_preproc_ok = True
    max_metric_err = 0.0; max_reuse_metric_err = 0.0
    max_soft_replay_w = {}; max_soft_replay_b = {}
    replay_pred_ok = True
    labels = load_labels()
    new_cells_expected = 162
    new_fits_expected = 202
    reused_unique_fits_expected = 84
    Rsub = {0, 4, 8, 12, 16}
    sample_specs = []
    for b in ("1m", "10m", "30m"):
        for rep in ("pca16", "native"):
            sample_specs.append((f"sd_{b}_uniform_{rep}", b, "uniform", "soft_distill", rep, False))
    sample_specs.append(("sd_10m_random_s42_pca16", "10m", "random", "soft_distill", "pca16", False))
    for b in ("1m", "10m", "30m"):
        sample_specs.append((f"sds_{b}_contiguous_s42_pca16", b, "contiguous", "soft_distill_shuffled", "pca16", True))
        sample_specs.append((f"sds_{b}_uniform_s1027_native", b, "uniform", "soft_distill_shuffled", "native", True))
    sample_specs.append(("sds_10m_random_s1027_pca16", "10m", "random", "soft_distill_shuffled", "pca16", True))
    for r in range(17):
        rd = load_json(os.path.join(PRIV_1B, "rotations", f"rot{r}.json"))
        if rd.get("protocol_sha256") != sha256_file(PROTO_PATH):
            all_counts_ok = False
        preds = np.load(os.path.join(PRIV_1B, "predictions", f"rot{r}.npz"))
        models = np.load(os.path.join(PRIV_1B, "models", f"rot{r}.npz"))
        fit_meta = rd["fit_metadata"]
        new_cells = rd["new_cells"]
        if len(fit_meta) != new_fits_expected or len(preds.files) != new_fits_expected * 4:
            all_counts_ok = False
        if len(new_cells) != 170 or len(rd["sensitivity_cells"]) != 36:
            all_counts_ok = False
        # classify cell counts
        learn_cells = [c for c in new_cells if c["strategy"] in STRATEGIES]
        sel_cells = [c for c in new_cells if c["strategy"] in SELECTION_METHODS]
        if len(learn_cells) != new_cells_expected or len(sel_cells) != 8:
            all_counts_ok = False
        cnt = collections.Counter((c["method"], c["budget"], c["strategy"], c["representation"]) for c in learn_cells)
        for b in ("1m", "10m", "30m"):
            for rep in ("native", "pca16"):
                if cnt[("soft_distill", b, "contiguous", rep)] != 1 or cnt[("soft_distill", b, "uniform", rep)] != 1:
                    all_counts_ok = False
                if cnt[("soft_distill", b, "random", rep)] != 5:
                    all_counts_ok = False
        for b in ("1m", "3m", "10m", "30m"):
            for rep in ("native", "pca16"):
                for st in STRATEGIES:
                    if cnt[("soft_distill_shuffled", b, st, rep)] != 5:
                        all_counts_ok = False
        # seeds/grid shape
        for c in learn_cells:
            if c["method"] == "soft_distill" and c["strategy"] == "random":
                if len(c["seeds"]) != 1:
                    all_counts_ok = False
            elif c["method"] == "soft_distill":
                if c["seeds"] != SEEDS:
                    all_counts_ok = False
            if c["method"] == "soft_distill_shuffled":
                if len(c["seeds"]) != 1 or int(c["seeds"][0]) not in SEEDS:
                    all_counts_ok = False
        # feature preprocessing parity + eval features
        pre, evf = make_eval_feats(r, ("native", "pca16"))
        if not pca16_preproc_parity(pre, r):
            all_preproc_ok = False
        roles = rotation_roles(r); eval_ps = roles["eval"]; anchors = roles["paired_anchor"]
        # verify fit maps finite/shapes and every new cell fit
        for fid, meta in fit_meta.items():
            W = np.asarray(models[f"W__{fid}"], dtype=np.float64)
            b = np.asarray(models[f"b__{fid}"], dtype=np.float64)
            if not (np.all(np.isfinite(W)) and np.all(np.isfinite(b))) or W.shape[0] != 19 or b.shape != (19,):
                all_pred_ok = False
        cell_by_fit = {}
        for c in learn_cells:
            fid = c["fit_id"]
            cell_by_fit[fid] = c
            if fid not in fit_meta or f"W__{fid}" not in models.files:
                all_pred_ok = False; continue
            rep = c["representation"]
            W = np.asarray(models[f"W__{fid}"], dtype=np.float64)
            b = np.asarray(models[f"b__{fid}"], dtype=np.float64)
            mets = {}
            for p in eval_ps:
                lg = evf[rep][p] @ W.T + b[None, :]
                pred = argmax_first(lg).astype(np.int8)
                stored = preds[f"{fid}|{p}"]
                total_pairs += 1
                if not np.array_equal(pred, stored):
                    all_pred_ok = False
                mets[p] = metrics_indep(labels[p], stored.astype(np.int64))
            ok, err = compare_metrics_recursive(mets, c["metrics_by_participant"], "verify_new_cell_metrics")
            max_metric_err = max(max_metric_err, err)
            if not ok:
                all_metric_ok = False
            if c["method"] == "soft_distill_shuffled":
                meta = fit_meta[fid]
                s = int(c["seeds"][0])
                if meta.get("shuffle_seed") != s or meta.get("RNG_key") != [SHUFFLE_RNG_BASE, s, r]:
                    all_counts_ok = False
        # verify reused PB-R1A cells independently from PB-R1A stored model maps
        rd1a = load_json(os.path.join(PRIV_1A, "rotations", f"rot{r}.json"))
        preds1a = np.load(os.path.join(PRIV_1A, "predictions", f"rot{r}.npz"))
        models1a = np.load(os.path.join(PRIV_1A, "models", f"rot{r}.npz"))
        reused_cells = []
        reused_fits = {}
        for cell in rd1a["cells"]:
            m = cell["method"]
            keep = (m == "soft_distill" and cell["budget"] in ("all", "3m")) or \
                   (m == "soft_distill_shuffled" and cell["budget"] == "all") or \
                   (m == "matched_labeled_imu")
            if keep:
                reused_cells.append(cell)
                reused_fits[cell["fit_id"]] = cell["representation"]
        if len(reused_cells) != 84 or len(reused_fits) != reused_unique_fits_expected:
            all_reuse_ok = False
        if rd.get("reused_pbr1a_parity", {}).get("n_reused_cells_checked") != len(reused_cells) or \
                rd["reused_pbr1a_parity"].get("n_reused_fits_checked") != len(reused_fits) or \
                not rd["reused_pbr1a_parity"].get("predictions_all_exact") or \
                not rd["reused_pbr1a_parity"].get("metrics_all_close"):
            all_reuse_ok = False
        reused_metrics_cache = {}
        for fid, rep in reused_fits.items():
            W = np.asarray(models1a[f"W__{fid}"], dtype=np.float64)
            b = np.asarray(models1a[f"b__{fid}"], dtype=np.float64)
            mets = {}
            for p in eval_ps:
                pred = argmax_first(evf[rep][p] @ W.T + b[None, :]).astype(np.int8)
                stored = preds1a[f"{fid}|{p}"]
                if not np.array_equal(pred, stored):
                    all_reuse_ok = False
                mets[p] = metrics_indep(labels[p], stored.astype(np.int64))
            reused_metrics_cache[fid] = mets
        for cell in reused_cells:
            ok, err = compare_metrics_recursive(reused_metrics_cache[cell["fit_id"]],
                                                cell["metrics_by_participant"], "verify_reused_metrics")
            max_reuse_metric_err = max(max_reuse_metric_err, err)
            if not ok:
                all_reuse_ok = False
        models1a.close()
        # representative independent optimization replay
        if r in Rsub:
            imu_pool = load_pool_raw(roles["imu_only"], "inertial")
            pre_imu = fit_preprocess_indep(imu_pool, pca_dim=128); del imu_pool
            vid_pool = load_pool_raw(roles["video_labeled"], "visual")
            pre_vid = fit_preprocess_indep(vid_pool, pca_dim=128); del vid_pool
            models1a_re = np.load(os.path.join(PRIV_1A, "models", f"rot{r}.npz"))
            teachers = {rep: (np.asarray(models1a_re[f"W__supervised_video_{rep}"], dtype=np.float64),
                              np.asarray(models1a_re[f"b__supervised_video_{rep}"], dtype=np.float64))
                        for rep in ("native", "pca16")}
            models1a_re.close()
            mans = {s: load_manifest(r, s) for s in SEEDS}
            for fid, b_label, strat, method, rep, is_shuf in sample_specs:
                c = cell_by_fit.get(fid)
                if c is None:
                    all_counts_ok = False; continue
                if strat == "random":
                    sel_seed = int(c["seeds"][0])
                else:
                    sel_seed = 42
                rows = manifest_rows(mans[sel_seed], f"{b_label}_{strat}")
                Xnat = np.concatenate([load_raw_native(pre_imu, p, "inertial", rows[p]) for p in anchors], axis=0)
                Ynat = np.concatenate([load_raw_native(pre_vid, p, "visual", rows[p]) for p in anchors], axis=0)
                X = pca_prefix(pre_imu, Xnat, rep)
                Y = pca_prefix(pre_vid, Ynat, rep)
                n_rows = X.shape[0]
                if is_shuf:
                    sh_seed = int(c["seeds"][0])
                    perm = rng_for([SHUFFLE_RNG_BASE, sh_seed, r]).permutation(n_rows)
                    Y = Y[perm]
                Wt, bt = teachers[rep]
                lg_t = Y @ Wt.T + bt[None, :]
                Psoft = softmax_ind(lg_t)
                fit = fit_soft_ind(X, Psoft)
                Wst = np.asarray(models[f"W__{fid}"], dtype=np.float64)
                bst = np.asarray(models[f"b__{fid}"], dtype=np.float64)
                okw, ew = close_array(fit["W"].T, Wst, f"stage2_soft_replay_W_{rep}")
                okb, eb = close_array(fit["b"], bst, f"stage2_soft_replay_b_{rep}")
                max_soft_replay_w[rep] = max(max_soft_replay_w.get(rep, 0.0), ew)
                max_soft_replay_b[rep] = max(max_soft_replay_b.get(rep, 0.0), eb)
                if not (okw and okb):
                    replay_pred_ok = False
                    print(f"REPLAY_MISMATCH r={r} fid={fid} Werr={ew} berr={eb}", flush=True)
                for p in eval_ps:
                    pred = argmax_first(evf[rep][p] @ fit["W"] + fit["b"][None, :]).astype(np.int8)
                    if not np.array_equal(pred, preds[f"{fid}|{p}"]):
                        replay_pred_ok = False
                        print(f"REPLAY_PRED_MISMATCH r={r} fid={fid} p={p}", flush=True)
        models.close()
    check("stage2_counts_grid_and_fit_artifacts", all_counts_ok, f"new_fits={new_fits_expected}")
    check("stage2_preprocessing_pca16_parity_all_rotations", all_preproc_ok)
    check("stage2_new_learning_prediction_reconstruction_exact", all_pred_ok, f"pairs={total_pairs}")
    check("stage2_new_learning_metrics_close", all_metric_ok, f"max={max_metric_err}")
    check("stage2_reused_pbr1a_parity_all_fits", all_reuse_ok, f"max_metric_err={max_reuse_metric_err}")
    check("stage2_representative_soft_optimization_replay", replay_pred_ok,
          {"W": max_soft_replay_w, "b": max_soft_replay_b})
    details = {"checks": CHECKS, "max_errors": MAX_ERRORS,
               "runtime": {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                           "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}}
    return details


def stage3(proto):
    t0 = time.perf_counter(); c0 = time.process_time()
    compile_checks(proto)
    labels = load_labels()
    all_grid_ok = True; all_pred_ok = True; all_metric_ok = True
    all_preproc_ok = True; all_ref_ok = True; replay_ok = True
    max_metric_err = 0.0; max_replay_w = 0.0; max_replay_b = 0.0
    Rsub = {0, 8, 16}
    replay_cfgs = []
    for b in ("3m", "10m"):
        for dim, temp in (("pca8", 2), ("pca32", 4), ("pca64", 1), ("pca128", 2),
                          ("native", 2), ("pca16", 4)):
            replay_cfgs.append((b, dim, temp))
    for r in range(17):
        rd = load_json(os.path.join(PRIV_1B, "rotations", f"rot{r}.json"))
        preds = np.load(os.path.join(PRIV_1B, "predictions", f"rot{r}.npz"))
        models = np.load(os.path.join(PRIV_1B, "models", f"rot{r}.npz"))
        roles = rotation_roles(r); eval_ps = roles["eval"]; anchors = roles["paired_anchor"]
        scells = rd["sensitivity_cells"]
        if len(scells) != 36:
            all_grid_ok = False
        keys = set()
        new_sens_fits = 0
        refs_3m = 0; refs_10m = 0
        pre, evf = make_eval_feats(r, DIM_LABELS)
        if not pca16_preproc_parity(pre, r):
            all_preproc_ok = False
        rd1a = load_json(os.path.join(PRIV_1A, "rotations", f"rot{r}.json"))
        cell1a = {}
        for c in rd1a["cells"]:
            cell1a[(c["budget"], c["strategy"], c["representation"], c["method"])] = c
        cell1b = {}
        for c in rd["new_cells"]:
            cell1b[(c["budget"], c["strategy"], c["representation"], c["method"])] = c
        for sc in scells:
            key = (sc["budget"], sc["dim_label"], float(sc["temperature"]))
            keys.add(key)
            if sc["representation"] != sc["dim_label"] or sc["strategy"] != "uniform" or \
                    sc["method"] != "soft_distill" or sc["seeds"] != SEEDS:
                all_grid_ok = False
            if sc["source"] == "reused_verified_pbr1a_cell":
                refs_3m += 1
                src = cell1a.get((sc["budget"], "uniform", sc["dim_label"], "soft_distill"))
                if src is None:
                    all_ref_ok = False
                else:
                    ok, err = compare_metrics_recursive(sc["metrics_by_participant"],
                                                        src["metrics_by_participant"], "verify_sens_ref1a")
                    if not ok:
                        all_ref_ok = False
                if sc["budget"] != "3m" or sc["temperature"] != 1.0 or sc["dim_label"] not in ("native", "pca16"):
                    all_ref_ok = False
            elif sc["source"] == "new_learning_cell_reused":
                refs_10m += 1
                src = cell1b.get((sc["budget"], "uniform", sc["dim_label"], "soft_distill"))
                if src is None:
                    all_ref_ok = False
                else:
                    ok, err = compare_metrics_recursive(sc["metrics_by_participant"],
                                                        src["metrics_by_participant"], "verify_sens_ref1b")
                    if not ok:
                        all_ref_ok = False
                if sc["budget"] != "10m" or sc["temperature"] != 1.0 or sc["dim_label"] not in ("native", "pca16"):
                    all_ref_ok = False
            elif sc["source"] == "new_fit":
                new_sens_fits += 1
                fid = sc["fit_id"]
                if fid not in rd["fit_metadata"] or f"W__{fid}" not in models.files:
                    all_pred_ok = False; continue
                dim = sc["dim_label"]
                W = np.asarray(models[f"W__{fid}"], dtype=np.float64)
                b = np.asarray(models[f"b__{fid}"], dtype=np.float64)
                mets = {}
                for p in eval_ps:
                    pred = argmax_first(evf[dim][p] @ W.T + b[None, :]).astype(np.int8)
                    if not np.array_equal(pred, preds[f"{fid}|{p}"]):
                        all_pred_ok = False
                    mets[p] = metrics_indep(labels[p], pred.astype(np.int64))
                ok, err = compare_metrics_recursive(mets, sc["metrics_by_participant"], "verify_sens_metrics")
                max_metric_err = max(max_metric_err, err)
                if not ok:
                    all_metric_ok = False
            else:
                all_grid_ok = False
        if len(keys) != 36 or new_sens_fits != 32 or refs_3m != 2 or refs_10m != 2:
            all_grid_ok = False
        # representative independent teacher + sensitivity soft-fit replay
        if r in Rsub:
            imu_pool = load_pool_raw(roles["imu_only"], "inertial")
            pre_imu = fit_preprocess_indep(imu_pool, pca_dim=128); del imu_pool
            vid_pool_raw = load_pool_raw(roles["video_labeled"], "visual")
            pre_vid = fit_preprocess_indep(vid_pool_raw, pca_dim=128)
            vid_nat = [transform_native(pre_vid, x) for x in vid_pool_raw]; del vid_pool_raw
            y_vid_train = np.concatenate([labels[p] for p in roles["video_labeled"]])
            teachers = {}
            for dim in ("pca8", "pca32", "pca64", "pca128"):
                d = DIM_VALUES[dim]
                Xv = np.concatenate([transform_pca(pre_vid, z, d) for z in vid_nat], axis=0)
                Wt, bt, it = fit_logistic_ind(Xv, y_vid_train)
                teachers[dim] = (Wt, bt)
                del Xv
            del vid_nat
            models1a_re = np.load(os.path.join(PRIV_1A, "models", f"rot{r}.npz"))
            for dim in ("native", "pca16"):
                teachers[dim] = (np.asarray(models1a_re[f"W__supervised_video_{dim}"], dtype=np.float64),
                                 np.asarray(models1a_re[f"b__supervised_video_{dim}"], dtype=np.float64))
            models1a_re.close()
            mans = load_manifest(r, SEEDS[0])
            for budget, dim, temp in replay_cfgs:
                fid = f"sens_{budget}_uniform_{dim}_T{temp}"
                if f"W__{fid}" not in models.files:
                    replay_ok = False; continue
                rows = manifest_rows(mans, f"{budget}_uniform")
                Xnat = np.concatenate([load_raw_native(pre_imu, p, "inertial", rows[p]) for p in anchors], axis=0)
                Ynat = np.concatenate([load_raw_native(pre_vid, p, "visual", rows[p]) for p in anchors], axis=0)
                X = pca_prefix(pre_imu, Xnat, dim)
                Y = pca_prefix(pre_vid, Ynat, dim)
                Wt, bt = teachers[dim]
                lg_t = Y @ Wt.T + bt[None, :]
                Psoft = softmax_ind(lg_t / float(temp))
                fit = fit_soft_ind(X, Psoft)
                Wst = np.asarray(models[f"W__{fid}"], dtype=np.float64)
                bst = np.asarray(models[f"b__{fid}"], dtype=np.float64)
                okw, ew = close_array(fit["W"].T, Wst, f"stage3_replay_W_{dim}_T{temp}")
                okb, eb = close_array(fit["b"], bst, f"stage3_replay_b_{dim}_T{temp}")
                max_replay_w = max(max_replay_w, ew); max_replay_b = max(max_replay_b, eb)
                if not (okw and okb):
                    replay_ok = False
                    print(f"STAGE3_REPLAY_MISMATCH r={r} {fid} Werr={ew} berr={eb}", flush=True)
                for p in eval_ps:
                    pred = argmax_first(evf[dim][p] @ fit["W"] + fit["b"][None, :]).astype(np.int8)
                    if not np.array_equal(pred, preds[f"{fid}|{p}"]):
                        replay_ok = False
        models.close()
    check("stage3_sensitivity_grid_and_refs", all_grid_ok and all_ref_ok,
          {"budgets": SENS_BUDGETS, "dims": DIM_LABELS, "temps": TEMPERATURES})
    check("stage3_preprocessing_parity_refs", all_preproc_ok)
    check("stage3_sensitivity_prediction_reconstruction_exact", all_pred_ok)
    check("stage3_sensitivity_metrics_close", all_metric_ok, max_metric_err)
    check("stage3_representative_teacher_and_soft_replay", replay_ok,
          {"max_W": max_replay_w, "max_b": max_replay_b})
    return {"checks": CHECKS, "max_errors": MAX_ERRORS,
            "runtime": {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}}


def stage4(proto):
    t0 = time.perf_counter(); c0 = time.process_time()
    compile_checks(proto)
    labels = load_labels()
    all_sel_ok = True; all_diag_ok = True; all_pred_ok = True; all_metric_ok = True
    all_guard_ok = True; all_matched_replay_ok = True; all_soft_replay_ok = True
    max_diag_err = 0.0; max_metric_err = 0.0; max_matched_w = 0.0; max_matched_b = 0.0
    max_soft_w = 0.0; max_soft_b = 0.0
    # static purity checks on selection module
    sel_path = os.path.join(STAGE_PUBLIC, "pbr1b_selection.py")
    tree = ast.parse(open(sel_path, "r", encoding="utf-8").read())
    imports = set()
    bad_calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
        elif isinstance(node, ast.Call):
            fn = node.func
            nm = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if nm in ("open", "load", "loadtxt", "genfromtxt", "imread", "read_json", "load_json"):
                bad_calls.append(nm)
    check("stage4_selection_module_pure_imu_feature_only",
          imports == {"numpy"} or imports <= {"numpy", "__future__"} and not bad_calls,
          {"imports": sorted(imports), "io_calls": bad_calls})
    for r in range(17):
        rd = load_json(os.path.join(PRIV_1B, "rotations", f"rot{r}.json"))
        preds = np.load(os.path.join(PRIV_1B, "predictions", f"rot{r}.npz"))
        models = np.load(os.path.join(PRIV_1B, "models", f"rot{r}.npz"))
        roles = rotation_roles(r); eval_ps = roles["eval"]; anchors = roles["paired_anchor"]
        eval_feats = make_eval_feats(r, ("pca16",))[1]["pca16"]
        imu_raw_pool = load_pool_raw(roles["imu_only"], "inertial")
        pre_imu = fit_preprocess_indep(imu_raw_pool, pca_dim=128); del imu_raw_pool
        vid_raw_pool = load_pool_raw(roles["video_labeled"], "visual")
        pre_vid = fit_preprocess_indep(vid_raw_pool, pca_dim=128); del vid_raw_pool
        anchor_block = {}
        n_full = {}
        for p in anchors:
            T_s = (EXPECTED_T[p] + 1) // 2
            nf = T_s // 10
            n_full[p] = nf
            z = load_raw_native(pre_imu, p, "inertial", None)
            z16 = transform_pca(pre_imu, z, 16)
            anchor_block[p] = block_means(z16, nf, 10)
            del z, z16
        orders = {}
        for meth in SELECTION_METHODS:
            for p in anchors:
                orders[(meth, p)] = (sel_kcenter(anchor_block[p]) if meth == "kcenter_imu"
                                     else sel_dopt(anchor_block[p], lam=DOPT_LAMBDA))
        cand_sha = hashlib.sha256(
            json.dumps({p: int(n_full[p]) for p in anchors}, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        pool_shas = set()
        # uniform manifest pools (same candidate n_full)
        mans = {seed: load_manifest(r, seed) for seed in SEEDS}
        for b in SELECTION_BUDGETS:
            cond = mans[SEEDS[0]]["conditions"][f"{b}_uniform"]
            k = BLOCKS_PER_ANCHOR[b]
            for p in anchors:
                if len(cond["selected_blocks"][p]) != k:
                    all_sel_ok = False
                if any(int(x) < 0 or int(x) >= n_full[p] for x in cond["selected_blocks"][p]):
                    all_sel_ok = False
            for meth in SELECTION_METHODS:
                key = f"{b}_{meth}"
                rec = rd["selection_records"].get(key)
                if rec is None:
                    all_sel_ok = False; continue
                pool_shas.add(rec["candidate_pool_sha256"])
                if rec["candidate_pool_sha256"] != cand_sha or \
                        rec["candidate_n_full_blocks"] != n_full or rec["blocks_per_anchor"] != k or \
                        rec["duration_s"] != k * 10 * 3 or rec["n_rows"] != k * 10 * 3 or \
                        rec["doptimal_lambda"] != (DOPT_LAMBDA if meth == "doptimal_imu" else None):
                    all_sel_ok = False
                blocks_by_p = {p: sorted(int(x) for x in rec["selected_blocks"][p]) for p in anchors}
                for p in anchors:
                    exp_blocks = sorted(int(x) for x in orders[(meth, p)][:k])
                    if blocks_by_p[p] != exp_blocks:
                        all_sel_ok = False
                        print(f"SEL_MISMATCH r={r} {key} {p} got={blocks_by_p[p]} exp={exp_blocks}", flush=True)
                    if [int(x) for x in rec["greedy_order_prefix"][p]] != [int(x) for x in orders[(meth, p)][:k]]:
                        all_sel_ok = False
                    if len(set(blocks_by_p[p])) != k or any(x < 0 or x >= n_full[p] for x in blocks_by_p[p]):
                        all_sel_ok = False
                rows = {}
                for p in anchors:
                    rr = []
                    for bl in blocks_by_p[p]:
                        rr.extend(range(BLOCK_ROWS * bl, BLOCK_ROWS * (bl + 1)))
                    rows[p] = np.asarray(sorted(rr), dtype=np.int64)
                if rec["selected_rows_sha256"] != rows_digest(anchors, rows):
                    all_sel_ok = False
                # diagnostics independent reconstruction
                dg = rd["selection_diagnostics"].get(key)
                if dg is None:
                    all_diag_ok = False; continue
                labs = np.concatenate([labels[p][rows[p]] for p in anchors])
                counts = np.bincount(labs, minlength=NUM_CLASSES).astype(np.int64)
                prob = counts.astype(float) / counts.sum(); nz = prob > 0
                ent = float(-np.sum(prob[nz] * np.log(prob[nz])))
                if int(dg["n_rows"]) != int(k * 10 * 3) or int(dg["actual_duration_s"]) != int(k * 10 * 3) or \
                        int(dg["blocks_per_anchor"]) != k or int(dg["classes_present_19"]) != int(np.count_nonzero(counts)) or \
                        int(dg["foreground_classes_present_18"]) != int(np.count_nonzero(counts[1:])):
                    all_diag_ok = False
                for c in range(NUM_CLASSES):
                    if int(dg["class_counts_19"][str(c)]) != int(counts[c]):
                        all_diag_ok = False
                for field, expv in (("class_coverage_19_fraction", float(np.count_nonzero(counts)) / 19.0),
                                    ("foreground_class_coverage_18_fraction", float(np.count_nonzero(counts[1:])) / 18.0),
                                    ("normalized_class_entropy", ent / math.log(19)),
                                    ("class_redundancy", 1.0 - ent / math.log(19)),
                                    ("effective_classes", math.exp(ent))):
                    ok, err = close_num(expv, dg[field], "verify_sel_diag")
                    max_diag_err = max(max_diag_err, err); all_diag_ok = all_diag_ok and ok
                # temporal and feature redundancy
                prox = []
                for p in anchors:
                    bl = blocks_by_p[p]
                    if len(bl) >= 2 and n_full[p] > 1:
                        vals = []
                        for i in range(len(bl)):
                            for j in range(i + 1, len(bl)):
                                vals.append(1.0 - (bl[j] - bl[i]) / float(n_full[p] - 1))
                        prox.append(float(np.mean(vals)))
                    else:
                        prox.append(0.0)
                ok, err = close_num(float(np.mean(prox)), dg["temporal_block_redundancy"], "verify_sel_temporal")
                max_diag_err = max(max_diag_err, err); all_diag_ok = all_diag_ok and ok
                def mean_offdiag_cos(bm):
                    n = bm.shape[0]
                    norms = np.linalg.norm(bm, axis=1)
                    unit = bm / np.maximum(norms[:, None], 1e-12)
                    sim = unit @ unit.T
                    return float((np.sum(sim) - np.trace(sim)) / (n * (n - 1)))
                for mod, pre_mod, key_d in (("inertial", pre_imu, "feature_redundancy_imu_native"),
                                             ("visual", pre_vid, "feature_redundancy_video_native")):
                    vals = []
                    for p in anchors:
                        z = load_raw_native(pre_mod, p, mod, rows[p])
                        bm = feat_blocks_mean_local(z, blocks_by_p[p])
                        vals.append(mean_offdiag_cos(bm))
                    ok, err = close_num(float(np.mean(vals)), dg[key_d], "verify_sel_feat_red")
                    max_diag_err = max(max_diag_err, err); all_diag_ok = all_diag_ok and ok
                if rec["selected_blocks"] != blocks_by_p:
                    all_sel_ok = False
                # model prediction reconstruction and independent replay
                sel_cells = [c for c in rd["new_cells"]
                             if c["budget"] == b and c["strategy"] == meth]
                if len(sel_cells) != 2:
                    all_pred_ok = False
                for c in sel_cells:
                    fid = c["fit_id"]; method = c["method"]
                    W = np.asarray(models[f"W__{fid}"], dtype=np.float64)
                    bvec = np.asarray(models[f"b__{fid}"], dtype=np.float64)
                    mets = {}
                    for p in eval_ps:
                        pred = argmax_first(eval_feats[p] @ W.T + bvec[None, :]).astype(np.int8)
                        stored = preds[f"{fid}|{p}"]
                        if not np.array_equal(pred, stored):
                            all_pred_ok = False
                        mets[p] = metrics_indep(labels[p], stored.astype(np.int64))
                    ok, err = compare_metrics_recursive(mets, c["metrics_by_participant"], "verify_sel_cell_metrics")
                    max_metric_err = max(max_metric_err, err); all_metric_ok = all_metric_ok and ok
                    Xnat = np.concatenate([load_raw_native(pre_imu, p, "inertial", rows[p]) for p in anchors], axis=0)
                    X16 = transform_pca(pre_imu, Xnat, 16)
                    if method == "soft_distill":
                        Ynat = np.concatenate([load_raw_native(pre_vid, p, "visual", rows[p]) for p in anchors], axis=0)
                        Y16 = transform_pca(pre_vid, Ynat, 16)
                        mod1a = np.load(os.path.join(PRIV_1A, "models", f"rot{r}.npz"))
                        Wt = np.asarray(mod1a["W__supervised_video_pca16"], dtype=np.float64)
                        bt = np.asarray(mod1a["b__supervised_video_pca16"], dtype=np.float64)
                        mod1a.close()
                        Psoft = softmax_ind(Y16 @ Wt.T + bt[None, :])
                        fit = fit_soft_ind(X16, Psoft)
                        okw, ew = close_array(fit["W"].T, W, "stage4_soft_W")
                        okb, eb = close_array(fit["b"], bvec, "stage4_soft_b")
                        max_soft_w = max(max_soft_w, ew); max_soft_b = max(max_soft_b, eb)
                        if not (okw and okb):
                            all_soft_replay_ok = False
                            print(f"STAGE4_SOFT_MISMATCH r={r} {fid} ew={ew} eb={eb}", flush=True)
                        for p in eval_ps:
                            pred = argmax_first(eval_feats[p] @ fit["W"] + fit["b"][None, :]).astype(np.int8)
                            if not np.array_equal(pred, preds[f"{fid}|{p}"]):
                                all_soft_replay_ok = False
                    elif method == "matched_labeled_imu":
                        ylab = np.concatenate([labels[p][rows[p]] for p in anchors])
                        Wm, bm, it = fit_logistic_ind(X16, ylab)
                        okw, ew = close_array(Wm, W, "stage4_matched_W")
                        okb, eb = close_array(bm, bvec, "stage4_matched_b")
                        max_matched_w = max(max_matched_w, ew); max_matched_b = max(max_matched_b, eb)
                        if not (okw and okb):
                            all_matched_replay_ok = False
                            print(f"STAGE4_MATCHED_MISMATCH r={r} {fid} ew={ew} eb={eb}", flush=True)
                    else:
                        all_pred_ok = False
        if len(pool_shas) != 1:
            all_sel_ok = False
        models.close()
    check("stage4_selection_replay_equal_budget_identical_pool", all_sel_ok)
    check("stage4_selection_diagnostics_and_coverage_replayed", all_diag_ok, max_diag_err)
    check("stage4_selection_prediction_reconstruction_exact", all_pred_ok)
    check("stage4_selection_metrics_close", all_metric_ok, max_metric_err)
    check("stage4_matched_supervised_logistic_replay_all_rotations", all_matched_replay_ok,
          {"max_W": max_matched_w, "max_b": max_matched_b})
    check("stage4_soft_distillation_selection_replay_all_rotations", all_soft_replay_ok,
          {"max_W": max_soft_w, "max_b": max_soft_b})
    return {"checks": CHECKS, "max_errors": MAX_ERRORS,
            "runtime": {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}}


def feat_blocks_mean_local(features, blocks):
    arr = np.asarray(features, dtype=np.float64)
    bs = sorted(int(b) for b in blocks)
    return arr[: len(bs) * 10].reshape((len(bs), 10, arr.shape[1])).mean(axis=1)


def _summary_from_pmeans(pm):
    out = {}
    for m in CORE_METRICS:
        vals = np.asarray([pm[p][m] for p in PARTICIPANTS], dtype=np.float64)
        std = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
        out[m] = {"n_participants": 17, "mean": float(np.mean(vals)), "std": std,
                  "sem": float(std / math.sqrt(len(vals))), "median": float(np.median(vals)),
                  "min": float(np.min(vals)), "max": float(np.max(vals))}
    return out


def stage5(proto):
    t0 = time.perf_counter(); c0 = time.process_time()
    compile_checks(proto)
    check("results_json_exists", os.path.isfile(RESULTS_1B), RESULTS_1B)
    check("comparison_csv_exists", os.path.isfile(CSV_1B), CSV_1B)
    res = load_json(RESULTS_1B)
    check("results_schema_protocol", res.get("schema") == "pbr1b-public-results-v1" and
          res.get("protocol_sha256") == sha256_file(PROTO_PATH))
    # task1 reference
    t1ref = res.get("task1_audit_reference") or {}
    check("results_task1_reference_hash",
          os.path.isfile(TASK1_AUDIT) and t1ref.get("sha256") == sha256_file(TASK1_AUDIT))
    labels = load_labels()
    # Recompute all canonical metrics from stored predictions.
    units_learn = collections.defaultdict(lambda: collections.defaultdict(list))
    units_sel = collections.defaultdict(lambda: collections.defaultdict(list))
    sens_units = collections.defaultdict(lambda: collections.defaultdict(list))
    max_metric_err = 0.0
    for r in range(17):
        roles = rotation_roles(r); eval_ps = roles["eval"]
        rd1a = load_json(os.path.join(PRIV_1A, "rotations", f"rot{r}.json"))
        preds1a = np.load(os.path.join(PRIV_1A, "predictions", f"rot{r}.npz"))
        rd1b = load_json(os.path.join(PRIV_1B, "rotations", f"rot{r}.json"))
        preds1b = np.load(os.path.join(PRIV_1B, "predictions", f"rot{r}.npz"))
        cache1a = {}; cache1b = {}

        def met1a(fid, p):
            key = (fid, p)
            if key not in cache1a:
                cache1a[key] = metrics_indep(labels[p], preds1a[f"{fid}|{p}"].astype(np.int64))
            return cache1a[key]

        def met1b(fid, p):
            key = (fid, p)
            if key not in cache1b:
                cache1b[key] = metrics_indep(labels[p], preds1b[f"{fid}|{p}"].astype(np.int64))
            return cache1b[key]

        for cell in rd1a["cells"]:
            method = cell["method"]; budget = cell["budget"]; strategy = cell["strategy"]
            rep = cell["representation"]; fid = cell["fit_id"]
            cid = "all_pair" if budget == "all" else f"{budget}_{strategy}"
            add_sections = []
            if method in ("soft_distill", "soft_distill_shuffled", "matched_labeled_imu") and cid in LEARNING_CELL_ORDER:
                add_sections.append(("learn", cid))
            if method in ("soft_distill", "matched_labeled_imu") and budget in SELECTION_BUDGETS and \
                    strategy == "uniform" and rep == "pca16":
                add_sections.append(("sel", f"{budget}_uniform"))
            for sec, ccid in add_sections:
                for seed in cell["seeds"]:
                    for p in eval_ps:
                        met = met1a(fid, p)
                        (units_learn if sec == "learn" else units_sel)[(ccid, rep, method)][p].append(met)
        for cell in rd1b["new_cells"]:
            method = cell["method"]; budget = cell["budget"]; strategy = cell["strategy"]
            rep = cell["representation"]; fid = cell["fit_id"]
            cid = "all_pair" if budget == "all" else f"{budget}_{strategy}"
            add_sections = []
            if cid in LEARNING_CELL_ORDER and strategy in STRATEGIES:
                add_sections.append(("learn", cid))
            if budget in SELECTION_BUDGETS and strategy in SELECTION_METHODS:
                add_sections.append(("sel", f"{budget}_{strategy}"))
            if budget in SELECTION_BUDGETS and strategy == "uniform" and rep == "pca16" and \
                    method == "soft_distill":
                add_sections.append(("sel", f"{budget}_uniform"))
            for sec, ccid in add_sections:
                for seed in cell["seeds"]:
                    for p in eval_ps:
                        met = met1b(fid, p)
                        (units_learn if sec == "learn" else units_sel)[(ccid, rep, method)][p].append(met)
        for sc in rd1b["sensitivity_cells"]:
            key = (sc["budget"], sc["dim_label"], float(sc["temperature"]))
            use_1a = sc["source"] == "reused_verified_pbr1a_cell"
            fid = sc["fit_id"]
            for seed in sc["seeds"]:
                for p in eval_ps:
                    met = met1a(fid, p) if use_1a else met1b(fid, p)
                    sens_units[key][p].append(met)

    def build_pmeans(units):
        pm_all = {}
        for key, pmap in units.items():
            pm = {}
            for p in PARTICIPANTS:
                recs = pmap[p]
                if len(recs) != 20:
                    raise RuntimeError(f"stage5 units !=20 {key} {p}: {len(recs)}")
                rec = {m: float(np.mean([x[m] for x in recs])) for m in CORE_METRICS}
                rec["per_class"] = {str(c): {
                    sub: float(np.mean([x["per_class"][str(c)][sub] for x in recs]))
                    for sub in ("precision", "recall", "f1", "support")
                } for c in LABELS_ALL}
                pm[p] = rec
            pm_all[key] = pm
        return pm_all

    pm_learn = build_pmeans(units_learn)
    pm_sel = build_pmeans(units_sel)
    pm_sens = build_pmeans(sens_units)
    # Compare aggregates.
    ok_agg = True; max_agg_err = 0.0
    for section, pm_all, res_section in (("learning", pm_learn, res["learning_curve"]["aggregate"]),
                                          ("selection", pm_sel, res["selection_comparison"]["aggregate"])):
        exp_keys = set(res_section.keys())
        got_keys = {cid for (cid, rep, meth) in pm_all.keys()}
        if exp_keys != got_keys:
            ok_agg = False
        for key, pm in pm_all.items():
            cid, rep, meth = key
            entry = res_section.get(cid, {}).get(rep, {}).get(meth)
            if entry is None:
                ok_agg = False; continue
            summ = _summary_from_pmeans(pm)
            for m, st in summ.items():
                for fld, val in st.items():
                    if isinstance(val, (int, np.integer)) and fld == "n_participants":
                        if int(entry["metrics"][m][fld]) != int(val):
                            ok_agg = False
                    else:
                        ok, err = close_num(val, entry["metrics"][m][fld], "stage5_agg")
                        max_agg_err = max(max_agg_err, err); ok_agg = ok_agg and ok
            for c in LABELS_ALL:
                for sub in ("precision", "recall", "f1", "support"):
                    val = float(np.mean([pm[p]["per_class"][str(c)][sub] for p in PARTICIPANTS]))
                    ok, err = close_num(val, entry["per_class"][str(c)][sub]["mean"], "stage5_per_class")
                    max_agg_err = max(max_agg_err, err); ok_agg = ok_agg and ok
            if int(entry.get("n_participant_units", -1)) != 20:
                ok_agg = False
    check("stage5_aggregate_learning_and_selection_reconstructed", ok_agg, max_agg_err)
    # Sensitivity aggregate
    ok_sens = True; max_sens_err = 0.0
    cfg_map = {}
    for budget in SENS_BUDGETS:
        for cfg in res["sensitivity"]["configs"].get(budget, []):
            cfg_map[(budget, cfg["dim_label"], float(cfg["temperature"]))] = cfg
    if set(cfg_map.keys()) != set(pm_sens.keys()) or len(cfg_map) != 36:
        ok_sens = False
    for key, pm in pm_sens.items():
        cfg = cfg_map.get(key)
        if cfg is None:
            ok_sens = False; continue
        summ = _summary_from_pmeans(pm)
        for m, st in summ.items():
            for fld, val in st.items():
                if isinstance(val, (int, np.integer)) and fld == "n_participants":
                    if int(cfg["metrics"][m][fld]) != int(val):
                        ok_sens = False
                else:
                    ok, err = close_num(val, cfg["metrics"][m][fld], "stage5_sens_agg")
                    max_sens_err = max(max_sens_err, err); ok_sens = ok_sens and ok
        for c in LABELS_ALL:
            for sub in ("precision", "recall", "f1", "support"):
                val = float(np.mean([pm[p]["per_class"][str(c)][sub] for p in PARTICIPANTS]))
                ok, err = close_num(val, cfg["per_class"][str(c)][sub]["mean"], "stage5_sens_pc")
                max_sens_err = max(max_sens_err, err); ok_sens = ok_sens and ok
    check("stage5_sensitivity_grid_reconstructed", ok_sens, max_sens_err)
    # Contrasts and bootstrap CIs.
    all_contrasts = {}
    for src, keyname in ((res["learning_curve"]["contrasts"], "learning"),
                         (res["selection_comparison"]["contrasts"], "selection"),
                         (res["sensitivity_contrasts"], "sensitivity")):
        for name, obj in src.items():
            all_contrasts[name] = (keyname, obj)
    expected_counts = {"learning": 94, "selection": 16, "sensitivity": 34}
    got_counts = collections.Counter(v[0] for v in all_contrasts.values())
    check("stage5_contrast_counts", all(got_counts[k] == expected_counts[k] for k in expected_counts),
          dict(got_counts))
    ok_ci = True; max_ci_err = 0.0
    for name, (sec, obj) in all_contrasts.items():
        a = obj["a"]; b = obj["b"]
        if sec == "learning":
            pmid_a = pm_learn[(a["cell"], a["representation"], a["method"])]
            pmid_b = pm_learn[(b["cell"], b["representation"], b["method"])]
        elif sec == "selection":
            pmid_a = pm_sel[(a["cell"], a["representation"], a["method"])]
            pmid_b = pm_sel[(b["cell"], b["representation"], b["method"])]
        else:
            pmid_a = pm_sens[(a["cell"].split("_")[0], a["representation"], float(a["temperature"]))]
            pmid_b = pm_sens[(b["cell"].split("_")[0], b["representation"], float(b["temperature"]))]
        cidx = int(obj["comparison_index"])
        for metric in BOOT_METRICS:
            va = np.asarray([pmid_a[p][metric] for p in PARTICIPANTS])
            vb = np.asarray([pmid_b[p][metric] for p in PARTICIPANTS])
            key = [BOOTSTRAP_RNG_BASE, cidx, BOOT_METRIC_INDEX[metric]]
            if obj.get("bootstrap_keys", {}).get(metric) != key:
                ok_ci = False
            st = bootstrap(va, vb, key)
            got = obj["metrics"].get(metric)
            if got is None:
                ok_ci = False; continue
            for fld, val in (("a_mean", float(va.mean())), ("b_mean", float(vb.mean())),
                             ("diff_mean", st["diff_mean"]), ("ci95_low", st["ci95_low"]),
                             ("ci95_high", st["ci95_high"])):
                ok, err = close_num(val, got[fld], "stage5_bootstrap")
                max_ci_err = max(max_ci_err, err); ok_ci = ok_ci and ok
            for fld in ("positive", "negative", "zero", "draws"):
                if int(got[fld]) != int(st[fld]):
                    ok_ci = False
    check("stage5_all_contrasts_bootstrap_reconstructed", ok_ci, max_ci_err)
    # Coverage summaries: independent class/temporal fields; source-averaged feature fields.
    ok_cov = True; max_cov_err = 0.0
    # learning coverage from manifests + labels
    for cid in LEARNING_CELL_ORDER:
        per_rec = collections.defaultdict(list)
        for r in range(17):
            for s in SEEDS:
                m = load_manifest(r, s)
                if cid == "all_pair":
                    rows = manifest_rows(m, "all_pair")
                else:
                    bb, ss = cid.split("_", 1)
                    rows = manifest_rows(m, f"{bb}_{ss}")
                anchors = m["anchor_participants"]
                labs = np.concatenate([labels[p][rows[p]] for p in anchors])
                counts = np.bincount(labs, minlength=NUM_CLASSES).astype(np.float64)
                prob = counts / counts.sum(); nz = prob > 0
                ent = float(-np.sum(prob[nz] * np.log(prob[nz])))
                per_rec["classes_present_19"].append(float(np.count_nonzero(counts)))
                per_rec["foreground_classes_present_18"].append(float(np.count_nonzero(counts[1:])))
                per_rec["class_coverage_19_fraction"].append(float(np.count_nonzero(counts)) / 19.0)
                per_rec["foreground_class_coverage_18_fraction"].append(float(np.count_nonzero(counts[1:])) / 18.0)
                per_rec["normalized_class_entropy"].append(ent / math.log(19))
                per_rec["class_redundancy"].append(1.0 - ent / math.log(19))
                per_rec["effective_classes"].append(math.exp(ent))
        got = res["learning_curve"]["coverage_post_hoc"][cid]
        for fld, vv in per_rec.items():
            ok, err = close_num(float(np.mean(vv)), got[fld]["mean"], "stage5_learning_cov")
            max_cov_err = max(max_cov_err, err); ok_cov = ok_cov and ok
        # stored diagnostics source check for feature/temporal fields
        vals = collections.defaultdict(list)
        for r in range(17):
            dg = load_json(os.path.join(PRIV_1A, "rotations", f"rot{r}.json"))["selection_diagnostics"]
            for s in SEEDS:
                if cid == "all_pair":
                    key = "all_pair"
                else:
                    bb, ss = cid.split("_", 1)
                    key = cid if ss in ("contiguous", "uniform") else f"{bb}_random_seed{s}"
                for fld in ("temporal_block_redundancy", "feature_redundancy_imu_native",
                            "feature_redundancy_video_native"):
                    vals[fld].append(float(dg[key][fld]))
        for fld, vv in vals.items():
            ok, err = close_num(float(np.mean(vv)), got[fld]["mean"], "stage5_learning_cov_src")
            max_cov_err = max(max_cov_err, err); ok_cov = ok_cov and ok
    for budget in SELECTION_BUDGETS:
        for method in SELECTION_METHODS_ALL:
            recs = []
            for r in range(17):
                if method == "uniform":
                    rd = load_json(os.path.join(PRIV_1A, "rotations", f"rot{r}.json"))
                    dg = rd["selection_diagnostics"][f"{budget}_uniform"]
                    diag = dg
                    m = load_manifest(r, SEEDS[0])
                    rows = manifest_rows(m, f"{budget}_uniform")
                else:
                    rd = load_json(os.path.join(PRIV_1B, "rotations", f"rot{r}.json"))
                    dg = rd["selection_diagnostics"][f"{budget}_{method}"]
                    rec = rd["selection_records"][f"{budget}_{method}"]
                    blocks = {p: sorted(int(x) for x in rec["selected_blocks"][p])
                              for p in rd["roles"]["paired_anchor"]}
                    rows = {}
                    for p in rd["roles"]["paired_anchor"]:
                        rr = []
                        for b in blocks[p]:
                            rr.extend(range(BLOCK_ROWS * b, BLOCK_ROWS * (b + 1)))
                        rows[p] = np.asarray(sorted(rr), dtype=np.int64)
                recs.append(dg)
            def stat_src(fld):
                vv = [float(x[fld]) for x in recs]
                return float(np.mean(vv))
            got = res["selection_comparison"]["coverage_post_hoc"][budget][method]
            # independent class fields from rows for each rotation, repeated 5 seeds
            means = collections.defaultdict(list)
            for r in range(17):
                if method == "uniform":
                    m = load_manifest(r, SEEDS[0]); rows = manifest_rows(m, f"{budget}_uniform")
                else:
                    rd = load_json(os.path.join(PRIV_1B, "rotations", f"rot{r}.json"))
                    rec = rd["selection_records"][f"{budget}_{method}"]
                    rows = {}
                    for p in rd["roles"]["paired_anchor"]:
                        rr = []
                        for b in sorted(int(x) for x in rec["selected_blocks"][p]):
                            rr.extend(range(BLOCK_ROWS * b, BLOCK_ROWS * (b + 1)))
                        rows[p] = np.asarray(sorted(rr), dtype=np.int64)
                anchors = rotation_roles(r)["paired_anchor"]
                labs = np.concatenate([labels[p][rows[p]] for p in anchors])
                counts = np.bincount(labs, minlength=NUM_CLASSES).astype(float)
                prob = counts / counts.sum(); nz = prob > 0
                ent = float(-np.sum(prob[nz] * np.log(prob[nz])))
                for _s in SEEDS:
                    means["classes_present_19"].append(float(np.count_nonzero(counts)))
                    means["foreground_classes_present_18"].append(float(np.count_nonzero(counts[1:])))
                    means["class_coverage_19_fraction"].append(float(np.count_nonzero(counts)) / 19.0)
                    means["foreground_class_coverage_18_fraction"].append(float(np.count_nonzero(counts[1:])) / 18.0)
                    means["normalized_class_entropy"].append(ent / math.log(19))
                    means["class_redundancy"].append(1.0 - ent / math.log(19))
                    means["effective_classes"].append(math.exp(ent))
            for fld, vv in means.items():
                ok, err = close_num(float(np.mean(vv)), got[fld]["mean"], "stage5_sel_cov")
                max_cov_err = max(max_cov_err, err); ok_cov = ok_cov and ok
            for fld in ("temporal_block_redundancy", "feature_redundancy_imu_native",
                        "feature_redundancy_video_native"):
                ok, err = close_num(stat_src(fld), got[fld]["mean"], "stage5_sel_cov_src")
                max_cov_err = max(max_cov_err, err); ok_cov = ok_cov and ok
    check("stage5_posthoc_coverage_summaries_reconstructed", ok_cov, max_cov_err)
    # Negative transfer summary
    ok_neg = True
    neg = res["negative_transfer_and_failure_fractions"]
    for rep in ("native", "pca16"):
        for cid in LEARNING_CELL_ORDER:
            if (cid, rep, "soft_distill") not in pm_learn:
                continue
            a = np.asarray([pm_learn[(cid, rep, "soft_distill")][p]["macro_f1"] for p in PARTICIPANTS])
            for comp_key, cmp_method in (("soft_distill", "soft_distill_shuffled"),
                                         ("soft_distill_vs_matched", "matched_labeled_imu")):
                if (cid, rep, cmp_method) not in pm_learn:
                    continue
                b = np.asarray([pm_learn[(cid, rep, cmp_method)][p]["macro_f1"] for p in PARTICIPANTS])
                got = neg[rep][cid][comp_key]
                if int(got["n_participants_negative"]) != int(np.sum(a < b)) or \
                        abs(float(got["fraction_participants_negative"]) - float(np.mean(a < b))) > 1e-12:
                    ok_neg = False
    for budget in SELECTION_BUDGETS:
        for meth in SELECTION_METHODS_ALL:
            a = np.asarray([pm_sel[(f"{budget}_{meth}", "pca16", "soft_distill")][p]["macro_f1"] for p in PARTICIPANTS])
            b = np.asarray([pm_sel[(f"{budget}_{meth}", "pca16", "matched_labeled_imu")][p]["macro_f1"] for p in PARTICIPANTS])
            got = neg[f"selection_{budget}_pca16"][meth]["vs_matched_imu"]
            if int(got["n_participants_negative"]) != int(np.sum(a < b)):
                ok_neg = False
    check("stage5_negative_transfer_failure_fractions_reconstructed", ok_neg)
    # coverage-vs-efficiency summary rows
    ok_eff = True
    for rep in ("native", "pca16"):
        rows = res["coverage_vs_efficiency"]["learning_curve"].get(rep, {}).get("rows", [])
        if len(rows) != 13:
            ok_eff = False
        for row in rows:
            cid = row["cell"]
            soft = float(np.mean([pm_learn[(cid, rep, "soft_distill")][p]["macro_f1"] for p in PARTICIPANTS]))
            shuf = float(np.mean([pm_learn[(cid, rep, "soft_distill_shuffled")][p]["macro_f1"] for p in PARTICIPANTS]))
            matched = float(np.mean([pm_learn[(cid, rep, "matched_labeled_imu")][p]["macro_f1"] for p in PARTICIPANTS]))
            for fld, val in (("soft_macro_f1", soft), ("shuffled_macro_f1", shuf),
                             ("matched_imu_macro_f1", matched),
                             ("transfer_signal_soft_minus_shuffled", soft - shuf),
                             ("matched_gap_soft_minus_matched", soft - matched)):
                ok, _ = close_num(val, row[fld], "stage5_coverage_eff")
                ok_eff = ok_eff and ok
    for budget in SELECTION_BUDGETS:
        rows = res["coverage_vs_efficiency"]["selection_comparison"].get(budget, {}).get("rows", [])
        if len(rows) != 3:
            ok_eff = False
        for row in rows:
            meth = row["method"]
            soft = float(np.mean([pm_sel[(f"{budget}_{meth}", "pca16", "soft_distill")][p]["macro_f1"] for p in PARTICIPANTS]))
            matched = float(np.mean([pm_sel[(f"{budget}_{meth}", "pca16", "matched_labeled_imu")][p]["macro_f1"] for p in PARTICIPANTS]))
            for fld, val in (("soft_macro_f1", soft), ("matched_imu_macro_f1", matched),
                             ("matched_gap_soft_minus_matched", soft - matched)):
                ok, _ = close_num(val, row[fld], "stage5_coverage_eff_sel")
                ok_eff = ok_eff and ok
    check("stage5_coverage_vs_efficiency_rows_reconstructed", ok_eff)
    # CSV consistency.
    csv_ok = True; csv_rows = 0
    csv_bytes = os.path.getsize(CSV_1B)
    with open(CSV_1B, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    csv_rows = len(rows)
    seen_contrast = set()
    # build lookup result aggregates
    learn_agg = res["learning_curve"]["aggregate"]; sel_agg = res["selection_comparison"]["aggregate"]
    for row in rows:
        rtype = row["record_type"]
        if rtype == "summary":
            sec = row["section"]
            agg = learn_agg if sec == "learning" else sel_agg
            ent = agg.get(row["cell"], {}).get(row["representation"], {}).get(row["method"])
            if ent is None:
                csv_ok = False; continue
            st = ent["metrics"].get(row["metric"])
            if st is None:
                csv_ok = False; continue
            for fld in ("mean", "std", "sem", "median", "min", "max"):
                if abs(float(row[fld]) - float(st[fld])) > 1e-10 + 1e-8 * abs(float(st[fld])):
                    csv_ok = False
        elif rtype == "contrast":
            name = row["notes"]
            if name not in all_contrasts:
                csv_ok = False; continue
            sec, obj = all_contrasts[name]
            st = obj["metrics"].get(row["metric"])
            if st is None:
                csv_ok = False; continue
            for fld in ("diff_mean", "ci95_low", "ci95_high"):
                if abs(float(row[fld]) - float(st[fld])) > 1e-10 + 1e-8 * abs(float(st[fld])):
                    csv_ok = False
            if int(row["positive"]) != int(st["positive"]) or int(row["negative"]) != int(st["negative"]):
                csv_ok = False
        elif rtype == "sensitivity":
            budget = row["budget"]; dim = row["representation"]; temp = float(row["temperature"])
            cfg = cfg_map.get((budget, dim, temp))
            if cfg is None:
                csv_ok = False; continue
            st = cfg["metrics"].get(row["metric"])
            if st is None or abs(float(row["mean"]) - float(st["mean"])) > 1e-10 + 1e-8 * abs(float(st["mean"])):
                csv_ok = False
        elif rtype == "coverage":
            pass
        elif rtype == "per_class":
            sec = row["section"]; agg = learn_agg if sec == "learning" else sel_agg
            ent = agg.get(row["cell"], {}).get(row["representation"], {}).get(row["method"])
            if ent is None:
                csv_ok = False; continue
            st = ent["per_class"].get(row["class_id"], {}).get(row["metric"])
            if st is None or abs(float(row["mean"]) - float(st["mean"])) > 1e-10 + 1e-8 * abs(float(st["mean"])):
                csv_ok = False
        else:
            csv_ok = False
    # every contrast metric appears in CSV
    for name, (sec, obj) in all_contrasts.items():
        for metric in BOOT_METRICS:
            if not any(r["record_type"] == "contrast" and r["notes"] == name and r["metric"] == metric for r in rows):
                csv_ok = False
    check("stage5_csv_consistency", csv_ok, f"rows={csv_rows} bytes={csv_bytes}")
    # Privacy and hygiene scan.
    priv_ok = True
    def scan_json_keys(obj, path=""):
        bad = []
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k.startswith("sbj_") or "participant_means_private" in k or k in ("participant_means", "per_participant_metrics"):
                    bad.append(path + "/" + k)
                bad.extend(scan_json_keys(v, path + "/" + str(k)))
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                bad.extend(scan_json_keys(v, path + f"[{i}]"))
        return bad
    bad_keys = scan_json_keys(res) + scan_json_keys(load_json(TASK1_AUDIT))
    if bad_keys:
        priv_ok = False
    csv_text = open(CSV_1B, "r", encoding="utf-8").read()
    if "sbj_" in csv_text or "/panfs/" in csv_text:
        priv_ok = False
    res_text = open(RESULTS_1B, "r", encoding="utf-8").read()
    t1_text = open(TASK1_AUDIT, "r", encoding="utf-8").read()
    if "/panfs/" in res_text or "/panfs/" in t1_text:
        priv_ok = False
    if any(tok in res_text for tok in ("W__", "b__", "logits_by_participant", "predictions_npz")):
        priv_ok = False
    check("stage5_public_privacy_scan", priv_ok, f"bad_keys={bad_keys[:5]}")
    # Historical preservation in working tree / git.
    hist_ok = True
    try:
        import subprocess
        base = "9468fd6407bc7b00e19fd177c5b5a11ac0d6bf7e"
        hist_paths = [
            "acmmm/paper_b/pbr1a", "acmmm/paper_b/PB_R1A_RESULTS.json",
            "acmmm/paper_b/CMJ_PBR1A_COMPARISON_TABLE.csv", "acmmm/paper_b/PB_R1A_REPORT.md",
        ]
        out = subprocess.check_output(["git", "-C", REPO, "status", "--porcelain", "--"] + hist_paths,
                                      text=True)
        if out.strip():
            hist_ok = False
        diff = subprocess.check_output(["git", "-C", REPO, "diff", "--name-only", base, "--"] + hist_paths,
                                       text=True)
        if diff.strip():
            hist_ok = False
    except Exception as e:
        hist_ok = False
    check("stage5_historical_pbr1a_public_unchanged", hist_ok)
    # Resource/caps (if accounting file exists; final closeout rechecks).
    acc_path = os.path.join(PUBLIC, "CMJ_PBR1B_RESOURCE_ACCOUNTING.json")
    if os.path.isfile(acc_path):
        acc = load_json(acc_path)
        ok_cap = (float(acc.get("cpu_core_hours_total", 1e9)) <= 50.0 and
                  int(acc.get("new_private_bytes", 10**18)) <= 5368709120 and
                  int(acc.get("public_additions_bytes", 10**18)) <= 12000000 and
                  float(acc.get("gpu_hours", 1)) == 0.0 and
                  int(acc.get("downloads_of_datasets_packages_checkpoints", 1)) == 0 and
                  int(acc.get("installations", 1)) == 0 and
                  bool(acc.get("within_cpu_cap")) and bool(acc.get("within_private_cap")) and
                  bool(acc.get("within_public_cap")))
        actual_priv = sum(os.path.getsize(os.path.join(dp, f))
                          for dp, dn, fs in os.walk(PRIV_1B) for f in fs)
        ok_cap = ok_cap and actual_priv <= 5368709120
        check("stage5_resource_caps_and_accounting", ok_cap,
              {"cpu": acc.get("cpu_core_hours_total"), "private_bytes": actual_priv,
               "public_bytes": acc.get("public_additions_bytes")})
    else:
        check("stage5_resource_accounting_pending_finalizer", True, "accounting built by closeout finalizer")
    # Runtime/count summary from rotation artifacts
    rt = [load_json(os.path.join(PRIV_1B, "rotations", f"rot{r}.json"))["runtime"] for r in range(17)]
    got_rt = res["runtime_summary"]
    ok_rt = close_num(float(sum(x["wall_s"] for x in rt)), got_rt["rotation_wall_s_sum"], "stage5_runtime")[0] and \
            close_num(float(sum(x["cpu_s"] for x in rt)), got_rt["rotation_cpu_s_sum"], "stage5_runtime")[0] and \
            int(got_rt["total_new_fits"]) == 3434 and int(got_rt["total_new_cells"]) == 2890 and \
            int(got_rt["total_sensitivity_cells"]) == 612
    check("stage5_runtime_and_counts_summary", ok_rt, got_rt)
    return {"checks": CHECKS, "max_errors": MAX_ERRORS,
            "runtime": {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True, choices=[1, 2, 3, 4, 5])
    args = ap.parse_args()
    proto = load_json(PROTO_PATH)
    if args.stage == 1:
        details = stage1(proto)
    elif args.stage == 2:
        details = stage2(proto)
    elif args.stage == 3:
        details = stage3(proto)
    elif args.stage == 4:
        details = stage4(proto)
    else:
        details = stage5(proto)
    write_receipt(args.stage, details)


if __name__ == "__main__":
    main()
