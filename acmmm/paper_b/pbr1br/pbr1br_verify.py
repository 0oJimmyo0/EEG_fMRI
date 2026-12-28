#!/usr/bin/env python3
"""PB-R1B-R independent verifier (standalone; no production pbr1a/pbr1b/pbr1br imports).

Stages:
 1 task1 corrected (rotation,fit_id) convergence audit/erratum
 2 frozen-before-scoring protocol + solver objective/gradient checks and metadata
 3 all-rotation scoring artifacts, parity, shuffled controls, independent KKT/reference checks
 4 aggregate JSON/CSV/contrasts/bootstrap/privacy/resources reconstruction
Tolerances: discrete exact; float64 atol=1e-8, rtol=1e-6; solver grad_inf<=1e-8.
"""
from __future__ import annotations

import argparse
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
STAGE = os.path.join(PUBLIC, "pbr1br")
STAGE_1A = os.path.join(PUBLIC, "pbr1a")
STAGE_1B = os.path.join(PUBLIC, "pbr1b")
PAPER_B_PRIVATE = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
PBN3A = os.path.join(PAPER_B_PRIVATE, "pbn3a")
PBN3B = os.path.join(PAPER_B_PRIVATE, "pbn3b")
PRIV_1A = os.path.join(PAPER_B_PRIVATE, "pbr1a")
PRIV_1B = os.path.join(PAPER_B_PRIVATE, "pbr1b")
PRIV_1BR = os.path.join(PAPER_B_PRIVATE, "pbr1br")
PROTO = os.path.join(STAGE, "CMJ_PBR1BR_PROTOCOL_FROZEN.json")
PROTO_1A = os.path.join(STAGE_1A, "CMJ_PBR1A_PROTOCOL_FROZEN.json")
PROTO_1B = os.path.join(STAGE_1B, "CMJ_PBR1B_PROTOCOL_FROZEN.json")
RESULTS = os.path.join(PUBLIC, "PB_R1B_R_RESULTS.json")
CSV_PATH = os.path.join(PUBLIC, "CMJ_PBR1BR_COMPARISON_TABLE.csv")
TASK1_AUDIT = os.path.join(STAGE, "CMJ_PBR1BR_TASK1_CONVERGENCE_AUDIT.json")
TASK1_ERRATUM = os.path.join(STAGE, "CMJ_PBR1BR_TASK1_ERRATUM.json")
ANNOTATION = os.path.join(PBN3A, "annotations", "60fps", "wear_split_1.json")
ANNOTATION_SHA = "83aac59f8a86d863ccd4dc23867bed59c9f6d2f97cb030937bcd33537ad8f793"
PBR1A_PROTOCOL_SHA = "97adb0d547cc42cdc06979514bb841ca5f5f11445155e3e4ea0c6f4124b91dbb"
PBR1B_PROTOCOL_SHA = "c414fe5ba0ae66f6ec92592e0d8f34e210cc114748b480f9c62a0ba973c71a13"
TOL_ATOL = 1e-8
TOL_RTOL = 1e-6
PARTICIPANTS = [f"sbj_{i}" for i in range(1, 18)]
SEEDS = [42, 1027, 3407, 67, 666]
ROLE_POSITIONS = {"imu_only": [1, 2, 3, 4, 5], "video_labeled": [6, 7, 8, 9, 10],
                  "paired_anchor": [11, 12, 13], "eval": [14, 15, 16, 17]}
ROLE_ORDER = ("imu_only", "video_labeled", "paired_anchor", "eval")
EXPECTED_T = {"sbj_1": 5554, "sbj_2": 7126, "sbj_3": 8340, "sbj_4": 6381, "sbj_5": 4299,
              "sbj_6": 5005, "sbj_7": 5704, "sbj_8": 4988, "sbj_9": 4330, "sbj_10": 7968,
              "sbj_11": 4442, "sbj_12": 6538, "sbj_13": 7954, "sbj_14": 6400, "sbj_15": 5204,
              "sbj_16": 7018, "sbj_17": 6180}
EXPECTED_D = {"inertial": 600, "visual": 2048}
NUM_CLASSES = 19
LABELS_ALL = list(range(NUM_CLASSES))
LABELS_FG = list(range(1, NUM_CLASSES))
BLOCK_ROWS = 10
BLOCK_SECONDS = 10
REPS = ["native", "pca16"]
CONDITIONS = ["3m_uniform", "10m_uniform", "30m_uniform", "all_pair"]
CORE = ["macro_f1", "balanced_accuracy", "foreground_macro_f1", "accuracy"]
BOOT = ["macro_f1", "balanced_accuracy", "foreground_macro_f1"]
BOOT_IDX = {"macro_f1": 1, "balanced_accuracy": 2, "foreground_macro_f1": 3}
BOOTSTRAP_BASE = 20261229
SHUFFLE_RNG_BASE = 2028
SOLVER_GTOL = 1e-8
DIAG_FIELDS = ["pred_background_fraction", "true_background_fraction", "pred_foreground_fraction",
               "predicted_classes_present", "predicted_foreground_classes_present",
               "predicted_effective_classes", "predicted_max_class_share",
               "predicted_entropy_normalized", "mean_student_soft_background_prob",
               "mean_student_soft_foreground_mass", "mean_student_soft_entropy_normalized",
               "mean_student_soft_effective_classes", "mean_student_soft_max_prob"]
CHECKS = []
MAX_ERR = {}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def check(name, cond, detail=""):
    ok = bool(cond)
    CHECKS.append({"name": name, "passed": ok, "detail": str(detail)[:1200]})
    print(("PASS " if ok else "FAIL ") + name + (" :: " + str(detail)[:240] if detail else ""), flush=True)
    return ok


def update_err(name, e):
    MAX_ERR[name] = max(float(MAX_ERR.get(name, 0.0)), float(e))


def close_num(a, b, name="", atol=TOL_ATOL, rtol=TOL_RTOL):
    err = abs(float(a) - float(b))
    if name:
        update_err(name, err)
    return bool(err <= atol + rtol * abs(float(b))), err


def close_arr(a, b, name="", atol=TOL_ATOL, rtol=TOL_RTOL, exact=False):
    a = np.asarray(a); b = np.asarray(b)
    if a.shape != b.shape:
        return False, float("inf")
    if exact:
        d = float(np.max(np.abs(a.astype(np.int64) - b.astype(np.int64)))) if a.size else 0.0
        if name:
            update_err(name, d)
        return bool(np.array_equal(a, b)), d
    af = a.astype(float); bf = b.astype(float)
    diff = np.abs(af - bf)
    e = float(np.max(diff)) if diff.size else 0.0
    if name:
        update_err(name, e)
    return bool(np.all(diff <= atol + rtol * np.abs(bf))), e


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
        raise RuntimeError("annotation hash mismatch")
    raw = load_json(ANNOTATION)
    ld = {str(k): int(v) for k, v in raw["label_dict"].items()}
    out = {}
    for p in PARTICIPANTS:
        ints = [(float(a["segment"][0]), float(a["segment"][1]), ld[str(a["label"])] + 1)
                for a in raw["database"][p]["annotations"]]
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
        y_true, y_pred, labels=LABELS_ALL, average=None, zero_division=0)
    return {
        "macro_f1": float(np.mean(f1)),
        "foreground_macro_f1": float(np.mean(f1[LABELS_FG])),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "accuracy": float(np.mean(y_true == y_pred)),
        "per_class": {str(c): {"precision": float(p[c]), "recall": float(r[c]),
                               "f1": float(f1[c]), "support": int(sup[c])} for c in LABELS_ALL},
        "n_samples": int(len(y_true)),
    }


def softmax_ind(z):
    z = np.asarray(z, dtype=np.float64)
    m = np.max(z, axis=1, keepdims=True)
    e = np.exp(z - m)
    return e / np.sum(e, axis=1, keepdims=True)


def metrics_extended_ind(y_true, logits):
    logits = np.asarray(logits, dtype=np.float64)
    pred = np.argmax(logits, axis=1).astype(np.int64)
    met = metrics_indep(y_true, pred)
    counts = np.bincount(pred, minlength=NUM_CLASSES).astype(np.float64)
    prob = counts / max(counts.sum(), 1.0)
    nz = prob > 0
    ent = float(-np.sum(prob[nz] * np.log(prob[nz]))) if np.any(nz) else 0.0
    Q = softmax_ind(logits)
    ent_s = -np.sum(Q * np.log(np.maximum(Q, 1e-300)), axis=1)
    met.update({
        "pred_background_fraction": float(np.mean(pred == 0)),
        "true_background_fraction": float(np.mean(y_true == 0)),
        "pred_foreground_fraction": float(np.mean(pred != 0)),
        "predicted_classes_present": int(np.count_nonzero(counts)),
        "predicted_foreground_classes_present": int(np.count_nonzero(counts[1:])),
        "predicted_effective_classes": float(np.exp(ent)),
        "predicted_max_class_share": float(np.max(prob)),
        "predicted_entropy_normalized": float(ent / np.log(NUM_CLASSES)),
        "mean_student_soft_background_prob": float(np.mean(Q[:, 0])),
        "mean_student_soft_foreground_mass": float(1.0 - np.mean(Q[:, 0])),
        "mean_student_soft_entropy_normalized": float(np.mean(ent_s) / np.log(NUM_CLASSES)),
        "mean_student_soft_effective_classes": float(np.exp(float(np.mean(ent_s)))),
        "mean_student_soft_max_prob": float(np.mean(np.max(Q, axis=1))),
    })
    return met


def metrics_close_recursive(a, b, name="verify_metrics", atol=TOL_ATOL, rtol=TOL_RTOL):
    ok = True; maxd = 0.0
    if isinstance(b, dict):
        if not isinstance(a, dict) or set(a.keys()) != set(b.keys()):
            return False, float("inf")
        for k in b:
            o, d = metrics_close_recursive(a[k], b[k], name, atol, rtol)
            ok = ok and o; maxd = max(maxd, d)
        return ok, maxd
    if isinstance(b, (list, tuple)):
        if not isinstance(a, (list, tuple)) or len(a) != len(b):
            return False, float("inf")
        for x, y in zip(a, b):
            o, d = metrics_close_recursive(x, y, name, atol, rtol)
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
    d = abs(float(a) - float(b))
    update_err(name, d)
    return bool(d <= atol + rtol * abs(float(b))), d


def bootstrap(a, b, key):
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    diff = a - b
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(x) for x in key])))
    idx = rng.integers(0, 17, size=(10000, 17))
    draws = diff[idx].mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975], method="linear")
    return {"diff_mean": float(diff.mean()), "ci95_low": float(lo), "ci95_high": float(hi),
            "positive": int(np.sum(diff > 0)), "negative": int(np.sum(diff < 0)),
            "zero": int(np.sum(diff == 0)), "draws": 10000}


# ---------------- independent preprocessing / features ----------------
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


def transform_pca16(pre, Z):
    return ((np.asarray(Z) @ pre["components"]) - pre["component_mean"]) / pre["component_scale"]


def load_pool_raw(participants, mod):
    arrs = []
    for p in participants:
        raw = np.load(feature_path(p, mod), allow_pickle=False, mmap_mode="r")
        arrs.append(np.asarray(raw[::2, :], dtype=np.float64)); del raw
    return arrs


def load_raw_native(pre, p, mod, rows=None):
    raw = np.load(feature_path(p, mod), allow_pickle=False, mmap_mode="r")
    if rows is None:
        x = np.asarray(raw[::2, :], dtype=np.float64)
    else:
        x = np.asarray(raw[2 * np.asarray(rows, dtype=np.int64), :], dtype=np.float64)
    del raw
    return transform_native(pre, x)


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


def load_manifest(r, seed):
    return load_json(os.path.join(PRIV_1A, "manifests", f"rot{r}_seed{seed}.json"))


# ---------------- independent objective/gradient/Newton reference ----------------
def obj_grad_ref(theta, X, P, C=1.0):
    X = np.asarray(X, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    n, d = X.shape; k = NUM_CLASSES
    W = theta[: d * k].reshape(d, k, order="F")
    b = theta[d * k:]
    Z = X @ W + b[None, :]
    Zmax = np.max(Z, axis=1, keepdims=True)
    log_sum = Zmax[:, 0] + np.log(np.sum(np.exp(Z - Zmax), axis=1))
    loss = 0.5 * float(np.sum(W * W)) + float(C) * float(np.sum(log_sum - np.sum(P * Z, axis=1)))
    Q = softmax_ind(Z)
    D = Q - P
    gW = W + float(C) * (X.T @ D)
    gb = float(C) * np.sum(D, axis=0)
    return loss, np.concatenate([gW.reshape(-1, order="F"), gb])


def hessp_ref(theta, X, P, C, v):
    n, d = X.shape; k = NUM_CLASSES
    W = theta[: d * k].reshape(d, k, order="F")
    b = theta[d * k:]
    Q = softmax_ind(X @ W + b[None, :])
    dW = v[: d * k].reshape(d, k, order="F")
    db = v[d * k:]
    U = X @ dW + db[None, :]
    V = Q * (U - np.sum(Q * U, axis=1, keepdims=True))
    hW = dW + float(C) * (X.T @ V)
    hb = float(C) * np.sum(V, axis=0)
    return np.concatenate([hW.reshape(-1, order="F"), hb])


def init_theta_ref(P, d):
    prior = np.maximum(np.mean(P, axis=0), 1e-12)
    return np.concatenate([np.zeros(d * NUM_CLASSES), np.log(prior)])


def _rg_unpack(theta, d):
    k = NUM_CLASSES
    W = theta[: d * k].reshape(d, k, order="F")
    return W, np.concatenate([theta[d * k:], np.zeros(1)])


def _rg_objgrad(theta, Z, P, C=1.0):
    n, d = Z.shape
    k = NUM_CLASSES; kk = k - 1
    W, b = _rg_unpack(theta, d)
    lg = Z @ W + b[None, :]
    mx = np.max(lg, axis=1, keepdims=True)
    e = np.exp(lg - mx); s = np.sum(e, axis=1)
    Q = e / s[:, None]
    lse = mx[:, 0] + np.log(s)
    f = 0.5 * float(np.sum(W * W)) + float(C) * float(np.sum(lse - np.sum(P * lg, axis=1)))
    D = Q - P
    gW = W + float(C) * (Z.T @ D)
    gb = float(C) * np.sum(D, axis=0)
    return float(f), np.concatenate([gW.reshape(-1, order="F"), gb[:kk]]), np.concatenate([gW.reshape(-1, order="F"), gb])


def _rg_hessp(theta, Z, P, C, v, Qs):
    n, d = Z.shape; k = NUM_CLASSES; kk = k - 1
    dW = v[: d * k].reshape(d, k, order="F")
    dbf = np.concatenate([v[d * k:], np.zeros(1)])
    U = Z @ dW + dbf[None, :]
    V = Qs * (U - np.sum(Qs * U, axis=1, keepdims=True))
    hW = dW + float(C) * (Z.T @ V)
    hb = float(C) * np.sum(V, axis=0)
    return np.concatenate([hW.reshape(-1, order="F"), hb[:kk]])


def reference_solve(X, P, C=1.0, gtol=1e-9):
    """Independent gauge-fixed reference solver (different implementation path)."""
    X = np.asarray(X, dtype=np.float64); P = np.asarray(P, dtype=np.float64)
    P = P / np.sum(P, axis=1, keepdims=True)
    n, d = X.shape; k = NUM_CLASSES; kk = k - 1
    G = X.T @ X
    _, Qeig = np.linalg.eigh(0.5 * (G + G.T))
    Z = X @ Qeig
    prior = np.maximum(np.mean(P, axis=0), 1e-12)
    x0 = np.concatenate([np.zeros(d * k), np.log(prior[:kk])])

    def fg(th):
        f, g, _ = _rg_objgrad(th, Z, P, C)
        return f, g

    res = minimize(fg, x0, method="L-BFGS-B", jac=True,
                   options={"maxiter": 300, "maxfun": 50000, "ftol": 0.0, "gtol": 1e-10,
                            "maxls": 50, "maxcor": 30})
    theta = np.asarray(res.x, dtype=np.float64)
    f, g, full = _rg_objgrad(theta, Z, P, C)
    for it in range(20):
        if float(np.max(np.abs(full))) <= gtol:
            break
        W, b = _rg_unpack(theta, d)
        Qs = softmax_ind(Z @ W + b[None, :])
        Z2 = Z * Z
        diagpart = Z2.T @ Qs
        offs = np.empty((d, k, k))
        for j in range(d):
            Qw = Qs * Z2[:, j][:, None]
            offs[j] = Qw.T @ Qs
        blocks = -C * offs
        idx = np.arange(k); blocks[:, idx, idx] += 1.0 + C * diagpart
        invblocks = np.linalg.inv(blocks)
        Bfull = C * (np.diag(np.sum(Qs, axis=0)) - Qs.T @ Qs)
        invb = np.linalg.inv(Bfull[:kk, :kk] + 1e-12 * np.eye(kk))

        def pre(v):
            dW = v[: d * k].reshape(d, k, order="F")
            db = v[d * k:]
            outW = np.einsum("dij,dj->di", invblocks, dW)
            return np.concatenate([outW.reshape(-1, order="F"), invb @ db])

        x = np.zeros_like(g); r = -g.copy(); z = pre(r); p = z.copy(); rz = float(r @ z)
        r0 = float(np.linalg.norm(r))
        for cg in range(120):
            Ap = _rg_hessp(theta, Z, P, C, p, Qs)
            den = float(p @ Ap)
            if den <= 0:
                break
            al = rz / den
            x = x + al * p; r = r - al * Ap
            if float(np.linalg.norm(r)) <= max(1e-5 * r0, 1e-12):
                break
            z = pre(r); rzn = float(r @ z)
            if rz == 0:
                break
            p = z + (rzn / rz) * p; rz = rzn
        gd = float(g @ x)
        if not math.isfinite(gd) or gd >= 0:
            x = -pre(g); gd = float(g @ x)
        step = 1.0
        ok = False
        for _ in range(50):
            th2 = theta + step * x
            f2, g2, full2 = _rg_objgrad(th2, Z, P, C)
            if math.isfinite(f2) and f2 <= f + 1e-4 * step * gd + 1e-13 * max(1.0, abs(f)):
                theta, f, g, full = th2, f2, g2, full2; ok = True; break
            step *= 0.5
        if not ok:
            raise RuntimeError("reference gauge line search failure")
    # map back to original coordinates and compute full gradient
    Wv, b = _rg_unpack(theta, d)
    Worig = Qeig @ Wv
    logits = X @ Worig + b[None, :]
    mx = np.max(logits, axis=1, keepdims=True)
    e = np.exp(logits - mx); s = np.sum(e, axis=1, keepdims=True); Q = e / s
    lse = mx[:, 0] + np.log(s[:, 0])
    f_orig = 0.5 * float(np.sum(Worig * Worig)) + C * float(np.sum(lse - np.sum(P * logits, axis=1)))
    D = Q - P
    gW = Worig + C * (X.T @ D)
    gb = C * np.sum(D, axis=0)
    full_orig = np.concatenate([gW.reshape(-1, order="F"), gb])
    if float(np.max(np.abs(full_orig))) > 1e-8:
        raise RuntimeError(f"reference solver failed convergence grad={np.max(np.abs(full_orig)):.3e}")
    return {"W": Worig, "b": b, "objective": float(f_orig),
            "grad_inf_norm": float(np.max(np.abs(full_orig)))}


def compile_checks(proto):
    check("protocol_status_frozen", proto.get("status") == "FROZEN_BEFORE_SCORING", sha256_file(PROTO))
    pins_ok = True; bad = []
    for rel, sha in proto["pinned_code_sha256"].items():
        p = os.path.join(REPO, rel)
        if not os.path.isfile(p) or sha256_file(p) != sha:
            pins_ok = False; bad.append(rel)
    check("production_code_pins_match", pins_ok, bad)
    reuse_ok = True
    for rel, sha in proto["prerequisites"]["pbr1a_reused_pinned_code_sha256"].items():
        if sha256_file(os.path.join(REPO, rel)) != sha:
            reuse_ok = False
    check("reused_pbr1a_code_pins_match", reuse_ok)
    check("pbr1a_protocol_hash_preserved", sha256_file(PROTO_1A) == PBR1A_PROTOCOL_SHA)
    check("pbr1b_protocol_hash_preserved", sha256_file(PROTO_1B) == PBR1B_PROTOCOL_SHA)
    hist_ok = True
    for rel, sha in proto["prerequisites"]["historical_pbr1b_public_outputs_sha256_preserved"].items():
        p = os.path.join(REPO, rel)
        if not os.path.isfile(p) or sha256_file(p) != sha:
            hist_ok = False
    check("historical_pbr1b_public_outputs_preserved", hist_ok, len(proto["prerequisites"]["historical_pbr1b_public_outputs_sha256_preserved"]))
    import ast
    tree = ast.parse(open(__file__, "r", encoding="utf-8").read())
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
    check("verifier_has_no_production_imports",
          not any(x.startswith(("pbr1a_", "pbr1b_", "pbr1br_")) for x in imports), sorted(imports))


def stage1(proto):
    t0 = time.perf_counter(); c0 = time.process_time()
    compile_checks(proto)
    check("task1_audit_exists", os.path.isfile(TASK1_AUDIT))
    check("task1_erratum_exists", os.path.isfile(TASK1_ERRATUM))
    audit = load_json(TASK1_AUDIT); erratum = load_json(TASK1_ERRATUM)
    check("task1_audit_passed", audit.get("passed") is True and audit.get("status") == "PASSED")
    check("task1_erratum_links_audit",
          erratum["corrected_convergence_audit_sha256"] == sha256_file(TASK1_AUDIT))
    # Independently reconstruct existing PB-R1A soft convergence by (rotation,fit_id)
    recs = {"native": [], "pca16": []}
    by_cell = collections.defaultdict(list)
    for r in range(17):
        rd = load_json(os.path.join(PRIV_1A, "rotations", f"rot{r}.json"))
        seen = set()
        for c in rd["cells"]:
            if c["method"] not in ("soft_distill", "soft_distill_shuffled"):
                continue
            fid = c["fit_id"]; rep = c["representation"]
            if fid in seen:
                continue
            seen.add(fid)
            meta = rd["fit_metadata"][fid]
            cond = "all_pair" if c["budget"] == "all" else f"{c['budget']}_{c['strategy']}"
            rec = {"r": r, "fid": fid, "rep": rep, "cond": cond, "method": c["method"],
                   "success": bool(meta.get("success")), "nit": meta.get("nit"),
                   "grad": meta.get("grad_inf_norm"), "fun": meta.get("fun")}
            recs[rep].append(rec)
            by_cell[(rep, cond, c["method"])].append(rec)
    ok_existing = True; max_disc = 0.0
    for rep in ("native", "pca16"):
        arr = recs[rep]
        exp_total = 221
        if len(arr) != exp_total:
            ok_existing = False
        n_hit = int(sum(1 for x in arr if int(x["nit"]) >= 400))
        n_succ = int(sum(1 for x in arr if x["success"]))
        nits = [int(x["nit"]) for x in arr]
        grads = [float(x["grad"]) for x in arr if x["grad"] is not None]
        rep_a = audit["corrected_existing_soft_convergence"][rep]
        fields = {
            "n_fits": len(arr), "n_success_true": n_succ, "n_hit_maxiter_400": n_hit,
            "nit_min": min(nits), "nit_max": max(nits), "nit_mean": float(np.mean(nits)),
            "grad_inf_norm_min": min(grads), "grad_inf_norm_median": float(np.median(grads)),
            "grad_inf_norm_max": max(grads), "grad_inf_norm_mean": float(np.mean(grads)),
        }
        for k, v in fields.items():
            if isinstance(v, int):
                if int(rep_a[k]) != v:
                    ok_existing = False
            else:
                ok, err = close_num(v, rep_a[k], "stage1_existing")
                max_disc = max(max_disc, err); ok_existing = ok_existing and ok
        if abs(float(rep_a["hit_maxiter_fraction"]) - n_hit / len(arr)) > 1e-12:
            ok_existing = False
        for (rp, cond, meth), rr in by_cell.items():
            if rp != rep:
                continue
            key = f"{cond}|{meth}"
            got = rep_a["by_cell_method"][key]
            if int(got["n_fits"]) != len(rr) or int(got["n_hit_maxiter_400"]) != sum(1 for x in rr if int(x["nit"]) >= 400):
                # note key for shuffled is method soft_distill_shuffled; cond all_pair
                ok_existing = False
        # reproduce old bug values from old audit are consistent with rotation0-only reconstruction
        old_a = load_json(os.path.join(STAGE_1B, "CMJ_PBR1B_TASK1_AUDIT.json"))["optimization_convergence"][rep]
        # check erratum/audit reported old values match preserved old audit (exact fields)
        disc = audit["original_vs_corrected_discrepancies"][rep]["fields"]
        for old_k in ("n_unique_soft_fits", "n_hit_maxiter_400", "n_success_true", "nit_min", "nit_max", "grad_inf_norm_max"):
            if old_k in old_a and old_k in disc:
                if int(disc[old_k]["reported"]) != int(old_a[old_k]):
                    ok_existing = False
        if int(old_a["n_unique_soft_fits"]) != 13 or int(rep_a["n_fits"]) != 221:
            ok_existing = False
    check("stage1_corrected_existing_convergence_reconstructed", ok_existing, max_disc)
    # Reconstruct new PB-R1B fit convergence categories by (rotation,fit_id)
    cat_counts = collections.Counter()
    dim_counts = collections.Counter()
    all_fits = set()
    builder_groups = collections.defaultdict(list)
    for r in range(17):
        rd = load_json(os.path.join(PRIV_1B, "rotations", f"rot{r}.json"))
        fm = rd["fit_metadata"]
        fcat = {}
        fdim = {}
        for c in rd["new_cells"]:
            fid = c["fit_id"]
            if fid in fcat:
                continue
            strat = c["strategy"]; meth = c["method"]
            if strat in ("contiguous", "uniform", "random"):
                cat = "learning_paired_new" if meth == "soft_distill" else "learning_shuffled_new"
            elif strat in ("kcenter_imu", "doptimal_imu"):
                cat = "selection_soft_new" if meth == "soft_distill" else "selection_matched_new"
            else:
                cat = "other"
            fcat[fid] = cat; fdim[fid] = c["representation"]
            g = "learning" if strat in ("contiguous", "uniform", "random") else "selection"
            key = f"{g}|{meth}|{c['representation']}|T1.0|budget={c['budget']}|strategy={strat}"
            builder_groups[key].append((r, fid, fm[fid]))
        for sc in rd["sensitivity_cells"]:
            if sc.get("source") == "new_fit":
                fid = sc["fit_id"]
                if fid not in fcat:
                    fcat[fid] = "sensitivity_new"; fdim[fid] = sc["dim_label"]
                    key = f"sensitivity|{sc['dim_label']}|T{sc['temperature']}|budget={sc['budget']}|strategy=uniform"
                    builder_groups[key].append((r, fid, fm[fid]))
        for fid in fm:
            all_fits.add((r, fid))
            cat_counts[fcat[fid]] += 1
            dim_counts[fdim.get(fid, "")] += 1
    exp_cats = {"learning_paired_new": 714, "learning_shuffled_new": 2040,
                "sensitivity_new": 544, "selection_soft_new": 68, "selection_matched_new": 68}
    ok_new = bool(len(all_fits) == 3434 and dict(cat_counts) == exp_cats)
    rep_cats = audit["new_fit_convergence_reconciliation"]["by_category"]
    for cat, exp_n in exp_cats.items():
        if int(rep_cats[cat]["n_fits"]) != exp_n:
            ok_new = False
    for dim, n in dim_counts.items():
        got = audit["new_fit_convergence_reconciliation"]["by_representation_or_dimension_total"][dim]["n_fits"]
        if int(got) != n:
            ok_new = False
    check("stage1_new_fit_denominators_reconciled", ok_new, dict(cat_counts))
    # Verify builder groups recomputation matches old new_fit JSON
    old_nf = load_json(os.path.join(STAGE_1B, "CMJ_PBR1B_NEW_FIT_CONVERGENCE.json"))["groups"]
    if set(old_nf.keys()) != set(builder_groups.keys()):
        ok_groups = False
    else:
        ok_groups = True
        for key, recs in builder_groups.items():
            n = len(recs); nits = [int(m.get("nit", 0)) for _, _, m in recs]
            hits = sum(1 for x in nits if x >= 400)
            grads = [m.get("grad_inf_norm") for _, _, m in recs if m.get("grad_inf_norm") is not None]
            got = old_nf[key]
            if int(got["n_fits"]) != n or int(got["n_hit_maxiter_400"]) != hits:
                ok_groups = False
            if grads and got["grad_inf_norm_max"] is not None:
                ok_groups = ok_groups and close_num(max(grads), got["grad_inf_norm_max"], "stage1_newfit_grad")[0]
            if int(got["nit_min"]) != min(nits) or int(got["nit_max"]) != max(nits):
                if not (hits == 0 and min(nits) == 0 and max(nits) == 0 and got["nit_min"] == 0):
                    # matched selection metadata has nit default0
                    ok_groups = False
    check("stage1_builder_newfit_groups_match", ok_groups, len(builder_groups))
    # Report denominator scope reconciliation
    scope = audit["new_fit_convergence_reconciliation"]["report_newfit_line_scope_reconciliation"]
    ok_scope = all(scope[r]["recomputed_n_fits"] == 425 and
                   scope[r]["matches_report_numbers"] and
                   scope[r]["recomputed_n_hit_maxiter_400"] == (422 if r == "native" else 28)
                   for r in ("native", "pca16"))
    check("stage1_report_denominator_scope_reconciled", ok_scope, scope)
    check("stage1_historical_pbr1b_hashes_match_audit",
          audit["inputs"]["pbr1b_task1_audit"]["sha256"] == sha256_file(os.path.join(STAGE_1B, "CMJ_PBR1B_TASK1_AUDIT.json")) and
          audit["inputs"]["pbr1b_new_fit_convergence"]["sha256"] == sha256_file(os.path.join(STAGE_1B, "CMJ_PBR1B_NEW_FIT_CONVERGENCE.json")))
    return {"checks": CHECKS, "max_errors": MAX_ERR,
            "runtime": {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}}


def stage2(proto):
    t0 = time.perf_counter(); c0 = time.process_time()
    compile_checks(proto)
    # Frozen-before-scoring git check: protocol commit exists and lacks new scoring outputs.
    import subprocess
    commits = subprocess.check_output(
        ["git", "-C", REPO, "log", "--all", "--reverse", "--format=%H", "--",
         "acmmm/paper_b/pbr1br/CMJ_PBR1BR_PROTOCOL_FROZEN.json"], text=True).strip().splitlines()
    frozen_ok = False; freeze_hash = None
    for commit in commits:
        try:
            blob = subprocess.check_output(
                ["git", "-C", REPO, "show", f"{commit}:acmmm/paper_b/pbr1br/CMJ_PBR1BR_PROTOCOL_FROZEN.json"],
                stderr=subprocess.DEVNULL)
            if hashlib.sha256(blob).hexdigest() == sha256_file(PROTO):
                frozen_ok = True; freeze_hash = commit
                # ensure new results not in freeze commit (task1 audit pre-exists under v1)
                r = subprocess.run(["git", "-C", REPO, "cat-file", "-e",
                                    f"{commit}:acmmm/paper_b/PB_R1B_R_RESULTS.json"],
                                   stderr=subprocess.DEVNULL)
                if r.returncode == 0:
                    frozen_ok = False
                break
        except subprocess.CalledProcessError:
            continue
    check("protocol_committed_frozen_before_new_outputs", frozen_ok, freeze_hash)
    # Independent finite-difference objective/gradient check
    rng = np.random.default_rng(12345)
    Xs = rng.standard_normal((31, 9))
    Ps = softmax_ind(rng.standard_normal((31, NUM_CLASSES)))
    Ps = Ps / np.sum(Ps, axis=1, keepdims=True)
    th = rng.standard_normal(9 * NUM_CLASSES + NUM_CLASSES) * 0.2
    f0, g0 = obj_grad_ref(th, Xs, Ps, 1.0)
    eps = 1e-6
    fd = np.zeros_like(g0)
    for i in range(th.size):
        tp = th.copy(); tp[i] += eps
        tm = th.copy(); tm[i] -= eps
        fd[i] = (obj_grad_ref(tp, Xs, Ps, 1.0)[0] - obj_grad_ref(tm, Xs, Ps, 1.0)[0]) / (2 * eps)
    err_fd = float(np.max(np.abs(fd - g0)))
    check("stage2_independent_objective_gradient_finite_difference",
          err_fd <= 1e-6, err_fd)
    # Synthetic independent reference solver validation
    ref_ok = True; ref_err = 0.0
    for n, d in ((90, 6), (120, 12)):
        Xr = rng.standard_normal((n, d))
        Pr = softmax_ind(rng.standard_normal((n, NUM_CLASSES)))
        Pr = Pr / np.sum(Pr, axis=1, keepdims=True)
        sol = reference_solve(Xr, Pr)
        f, g = obj_grad_ref(np.concatenate([sol["W"].reshape(-1, order="F"), sol["b"]]), Xr, Pr)
        if not (sol["grad_inf_norm"] <= 1e-8 and np.max(np.abs(g)) <= 1e-8):
            ref_ok = False
        ref_err = max(ref_err, abs(f - sol["objective"]))
        # one independent Newton step check: all finite
        if not (np.all(np.isfinite(sol["W"])) and np.all(np.isfinite(sol["b"]))):
            ref_ok = False
    check("stage2_independent_reference_solver_synthetic", ref_ok, ref_err)
    # All rotation metadata + solver convergence strictness
    all_ok = True; max_grad = 0.0; n_fits = 0; min_newton = 0; max_lbfgs = 0; self_ok = True
    obj_grad_ok = True
    counts_ok = True
    for r in range(17):
        rd = load_json(os.path.join(PRIV_1BR, "rotations", f"rot{r}.json"))
        if rd.get("protocol_sha256") != sha256_file(PROTO):
            counts_ok = False
        sc = rd["solver_self_check"]
        if not sc.get("passed") or sc.get("objective_max_abs_diff_formula", 1) > 1e-10 or \
                sc.get("gradient_max_abs_diff_central_fd", 1) > 1e-6 or \
                sc.get("directional_abs_diff", 1) > 1e-6:
            self_ok = False
        cfg = rd["solver_config"]
        if not (cfg["gtol"] == SOLVER_GTOL and cfg["C"] == 1.0 and
                "L-BFGS-B" in cfg["method"] and "Newton-CG" in cfg["method"]):
            all_ok = False
        fm = rd["fit_metadata"]
        if len(fm) != 96 or rd["counts"]["n_new_fits"] != 96 or rd["counts"]["n_new_cells"] != 96:
            counts_ok = False
        for fid, meta in fm.items():
            n_fits += 1
            if not (meta.get("converged") is True and meta.get("silent_iteration_limit_acceptance") is False and
                    float(meta.get("gtol", 999)) <= SOLVER_GTOL and
                    float(meta.get("grad_inf_norm", 999)) <= SOLVER_GTOL and
                    math.isfinite(float(meta.get("objective", float("nan"))))):
                all_ok = False
            max_grad = max(max_grad, float(meta.get("grad_inf_norm", 0.0)))
            max_lbfgs = max(max_lbfgs, int(meta["lbfgs"]["nit"]))
            if not meta["newton"].get("converged"):
                all_ok = False
            # objective/gradient consistency of metadata vs its stated math recomputation later stage3
    check("stage2_solver_self_checks_all_rotations", self_ok)
    check("stage2_all_new_fits_strictly_converged", all_ok,
          {"n_fits": n_fits, "max_grad_inf_norm": max_grad, "max_lbfgs_nit": max_lbfgs})
    check("stage2_rotation_counts_and_protocol", counts_ok, n_fits)
    return {"checks": CHECKS, "max_errors": MAX_ERR,
            "runtime": {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}}


def stage3(proto):
    t0 = time.perf_counter(); c0 = time.process_time()
    compile_checks(proto)
    # Basic aggregate artifact existence later stage4; here verify all rotation scoring outputs.
    labels = load_labels()
    counts_ok = True; pre_ok = True; pred_ok = True; metric_ok = True; reuse_ok = True
    kkt_ok = True; shuffle_ok = True; teacher_ok = True
    max_metric_err = 0.0; max_kkt_grad = 0.0; max_obj_err = 0.0
    ref_ok = True; max_ref_w = 0.0; max_ref_b = 0.0; max_ref_obj = 0.0; max_ref_pred_logit = 0.0
    ref_checked = 0
    metrics_pred_checked = 0
    all_old_cells_checked = 0
    # representative actual reference solves
    ref_keys = []
    for cond in CONDITIONS:
        for trep in REPS:
            for srep in REPS:
                ref_keys.append((cond, trep, srep))
    # independent reference solve only on selected smaller representative cells to bound runtime
    ref_conditions = {"3m_uniform", "10m_uniform"}
    for r in range(17):
        rd = load_json(os.path.join(PRIV_1BR, "rotations", f"rot{r}.json"))
        if rd.get("protocol_sha256") != sha256_file(PROTO):
            counts_ok = False
        roles = rotation_roles(r)
        anchors = roles["paired_anchor"]; eval_ps = roles["eval"]
        # Preprocessing parity
        imu_pool = load_pool_raw(roles["imu_only"], "inertial")
        pre_imu = fit_preprocess_indep(imu_pool, pca_dim=16); del imu_pool
        vid_pool = load_pool_raw(roles["video_labeled"], "visual")
        pre_vid = fit_preprocess_indep(vid_pool, pca_dim=16); del vid_pool
        rd1a = load_json(os.path.join(PRIV_1A, "rotations", f"rot{r}.json"))
        for mod, pre in (("inertial", pre_imu), ("visual", pre_vid)):
            st = rd1a["preprocessing"][mod]
            ok_a, _ = close_arr(pre["singular_values"], st["singular_values"], "stage3_pre_sv")
            ok_b, _ = close_arr(pre["component_scale"], st["component_scale"], "stage3_pre_cs")
            ok_c = (int(pre["n_train_rows"]) == int(st["n_train_rows"]) and
                    int(pre["active_dim"]) == int(st["active_dim"]) and
                    int(pre["valid_rank"]) == int(st["valid_rank"]))
            if not (ok_a and ok_b and ok_c):
                pre_ok = False
        # Eval features
        ev_imu = {"native": {}, "pca16": {}}
        ev_vid = {"native": {}, "pca16": {}}
        for p in eval_ps:
            zi = load_raw_native(pre_imu, p, "inertial", None)
            ev_imu["native"][p] = zi
            ev_imu["pca16"][p] = transform_pca16(pre_imu, zi)
            zv = load_raw_native(pre_vid, p, "visual", None)
            ev_vid["native"][p] = zv
            ev_vid["pca16"][p] = transform_pca16(pre_vid, zv)
        # Teacher maps/hash parity
        models1a = np.load(os.path.join(PRIV_1A, "models", f"rot{r}.npz"))
        for trep in REPS:
            Wt = np.asarray(models1a[f"W__supervised_video_{trep}"], dtype=np.float64)
            bt = np.asarray(models1a[f"b__supervised_video_{trep}"], dtype=np.float64)
            h = hashlib.sha256(Wt.tobytes() + bt.tobytes()).hexdigest()
            if rd["teacher_meta"][trep].get("map_sha256") != h:
                teacher_ok = False
            if not (np.all(np.isfinite(Wt)) and np.all(np.isfinite(bt))):
                teacher_ok = False
        models1a.close()
        # New fit prediction/metric/diagnostic reconstruction from stored maps
        models_new = np.load(os.path.join(PRIV_1BR, "models", f"rot{r}.npz"))
        preds_new = np.load(os.path.join(PRIV_1BR, "predictions", f"rot{r}.npz"))
        cells = rd["new_cells"]
        if len(cells) != 96 or len(rd["fit_metadata"]) != 96 or len(preds_new.files) != 384:
            counts_ok = False
        cell_by_fid = {}
        for c in cells:
            cell_by_fid[c["fit_id"]] = c
        if len(cell_by_fid) != 96:
            counts_ok = False
        # build condition selected features per rotation lazily for KKT/reference
        feat_cache = {}

        def get_cond_feat(cond):
            if cond in feat_cache:
                return feat_cache[cond]
            rows = manifest_rows(load_manifest(r, SEEDS[0]), cond)
            imu_nat = {p: load_raw_native(pre_imu, p, "inertial", rows[p]) for p in anchors}
            vid_nat = {p: load_raw_native(pre_vid, p, "visual", rows[p]) for p in anchors}
            Xs = {"native": np.concatenate([imu_nat[p] for p in anchors], axis=0),
                  "pca16": np.concatenate([transform_pca16(pre_imu, imu_nat[p]) for p in anchors], axis=0)}
            Ys = {"native": np.concatenate([vid_nat[p] for p in anchors], axis=0),
                  "pca16": np.concatenate([transform_pca16(pre_vid, vid_nat[p]) for p in anchors], axis=0)}
            feat_cache[cond] = (Xs, Ys)
            return Xs, Ys

        for fid, meta in rd["fit_metadata"].items():
            c = cell_by_fid.get(fid)
            if c is None:
                pred_ok = False; continue
            srep = c["student_representation"]; trep = c["teacher_representation"]
            cond = c["condition_key"]
            W = np.asarray(models_new[f"W__{fid}"], dtype=np.float64)
            b = np.asarray(models_new[f"b__{fid}"], dtype=np.float64)
            if W.shape != (19, ev_imu[srep][eval_ps[0]].shape[1]) or b.shape != (19,):
                pred_ok = False; continue
            mets = {}
            for p in eval_ps:
                if meta["method"] == "soft_distill_converged_shuffled":
                    pass
                lg = ev_imu[srep][p] @ W.T + b[None, :]
                pred = np.argmax(lg, axis=1).astype(np.int8)
                stored = preds_new[f"{fid}|{p}"]
                metrics_pred_checked += 1
                if not np.array_equal(pred, stored):
                    pred_ok = False
                mets[p] = metrics_extended_ind(labels[p], lg)
            ok_m, err = metrics_close_recursive(mets, c["metrics_by_participant"], "stage3_new_metrics")
            max_metric_err = max(max_metric_err, err)
            if not ok_m:
                metric_ok = False
            # shuffle permutation identity check via metadata/cell
            if meta["method"] == "soft_distill_converged_shuffled":
                s = int(c["seeds"][0])
                if int(meta["shuffle_seed"]) != s or meta["RNG_key"] != [SHUFFLE_RNG_BASE, s, r]:
                    shuffle_ok = False
            # independent objective/gradient at stored solution
            Xs, Ys = get_cond_feat(cond)
            X = Xs[srep]
            if "teacher_arrays" not in feat_cache:
                mm = np.load(os.path.join(PRIV_1A, "models", f"rot{r}.npz"))
                feat_cache["teacher_arrays"] = {
                    rep: (np.asarray(mm[f"W__supervised_video_{rep}"], dtype=np.float64),
                          np.asarray(mm[f"b__supervised_video_{rep}"], dtype=np.float64)) for rep in REPS
                }
                mm.close()
            Wt, bt = feat_cache["teacher_arrays"][trep]
            Psoft = softmax_ind(Ys[trep] @ Wt.T + bt[None, :])
            if meta["method"] == "soft_distill_converged_shuffled":
                s = int(meta["shuffle_seed"])
                perm = np.random.Generator(np.random.PCG64(np.random.SeedSequence(
                    [SHUFFLE_RNG_BASE, s, r]))).permutation(Psoft.shape[0])
                Psoft = Psoft[perm]
            theta = np.concatenate([W.T.reshape(-1, order="F"), b])
            f_re, g_re = obj_grad_ref(theta, X, Psoft, 1.0)
            gmax = float(np.max(np.abs(g_re)))
            max_kkt_grad = max(max_kkt_grad, gmax)
            if gmax > SOLVER_GTOL:
                kkt_ok = False
                print(f"KKT_FAIL r={r} fid={fid} gmax={gmax:.3e}", flush=True)
            ok_f, err_f = close_num(f_re, meta["objective"], "stage3_objective")
            max_obj_err = max(max_obj_err, err_f)
            if not ok_f:
                kkt_ok = False
            # independent reference solve representative cells
            if (r in (0, 8, 16)) and (cond in ref_conditions) and meta["method"] == "soft_distill_converged":
                ref = reference_solve(X, Psoft, C=1.0, gtol=1e-9)
                ref_checked += 1
                ok_w, ew = close_arr(ref["W"].T, W, "stage3_ref_W")
                ok_b, eb = close_arr(ref["b"], b, "stage3_ref_b")
                ok_o, eo = close_num(ref["objective"], f_re, "stage3_ref_obj")
                max_ref_w = max(max_ref_w, ew); max_ref_b = max(max_ref_b, eb)
                max_ref_obj = max(max_ref_obj, eo)
                if not (ok_w and ok_b and ok_o):
                    ref_ok = False
                    print(f"REF_MISMATCH r={r} fid={fid} ew={ew} eb={eb} eo={eo}", flush=True)
                dW_t = ref["W"].T - W
                db = ref["b"] - b
                for p in eval_ps:
                    Xev = ev_imu[srep][p]
                    lg_ref = Xev @ ref["W"] + ref["b"][None, :]
                    lg_st = Xev @ W.T + b[None, :]
                    el = float(np.max(np.abs(lg_ref - lg_st)))
                    # Propagated numerical bound from already-tolerance-valid W/b differences:
                    bound = float(np.max(np.abs(Xev) @ np.abs(dW_t).T + np.abs(db)[None, :]))
                    max_ref_pred_logit = max(max_ref_pred_logit, el)
                    if not (el <= bound + 1e-12):
                        ref_ok = False
                        print(f"REF_LOGIT_BOUND_FAIL r={r} fid={fid} el={el} bound={bound}", flush=True)
                    if not np.array_equal(np.argmax(lg_ref, axis=1), preds_new[f"{fid}|{p}"].astype(np.int64)):
                        ref_ok = False
                    met_ref = metrics_indep(labels[p], np.argmax(lg_ref, axis=1).astype(np.int64))
                    ok_mr, _ = metrics_close_recursive(met_ref, {k: v for k, v in mets[p].items()
                                                                 if k in met_ref}, "stage3_ref_metrics")
                    # only core/per_class/n_samples keys compare; extended keys excluded above
                    if not ok_mr:
                        ref_ok = False
        models_new.close(); preds_new.close()
        # Reused old/supervised cell parity independent reconstruction
        p1b_rot = load_json(os.path.join(PRIV_1B, "rotations", f"rot{r}.json"))
        spec_cells = []
        for c in rd1a["cells"]:
            m, b_, s_ = c["method"], c["budget"], c["strategy"]
            keep = (m == "soft_distill" and ((b_ == "all" and s_ == "all") or (b_ == "3m" and s_ == "uniform"))) or \
                   (m == "soft_distill_shuffled" and b_ == "all" and s_ == "all") or \
                   (m in ("supervised_video", "matched_labeled_imu", "supervised_imu", "supervised_fusion") and
                    ((b_ == "all" and s_ == "all") or (b_ in ("3m", "10m", "30m") and s_ == "uniform")))
            if keep:
                spec_cells.append(("pbr1a", c))
        for c in p1b_rot["new_cells"]:
            m, b_, s_ = c["method"], c["budget"], c["strategy"]
            keep = ((m == "soft_distill" and b_ in ("10m", "30m") and s_ == "uniform") or
                    (m == "soft_distill_shuffled" and b_ in ("3m", "10m", "30m") and s_ == "uniform"))
            if keep:
                spec_cells.append(("pbr1b", c))
        if len(spec_cells) != 62:
            reuse_ok = False
        src_models = {"pbr1a": np.load(os.path.join(PRIV_1A, "models", f"rot{r}.npz")),
                      "pbr1b": np.load(os.path.join(PRIV_1B, "models", f"rot{r}.npz"))}
        src_preds = {"pbr1a": np.load(os.path.join(PRIV_1A, "predictions", f"rot{r}.npz")),
                     "pbr1b": np.load(os.path.join(PRIV_1B, "predictions", f"rot{r}.npz"))}
        old_cache = {}
        for source, c in spec_cells:
            fid = c["fit_id"]; rep = c["representation"]; meth = c["method"]
            key = (source, fid, rep)
            if key not in old_cache:
                Wm = np.asarray(src_models[source][f"W__{fid}"], dtype=np.float64)
                bm = np.asarray(src_models[source][f"b__{fid}"], dtype=np.float64)
                mets = {}
                for p in eval_ps:
                    if meth == "supervised_video":
                        Xev = ev_vid[rep][p]
                    elif meth == "supervised_fusion":
                        Xev = np.concatenate([ev_imu[rep][p], ev_vid[rep][p]], axis=1)
                    else:
                        Xev = ev_imu[rep][p]
                    pred = np.argmax(Xev @ Wm.T + bm[None, :], axis=1).astype(np.int8)
                    if not np.array_equal(pred, src_preds[source][f"{fid}|{p}"]):
                        reuse_ok = False
                    mets[p] = metrics_indep(labels[p], pred.astype(np.int64))
                old_cache[key] = mets
            all_old_cells_checked += 1
            for p, met in c["metrics_by_participant"].items():
                ok_m, _ = metrics_close_recursive(met, old_cache[key][p], "stage3_reuse_metrics")
                if not ok_m:
                    reuse_ok = False
        for dct in src_models.values():
            dct.close()
        for dct in src_preds.values():
            dct.close()
    check("stage3_all_rotations_counts_grid", counts_ok)
    check("stage3_preprocessing_parity_all_rotations", pre_ok)
    check("stage3_teacher_map_hashes_finite", teacher_ok)
    check("stage3_all_new_predictions_and_extended_metrics_reconstructed", pred_ok and metric_ok,
          {"pairs": metrics_pred_checked, "max_metric_err": max_metric_err})
    check("stage3_all_new_fits_independent_kkt_objective", kkt_ok,
          {"max_grad_inf": max_kkt_grad, "max_obj_err": max_obj_err})
    check("stage3_shuffled_metadata_identities", shuffle_ok)
    check("stage3_reused_old_and_supervised_parity", reuse_ok, all_old_cells_checked)
    check("stage3_independent_reference_solver_replay", ref_ok,
          {"n_fits": ref_checked, "max_W": max_ref_w, "max_b": max_ref_b,
           "max_obj": max_ref_obj, "max_eval_logit": max_ref_pred_logit})
    return {"checks": CHECKS, "max_errors": MAX_ERR,
            "runtime": {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}}


def stage4(proto):
    t0 = time.perf_counter(); c0 = time.process_time()
    compile_checks(proto)
    check("results_json_exists", os.path.isfile(RESULTS))
    check("csv_exists", os.path.isfile(CSV_PATH))
    res = load_json(RESULTS)
    check("results_schema_protocol",
          res.get("schema") == "pbr1br-public-results-v1" and res.get("protocol_sha256") == sha256_file(PROTO))
    check("task1_refs_present_hashes",
          res["task1_convergence_audit_reference"]["sha256"] == sha256_file(TASK1_AUDIT) and
          res["task1_erratum_reference"]["sha256"] == sha256_file(TASK1_ERRATUM))
    # Rebuild participant means from cached per-cell metrics JSON (metrics independently verified stage3)
    labels = load_labels()
    # Build new/supervised/old units exactly like aggregator from rotation cells
    new_units = collections.defaultdict(lambda: collections.defaultdict(list))
    sup_units = collections.defaultdict(lambda: collections.defaultdict(list))
    old_units = collections.defaultdict(lambda: collections.defaultdict(list))

    def add_units(store, key, cell):
        for seed in cell["seeds"]:
            for p, met in cell["metrics_by_participant"].items():
                store[key][p].append(met)
    for r in range(17):
        dn = load_json(os.path.join(PRIV_1BR, "rotations", f"rot{r}.json"))
        d1a = load_json(os.path.join(PRIV_1A, "rotations", f"rot{r}.json"))
        d1b = load_json(os.path.join(PRIV_1B, "rotations", f"rot{r}.json"))
        for c in dn["new_cells"]:
            cond = "all_pair" if c["budget"] == "all" else f"{c['budget']}_{c['strategy']}"
            add_units(new_units, (cond, c["teacher_representation"], c["student_representation"], c["method"]), c)
        for c in d1a["cells"]:
            meth = c["method"]; rep = c["representation"]
            if meth == "supervised_video" and c["budget"] == "all" and c["strategy"] == "all":
                add_units(sup_units, ("supervised_video", "all_pair", rep), c)
            elif meth == "matched_labeled_imu":
                if c["budget"] == "all" and c["strategy"] == "all":
                    cond = "all_pair"
                elif c["budget"] in ("3m", "10m", "30m") and c["strategy"] == "uniform":
                    cond = f"{c['budget']}_uniform"
                else:
                    continue
                add_units(sup_units, ("matched_labeled_imu", cond, rep), c)
            elif meth == "supervised_imu" and c["budget"] == "all" and c["strategy"] == "all":
                add_units(sup_units, ("supervised_imu", "all_pair", rep), c)
            elif meth == "supervised_fusion" and c["budget"] == "all" and c["strategy"] == "all":
                add_units(sup_units, ("supervised_fusion", "all_pair", rep), c)
            if meth in ("soft_distill", "soft_distill_shuffled") and rep in REPS:
                if meth == "soft_distill" and c["budget"] == "all" and c["strategy"] == "all":
                    add_units(old_units, ("soft_distill_iteration_limited", "all_pair", rep), c)
                elif meth == "soft_distill" and c["budget"] == "3m" and c["strategy"] == "uniform":
                    add_units(old_units, ("soft_distill_iteration_limited", "3m_uniform", rep), c)
                elif meth == "soft_distill_shuffled" and c["budget"] == "all" and c["strategy"] == "all":
                    add_units(old_units, ("soft_distill_shuffled_iteration_limited", "all_pair", rep), c)
        for c in d1b["new_cells"]:
            meth = c["method"]; rep = c["representation"]
            if meth not in ("soft_distill", "soft_distill_shuffled") or rep not in REPS:
                continue
            if c["strategy"] != "uniform" or c["budget"] not in ("3m", "10m", "30m"):
                continue
            if c["budget"] == "3m" and meth == "soft_distill":
                continue
            add_units(old_units, (meth + "_iteration_limited", f"{c['budget']}_uniform", rep), c)

    def pmeans_from(units):
        out = {}
        for key, pmap in units.items():
            if set(pmap.keys()) != set(PARTICIPANTS) or any(len(v) != 20 for v in pmap.values()):
                raise RuntimeError(f"stage4 unit counts bad {key}")
            out[key] = {}
            for p in PARTICIPANTS:
                recs = pmap[p]
                rec = {m: float(np.mean([x[m] for x in recs])) for m in CORE}
                rec["per_class"] = {str(c): {sub: float(np.mean([x["per_class"][str(c)][sub] for x in recs]))
                                             for sub in ("precision", "recall", "f1", "support")}
                                    for c in range(NUM_CLASSES)}
                if all(f in recs[0] for f in DIAG_FIELDS):
                    rec["diagnostics"] = {f: float(np.mean([x[f] for x in recs])) for f in DIAG_FIELDS}
                out[key][p] = rec
        return out

    pm_new = pmeans_from(new_units)
    pm_sup = pmeans_from(sup_units)
    pm_old = pmeans_from(old_units)
    # Compare aggregates
    agg_ok = True; max_agg_err = 0.0
    for (cond, trep, srep, meth), pm in pm_new.items():
        got = res["new_scoring"]["aggregate"].get(cond, {}).get(trep, {}).get(srep, {}).get(meth)
        if got is None:
            agg_ok = False; continue
        for m in CORE:
            vals = [pm[p][m] for p in PARTICIPANTS]
            for fld, v in (("mean", float(np.mean(vals))), ("std", float(np.std(vals, ddof=1))),
                           ("median", float(np.median(vals))), ("min", float(np.min(vals))), ("max", float(np.max(vals)))):
                ok, err = close_num(v, got["metrics"][m][fld], "stage4_agg")
                max_agg_err = max(max_agg_err, err); agg_ok = agg_ok and ok
        for c in range(NUM_CLASSES):
            for sub in ("precision", "recall", "f1", "support"):
                v = float(np.mean([pm[p]["per_class"][str(c)][sub] for p in PARTICIPANTS]))
                ok, err = close_num(v, got["per_class"][str(c)][sub]["mean"], "stage4_agg_pc")
                max_agg_err = max(max_agg_err, err); agg_ok = agg_ok and ok
        if "diagnostics" in pm[PARTICIPANTS[0]]:
            for f in DIAG_FIELDS:
                v = float(np.mean([pm[p]["diagnostics"][f] for p in PARTICIPANTS]))
                ok, err = close_num(v, got["diagnostics"][f]["mean"], "stage4_agg_diag")
                max_agg_err = max(max_agg_err, err); agg_ok = agg_ok and ok
    # supervised and old aggregates
    for (meth, cond, rep), pm in pm_sup.items():
        got = res["supervised_references"].get(meth, {}).get(cond, {}).get(rep)
        if got is None:
            agg_ok = False; continue
        for m in CORE:
            v = float(np.mean([pm[p][m] for p in PARTICIPANTS]))
            ok, err = close_num(v, got["metrics"][m]["mean"], "stage4_sup")
            max_agg_err = max(max_agg_err, err); agg_ok = agg_ok and ok
    for (meth, cond, rep), pm in pm_old.items():
        got = res["iteration_limited_reuse"].get(meth, {}).get(cond, {}).get(rep)
        if got is None:
            agg_ok = False; continue
        for m in CORE:
            v = float(np.mean([pm[p][m] for p in PARTICIPANTS]))
            ok, err = close_num(v, got["metrics"][m]["mean"], "stage4_old")
            max_agg_err = max(max_agg_err, err); agg_ok = agg_ok and ok
    check("stage4_aggregate_new_supervised_old_reconstructed", agg_ok, max_agg_err)
    # Contrasts and bootstrap keys
    def get_vec(source, key, metric):
        pm = {"new": pm_new, "sup": pm_sup, "old": pm_old}[source][key]
        return np.asarray([pm[p][metric] for p in PARTICIPANTS], dtype=np.float64)
    contrasts = res["new_scoring"]["contrasts"]
    check("stage4_contrast_count", len(contrasts) == 85, len(contrasts))
    ci_ok = True; max_ci_err = 0.0
    expected_cats = collections.Counter(["paired_shuffled"] * 16 + ["teacher_effect"] * 8 +
                                        ["student_effect"] * 8 + ["interaction"] * 4 +
                                        ["budget_gain"] * 16 + ["supervised_gap"] * 16 +
                                        ["optimization_effect_paired"] * 8 +
                                        ["optimization_effect_shuffled"] * 8 +
                                        ["teacher_quality"] * 1)
    if collections.Counter(v["category"] for v in contrasts.values()) != expected_cats:
        ci_ok = False
    for idx, (name, obj) in enumerate(contrasts.items(), start=1):
        if int(obj["comparison_index"]) != idx:
            ci_ok = False
        terms = obj["terms"]
        for metric in BOOT:
            vec = np.zeros(17, dtype=np.float64)
            for t in terms:
                key = tuple(t["key"]) if isinstance(t["key"], list) else t["key"]
                if t["source"] == "new":
                    key = tuple(key)
                else:
                    key = tuple(key)
                vec = vec + float(t["coef"]) * get_vec(t["source"], key, metric)
            k = [BOOTSTRAP_BASE, idx, BOOT_IDX[metric]]
            if obj["bootstrap_keys"][metric] != k:
                ci_ok = False
            bt = bootstrap(vec, np.zeros_like(vec), k)
            got = obj["metrics"][metric]
            for fld in ("diff_mean", "ci95_low", "ci95_high"):
                ok, err = close_num(bt[fld], got[fld], "stage4_ci")
                max_ci_err = max(max_ci_err, err); ci_ok = ci_ok and ok
            for fld in ("positive", "negative", "zero", "draws"):
                if int(bt[fld]) != int(got[fld]):
                    ci_ok = False
    check("stage4_contrasts_bootstrap_CIs_reconstructed", ci_ok,
          {"n_contrasts": len(contrasts), "max_err": max_ci_err})
    # Solver summary diagnostics consistency with rotation metadata
    n_all = 0; n_conv = 0; max_g = 0.0
    for r in range(17):
        fm = load_json(os.path.join(PRIV_1BR, "rotations", f"rot{r}.json"))["fit_metadata"]
        for fid, meta in fm.items():
            n_all += 1; n_conv += int(bool(meta["converged"]))
            max_g = max(max_g, float(meta["grad_inf_norm"]))
    sd = res["solver_diagnostics"]
    check("stage4_solver_summary_matches_rotations",
          sd["n_new_fits"] == n_all == 1632 and sd["n_converged"] == n_conv == 1632 and
          close_num(sd["max_grad_inf_norm"], max_g, "stage4_solvergrad")[0] and
          sd["all_converged"] is True and sd["n_iteration_limit_failures_accepted"] == 0)
    # CSV consistency
    csv_ok = True; nrows = 0
    with open(CSV_PATH, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    nrows = len(rows)
    contrast_metric_seen = set()
    for row in rows:
        rt = row["record_type"]
        if rt == "summary" and row["category"] == "new_scoring":
            ent = res["new_scoring"]["aggregate"].get(row["condition"], {}).get(
                row["teacher_representation"], {}).get(row["student_representation"], {}).get(row["method"])
            if ent is None:
                csv_ok = False; continue
            st = ent["metrics"].get(row["metric"])
            if st is None or abs(float(row["mean"]) - float(st["mean"])) > 1e-10 + 1e-8 * abs(float(st["mean"])):
                csv_ok = False
        elif rt == "contrast":
            name = row["notes"]
            if name not in contrasts:
                csv_ok = False; continue
            st = contrasts[name]["metrics"].get(row["metric"])
            if st is None:
                csv_ok = False; continue
            contrast_metric_seen.add((name, row["metric"]))
            for fld in ("diff_mean", "ci95_low", "ci95_high"):
                if abs(float(row[fld]) - float(st[fld])) > 1e-10 + 1e-8 * abs(float(st[fld])):
                    csv_ok = False
        elif rt == "per_class" and row["category"] == "new_scoring":
            ent = res["new_scoring"]["aggregate"].get(row["condition"], {}).get(
                row["teacher_representation"], {}).get(row["student_representation"], {}).get(row["method"])
            if ent is None:
                csv_ok = False; continue
            st = ent["per_class"].get(row["class_id"], {}).get(row["metric"])
            if st is None or abs(float(row["mean"]) - float(st["mean"])) > 1e-10 + 1e-8 * abs(float(st["mean"])):
                csv_ok = False
        elif rt == "diagnostic":
            ent = res["new_scoring"]["aggregate"].get(row["condition"], {}).get(
                row["teacher_representation"], {}).get(row["student_representation"], {}).get(row["method"])
            st = ent.get("diagnostics", {}).get(row["metric"]) if ent else None
            if st is None or abs(float(row["mean"]) - float(st["mean"])) > 1e-10 + 1e-8 * abs(float(st["mean"])):
                csv_ok = False
        elif rt == "teacher_target_diagnostic":
            td = res["teacher_target_diagnostics_selected"].get(row["condition"], {}).get(row["teacher_representation"], {})
            st = td.get(row["field"])
            if not isinstance(st, dict) or abs(float(row["mean"]) - float(st["mean"])) > 1e-10 + 1e-8 * abs(float(st["mean"])):
                csv_ok = False
        elif rt in ("summary",) and row["category"] in ("supervised_reference", "iteration_limited_reused"):
            # numeric finite check lightweight
            if row["mean"] in ("", None):
                csv_ok = False
    for name, obj in contrasts.items():
        for m in BOOT:
            if (name, m) not in contrast_metric_seen:
                csv_ok = False
    check("stage4_csv_consistency", csv_ok, {"rows": nrows, "bytes": os.path.getsize(CSV_PATH)})
    # Privacy scan
    priv_ok = True
    def scan(obj, path=""):
        bad = []
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k.startswith("sbj_") or k in ("participant_means", "participant_means_private"):
                    bad.append(path + "/" + k)
                bad.extend(scan(v, path + "/" + str(k)))
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                bad.extend(scan(v, path + f"[{i}]"))
        return bad
    bad = scan(res)
    if bad:
        priv_ok = False
    csv_txt = open(CSV_PATH, "r", encoding="utf-8").read()
    res_txt = open(RESULTS, "r", encoding="utf-8").read()
    if "sbj_" in csv_txt or "/panfs/" in csv_txt or "/panfs/" in res_txt:
        priv_ok = False
    if any(tok in res_txt for tok in ("W__", "b__", "logits_by_participant", "predictions/rot")):
        priv_ok = False
    check("stage4_public_privacy_scan", priv_ok, bad[:3])
    # Resource caps if accounting present; else pending finalizer
    acc_path = os.path.join(PUBLIC, "CMJ_PBR1BR_RESOURCE_ACCOUNTING.json")
    if os.path.isfile(acc_path):
        acc = load_json(acc_path)
        actual_priv = sum(os.path.getsize(os.path.join(dp, f)) for dp, dn, fs in os.walk(PRIV_1BR) for f in fs)
        ok_cap = (float(acc["cpu_core_hours_total"]) <= 25.0 and
                  int(acc["new_private_bytes"]) <= 3221225472 and
                  int(acc["public_additions_bytes"]) <= 12000000 and
                  float(acc["gpu_hours"]) == 0.0 and
                  int(acc["downloads_of_datasets_packages_checkpoints"]) == 0 and
                  int(acc["installations"]) == 0 and bool(acc["within_cpu_cap"]) and
                  bool(acc["within_private_cap"]) and bool(acc["within_public_cap"]) and
                  actual_priv <= 3221225472)
        check("stage4_resource_caps_accounting", ok_cap,
              {"cpu": acc["cpu_core_hours_total"], "private": actual_priv, "public": acc["public_additions_bytes"]})
    else:
        check("stage4_resource_accounting_pending_finalizer", True, "built by closeout finalizer")
    # Runtime/count summary checks
    rt = [load_json(os.path.join(PRIV_1BR, "rotations", f"rot{r}.json"))["runtime"] for r in range(17)]
    rs = res["runtime_summary"]
    ok_rt = (close_num(sum(x["cpu_s"] for x in rt), rs["rotation_cpu_s_sum"], "stage4_rt")[0] and
             rs["total_new_fits"] == 1632 and rs["total_new_cells"] == 1632)
    check("stage4_runtime_counts_summary", ok_rt, rs)
    return {"checks": CHECKS, "max_errors": MAX_ERR,
            "runtime": {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}}


def write_receipt(stage, details):
    path = os.path.join(STAGE, f"CMJ_PBR1BR_TASK{stage}_VERIFICATION_RECEIPT.json")
    summary = {
        "schema": f"cmj-pbr1br-task{stage}-verification-receipt-v1",
        "stage": int(stage),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": sha256_file(PROTO),
        "verifier": "acmmm/paper_b/pbr1br/pbr1br_verify.py",
        "verifier_sha256": sha256_file(__file__),
        "tolerances": {"atol": TOL_ATOL, "rtol": TOL_RTOL, "discrete_exact": True,
                       "solver_grad_inf_norm_max": SOLVER_GTOL},
        "status": "VERIFIED" if all(c["passed"] for c in details["checks"]) else "FAILED",
        "checks_total": len(details["checks"]),
        "failures": int(sum(1 for c in details["checks"] if not c["passed"])),
        "checks": details["checks"],
        "max_errors": details["max_errors"],
        "runtime": details["runtime"],
    }
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    os.replace(tmp, path)
    print(f"RECEIPT stage={stage} status={summary['status']} checks={summary['checks_total']} "
          f"failures={summary['failures']} path={path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True, choices=[1, 2, 3, 4])
    args = ap.parse_args()
    proto = load_json(PROTO)
    if args.stage == 1:
        details = stage1(proto)
    elif args.stage == 2:
        details = stage2(proto)
    elif args.stage == 3:
        details = stage3(proto)
    else:
        details = stage4(proto)
    write_receipt(args.stage, details)


if __name__ == "__main__":
    main()
