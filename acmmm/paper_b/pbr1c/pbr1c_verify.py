#!/usr/bin/env python3
"""PB-R1C independent verifier (standalone; no production pbr1a/b/br/c imports).

Stages:
 1 Task1 teacher audit (training/weighting/scaling/probabilities/temperature)
 2 protocol freeze + solver objective/gradient/convergence checks
 3 all-rotation scoring artifacts, KKT gradient<=1e-8, variants, reference replay
 4 aggregate tables/contrasts/CIs/CSV/privacy/resources historical preservation
Tolerances: discrete exact; float64 atol=1e-8, rtol=1e-6; student solver grad_inf<=1e-8.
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

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NPY_DISABLE_CPU_FEATURES"] = "X86_V4,AVX512_ICL,AVX512_SPR"

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, precision_recall_fscore_support

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PUBLIC = os.path.join(REPO, "acmmm", "paper_b")
STAGE = os.path.join(PUBLIC, "pbr1c")
STAGE_1A = os.path.join(PUBLIC, "pbr1a")
STAGE_1B = os.path.join(PUBLIC, "pbr1b")
STAGE_1BR = os.path.join(PUBLIC, "pbr1br")
PAPER_B_PRIVATE = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
PBN3A = os.path.join(PAPER_B_PRIVATE, "pbn3a")
PBN3B = os.path.join(PAPER_B_PRIVATE, "pbn3b")
PRIV_1A = os.path.join(PAPER_B_PRIVATE, "pbr1a")
PRIV_1B = os.path.join(PAPER_B_PRIVATE, "pbr1b")
PRIV_1BR = os.path.join(PAPER_B_PRIVATE, "pbr1br")
PRIV_1C = os.path.join(PAPER_B_PRIVATE, "pbr1c")
PROTO = os.path.join(STAGE, "CMJ_PBR1C_PROTOCOL_FROZEN.json")
PROTO_1A = os.path.join(STAGE_1A, "CMJ_PBR1A_PROTOCOL_FROZEN.json")
PROTO_1B = os.path.join(STAGE_1B, "CMJ_PBR1B_PROTOCOL_FROZEN.json")
PROTO_1BR = os.path.join(STAGE_1BR, "CMJ_PBR1BR_PROTOCOL_FROZEN.json")
RESULTS = os.path.join(PUBLIC, "PB_R1C_RESULTS.json")
CSV_PATH = os.path.join(PUBLIC, "CMJ_PBR1C_COMPARISON_TABLE.csv")
TEACHER_AUDIT = os.path.join(STAGE, "CMJ_PBR1C_TEACHER_AUDIT.json")
ANNOTATION = os.path.join(PBN3A, "annotations", "60fps", "wear_split_1.json")
ANNOTATION_SHA = "83aac59f8a86d863ccd4dc23867bed59c9f6d2f97cb030937bcd33537ad8f793"
PBR1A_SHA = "97adb0d547cc42cdc06979514bb841ca5f5f11445155e3e4ea0c6f4124b91dbb"
PBR1B_SHA = "c414fe5ba0ae66f6ec92592e0d8f34e210cc114748b480f9c62a0ba973c71a13"
PBR1BR_SHA = "35beab7f83f005fbd42b8a2d3ddff141c9e3f23bb1e82283983e85ce694efc2e"
TOL_ATOL = 1e-8
TOL_RTOL = 1e-6
SOLVER_GTOL = 1e-8
PROB_CLIP = 1e-12
PARTICIPANTS = [f"sbj_{i}" for i in range(1, 18)]
SEEDS = [42, 1027, 3407, 67, 666]
ROLE_POSITIONS = {"imu_only": [1, 2, 3, 4, 5], "video_labeled": [6, 7, 8, 9, 10],
                  "paired_anchor": [11, 12, 13], "eval": [14, 15, 16, 17]}
ROLE_ORDER = ("imu_only", "video_labeled", "paired_anchor", "eval")
EXPECTED_T = {"sbj_1": 5554, "sbj_2": 7126, "sbj_3": 8340, "sbj_4": 6381, "sbj_5": 4299,
              "sbj_6": 5005, "sbj_7": 5704, "sbj_8": 4988, "sbj_9": 4330, "sbj_10": 7968,
              "sbj_11": 4442, "sbj_12": 6538, "sbj_13": 7954, "sbj_14": 6400, "sbj_15": 5204,
              "sbj_16": 7018, "sbj_17": 6180}
NUM_CLASSES = 19
LABELS_ALL = list(range(NUM_CLASSES))
CONDITIONS = ["3m_uniform", "10m_uniform", "30m_uniform", "all_pair"]
STUDENT_REPS = ["native", "pca16"]
TEACHERS = ["native", "pca16_unscaled", "pca16_standardized", "pca32_standardized"]
TEACHERS3 = ["native", "pca16_standardized"]
VARIANTS3 = ["hard_pseudo_labels", "source_crossfit_temperature", "bidirectional_bg_logit_match"]
BOOT_METRICS = ["macro_f1", "foreground_macro_f1", "balanced_accuracy",
                "nll", "brier", "entropy", "background_mass"]
CORE_METRICS = ["macro_f1", "balanced_accuracy", "foreground_macro_f1", "accuracy",
                "nll", "brier", "entropy", "background_mass", "predicted_background_fraction",
                "ece_10bin"]
BOOTSTRAP_BASE = 20261229
SHUFFLE_RNG_BASE = 2028
BLOCK_ROWS = 10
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
    e = abs(float(a) - float(b))
    if name:
        update_err(name, e)
    return bool(e <= atol + rtol * abs(float(b))), e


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
    d = np.abs(af - bf)
    e = float(np.max(d)) if d.size else 0.0
    if name:
        update_err(name, e)
    return bool(np.all(d <= atol + rtol * np.abs(bf))), e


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


def softmax(z):
    z = np.asarray(z, dtype=np.float64)
    m = np.max(z, axis=1, keepdims=True)
    e = np.exp(z - m)
    return e / np.sum(e, axis=1, keepdims=True)


def metrics_indep(y, pred):
    p, r, f1, sup = precision_recall_fscore_support(y, pred, labels=LABELS_ALL, average=None, zero_division=0)
    return {"macro_f1": float(np.mean(f1)), "foreground_macro_f1": float(np.mean(f1[1:])),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "accuracy": float(np.mean(y == pred)),
            "per_class": {str(c): {"precision": float(p[c]), "recall": float(r[c]),
                                   "f1": float(f1[c]), "support": int(sup[c])} for c in LABELS_ALL},
            "n_samples": int(len(y))}


def prob_metrics(y, Q):
    y = np.asarray(y, dtype=np.int64); Q = np.asarray(Q, dtype=np.float64)
    pred = np.argmax(Q, axis=1).astype(np.int64)
    met = metrics_indep(y, pred)
    n = y.shape[0]; idx = np.arange(n)
    met["nll"] = float(-np.mean(np.log(np.maximum(Q[idx, y], PROB_CLIP))))
    onehot = np.zeros_like(Q); onehot[idx, y] = 1.0
    met["brier"] = float(np.mean(np.sum((Q - onehot) ** 2, axis=1)))
    ent = -np.sum(Q * np.log(np.maximum(Q, PROB_CLIP)), axis=1)
    met["entropy"] = float(np.mean(ent) / math.log(NUM_CLASSES))
    met["background_mass"] = float(np.mean(Q[:, 0]))
    met["entropy_nats"] = float(np.mean(ent))
    met["predicted_background_fraction"] = float(np.mean(pred == 0))
    met["true_background_fraction"] = float(np.mean(y == 0))
    met["mean_max_prob"] = float(np.mean(np.max(Q, axis=1)))
    counts = np.bincount(pred, minlength=NUM_CLASSES).astype(float)
    prob = counts / max(counts.sum(), 1.0); nz = prob > 0
    entp = float(-np.sum(prob[nz] * np.log(prob[nz]))) if np.any(nz) else 0.0
    met["predicted_foreground_classes_present"] = int(np.count_nonzero(counts[1:]))
    met["predicted_effective_classes"] = float(np.exp(entp))
    met["predicted_max_class_share"] = float(np.max(prob))
    conf = np.max(Q, axis=1); correct = (pred == y).astype(float)
    ece = 0.0; edges = np.linspace(0, 1, 11)
    for j in range(10):
        lo, hi = edges[j], edges[j + 1]
        mask = (conf >= lo) & ((conf <= hi) if j == 9 else (conf < hi))
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))
    met["ece_10bin"] = float(ece)
    return met


def prob_metrics_logits(y, logits):
    return prob_metrics(y, softmax(logits))


def metrics_recursive(a, b, name, atol=TOL_ATOL, rtol=TOL_RTOL):
    ok = True; maxd = 0.0
    if isinstance(b, dict):
        if not isinstance(a, dict) or set(a.keys()) != set(b.keys()):
            return False, float("inf")
        for k in b:
            o, d = metrics_recursive(a[k], b[k], name, atol, rtol)
            ok = ok and o; maxd = max(maxd, d)
        return ok, maxd
    if isinstance(b, (list, tuple)):
        if not isinstance(a, (list, tuple)) or len(a) != len(b):
            return False, float("inf")
        for x, y in zip(a, b):
            o, d = metrics_recursive(x, y, name, atol, rtol)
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


def bootstrap(vec, key):
    vec = np.asarray(vec, dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(x) for x in key])))
    idx = rng.integers(0, 17, size=(10000, 17))
    draws = vec[idx].mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975], method="linear")
    return {"diff_mean": float(vec.mean()), "ci95_low": float(lo), "ci95_high": float(hi),
            "positive": int(np.sum(vec > 0)), "negative": int(np.sum(vec < 0)),
            "zero": int(np.sum(vec == 0)), "draws": 10000}


# ---------- independent preprocessing / feature transforms ----------
def fit_preprocess(pool_arrays, pca_dim=16):
    D = pool_arrays[0].shape[1]
    N = sum(a.shape[0] for a in pool_arrays)
    s1 = np.zeros(D); s2 = np.zeros(D)
    for a in pool_arrays:
        a = np.asarray(a, dtype=np.float64)
        s1 += np.sum(a, axis=0); s2 += np.sum(a * a, axis=0)
    mean = s1 / N; var = np.maximum(s2 / N - mean * mean, 0.0); scale = np.sqrt(var)
    active = np.flatnonzero(scale > 1e-12); scale_out = scale.copy(); scale_out[scale <= 1e-12] = 1.0
    G = np.zeros((len(active), len(active)))
    for a in pool_arrays:
        X = (np.asarray(a, dtype=np.float64)[:, active] - mean[active]) / scale_out[active]
        G += X.T @ X
    G /= N
    ev, V = np.linalg.eigh(0.5 * (G + G.T))
    order = np.argsort(ev)[::-1]; ev = np.maximum(ev[order], 0.0); V = V[:, order]
    svals = np.sqrt(ev); smax = float(svals[0]) if svals.size else 0.0
    rtol = max(N, len(active)) * np.finfo(np.float64).eps * smax
    valid = int(np.count_nonzero(svals > rtol)) if smax > 0 else 0
    keep = min(int(pca_dim), valid, len(active))
    comps = np.zeros((D, int(pca_dim))); cmean = np.zeros(int(pca_dim))
    cscale = np.ones(int(pca_dim)); svo = np.zeros(int(pca_dim))
    for j in range(keep):
        v = V[:, j].copy(); idx = int(np.argmax(np.abs(v)))
        if v[idx] < 0:
            v = -v
        comps[active, j] = v; svo[j] = svals[j]
    pm = np.zeros(int(pca_dim)); ps = np.zeros(int(pca_dim))
    for a in pool_arrays:
        X = (np.asarray(a, dtype=np.float64) - mean) / scale_out
        P = X @ comps
        pm += np.sum(P, axis=0); ps += np.sum(P * P, axis=0)
    pm /= N; pv = np.maximum(ps / N - pm * pm, 0.0)
    cs = np.maximum(np.sqrt(pv), 1e-12); cs[keep:] = 1.0; pm[keep:] = 0.0
    return {"mean": mean, "scale": scale_out, "components": comps,
            "component_mean": pm, "component_scale": cs, "singular_values": svo,
            "n_train_rows": N, "active_dim": int(len(active)), "valid_rank": int(valid),
            "kept_components": int(keep), "rank_tolerance": float(rtol)}


def transform_native(pre, raw):
    return (np.asarray(raw, dtype=np.float64) - pre["mean"]) / pre["scale"]


def transform_teacher_rep(pre, Z, rep):
    if rep == "native":
        return Z
    if rep == "pca16_unscaled":
        P = Z @ pre["components"][:, :16]
        return P - pre["component_mean"][:16]
    if rep == "pca16_standardized":
        P = Z @ pre["components"][:, :16]
        return (P - pre["component_mean"][:16]) / pre["component_scale"][:16]
    if rep == "pca32_standardized":
        P = Z @ pre["components"][:, :32]
        return (P - pre["component_mean"]) / pre["component_scale"]
    raise ValueError(rep)


def transform_student_pca16(pre, Z):
    return ((Z @ pre["components"]) - pre["component_mean"]) / pre["component_scale"]


def load_pool_raw(participants, mod):
    arrs = []
    for p in participants:
        raw = np.load(feature_path(p, mod), allow_pickle=False, mmap_mode="r")
        arrs.append(np.asarray(raw[::2, :], dtype=np.float64)); del raw
    return arrs


def load_sampled_native(pre, p, mod, rows=None):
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


def load_manifest(r, seed=42):
    return load_json(os.path.join(PRIV_1A, "manifests", f"rot{r}_seed{seed}.json"))


# ---------- independent objective / reference solver ----------
def obj_grad_ref(theta, X, P, C=1.0):
    X = np.asarray(X, dtype=np.float64); P = np.asarray(P, dtype=np.float64)
    n, d = X.shape; k = NUM_CLASSES
    W = theta[: d * k].reshape(d, k, order="F"); b = theta[d * k:]
    Z = X @ W + b[None, :]
    m = np.max(Z, axis=1, keepdims=True)
    e = np.exp(Z - m); s = np.sum(e, axis=1, keepdims=True); Q = e / s
    lse = m[:, 0] + np.log(s[:, 0])
    loss = 0.5 * float(np.sum(W * W)) + float(C) * float(np.sum(lse - np.sum(P * Z, axis=1)))
    D = Q - P
    gW = W + float(C) * (X.T @ D); gb = float(C) * np.sum(D, axis=0)
    return float(loss), np.concatenate([gW.reshape(-1, order="F"), gb])


def _rg_unpack(theta, d):
    k = NUM_CLASSES
    W = theta[: d * k].reshape(d, k, order="F")
    return W, np.concatenate([theta[d * k:], np.zeros(1)])


def _rg_objgrad(theta, Z, P, C=1.0):
    n, d = Z.shape; k = NUM_CLASSES; kk = k - 1
    W, b = _rg_unpack(theta, d)
    lg = Z @ W + b[None, :]; mx = np.max(lg, axis=1, keepdims=True)
    e = np.exp(lg - mx); s = np.sum(e, axis=1); Q = e / s[:, None]
    lse = mx[:, 0] + np.log(s)
    f = 0.5 * float(np.sum(W * W)) + float(C) * float(np.sum(lse - np.sum(P * lg, axis=1)))
    D = Q - P; gW = W + float(C) * (Z.T @ D); gb = float(C) * np.sum(D, axis=0)
    return float(f), np.concatenate([gW.reshape(-1, order="F"), gb[:kk]]), np.concatenate([gW.reshape(-1, order="F"), gb])


def _rg_hessp(theta, Z, C, v, Qs):
    n, d = Z.shape; k = NUM_CLASSES; kk = k - 1
    dW = v[: d * k].reshape(d, k, order="F")
    dbf = np.concatenate([v[d * k:], np.zeros(1)])
    U = Z @ dW + dbf[None, :]
    V = Qs * (U - np.sum(Qs * U, axis=1, keepdims=True))
    hW = dW + float(C) * (Z.T @ V); hb = float(C) * np.sum(V, axis=0)
    return np.concatenate([hW.reshape(-1, order="F"), hb[:kk]])


def reference_solve(X, P, C=1.0, gtol=1e-9):
    X = np.asarray(X, dtype=np.float64); P = np.asarray(P, dtype=np.float64)
    P = P / np.sum(P, axis=1, keepdims=True)
    n, d = X.shape; k = NUM_CLASSES; kk = k - 1
    G = X.T @ X; _, Qeig = np.linalg.eigh(0.5 * (G + G.T)); Z = X @ Qeig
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
    for _it in range(20):
        if float(np.max(np.abs(full))) <= gtol:
            break
        W, b = _rg_unpack(theta, d)
        Qs = softmax(Z @ W + b[None, :])
        Z2 = Z * Z; diagpart = Z2.T @ Qs
        offs = np.empty((d, k, k))
        for j in range(d):
            Qw = Qs * Z2[:, j][:, None]; offs[j] = Qw.T @ Qs
        blocks = -C * offs; idx = np.arange(k); blocks[:, idx, idx] += 1.0 + C * diagpart
        invblocks = np.linalg.inv(blocks)
        Bfull = C * (np.diag(np.sum(Qs, axis=0)) - Qs.T @ Qs)
        invb = np.linalg.inv(Bfull[:kk, :kk] + 1e-12 * np.eye(kk))

        def pre(v):
            dW = v[: d * k].reshape(d, k, order="F"); db = v[d * k:]
            outW = np.einsum("dij,dj->di", invblocks, dW)
            return np.concatenate([outW.reshape(-1, order="F"), invb @ db])
        x = np.zeros_like(g); r = -g.copy(); z = pre(r); p = z.copy(); rz = float(r @ z)
        r0 = float(np.linalg.norm(r))
        for _cg in range(120):
            Ap = _rg_hessp(theta, Z, C, p, Qs); den = float(p @ Ap)
            if den <= 0:
                break
            al = rz / den; x = x + al * p; r = r - al * Ap
            if float(np.linalg.norm(r)) <= max(1e-5 * r0, 1e-12):
                break
            z = pre(r); rzn = float(r @ z)
            if rz == 0:
                break
            p = z + (rzn / rz) * p; rz = rzn
        gd = float(g @ x)
        if not math.isfinite(gd) or gd >= 0:
            x = -pre(g); gd = float(g @ x)
        step = 1.0; ok = False
        for _ in range(50):
            th2 = theta + step * x
            f2, g2, full2 = _rg_objgrad(th2, Z, P, C)
            if math.isfinite(f2) and f2 <= f + 1e-4 * step * gd + 1e-13 * max(1.0, abs(f)):
                theta, f, g, full = th2, f2, g2, full2; ok = True; break
            step *= 0.5
        if not ok:
            raise RuntimeError("reference line search failure")
    Wv, b = _rg_unpack(theta, d); Worig = Qeig @ Wv
    logits = X @ Worig + b[None, :]; Q = softmax(logits)
    idx = np.arange(n)
    f_orig = 0.5 * float(np.sum(Worig * Worig)) + C * float(np.sum(
        -np.log(np.maximum(Q[idx, P.argmax(1)] if False else np.sum(P * 0, axis=1), 1.0))))
    # recompute objective properly
    mx = np.max(logits, axis=1, keepdims=True); e = np.exp(logits - mx); s = np.sum(e, axis=1, keepdims=True)
    lse = mx[:, 0] + np.log(s[:, 0])
    f_orig = 0.5 * float(np.sum(Worig * Worig)) + C * float(np.sum(lse - np.sum(P * logits, axis=1)))
    D = Q - P; gW = Worig + C * (X.T @ D); gb = C * np.sum(D, axis=0)
    full_orig = np.concatenate([gW.reshape(-1, order="F"), gb])
    if float(np.max(np.abs(full_orig))) > 1e-8:
        raise RuntimeError(f"reference solver gradient {np.max(np.abs(full_orig)):.3e}")
    return {"W": Worig, "b": b, "objective": float(f_orig),
            "grad_inf_norm": float(np.max(np.abs(full_orig)))}


def compile_checks(proto):
    check("protocol_status_frozen", proto.get("status") == "FROZEN_BEFORE_SCORING", sha256_file(PROTO))
    pins_ok = True; bad = []
    for rel, sha in proto["pinned_code_sha256"].items():
        p = os.path.join(REPO, rel)
        if not os.path.isfile(p) or sha256_file(p) != sha:
            pins_ok = False; bad.append(rel)
    check("pinned_code_hashes_match", pins_ok, bad)
    check("pbr1a_protocol_hash_preserved", sha256_file(PROTO_1A) == PBR1A_SHA)
    check("pbr1b_protocol_hash_preserved", sha256_file(PROTO_1B) == PBR1B_SHA)
    check("pbr1br_protocol_hash_preserved", sha256_file(PROTO_1BR) == PBR1BR_SHA)
    hist_ok = True
    for rel, sha in proto["prerequisites"]["pbr1br_historical_outputs_sha256_preserved"].items():
        p = os.path.join(REPO, rel)
        if not os.path.isfile(p) or sha256_file(p) != sha:
            hist_ok = False
    check("historical_pbr1br_outputs_preserved", hist_ok,
          len(proto["prerequisites"]["pbr1br_historical_outputs_sha256_preserved"]))
    ph = proto.get("protocol_history", {})
    for tag in ("v1", "v2", "v3", "v4", "v5"):
        if ph.get(f"{tag}_preserved_path") and ph.get(f"{tag}_sha256"):
            pp = os.path.join(REPO, ph[f"{tag}_preserved_path"])
            check(f"protocol_{tag}_preserved_hash",
                  os.path.isfile(pp) and sha256_file(pp) == ph[f"{tag}_sha256"],
                  ph.get(f"{tag}_sha256"))
    import ast
    tree = ast.parse(open(__file__, "r", encoding="utf-8").read())
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
    check("verifier_has_no_production_imports",
          not any(x.startswith(("pbr1a_", "pbr1b_", "pbr1br_", "pbr1c_")) for x in imports), sorted(imports))
    check("deterministic_blas_environment",
          os.environ.get("OPENBLAS_CORETYPE") == "Haswell" and
          os.environ.get("FLEXIBLAS") == "openblas" and
          os.environ.get("NPY_DISABLE_CPU_FEATURES") == "X86_V4,AVX512_ICL,AVX512_SPR" and
          os.environ.get("OMP_NUM_THREADS") == "1" and
          os.environ.get("OPENBLAS_NUM_THREADS") == "1" and
          os.environ.get("MKL_NUM_THREADS") == "1",
          {k: os.environ.get(k) for k in ("OPENBLAS_CORETYPE", "FLEXIBLAS", "NPY_DISABLE_CPU_FEATURES",
                                           "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})


def fit_temperature_ref(logits, y):
    logits = np.asarray(logits, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    idx = np.arange(logits.shape[0])
    bmin, bmax = 1.0 / 20.0, 1.0 / 0.05

    def nll(beta):
        Q = softmax(logits * float(beta))
        return float(-np.mean(np.log(np.maximum(Q[idx, y], PROB_CLIP))))
    res = minimize_scalar(nll, bounds=(bmin, bmax), method="bounded", options={"xatol": 1e-10})
    return 1.0 / float(res.x)


def target_diag_ref(P):
    P = np.asarray(P, dtype=np.float64); n = P.shape[0]
    ent = -np.sum(P * np.log(np.maximum(P, PROB_CLIP)), axis=1)
    hard = np.argmax(P, axis=1); counts = np.bincount(hard, minlength=NUM_CLASSES)
    return {
        "n_rows": int(n), "mean_soft_background_prob": float(np.mean(P[:, 0])),
        "mean_soft_foreground_mass": float(1.0 - np.mean(P[:, 0])),
        "mean_normalized_entropy": float(np.mean(ent) / math.log(NUM_CLASSES)),
        "effective_classes_from_mean_entropy": float(np.exp(float(np.mean(ent)))),
        "mean_max_prob": float(np.mean(np.max(P, axis=1))),
        "fraction_rows_soft_bg_gt_0.5": float(np.mean(P[:, 0] > 0.5)),
        "fraction_rows_soft_bg_gt_0.9": float(np.mean(P[:, 0] > 0.9)),
        "hard_argmax_background_fraction": float(np.mean(hard == 0)),
        "hard_argmax_foreground_classes_present": int(np.count_nonzero(counts[1:])),
        "hard_argmax_classes_present": int(np.count_nonzero(counts)),
        "hard_argmax_max_class_fraction": float(np.max(counts) / max(n, 1)),
    }


def stage1(proto):
    t0 = time.perf_counter(); c0 = time.process_time()
    compile_checks(proto)
    check("teacher_audit_exists", os.path.isfile(TEACHER_AUDIT))
    audit = load_json(TEACHER_AUDIT)
    check("teacher_audit_passed", audit.get("passed") is True and audit.get("status") == "PASSED")
    env_expected = {"OPENBLAS_CORETYPE": "Haswell", "FLEXIBLAS": "openblas",
                    "NPY_DISABLE_CPU_FEATURES": "X86_V4,AVX512_ICL,AVX512_SPR",
                    "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    audit_env_ok = True
    if any(audit.get("numerical_environment", {}).get(k) != v for k, v in env_expected.items()):
        audit_env_ok = False
    labels = load_labels()
    official_ok = True; new_refit_ok = True; map_hash_ok = True; pred_supervised_ok = True
    old_diag_recorded_ok = True; training_cfg_ok = True
    max_w_err = 0.0; max_b_err = 0.0
    max_old_refit_w_diag = 0.0; max_old_refit_b_diag = 0.0
    metrics_ok = True; max_metric_err = 0.0
    scaling_ok = True; weight_ok = True; temp_ok = True; anchor_ok = True
    source_metrics_accum = {rep: collections.defaultdict(list) for rep in TEACHERS}
    eval_metrics_accum = {rep: collections.defaultdict(list) for rep in TEACHERS}
    raw_grad_accum = {rep: [] for rep in TEACHERS}
    scaled_grad_accum = {rep: [] for rep in TEACHERS}
    temp_accum = {rep: [] for rep in TEACHERS3}
    bg_accum = {cond: collections.defaultdict(list) for cond in CONDITIONS}
    all_priv = {}
    for r in range(17):
        rd = load_json(os.path.join(PRIV_1C, "teachers", f"rot{r}.json"))
        if any(rd.get("numerical_environment", {}).get(k) != v for k, v in env_expected.items()):
            audit_env_ok = False
        all_priv[r] = rd
        roles = rotation_roles(r); video_ps = roles["video_labeled"]; eval_ps = roles["eval"]; anchors = roles["paired_anchor"]
        pool_raw = load_pool_raw(video_ps, "visual")
        pre = fit_preprocess(pool_raw, pca_dim=32)
        r1a = load_json(os.path.join(PRIV_1A, "rotations", f"rot{r}.json"))
        st = r1a["preprocessing"]["visual"]
        ok_sv, _ = close_arr(pre["singular_values"][:16], st["singular_values"], "stage1_pre_sv")
        ok_cs, _ = close_arr(pre["component_scale"][:16], st["component_scale"], "stage1_pre_cs")
        ok_int = (int(pre["n_train_rows"]) == int(st["n_train_rows"]) and
                  int(pre["active_dim"]) == int(st["active_dim"]) and
                  int(pre["valid_rank"]) == int(st["valid_rank"]))
        if not (ok_sv and ok_cs and ok_int):
            scaling_ok = False
        sc = rd["preprocessing_scaling"]
        sv = pre["singular_values"]; cs = pre["component_scale"]
        ok1, e1 = close_arr(sc["pca_singular_values_top32"], sv, "stage1_scale_sv")
        ok2, e2 = close_arr(sc["pca_component_scales_top32"], cs, "stage1_scale_cs")
        evr16 = float(np.sum(sv[:16] ** 2) / pre["active_dim"])
        evr32 = float(np.sum(sv[:32] ** 2) / pre["active_dim"])
        ok3, _ = close_num(evr16, sc["pca_explained_variance_ratio_top16"], "stage1_scale_evr")
        ok4, _ = close_num(evr32, sc["pca_explained_variance_ratio_top32"], "stage1_scale_evr")
        ok5, _ = close_num((sv[0] ** 2) / max(sv[15] ** 2, 1e-300),
                           sc["pca16_unscaled_cov_condition"], "stage1_scale_cond")
        if not (ok1 and ok2 and ok3 and ok4 and ok5):
            scaling_ok = False
        # weights
        y_by_p = {p: labels[p] for p in video_ps}
        y_source = np.concatenate([y_by_p[p] for p in video_ps])
        n_source = len(y_source); counts = np.bincount(y_source, minlength=19)
        sw_classes = n_source / (19 * np.maximum(counts, 1))
        wa = rd["weighting"]
        if int(wa["n_source_rows"]) != n_source or int(wa["classes_present_19"]) != int(np.count_nonzero(counts)):
            weight_ok = False
        for c in range(19):
            if int(wa["class_counts_19"][str(c)]) != int(counts[c]):
                weight_ok = False
            ok, _ = close_num(sw_classes[c], wa["class_weights_19"][str(c)], "stage1_weight")
            if not ok:
                weight_ok = False
        sw = sw_classes[y_source]
        # Refit all four teachers. Inherited native/PCA16-standardized official maps are
        # verified against PB-R1A maps; their loose-tolerance sklearn refit is diagnostic.
        # New teacher representations are verified by strict independent refit parity.
        X_by_rep = {}
        tm = np.load(os.path.join(PRIV_1C, "teachers", f"rot{r}.npz"))
        p1a_models = np.load(os.path.join(PRIV_1A, "models", f"rot{r}.npz"))
        p1a_preds = np.load(os.path.join(PRIV_1A, "predictions", f"rot{r}.npz"))
        for rep in TEACHERS:
            X = np.concatenate([transform_teacher_rep(pre, transform_native(pre, raw), rep) for raw in pool_raw], axis=0)
            X_by_rep[rep] = X
            clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=3000, tol=1e-4,
                                     class_weight="balanced", fit_intercept=True).fit(X, y_source)
            Wf = clf.coef_; bf = clf.intercept_
            Ws = np.asarray(tm[f"W__{rep}"], dtype=np.float64)
            bs = np.asarray(tm[f"b__{rep}"], dtype=np.float64)
            mh = hashlib.sha256(Ws.tobytes() + bs.tobytes()).hexdigest()
            if mh != rd["teachers"][rep]["map_sha256"]:
                map_hash_ok = False
            tcfg = rd["teachers"][rep]["training"].get("config", {})
            if not (tcfg.get("C") == 1.0 and tcfg.get("solver") == "lbfgs" and
                    int(tcfg.get("max_iter", -1)) == 3000 and float(tcfg.get("tol", -1)) == 1e-4 and
                    tcfg.get("class_weight") == "balanced" and tcfg.get("fit_intercept") is True and
                    rd["teachers"][rep]["training"].get("converged") is True and
                    rd["teachers"][rep]["training"].get("classes_all19") is True):
                training_cfg_ok = False
            if rep in ("native", "pca16_standardized"):
                stored_rep = "native" if rep == "native" else "pca16"
                W_old = np.asarray(p1a_models[f"W__supervised_video_{stored_rep}"], dtype=np.float64)
                b_old = np.asarray(p1a_models[f"b__supervised_video_{stored_rep}"], dtype=np.float64)
                ok_ow, _ = close_arr(Ws, W_old, "stage1_official_pb1a_W")
                ok_ob, _ = close_arr(bs, b_old, "stage1_official_pb1a_b")
                if not (ok_ow and ok_ob):
                    official_ok = False
                ew_diag = float(np.max(np.abs(Wf - Ws)))
                eb_diag = float(np.max(np.abs(bf - bs)))
                max_old_refit_w_diag = max(max_old_refit_w_diag, ew_diag)
                max_old_refit_b_diag = max(max_old_refit_b_diag, eb_diag)
                rp = rd["teachers"][rep].get("refit_parity", {})
                if not (rp.get("fit_id") == f"supervised_video_{stored_rep}" and
                        math.isfinite(float(rp.get("max_abs_diff_W", "nan"))) and
                        math.isfinite(float(rp.get("max_abs_diff_b", "nan")))):
                    old_diag_recorded_ok = False
                for p in eval_ps:
                    lg_off = transform_teacher_rep(pre, load_sampled_native(pre, p, "visual", None), rep) @ Ws.T + bs[None, :]
                    if not np.array_equal(np.argmax(lg_off, axis=1).astype(np.int8),
                                          p1a_preds[f"supervised_video_{stored_rep}|{p}"]):
                        pred_supervised_ok = False
            else:
                okw, ew = close_arr(Wf, Ws, "stage1_new_refit_W")
                okb, eb = close_arr(bf, bs, "stage1_new_refit_b")
                max_w_err = max(max_w_err, ew); max_b_err = max(max_b_err, eb)
                if not (okw and okb):
                    new_refit_ok = False
            # objective/gradient raw
            Q = softmax(X @ Ws.T + bs[None, :]); idx = np.arange(n_source)
            ce = -np.log(np.maximum(Q[idx, y_source], PROB_CLIP))
            raw_obj = 0.5 * float(np.sum(Ws * Ws)) + float(np.sum(sw * ce))
            R = Q.copy(); R[idx, y_source] -= 1.0; Rw = R * sw[:, None]
            raw_gW = Ws + Rw.T @ X; raw_gb = Rw.sum(0)
            raw_gmax = float(max(np.max(np.abs(raw_gW)), np.max(np.abs(raw_gb))))
            raw_grad_accum[rep].append(raw_gmax)
            scaled_gmax = raw_gmax / float(np.sum(sw))
            scaled_grad_accum[rep].append(scaled_gmax)
            og = rd["teachers"][rep]["objective_gradient"]
            for key, val in (("raw_objective", raw_obj),
                             ("raw_objective_gradient_inf_norm", raw_gmax),
                             ("sklearn_scaled_gradient_inf_norm", scaled_gmax)):
                ok, _ = close_num(val, og[key], "stage1_objgrad")
                if not ok:
                    metrics_ok = False
            # source probability metrics
            src_m = prob_metrics_logits(y_source, X @ Ws.T + bs[None, :])
            ok, err = metrics_recursive(rd["teachers"][rep]["source_labeled_pool_probability_metrics"],
                                        src_m, "stage1_source_metrics")
            max_metric_err = max(max_metric_err, err)
            if not ok:
                metrics_ok = False
            for k in ("macro_f1", "foreground_macro_f1", "balanced_accuracy", "nll", "brier",
                      "entropy", "background_mass", "ece_10bin"):
                source_metrics_accum[rep][k].append(src_m[k])
            # eval-video metrics
            em_priv = rd["teachers"][rep]["eval_video_probability_metrics_by_participant"]
            for p in eval_ps:
                Zev = transform_teacher_rep(pre, load_sampled_native(pre, p, "visual", None), rep)
                lg = Zev @ Ws.T + bs[None, :]
                em = prob_metrics_logits(labels[p], lg)
                ok, err = metrics_recursive(em_priv[p], em, "stage1_eval_metrics")
                max_metric_err = max(max_metric_err, err)
                if not ok:
                    metrics_ok = False
                for k in ("macro_f1", "foreground_macro_f1", "balanced_accuracy", "nll", "brier",
                          "entropy", "background_mass", "ece_10bin"):
                    eval_metrics_accum[rep][k].append(em[k])
            # source logits for temperature calibration if needed
        # temp calibration independent
        tm_again = np.load(os.path.join(PRIV_1C, "teachers", f"rot{r}.npz"))
        slices = []
        off = 0
        for p in video_ps:
            n = len(y_by_p[p]); slices.append((p, off, off + n)); off += n
        for rep in TEACHERS3:
            Ws = np.asarray(tm_again[f"W__{rep}"], dtype=np.float64)
            bs = np.asarray(tm_again[f"b__{rep}"], dtype=np.float64)
            logits_src = X_by_rep[rep] @ Ws.T + bs[None, :]
            folds_T = []
            oof_logits = []; oof_y = []; uncal_l = []; uncal_y = []
            for held_p, s, e in slices:
                oth_idx = np.concatenate([np.arange(ss, ee) for (q, ss, ee) in slices if q != held_p])
                Ti = fit_temperature_ref(logits_src[oth_idx], y_source[oth_idx])
                folds_T.append(float(Ti))
                oof_logits.append(logits_src[s:e] / Ti); oof_y.append(y_source[s:e])
                uncal_l.append(logits_src[s:e]); uncal_y.append(y_source[s:e])
            T_target = float(np.mean(folds_T))
            tc = rd["teachers"][rep]["source_crossfit_temperature_calibration"]
            if not close_arr(folds_T, tc["fold_temperatures"], "stage1_foldT")[0] or \
                    not close_num(T_target, tc["temperature_target"], "stage1_Ttarget")[0]:
                temp_ok = False
            oof_m = prob_metrics_logits(np.concatenate(oof_y), np.concatenate(oof_logits))
            uncal_m = prob_metrics_logits(np.concatenate(uncal_y), np.concatenate(uncal_l))
            ok_oof, _ = metrics_recursive(tc["oof_calibrated_source_metrics"], oof_m, "stage1_oof")
            ok_unc, _ = metrics_recursive(tc["uncalibrated_source_metrics"], uncal_m, "stage1_uncal")
            if not (ok_oof and ok_unc):
                temp_ok = False
            temp_accum[rep].append(T_target)
        # anchor target diagnostics & bg means for all conditions
        for cond in CONDITIONS:
            rows = manifest_rows(load_manifest(r, 42), cond)
            sel_nat = {p: load_sampled_native(pre, p, "visual", rows[p]) for p in anchors}
            logits_sel = {}
            for rep in TEACHERS:
                Ws = np.asarray(tm_again[f"W__{rep}"], dtype=np.float64)
                bs = np.asarray(tm_again[f"b__{rep}"], dtype=np.float64)
                Y = np.concatenate([transform_teacher_rep(pre, sel_nat[p], rep) for p in anchors], axis=0)
                lg = Y @ Ws.T + bs[None, :]
                P = softmax(lg)
                dg = target_diag_ref(P)
                got = rd["teachers"][rep]["anchor_selected_video_target_diagnostics"][cond]
                ok, err = metrics_recursive(got, dg, "stage1_anchor_diag")
                max_metric_err = max(max_metric_err, err)
                if not ok:
                    anchor_ok = False
                if rep in TEACHERS3:
                    logits_sel[rep] = lg
            m_nat = float(np.mean(logits_sel["native"][:, 0]))
            m_pca = float(np.mean(logits_sel["pca16_standardized"][:, 0]))
            bm = rd["background_logit_means_selected_anchor"][cond]
            ok1, _ = close_num(m_nat, bm["native_mean_bg_logit"], "stage1_bgmean")
            ok2, _ = close_num(m_pca, bm["pca16_standardized_mean_bg_logit"], "stage1_bgmean")
            bgsh = rd["background_logit_match_shifts_selected_anchor"][cond]
            ok3, _ = close_num(m_pca - m_nat, bgsh["native_matched_to_pca16_shift"], "stage1_bgshift")
            ok4, _ = close_num(m_nat - m_pca, bgsh["pca16_matched_to_native_shift"], "stage1_bgshift")
            if not (ok1 and ok2 and ok3 and ok4):
                anchor_ok = False
            bg_accum[cond]["native_mean"].append(m_nat)
            bg_accum[cond]["pca_mean"].append(m_pca)
        tm.close(); tm_again.close(); p1a_models.close(); p1a_preds.close(); del pool_raw, X_by_rep
    check("stage1_preprocessing_scaling_reconstructed", scaling_ok)
    check("stage1_weighting_class_weights_reconstructed", weight_ok)
    check("stage1_inherited_teacher_official_map_predictions_and_hashes",
          official_ok and pred_supervised_ok and map_hash_ok)
    check("stage1_new_teacher_refit_parity_strict", new_refit_ok,
          {"max_W_diff": max_w_err, "max_b_diff": max_b_err})
    check("stage1_teacher_training_config_and_convergence", training_cfg_ok,
          {"expected_max_iter": 3000, "expected_tol": 1e-4})
    check("stage1_deterministic_blas_environment_recorded", audit_env_ok, env_expected)
    check("stage1_inherited_teacher_refit_diagnostic_recorded",
          old_diag_recorded_ok,
          {"max_recomputed_refit_diff_W": max_old_refit_w_diag,
           "max_recomputed_refit_diff_b": max_old_refit_b_diag})
    check("stage1_teacher_training_objective_gradient_metrics", metrics_ok, max_metric_err)
    check("stage1_source_crossfit_temperature_reconstructed", temp_ok, temp_accum)
    check("stage1_anchor_target_and_bg_mean_diagnostics", anchor_ok, max_metric_err)
    # public aggregate key checks
    pub_ok = True
    for rep in TEACHERS:
        tr = audit["teachers"][rep]["training_summary"]
        if not (tr["n_rotations"] == 17 and tr["all_converged"] and tr["all_classes_19"]):
            pub_ok = False
        if not close_num(max(raw_grad_accum[rep]), tr["raw_objective_gradient_inf_norm_summary"]["max"], "stage1_pub")[0]:
            pub_ok = False
        if not close_num(float(np.max(scaled_grad_accum[rep])), tr["sklearn_scaled_gradient_inf_norm_summary"]["max"], "stage1_pub")[0]:
            pub_ok = False
        for k in ("nll", "brier", "entropy", "background_mass", "macro_f1", "foreground_macro_f1"):
            if not close_num(float(np.mean(source_metrics_accum[rep][k])),
                             audit["teachers"][rep]["source_labeled_pool_probability_summary"][k]["mean"],
                             "stage1_pub")[0]:
                pub_ok = False
            if not close_num(float(np.mean(eval_metrics_accum[rep][k])),
                             audit["teachers"][rep]["eval_video_probability_summary_participant_balanced"][k]["mean"],
                             "stage1_pub")[0]:
                pub_ok = False
        if rep in TEACHERS3:
            if not close_num(float(np.mean(temp_accum[rep])),
                             audit["teachers"][rep]["source_crossfit_temperature_calibration_summary"]["temperature_target_summary"]["mean"],
                             "stage1_pub")[0]:
                pub_ok = False
    check("stage1_public_teacher_audit_aggregate_matches_recomputed", pub_ok)
    return {"checks": CHECKS, "max_errors": MAX_ERR,
            "runtime": {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}}


def stage2(proto):
    t0 = time.perf_counter(); c0 = time.process_time()
    compile_checks(proto)
    import subprocess
    commits = subprocess.check_output(
        ["git", "-C", REPO, "log", "--all", "--reverse", "--format=%H", "--",
         "acmmm/paper_b/pbr1c/CMJ_PBR1C_PROTOCOL_FROZEN.json"], text=True).strip().splitlines()
    frozen_ok = False; freeze_hash = None
    for commit in commits:
        try:
            blob = subprocess.check_output(
                ["git", "-C", REPO, "show", f"{commit}:acmmm/paper_b/pbr1c/CMJ_PBR1C_PROTOCOL_FROZEN.json"],
                stderr=subprocess.DEVNULL)
            if hashlib.sha256(blob).hexdigest() == sha256_file(PROTO):
                frozen_ok = True; freeze_hash = commit
                for rel in ("acmmm/paper_b/PB_R1C_RESULTS.json",
                            "acmmm/paper_b/pbr1c/CMJ_PBR1C_TEACHER_AUDIT.json"):
                    if subprocess.run(["git", "-C", REPO, "cat-file", "-e", f"{commit}:{rel}"],
                                      stderr=subprocess.DEVNULL).returncode == 0:
                        frozen_ok = False
                break
        except subprocess.CalledProcessError:
            continue
    check("protocol_frozen_committed_before_outputs", frozen_ok, freeze_hash)
    # synthetic independent finite-difference objective/gradient check
    rng = np.random.default_rng(777)
    X = rng.standard_normal((29, 8))
    P = softmax(rng.standard_normal((29, 19)))
    th = rng.standard_normal(8 * 19 + 19) * 0.15
    f0, g0 = obj_grad_ref(th, X, P, 1.0)
    eps = 1e-6; fd = np.zeros_like(g0)
    for i in range(th.size):
        tp = th.copy(); tp[i] += eps; tm = th.copy(); tm[i] -= eps
        fd[i] = (obj_grad_ref(tp, X, P, 1.0)[0] - obj_grad_ref(tm, X, P, 1.0)[0]) / (2 * eps)
    err_fd = float(np.max(np.abs(fd - g0)))
    check("stage2_independent_objective_gradient_fd", err_fd <= 1e-6, err_fd)
    # independent reference solver synthetic
    sol = reference_solve(X, P)
    check("stage2_independent_reference_solver_synthetic",
          sol["grad_inf_norm"] <= 1e-8 and np.all(np.isfinite(sol["W"])))
    # all rotation metadata strict solver convergence and counts
    all_conv = True; max_grad = 0.0; n_fits = 0; self_ok = True; counts_ok = True
    rot_env_ok = True
    for r in range(17):
        rd = load_json(os.path.join(PRIV_1C, "rotations", f"rot{r}.json"))
        if rd.get("protocol_sha256") != sha256_file(PROTO):
            counts_ok = False
        re = rd.get("numerical_environment", {})
        if any(re.get(k) != v for k, v in (("OPENBLAS_CORETYPE", "Haswell"), ("FLEXIBLAS", "openblas"),
                                           ("NPY_DISABLE_CPU_FEATURES", "X86_V4,AVX512_ICL,AVX512_SPR"),
                                           ("OMP_NUM_THREADS", "1"), ("MKL_NUM_THREADS", "1"),
                                           ("OPENBLAS_NUM_THREADS", "1"))):
            rot_env_ok = False
        sc = rd["solver_self_check"]
        if not (sc.get("passed") and sc.get("objective_max_abs_diff_formula", 1) <= 1e-10 and
                sc.get("gradient_max_abs_diff_central_fd", 1) <= 1e-6 and
                sc.get("directional_abs_diff", 1) <= 1e-6):
            self_ok = False
        cfg = rd["solver_config"]
        if not (cfg["gtol"] == SOLVER_GTOL and cfg["C"] == 1.0):
            all_conv = False
        fm = rd["fit_metadata"]
        if len(fm) != 144 or rd["counts"]["n_new_fits"] != 144:
            counts_ok = False
        for fid, m in fm.items():
            n_fits += 1
            if not (m.get("converged") is True and m.get("silent_iteration_limit_acceptance") is False and
                    float(m.get("gtol", 999)) <= SOLVER_GTOL and
                    float(m.get("grad_inf_norm", 999)) <= SOLVER_GTOL and
                    math.isfinite(float(m.get("objective", float("nan"))))):
                all_conv = False
            max_grad = max(max_grad, float(m.get("grad_inf_norm", 0.0)))
            if not m.get("newton", {}).get("converged"):
                all_conv = False
    check("stage2_solver_self_check_all_rotations", self_ok)
    check("stage2_all_new_fits_strict_gradient_converged", all_conv and n_fits == 2448,
          {"n_fits": n_fits, "max_grad": max_grad})
    check("stage2_rotation_counts_protocol", counts_ok, n_fits)
    check("stage2_deterministic_blas_environment_all_rotations", rot_env_ok)
    return {"checks": CHECKS, "max_errors": MAX_ERR,
            "runtime": {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}}


def stage3(proto):
    t0 = time.perf_counter(); c0 = time.process_time()
    compile_checks(proto)
    labels = load_labels()
    counts_ok = True; pre_ok = True; pred_ok = True; metric_ok = True; reuse_ok = True
    kkt_ok = True; shuffle_ok = True; teacher_ok = True; ref_ok = True
    max_metric_err = 0.0; max_kkt_grad = 0.0; max_obj_err = 0.0
    max_ref_w = 0.0; max_ref_b = 0.0; max_ref_obj = 0.0
    n_kkt = 0; n_pred_pairs = 0; ref_checked = 0; n_reused = 0
    for r in range(17):
        rd = load_json(os.path.join(PRIV_1C, "rotations", f"rot{r}.json"))
        ta_path_r = os.path.join(PRIV_1C, "teachers", f"rot{r}.json")
        ta = load_json(ta_path_r)
        if rd.get("teacher_audit_file_sha256") != sha256_file(ta_path_r):
            teacher_ok = False
        roles = rotation_roles(r); anchors = roles["paired_anchor"]; eval_ps = roles["eval"]
        # preprocessing parity
        imu_pool = load_pool_raw(roles["imu_only"], "inertial")
        pre_imu = fit_preprocess(imu_pool, pca_dim=16); del imu_pool
        vid_pool = load_pool_raw(roles["video_labeled"], "visual")
        pre_vid = fit_preprocess(vid_pool, pca_dim=32); del vid_pool
        r1a = load_json(os.path.join(PRIV_1A, "rotations", f"rot{r}.json"))
        for mod, pre, dd in (("inertial", pre_imu, 16), ("visual", pre_vid, 16)):
            st = r1a["preprocessing"][mod]
            ok_a = np.allclose(pre["singular_values"][:dd], st["singular_values"], atol=TOL_ATOL, rtol=TOL_RTOL)
            ok_b = np.allclose(pre["component_scale"][:dd], st["component_scale"], atol=TOL_ATOL, rtol=TOL_RTOL)
            ok_c = (int(pre["n_train_rows"]) == int(st["n_train_rows"]) and
                    int(pre["active_dim"]) == int(st["active_dim"]) and
                    int(pre["valid_rank"]) == int(st["valid_rank"]))
            if not (ok_a and ok_b and ok_c):
                pre_ok = False
        # eval features
        ev_imu = {"native": {}, "pca16": {}}
        ev_teacher = {rep: {} for rep in TEACHERS}
        for p in eval_ps:
            zi = load_sampled_native(pre_imu, p, "inertial", None)
            ev_imu["native"][p] = zi
            ev_imu["pca16"][p] = transform_student_pca16(pre_imu, zi)
            zv = load_sampled_native(pre_vid, p, "visual", None)
            for rep in TEACHERS:
                ev_teacher[rep][p] = transform_teacher_rep(pre_vid, zv, rep)
        tm = np.load(os.path.join(PRIV_1C, "teachers", f"rot{r}.npz"))
        teacher_maps = {}
        for rep in TEACHERS:
            Wt = np.asarray(tm[f"W__{rep}"], dtype=np.float64)
            bt = np.asarray(tm[f"b__{rep}"], dtype=np.float64)
            h = hashlib.sha256(Wt.tobytes() + bt.tobytes()).hexdigest()
            if h != ta["teachers"][rep]["map_sha256"] or rd["teacher_map_hashes"][rep] != h:
                teacher_ok = False
            teacher_maps[rep] = (Wt, bt)
        tm.close()
        temp_target = {rep: float(ta["teachers"][rep]["source_crossfit_temperature_calibration"]["temperature_target"])
                       for rep in TEACHERS3}
        for rep in TEACHERS3:
            ok_t, _ = close_num(temp_target[rep], rd.get("temperature_targets", {}).get(rep),
                                "stage3_temperature_target")
            if not ok_t:
                teacher_ok = False
        # counts
        if not (len(rd["new_cells"]) == 144 and len(rd["reused_cells"]) == 96 and
                len(rd["fit_metadata"]) == 144 and rd["counts"]["n_new_prediction_keys"] == 576 and
                rd["counts"]["n_new_model_maps"] == 144 and rd["counts"]["n_teacher_target_diag"] == 40 and
                rd["counts"]["n_teacher_eval_variant_entries"] == 40):
            counts_ok = False
        # new map predictions and metrics
        models_new = np.load(os.path.join(PRIV_1C, "models", f"rot{r}.npz"))
        preds_new = np.load(os.path.join(PRIV_1C, "predictions", f"rot{r}.npz"))
        cell_by_fid = {c["fit_id"]: c for c in rd["new_cells"]}
        if len(cell_by_fid) != 144:
            counts_ok = False
        for fid, meta in rd["fit_metadata"].items():
            c = cell_by_fid.get(fid)
            if c is None:
                pred_ok = False; continue
            Wm = np.asarray(models_new[f"W__{fid}"], dtype=np.float64)
            bm = np.asarray(models_new[f"b__{fid}"], dtype=np.float64)
            srep = c["student_representation"]
            mets = {}
            for p in eval_ps:
                lg = ev_imu[srep][p] @ Wm.T + bm[None, :]
                pred = np.argmax(lg, axis=1).astype(np.int8)
                if not np.array_equal(pred, preds_new[f"{fid}|{p}"]):
                    pred_ok = False
                n_pred_pairs += 1
                mets[p] = prob_metrics_logits(labels[p], lg)
            ok, err = metrics_recursive(mets, c["metrics_by_participant"], "stage3_new_metrics")
            max_metric_err = max(max_metric_err, err)
            if not ok:
                metric_ok = False
            if meta["method"] == "soft_distill_converged_shuffled":
                s = int(c["seeds"][0])
                if int(meta["shuffle_seed"]) != s or meta["RNG_key"] != [SHUFFLE_RNG_BASE, s, r]:
                    shuffle_ok = False
        models_new.close(); preds_new.close()
        # reused PB-R1B-R cells parity
        p1br_rot = load_json(os.path.join(PRIV_1BR, "rotations", f"rot{r}.json"))
        p1br_models = np.load(os.path.join(PRIV_1BR, "models", f"rot{r}.npz"))
        p1br_preds = np.load(os.path.join(PRIV_1BR, "predictions", f"rot{r}.npz"))
        reused_map = {c["fit_id"]: c for c in rd["reused_cells"]}
        if len(reused_map) != 96:
            reuse_ok = False
        seen_p1br = set()
        for c in p1br_rot["new_cells"]:
            fid = c["fit_id"]; srep = c["student_representation"]
            Wm = np.asarray(p1br_models[f"W__{fid}"], dtype=np.float64)
            bm = np.asarray(p1br_models[f"b__{fid}"], dtype=np.float64)
            mets = {}
            for p in eval_ps:
                lg = ev_imu[srep][p] @ Wm.T + bm[None, :]
                pred = np.argmax(lg, axis=1).astype(np.int8)
                if not np.array_equal(pred, p1br_preds[f"{fid}|{p}"]):
                    reuse_ok = False
                mets[p] = prob_metrics_logits(labels[p], lg)
            seen_p1br.add(fid)
            got = reused_map.get(fid)
            if got is None:
                reuse_ok = False
            else:
                ok, _ = metrics_recursive(mets, got["metrics_by_participant"], "stage3_reuse_metrics")
                if not ok:
                    reuse_ok = False
                n_reused += 1
        if len(seen_p1br) != 96:
            reuse_ok = False
        p1br_models.close(); p1br_preds.close()
        # Build P targets per condition/teacher/variant and verify KKT + teacher metrics/diags
        for cond in CONDITIONS:
            rows = manifest_rows(load_manifest(r, 42), cond)
            anchor_imu = {p: load_sampled_native(pre_imu, p, "inertial", rows[p]) for p in anchors}
            anchor_vid = {p: load_sampled_native(pre_vid, p, "visual", rows[p]) for p in anchors}
            X_by_student = {
                "native": np.concatenate([anchor_imu[p] for p in anchors], axis=0),
                "pca16": np.concatenate([transform_student_pca16(pre_imu, anchor_imu[p]) for p in anchors], axis=0),
            }
            Y_by_rep = {
                rep: np.concatenate([transform_teacher_rep(pre_vid, anchor_vid[p], rep) for p in anchors], axis=0)
                for rep in TEACHERS
            }
            P_by = {}
            logits_sel = {}
            for rep in TEACHERS:
                Wt, bt = teacher_maps[rep]
                lg = Y_by_rep[rep] @ Wt.T + bt[None, :]
                logits_sel[rep] = lg
                P_by[(rep, "original")] = softmax(lg)
                dg_ref = target_diag_ref(P_by[(rep, "original")])
                dg_got = rd["teacher_target_diagnostics"][f"{cond}|{rep}|original"]
                ok, err = metrics_recursive(dg_got, dg_ref, "stage3_teacher_diag")
                max_metric_err = max(max_metric_err, err)
                if not ok:
                    teacher_ok = False
                # teacher eval metrics original
                em_got = rd["teacher_eval_metrics_by_condition"][cond][rep]["original"]
                for p in eval_ps:
                    em_ref = prob_metrics_logits(labels[p], ev_teacher[rep][p] @ Wt.T + bt[None, :])
                    ok, err = metrics_recursive(em_got[p], em_ref, "stage3_teacher_eval")
                    max_metric_err = max(max_metric_err, err)
                    if not ok:
                        teacher_ok = False
            m_nat = float(np.mean(logits_sel["native"][:, 0]))
            m_pca = float(np.mean(logits_sel["pca16_standardized"][:, 0]))
            shifts = {"native": m_pca - m_nat, "pca16_standardized": m_nat - m_pca}
            bm_got = rd["background_logit_means_selected_anchor"][cond]
            sh_got = rd["background_logit_match_shifts_selected_anchor"][cond]
            for val, got, nm in ((m_nat, bm_got["native_mean_bg_logit"], "stage3_bgmean"),
                                 (m_pca, bm_got["pca16_standardized_mean_bg_logit"], "stage3_bgmean"),
                                 (shifts["native"], sh_got["native_matched_to_pca16_shift"], "stage3_bgshift"),
                                 (shifts["pca16_standardized"], sh_got["pca16_matched_to_native_shift"], "stage3_bgshift")):
                ok_bg, _ = close_num(val, got, nm)
                if not ok_bg:
                    teacher_ok = False
            for trep in TEACHERS3:
                lg = logits_sel[trep]
                Qhard = np.zeros_like(lg)
                Qhard[np.arange(lg.shape[0]), np.argmax(lg, axis=1)] = 1.0
                P_by[(trep, "hard_pseudo_labels")] = Qhard
                P_by[(trep, "source_crossfit_temperature")] = softmax(lg / temp_target[trep])
                lg_bg = lg.copy(); lg_bg[:, 0] += shifts[trep]
                P_by[(trep, "bidirectional_bg_logit_match")] = softmax(lg_bg)
                for variant in VARIANTS3:
                    dg_ref = target_diag_ref(P_by[(trep, variant)])
                    dg_got = rd["teacher_target_diagnostics"][f"{cond}|{trep}|{variant}"]
                    ok, err = metrics_recursive(dg_got, dg_ref, "stage3_teacher_diag")
                    max_metric_err = max(max_metric_err, err)
                    if not ok:
                        teacher_ok = False
                    em_got = rd["teacher_eval_metrics_by_condition"][cond][trep][variant]
                    for p in eval_ps:
                        Wt, bt = teacher_maps[trep]
                        lgev = ev_teacher[trep][p] @ Wt.T + bt[None, :]
                        if variant == "hard_pseudo_labels":
                            Qhard = np.zeros_like(lgev)
                            Qhard[np.arange(lgev.shape[0]), np.argmax(lgev, axis=1)] = 1.0
                            em_ref = prob_metrics(labels[p], Qhard)
                        elif variant == "source_crossfit_temperature":
                            em_ref = prob_metrics_logits(labels[p], lgev / temp_target[trep])
                        else:
                            lgev2 = lgev.copy(); lgev2[:, 0] += shifts[trep]
                            em_ref = prob_metrics_logits(labels[p], lgev2)
                        ok, err = metrics_recursive(em_got[p], em_ref, "stage3_teacher_eval")
                        max_metric_err = max(max_metric_err, err)
                        if not ok:
                            teacher_ok = False
            # KKT over new cells in this condition
            new_models = np.load(os.path.join(PRIV_1C, "models", f"rot{r}.npz"))
            for c in rd["new_cells"]:
                if c["condition_key"] != cond:
                    continue
                fid = c["fit_id"]
                srep = c["student_representation"]; trep = c["teacher_representation"]; variant = c["teacher_variant"]
                Wm = np.asarray(new_models[f"W__{fid}"], dtype=np.float64)
                bm = np.asarray(new_models[f"b__{fid}"], dtype=np.float64)
                X = X_by_student[srep]
                P = P_by[(trep, variant)]
                if c["method"] == "soft_distill_converged_shuffled":
                    s = int(c["seeds"][0])
                    perm = np.random.Generator(np.random.PCG64(np.random.SeedSequence(
                        [SHUFFLE_RNG_BASE, s, r]))).permutation(P.shape[0])
                    P = P[perm]
                theta = np.concatenate([Wm.T.reshape(-1, order="F"), bm])
                f_re, g_re = obj_grad_ref(theta, X, P, 1.0)
                gmax = float(np.max(np.abs(g_re)))
                max_kkt_grad = max(max_kkt_grad, gmax)
                if gmax > SOLVER_GTOL:
                    kkt_ok = False
                    print(f"KKT_FAIL r={r} fid={fid} gmax={gmax:.3e}", flush=True)
                ok_f, ef = close_num(f_re, rd["fit_metadata"][fid]["objective"], "stage3_objective")
                max_obj_err = max(max_obj_err, ef)
                if not ok_f:
                    kkt_ok = False
                n_kkt += 1
                # independent reference replay representative actual fits
                if r in (0, 8, 16) and cond in ("3m_uniform", "10m_uniform"):
                    do_ref = False
                    if variant == "original" and trep in ("pca16_unscaled", "pca32_standardized"):
                        do_ref = (c["method"] == "soft_distill_converged_shuffled" and int(c["seeds"][0]) == 42) or \
                                 (c["method"] == "soft_distill_converged" and srep == "pca16")
                    if variant in VARIANTS3 and c["method"] == "soft_distill_converged":
                        do_ref = ((trep == "native" and srep == "native") or
                                  (trep == "pca16_standardized" and srep == "pca16"))
                    if do_ref:
                        # Match the frozen production solver acceptance gtol=1e-8.
                        # Using a stricter gtol can move unregularized biases along
                        # near-zero-target flat directions without improving the objective.
                        ref = reference_solve(X, P, C=1.0, gtol=SOLVER_GTOL)
                        ref_checked += 1
                        okw, ew = close_arr(ref["W"].T, Wm, "stage3_ref_W")
                        okb, eb = close_arr(ref["b"], bm, "stage3_ref_b")
                        oko, eo = close_num(ref["objective"], f_re, "stage3_ref_obj")
                        max_ref_w = max(max_ref_w, ew); max_ref_b = max(max_ref_b, eb)
                        max_ref_obj = max(max_ref_obj, eo)
                        if not (okw and okb and oko):
                            ref_ok = False
                            print(f"REF_FAIL r={r} fid={fid} ew={ew} eb={eb} eo={eo}", flush=True)
                        for p in eval_ps:
                            lg_ref = ev_imu[srep][p] @ ref["W"] + ref["b"][None, :]
                            lg_st = ev_imu[srep][p] @ Wm.T + bm[None, :]
                            if not np.array_equal(np.argmax(lg_ref, axis=1), np.argmax(lg_st, axis=1)):
                                ref_ok = False
            new_models.close()
            del X_by_student, Y_by_rep, P_by, logits_sel, anchor_imu, anchor_vid
    check("stage3_counts_and_grid", counts_ok)
    check("stage3_preprocessing_parity_all_rotations", pre_ok)
    check("stage3_teacher_map_hashes", teacher_ok)
    check("stage3_predictions_and_probability_metrics_reconstructed", pred_ok and metric_ok,
          {"pairs": n_pred_pairs, "max_metric_err": max_metric_err})
    check("stage3_teacher_target_and_eval_variant_metrics", teacher_ok, max_metric_err)
    check("stage3_all_new_fits_independent_kkt", kkt_ok, {"n_fits": n_kkt, "max_grad": max_kkt_grad,
                                                          "max_obj_err": max_obj_err})
    check("stage3_shuffled_metadata_identities", shuffle_ok)
    check("stage3_reused_pbr1br_parity", reuse_ok and n_reused == 96 * 17, n_reused)
    check("stage3_independent_reference_replay", ref_ok,
          {"n_replays": ref_checked, "max_W": max_ref_w, "max_b": max_ref_b, "max_obj": max_ref_obj})
    return {"checks": CHECKS, "max_errors": MAX_ERR,
            "runtime": {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}}


def stage4(proto):
    t0 = time.perf_counter(); c0 = time.process_time()
    compile_checks(proto)
    check("results_json_exists", os.path.isfile(RESULTS))
    check("csv_exists", os.path.isfile(CSV_PATH))
    res = load_json(RESULTS)
    check("results_schema_protocol", res.get("schema") == "pbr1c-public-results-v1" and
          res.get("protocol_sha256") == sha256_file(PROTO))
    check("results_deterministic_blas_environment",
          res.get("numerical_environment", {}).get("OPENBLAS_CORETYPE") == "Haswell" and
          res.get("numerical_environment", {}).get("FLEXIBLAS") == "openblas" and
          res.get("numerical_environment", {}).get("NPY_DISABLE_CPU_FEATURES") == "X86_V4,AVX512_ICL,AVX512_SPR")
    check("teacher_audit_reference_hash",
          res["teacher_audit_reference"]["sha256"] == sha256_file(TEACHER_AUDIT))
    # Rebuild student and teacher participant means from cached cell metrics JSON
    stu_units = collections.defaultdict(lambda: collections.defaultdict(list))
    tea_units = collections.defaultdict(lambda: collections.defaultdict(list))
    target_units = collections.defaultdict(list)
    for r in range(17):
        rd = load_json(os.path.join(PRIV_1C, "rotations", f"rot{r}.json"))
        for c in rd["new_cells"] + rd["reused_cells"]:
            key = (c["condition_key"], c["teacher_representation"], c.get("teacher_variant", "original"),
                   c["student_representation"], c["method"])
            for seed in c["seeds"]:
                for p, met in c["metrics_by_participant"].items():
                    stu_units[key][p].append(met)
        for cond, d1 in rd["teacher_eval_metrics_by_condition"].items():
            for trep, d2 in d1.items():
                for variant, d3 in d2.items():
                    for p, met in d3.items():
                        tea_units[(cond, trep, variant)][p].append(met)
        for k, diag in rd["teacher_target_diagnostics"].items():
            cond, trep, variant = k.split("|")
            target_units[(cond, trep, variant)].append(diag)

    def build_pm(units, expected, label):
        out = {}
        for key, pmap in sorted(units.items()):
            if set(pmap.keys()) != set(PARTICIPANTS) or any(len(v) != expected for v in pmap.values()):
                raise RuntimeError(f"bad unit counts {label} {key}")
            out[key] = {}
            for p in PARTICIPANTS:
                recs = pmap[p]
                rec = {m: float(np.mean([x[m] for x in recs])) for m in CORE_METRICS}
                rec["per_class"] = {str(c): {sub: float(np.mean([x["per_class"][str(c)][sub] for x in recs]))
                                             for sub in ("precision", "recall", "f1", "support")}
                                    for c in range(NUM_CLASSES)}
                for f in ("predicted_foreground_classes_present", "predicted_effective_classes",
                          "predicted_max_class_share"):
                    if f in recs[0]:
                        rec[f] = float(np.mean([x[f] for x in recs]))
                out[key][p] = rec
        return out

    pm_stu = build_pm(stu_units, 20, "student")
    pm_tea = build_pm(tea_units, 4, "teacher")
    check("stage4_student_cell_keys", len(pm_stu) == 112, len(pm_stu))
    check("stage4_teacher_cell_keys", len(pm_tea) == 40, len(pm_tea))
    agg_ok = True; max_agg_err = 0.0
    for key, pm in pm_stu.items():
        cond, trep, variant, srep, method = key
        got = res["student_aggregate"].get(cond, {}).get(trep, {}).get(variant, {}).get(srep, {}).get(method)
        if got is None:
            agg_ok = False; continue
        for m in CORE_METRICS:
            vals = [pm[p][m] for p in PARTICIPANTS]
            for fld, v in (("mean", float(np.mean(vals))), ("std", float(np.std(vals, ddof=1))),
                           ("median", float(np.median(vals))), ("min", float(np.min(vals))),
                           ("max", float(np.max(vals)))):
                ok, err = close_num(v, got["metrics"][m][fld], "stage4_stu_agg")
                max_agg_err = max(max_agg_err, err); agg_ok = agg_ok and ok
        for c in range(NUM_CLASSES):
            for sub in ("precision", "recall", "f1", "support"):
                v = float(np.mean([pm[p]["per_class"][str(c)][sub] for p in PARTICIPANTS]))
                ok, err = close_num(v, got["per_class"][str(c)][sub]["mean"], "stage4_stu_pc")
                max_agg_err = max(max_agg_err, err); agg_ok = agg_ok and ok
    for key, pm in pm_tea.items():
        cond, trep, variant = key
        got = res["teacher_eval_video_aggregate"].get(cond, {}).get(trep, {}).get(variant)
        if got is None:
            agg_ok = False; continue
        for m in CORE_METRICS:
            vals = [pm[p][m] for p in PARTICIPANTS]
            for fld, v in (("mean", float(np.mean(vals))), ("std", float(np.std(vals, ddof=1))),
                           ("median", float(np.median(vals))), ("min", float(np.min(vals))),
                           ("max", float(np.max(vals)))):
                ok, err = close_num(v, got["metrics"][m][fld], "stage4_tea_agg")
                max_agg_err = max(max_agg_err, err); agg_ok = agg_ok and ok
    check("stage4_student_teacher_aggregates_reconstructed", agg_ok, max_agg_err)
    # teacher target diagnostics summary
    ok_target = True; max_target_err = 0.0
    for (cond, trep, variant), recs in target_units.items():
        got = res["teacher_target_diagnostics_selected_anchor"].get(cond, {}).get(trep, {}).get(variant)
        if got is None or len(recs) != 17:
            ok_target = False; continue
        for f in recs[0].keys():
            if f == "n_rows":
                continue
            v = float(np.mean([float(x[f]) for x in recs]))
            ok, err = close_num(v, got[f]["mean"], "stage4_target")
            max_target_err = max(max_target_err, err); ok_target = ok_target and ok
    check("stage4_teacher_target_diagnostics_reconstructed", ok_target, max_target_err)
    # Contrasts: use stored terms/keys and recompute CIs and ordering
    contrasts = res["contrasts"]
    expected_cats = collections.Counter(
        ["paired_shuffled"] * 32 + ["teacher_representation"] * 48 +
        ["student_representation"] * 16 + ["teacher_student_interaction"] * 12 +
        ["teacher_variant"] * 48 + ["variant_teacher_interaction"] * 24 +
        ["variant_student_interaction"] * 24 + ["residual_teacher_advantage"] * 80)
    ok_ci = True; max_ci_err = 0.0
    if len(contrasts) != 284 or collections.Counter(v["category"] for v in contrasts.values()) != expected_cats:
        ok_ci = False
    boot_idx = {m: i + 1 for i, m in enumerate(BOOT_METRICS)}
    for idx, (name, obj) in enumerate(contrasts.items(), start=1):
        if int(obj["comparison_index"]) != idx:
            ok_ci = False
        for metric in BOOT_METRICS:
            vec = np.zeros(17, dtype=np.float64)
            for t in obj["terms"]:
                key = tuple(t["key"])
                pm = pm_stu[key] if t["source"] == "student" else pm_tea[key]
                vec = vec + float(t["coef"]) * np.asarray([pm[p][metric] for p in PARTICIPANTS])
            k = [BOOTSTRAP_BASE, idx, boot_idx[metric]]
            if obj["bootstrap_keys"][metric] != k:
                ok_ci = False
            b = bootstrap(vec, k)
            got = obj["metrics"][metric]
            for fld in ("diff_mean", "ci95_low", "ci95_high"):
                ok, err = close_num(b[fld], got[fld], "stage4_ci")
                max_ci_err = max(max_ci_err, err); ok_ci = ok_ci and ok
            for fld in ("positive", "negative", "zero", "draws"):
                if int(b[fld]) != int(got[fld]):
                    ok_ci = False
    check("stage4_284_contrasts_bootstrap_reconstructed", ok_ci,
          {"n_contrasts": len(contrasts), "max_err": max_ci_err})
    # solver & parity summaries
    solver_recs = []
    for r in range(17):
        rd = load_json(os.path.join(PRIV_1C, "rotations", f"rot{r}.json"))
        solver_recs.extend(rd["fit_metadata"].values())
    sd = res["solver_diagnostics"]
    check("stage4_solver_summary",
          sd["n_new_fits"] == len(solver_recs) == 2448 and sd["all_converged"] is True and
          sd["n_converged"] == 2448 and sd["any_silent_iteration_limit_acceptance"] is False and
          close_num(max(float(x["grad_inf_norm"]) for x in solver_recs),
                    sd["max_grad_inf_norm"], "stage4_solvergrad")[0])
    check("stage4_reuse_parity_summary",
          res["reused_pbr1br_parity"]["all_rotations_predictions_exact"] is True and
          res["reused_pbr1br_parity"]["all_rotations_core_metrics_close"] is True and
          res["reused_pbr1br_parity"]["reused_cells_checked_total"] == 96 * 17)
    # CSV consistency
    csv_ok = True; nrows = 0
    with open(CSV_PATH, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    nrows = len(rows)
    seen_contrast = set()
    for row in rows:
        rt = row["record_type"]
        if rt == "summary" and row["category"] == "student":
            ent = res["student_aggregate"].get(row["condition"], {}).get(row["teacher_representation"], {}).get(
                row["teacher_variant"], {}).get(row["student_representation"], {}).get(row["method"])
            st = ent["metrics"].get(row["metric"]) if ent else None
            if st is None or abs(float(row["mean"]) - float(st["mean"])) > 1e-10 + 1e-8 * abs(float(st["mean"])):
                csv_ok = False
        elif rt == "summary" and row["category"] == "teacher":
            ent = res["teacher_eval_video_aggregate"].get(row["condition"], {}).get(
                row["teacher_representation"], {}).get(row["teacher_variant"])
            st = ent["metrics"].get(row["metric"]) if ent else None
            if st is None or abs(float(row["mean"]) - float(st["mean"])) > 1e-10 + 1e-8 * abs(float(st["mean"])):
                csv_ok = False
        elif rt == "contrast":
            name = row["notes"]
            if name not in contrasts:
                csv_ok = False; continue
            st = contrasts[name]["metrics"].get(row["metric"])
            if st is None:
                csv_ok = False; continue
            seen_contrast.add((name, row["metric"]))
            for fld in ("diff_mean", "ci95_low", "ci95_high"):
                if abs(float(row[fld]) - float(st[fld])) > 1e-10 + 1e-8 * abs(float(st[fld])):
                    csv_ok = False
    for name, obj in contrasts.items():
        for m in BOOT_METRICS:
            if (name, m) not in seen_contrast:
                csv_ok = False
    check("stage4_csv_consistency", csv_ok, {"rows": nrows, "bytes": os.path.getsize(CSV_PATH)})
    # privacy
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
    if any(tok in res_txt for tok in ("W__", "b__", "predictions/rot", "logits_by_participant")):
        priv_ok = False
    check("stage4_public_privacy_scan", priv_ok, bad[:3])
    # resource accounting if present
    acc_path = os.path.join(PUBLIC, "CMJ_PBR1C_RESOURCE_ACCOUNTING.json")
    if os.path.isfile(acc_path):
        acc = load_json(acc_path)
        actual_priv = sum(os.path.getsize(os.path.join(dp, f)) for dp, dn, fs in os.walk(PRIV_1C) for f in fs)
        ok_cap = (float(acc["cpu_core_hours_total"]) <= 25.0 and
                  int(acc["new_private_bytes"]) <= 3221225472 and
                  int(acc["public_additions_bytes"]) <= 12000000 and
                  float(acc["gpu_hours"]) == 0.0 and
                  int(acc["downloads_of_datasets_packages_checkpoints"]) == 0 and
                  int(acc["installations"]) == 0 and bool(acc["within_cpu_cap"]) and
                  bool(acc["within_private_cap"]) and bool(acc["within_public_cap"]) and
                  actual_priv <= 3221225472)
        check("stage4_resource_caps_accounting", ok_cap,
              {"cpu": acc["cpu_core_hours_total"], "private": actual_priv,
               "public": acc["public_additions_bytes"]})
    else:
        check("stage4_resource_accounting_pending_finalizer", True)
    rt = [load_json(os.path.join(PRIV_1C, "rotations", f"rot{r}.json"))["runtime"] for r in range(17)]
    rs = res["runtime_summary"]
    check("stage4_runtime_counts_summary",
          close_num(sum(x["cpu_s"] for x in rt), rs["rotation_cpu_s_sum"], "stage4_rt")[0] and
          rs["total_new_fits"] == 2448 and rs["total_new_cells"] == 2448 and
          rs["total_reused_cells"] == 96 * 17, rs)
    return {"checks": CHECKS, "max_errors": MAX_ERR,
            "runtime": {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}}


def write_receipt(stage, details):
    path = os.path.join(STAGE, f"CMJ_PBR1C_TASK{stage}_VERIFICATION_RECEIPT.json")
    summary = {
        "schema": f"cmj-pbr1c-task{stage}-verification-receipt-v1", "stage": int(stage),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": sha256_file(PROTO),
        "verifier": "acmmm/paper_b/pbr1c/pbr1c_verify.py",
        "verifier_sha256": sha256_file(__file__),
        "tolerances": {"atol": TOL_ATOL, "rtol": TOL_RTOL, "discrete_exact": True,
                       "student_solver_grad_inf_norm_max": SOLVER_GTOL},
        "status": "VERIFIED" if all(c["passed"] for c in details["checks"]) else "FAILED",
        "checks_total": len(details["checks"]),
        "failures": int(sum(1 for c in details["checks"] if not c["passed"])),
        "checks": details["checks"], "max_errors": details["max_errors"],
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
