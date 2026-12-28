#!/usr/bin/env python3
"""PB-R1C-R independent verifier (standalone; no production imports).

Tolerances: discrete exact; float64 atol=1e-8, rtol=1e-6; student solver
grad_inf<=1e-8; probability matching residual<=1e-10.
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
os.environ["OPENBLAS_CORETYPE"] = "Haswell"
os.environ["FLEXIBLAS"] = "openblas"
os.environ["NPY_DISABLE_CPU_FEATURES"] = "X86_V4,AVX512_ICL,AVX512_SPR"

import numpy as np
from scipy.optimize import minimize, minimize_scalar, brentq
from sklearn.metrics import balanced_accuracy_score, precision_recall_fscore_support

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PUBLIC = os.path.join(REPO, "acmmm", "paper_b")
STAGE = os.path.join(PUBLIC, "pbr1cr")
STAGE1C = os.path.join(PUBLIC, "pbr1c")
STAGE1A = os.path.join(PUBLIC, "pbr1a")
STAGE1B = os.path.join(PUBLIC, "pbr1b")
STAGE1BR = os.path.join(PUBLIC, "pbr1br")
PAPER_B_PRIVATE = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
PBN3A = os.path.join(PAPER_B_PRIVATE, "pbn3a")
PBN3B = os.path.join(PAPER_B_PRIVATE, "pbn3b")
PRIV_1A = os.path.join(PAPER_B_PRIVATE, "pbr1a")
PRIV_1B = os.path.join(PAPER_B_PRIVATE, "pbr1b")
PRIV_1BR = os.path.join(PAPER_B_PRIVATE, "pbr1br")
PRIV_1C = os.path.join(PAPER_B_PRIVATE, "pbr1c")
PRIV_1CR = os.path.join(PAPER_B_PRIVATE, "pbr1cr")
PROTO = os.path.join(STAGE, "CMJ_PBR1CR_PROTOCOL_FROZEN.json")
ERRATUM = os.path.join(STAGE, "CMJ_PBR1CR_BACKGROUND_MATCH_ERRATUM.json")
PROTO_1A = os.path.join(STAGE1A, "CMJ_PBR1A_PROTOCOL_FROZEN.json")
PROTO_1B = os.path.join(STAGE1B, "CMJ_PBR1B_PROTOCOL_FROZEN.json")
PROTO_1BR = os.path.join(STAGE1BR, "CMJ_PBR1BR_PROTOCOL_FROZEN.json")
PROTO_1C = os.path.join(STAGE1C, "CMJ_PBR1C_PROTOCOL_FROZEN.json")
RESULTS = os.path.join(PUBLIC, "PB_R1C_R_RESULTS.json")
CSV_PATH = os.path.join(PUBLIC, "CMJ_PBR1CR_COMPARISON_TABLE.csv")
PBR1C_RESULTS = os.path.join(PUBLIC, "PB_R1C_RESULTS.json")
PBR1C_TEACHER_AUDIT = os.path.join(STAGE1C, "CMJ_PBR1C_TEACHER_AUDIT.json")
REPORT = os.path.join(PUBLIC, "PB_R1C_R_REPORT.md")
ACCOUNTING = os.path.join(PUBLIC, "CMJ_PBR1CR_RESOURCE_ACCOUNTING.json")
FINAL_RECEIPT = os.path.join(PUBLIC, "CMJ_PBR1CR_FINAL_VERIFICATION_RECEIPT.json")
ANNOTATION = os.path.join(PBN3A, "annotations", "60fps", "wear_split_1.json")
ANNOTATION_SHA = "83aac59f8a86d863ccd4dc23867bed59c9f6d2f97cb030937bcd33537ad8f793"
PBR1A_SHA = "97adb0d547cc42cdc06979514bb841ca5f5f11445155e3e4ea0c6f4124b91dbb"
PBR1B_SHA = "c414fe5ba0ae66f6ec92592e0d8f34e210cc114748b480f9c62a0ba973c71a13"
PBR1BR_SHA = "35beab7f83f005fbd42b8a2d3ddff141c9e3f23bb1e82283983e85ce694efc2e"
PBR1C_SHA = "193ba56cbab6746f82d71910979162f85881decb8a6aabe86e401cebbfcad577"
TOL_ATOL = 1e-8
TOL_RTOL = 1e-6
SOLVER_GTOL = 1e-8
PROB_CLIP = 1e-12
PROB_RESIDUAL_MAX = 1e-10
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
N_ROTATIONS = 17
LABELS_ALL = list(range(NUM_CLASSES))
LABELS_FG = list(range(1, NUM_CLASSES))
CONDITIONS = ["3m_uniform", "10m_uniform", "30m_uniform", "all_pair"]
STUDENT_REPS = ["native", "pca16"]
TEACHERS = ["native", "pca16_standardized"]
ORIGINAL = "original"
RAWLOGIT = "bidirectional_bg_logit_match"
PROB_MATCH = "bidirectional_bg_prob_match"
VARIANTS = [ORIGINAL, RAWLOGIT, PROB_MATCH]
METHOD = "soft_distill_converged"
BOOT_METRICS = ["macro_f1", "foreground_macro_f1", "balanced_accuracy",
                "nll", "brier", "entropy", "background_mass"]
CORE_METRICS = ["macro_f1", "balanced_accuracy", "foreground_macro_f1", "accuracy",
                "nll", "brier", "entropy", "background_mass", "predicted_background_fraction",
                "ece_10bin"]
DIAG_FIELDS = ["predicted_foreground_classes_present", "predicted_effective_classes",
               "predicted_max_class_share", "mean_max_prob", "true_background_fraction"]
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


# ---------- independent probability matching implementation ----------
def _direct_mean_bg_prob(z, delta):
    """Independent direct row-softmax implementation (no sigmoid/logsumexp identity)."""
    z = np.asarray(z, dtype=np.float64)
    za = z.copy()
    za[:, 0] += float(delta)
    mx = np.max(za, axis=1, keepdims=True)
    ex = np.exp(za - mx)
    s = np.sum(ex, axis=1, keepdims=True)
    return float(np.mean((ex / s)[:, 0]))


def _direct_softmax(z):
    z = np.asarray(z, dtype=np.float64)
    mx = np.max(z, axis=1, keepdims=True)
    ex = np.exp(z - mx)
    return ex / np.sum(ex, axis=1, keepdims=True)


def independent_reference_mean_bg_prob(z):
    return float(np.mean(_direct_softmax(z)[:, 0]))


def independent_solve_delta(z, target_q):
    """Separate implementation: direct exp/sum softmax + bracketed brentq."""
    z = np.asarray(z, dtype=np.float64)
    q = float(target_q)
    if z.ndim != 2 or z.shape[1] != NUM_CLASSES or not np.all(np.isfinite(z)):
        raise ValueError("bad logits")
    if not (0.0 < q < 1.0):
        raise ValueError("bad target q")

    def f(delta):
        return _direct_mean_bg_prob(z, delta) - q

    f0 = f(0.0)
    if abs(f0) <= 1e-15:
        return {"delta": 0.0, "residual_abs": abs(f0), "target_q": q,
                "method": "identity_f0_tolerance"}
    if f0 < 0.0:
        lo, hi = 0.0, 1.0
        f_lo = f0
        f_hi = f(hi)
        k = 0
        while f_hi < 0.0 and k < 80:
            hi *= 2.0
            f_hi = f(hi)
            k += 1
        if f_hi < 0.0:
            raise RuntimeError("independent bracket above failed")
    else:
        lo, hi = -1.0, 0.0
        f_lo = f(lo)
        f_hi = f0
        k = 0
        while f_lo > 0.0 and k < 80:
            lo *= 2.0
            f_lo = f(lo)
            k += 1
        if f_lo > 0.0:
            raise RuntimeError("independent bracket below failed")
    delta = float(brentq(f, lo, hi, xtol=1e-14, rtol=1e-14, maxiter=200))
    residual = abs(_direct_mean_bg_prob(z, delta) - q)
    if residual > PROB_RESIDUAL_MAX:
        # independent bisection safeguard
        a_lo, a_hi = float(lo), float(hi)
        best_d, best_r = delta, residual
        for _ in range(100):
            mid = 0.5 * (a_lo + a_hi)
            fm = f(mid)
            if abs(fm) < best_r:
                best_d, best_r = mid, abs(fm)
            if fm < 0.0:
                a_lo = mid
            else:
                a_hi = mid
            if a_hi - a_lo <= 1e-14:
                break
        delta = float(best_d)
        residual = abs(_direct_mean_bg_prob(z, delta) - q)
    return {"delta": delta, "residual_abs": float(residual), "target_q": q,
            "method": "direct_softmax_brentq_bracketed"}


def _independent_matching_properties(z, target_q, delta_prod):
    n = z.shape[0]
    sol = independent_solve_delta(z, target_q)
    p_prod = _direct_softmax(z + np.eye(1, NUM_CLASSES, 0)[0][None, :] * float(delta_prod))
    p_ind = _direct_softmax(z + np.eye(1, NUM_CLASSES, 0)[0][None, :] * float(sol["delta"]))
    # identity
    q_self = independent_reference_mean_bg_prob(z)
    sol_self = independent_solve_delta(z, q_self)
    # offsets
    idx = np.arange(n, dtype=np.float64)
    offs = np.sin(idx * 0.43) * 6.0 + np.cos(idx * 0.91) * 2.5
    zs = z + offs[:, None]
    sol_s = independent_solve_delta(zs, target_q)
    p_s = _direct_softmax(zs + np.eye(1, NUM_CLASSES, 0)[0][None, :] * float(sol_s["delta"]))
    # monotonicity direct
    grid = np.array([-4.0, -2.0, 0.0, 2.0, 4.0]) + float(delta_prod)
    vals = np.array([_direct_mean_bg_prob(z, d) for d in grid], dtype=np.float64)
    # foreground preservation using production delta
    za = z.copy()
    za[:, 0] += float(delta_prod)
    fg_before = z[:, 1:]
    fg_after = za[:, 1:]
    pair_before = fg_before[:, None, :] - fg_before[:, :, None]
    pair_after = fg_after[:, None, :] - fg_after[:, :, None]
    checks = {
        "independent_residual": bool(sol["residual_abs"] <= PROB_RESIDUAL_MAX),
        "independent_vs_stored_delta": bool(abs(sol["delta"] - float(delta_prod)) <= TOL_ATOL + TOL_RTOL * abs(float(delta_prod))),
        "independent_adjusted_prob_max_diff": bool(float(np.max(np.abs(p_prod - p_ind))) <= 1e-10),
        "identity_self_match": bool(abs(sol_self["delta"]) <= 1e-12 and sol_self["residual_abs"] <= PROB_RESIDUAL_MAX),
        "offset_invariance_delta_diff": bool(abs(sol["delta"] - sol_s["delta"]) <= 1e-10),
        "offset_invariance_prob_diff": bool(float(np.max(np.abs(p_ind - p_s))) <= 1e-10),
        "monotonicity_grid": bool(np.all(np.diff(vals) > 0.0)),
        "foreground_exact": bool(np.array_equal(fg_before, fg_after) and np.array_equal(pair_before, pair_after)),
    }
    details = {
        "delta_independent": float(sol["delta"]),
        "delta_stored": float(delta_prod),
        "delta_diff": float(abs(sol["delta"] - float(delta_prod))),
        "residual_independent": float(sol["residual_abs"]),
        "adjusted_prob_max_diff": float(np.max(np.abs(p_prod - p_ind))),
        "identity_delta": float(sol_self["delta"]),
        "identity_residual": float(sol_self["residual_abs"]),
        "offset_delta_diff": float(abs(sol["delta"] - sol_s["delta"])),
        "offset_prob_diff": float(np.max(np.abs(p_ind - p_s))),
        "monotonicity_min_step": float(np.min(np.diff(vals))),
        "foreground_max_abs_diff": float(np.max(np.abs(fg_after - fg_before))),
    }
    return bool(all(checks.values())), checks, details


def compile_checks(proto):
    check("protocol_status_frozen", proto.get("status") == "FROZEN_BEFORE_SCORING", sha256_file(PROTO))
    pins_ok = True
    bad = []
    for rel, sha in proto["pinned_code_sha256"].items():
        pth = os.path.join(REPO, rel)
        if not os.path.isfile(pth) or sha256_file(pth) != sha:
            pins_ok = False
            bad.append(rel)
    check("pinned_code_hashes_match", pins_ok, bad)
    check("pbr1a_protocol_hash_preserved", sha256_file(PROTO_1A) == PBR1A_SHA)
    check("pbr1b_protocol_hash_preserved", sha256_file(PROTO_1B) == PBR1B_SHA)
    check("pbr1br_protocol_hash_preserved", sha256_file(PROTO_1BR) == PBR1BR_SHA)
    check("pbr1c_protocol_hash_preserved", sha256_file(PROTO_1C) == PBR1C_SHA)
    prereq = proto["prerequisites"]
    hist_pub_ok = True
    for rel, sha in prereq["historical_pbr1c_public_outputs_sha256_preserved"].items():
        if not os.path.isfile(os.path.join(REPO, rel)) or sha256_file(os.path.join(REPO, rel)) != sha:
            hist_pub_ok = False
    check("historical_pbr1c_public_outputs_preserved", hist_pub_ok,
          len(prereq["historical_pbr1c_public_outputs_sha256_preserved"]))
    hist_priv_ok = True
    for rel, sha in prereq["historical_pbr1c_private_dependencies_sha256_preserved"].items():
        if not os.path.isfile(os.path.join(PRIV_1C, rel)) or sha256_file(os.path.join(PRIV_1C, rel)) != sha:
            hist_priv_ok = False
    check("historical_pbr1c_private_dependencies_preserved", hist_priv_ok,
          len(prereq["historical_pbr1c_private_dependencies_sha256_preserved"]))
    hist_br_priv_ok = True
    for rel, sha in prereq["historical_pbr1br_private_dependencies_sha256_preserved"].items():
        if not os.path.isfile(os.path.join(PRIV_1BR, rel)) or sha256_file(os.path.join(PRIV_1BR, rel)) != sha:
            hist_br_priv_ok = False
    check("historical_pbr1br_private_dependencies_preserved", hist_br_priv_ok,
          len(prereq["historical_pbr1br_private_dependencies_sha256_preserved"]))
    hist_br_pub_ok = True
    for rel, sha in prereq["historical_pbr1br_public_outputs_sha256_preserved"].items():
        if not os.path.isfile(os.path.join(REPO, rel)) or sha256_file(os.path.join(REPO, rel)) != sha:
            hist_br_pub_ok = False
    check("historical_pbr1br_public_outputs_preserved", hist_br_pub_ok,
          len(prereq["historical_pbr1br_public_outputs_sha256_preserved"]))
    check("deterministic_blas_numpy_environment",
          os.environ.get("OPENBLAS_CORETYPE") == "Haswell" and
          os.environ.get("FLEXIBLAS") == "openblas" and
          os.environ.get("NPY_DISABLE_CPU_FEATURES") == "X86_V4,AVX512_ICL,AVX512_SPR" and
          os.environ.get("OMP_NUM_THREADS") == "1" and
          os.environ.get("OPENBLAS_NUM_THREADS") == "1" and
          os.environ.get("MKL_NUM_THREADS") == "1")
    import ast
    tree = ast.parse(open(__file__, "r", encoding="utf-8").read())
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
    check("verifier_has_no_production_imports",
          not any(x.startswith(("pbr1a_", "pbr1b_", "pbr1br_", "pbr1c_", "pbr1cr_")) for x in imports),
          sorted(imports))
    import subprocess
    commits = subprocess.check_output(
        ["git", "-C", REPO, "log", "--all", "--reverse", "--format=%H", "--",
         "acmmm/paper_b/pbr1cr/CMJ_PBR1CR_PROTOCOL_FROZEN.json"], text=True).strip().splitlines()
    frozen_ok = False
    freeze_hash = None
    for commit in commits:
        try:
            blob = subprocess.check_output(
                ["git", "-C", REPO, "show", f"{commit}:acmmm/paper_b/pbr1cr/CMJ_PBR1CR_PROTOCOL_FROZEN.json"],
                stderr=subprocess.DEVNULL)
            if hashlib.sha256(blob).hexdigest() == sha256_file(PROTO):
                frozen_ok = True
                freeze_hash = commit
                for rel in ("acmmm/paper_b/PB_R1C_R_RESULTS.json",
                            "acmmm/paper_b/CMJ_PBR1CR_COMPARISON_TABLE.csv",
                            "acmmm/paper_b/PB_R1C_R_REPORT.md"):
                    if subprocess.run(["git", "-C", REPO, "cat-file", "-e", f"{commit}:{rel}"],
                                      stderr=subprocess.DEVNULL).returncode == 0:
                        frozen_ok = False
                break
        except subprocess.CalledProcessError:
            continue
    check("protocol_frozen_committed_before_outputs", frozen_ok, freeze_hash)


def stage1(proto):
    t0 = time.perf_counter(); c0 = time.process_time()
    compile_checks(proto)
    check("erratum_exists", os.path.isfile(ERRATUM))
    er = load_json(ERRATUM)
    check("erratum_confirms_probability_vs_logit_discrepancy",
          er.get("status") == "CONFIRMED_SPECIFICATION_DISCREPANCY_HISTORICAL_RESULTS_PRESERVED" and
          er.get("discrepancy", {}).get("aggregate_empirical_confirmation", {}).get(
              "max_abs_mean_bg_prob_error_across_17_rotations_x_4_conditions", 0.0) > 0.1)
    # Recompute historical raw-logit discrepancy from preserved PB-R1C rotation diagnostics.
    errs = []
    all_pair_reference = None
    for r in range(N_ROTATIONS):
        prd = load_json(os.path.join(PRIV_1C, "rotations", f"rot{r}.json"))
        if prd.get("protocol_sha256") != PBR1C_SHA:
            raise RuntimeError(f"historical PB-R1C rotation {r} protocol mismatch")
        td = prd["teacher_target_diagnostics"]
        for cond in CONDITIONS:
            no = td[f"{cond}|native|original"]["mean_soft_background_prob"]
            po = td[f"{cond}|pca16_standardized|original"]["mean_soft_background_prob"]
            nr = td[f"{cond}|native|bidirectional_bg_logit_match"]["mean_soft_background_prob"]
            pr = td[f"{cond}|pca16_standardized|bidirectional_bg_logit_match"]["mean_soft_background_prob"]
            errs += [abs(nr - po), abs(pr - no)]
            if cond == "all_pair" and r == 0:
                all_pair_reference = {"native_original": no, "pca16_original": po,
                                      "native_rawlogit": nr, "pca16_rawlogit": pr}
    emp = er["discrepancy"]["aggregate_empirical_confirmation"]
    check("historical_rawlogit_discrepancy_recomputed",
          close_num(max(errs), emp["max_abs_mean_bg_prob_error_across_17_rotations_x_4_conditions"],
                    "stage1_rawlogit_err")[0] and
          close_num(float(np.mean(errs)), emp["mean_abs_mean_bg_prob_error_across_17_rotations_x_4_conditions"],
                    "stage1_rawlogit_err")[0], {"max": max(errs), "mean": float(np.mean(errs))})
    # Independent synthetic matching tests using direct exp/sum softmax implementation.
    rng = np.random.Generator(np.random.PCG64(20261230))
    z = rng.normal(0.0, 2.0, size=(41, NUM_CLASSES))
    z_ref = rng.normal(0.3, 1.5, size=(37, NUM_CLASSES))
    q_ref = independent_reference_mean_bg_prob(z_ref)
    sol = independent_solve_delta(z, q_ref)
    q_self = independent_reference_mean_bg_prob(z)
    sol_self = independent_solve_delta(z, q_self)
    n = z.shape[0]
    idx = np.arange(n, dtype=np.float64)
    offs = np.sin(idx * 0.43) * 6.0 + np.cos(idx * 0.91) * 2.5
    sol_s = independent_solve_delta(z + offs[:, None], q_ref)
    p1 = _direct_softmax(z + np.eye(1, NUM_CLASSES, 0)[0][None, :] * sol["delta"])
    p2 = _direct_softmax((z + offs[:, None]) + np.eye(1, NUM_CLASSES, 0)[0][None, :] * sol_s["delta"])
    grid = np.linspace(-6.0, 6.0, 17)
    vals = np.array([_direct_mean_bg_prob(z, d) for d in grid], dtype=np.float64)
    za = z.copy(); za[:, 0] += sol["delta"]
    fg_before = z[:, 1:]; fg_after = za[:, 1:]
    pair_before = fg_before[:, None, :] - fg_before[:, :, None]
    pair_after = fg_after[:, None, :] - fg_after[:, :, None]
    check("stage1_independent_matching_residual", sol["residual_abs"] <= PROB_RESIDUAL_MAX,
          {"residual": sol["residual_abs"], "delta": sol["delta"]})
    check("stage1_independent_matching_identity_self_match",
          abs(sol_self["delta"]) <= 1e-12 and sol_self["residual_abs"] <= PROB_RESIDUAL_MAX,
          {"delta": sol_self["delta"], "residual": sol_self["residual_abs"]})
    check("stage1_independent_matching_common_offset_invariance",
          abs(sol["delta"] - sol_s["delta"]) <= 1e-10 and
          float(np.max(np.abs(p1 - p2))) <= 1e-10,
          {"delta_diff": abs(sol["delta"] - sol_s["delta"]), "prob_diff": float(np.max(np.abs(p1 - p2)))})
    check("stage1_independent_matching_monotonicity",
          bool(np.all(np.diff(vals) > 0.0)), {"min_step": float(np.min(np.diff(vals)))})
    check("stage1_independent_matching_foreground_preserved",
          bool(np.array_equal(fg_before, fg_after) and np.array_equal(pair_before, pair_after)))
    check("stage1_historical_rawlogit_example_nonzero_error",
          abs(all_pair_reference["native_rawlogit"] - all_pair_reference["pca16_original"]) > 0.01 and
          abs(all_pair_reference["pca16_rawlogit"] - all_pair_reference["native_original"]) > 0.01,
          all_pair_reference)
    check("stage1_erratum_protocol_erratum_hash",
          proto.get("spec_audit", {}).get("erratum_sha256") == sha256_file(ERRATUM))
    check("stage1_erratum_historical_unchanged_flag",
          er.get("historical_preservation", {}).get("pb_r1c_outputs_unchanged") is True and
          er.get("no_historical_modification") is True)
    return {"checks": CHECKS, "max_errors": MAX_ERR,
            "runtime": {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}}


def metrics_close_recursive(stored, recomputed, name, atol=TOL_ATOL, rtol=TOL_RTOL):
    """Compare nested metric dict/list with strict tolerance; ints/bools exact."""
    return metrics_recursive(stored, recomputed, name, atol, rtol)


def target_diag_ref(P):
    P = np.asarray(P, dtype=np.float64)
    n = P.shape[0]
    ent = -np.sum(P * np.log(np.maximum(P, PROB_CLIP)), axis=1)
    hard = np.argmax(P, axis=1)
    counts = np.bincount(hard, minlength=NUM_CLASSES)
    return {
        "n_rows": int(n),
        "mean_soft_background_prob": float(np.mean(P[:, 0])),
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


def _append_background_logit(z, delta):
    za = np.asarray(z, dtype=np.float64).copy()
    za[:, 0] += float(delta)
    return za


def _expected_env_ok(obj):
    exp = {"OPENBLAS_CORETYPE": "Haswell", "FLEXIBLAS": "openblas",
           "NPY_DISABLE_CPU_FEATURES": "X86_V4,AVX512_ICL,AVX512_SPR",
           "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    return all(obj.get(k) == v for k, v in exp.items())


def stage2(proto):
    t0 = time.perf_counter(); c0 = time.process_time()
    compile_checks(proto)
    counts_ok = True
    env_ok = True
    map_hash_ok = True
    preprocess_ok = True
    matching_ok = True
    teacher_diag_ok = True
    teacher_eval_ok = True
    reuse_orig_ok = True
    reuse_hist_ok = True
    new_preds_ok = True
    new_metrics_ok = True
    solver_meta_ok = True
    kkt_ok = True
    replay_ok = True
    n_kkt = 0
    n_pred_pairs = 0
    n_replays = 0
    n_orig_cells = 0
    n_hist_cells = 0
    max_delta_diff = 0.0
    max_match_resid = 0.0
    max_teacher_diag_err = 0.0
    max_teacher_eval_err = 0.0
    max_reuse_metric_err = 0.0
    max_new_metric_err = 0.0
    max_kkt_grad = 0.0
    max_obj_err = 0.0
    max_ref_w = 0.0
    max_ref_b = 0.0
    max_ref_obj = 0.0
    for r in range(N_ROTATIONS):
        rd = load_json(os.path.join(PRIV_1CR, "rotations", f"rot{r}.json"))
        if rd.get("protocol_sha256") != sha256_file(PROTO) or int(rd.get("rotation", -1)) != r:
            counts_ok = False
        if not _expected_env_ok(rd.get("numerical_environment", {})):
            env_ok = False
        cts = rd.get("counts", {})
        expected_counts = {
            "n_new_cells": 16, "n_new_fits": 16, "n_new_prediction_keys": 64,
            "n_new_model_maps": 16, "n_reused_original_cells": 16,
            "n_reused_historical_rawlogit_cells": 16, "n_teacher_target_diag": 24,
            "n_teacher_eval_variant_entries": 24,
        }
        if cts != expected_counts:
            counts_ok = False
        if (len(rd.get("new_cells", [])) != 16 or len(rd.get("fit_metadata", {})) != 16 or
                len(rd.get("reused_original_cells", [])) != 16 or
                len(rd.get("reused_historical_rawlogit_cells", [])) != 16 or
                len(rd.get("matching_metadata", {})) != 8 or
                len(rd.get("teacher_target_diagnostics", {})) != 24):
            counts_ok = False
        if not rd.get("solver_self_check", {}).get("passed"):
            solver_meta_ok = False
        if not rd.get("matching_self_test", {}).get("passed"):
            matching_ok = False
        roles = rotation_roles(r)
        anchors = roles["paired_anchor"]
        eval_ps = roles["eval"]
        if rd.get("roles") != roles:
            counts_ok = False
        # PB-R1C teacher maps
        ta = load_json(os.path.join(PRIV_1C, "teachers", f"rot{r}.json"))
        if ta.get("protocol_sha256") != PBR1C_SHA:
            map_hash_ok = False
        pb1c_rot_path = os.path.join(PRIV_1C, "rotations", f"rot{r}.json")
        pb1c_rot = load_json(pb1c_rot_path)
        if sha256_file(pb1c_rot_path) != rd.get("pbr1c_rotation_file_sha256"):
            map_hash_ok = False
        tm = np.load(os.path.join(PRIV_1C, "teachers", f"rot{r}.npz"))
        teacher_maps = {}
        for rep in TEACHERS:
            Wt = np.asarray(tm[f"W__{rep}"], dtype=np.float64)
            bt = np.asarray(tm[f"b__{rep}"], dtype=np.float64)
            hh = hashlib.sha256(Wt.tobytes() + bt.tobytes()).hexdigest()
            if hh != ta["teachers"][rep]["map_sha256"] or hh != rd["pbr1c_teacher_map_hashes"][rep]:
                map_hash_ok = False
            teacher_maps[rep] = (Wt, bt)
        tm.close()
        # Independent preprocessing and parity with PB-R1A
        imu_pool = load_pool_raw(roles["imu_only"], "inertial")
        pre_imu = fit_preprocess(imu_pool, pca_dim=16); del imu_pool
        vid_pool = load_pool_raw(roles["video_labeled"], "visual")
        pre_vid = fit_preprocess(vid_pool, pca_dim=32); del vid_pool
        r1a = load_json(os.path.join(PRIV_1A, "rotations", f"rot{r}.json"))
        for mod, pre in (("inertial", pre_imu), ("visual", pre_vid)):
            st = r1a["preprocessing"][mod]
            ok_sv, _ = close_arr(pre["singular_values"][:16], st["singular_values"], "stage2_pre_sv")
            ok_cs, _ = close_arr(pre["component_scale"][:16], st["component_scale"], "stage2_pre_cs")
            ok_int = (int(pre["n_train_rows"]) == int(st["n_train_rows"]) and
                      int(pre["active_dim"]) == int(st["active_dim"]) and
                      int(pre["valid_rank"]) == int(st["valid_rank"]))
            if not (ok_sv and ok_cs and ok_int):
                preprocess_ok = False
        # Eval features
        eval_imu = {"native": {}, "pca16": {}}
        eval_teacher_logits = {rep: {} for rep in TEACHERS}
        for p in eval_ps:
            zi = load_sampled_native(pre_imu, p, "inertial", None)
            eval_imu["native"][p] = zi
            eval_imu["pca16"][p] = transform_student_pca16(pre_imu, zi)
            zv = load_sampled_native(pre_vid, p, "visual", None)
            for rep in TEACHERS:
                Z = transform_teacher_rep(pre_vid, zv, rep)
                Wt, bt = teacher_maps[rep]
                eval_teacher_logits[rep][p] = Z @ Wt.T + bt[None, :]
        # Source labels only used after predictions for metrics.
        labels = load_labels()
        # Reused original cells parity against PB1BR source maps/predictions.
        p1br_models = np.load(os.path.join(PRIV_1BR, "models", f"rot{r}.npz"))
        p1br_preds = np.load(os.path.join(PRIV_1BR, "predictions", f"rot{r}.npz"))
        pb1c_reuse = {c["fit_id"]: c for c in pb1c_rot["reused_cells"]
                      if c.get("method") == METHOD and c.get("teacher_variant", ORIGINAL) == ORIGINAL and
                      c.get("teacher_representation") in TEACHERS and c.get("student_representation") in STUDENT_REPS}
        for cell in rd["reused_original_cells"]:
            fid = cell["fit_id"]
            srep = cell["student_representation"]
            trep = cell["teacher_representation"]
            if cell.get("teacher_variant") != ORIGINAL or cell.get("condition_key") not in CONDITIONS or srep not in STUDENT_REPS:
                reuse_orig_ok = False
            if trep not in TEACHERS:
                reuse_orig_ok = False
            src = pb1c_reuse.get(fid)
            if src is None:
                reuse_orig_ok = False
                continue
            Wm = np.asarray(p1br_models[f"W__{fid}"], dtype=np.float64)
            bm = np.asarray(p1br_models[f"b__{fid}"], dtype=np.float64)
            mets = {}
            for p in eval_ps:
                lg = eval_imu[srep][p] @ Wm.T + bm[None, :]
                pred = np.argmax(lg, axis=1).astype(np.int8)
                if not np.array_equal(pred, p1br_preds[f"{fid}|{p}"]):
                    reuse_orig_ok = False
                mets[p] = prob_metrics_logits(labels[p], lg)
            ok_a, ea = metrics_close_recursive(src["metrics_by_participant"], mets, "stage2_reuse_orig_src")
            ok_b, eb = metrics_close_recursive(cell["metrics_by_participant"], mets, "stage2_reuse_orig")
            max_reuse_metric_err = max(max_reuse_metric_err, ea, eb)
            if not (ok_a and ok_b):
                reuse_orig_ok = False
            n_orig_cells += 1
        p1br_models.close(); p1br_preds.close()
        # Reused historical raw-logit cells parity against PB-R1C source maps/predictions.
        p1c_models = np.load(os.path.join(PRIV_1C, "models", f"rot{r}.npz"))
        p1c_preds = np.load(os.path.join(PRIV_1C, "predictions", f"rot{r}.npz"))
        pb1c_hist = {c["fit_id"]: c for c in pb1c_rot["new_cells"]
                     if c.get("method") == METHOD and c.get("teacher_variant") == RAWLOGIT and
                     c.get("teacher_representation") in TEACHERS and c.get("student_representation") in STUDENT_REPS}
        for cell in rd["reused_historical_rawlogit_cells"]:
            fid = cell["fit_id"]
            srep = cell["student_representation"]
            trep = cell["teacher_representation"]
            if cell.get("teacher_variant") != RAWLOGIT or cell.get("condition_key") not in CONDITIONS or srep not in STUDENT_REPS or trep not in TEACHERS:
                reuse_hist_ok = False
            src = pb1c_hist.get(fid)
            if src is None:
                reuse_hist_ok = False
                continue
            Wm = np.asarray(p1c_models[f"W__{fid}"], dtype=np.float64)
            bm = np.asarray(p1c_models[f"b__{fid}"], dtype=np.float64)
            mets = {}
            for p in eval_ps:
                lg = eval_imu[srep][p] @ Wm.T + bm[None, :]
                pred = np.argmax(lg, axis=1).astype(np.int8)
                if not np.array_equal(pred, p1c_preds[f"{fid}|{p}"]):
                    reuse_hist_ok = False
                mets[p] = prob_metrics_logits(labels[p], lg)
            ok_a, ea = metrics_close_recursive(src["metrics_by_participant"], mets, "stage2_reuse_hist_src")
            ok_b, eb = metrics_close_recursive(cell["metrics_by_participant"], mets, "stage2_reuse_hist")
            max_reuse_metric_err = max(max_reuse_metric_err, ea, eb)
            if not (ok_a and ok_b):
                reuse_hist_ok = False
            n_hist_cells += 1
        p1c_model_maps = p1c_models
        # New map/model predictions/metrics/KKT
        new_preds = np.load(os.path.join(PRIV_1CR, "predictions", f"rot{r}.npz"))
        new_models = np.load(os.path.join(PRIV_1CR, "models", f"rot{r}.npz"))
        new_by_fid = {c["fit_id"]: c for c in rd["new_cells"]}
        if len(new_by_fid) != 16 or len(new_preds.files) != 64 or len(new_models.files) != 32:
            counts_ok = False
        # Rebuild independent teacher corrected targets per condition for KKT.
        P_corr = {}
        for cond in CONDITIONS:
            rows_by_p = manifest_rows(load_manifest(r, 42), cond)
            imu_anchor = {p: load_sampled_native(pre_imu, p, "inertial", rows_by_p[p]) for p in anchors}
            vid_anchor = {p: load_sampled_native(pre_vid, p, "visual", rows_by_p[p]) for p in anchors}
            X_by_student = {
                "native": np.concatenate([imu_anchor[p] for p in anchors], axis=0),
                "pca16": np.concatenate([transform_student_pca16(pre_imu, imu_anchor[p]) for p in anchors], axis=0),
            }
            z_by_teacher = {}
            for rep in TEACHERS:
                Wt, bt = teacher_maps[rep]
                Z = np.concatenate([transform_teacher_rep(pre_vid, vid_anchor[p], rep) for p in anchors], axis=0)
                z_by_teacher[rep] = Z @ Wt.T + bt[None, :]
            q_nat = independent_reference_mean_bg_prob(z_by_teacher["native"])
            q_pca = independent_reference_mean_bg_prob(z_by_teacher["pca16_standardized"])
            target_by_teacher = {"native": q_pca, "pca16_standardized": q_nat}
            for trep in TEACHERS:
                z = z_by_teacher[trep]
                target_q = target_by_teacher[trep]
                meta = rd["matching_metadata"].get(f"{cond}|{trep}")
                if meta is None:
                    matching_ok = False
                    continue
                if meta.get("reference_teacher") != ("pca16_standardized" if trep == "native" else "native"):
                    matching_ok = False
                if not all(meta.get("checks", {}).values()):
                    matching_ok = False
                if float(meta.get("residual_abs", 1.0)) > PROB_RESIDUAL_MAX:
                    matching_ok = False
                ok, checks, det = _independent_matching_properties(z, target_q, meta["delta"])
                max_delta_diff = max(max_delta_diff, det["delta_diff"])
                max_match_resid = max(max_match_resid, det["residual_independent"],
                                      abs(_direct_mean_bg_prob(z, meta["delta"]) - target_q))
                if not ok:
                    matching_ok = False
                # stored source/target/adjusted means
                ok_t, _ = close_num(meta["target_reference_mean_bg_prob"], target_q, "stage2_target_q")
                ok_src, _ = close_num(meta["source_mean_bg_prob_before"], independent_reference_mean_bg_prob(z), "stage2_source_q")
                adj_direct = _direct_mean_bg_prob(z, meta["delta"])
                ok_adj, _ = close_num(meta["adjusted_mean_bg_prob"], adj_direct, "stage2_adjusted_q")
                if not (ok_t and ok_src and ok_adj):
                    matching_ok = False
                P = _direct_softmax(_append_background_logit(z, meta["delta"]))
                P_corr[cond] = P_corr.get(cond, {})
                P_corr[cond][trep] = (P, X_by_student)
                # Corrected teacher target diagnostic
                dg_ref = target_diag_ref(P)
                got = rd["teacher_target_diagnostics"].get(f"{cond}|{trep}|{PROB_MATCH}")
                if got is None:
                    teacher_diag_ok = False
                else:
                    ok, err = metrics_recursive(got, dg_ref, "stage2_teacher_diag")
                    max_teacher_diag_err = max(max_teacher_diag_err, err)
                    if not ok:
                        teacher_diag_ok = False
                # Corrected teacher eval-video metrics using same selected-anchor delta
                em_got = rd["teacher_eval_metrics_by_condition"][cond][trep][PROB_MATCH]
                for p in eval_ps:
                    lgev = eval_teacher_logits[trep][p].copy()
                    lgev[:, 0] += float(meta["delta"])
                    em_ref = prob_metrics_logits(labels[p], lgev)
                    ok, err = metrics_recursive(em_got[p], em_ref, "stage2_teacher_eval")
                    max_teacher_eval_err = max(max_teacher_eval_err, err)
                    if not ok:
                        teacher_eval_ok = False
                # Reused original/rawlogit teacher target and eval metrics parity vs PB1C
                for variant in (ORIGINAL, RAWLOGIT):
                    got_old = rd["teacher_target_diagnostics"].get(f"{cond}|{trep}|{variant}")
                    src_old = pb1c_rot["teacher_target_diagnostics"].get(f"{cond}|{trep}|{variant}")
                    if got_old is None or src_old is None:
                        teacher_diag_ok = False
                    else:
                        ok, err = metrics_recursive(src_old, got_old, "stage2_old_diag")
                        max_teacher_diag_err = max(max_teacher_diag_err, err)
                        if not ok:
                            teacher_diag_ok = False
                    em_old = rd["teacher_eval_metrics_by_condition"][cond][trep].get(variant)
                    em_src = pb1c_rot["teacher_eval_metrics_by_condition"][cond][trep].get(variant)
                    if em_old is None or em_src is None:
                        teacher_eval_ok = False
                    else:
                        ok, err = metrics_recursive(em_src, em_old, "stage2_old_teachereval")
                        max_teacher_eval_err = max(max_teacher_eval_err, err)
                        if not ok:
                            teacher_eval_ok = False
            # New cells for this condition: predictions/metrics/KKT/replay
            for cell in rd["new_cells"]:
                if cell["condition_key"] != cond:
                    continue
                fid = cell["fit_id"]
                meta_fit = rd["fit_metadata"][fid]
                srep = cell["student_representation"]
                trep = cell["teacher_representation"]
                if (cell.get("teacher_variant") != PROB_MATCH or srep not in STUDENT_REPS or trep not in TEACHERS or
                        cell.get("method") != METHOD or cell.get("seeds") != SEEDS):
                    counts_ok = False
                Wm = np.asarray(new_models[f"W__{fid}"], dtype=np.float64)
                bm = np.asarray(new_models[f"b__{fid}"], dtype=np.float64)
                mets = {}
                for p in eval_ps:
                    lg = eval_imu[srep][p] @ Wm.T + bm[None, :]
                    pred = np.argmax(lg, axis=1).astype(np.int8)
                    if not np.array_equal(pred, new_preds[f"{fid}|{p}"]):
                        new_preds_ok = False
                    n_pred_pairs += 1
                    mets[p] = prob_metrics_logits(labels[p], lg)
                ok, err = metrics_close_recursive(cell["metrics_by_participant"], mets, "stage2_new_metrics")
                max_new_metric_err = max(max_new_metric_err, err)
                if not ok:
                    new_metrics_ok = False
                if not (meta_fit.get("converged") is True and
                        meta_fit.get("silent_iteration_limit_acceptance") is False and
                        float(meta_fit.get("grad_inf_norm", 999)) <= SOLVER_GTOL and
                        float(meta_fit.get("gtol", 999)) <= SOLVER_GTOL):
                    solver_meta_ok = False
                P, X_by_student = P_corr[cond][trep]
                X = X_by_student[srep]
                theta = np.concatenate([Wm.T.reshape(-1, order="F"), bm])
                f_re, g_re = obj_grad_ref(theta, X, P, 1.0)
                gmax = float(np.max(np.abs(g_re)))
                max_kkt_grad = max(max_kkt_grad, gmax)
                if gmax > SOLVER_GTOL:
                    kkt_ok = False
                    print(f"KKT_FAIL r={r} fid={fid} gmax={gmax:.3e}", flush=True)
                ok_f, ef = close_num(f_re, meta_fit["objective"], "stage2_objective")
                max_obj_err = max(max_obj_err, ef)
                if not ok_f:
                    kkt_ok = False
                n_kkt += 1
                do_ref = (r in (0, 8, 16) and cond in ("3m_uniform", "10m_uniform")) or \
                         (r == 0 and cond == "all_pair")
                if do_ref:
                    ref = reference_solve(X, P, C=1.0, gtol=SOLVER_GTOL)
                    n_replays += 1
                    okw, ew = close_arr(ref["W"].T, Wm, "stage2_ref_W")
                    okb, eb = close_arr(ref["b"], bm, "stage2_ref_b")
                    oko, eo = close_num(ref["objective"], f_re, "stage2_ref_obj")
                    max_ref_w = max(max_ref_w, ew); max_ref_b = max(max_ref_b, eb); max_ref_obj = max(max_ref_obj, eo)
                    if not (okw and okb and oko):
                        replay_ok = False
                        print(f"REF_FAIL r={r} fid={fid} ew={ew} eb={eb} eo={eo}", flush=True)
                    for p in eval_ps:
                        lg_ref = eval_imu[srep][p] @ ref["W"] + ref["b"][None, :]
                        lg_st = eval_imu[srep][p] @ Wm.T + bm[None, :]
                        if not np.array_equal(np.argmax(lg_ref, axis=1), np.argmax(lg_st, axis=1)):
                            replay_ok = False
        new_preds.close(); new_models.close(); p1c_model_maps.close(); p1c_preds.close()
    check("stage2_deterministic_env_and_protocol", env_ok and counts_ok)
    check("stage2_teacher_map_hashes_and_pb1c_dependencies", map_hash_ok)
    check("stage2_preprocessing_parity_all_rotations", preprocess_ok)
    check("stage2_independent_probability_matching_all_rotations", matching_ok,
          {"max_delta_diff": max_delta_diff, "max_residual": max_match_resid})
    check("stage2_teacher_target_diagnostics_corrected_and_reused", teacher_diag_ok, max_teacher_diag_err)
    check("stage2_teacher_eval_metrics_corrected_and_reused", teacher_eval_ok, max_teacher_eval_err)
    check("stage2_reused_original_and_historical_parity",
          reuse_orig_ok and reuse_hist_ok and n_orig_cells == 16 * 17 and n_hist_cells == 16 * 17,
          {"orig_cells": n_orig_cells, "hist_cells": n_hist_cells, "max_metric_err": max_reuse_metric_err})
    check("stage2_new_predictions_and_probability_metrics",
          new_preds_ok and new_metrics_ok and n_pred_pairs == 16 * 4 * 17,
          {"pairs": n_pred_pairs, "max_metric_err": max_new_metric_err})
    check("stage2_solver_metadata_strict_convergence", solver_meta_ok)
    check("stage2_all_new_fits_independent_kkt",
          kkt_ok and n_kkt == 16 * 17,
          {"n_fits": n_kkt, "max_grad": max_kkt_grad, "max_obj_err": max_obj_err})
    check("stage2_representative_reference_replay",
          replay_ok and n_replays == 28,
          {"n_replays": n_replays, "max_W": max_ref_w, "max_b": max_ref_b, "max_obj": max_ref_obj})
    return {"checks": CHECKS, "max_errors": MAX_ERR,
            "runtime": {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}}


# ---------- stage3 aggregate / contrasts / CSV ----------
def stage3(proto):
    t0 = time.perf_counter(); c0 = time.process_time()
    compile_checks(proto)
    check("results_json_exists", os.path.isfile(RESULTS))
    check("csv_exists", os.path.isfile(CSV_PATH))
    res = load_json(RESULTS)
    check("results_schema_protocol_erratum",
          res.get("schema") == "pbr1cr-public-results-v1" and
          res.get("protocol_sha256") == sha256_file(PROTO) and
          res.get("background_match_erratum_sha256") == sha256_file(ERRATUM))
    check("results_deterministic_env", _expected_env_ok(res.get("numerical_environment", {})))
    stu_units = collections.defaultdict(lambda: collections.defaultdict(list))
    tea_units = collections.defaultdict(lambda: collections.defaultdict(list))
    match_records = collections.defaultdict(list)
    probe_records = collections.defaultdict(list)
    for r in range(N_ROTATIONS):
        rd = load_json(os.path.join(PRIV_1CR, "rotations", f"rot{r}.json"))
        for cell in rd["new_cells"] + rd["reused_original_cells"] + rd["reused_historical_rawlogit_cells"]:
            key = (cell["condition_key"], cell["teacher_representation"], cell["teacher_variant"],
                   cell["student_representation"], cell["method"])
            for _seed in cell["seeds"]:
                for p, met in cell["metrics_by_participant"].items():
                    stu_units[key][p].append(met)
        for cond, d1 in rd["teacher_eval_metrics_by_condition"].items():
            for trep, d2 in d1.items():
                for variant, d3 in d2.items():
                    for p, met in d3.items():
                        tea_units[(cond, trep, variant)][p].append(met)
        for k, rec in rd["matching_metadata"].items():
            cond, trep = k.split("|")
            match_records[(cond, trep)].append(rec)
        for cond, rec in rd["historical_rawlogit_reconstruction"].items():
            probe_records[cond].append(rec)

    def build_pm(units, expected, label):
        out = {}
        for key, pmap in sorted(units.items()):
            if set(pmap.keys()) != set(PARTICIPANTS) or any(len(v) != expected for v in pmap.values()):
                raise RuntimeError(f"bad units {label} {key}")
            out[key] = {}
            for p in PARTICIPANTS:
                recs = pmap[p]
                rec = {m: float(np.mean([x[m] for x in recs])) for m in CORE_METRICS}
                rec["per_class"] = {str(c): {sub: float(np.mean([x["per_class"][str(c)][sub] for x in recs]))
                                             for sub in ("precision", "recall", "f1", "support")}
                                    for c in range(NUM_CLASSES)}
                for f in DIAG_FIELDS:
                    if f in recs[0]:
                        rec[f] = float(np.mean([x[f] for x in recs]))
                out[key][p] = rec
        return out

    pm_stu = build_pm(stu_units, 20, "student")
    pm_tea = build_pm(tea_units, 4, "teacher")
    check("stage3_student_cell_keys", len(pm_stu) == 48, len(pm_stu))
    check("stage3_teacher_cell_keys", len(pm_tea) == 24, len(pm_tea))
    agg_ok = True
    max_agg_err = 0.0
    for key, pm in pm_stu.items():
        cond, trep, variant, srep, method = key
        got = res["student_aggregate"].get(cond, {}).get(trep, {}).get(variant, {}).get(srep, {}).get(method)
        if got is None:
            agg_ok = False; continue
        for m in CORE_METRICS:
            vals = [pm[p][m] for p in PARTICIPANTS]
            for fld, v in (("mean", float(np.mean(vals))), ("std", float(np.std(vals, ddof=1))),
                           ("sem", float(np.std(vals, ddof=1) / math.sqrt(17))),
                           ("median", float(np.median(vals))), ("min", float(np.min(vals))),
                           ("max", float(np.max(vals)))):
                ok, err = close_num(v, got["metrics"][m][fld], "stage3_stu_agg")
                max_agg_err = max(max_agg_err, err); agg_ok = agg_ok and ok
        for c in range(NUM_CLASSES):
            for sub in ("precision", "recall", "f1", "support"):
                vals = [pm[p]["per_class"][str(c)][sub] for p in PARTICIPANTS]
                ok, err = close_num(float(np.mean(vals)), got["per_class"][str(c)][sub]["mean"], "stage3_stu_pc")
                max_agg_err = max(max_agg_err, err); agg_ok = agg_ok and ok
                ok, err = close_num(float(np.std(vals, ddof=1)), got["per_class"][str(c)][sub]["std"], "stage3_stu_pc_std")
                max_agg_err = max(max_agg_err, err); agg_ok = agg_ok and ok
        for f in DIAG_FIELDS:
            if f in pm[PARTICIPANTS[0]]:
                if f not in got.get("diagnostics", {}):
                    agg_ok = False; continue
                vals = [pm[p][f] for p in PARTICIPANTS]
                ok, err = close_num(float(np.mean(vals)), got["diagnostics"][f]["mean"], "stage3_stu_diag")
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
                ok, err = close_num(v, got["metrics"][m][fld], "stage3_tea_agg")
                max_agg_err = max(max_agg_err, err); agg_ok = agg_ok and ok
        for c in range(NUM_CLASSES):
            for sub in ("precision", "recall", "f1", "support"):
                vals = [pm[p]["per_class"][str(c)][sub] for p in PARTICIPANTS]
                ok, err = close_num(float(np.mean(vals)), got["per_class"][str(c)][sub]["mean"], "stage3_tea_pc")
                max_agg_err = max(max_agg_err, err); agg_ok = agg_ok and ok
        for f in DIAG_FIELDS:
            if f in pm[PARTICIPANTS[0]]:
                if f not in got.get("diagnostics", {}):
                    agg_ok = False; continue
                vals = [pm[p][f] for p in PARTICIPANTS]
                ok, err = close_num(float(np.mean(vals)), got["diagnostics"][f]["mean"], "stage3_tea_diag")
                max_agg_err = max(max_agg_err, err); agg_ok = agg_ok and ok
    check("stage3_student_teacher_aggregates_reconstructed", agg_ok, max_agg_err)
    # matching metadata aggregate & probe aggregate reconstruction
    m_ok = True
    max_m_err = 0.0
    for (cond, trep), recs in match_records.items():
        got = res["matching_metadata_aggregate"].get(cond, {}).get(trep)
        if got is None or len(recs) != 17:
            m_ok = False; continue
        fields = {
            "residual_abs_max": max(x["residual_abs"] for x in recs),
            "residual_abs_mean": float(np.mean([x["residual_abs"] for x in recs])),
            "iterations_max": int(max(x["iterations"] for x in recs)),
            "offset_delta_diff_max": max(x["check_details"]["offset_delta_diff"] for x in recs),
            "identity_delta_abs_max": max(abs(x["check_details"]["identity_delta"]) for x in recs),
            "identity_residual_max": max(x["check_details"]["identity_residual"] for x in recs),
            "monotonicity_min_step": min(x["check_details"]["monotonicity_min_step"] for x in recs),
            "derivative_at_root_min": min(x["check_details"]["derivative_at_root"] for x in recs),
        }
        for fld, val in fields.items():
            ok, err = close_num(val, got[fld], "stage3_match_meta")
            max_m_err = max(max_m_err, err); m_ok = m_ok and ok
        if bool(got["all_checks_passed"]) != bool(all(all(x["checks"].values()) for x in recs)):
            m_ok = False
    check("stage3_matching_metadata_aggregate_reconstructed", m_ok, max_m_err)
    p_ok = True
    max_p_err = 0.0
    for cond, recs in probe_records.items():
        got = res["historical_rawlogit_probe_aggregate"].get(cond)
        if got is None or len(recs) != 17:
            p_ok = False; continue
        raw_nat_err = [abs(x["rawlogit_matched_mean_bg_prob_native"] - x["original_mean_bg_prob_pca16_standardized"]) for x in recs]
        raw_pca_err = [abs(x["rawlogit_matched_mean_bg_prob_pca16_standardized"] - x["original_mean_bg_prob_native"]) for x in recs]
        for fld, val in (("rawlogit_native_mean_prob_abs_error_vs_pca16_target", float(np.mean(raw_nat_err))),
                         ("rawlogit_pca16_mean_prob_abs_error_vs_native_target", float(np.mean(raw_pca_err)))):
            ok, err = close_num(val, got[fld]["mean"], "stage3_probe")
            max_p_err = max(max_p_err, err); p_ok = p_ok and ok
    check("stage3_historical_probe_aggregate_reconstructed", p_ok, max_p_err)
    # Contrasts
    contrasts = res["contrasts"]
    exp_cats = collections.Counter(["corrected_vs_original"] * 16 +
                                   ["equal_pca16_bg_mean_comparison"] * 8 +
                                   ["equal_native_bg_mean_comparison"] * 8 +
                                   ["corrected_vs_historical_rawlogit"] * 16 +
                                   ["teacher_student_interaction_equal_bg_mean"] * 8 +
                                   ["correction_x_student_interaction"] * 8 +
                                   ["teacher_video_minus_student_imu_gap"] * 48)
    ci_ok = (len(contrasts) == 112 and collections.Counter(v["category"] for v in contrasts.values()) == exp_cats)
    boot_idx = {m: i + 1 for i, m in enumerate(BOOT_METRICS)}
    max_ci_err = 0.0

    def get_vec(source, key, metric):
        pm = pm_stu[tuple(key)] if source == "student" else pm_tea[tuple(key)]
        return np.asarray([pm[p][metric] for p in PARTICIPANTS], dtype=np.float64)

    def get_pc_vec(source, key, c, sub):
        pm = pm_stu[tuple(key)] if source == "student" else pm_tea[tuple(key)]
        return np.asarray([pm[p]["per_class"][str(c)][sub] for p in PARTICIPANTS], dtype=np.float64)

    for idx, (name, obj) in enumerate(contrasts.items(), start=1):
        if int(obj["comparison_index"]) != idx:
            ci_ok = False
        for metric in BOOT_METRICS:
            vec = np.zeros(17, dtype=np.float64)
            for t in obj["terms"]:
                vec = vec + float(t["coef"]) * get_vec(t["source"], t["key"], metric)
            kkey = [BOOTSTRAP_BASE, idx, boot_idx[metric]]
            if obj["bootstrap_keys"][metric] != kkey:
                ci_ok = False
            b = bootstrap(vec, kkey)
            got = obj["metrics"][metric]
            for fld in ("diff_mean", "ci95_low", "ci95_high"):
                ok, err = close_num(b[fld], got[fld], "stage3_ci")
                max_ci_err = max(max_ci_err, err); ci_ok = ci_ok and ok
            for fld in ("positive", "negative", "zero", "draws"):
                if int(b[fld]) != int(got[fld]):
                    ci_ok = False
        if "per_class_changes" in obj:
            for c in range(NUM_CLASSES):
                pc = obj["per_class_changes"].get(str(c))
                if pc is None:
                    ci_ok = False; continue
                vec = np.zeros(17, dtype=np.float64)
                for t in obj["terms"]:
                    vec = vec + float(t["coef"]) * get_pc_vec(t["source"], t["key"], c, "f1")
                ok, err = close_num(float(np.mean(vec)), pc["f1_diff_mean"], "stage3_pc_change")
                max_ci_err = max(max_ci_err, err); ci_ok = ci_ok and ok
                if int(np.sum(vec > 0)) != int(pc["f1_positive"]) or \
                        int(np.sum(vec < 0)) != int(pc["f1_negative"]) or \
                        int(np.sum(vec == 0)) != int(pc["f1_zero"]):
                    ci_ok = False
                for sub in ("precision", "recall"):
                    vec2 = np.zeros(17, dtype=np.float64)
                    for t in obj["terms"]:
                        vec2 = vec2 + float(t["coef"]) * get_pc_vec(t["source"], t["key"], c, sub)
                    ok, err = close_num(float(np.mean(vec2)), pc[f"{sub}_diff_mean"], "stage3_pc_change")
                    max_ci_err = max(max_ci_err, err); ci_ok = ci_ok and ok
    check("stage3_112_contrasts_bootstrap_interactions_gaps_reconstructed", ci_ok,
          {"n_contrasts": len(contrasts), "max_err": max_ci_err, "categories": dict(exp_cats)})
    # CSV consistency
    with open(CSV_PATH, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    csv_ok = True
    summary_seen = set()
    contrast_seen = set()
    pc_change_seen = set()
    for row in rows:
        rt = row["record_type"]
        if rt == "summary" and row["category"] == "student":
            ent = res["student_aggregate"].get(row["condition"], {}).get(row["teacher_representation"], {}).get(
                row["teacher_variant"], {}).get(row["student_representation"], {}).get(row["method"])
            st = ent["metrics"].get(row["metric"]) if ent else None
            if st is None or abs(float(row["mean"]) - float(st["mean"])) > 1e-10 + 1e-8 * abs(float(st["mean"])):
                csv_ok = False
            summary_seen.add((row["condition"], row["teacher_representation"], row["teacher_variant"],
                              row["student_representation"], row["metric"]))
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
            contrast_seen.add((name, row["metric"]))
            for fld in ("diff_mean", "ci95_low", "ci95_high"):
                if abs(float(row[fld]) - float(st[fld])) > 1e-10 + 1e-8 * abs(float(st[fld])):
                    csv_ok = False
            for fld in ("positive", "negative", "zero"):
                if int(row[fld]) != int(st[fld]):
                    csv_ok = False
        elif rt == "contrast_per_class_change":
            name = row["notes"]; c = row["class_id"]
            if name not in contrasts or "per_class_changes" not in contrasts[name]:
                csv_ok = False; continue
            pc = contrasts[name]["per_class_changes"].get(str(c))
            if pc is None or abs(float(row["diff_mean"]) - float(pc["f1_diff_mean"])) > 1e-10 + 1e-8 * abs(float(pc["f1_diff_mean"])):
                csv_ok = False
            if int(row["positive"]) != int(pc["f1_positive"]) or int(row["negative"]) != int(pc["f1_negative"]) or int(row["zero"]) != int(pc["f1_zero"]):
                csv_ok = False
            pc_change_seen.add((name, str(c)))
    for name, obj in contrasts.items():
        for m in BOOT_METRICS:
            if (name, m) not in contrast_seen:
                csv_ok = False
        if "per_class_changes" in obj:
            for c in range(NUM_CLASSES):
                if (name, str(c)) not in pc_change_seen:
                    csv_ok = False
    for cond in CONDITIONS:
        for trep in TEACHERS:
            for var in VARIANTS:
                for srep in STUDENT_REPS:
                    for m in CORE_METRICS:
                        if (cond, trep, var, srep, m) not in summary_seen:
                            csv_ok = False
    check("stage3_csv_consistency", csv_ok, {"rows": len(rows), "bytes": os.path.getsize(CSV_PATH)})
    # Privacy scan
    bad = []
    def scan(obj, path=""):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k.startswith("sbj_") or k in ("participant_means", "participant_means_private"):
                    bad.append(path + "/" + k)
                scan(v, path + "/" + str(k))
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                scan(v, path + f"[{i}]")
    scan(res)
    res_txt = open(RESULTS, "r", encoding="utf-8").read()
    csv_txt = open(CSV_PATH, "r", encoding="utf-8").read()
    err_txt = open(ERRATUM, "r", encoding="utf-8").read()
    priv_ok = not bad and "sbj_" not in csv_txt and "/panfs/" not in res_txt and "/panfs/" not in csv_txt and "/panfs/" not in err_txt
    for tok in ("W__", "b__", "predictions/rot", "logits_by_participant"):
        if tok in res_txt or tok in csv_txt:
            priv_ok = False
    check("stage3_public_privacy_scan", priv_ok, bad[:3])
    return {"checks": CHECKS, "max_errors": MAX_ERR,
            "runtime": {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}}


def stage4(proto):
    t0 = time.perf_counter(); c0 = time.process_time()
    compile_checks(proto)
    check("results_csv_erratum_exist", os.path.isfile(RESULTS) and os.path.isfile(CSV_PATH) and os.path.isfile(ERRATUM))
    res = load_json(RESULTS)
    check("results_schema_and_protocol", res.get("schema") == "pbr1cr-public-results-v1" and
          res.get("protocol_sha256") == sha256_file(PROTO) and
          res.get("background_match_erratum_sha256") == sha256_file(ERRATUM))
    # Historical preservation explicit
    hist_ok = True
    for rel, sha in proto["prerequisites"]["historical_pbr1c_public_outputs_sha256_preserved"].items():
        pth = os.path.join(REPO, rel)
        if not os.path.isfile(pth) or sha256_file(pth) != sha:
            hist_ok = False
    check("stage4_historical_pbr1c_public_outputs_byte_preserved", hist_ok,
          len(proto["prerequisites"]["historical_pbr1c_public_outputs_sha256_preserved"]))
    hist_priv_ok = True
    for rel, sha in proto["prerequisites"]["historical_pbr1c_private_dependencies_sha256_preserved"].items():
        pth = os.path.join(PRIV_1C, rel)
        if not os.path.isfile(pth) or sha256_file(pth) != sha:
            hist_priv_ok = False
    check("stage4_historical_pbr1c_private_dependencies_preserved", hist_priv_ok)
    # Privacy re-check
    res_txt = open(RESULTS, "r", encoding="utf-8").read()
    csv_txt = open(CSV_PATH, "r", encoding="utf-8").read()
    err_txt = open(ERRATUM, "r", encoding="utf-8").read()
    check("stage4_privacy_scan", "sbj_" not in csv_txt and "/panfs/" not in res_txt and "/panfs/" not in csv_txt and "/panfs/" not in err_txt and "W__" not in res_txt)
    # Report check if present (initial stage4 may run before closeout builder; final rerun after)
    if os.path.isfile(REPORT):
        rep = open(REPORT, "r", encoding="utf-8").read()
        check("stage4_report_exists_and_protocol_linked",
              "PB_R1C_R_COMPLETE_VERIFIED" in rep and sha256_file(PROTO) in rep and
              sha256_file(ERRATUM) in rep and "bidirectional_bg_prob_match" in rep)
    else:
        check("stage4_report_pending_finalizer", True)
    # Resource accounting if present
    if os.path.isfile(ACCOUNTING):
        acc = load_json(ACCOUNTING)
        actual_priv = sum(os.path.getsize(os.path.join(dp, f))
                          for dp, dn, fs in os.walk(PRIV_1CR) for f in fs)
        ok_cap = (float(acc["cpu_core_hours_total"]) <= 12.0 and
                  int(acc["new_private_bytes"]) <= 2147483648 and
                  int(acc["public_additions_bytes"]) <= 12000000 and
                  float(acc["gpu_hours"]) == 0.0 and
                  int(acc["downloads_of_datasets_packages_checkpoints"]) == 0 and
                  int(acc["installations"]) == 0 and
                  bool(acc["within_cpu_cap"]) and bool(acc["within_private_cap"]) and
                  bool(acc["within_public_cap"]) and actual_priv <= 2147483648)
        check("stage4_resource_caps_accounting", ok_cap,
              {"cpu": acc["cpu_core_hours_total"], "private": actual_priv,
               "public": acc["public_additions_bytes"]})
    else:
        check("stage4_resource_accounting_pending_finalizer", True)
    check("stage4_solver_and_matching_summaries",
          res["solver_diagnostics"]["n_new_fits"] == 272 and
          res["solver_diagnostics"]["all_converged"] is True and
          res["solver_diagnostics"]["n_converged"] == 272 and
          res["solver_diagnostics"]["max_grad_inf_norm"] <= SOLVER_GTOL and
          res["reuse_parity"]["matching_actual_checks_all_passed"] is True and
          res["reuse_parity"]["matching_self_test_all_rotations_passed"] is True and
          res["reuse_parity"]["original_predictions_all_exact"] is True and
          res["reuse_parity"]["historical_predictions_all_exact"] is True)
    return {"checks": CHECKS, "max_errors": MAX_ERR,
            "runtime": {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}}


def write_receipt(stage, details):
    path = os.path.join(STAGE, f"CMJ_PBR1CR_TASK{stage}_VERIFICATION_RECEIPT.json")
    summary = {
        "schema": f"cmj-pbr1cr-task{stage}-verification-receipt-v1", "stage": int(stage),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": sha256_file(PROTO),
        "verifier": "acmmm/paper_b/pbr1cr/pbr1cr_verify.py",
        "verifier_sha256": sha256_file(__file__),
        "tolerances": {"atol": TOL_ATOL, "rtol": TOL_RTOL, "discrete_exact": True,
                       "student_solver_grad_inf_norm_max": SOLVER_GTOL,
                       "probability_matching_residual_max": PROB_RESIDUAL_MAX},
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
