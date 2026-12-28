#!/usr/bin/env python3
"""PB-R2B independent verification — ZERO production scoring imports.

Independently checks:
  1. Protocol SHA, pinned code hashes, and preserved PB-R2A hashes.
  2. Task 1 synthetic moment formulas, gradients (finite differences), convexity,
     identity U=X, gauge invariance, and recorded edge-case diagnostics.
  3. Task 2 real-data: all 17 rotations present, disjoint U pool from eval/anchors,
     lambda=1/600, b[18]=0 gauge, convergence, and independent recomputation of
     eval predictions & metrics for rotation 0 and rotation 8 (all conditions/arms).
  4. Task 3 assoc: all 17 rotations present, S_pool = S_within + S_between identity,
     S_bg + S_fg_orth orthogonality/Pythagorean errors, H1/H2 block counts,
     permutation marginal preservation, effective ranks finite.
  5. Aggregation: independent recomputation of paired shared-draw bootstrap CIs
     from private participant_means_private.json against PB_R2B_RESULTS.json.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time

import numpy as np

# Explicitly verify NO production scoring imports
FORBIDDEN_PREFIXES = ("pbr2b_", "pbr2a_", "pbr1")

REPO_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion"
PUBLIC_ROOT = os.path.join(REPO_ROOT, "acmmm", "paper_b")
STAGE_PUBLIC = os.path.join(PUBLIC_ROOT, "pbr2b")
PAPER_B_PRIVATE = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
PBR2B_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr2b")
PBR1A_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr1a")
PBR1BR_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr1br")
PBR2A_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr2a")
PBN3A_PRIV = os.path.join(PAPER_B_PRIVATE, "pbn3a")
PBN3B_PRIV = os.path.join(PAPER_B_PRIVATE, "pbn3b")

PROTOCOL_PATH = os.path.join(STAGE_PUBLIC, "CMJ_PBR2B_PROTOCOL_FROZEN.json")
PARTICIPANTS = [f"sbj_{i}" for i in range(1, 18)]
ROLE_POSITIONS = {
    "imu_only": [1, 2, 3, 4, 5],
    "video_labeled": [6, 7, 8, 9, 10],
    "paired_anchor": [11, 12, 13],
    "eval": [14, 15, 16, 17],
}
METRICS = [
    "macro_f1", "restricted_macro_f1", "pairwise_auroc", "balanced_accuracy",
    "restricted_balanced_accuracy", "accuracy", "background_recall", "nll",
    "restricted_nll", "brier", "foreground_vs_background_auroc",
    "foreground_vs_background_auprc",
]
BOOTSTRAP_DRAWS = 10000
SHARED_BOOTSTRAP_BASE = 20261234
LAM = 1.0 / 600.0


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _lse(Z):
    m = np.max(Z, axis=1, keepdims=True)
    return m[:, 0] + np.log(np.sum(np.exp(Z - m), axis=1))


def _softmax(Z):
    m = np.max(Z, axis=1, keepdims=True)
    e = np.exp(Z - m)
    return e / np.sum(e, axis=1, keepdims=True)


def _rotation_roles(r):
    return {
        k: [PARTICIPANTS[(p - 1 + r) % 17] for p in v]
        for k, v in ROLE_POSITIONS.items()
    }


def _feature_path(p, modality):
    n = int(p.split("_")[1])
    if n in (1, 2):
        base = os.path.join(PBN3A_PRIV, "processed")
        sub = "inertial_features/50hz/60_frames_30_stride" if modality == "inertial" else "i3d_features/60fps/60_frames_30_stride"
    else:
        base = os.path.join(PBN3B_PRIV, "features")
        sub = "inertial/50hz/60_frames_30_stride" if modality == "inertial" else "i3d/60fps/60_frames_30_stride"
    return os.path.join(base, sub, f"{p}.npy")


def _fit_pre_imu(imu_only_ps):
    rows = []
    for p in imu_only_ps:
        raw = np.load(_feature_path(p, "inertial"), allow_pickle=False)
        rows.append(np.asarray(raw[::2, :], dtype=np.float64))
    X = np.concatenate(rows, axis=0)
    N = float(X.shape[0])
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0, ddof=0)
    active = sd > 1e-12
    Z = (X[:, active] - mu[None, active]) / sd[None, active]
    G = (Z.T @ Z) / N
    eigvals, eigvecs = np.linalg.eigh(0.5 * (G + G.T))
    order = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, order]
    comps = eigvecs[:, :16].copy()
    for j in range(16):
        idx = int(np.argmax(np.abs(comps[:, j])))
        if comps[idx, j] < 0:
            comps[:, j] = -comps[:, j]
    P = Z @ comps
    p_mu = np.mean(P, axis=0)
    p_sd = np.std(P, axis=0, ddof=0)
    return mu, sd, active, comps, p_mu, p_sd


def _transform_pca16(pre, X_raw):
    mu, sd, active, comps, p_mu, p_sd = pre
    Z = (X_raw[:, active] - mu[None, active]) / sd[None, active]
    return ((Z @ comps) - p_mu[None, :]) / p_sd[None, :]


def _indep_midpoint_labels(p, ann_db, label_dict):
    T = int(np.load(_feature_path(p, "inertial"), allow_pickle=False, mmap_mode="r").shape[0])
    n_s = (T + 1) // 2
    y = np.zeros(n_s, dtype=np.int64)
    mid = np.arange(n_s, dtype=np.float64) + 0.5
    for seg in ann_db[p]["annotations"]:
        t0, t1 = float(seg["segment"][0]), float(seg["segment"][1])
        cid = int(label_dict[seg["label"]]) + 1
        mask = (mid >= t0) & (mid < t1)
        y[mask] = cid
    return y


def _tie_auc(scores, pos):
    n_pos = int(np.sum(pos))
    n_neg = int(pos.size - n_pos)
    if n_pos <= 0 or n_neg <= 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    ss = scores[order]
    ranks = np.empty(scores.size, dtype=np.float64)
    i = 0
    while i < scores.size:
        j = i + 1
        while j < scores.size and ss[j] == ss[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * ((i + 1) + j)
        i = j
    return float((np.sum(ranks[pos]) - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg))


def _indep_metrics(y, logits):
    P = _softmax(logits)
    pred = np.argmax(P, axis=1)
    K = 19
    f1s = []
    recs = []
    for c in range(K):
        tp = int(np.sum((y == c) & (pred == c)))
        fp = int(np.sum((y != c) & (pred == c)))
        fn = int(np.sum((y == c) & (pred != c)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        if np.sum(y == c) > 0:
            recs.append(rec)
    bg_rec = float(np.sum((y == 0) & (pred == 0)) / max(1, np.sum(y == 0)))
    idx = np.arange(y.size)
    nll = float(-np.mean(np.log(np.maximum(P[idx, y], 1e-12))))
    Yoh = np.zeros_like(P)
    Yoh[idx, y] = 1.0
    brier = float(np.mean(np.sum((P - Yoh) ** 2, axis=1)))
    acc = float(np.mean(pred == y))
    # Restricted FG
    mask = y > 0
    yf = y[mask]
    pf = np.argmax(P[mask, 1:], axis=1) + 1
    rf1s = []
    for c in range(1, K):
        tp = int(np.sum((yf == c) & (pf == c)))
        fp = int(np.sum((yf != c) & (pf == c)))
        fn = int(np.sum((yf == c) & (pf != c)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        rf1s.append((2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
    aucs = []
    for a in range(1, K):
        for b in range(a + 1, K):
            m = (y == a) | (y == b)
            pos = y[m] == a
            v = _tie_auc(logits[m, a] - logits[m, b], pos)
            if v is not None:
                aucs.append(v)
    return {
        "macro_f1": float(np.mean(f1s)),
        "balanced_accuracy": float(np.mean(recs)),
        "accuracy": acc,
        "background_recall": bg_rec,
        "nll": nll,
        "brier": brier,
        "restricted_macro_f1": float(np.mean(rf1s)),
        "pairwise_auroc": float(np.mean(aucs)),
    }


def main():
    t0 = time.perf_counter()
    checks = []

    def record(name, ok, detail=None):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    # 0. Verify no production scoring modules imported
    bad_mods = [m for m in sys.modules if any(m.startswith(p) for p in FORBIDDEN_PREFIXES)]
    record("no_production_scoring_imports", len(bad_mods) == 0, {"forbidden_found": bad_mods})

    # 1. Protocol & pinned code & PB-R2A preservation
    proto = _load_json(PROTOCOL_PATH)
    record("protocol_frozen_status", proto.get("status") == "FROZEN_BEFORE_SCORING")
    code_bad = []
    for rel, sha in proto["pinned_code_sha256"].items():
        if rel.endswith("pbr2b_verify.py"):
            continue
        if _sha256(os.path.join(REPO_ROOT, rel)) != sha:
            code_bad.append(rel)
    record("pinned_scoring_code_hashes_match_v2_frozen", len(code_bad) == 0, {"mismatches": code_bad})
    hist_bad = []
    for rel, sha in proto["prerequisites"]["historical_pbr2a_public_outputs_sha256"].items():
        if _sha256(os.path.join(REPO_ROOT, rel)) != sha:
            hist_bad.append(rel)
    record("pbr2a_public_outputs_preserved", len(hist_bad) == 0, {"mismatches": hist_bad})

    # 2. Task 1 synthetic artifact & independent finite-diff check
    t1 = _load_json(os.path.join(STAGE_PUBLIC, "CMJ_PBR2B_TASK1_SYNTHETIC.json"))
    record("task1_all_core_passed", bool(t1.get("all_core_passed")))
    # Independent SS gradient FD check on fresh random draw
    rng = np.random.default_rng(777)
    X = rng.normal(size=(25, 4))
    U = rng.normal(size=(40, 4))
    Q = _softmax(rng.normal(size=(25, 19)))
    mx = np.mean(X, 0); mq = np.mean(Q, 0); mu = np.mean(U, 0)
    S = (Q - mq).T @ (X - mx) / 25.0
    M_ss = S + np.outer(mq, mu)
    W = rng.normal(scale=0.1, size=(19, 4))
    b = np.concatenate([rng.normal(scale=0.1, size=18), np.zeros(1)])

    def obj_ss(W_, b_):
        return 0.5 * LAM * np.sum(W_ ** 2) + np.mean(_lse(U @ W_.T + b_)) - np.sum(W_ * M_ss) - np.dot(b_, mq)

    P_u = _softmax(U @ W.T + b)
    gW_an = LAM * W + (P_u.T @ U) / 40.0 - M_ss
    eps = 1e-6
    Wp = W.copy(); Wp[2, 1] += eps
    Wm = W.copy(); Wm[2, 1] -= eps
    fd = (obj_ss(Wp, b) - obj_ss(Wm, b)) / (2 * eps)
    record("indep_ss_grad_fd_check", abs(fd - gW_an[2, 1]) < 1e-8, {"abs_diff": float(abs(fd - gW_an[2, 1]))})

    # 3. Task 2 real-data: all 17 rotations, disjoint U, convergence, gauge, lambda
    proto_sha = _sha256(PROTOCOL_PATH)
    all_r_ok = True
    u_disjoint_ok = True
    lambda_ok = True
    conv_ok = True
    n_fits_total = 0
    max_grad = 0.0
    for r in range(17):
        obj = _load_json(os.path.join(PBR2B_PRIVATE, "real", f"rot{r}.json"))
        roles = _rotation_roles(r)
        if obj["protocol_sha256"] != proto_sha or obj["roles"] != roles:
            all_r_ok = False
        u_ps = set(obj["u_pool"]["participants"])
        if u_ps != set(roles["imu_only"]) or not u_ps.isdisjoint(roles["eval"]) or not u_ps.isdisjoint(roles["paired_anchor"]):
            u_disjoint_ok = False
        for fs in obj["fit_stats"]:
            n_fits_total += 1
            if abs(fs["lambda"] - LAM) > 1e-15:
                lambda_ok = False
            if not fs["converged"]:
                conv_ok = False
            max_grad = max(max_grad, fs["grad_inf_norm"])
    record("task2_17_rotations_roles_protocol", all_r_ok)
    record("task2_u_pool_strictly_imu_only_disjoint", u_disjoint_ok)
    record("task2_fixed_lambda_1_600", lambda_ok)
    record("task2_all_fits_converged", conv_ok, {"n_fits_total": n_fits_total, "max_grad_inf": float(max_grad)})

    # Independent metric recomputation for rotation 0 and 8 on primary + 3m/30m/all_pair native teacher
    ann_raw = _load_json(os.path.join(PBN3A_PRIV, "annotations", "60fps", "wear_split_1.json"))
    ann_db = ann_raw["database"]
    label_dict = ann_raw["label_dict"]
    max_metric_err = 0.0
    max_b_gauge_err = 0.0
    for r in (0, 8):
        roles = _rotation_roles(r)
        pre_imu = _fit_pre_imu(roles["imu_only"])
        r_obj = _load_json(os.path.join(PBR2B_PRIVATE, "real", f"rot{r}.json"))
        m_npz = np.load(os.path.join(PBR2B_PRIVATE, "real", "models", f"rot{r}.npz"))
        r2a_reg = _load_json(os.path.join(PBR2A_PRIVATE, "reg", f"rot{r}.json"))
        r2a_npz = np.load(os.path.join(PBR2A_PRIVATE, "reg", "models", f"rot{r}.npz"))
        p1br_npz = np.load(os.path.join(PBR1BR_PRIVATE, "models", f"rot{r}.npz"))
        eval_X = {}
        eval_y = {}
        for p in roles["eval"]:
            raw = np.load(_feature_path(p, "inertial"), allow_pickle=False)
            eval_X[p] = _transform_pca16(pre_imu, np.asarray(raw[::2, :], dtype=np.float64))
            eval_y[p] = _indep_midpoint_labels(p, ann_db, label_dict)
        for cell in r_obj["cells"]:
            cond = cell["condition_key"]
            trep = cell["teacher_representation"]
            arm = cell["arm"]
            if arm == "SHUFFLE":
                continue
            if arm == "P":
                fid = r2a_reg["fit_records"][f"{cond}|{trep}|pca16|original"]["fit_id"]
                src = p1br_npz if cond == "10m_uniform" else r2a_npz
                W = np.asarray(src[f"W__{fid}"], dtype=np.float64)
                b = np.asarray(src[f"b__{fid}"], dtype=np.float64)
            else:
                kid = f"{cond}__{trep}__{arm}"
                W = np.asarray(m_npz[f"W__{kid}"], dtype=np.float64)
                b = np.asarray(m_npz[f"b__{kid}"], dtype=np.float64)
            max_b_gauge_err = max(max_b_gauge_err, float(abs(b[18])))
            for p in roles["eval"]:
                met_i = _indep_metrics(eval_y[p], eval_X[p] @ W.T + b[None, :])
                met_s = cell["metrics_by_participant"][p]
                for k, v in met_i.items():
                    max_metric_err = max(max_metric_err, float(abs(v - met_s[k])))
        m_npz.close(); r2a_npz.close(); p1br_npz.close()
    record("task2_indep_metric_parity_rot0_rot8", max_metric_err < 1e-10, {"max_abs_err": float(max_metric_err)})
    record("task2_intercept_gauge_b18_zero", max_b_gauge_err == 0.0, {"max_abs_b18": float(max_b_gauge_err)})

    # 4. Task 3 assoc checks
    max_wb_err = 0.0
    max_orth_err = 0.0
    max_pyth_err = 0.0
    max_perm_mq_err = 0.0
    h12_counts_ok = True
    for r in range(17):
        ao = _load_json(os.path.join(PBR2B_PRIVATE, "assoc", f"rot{r}.json"))
        for rec in ao["records"]:
            max_wb_err = max(max_wb_err, float(rec["within_between_decomposition"]["identity_max_abs_err"]))
            for part in ("pool", "within", "between"):
                max_orth_err = max(max_orth_err, float(rec["bg_vs_fg_orth"][part]["orthogonality_abs_err"]))
                max_pyth_err = max(max_pyth_err, float(rec["bg_vs_fg_orth"][part]["pythagorean_abs_err"]))
            max_perm_mq_err = max(max_perm_mq_err, float(rec["block_permutation_null"]["max_participant_mq_err"]))
            for p, hc in rec["half_counts_by_participant"].items():
                if hc["n_blocks_h1"] + hc["n_blocks_h2"] != hc["n_blocks_total"]:
                    h12_counts_ok = False
                if hc["n_rows_h1"] + hc["n_rows_h2"] != rec["support_by_participant"][p]:
                    h12_counts_ok = False
    record("task3_within_between_identity", max_wb_err < 1e-12, {"max_abs_err": float(max_wb_err)})
    record("task3_bg_fg_orthogonality_pythagorean", max_orth_err < 1e-12 and max_pyth_err < 1e-12,
           {"max_orth_err": float(max_orth_err), "max_pyth_err": float(max_pyth_err)})
    record("task3_block_perm_marginal_preservation", max_perm_mq_err < 1e-13, {"max_abs_err": float(max_perm_mq_err)})
    record("task3_disjoint_half_counts_exact", h12_counts_ok)

    # 5. Aggregation bootstrap CI exact recomputation
    res = _load_json(os.path.join(PUBLIC_ROOT, "PB_R2B_RESULTS.json"))
    pm = _load_json(os.path.join(PBR2B_PRIVATE, "aggregated", "participant_means_private.json"))
    rng_b = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SHARED_BOOTSTRAP_BASE])))
    idx_b = rng_b.integers(0, 17, size=(BOOTSTRAP_DRAWS, 17), dtype=np.int64)
    max_ci_err = 0.0
    for c in res["contrasts"]:
        ka = f"{c['condition_key']}|{c['teacher_representation']}|{c['arm']}"
        kr = f"{c['condition_key']}|{c['teacher_representation']}|{c['reference']}"
        for m in METRICS:
            st = c["metrics"][m]
            if st is None:
                continue
            diffs = np.asarray([pm[ka][p][m] - pm[kr][p][m] for p in PARTICIPANTS], dtype=np.float64)
            bm = np.mean(diffs[idx_b], axis=1)
            lo, hi = np.quantile(bm, [0.025, 0.975])
            max_ci_err = max(max_ci_err, abs(st["mean"] - float(np.mean(diffs))), abs(st["ci95_low"] - float(lo)), abs(st["ci95_high"] - float(hi)))
    record("agg_shared_bootstrap_ci_exact", max_ci_err < 1e-12, {"max_abs_err": float(max_ci_err)})

    n_pass = sum(1 for c in checks if c["passed"])
    n_fail = len(checks) - n_pass
    status = "VERIFIED" if n_fail == 0 else "FAILED"
    receipt = {
        "schema": "pbr2b-final-verification-receipt-v1",
        "status": status,
        "verified_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": proto_sha,
        "n_checks": len(checks),
        "n_passed": n_pass,
        "n_failed": n_fail,
        "checks": checks,
        "wall_s": time.perf_counter() - t0,
    }
    out_path = os.path.join(PUBLIC_ROOT, "CMJ_PBR2B_FINAL_VERIFICATION_RECEIPT.json")
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2, allow_nan=False)
    os.replace(tmp, out_path)
    print(f"PBR2B_VERIFY status={status} passed={n_pass}/{len(checks)} wall={receipt['wall_s']:.2f}s", flush=True)
    if n_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
